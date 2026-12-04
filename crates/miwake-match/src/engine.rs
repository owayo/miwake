//! 探索の本体。出力の位置をタイルに分け、並列に処理する。
//!
//! どの経路も、スコアは [`crate::score`] の関数で出し、採否は同じ規則で決める。
//! 枝刈りで捨てるのは、上界のキーが暫定の最良 (またはしきい値) を下回る位置だけ。

use std::time::Instant;

use miwake_core::{Cancel, Error, Image, Result, SampleType, parallel};
use rayon::prelude::*;

use crate::bound::{BlockPlan, BoundScratch};
use crate::kernels::{self, Kernels, Win};
use crate::metric::Metric;
use crate::prep::Prepared;
use crate::reference;
use crate::score::{AtomicKey, MAX_C, TStats, corr_score, float_score, key_of, sad_score};
use crate::select::{Cand, better};
use crate::window::{IntSample, WindowSums};

const TILE_W: usize = 256;
const TILE_H: usize = 32;

#[doc(hidden)]
pub static PROF: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// 取り出し方。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// 最良の 1 件。
    Best,
    /// しきい値を満たす全件。
    All,
    /// 全位置のスコア。
    Map,
}

/// 実際に通る経路。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Route {
    Reference,
    Direct,
    Pruned,
}

pub(crate) struct Job<'a> {
    pub img: &'a Image,
    pub prep: &'a Prepared,
    pub metric: Metric,
    /// しきい値のキー (`None` はしきい値なし)。
    pub thr_key: Option<f64>,
    pub mode: Mode,
    pub route: Route,
    pub plan: Option<&'a BlockPlan>,
    pub kernels: Kernels,
    pub cancel: Option<&'a Cancel>,
    pub deadline: Option<Instant>,
    pub tpl: u32,
}

/// 段階ごとの位置の数。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    pub positions: u64,
    pub bounded: u64,
    pub pruned: u64,
    pub evaluated: u64,
}

impl Counts {
    fn add(&mut self, o: &Counts) {
        self.positions += o.positions;
        self.bounded += o.bounded;
        self.pruned += o.pruned;
        self.evaluated += o.evaluated;
    }
}

pub(crate) struct Outcome {
    /// `Best` では最良の 1 件 (無ければ空)、`All` では条件を満たす全件 (順不同)。
    pub cands: Vec<Cand>,
    /// `Map` のスコア (行優先、幅 nx)。
    pub map: Vec<f32>,
    pub nx: usize,
    pub ny: usize,
    pub counts: Counts,
}

#[derive(Clone, Copy)]
struct Tile {
    xs: usize,
    ys: usize,
    tw: usize,
    th: usize,
}

struct TileOut {
    tile: Tile,
    cands: Vec<Cand>,
    map: Vec<f32>,
    counts: Counts,
}

#[derive(Default)]
struct Scratch {
    sums: WindowSums,
    bound: BoundScratch,
    p_hi: Vec<u64>,
    surv: Vec<(f64, u32)>,
    /// `sad` の打ち切りの上限の控え (bar のビット列、上限)。
    sad_cache: Option<(u64, Option<u64>)>,
}

pub(crate) fn run(job: &Job) -> Result<Outcome> {
    let nx = job.img.width() as usize - job.prep.w + 1;
    let ny = job.img.height() as usize - job.prep.h + 1;
    let mut tiles = Vec::new();
    let mut ys = 0;
    while ys < ny {
        let th = TILE_H.min(ny - ys);
        let mut xs = 0;
        while xs < nx {
            let tw = TILE_W.min(nx - xs);
            tiles.push(Tile { xs, ys, tw, th });
            xs += tw;
        }
        ys += th;
    }
    let bar = AtomicKey::new(job.thr_key.unwrap_or(f64::NEG_INFINITY));
    let results: Vec<Result<TileOut>> = parallel::install(|| {
        tiles
            .par_iter()
            .map_init(Scratch::default, |scr, &t| process(job, &bar, scr, t))
            .collect()
    });
    let mut out = Outcome {
        cands: Vec::new(),
        map: if job.mode == Mode::Map {
            vec![0f32; nx * ny]
        } else {
            Vec::new()
        },
        nx,
        ny,
        counts: Counts::default(),
    };
    let mut best: Option<Cand> = None;
    for r in results {
        let t = r?;
        out.counts.add(&t.counts);
        match job.mode {
            Mode::Best => {
                for c in t.cands {
                    if best.is_none_or(|b| better(&c, &b)) {
                        best = Some(c);
                    }
                }
            }
            Mode::All => out.cands.extend(t.cands),
            Mode::Map => {
                let Tile { xs, ys, tw, th } = t.tile;
                for yy in 0..th {
                    let dst = (ys + yy) * nx + xs;
                    out.map[dst..dst + tw].copy_from_slice(&t.map[yy * tw..(yy + 1) * tw]);
                }
            }
        }
    }
    if job.mode == Mode::Best {
        out.cands = best.into_iter().collect();
    }
    Ok(out)
}

fn process(job: &Job, bar: &AtomicKey, scr: &mut Scratch, t: Tile) -> Result<TileOut> {
    if let Some(c) = job.cancel {
        c.check()?;
    }
    if let Some(d) = job.deadline
        && Instant::now() >= d
    {
        return Err(Error::TimeLimit);
    }
    match job.prep.sample {
        SampleType::U8 => Ok(tile_int::<u8>(job, bar, scr, t)),
        SampleType::U16 => Ok(tile_int::<u16>(job, bar, scr, t)),
        SampleType::F32 => Ok(tile_float(job, bar, t)),
    }
}

/// 採否を決めて結果に入れる。
struct Sink<'a> {
    job: &'a Job<'a>,
    bar: &'a AtomicKey,
    best: Option<Cand>,
    cands: Vec<Cand>,
    map: Vec<f32>,
    tw: usize,
}

impl<'a> Sink<'a> {
    fn new(job: &'a Job<'a>, bar: &'a AtomicKey, t: Tile) -> Sink<'a> {
        Sink {
            job,
            bar,
            best: None,
            cands: Vec::new(),
            map: if job.mode == Mode::Map {
                vec![0f32; t.tw * t.th]
            } else {
                Vec::new()
            },
            tw: t.tw,
        }
    }

    #[inline]
    fn put(&mut self, x: usize, y: usize, i: usize, score: f64) {
        match self.job.mode {
            Mode::Map => self.map[i] = score as f32,
            Mode::Best | Mode::All => {
                let key = key_of(self.job.metric, score);
                if !self.job.thr_key.is_none_or(|t| key >= t) {
                    return;
                }
                let c = Cand {
                    key,
                    score,
                    x: x as u32,
                    y: y as u32,
                    tpl: self.job.tpl,
                };
                if self.job.mode == Mode::Best {
                    if self.best.is_none_or(|b| better(&c, &b)) {
                        self.best = Some(c);
                        self.bar.fetch_max(key);
                    }
                } else {
                    self.cands.push(c);
                }
            }
        }
    }

    fn finish(mut self, tile: Tile, counts: Counts) -> TileOut {
        debug_assert_eq!(self.tw, tile.tw);
        if let Some(b) = self.best.take() {
            self.cands.push(b);
        }
        TileOut {
            tile,
            cands: self.cands,
            map: self.map,
            counts,
        }
    }
}

/// 整数のサンプルに対する、窓全体のカーネルの呼び分け。`x0` は窓の左上の要素の位置。
trait Elem: IntSample {
    /// 積和 `Σ I·T`。
    fn dot_win(job: &Job, x0: usize, y: usize) -> u64;
    /// 差の絶対値の和。途中で `limit` を超えたら `None`。
    fn sad_win(job: &Job, x0: usize, y: usize, limit: u64) -> Option<u64>;
    /// すべての要素で差が許容差以内か。
    fn within_win(job: &Job, x0: usize, y: usize) -> bool;
}

/// `u8` の画像の窓。
#[inline]
fn win_u8<'a>(job: &'a Job<'_>, x0: usize, y: usize) -> Win<'a> {
    let prep = job.prep;
    let (buf, off, stride) = job.img.raw();
    let rl = prep.row_len();
    let start = off + y * stride + x0;
    Win {
        img: &buf[start..start + (prep.h - 1) * stride + rl],
        stride,
        tpl: &prep.t8,
        mask: prep.bmask.as_deref(),
        rl,
        h: prep.h,
    }
}

impl Elem for u8 {
    #[inline]
    fn dot_win(job: &Job, x0: usize, y: usize) -> u64 {
        (job.kernels.dot_win)(&win_u8(job, x0, y))
    }
    #[inline]
    fn sad_win(job: &Job, x0: usize, y: usize, limit: u64) -> Option<u64> {
        (job.kernels.sad_win)(&win_u8(job, x0, y), limit)
    }
    #[inline]
    fn within_win(job: &Job, x0: usize, y: usize) -> bool {
        (job.kernels.within_win)(&win_u8(job, x0, y), job.prep.tol_int.min(255) as u8)
    }
}

impl Elem for u16 {
    fn dot_win(job: &Job, x0: usize, y: usize) -> u64 {
        let p = job.prep;
        let rl = p.row_len();
        (0..p.h)
            .map(|ty| kernels::dot_u16(&job.img.row_u16((y + ty) as u32)[x0..x0 + rl], &p.t16[ty * rl..(ty + 1) * rl]))
            .sum()
    }

    fn sad_win(job: &Job, x0: usize, y: usize, limit: u64) -> Option<u64> {
        let p = job.prep;
        let rl = p.row_len();
        let mut sad = 0u64;
        for ty in 0..p.h {
            let m = p.bmask.as_deref().map(|m| &m[ty * rl..(ty + 1) * rl]);
            sad += kernels::sad_u16(&job.img.row_u16((y + ty) as u32)[x0..x0 + rl], &p.t16[ty * rl..(ty + 1) * rl], m);
            if sad > limit {
                return None;
            }
        }
        Some(sad)
    }

    fn within_win(job: &Job, x0: usize, y: usize) -> bool {
        let p = job.prep;
        let rl = p.row_len();
        (0..p.h).all(|ty| {
            let m = p.bmask.as_deref().map(|m| &m[ty * rl..(ty + 1) * rl]);
            kernels::within_u16(
                &job.img.row_u16((y + ty) as u32)[x0..x0 + rl],
                &p.t16[ty * rl..(ty + 1) * rl],
                m,
                p.tol_int,
            )
        })
    }
}

/// 位置 (x, y) を厳密に評価する。`sad` が `sad_limit` を超えた時点で打ち切ったら `None`。
#[inline]
fn eval_int<S: Elem>(
    job: &Job,
    x: usize,
    y: usize,
    s: &[u64; MAX_C],
    q: &[u64; MAX_C],
    sad_limit: u64,
) -> Option<f64> {
    let prep = job.prep;
    let x0 = x * prep.cpp;
    match job.metric {
        Metric::Sad | Metric::SadNormed => {
            S::sad_win(job, x0, y, sad_limit).map(|sad| sad_score(job.metric, sad, &prep.ts))
        }
        Metric::Exact => Some(if S::within_win(job, x0, y) { 1.0 } else { 0.0 }),
        _ => Some(corr_score(job.metric, S::dot_win(job, x0, y), s, q, &prep.ts)),
    }
}

/// `sad` の打ち切りの上限。キーが `bar` 以上になる最大の `sad`。どの値でも届かなければ `None`。
fn sad_limit(metric: Metric, ts: &TStats, bar: f64) -> Option<u64> {
    if bar == f64::NEG_INFINITY {
        return Some(u64::MAX);
    }
    let ok = |sad: u64| key_of(metric, sad_score(metric, sad, ts)) >= bar;
    let max_sad = ts.max * ts.m * ts.c as u64;
    if !ok(0) {
        return None;
    }
    if ok(max_sad) {
        return Some(u64::MAX);
    }
    // ok(lo) かつ !ok(hi) を保つ二分探索 (キーは sad について単調に減る)
    let (mut lo, mut hi) = (0u64, max_sad);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if ok(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(lo)
}

fn tile_int<S: Elem>(job: &Job, bar: &AtomicKey, scr: &mut Scratch, t: Tile) -> TileOut {
    let prep = job.prep;
    let Tile { xs, ys, tw, th } = t;
    let n = tw * th;
    let c = prep.c();
    let corr = job.metric.is_correlation();
    let mut counts = Counts {
        positions: n as u64,
        ..Counts::default()
    };
    let mut sink = Sink::new(job, bar, t);
    let t0 = Instant::now();
    if corr && job.route != Route::Reference {
        scr.sums.compute::<S>(job.img, prep, xs, ys, tw, th);
    }
    PROF[0].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    let zero = [0u64; MAX_C];
    match job.route {
        Route::Reference => {
            for i in 0..n {
                let (x, y) = (xs + i % tw, ys + i / tw);
                counts.evaluated += 1;
                sink.put(
                    x,
                    y,
                    i,
                    reference::score_at(job.img, prep, job.metric, x, y),
                );
            }
        }
        Route::Direct => {
            for i in 0..n {
                let (x, y) = (xs + i % tw, ys + i / tw);
                let (s, q) = if corr {
                    scr.sums.at(c, i)
                } else {
                    (zero, zero)
                };
                let limit = if job.mode == Mode::Map || corr || job.metric == Metric::Exact {
                    Some(u64::MAX)
                } else {
                    let b = bar.load();
                    match scr.sad_cache {
                        Some((bits, l)) if bits == b.to_bits() => l,
                        _ => {
                            let l = sad_limit(job.metric, &prep.ts, b);
                            scr.sad_cache = Some((b.to_bits(), l));
                            l
                        }
                    }
                };
                let Some(limit) = limit else {
                    counts.pruned += 1;
                    continue;
                };
                counts.evaluated += 1;
                match eval_int::<S>(job, x, y, &s, &q, limit) {
                    Some(score) => sink.put(x, y, i, score),
                    None => counts.pruned += 1,
                }
            }
        }
        Route::Pruned => {
            let plan = job.plan.expect("pruned route needs a block plan");
            let t1 = Instant::now();
            plan.tile_p_hi(
                job.img,
                prep,
                &scr.sums,
                xs,
                ys,
                tw,
                th,
                &mut scr.bound,
                &mut scr.p_hi,
            );
            PROF[1].fetch_add(t1.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            let t2 = Instant::now();
            counts.bounded = n as u64;
            scr.surv.clear();
            let b0 = bar.load();
            for i in 0..n {
                let (s, q) = scr.sums.at(c, i);
                let key_hi = key_of(
                    job.metric,
                    corr_score(job.metric, scr.p_hi[i], &s, &q, &prep.ts),
                );
                if key_hi >= b0 {
                    scr.surv.push((key_hi, i as u32));
                }
            }
            PROF[2].fetch_add(t2.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            if job.mode == Mode::Best {
                // 上界の大きい順に評価すると、暫定の最良が早く上がる
                scr.surv
                    .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            }
            for j in 0..scr.surv.len() {
                let (key_hi, i) = scr.surv[j];
                if key_hi < bar.load() {
                    if job.mode == Mode::Best {
                        break;
                    }
                    continue;
                }
                let i = i as usize;
                let (x, y) = (xs + i % tw, ys + i / tw);
                let (s, q) = scr.sums.at(c, i);
                counts.evaluated += 1;
                if let Some(score) = eval_int::<S>(job, x, y, &s, &q, u64::MAX) {
                    sink.put(x, y, i, score);
                }
            }
            counts.pruned = counts.positions - counts.evaluated;
        }
    }
    sink.finish(t, counts)
}

fn tile_float(job: &Job, bar: &AtomicKey, t: Tile) -> TileOut {
    let prep = job.prep;
    let Tile { xs, ys, tw, th } = t;
    let n = tw * th;
    let mut sink = Sink::new(job, bar, t);
    for i in 0..n {
        let (x, y) = (xs + i % tw, ys + i / tw);
        let w = reference::float_stats_at(job.img, prep, x, y);
        sink.put(x, y, i, float_score(job.metric, &w, &prep.tsf, prep.tol_f));
    }
    let counts = Counts {
        positions: n as u64,
        evaluated: n as u64,
        ..Counts::default()
    };
    sink.finish(t, counts)
}
