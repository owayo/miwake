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
use crate::window::{IntSample, RowSums};

/// タイルの幅。
const TILE_W: usize = 256;
/// タイルの高さの範囲。スレッドあたり 4 枚以上になるように、この範囲で決める。
const TILE_H_MIN: usize = 16;
const TILE_H_MAX: usize = 256;
/// `Best` の枝刈りの 1 段目で、タイルごとに残す候補の数。
const TOP_K: usize = 16;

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
    /// `Best` の枝刈りの 3 段目で使う、2 段目までの最良 (キー、y、x)。上界がこのキーと同じで、
    /// 位置がこれより後ろの候補は、同点でも負けるので評価しない。
    pub lead: Option<(f64, usize, usize)>,
}

impl Job<'_> {
    /// 中断と制限時間を確かめる。
    fn check(&self) -> Result<()> {
        if let Some(c) = self.cancel {
            c.check()?;
        }
        if let Some(d) = self.deadline
            && Instant::now() >= d
        {
            return Err(Error::TimeLimit);
        }
        Ok(())
    }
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
    /// `Best` の枝刈りの 1 段目で残した、上界の大きい候補。
    top: Vec<Surv>,
    /// 1 段目で残さなかった位置の、上界のキーの最大 (無ければ負の無限大)。
    rest: f64,
}

/// 枝刈りを通った位置と、評価に要る窓の和。
#[derive(Clone, Copy)]
struct Surv {
    key: f64,
    x: u32,
    y: u32,
    s: [u64; MAX_C],
    q: [u64; MAX_C],
}

#[derive(Default)]
struct Scratch {
    sums: RowSums,
    bound: BoundScratch,
    surv: Vec<Surv>,
    /// `sad` の打ち切りの上限の控え (bar のビット列、上限)。
    sad_cache: Option<(u64, Option<u64>)>,
}

/// 出力の範囲をタイルに分ける。列は [`TILE_W`] ごと、行はスレッドあたり 4 枚以上になる高さで分ける。
fn make_tiles(nx: usize, ny: usize, threads: usize) -> Vec<Tile> {
    let cols = nx.div_ceil(TILE_W).max(1);
    let rows = (4 * threads.max(1)).div_ceil(cols).max(1);
    let tile_h = ny.div_ceil(rows).clamp(TILE_H_MIN, TILE_H_MAX);
    let mut tiles = Vec::new();
    let mut ys = 0;
    while ys < ny {
        let th = tile_h.min(ny - ys);
        let mut xs = 0;
        while xs < nx {
            let tw = TILE_W.min(nx - xs);
            tiles.push(Tile { xs, ys, tw, th });
            xs += tw;
        }
        ys += th;
    }
    tiles
}

/// タイルを並列に処理する。`collect` は `Best` の枝刈りの 1 段目 (上界を求めて候補を残すだけ)。
fn run_tiles(job: &Job, bar: &AtomicKey, tiles: &[Tile], collect: bool) -> Result<Vec<TileOut>> {
    let results: Vec<Result<TileOut>> = parallel::install(|| {
        tiles
            .par_iter()
            .map_init(Scratch::default, |scr, &t| {
                process(job, bar, scr, t, collect)
            })
            .collect()
    });
    results.into_iter().collect()
}

/// `Best` の枝刈り。
///
/// 1 段目で全タイルの上界を求め、タイルごとに上界の大きい候補を [`TOP_K`] 件残す。2 段目で全タイルの候補を
/// 上界の大きい順に評価して暫定の最良を上げる。3 段目で、残さなかった位置の上界が暫定の最良に届くタイルだけを、
/// 上げた暫定の最良で処理し直す。一致する箇所があれば、2 段目のはじめの数件で暫定の最良が上がりきる。
fn run_best_pruned(job: &Job, bar: &AtomicKey, tiles: &[Tile]) -> Result<(Option<Cand>, Counts)> {
    let first = run_tiles(job, bar, tiles, true)?;
    let mut counts = Counts::default();
    let mut top: Vec<Surv> = Vec::new();
    for t in &first {
        counts.add(&t.counts);
        top.extend_from_slice(&t.top);
    }
    top.sort_unstable_by(surv_order);
    let mut best: Option<Cand> = None;
    for v in &top {
        if v.key < bar.load() {
            break;
        }
        // 上界が暫定の最良と同じで、位置が後ろなら、同点でも負ける
        if best.is_some_and(|b| v.key == b.key && (v.y, v.x) > (b.y, b.x)) {
            continue;
        }
        job.check()?;
        let (x, y) = (v.x as usize, v.y as usize);
        counts.evaluated += 1;
        if let Some(score) = eval_int::<u8>(job, x, y, &v.s, &v.q, u64::MAX) {
            let key = key_of(job.metric, score);
            if job.thr_key.is_none_or(|t| key >= t) {
                let c = Cand {
                    key,
                    score,
                    x: v.x,
                    y: v.y,
                    tpl: job.tpl,
                };
                if best.is_none_or(|b| better(&c, &b)) {
                    best = Some(c);
                    bar.fetch_max(key);
                }
            }
        }
    }
    // 残さなかった位置が暫定の最良に届くタイルだけを処理し直す。最良と同点にしか届かず、
    // タイルの全位置が最良より後ろなら、同点でも負けるので飛ばす
    let lead = best.map(|b| (b.key, b.y as usize, b.x as usize));
    let again: Vec<Tile> = first
        .iter()
        .filter(|t| {
            let b = bar.load();
            t.rest > b
                || (t.rest == b
                    && !lead.is_some_and(|(k, y, x)| {
                        k == b && (t.tile.ys > y || (t.tile.ys == y && t.tile.xs > x))
                    }))
        })
        .map(|t| t.tile)
        .collect();
    let job3 = Job { lead, ..*job };
    for t in run_tiles(&job3, bar, &again, false)? {
        counts.bounded += t.counts.bounded;
        counts.evaluated += t.counts.evaluated;
        for c in t.cands {
            if best.is_none_or(|b| better(&c, &b)) {
                best = Some(c);
            }
        }
    }
    counts.pruned = counts.positions.saturating_sub(counts.evaluated);
    Ok((best, counts))
}

pub(crate) fn run(job: &Job) -> Result<Outcome> {
    let nx = job.img.width() as usize - job.prep.w + 1;
    let ny = job.img.height() as usize - job.prep.h + 1;
    let bar = AtomicKey::new(job.thr_key.unwrap_or(f64::NEG_INFINITY));
    let tiles = parallel::install(|| make_tiles(nx, ny, rayon::current_num_threads()));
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
    if job.mode == Mode::Best && job.route == Route::Pruned {
        let (best, counts) = run_best_pruned(job, &bar, &tiles)?;
        out.cands = best.into_iter().collect();
        out.counts = counts;
        return Ok(out);
    }
    let mut best: Option<Cand> = None;
    for t in run_tiles(job, &bar, &tiles, false)? {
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

fn process(
    job: &Job,
    bar: &AtomicKey,
    scr: &mut Scratch,
    t: Tile,
    collect: bool,
) -> Result<TileOut> {
    job.check()?;
    match job.prep.sample {
        SampleType::U8 => tile_int::<u8>(job, bar, scr, t, collect),
        SampleType::U16 => tile_int::<u16>(job, bar, scr, t, collect),
        SampleType::F32 => tile_float(job, bar, t),
    }
}

/// 上界の大きい順。同じなら位置の順 (y → x)。
fn surv_order(a: &Surv, b: &Surv) -> std::cmp::Ordering {
    b.key
        .total_cmp(&a.key)
        .then(a.y.cmp(&b.y))
        .then(a.x.cmp(&b.x))
}

/// 上界の大きい候補を `k` 件だけ残し、外したものの上界の最大を `rest` に入れる。
fn keep_top(surv: &mut Vec<Surv>, k: usize, rest: &mut f64) {
    if surv.len() <= k {
        return;
    }
    surv.select_nth_unstable_by(k - 1, surv_order);
    for v in &surv[k..] {
        *rest = rest.max(v.key);
    }
    surv.truncate(k);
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
            top: Vec::new(),
            rest: f64::NEG_INFINITY,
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
            .map(|ty| {
                kernels::dot_u16(
                    &job.img.row_u16((y + ty) as u32)[x0..x0 + rl],
                    &p.t16[ty * rl..(ty + 1) * rl],
                )
            })
            .sum()
    }

    fn sad_win(job: &Job, x0: usize, y: usize, limit: u64) -> Option<u64> {
        let p = job.prep;
        let rl = p.row_len();
        let mut sad = 0u64;
        for ty in 0..p.h {
            let m = p.bmask.as_deref().map(|m| &m[ty * rl..(ty + 1) * rl]);
            sad += kernels::sad_u16(
                &job.img.row_u16((y + ty) as u32)[x0..x0 + rl],
                &p.t16[ty * rl..(ty + 1) * rl],
                m,
            );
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
        _ => Some(corr_score(
            job.metric,
            S::dot_win(job, x0, y),
            s,
            q,
            &prep.ts,
        )),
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

fn tile_int<S: Elem>(
    job: &Job,
    bar: &AtomicKey,
    scr: &mut Scratch,
    t: Tile,
    collect: bool,
) -> Result<TileOut> {
    let prep = job.prep;
    let Tile { xs, ys, tw, th } = t;
    let c = prep.c();
    let corr = job.metric.is_correlation();
    let need_sums = corr && job.route != Route::Reference;
    let mut counts = Counts {
        positions: (tw * th) as u64,
        ..Counts::default()
    };
    let mut sink = Sink::new(job, bar, t);
    let plan = match job.route {
        Route::Pruned => Some(job.plan.expect("pruned route needs a block plan")),
        _ => None,
    };
    if need_sums {
        scr.sums.start::<S>(job.img, prep, xs, ys, tw);
    }
    if let Some(plan) = plan {
        plan.start(job.img, prep, &mut scr.bound, xs, ys, tw);
        counts.bounded = counts.positions;
    }
    scr.surv.clear();
    // 1 段目で残す候補の下限 (TOP_K 件そろうまでは負の無限大) と、外した候補の上界の最大
    let mut kth = f64::NEG_INFINITY;
    let mut rest = f64::NEG_INFINITY;
    let zero = [0u64; MAX_C];
    for yy in 0..th {
        let y = ys + yy;
        job.check()?;
        if need_sums {
            scr.sums.row::<S>(job.img, prep, y);
        }
        match job.route {
            Route::Reference => {
                for xx in 0..tw {
                    let x = xs + xx;
                    counts.evaluated += 1;
                    sink.put(
                        x,
                        y,
                        yy * tw + xx,
                        reference::score_at(job.img, prep, job.metric, x, y),
                    );
                }
            }
            Route::Direct => {
                for xx in 0..tw {
                    let x = xs + xx;
                    let (s, q) = if corr {
                        scr.sums.at(c, xx)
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
                        Some(score) => sink.put(x, y, yy * tw + xx, score),
                        None => counts.pruned += 1,
                    }
                }
            }
            Route::Pruned => {
                let plan = plan.expect("pruned route needs a block plan");
                plan.row(
                    job.img,
                    prep,
                    job.metric,
                    &mut scr.bound,
                    y,
                    &scr.sums,
                    job.kernels.taps,
                    job.kernels.keys,
                );
                let b0 = bar.load();
                for xx in 0..tw {
                    let key_hi = scr.bound.work.key[xx];
                    if key_hi < b0 {
                        continue;
                    }
                    if job
                        .lead
                        .is_some_and(|(k, ly, lx)| key_hi == k && (y, xs + xx) > (ly, lx))
                    {
                        continue;
                    }
                    if collect && key_hi < kth {
                        rest = rest.max(key_hi);
                        continue;
                    }
                    let (s, q) = scr.sums.at(c, xx);
                    let x = xs + xx;
                    if collect {
                        scr.surv.push(Surv {
                            key: key_hi,
                            x: x as u32,
                            y: y as u32,
                            s,
                            q,
                        });
                        if scr.surv.len() >= 4 * TOP_K {
                            keep_top(&mut scr.surv, TOP_K, &mut rest);
                            kth = scr.surv.iter().map(|v| v.key).fold(f64::INFINITY, f64::min);
                        }
                    } else if job.mode == Mode::Best {
                        // 上界の大きい順に評価すると、暫定の最良が早く上がる。タイルの最後にまとめる
                        scr.surv.push(Surv {
                            key: key_hi,
                            x: x as u32,
                            y: y as u32,
                            s,
                            q,
                        });
                    } else {
                        counts.evaluated += 1;
                        if let Some(score) = eval_int::<S>(job, x, y, &s, &q, u64::MAX) {
                            sink.put(x, y, yy * tw + xx, score);
                        }
                    }
                }
            }
        }
    }
    if collect {
        keep_top(&mut scr.surv, TOP_K, &mut rest);
        let mut out = sink.finish(t, counts);
        out.top = std::mem::take(&mut scr.surv);
        out.rest = rest;
        return Ok(out);
    }
    if plan.is_some() {
        if job.mode == Mode::Best {
            scr.surv.sort_unstable_by(surv_order);
            for v in &scr.surv {
                if v.key < bar.load() {
                    break;
                }
                let (x, y) = (v.x as usize, v.y as usize);
                counts.evaluated += 1;
                if let Some(score) = eval_int::<S>(job, x, y, &v.s, &v.q, u64::MAX) {
                    sink.put(x, y, (y - ys) * tw + (x - xs), score);
                }
            }
        }
        counts.pruned = counts.positions - counts.evaluated;
    }
    Ok(sink.finish(t, counts))
}

fn tile_float(job: &Job, bar: &AtomicKey, t: Tile) -> Result<TileOut> {
    let prep = job.prep;
    let Tile { xs, ys, tw, th } = t;
    let mut sink = Sink::new(job, bar, t);
    for yy in 0..th {
        job.check()?;
        let y = ys + yy;
        for xx in 0..tw {
            let x = xs + xx;
            let w = reference::float_stats_at(job.img, prep, x, y);
            sink.put(
                x,
                y,
                yy * tw + xx,
                float_score(job.metric, &w, &prep.tsf, prep.tol_f),
            );
        }
    }
    let n = (tw * th) as u64;
    let counts = Counts {
        positions: n,
        evaluated: n,
        ..Counts::default()
    };
    Ok(sink.finish(t, counts))
}
