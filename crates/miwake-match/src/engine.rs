//! 探索の本体。出力の位置をタイルに分け、並列に処理する。
//!
//! どの経路も、スコアは [`crate::score`] の関数で出し、採否は同じ規則で決める。
//! 上界のキーが暫定の最良 (またはしきい値) を下回る位置と、同点でも順位が後ろの位置を省く。
//! `Map` では、各タイルが出力の画像の自分の部分に直接書く (画像全体の一時の領域を持たない)。

mod fft;

use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use miwake_core::simd::SimdLevel;
use miwake_core::{
    Image, ImageBuf, Layout, Parallelism, PixelFormat, Result, SampleType, parallel,
};

use crate::bound::{BlockPlan, BoundScratch};
use crate::edge_map::{TemplateEdges, TileEdges};
use crate::kernels::{self, Kernels, Win};
use crate::metric::Metric;
use crate::prep::Prepared;
use crate::reference;
use crate::score::{
    AtomicKey, MAX_C, TStats, corr_score, float_score, key_of, mean_square, mean_square_float,
    pixel_rms_score, pixel_score, rms_side_score, sad_score,
};
use crate::select::{Cand, Candidates, Tie, offer_best};
use crate::stop::Stop;
use crate::window::{IntSample, RowSums};

/// タイルの幅。
const TILE_W: usize = 256;
/// 次の中断確認までに比べる要素数の目安。
const CHECK_ELEMENTS: usize = 1 << 20;
/// タイルの高さの範囲。並列のときはスレッドあたり 4 枚以上になるように、この範囲で決める。
const TILE_H_MIN: usize = 16;
const TILE_H_MAX: usize = 256;
/// `Best` の枝刈りの 1 段目で、タイルごとに残す候補の数。
const TOP_K: usize = 16;

/// 取り出し方。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// 最良の 1 件。
    Best,
    /// しきい値を満たす全件。NMS で次点が不要なら保持数を絞れる。
    All { keep: Option<usize>, record: bool },
    /// 全位置のスコア。
    Map,
}

impl Mode {
    fn candidates(self) -> Candidates {
        match self {
            Self::All { keep, .. } => Candidates::new(keep),
            Self::Best | Self::Map => Candidates::new(None),
        }
    }
}

/// 実際に通る経路。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Route {
    Reference,
    Direct,
    Pruned,
}

pub(crate) struct Job<'a> {
    /// 枝刈りで残る位置が多すぎるときは全位置を FFT で評価し直す。
    pub budget: Option<&'a Budget>,
    pub map_edges: Option<&'a TemplateEdges>,
    pub img: &'a Image,
    pub prep: &'a Prepared,
    pub metric: Metric,
    /// しきい値のキー (`None` はしきい値なし)。
    pub thr_key: Option<f64>,
    pub mode: Mode,
    pub route: Route,
    pub plan: Option<&'a BlockPlan>,
    pub kernels: Kernels,
    /// 中断と制限時間。
    pub stop: Stop<'a>,
    pub tpl: u32,
    /// `Best` の枝刈りの 3 段目で使う、2 段目までの最良 (キー、y、x)。上界がこのキーと同じで、
    /// 位置がこれより後ろの候補は、同点でも負けるので評価しない。
    pub lead: Option<(f64, usize, usize)>,
}

impl Job<'_> {
    /// 中断と制限時間を確かめる。
    #[inline]
    fn check(&self) -> Result<()> {
        self.stop.check()
    }

    /// 次の中断確認までに評価する位置の数。マスクの外やアルファも読み得るので、
    /// 1 窓の全要素で見積もる。1 窓だけで目安を超えるときは位置ごとに確かめる。
    fn batch_width(&self) -> usize {
        if self.stop.cancel.is_none() && self.stop.deadline.is_none() {
            TILE_W
        } else {
            (CHECK_ELEMENTS / (self.prep.row_len() * self.prep.h)).max(1)
        }
    }
}

/// 段階ごとの位置の数。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    pub positions: u64,
    pub bounded: u64,
    pub pruned: u64,
    pub evaluated: u64,
    /// `All` のしきい値を通った位置の数。上位に残さない候補も含む。
    pub candidates: u64,
    pub simd: Option<SimdLevel>,
}

impl Counts {
    fn add(&mut self, o: &Counts) {
        self.positions += o.positions;
        self.bounded += o.bounded;
        self.pruned += o.pruned;
        self.evaluated += o.evaluated;
        self.candidates += o.candidates;
        self.simd = self.simd.max(o.simd);
    }
}

#[derive(Default)]
pub(crate) struct Outcome {
    /// `Best` では最良の 1 件 (無ければ空)、`All` では選択に必要な候補 (順不同)。
    pub cands: Vec<Cand>,
    /// `Map` のスコア (`f32` のグレーの画像、幅 nx・高さ ny)。ほかの取り出し方では `None`。
    pub map: Option<ImageBuf>,
    pub counts: Counts,
}

#[derive(Clone, Copy)]
struct Tile {
    xs: usize,
    ys: usize,
    tw: usize,
    th: usize,
    /// 3 段目で再処理するとき、2 段目に渡した最後の候補 (上界、y、x)。
    last_top: Option<(f64, u32, u32)>,
}

impl Tile {
    /// タイル内の行と列の範囲を走査順に返す。小さい窓なら 1 行をそのまま返す。
    fn row_chunks(self, width: usize) -> impl Iterator<Item = (usize, Range<usize>)> {
        (0..self.th).flat_map(move |yy| {
            (0..self.tw)
                .step_by(width)
                .map(move |x| (yy, x..(x + width).min(self.tw)))
        })
    }
}

/// `Map` の出力のうち、1 枚のタイルが書く部分。
enum MapPart<'m> {
    /// `Map` でない (書かない)。
    Off,
    /// 横に分けていない帯のタイル。タイルの行が隙間なく並ぶ (長さはタイルの高さ × 幅)。
    Band(&'m mut [f32]),
    /// 横に分けた帯のタイル。`rows[yy]` がタイルの `yy` 行目 (長さはタイルの幅)。
    Rows(Vec<&'m mut [f32]>),
}

struct TileOut {
    /// 枝刈りの 1 段目で、上界がしきい値に達した位置の数。
    passing: u64,
    tile: Tile,
    cands: Vec<Cand>,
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
    /// 二乗和の全チャネルの合計。
    q: u64,
}

#[derive(Default)]
struct Scratch {
    sums: RowSums,
    bound: BoundScratch,
    surv: Vec<Surv>,
    /// `sad` の打ち切りの上限の控え (bar のビット列、上限)。
    difference_cache: Option<(u64, Option<u64>)>,
    /// `pixel_rms` の打ち切りの上限の控え (bar のビット列、上限)。
    rms_cache: Option<(u64, Option<RmsLimits>)>,
}

/// `pixel_rms` の窓がキー `bar` に届きうる上限 ([`RmsLimits::of`])。同じ `bar` の間は控えを返す
/// (二分探索をやり直さない)。控えは 1 回の探索の中だけで使う ([`Scratch`] は探索ごとに作る)。
fn rms_limits(scr: &mut Scratch, ts: &TStats, bar: f64) -> Option<RmsLimits> {
    match scr.rms_cache {
        Some((bits, limits)) if bits == bar.to_bits() => limits,
        _ => {
            let limits = RmsLimits::of(ts, bar);
            scr.rms_cache = Some((bar.to_bits(), limits));
            limits
        }
    }
}

/// 出力の範囲をタイルに分ける。直列のときは負荷を分ける必要がないので、行をなるべくまとめる。
fn make_tiles(nx: usize, ny: usize, threads: usize) -> Vec<Tile> {
    let cols = nx.div_ceil(TILE_W).max(1);
    let rows = if threads <= 1 {
        1
    } else {
        (4 * threads).div_ceil(cols)
    };
    let tile_h = ny.div_ceil(rows).clamp(TILE_H_MIN, TILE_H_MAX);
    let mut tiles = Vec::new();
    let mut ys = 0;
    while ys < ny {
        let th = tile_h.min(ny - ys);
        let mut xs = 0;
        while xs < nx {
            let tw = TILE_W.min(nx - xs);
            tiles.push(Tile {
                xs,
                ys,
                tw,
                th,
                last_top: None,
            });
            xs += tw;
        }
        ys += th;
    }
    tiles
}

/// `Map` の出力 (行優先、幅 `nx`) を、タイルごとの部分に分ける。`parts[i]` がタイル `i` の分。
/// タイルどうしは重ならないので、別々のスレッドで書ける。
///
/// 帯 (同じ ys のタイルの並び) が 1 枚だけなら、帯をそのまま渡す。行の切れ端に分けるのは横に分けた
/// 帯だけ (切れ端の参照は 1 本 16 バイトなので、幅の狭い出力を行ごとに分けると出力より大きくなる)。
fn split_map<'m>(map: &'m mut [f32], nx: usize, tiles: &[Tile]) -> Vec<MapPart<'m>> {
    let mut parts = Vec::with_capacity(tiles.len());
    let mut rest = map;
    // タイルは帯ごとに、左から隙間なく並ぶ ([`make_tiles`])
    let mut i = 0;
    while i < tiles.len() {
        let band = &tiles[i..];
        let n = band.iter().take_while(|t| t.ys == band[0].ys).count();
        let th = band[0].th;
        let (lines, tail) = std::mem::take(&mut rest).split_at_mut(th * nx);
        rest = tail;
        if n == 1 {
            debug_assert_eq!(band[0].tw, nx);
            parts.push(MapPart::Band(lines));
        } else {
            let mut rows: Vec<Vec<&'m mut [f32]>> =
                (0..n).map(|_| Vec::with_capacity(th)).collect();
            for mut line in lines.chunks_exact_mut(nx) {
                for (k, t) in band[..n].iter().enumerate() {
                    debug_assert_eq!(t.xs + line.len(), nx);
                    let (seg, r) = std::mem::take(&mut line).split_at_mut(t.tw);
                    rows[k].push(seg);
                    line = r;
                }
                debug_assert!(line.is_empty());
            }
            parts.extend(rows.into_iter().map(MapPart::Rows));
        }
        i += n;
    }
    debug_assert!(rest.is_empty());
    parts
}

/// タイルを並列に処理する。`collect` は `Best` の枝刈りの 1 段目 (上界を求めて候補を残すだけ)。
/// `maps` は `Map` のときの、タイルごとの出力の部分 ([`split_map`])。
fn run_tiles(
    job: &Job,
    bar: &AtomicKey,
    tiles: &[Tile],
    collect: bool,
    maps: Option<Vec<MapPart<'_>>>,
) -> Result<Vec<TileOut>> {
    // このスレッドが順に処理し、プールの手の空いたスレッドが加わる。プールがほかの計算でふさがっていても、
    // 順番を待たずに進むので、期限と中断に応じられる。仕事を分けられないときは、このスレッドだけで済む。
    let helpers = parallel::thread_count_hint(Parallelism::Auto)
        .min(tiles.len())
        .saturating_sub(1);
    let parts = maps
        .into_iter()
        .flatten()
        .chain(std::iter::repeat_with(|| MapPart::Off));
    let queue = Mutex::new(tiles.iter().zip(parts).enumerate());
    let results = Mutex::new(Vec::with_capacity(tiles.len()));
    parallel::assist(helpers, || {
        let mut scr = Scratch::default();
        loop {
            if job.budget.is_some_and(Budget::spent) {
                break;
            }
            let next = lock(&queue).next();
            let Some((i, (&tile, part))) = next else {
                break;
            };
            let out = process(job, bar, &mut scr, tile, collect, part);
            lock(&results).push((i, out));
        }
    });
    let mut results = results.into_inner().unwrap_or_else(PoisonError::into_inner);
    results.sort_unstable_by_key(|&(i, _)| i);
    results.into_iter().map(|(_, out)| out).collect()
}

/// 錠を取る。タイルの処理は錠の外で呼ぶので、錠を持ったままパニックすることは無い。
fn lock<T>(shared: &Mutex<T>) -> MutexGuard<'_, T> {
    shared.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `Best` の枝刈り。
///
/// 1 段目で全タイルの上界を求め、タイルごとに上界の大きい候補を [`TOP_K`] 件残す。2 段目で全タイルの候補を
/// 上界の大きい順に評価して暫定の最良を上げる。3 段目で、残さなかった位置の上界が暫定の最良に届くタイルだけを、
/// 上げた暫定の最良で処理し直す。一致する箇所があれば、2 段目のはじめの数件で暫定の最良が上がりきる。
fn run_best_pruned(job: &Job, bar: &AtomicKey, tiles: &[Tile]) -> Result<(Option<Cand>, Counts)> {
    let first = run_tiles(job, bar, tiles, true, None)?;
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
        if let Some(score) = eval_int::<u8>(job, x, y, &v.s, v.q, u64::MAX, &mut counts.simd) {
            let key = key_of(job.metric, score);
            if job.thr_key.is_none_or(|t| key >= t) {
                // この経路は積和の指標だけなので、同点を決める値は 0
                let c = Cand {
                    key,
                    score,
                    tie: Tie::ZERO,
                    x: v.x,
                    y: v.y,
                    tpl: job.tpl,
                };
                if offer_best(&mut best, c) {
                    bar.fetch_max(key);
                }
            }
        }
    }
    // 残さなかった位置が暫定の最良に届くタイルだけを処理し直す。最良と同点にしか届かず、
    // タイルの全位置が最良より後ろなら、同点でも負けるので飛ばす
    let lead = best.map(|b| (b.key, b.y as usize, b.x as usize));
    if best.is_none()
        && let Some(budget) = job.budget
    {
        let passing: u64 = first.iter().map(|t| t.passing).sum();
        if passing >= budget.limit {
            budget.used.store(passing, Ordering::Relaxed);
            return Ok((None, counts));
        }
    }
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
        .map(|t| Tile {
            last_top: t.top.iter().max_by(|a, b| surv_order(a, b)).map(Surv::rank),
            ..t.tile
        })
        .collect();
    let job3 = Job { lead, ..*job };
    for t in run_tiles(&job3, bar, &again, false, None)? {
        counts.evaluated += t.counts.evaluated;
        counts.simd = counts.simd.max(t.counts.simd);
        for c in t.cands {
            offer_best(&mut best, c);
        }
    }
    counts.pruned = counts.positions - counts.evaluated;
    Ok((best, counts))
}

/// 直接積和の数を複数のタイルで共有する。上限到達時は途中結果を捨てる。
pub(crate) struct Budget {
    used: AtomicU64,
    limit: u64,
}

impl Budget {
    fn spent(&self) -> bool {
        self.used.load(Ordering::Relaxed) >= self.limit
    }

    fn consume(&self, n: u64) -> bool {
        self.used.fetch_add(n, Ordering::Relaxed) + n >= self.limit
    }
}

pub(crate) fn run(job: &Job, auto: bool) -> Result<Outcome> {
    let nx = job.img.width() as usize - job.prep.w + 1;
    let ny = job.img.height() as usize - job.prep.h + 1;
    if auto && let Some(fft) = fft::Plan::choose(job, nx, ny) {
        if job.route == Route::Direct {
            return fft.run(job, nx, ny);
        }
        let budget = Budget {
            used: AtomicU64::new(0),
            limit: fft.windows,
        };
        let out = search_tiles(
            &Job {
                budget: Some(&budget),
                ..*job
            },
            nx,
            ny,
        )?;
        if !budget.spent() {
            return Ok(out);
        }
        let bounded = out.counts.bounded;
        drop(out);
        let mut full = fft.run(job, nx, ny)?;
        full.counts.bounded = bounded;
        return Ok(full);
    }
    search_tiles(job, nx, ny)
}

fn search_tiles(job: &Job, nx: usize, ny: usize) -> Result<Outcome> {
    // 出力が 1 タイルに収まるなら、分割する前に走査順で最初の完全一致を探せる。
    // 完全一致のスコアは 1、差の二乗和は 0 なので、この位置に勝つ候補はない。
    let p = job.prep;
    if job.mode == Mode::Best
        && job.route == Route::Direct
        && matches!(job.metric, Metric::Pixel | Metric::PixelRms)
        && job.thr_key.is_none_or(|key| key <= 1.0)
        && p.sample == SampleType::U8
        && !p.masked
        && p.m() <= 256
        && nx <= TILE_W
        && ny <= TILE_H_MAX
        && nx * ny >= TILE_W
    {
        let hit = match p.cpp {
            1 => first_exact::<1>(job, nx, ny)?,
            2 => first_exact::<2>(job, nx, ny)?,
            3 => first_exact::<3>(job, nx, ny)?,
            4 => first_exact::<4>(job, nx, ny)?,
            _ => None,
        };
        if let Some((x, y)) = hit {
            let positions = (nx * ny) as u64;
            return Ok(Outcome {
                cands: vec![Cand {
                    key: 1.0,
                    score: 1.0,
                    tie: mean_square(0, &p.ts),
                    x: x as u32,
                    y: y as u32,
                    tpl: job.tpl,
                }],
                counts: Counts {
                    positions,
                    evaluated: 1,
                    pruned: positions - 1,
                    simd: Some(SimdLevel::Scalar),
                    ..Counts::default()
                },
                map: None,
            });
        }
    }
    let bar = AtomicKey::new(job.thr_key.unwrap_or(f64::NEG_INFINITY));
    let tiles = make_tiles(nx, ny, parallel::thread_count_hint(Parallelism::Auto));
    let mut out = Outcome::default();
    if job.mode == Mode::Map {
        let mut buf = ImageBuf::new(
            nx as u32,
            ny as u32,
            PixelFormat::new(SampleType::F32, Layout::Gray),
        )?;
        let mut view = buf.typed_mut::<f32>()?;
        let maps = split_map(view.samples_mut(), nx, &tiles);
        for t in run_tiles(job, &bar, &tiles, false, Some(maps))? {
            out.counts.add(&t.counts);
        }
        out.map = Some(buf);
        return Ok(out);
    }
    if job.mode == Mode::Best && job.route == Route::Pruned {
        let (best, counts) = run_best_pruned(job, &bar, &tiles)?;
        out.cands = best.into_iter().collect();
        out.counts = counts;
        return Ok(out);
    }
    let mut best: Option<Cand> = None;
    let mut cands = job.mode.candidates();
    for t in run_tiles(job, &bar, &tiles, false, None)? {
        out.counts.add(&t.counts);
        if job.mode == Mode::Best {
            for c in t.cands {
                offer_best(&mut best, c);
            }
        } else {
            cands.merge(t.cands, job.stop)?;
        }
    }
    out.cands = if job.mode == Mode::Best {
        best.into_iter().collect()
    } else {
        cands.into_vec()
    };
    Ok(out)
}

fn process(
    job: &Job,
    bar: &AtomicKey,
    scr: &mut Scratch,
    t: Tile,
    collect: bool,
    part: MapPart<'_>,
) -> Result<TileOut> {
    job.check()?;
    match job.prep.sample {
        SampleType::U8 => tile_int::<u8>(job, bar, scr, t, collect, part),
        SampleType::U16 => tile_int::<u16>(job, bar, scr, t, collect, part),
        SampleType::F32 => tile_float(job, bar, t, part),
    }
}

impl Surv {
    fn rank(&self) -> (f64, u32, u32) {
        (self.key, self.y, self.x)
    }

    /// 上界の大きい順。同じなら位置の順 (y → x)。
    fn cmp_rank(&self, (key, y, x): (f64, u32, u32)) -> std::cmp::Ordering {
        key.total_cmp(&self.key)
            .then(self.y.cmp(&y))
            .then(self.x.cmp(&x))
    }
}

fn surv_order(a: &Surv, b: &Surv) -> std::cmp::Ordering {
    a.cmp_rank(b.rank())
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

/// 採否を決めて結果に入れる。`Map` では出力の画像のタイルの部分に直接書く。
struct Sink<'a, 'm> {
    job: &'a Job<'a>,
    bar: &'a AtomicKey,
    best: Option<Cand>,
    cands: Candidates,
    candidates: u64,
    part: MapPart<'m>,
    xs: usize,
    ys: usize,
    tw: usize,
}

impl<'a, 'm> Sink<'a, 'm> {
    fn new(job: &'a Job<'a>, bar: &'a AtomicKey, t: Tile, part: MapPart<'m>) -> Sink<'a, 'm> {
        debug_assert!(match &part {
            MapPart::Off => job.mode != Mode::Map,
            MapPart::Band(b) => job.mode == Mode::Map && b.len() == t.th * t.tw,
            MapPart::Rows(r) => {
                job.mode == Mode::Map && r.len() == t.th && r.iter().all(|s| s.len() == t.tw)
            }
        });
        Sink {
            job,
            bar,
            best: None,
            cands: job.mode.candidates(),
            candidates: 0,
            part,
            xs: t.xs,
            ys: t.ys,
            tw: t.tw,
        }
    }

    #[inline]
    fn put(&mut self, x: usize, y: usize, score: f64) {
        self.offer(x, y, score, None);
    }

    /// [`Sink::put`] と同じ。`pixel` と `pixel_rms` の同点を決める値 (差の二乗の平均) を呼び出し側が
    /// 持っているときに使う。
    #[inline]
    fn put_tied(&mut self, x: usize, y: usize, score: f64, tie: Tie) {
        self.offer(x, y, score, Some(tie));
    }

    /// このスコアの位置が、結果に入りうるかどうか (`Best` と `All` のとき)。しきい値に届かない位置と、
    /// `Best` でこのタイルの暫定の最良よりスコアが低い位置 (同点を決める値によらず負ける) は入らない。
    #[inline]
    fn wants(&self, score: f64) -> bool {
        let key = key_of(self.job.metric, score);
        self.job.thr_key.is_none_or(|t| key >= t)
            && !(self.job.mode == Mode::Best && self.best.is_some_and(|b| key < b.key))
    }

    /// 出力の行 `y` のうち、このタイルが書き込む部分。
    #[inline]
    fn map_row(&mut self, y: usize) -> &mut [f32] {
        let yy = y - self.ys;
        match &mut self.part {
            MapPart::Band(b) => &mut b[yy * self.tw..(yy + 1) * self.tw],
            MapPart::Rows(r) => r[yy],
            MapPart::Off => unreachable!("a map tile always has its part of the map"),
        }
    }

    /// 位置 (x, y) のスコアを受け取る。`tie` は `pixel` と `pixel_rms` の同点を決める値で、`None` なら要る
    /// ときにここで求める (結果に入りえない位置では求めない。[`Sink::wants`])。
    #[inline]
    fn offer(&mut self, x: usize, y: usize, score: f64, tie: Option<Tie>) {
        match self.job.mode {
            Mode::Map => {
                let xx = x - self.xs;
                self.map_row(y)[xx] = score as f32;
            }
            Mode::Best | Mode::All { .. } => {
                if !self.wants(score) {
                    return;
                }
                let key = key_of(self.job.metric, score);
                if let Mode::All { .. } = self.job.mode {
                    self.candidates += 1;
                    if !self.cands.may_keep(key) {
                        return;
                    }
                }
                let tie = match (self.job.metric, tie) {
                    (Metric::Pixel | Metric::PixelRms, Some(tie)) => tie,
                    (Metric::Pixel | Metric::PixelRms, None) => mean_square_at(self.job, x, y),
                    _ => Tie::ZERO,
                };
                let c = Cand {
                    key,
                    score,
                    tie,
                    x: x as u32,
                    y: y as u32,
                    tpl: self.job.tpl,
                };
                if self.job.mode == Mode::Best {
                    if offer_best(&mut self.best, c) {
                        self.bar.fetch_max(key);
                    }
                } else {
                    self.cands.push(c);
                }
            }
        }
    }

    fn finish(mut self, tile: Tile, mut counts: Counts) -> TileOut {
        if let Some(b) = self.best.take() {
            self.cands.push(b);
        }
        counts.candidates = self.candidates;
        TileOut {
            passing: 0,
            tile,
            cands: self.cands.into_vec(),
            counts,
            top: Vec::new(),
            rest: f64::NEG_INFINITY,
        }
    }
}

/// 整数のサンプルに対する、窓全体のカーネルの呼び分け。`x0` は窓の左上の要素の位置。
trait Elem: IntSample {
    fn window_level(job: &Job) -> SimdLevel;
    fn template(prep: &Prepared) -> &[Self];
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
    fn window_level(job: &Job) -> SimdLevel {
        job.kernels.level
    }
    fn template(prep: &Prepared) -> &[Self] {
        &prep.t8
    }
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
    fn window_level(_: &Job) -> SimdLevel {
        SimdLevel::Scalar
    }
    fn template(prep: &Prepared) -> &[Self] {
        &prep.t16
    }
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

/// 値の最大 (空なら負の無限大)。8 個の独立な最大を並べて、ベクトル化しやすくする。
fn max_of(v: &[f64]) -> f64 {
    let mut acc = [f64::NEG_INFINITY; 8];
    let (chunks, tail) = v.as_chunks::<8>();
    for c in chunks {
        for i in 0..8 {
            acc[i] = acc[i].max(c[i]);
        }
    }
    tail.iter()
        .chain(&acc)
        .fold(f64::NEG_INFINITY, |m, &x| m.max(x))
}

/// 窓の中の、要素の差の絶対値の最大。差が `limit` を超える要素があれば、そこで打ち切って `None`。
/// `x0` は窓の左上の要素の位置。マスクがあれば、マスクの内側の画素の、照合するチャネルだけを見る。
#[inline]
fn max_diff_win<S: Elem>(job: &Job<'_>, x0: usize, y: usize, limit: u64) -> Option<u64> {
    let prep = job.prep;
    let mut largest = 0;
    // テンプレートと行の長さは、マスクなしとマスクつきの走査がそれぞれ取る。先にまとめて取ると、両方の走査に
    // またがって生きる値になり、内側のループでテンプレートの位置をスタックから読み直すコードになる
    if prep.bmask.is_none() {
        let row_len = prep.row_len();
        for (dy, target) in S::template(prep).chunks_exact(row_len).enumerate() {
            let row = &S::row(job.img, y + dy)[x0..x0 + row_len];
            for (&a, &b) in row.iter().zip(target) {
                let diff = a.get().abs_diff(b.get());
                if diff > limit {
                    return None;
                }
                largest = largest.max(diff);
            }
        }
        return Some(largest);
    }
    let template = S::template(prep);
    let row_len = prep.row_len();
    for (dy, runs) in prep.runs.iter().enumerate() {
        let row = S::row(job.img, y + dy);
        for &(left, right) in runs {
            for dx in left..right {
                for &channel in &prep.act {
                    let k = dx * prep.cpp + channel;
                    let diff = row[x0 + k].get().abs_diff(template[dy * row_len + k].get());
                    if diff > limit {
                        return None;
                    }
                    largest = largest.max(diff);
                }
            }
        }
    }
    Some(largest)
}

/// 窓の中の、要素の差の二乗和。[`max_diff_win`] と同じ要素 (マスクがあれば、マスクの内側の画素の、
/// 照合するチャネル) を足す。`x0` は窓の左上の要素の位置。
fn sq_diff_win<S: Elem>(job: &Job<'_>, x0: usize, y: usize) -> u64 {
    let prep = job.prep;
    let square = |a: S, b: S| {
        let diff = a.get().abs_diff(b.get());
        diff * diff
    };
    let row_len = prep.row_len();
    let template = S::template(prep);
    if prep.bmask.is_none() {
        let mut total = 0;
        for (dy, target) in template.chunks_exact(row_len).enumerate() {
            let row = &S::row(job.img, y + dy)[x0..x0 + row_len];
            total += row
                .iter()
                .zip(target)
                .map(|(&a, &b)| square(a, b))
                .sum::<u64>();
        }
        return total;
    }
    let mut total = 0;
    for (dy, runs) in prep.runs.iter().enumerate() {
        let row = S::row(job.img, y + dy);
        for &(left, right) in runs {
            for dx in left..right {
                for &channel in &prep.act {
                    let k = dx * prep.cpp + channel;
                    total += square(row[x0 + k], template[dy * row_len + k]);
                }
            }
        }
    }
    total
}

/// 位置 (x, y) の、`pixel` と `pixel_rms` の同点を決める値 (差の二乗の平均)。整数の画像だけ (`f32` の
/// 画像は、スコアと一緒に求めた値を [`Sink::put_tied`] に渡す)。基準実装の経路では、基準実装の計算を使う。
fn mean_square_at(job: &Job, x: usize, y: usize) -> Tie {
    let prep = job.prep;
    if job.route == Route::Reference {
        return reference::mean_square_at(job.img, prep, x, y);
    }
    let x0 = x * prep.cpp;
    let ssd = match prep.sample {
        SampleType::U8 => sq_diff_win::<u8>(job, x0, y),
        SampleType::U16 => sq_diff_win::<u16>(job, x0, y),
        SampleType::F32 => unreachable!("float tiles pass the value they already have"),
    };
    mean_square(ssd, &prep.ts)
}

/// 位置 (x, y) を厳密に評価する。`s` はチャネルごとの窓の和、`q` は二乗和の全チャネルの合計
/// (積和の指標のときだけ使う)。差 (`sad`・`sad_normed` は差の絶対値の和、`pixel` は要素の差の最大) が
/// `difference_limit` を超えた時点で打ち切ったら `None`。
#[inline]
fn eval_int<S: Elem>(
    job: &Job,
    x: usize,
    y: usize,
    s: &[u64; MAX_C],
    q: u64,
    difference_limit: u64,
    used: &mut Option<SimdLevel>,
) -> Option<f64> {
    let prep = job.prep;
    let x0 = x * prep.cpp;
    // 差による打ち切りでも、この窓の実装を使ったことを記録する。
    *used = Some(if job.metric == Metric::Pixel {
        SimdLevel::Scalar
    } else {
        S::window_level(job)
    });
    match job.metric {
        Metric::Sad | Metric::SadNormed => {
            S::sad_win(job, x0, y, difference_limit).map(|sad| sad_score(job.metric, sad, &prep.ts))
        }
        Metric::Pixel => max_diff_win::<S>(job, x0, y, difference_limit)
            .map(|diff| pixel_score(diff, prep.ts.max)),
        Metric::PixelRms => unreachable!("pixel_rms windows are evaluated by eval_rms"),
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

/// キーが `bar` に届く、差の最大 (`sad`・`sad_normed` は差の絶対値の和、`pixel` は要素の差の最大)。
/// どの差でも届くなら `u64::MAX`、差が 0 でも届かないなら `None`。
fn difference_limit(metric: Metric, ts: &TStats, bar: f64) -> Option<u64> {
    if bar == f64::NEG_INFINITY {
        return Some(u64::MAX);
    }
    let ok = |difference: u64| {
        let score = if metric == Metric::Pixel {
            pixel_score(difference, ts.max)
        } else {
            sad_score(metric, difference, ts)
        };
        key_of(metric, score) >= bar
    };
    let max_difference = if metric == Metric::Pixel {
        ts.max
    } else {
        ts.max * ts.m * ts.c as u64
    };
    if !ok(0) {
        return None;
    }
    if ok(max_difference) {
        return Some(u64::MAX);
    }
    // ok(lo) かつ !ok(hi) を保つ二分探索 (キーは差について単調に減る)
    let (mut lo, mut hi) = (0u64, max_difference);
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

/// `pixel_rms` の窓を捨てる上限。要素の差の最大が `diff` を超え、かつ差の二乗和が `squares` を超える窓は、
/// キーに届かない ([`pixel_rms_score`] は、[`pixel_score`] と [`rms_side_score`] の大きいほうを超えない
/// ので)。どちらかが上限以内の窓は、スコアを計算してから決める (上限以内でも、キーに届くとは限らない)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RmsLimits {
    diff: u64,
    squares: u64,
    /// 窓の 1 行目の先頭の 16 要素の、差の絶対値の和の上限 ([`head_sum_limit`])。
    wide: u64,
    /// 同じく、先頭の 8 要素の和の上限。
    narrow: u64,
}

impl RmsLimits {
    /// どの窓も捨てない。
    const NONE: RmsLimits = RmsLimits {
        diff: u64::MAX,
        squares: u64::MAX,
        wide: u64::MAX,
        narrow: u64::MAX,
    };

    /// 要素の差の最大の上限 `diff` と、差の二乗和の上限 `squares` から作る。
    fn new(diff: u64, squares: u64) -> RmsLimits {
        RmsLimits {
            diff,
            squares,
            wide: head_sum_limit(diff, squares, 16),
            narrow: head_sum_limit(diff, squares, 8),
        }
    }

    /// キーが `bar` に届きうる窓の上限。どの窓も届かないなら `None`。
    fn of(ts: &TStats, bar: f64) -> Option<RmsLimits> {
        Some(RmsLimits::new(
            difference_limit(Metric::Pixel, ts, bar)?,
            squares_limit(ts, bar)?,
        ))
    }

    /// 要素の差の最大 `diff` と差の二乗和 `squares` が、どちらも上限を超えているか。窓の一部だけの値
    /// (どちらも、要素を足すほど大きくなる) で超えていれば、窓全体でも超える。
    #[inline]
    fn exclude(self, diff: u64, squares: u64) -> bool {
        diff > self.diff && squares > self.squares
    }

    /// 要素の差の最大がこの値を超える窓は、二乗和を求めなくても捨てられる。差の二乗和は、最大の差の
    /// 二乗以上なので、最大の差が `squares` の平方根 (切り捨て) を超えれば、二乗和も上限を超える。
    #[inline]
    fn reach(self) -> u64 {
        self.diff.max(self.squares.isqrt())
    }
}

/// 窓の中の `count` 個の要素の、差の絶対値の和の上限。和がこれを超える窓は、要素の差の最大が `diff` を
/// 超え、差の二乗和も `squares` を超える ([`RmsLimits::exclude`] が成り立つ)。
///
/// `count` 個の要素の差の絶対値の和を A とすると、その中の最大の差は A / count 以上で、二乗和は
/// A² / count 以上 (コーシー・シュワルツの不等式)。だから `A > count × diff` かつ `A² > count × squares`
/// なら、どちらの上限も超える。返すのは、この 2 つをまとめた `max(count × diff, ⌊√(count × squares)⌋)`。
/// その `count` 個の差がすべて同じなら、その `count` 個だけで求めた最大の差と二乗和を
/// [`RmsLimits::exclude`] に渡したときと、ちょうど同じ判定になる。差が少数の要素に集まっていると
/// 捨てられないことがあり、そういう窓は行ごとの判定に進む。
fn head_sum_limit(diff: u64, squares: u64, count: u64) -> u64 {
    count
        .saturating_mul(diff)
        .max(count.saturating_mul(squares).isqrt())
}

/// 全画素を照合する `u8` のテンプレートの、1 行目の先頭の要素。`pixel_rms` の探索が、窓の全体を読む前に、
/// 窓の 1 行目の先頭との差の絶対値の和だけで窓を捨てられるかを確かめるのに使う ([`head_sum_limit`])。
#[derive(Clone, Copy)]
enum Head<'a> {
    /// 1 行が 16 要素以上のテンプレートの、先頭の 16 要素。
    Wide(&'a [u8; 16]),
    /// 1 行が 8 要素以上 16 要素未満のテンプレートの、先頭の 8 要素。
    Narrow(&'a [u8; 8]),
    /// 1 行が 8 要素に満たない。先頭の要素では確かめない。
    Short,
}

impl<'a> Head<'a> {
    #[inline]
    fn of(prep: &'a Prepared) -> Head<'a> {
        let row_len = prep.row_len();
        if row_len >= 16
            && let Some(head) = prep.t8.first_chunk()
        {
            Head::Wide(head)
        } else if row_len >= 8
            && let Some(head) = prep.t8.first_chunk()
        {
            Head::Narrow(head)
        } else {
            Head::Short
        }
    }

    /// 窓の 1 行目 `row` (窓の左端から右) の先頭だけで、この窓を捨てられるか。
    #[inline(always)]
    fn excludes(self, row: &[u8], limits: RmsLimits, mask: Option<&[u8]>) -> bool {
        match self {
            Head::Wide(head) => u64::from(kernels::sad_head(row, head, mask)) > limits.wide,
            Head::Narrow(head) => u64::from(kernels::sad_head(row, head, mask)) > limits.narrow,
            Head::Short => false,
        }
    }
}

/// [`rms_side_score`] がキー `bar` に届く、差の二乗和の最大。どの二乗和でも届くなら `u64::MAX`、
/// 二乗和が 0 でも届かないなら `None` ([`difference_limit`] と同じ決め方で、同じ演算の順のスコアを
/// 二分探索する。逆算した実数を切り捨てない)。
fn squares_limit(ts: &TStats, bar: f64) -> Option<u64> {
    if bar == f64::NEG_INFINITY {
        return Some(u64::MAX);
    }
    let ok = |squares: u64| rms_side_score(squares, ts) >= bar;
    let largest = ts.m * ts.c as u64 * ts.max * ts.max;
    if !ok(0) {
        return None;
    }
    if ok(largest) {
        return Some(u64::MAX);
    }
    // ok(lo) かつ !ok(hi) を保つ二分探索 (スコアは二乗和について単調に減る)
    let (mut lo, mut hi) = (0u64, largest);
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

/// 窓の中の、要素の差の絶対値の最大と、差の二乗和 (`pixel_rms` 用。整数の画像のどの形式でも使える)。
/// [`max_diff_win`] と同じ要素を見る。行ごとに確かめて、最大も二乗和も `limits` を超えていたら、
/// キーに届かないので打ち切って `None`。
fn max_squares_any<S: Elem>(
    job: &Job<'_>,
    x0: usize,
    y: usize,
    limits: RmsLimits,
) -> Option<(u64, u64)> {
    let prep = job.prep;
    let row_len = prep.row_len();
    let template = S::template(prep);
    let (mut largest, mut total) = (0u64, 0u64);
    for dy in 0..prep.h {
        let row = &S::row(job.img, y + dy)[x0..x0 + row_len];
        let target = &template[dy * row_len..(dy + 1) * row_len];
        if prep.bmask.is_none() {
            for (&a, &b) in row.iter().zip(target) {
                let diff = a.get().abs_diff(b.get());
                largest = largest.max(diff);
                total += diff * diff;
            }
        } else {
            for &(left, right) in &prep.runs[dy] {
                for dx in left..right {
                    for &channel in &prep.act {
                        let k = dx * prep.cpp + channel;
                        let diff = row[k].get().abs_diff(target[k].get());
                        largest = largest.max(diff);
                        total += diff * diff;
                    }
                }
            }
        }
        if limits.exclude(largest, total) {
            return None;
        }
    }
    Some((largest, total))
}

/// `pixel_rms` の位置 (x, y) を評価して、スコアと同点を決める値を返す。`limits` を両方超えた窓は `None`。
/// 全画素を照合する `u8` は、行ごとにまとめて計算するカーネルを使う。その前に、1 行目の先頭だけで捨てられる
/// 窓を捨てる ([`Head`])。
#[inline]
fn eval_rms<S: Elem>(job: &Job<'_>, x: usize, y: usize, limits: RmsLimits) -> Option<(f64, Tie)> {
    let prep = job.prep;
    let x0 = x * prep.cpp;
    let (diff, squares) = if prep.sample == SampleType::U8 && !prep.masked {
        let window = win_u8(job, x0, y);
        if Head::of(prep).excludes(window.img, limits, window.mask) {
            return None;
        }
        let limit = limits.diff.min(255) as u8;
        let (diff, squares) = if window.mask.is_some() {
            kernels::max_squares_win_both::<true>(&window, limit, limits.squares)?
        } else {
            kernels::max_squares_win_both::<false>(&window, limit, limits.squares)?
        };
        (u64::from(diff), squares)
    } else {
        max_squares_any::<S>(job, x0, y, limits)?
    };
    Some((
        pixel_rms_score(diff, squares, &prep.ts),
        mean_square(squares, &prep.ts),
    ))
}

/// 画素の先頭から照合するチャネル数。GrayA と RGBA・BGRA は末尾のアルファを除く。
const fn color_channels(cpp: usize) -> usize {
    match cpp {
        2 | 4 => cpp - 1,
        _ => cpp,
    }
}

/// 出力の行 `y` の、`x` から並ぶ `errors.len()` 個の位置について、要素の差の絶対値の最大を `errors` に
/// 入れる (`errors` の初期値との最大を取る)。隣り合う位置をまとめて比べ、内側のループを SIMD にしやすくする。
/// `template` はテンプレート全体、連続する数行、または 1 行の一部。画像の位置 (x, y) はその先頭に合わせる。
fn pixel_row_u8<const C: usize>(job: &Job, x: usize, y: usize, template: &[u8], errors: &mut [u8]) {
    let p = job.prep;
    // カラーはチャネルごとの最大差を最後にまとめる。画素を分解せず、画像の並びのまま
    // 16 画素ずつ差を取り、アルファの差は集計から除く。端の余りは直接 errors に集計する。
    let mut peaks = [[0u8; C]; TILE_W];
    let full = if C >= 3 { errors.len() / 16 * 16 } else { 0 };
    let peaks = &mut peaks[..full];
    for (dy, template_row) in template.chunks(p.row_len()).enumerate() {
        let row = job.img.row((y + dy) as u32);
        for (dx, color) in template_row.as_chunks::<C>().0.iter().enumerate() {
            let start = (x + dx) * C;
            let pixels = row[start..start + errors.len() * C].as_chunks::<C>().0;
            if C >= 3 {
                let colors = [*color; 16];
                for (block, samples) in peaks
                    .as_chunks_mut::<16>()
                    .0
                    .iter_mut()
                    .zip(pixels.as_chunks::<16>().0)
                {
                    let block = block.as_flattened_mut();
                    let samples = samples.as_flattened();
                    for i in 0..16 * C {
                        block[i] = block[i].max(colors.as_flattened()[i].abs_diff(samples[i]));
                    }
                }
            }
            for (worst, sample) in errors[full..].iter_mut().zip(&pixels[full..]) {
                for c in 0..color_channels(C) {
                    *worst = (*worst).max(color[c].abs_diff(sample[c]));
                }
            }
        }
    }
    for (worst, channels) in errors.iter_mut().zip(peaks) {
        for &diff in &channels[..color_channels(C)] {
            *worst = (*worst).max(diff);
        }
    }
}

/// 出力の行 `y` の、`x` から並ぶ `sums.len()` 個の位置について、要素の差の二乗和を `sums` に足す。
/// [`pixel_row_u8`] と同じ並べ方で、隣り合う位置をまとめて計算する。1 位置の和は `u32` に収まること
/// (要素数の上限は [`pixel_map_row_u8`] で確認する)。
fn squares_row_u8<const C: usize>(job: &Job, x: usize, y: usize, sums: &mut [u32]) {
    let p = job.prep;
    for (dy, template_row) in p.t8.chunks_exact(p.row_len()).enumerate() {
        let row = job.img.row((y + dy) as u32);
        for (dx, color) in template_row.as_chunks::<C>().0.iter().enumerate() {
            let start = (x + dx) * C;
            let pixels = row[start..start + sums.len() * C].as_chunks::<C>().0;
            for (total, sample) in sums.iter_mut().zip(pixels) {
                for c in 0..color_channels(C) {
                    let diff = u32::from(color[c].abs_diff(sample[c]));
                    *total += diff * diff;
                }
            }
        }
    }
}

/// 先頭と末尾の画素が一致した窓だけを行ごとに比べる。平坦な画像で同じ窓を何度も読むのを防ぐため、
/// 行の比較に使う画素数が探索位置の数を超えたら通常の探索に戻す。
fn first_exact<const C: usize>(job: &Job, nx: usize, ny: usize) -> Result<Option<(usize, usize)>> {
    let p = job.prep;
    let colors = color_channels(C);
    let first = &p.t8[..colors];
    let last = &p.t8[p.t8.len() - C..][..colors];
    let tail = p.row_len() - C;
    let mut remaining = nx * ny;
    for y in 0..ny {
        job.check()?;
        let a = job.img.row(y as u32)[..nx * C].as_chunks::<C>().0;
        let b = job.img.row((y + p.h - 1) as u32)[tail..tail + nx * C]
            .as_chunks::<C>()
            .0;
        for (x, (left, right)) in a.iter().zip(b).enumerate() {
            if &left[..colors] != first || &right[..colors] != last {
                continue;
            }
            let w = win_u8(job, x * C, y);
            let mut rows = w.img.chunks(w.stride).zip(w.tpl.chunks_exact(w.rl));
            if rows.all(|(row, target)| {
                remaining = remaining.saturating_sub(p.w);
                if colors == C {
                    row[..w.rl] == *target
                } else {
                    row[..w.rl]
                        .as_chunks::<C>()
                        .0
                        .iter()
                        .zip(target.as_chunks::<C>().0)
                        .all(|(a, b)| a[..colors] == b[..colors])
                }
            }) {
                return Ok(Some((x, y)));
            }
            if remaining == 0 {
                return Ok(None);
            }
        }
    }
    Ok(None)
}

/// 5 画素以上の 8 ビット画像の全画素を照合し、最良の位置 (最大の要素差が最も小さく、同じ差の中では差の
/// 二乗和が最も小さい、走査順で最初の位置) を探す。
///
/// 暫定の最良に勝てない窓は、途中で打ち切る。勝てないのは、最大の差が暫定の最良を超える窓と、
/// 最大の差が同じで二乗和が暫定の最良以上の窓 (このタイルの暫定の最良は、いつも走査順で前にある)。
fn best_pixels_u8<const ALPHA: bool>(
    job: &Job,
    bar: &AtomicKey,
    t: Tile,
    mut sink: Sink<'_, '_>,
) -> Result<TileOut> {
    let Tile { xs, ys, tw, th, .. } = t;
    let prep = job.prep;
    let mut counts = Counts {
        positions: (tw * th) as u64,
        ..Counts::default()
    };
    // 候補になる差の上限と、差がその上限と同じ窓が勝つのに要る二乗和 (これより小さいこと)
    let mut best_limit = u64::MAX;
    let mut enough = u64::MAX;
    let mut shared = f64::NEG_INFINITY;
    'rows: for (yy, cols) in t.row_chunks(job.batch_width()) {
        job.check()?;
        let y = ys + yy;
        // 他のタイルとは同点でも勝てるため、共有の下限は等号を含める。
        let key = bar.load();
        if key > shared {
            let Some(limit) = difference_limit(Metric::Pixel, &prep.ts, key) else {
                break;
            };
            // しきい値か他のタイルの最良で上限が下がったら、その差の窓はこのタイルではまだ比べていない
            if limit < best_limit {
                best_limit = limit;
                enough = u64::MAX;
            }
            shared = key;
        }
        // 両端の要素を先に調べ、残った窓だけを厳密に評価する。
        let row = job.img.row(y as u32);
        let last = job.img.row((y + prep.h - 1) as u32);
        let end = prep.row_len() - 1 - usize::from(ALPHA);
        let tail = prep.t8[prep.t8.len() - 1 - usize::from(ALPHA)];
        for x in xs + cols.start..xs + cols.end {
            let start = x * prep.cpp;
            if u64::from(row[start].abs_diff(prep.t8[0])) > best_limit
                || u64::from(last[start + end].abs_diff(tail)) > best_limit
            {
                continue;
            }
            let limit = best_limit.min(255) as u8;
            let window = win_u8(job, start, y);
            counts.simd = Some(SimdLevel::Scalar);
            if let Some((diff, squares)) = kernels::max_squares_win::<ALPHA>(&window, limit, enough)
            {
                counts.evaluated += 1;
                let score = pixel_score(u64::from(diff), 255);
                sink.put_tied(x, y, score, mean_square(squares, &prep.ts));
                // 差が 0 の位置は二乗和も 0 で、後ろの位置はこれに勝てない
                if diff == 0 {
                    break 'rows;
                }
                best_limit = u64::from(diff);
                enough = squares;
            }
        }
    }
    counts.pruned = counts.positions - counts.evaluated;
    Ok(sink.finish(t, counts))
}

/// [`best_pixels_u8`] の `pixel_rms` の版。5 画素以上の 8 ビット画像の全画素を照合し、スコアが最も高い位置
/// (同じスコアの中では差の二乗の平均が最も小さい、走査順で最初の位置) を探す。
///
/// 暫定の最良のスコアに届かない窓を捨てる。届かないのは、要素の差の最大も、差の二乗和も、そのスコアに
/// 届く上限 ([`RmsLimits`]) を超える窓。先に窓の一部 (1 行目の先頭の 16 要素か 8 要素の、差の絶対値の和
/// ([`Head`])。1 行が 8 要素に満たなければ、両端の 2 要素) だけで確かめ、残った窓は行ごとに確かめる。
/// 上限は、しきい値・ほかのタイルの最良・このタイルの最良が入った共有の下限から決める (等号を含むので、
/// 同じスコアの窓は残り、差の二乗の平均で比べる)。
fn best_pixel_rms_u8<const ALPHA: bool>(
    job: &Job,
    bar: &AtomicKey,
    t: Tile,
    mut sink: Sink<'_, '_>,
) -> Result<TileOut> {
    let Tile { xs, ys, tw, th, .. } = t;
    let prep = job.prep;
    let mut counts = Counts {
        positions: (tw * th) as u64,
        ..Counts::default()
    };
    let mut limits = RmsLimits::NONE;
    let mut shared = f64::NEG_INFINITY;
    let head = Head::of(prep);
    let mask = if ALPHA { prep.bmask.as_deref() } else { None };
    // 共有の下限が上がっていたら、上限を決め直す。どの窓も届かなくなったら `false`
    let refresh = |limits: &mut RmsLimits, shared: &mut f64| {
        let key = bar.load();
        if key > *shared {
            let Some(found) = RmsLimits::of(&prep.ts, key) else {
                return false;
            };
            *limits = found;
            *shared = key;
        }
        true
    };
    'rows: for (yy, cols) in t.row_chunks(job.batch_width()) {
        job.check()?;
        let y = ys + yy;
        if !refresh(&mut limits, &mut shared) {
            break;
        }
        let row = job.img.row(y as u32);
        let last = job.img.row((y + prep.h - 1) as u32);
        let end = prep.row_len() - 1 - usize::from(ALPHA);
        let tail = prep.t8[prep.t8.len() - 1 - usize::from(ALPHA)];
        for x in xs + cols.start..xs + cols.end {
            let start = x * prep.cpp;
            // 窓の一部だけで先に確かめる。1 行目の先頭の 16 要素か 8 要素の、差の絶対値の和。1 行が 8 要素に
            // 満たなければ、両端の 2 要素。二乗和の上限は要素の数に比例するので、2 要素だけでは大きい
            // テンプレートの窓をほとんど捨てられない
            if let Head::Short = head {
                let first = u64::from(row[start].abs_diff(prep.t8[0]));
                let second = u64::from(last[start + end].abs_diff(tail));
                if limits.exclude(first.max(second), first * first + second * second) {
                    continue;
                }
            } else if head.excludes(&row[start..], limits, mask) {
                continue;
            }
            let window = win_u8(job, start, y);
            let limit = limits.diff.min(255) as u8;
            counts.simd = Some(SimdLevel::Scalar);
            let Some((diff, squares)) =
                kernels::max_squares_win_both::<ALPHA>(&window, limit, limits.squares)
            else {
                continue;
            };
            counts.evaluated += 1;
            let score = pixel_rms_score(u64::from(diff), squares, &prep.ts);
            sink.put_tied(x, y, score, mean_square(squares, &prep.ts));
            // 差が 0 の位置はスコアが 1 で、二乗和も 0。後ろの位置はこれに勝てない
            if diff == 0 {
                break 'rows;
            }
            // この候補が暫定の最良になっていれば、共有の下限が上がっている
            if !refresh(&mut limits, &mut shared) {
                break 'rows;
            }
        }
    }
    counts.pruned = counts.positions - counts.evaluated;
    Ok(sink.finish(t, counts))
}

/// 出力の `width` 位置をまとめて比較したまま中断を確かめられるように、テンプレートを分ける。
/// 何行かずつ進み、1 行だけで目安を超える場合に限って行内を画素単位で分ける。
fn pixel_batches<const C: usize>(
    template: &[u8],
    row_len: usize,
    width: usize,
) -> impl Iterator<Item = (usize, usize, &[u8])> {
    let pixels = CHECK_ELEMENTS / (width * C);
    let rows = (pixels * C / row_len).max(1);
    template
        .chunks(rows * row_len)
        .enumerate()
        .flat_map(move |(i, group)| {
            group
                .chunks(pixels * C)
                .enumerate()
                .map(move |(j, part)| (j * pixels, i * rows, part))
        })
}

/// 8 ビット画像の全画素を照合し、タイルの 1 行をスコアマップに書き込む。
/// 全位置の値が要るので、しきい値による打ち切りも同点の判定も行わない。
fn pixel_map_row_u8<const C: usize>(
    job: &Job,
    x: usize,
    y: usize,
    output: &mut [f32],
) -> Result<()> {
    let p = job.prep;
    // 1 行が 8 要素以上なら、窓の中で 8・16 要素ずつまとめて計算できる。
    // 細長い窓でも、二乗和が u32 に収まらないときは u64 で集計する窓のカーネルを使う。
    if job.metric == Metric::PixelRms
        && (p.row_len() >= 8 || p.t8.len() > (u32::MAX / (255 * 255)) as usize)
    {
        for (xx, out) in output.iter_mut().enumerate() {
            let window = win_u8(job, (x + xx) * C, y);
            let (diff, squares) = if color_channels(C) == C {
                kernels::max_squares_win_both::<false>(&window, u8::MAX, u64::MAX)
            } else {
                kernels::max_squares_win_both::<true>(&window, u8::MAX, u64::MAX)
            }
            .expect("unlimited window evaluation always completes");
            *out = pixel_rms_score(u64::from(diff), squares, &p.ts) as f32;
        }
        return Ok(());
    }

    let mut errors = [0; TILE_W];
    let errors = &mut errors[..output.len()];
    if (job.stop.cancel.is_some() || job.stop.deadline.is_some())
        && p.t8.len() > CHECK_ELEMENTS / output.len()
    {
        for (dx, dy, part) in pixel_batches::<C>(&p.t8, p.row_len(), output.len()) {
            job.check()?;
            pixel_row_u8::<C>(job, x + dx, y + dy, part, errors);
        }
    } else {
        pixel_row_u8::<C>(job, x, y, &p.t8, errors);
    }
    if job.metric == Metric::PixelRms {
        let mut squares = [0; TILE_W];
        squares_row_u8::<C>(job, x, y, &mut squares[..output.len()]);
        for ((out, &diff), &total) in output.iter_mut().zip(errors.iter()).zip(&squares) {
            *out = pixel_rms_score(u64::from(diff), u64::from(total), &p.ts) as f32;
        }
    } else {
        for (out, &diff) in output.iter_mut().zip(errors.iter()) {
            *out = pixel_score(u64::from(diff), 255) as f32;
        }
    }
    Ok(())
}

/// 全画素を使う 8 ビット画像の `pixel` と `pixel_rms` を、1 行ずつまとめて照合する。
fn pixel_rows_u8<const C: usize>(
    job: &Job,
    bar: &AtomicKey,
    scr: &mut Scratch,
    t: Tile,
    mut sink: Sink<'_, '_>,
) -> Result<TileOut> {
    let Tile { xs, ys, tw, th, .. } = t;
    let ts = &job.prep.ts;
    let mut counts = Counts {
        positions: (tw * th) as u64,
        simd: Some(SimdLevel::Scalar),
        ..Counts::default()
    };
    // pixel のマップはテンプレートの途中で中断を確かめる。1 窓ずつ評価する経路がある
    // pixel_rms のマップだけ位置を分ける。マップ以外は 4 画素以下の窓だけ。
    let width = if job.mode == Mode::Map && job.metric == Metric::PixelRms {
        job.batch_width()
    } else {
        tw
    };
    for (yy, cols) in t.row_chunks(width) {
        job.check()?;
        let y = ys + yy;
        if job.mode == Mode::Map {
            counts.evaluated += cols.len() as u64;
            pixel_map_row_u8::<C>(job, xs + cols.start, y, &mut sink.map_row(y)[cols])?;
            continue;
        }

        let mut errors = [0; TILE_W];
        let errors = &mut errors[..tw];
        pixel_row_u8::<C>(job, xs, y, &job.prep.t8, errors);
        // pixel は最大の差だけで全位置のスコアが決まる。
        if job.metric == Metric::Pixel {
            counts.evaluated += tw as u64;
        }
        let lowest = *errors.iter().min().unwrap();
        // どちらの指標でも、完全一致なら二乗和も 0。最良の 1 件はこの行の左端の一致で決まる。
        if job.mode == Mode::Best && lowest == 0 {
            let xx = errors.iter().position(|&v| v == 0).unwrap();
            if job.metric == Metric::PixelRms {
                // 二乗和を求めずにスコアが決まるのは、完全一致の位置だけ。
                counts.evaluated += errors[xx..].iter().filter(|&&v| v == 0).count() as u64;
            }
            sink.put_tied(xs + xx, y, 1.0, mean_square(0, ts));
            break;
        }

        let mut squares = [0; TILE_W];
        let squares = &mut squares[..tw];
        if job.metric == Metric::PixelRms {
            // 最大の差が全位置で reach を超えれば、二乗和も上限を超える。
            if let Some(limits) = rms_limits(scr, ts, bar.load())
                && u64::from(lowest) <= limits.reach()
            {
                squares_row_u8::<C>(job, xs, y, squares);
                for (xx, (&diff, &total)) in errors.iter().zip(squares.iter()).enumerate() {
                    let (diff, total) = (u64::from(diff), u64::from(total));
                    if !limits.exclude(diff, total) {
                        counts.evaluated += 1;
                        sink.put_tied(
                            xs + xx,
                            y,
                            pixel_rms_score(diff, total, ts),
                            mean_square(total, ts),
                        );
                    }
                }
            }
        } else if job.mode == Mode::Best {
            // 最小の差が同じ位置のうち、二乗和が最小の左端だけを比べる。
            let score = pixel_score(u64::from(lowest), 255);
            if sink.wants(score) {
                squares_row_u8::<C>(job, xs, y, squares);
                let (xx, total) = (0..tw)
                    .filter(|&xx| errors[xx] == lowest)
                    .map(|xx| (xx, squares[xx]))
                    .min_by_key(|&(xx, total)| (total, xx))
                    .expect("the row has its smallest difference somewhere");
                sink.put_tied(xs + xx, y, score, mean_square(u64::from(total), ts));
            }
        } else {
            squares_row_u8::<C>(job, xs, y, squares);
            for (xx, (&diff, &total)) in errors.iter().zip(squares.iter()).enumerate() {
                let tie = mean_square(u64::from(total), ts);
                sink.put_tied(xs + xx, y, pixel_score(u64::from(diff), 255), tie);
            }
        }
    }
    counts.pruned = counts.positions - counts.evaluated;
    Ok(sink.finish(t, counts))
}

fn tile_int<S: Elem>(
    job: &Job,
    bar: &AtomicKey,
    scr: &mut Scratch,
    t: Tile,
    collect: bool,
    part: MapPart<'_>,
) -> Result<TileOut> {
    // 1 段目 (`collect`) は、2 段目までの最良 (`lead`) がまだ無いときにだけ呼ぶ
    debug_assert!(!collect || job.lead.is_none());
    let prep = job.prep;
    let Tile { xs, ys, tw, th, .. } = t;
    let c = prep.c();
    let corr = job.metric.is_correlation();
    let need_sums = corr && job.route != Route::Reference;
    let mut counts = Counts {
        positions: (tw * th) as u64,
        ..Counts::default()
    };
    let mut sink = Sink::new(job, bar, t, part);
    if job.route == Route::Direct && prep.sample == SampleType::U8 && !prep.masked {
        if (job.mode == Mode::Map || prep.w * prep.h <= 4)
            && matches!(job.metric, Metric::Pixel | Metric::PixelRms)
        {
            return match prep.cpp {
                1 => pixel_rows_u8::<1>(job, bar, scr, t, sink),
                2 => pixel_rows_u8::<2>(job, bar, scr, t, sink),
                3 => pixel_rows_u8::<3>(job, bar, scr, t, sink),
                4 => pixel_rows_u8::<4>(job, bar, scr, t, sink),
                _ => unreachable!("unsupported channel count"),
            };
        }
        if job.mode == Mode::Best {
            match (job.metric, prep.bmask.is_some()) {
                (Metric::Pixel, false) => return best_pixels_u8::<false>(job, bar, t, sink),
                (Metric::Pixel, true) => return best_pixels_u8::<true>(job, bar, t, sink),
                (Metric::PixelRms, false) => return best_pixel_rms_u8::<false>(job, bar, t, sink),
                (Metric::PixelRms, true) => return best_pixel_rms_u8::<true>(job, bar, t, sink),
                _ => {}
            }
        }
    }
    let mut edges = match job.map_edges {
        Some(template) => TileEdges::new(template, job.img, xs, ys, tw, th, job.stop)?,
        None => None,
    };
    let plan = match job.route {
        Route::Pruned => Some(job.plan.expect("pruned route needs a block plan")),
        _ => None,
    };
    if need_sums {
        scr.sums.start::<S>(job.img, prep, xs, ys, tw);
    }
    if let Some(plan) = plan {
        plan.start(job.img, prep, &mut scr.bound, xs, ys, tw, &job.kernels);
        counts.bounded = counts.positions;
    }
    scr.surv.clear();
    // 1 段目で残す候補の下限 (TOP_K 件そろうまでは負の無限大) と、外した候補の上界の最大
    let mut kth = f64::NEG_INFINITY;
    let mut passing = 0;
    let mut rest = f64::NEG_INFINITY;
    let zero = [0u64; MAX_C];
    // 上界と差分による積和は、どちらも大きさを制限したテンプレートで行全体を一度に計算する。
    let width = if plan.is_some() || edges.is_some() {
        tw
    } else {
        job.batch_width()
    };
    for (yy, cols) in t.row_chunks(width) {
        let y = ys + yy;
        job.check()?;
        if need_sums && cols.start == 0 {
            scr.sums.row::<S>(job.img, prep, y, &job.kernels);
        }
        if let Some(tile) = &mut edges {
            counts.simd = Some(S::window_level(job));
            let first = S::dot_win(job, xs * prep.cpp, y) as u32;
            let next = S::dot_win(job, (xs + 1) * prep.cpp, y) as u32;
            for (xx, &p) in tile.dots(yy, tw, first, next).iter().enumerate() {
                let (s, q) = scr.sums.at(c, xx);
                sink.put(
                    xs + xx,
                    y,
                    corr_score(job.metric, u64::from(p), &s, q, &prep.ts),
                );
            }
            counts.evaluated += tw as u64;
            continue;
        }
        match job.route {
            Route::Reference => {
                counts.simd = Some(SimdLevel::Scalar);
                for xx in cols {
                    let x = xs + xx;
                    counts.evaluated += 1;
                    sink.put(x, y, reference::score_at(job.img, prep, job.metric, x, y));
                }
            }
            Route::Direct => {
                for xx in cols {
                    let x = xs + xx;
                    if job.metric == Metric::PixelRms {
                        // `Map` は全位置のスコアを出すので、打ち切らない
                        let limits = if job.mode == Mode::Map {
                            Some(RmsLimits::NONE)
                        } else {
                            rms_limits(scr, &prep.ts, bar.load())
                        };
                        let Some(limits) = limits else {
                            counts.pruned += 1;
                            continue;
                        };
                        counts.simd = Some(SimdLevel::Scalar);
                        match eval_rms::<S>(job, x, y, limits) {
                            Some((score, tie)) => {
                                counts.evaluated += 1;
                                sink.put_tied(x, y, score, tie);
                            }
                            None => counts.pruned += 1,
                        }
                        continue;
                    }
                    let (s, q) = if corr { scr.sums.at(c, xx) } else { (zero, 0) };
                    let limit = if job.mode == Mode::Map || corr || job.metric == Metric::Exact {
                        Some(u64::MAX)
                    } else {
                        let b = bar.load();
                        match scr.difference_cache {
                            Some((bits, l)) if bits == b.to_bits() => l,
                            _ => {
                                let l = difference_limit(job.metric, &prep.ts, b);
                                scr.difference_cache = Some((b.to_bits(), l));
                                l
                            }
                        }
                    };
                    let Some(limit) = limit else {
                        counts.pruned += 1;
                        continue;
                    };
                    match eval_int::<S>(job, x, y, &s, q, limit, &mut counts.simd) {
                        Some(score) => {
                            counts.evaluated += 1;
                            sink.put(x, y, score);
                        }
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
                    &job.kernels,
                );
                let b0 = bar.load();
                // 行の上界の最大が届かなければ、行ごと飛ばす (位置ごとに見たときと同じ結果になる)
                let row_max = max_of(&scr.bound.work.key[..tw]);
                if row_max < b0 {
                    continue;
                }
                if collect && job.budget.is_some() {
                    passing += scr.bound.work.key[..tw]
                        .iter()
                        .filter(|&&key| key >= b0)
                        .count() as u64;
                }
                if collect && row_max < kth {
                    rest = rest.max(row_max);
                    continue;
                }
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
                        if counts.evaluated.is_multiple_of(64)
                            && job.budget.is_some_and(|b| b.consume(64))
                        {
                            counts.bounded = (tw * (yy + 1)) as u64;
                            return Ok(sink.finish(t, counts));
                        }
                        if let Some(score) =
                            eval_int::<S>(job, x, y, &s, q, u64::MAX, &mut counts.simd)
                        {
                            sink.put(x, y, score);
                        }
                    }
                }
            }
        }
    }
    if collect {
        keep_top(&mut scr.surv, TOP_K, &mut rest);
        let mut out = sink.finish(t, counts);
        out.passing = passing;
        out.top = std::mem::take(&mut scr.surv);
        out.rest = rest;
        return Ok(out);
    }
    if plan.is_some() {
        if job.mode == Mode::Best {
            // 並べ替えそのものは止めない (タイルの位置の数で抑えられる)。前後で確かめる
            job.check()?;
            scr.surv.sort_unstable_by(surv_order);
            job.check()?;
            // 2 段目で評価した候補と、その時点ですでに勝てなかった候補を飛ばす。
            let start = t.last_top.map_or(0, |last| {
                scr.surv.partition_point(|v| !v.cmp_rank(last).is_gt())
            });
            for v in &scr.surv[start..] {
                if v.key < bar.load() {
                    break;
                }
                job.check()?;
                let (x, y) = (v.x as usize, v.y as usize);
                counts.evaluated += 1;
                if counts.evaluated.is_multiple_of(64) && job.budget.is_some_and(|b| b.consume(64))
                {
                    break;
                }
                if let Some(score) = eval_int::<S>(job, x, y, &v.s, v.q, u64::MAX, &mut counts.simd)
                {
                    sink.put(x, y, score);
                }
            }
        }
        counts.pruned = counts.positions - counts.evaluated;
    }
    Ok(sink.finish(t, counts))
}

mod float;

/// 平均を使わず、1 種類の和だけで決まる指標。基準実装と同じく、行、列、画像のチャネルの順に
/// `f64` で足す。マスクの外やアルファの非有限値は、演算に入れる前に除く。
fn float_sum_at(job: &Job, x: usize, y: usize, term: impl Fn(f64, f64) -> f64) -> f64 {
    let prep = job.prep;
    let start = x * prep.cpp;
    let len = prep.row_len();
    let mut sum = 0.0;
    for (ty, tpl) in prep.tf.chunks_exact(len).enumerate() {
        let row = job.img.row_f32((y + ty) as u32);
        let pairs = row[start..start + len].iter().zip(tpl);
        if let Some(mask) = &prep.bmask {
            for ((&iv, &tv), &active) in pairs.zip(&mask[ty * len..]) {
                if active != 0 {
                    sum += term(iv as f64, tv as f64);
                }
            }
        } else {
            for (&iv, &tv) in pairs {
                sum += term(iv as f64, tv as f64);
            }
        }
    }
    sum
}

fn tile_float(job: &Job, bar: &AtomicKey, t: Tile, part: MapPart<'_>) -> Result<TileOut> {
    use crate::score::WStatsF;

    let prep = job.prep;
    let Tile { xs, ys, tw, th, .. } = t;
    let mut sink = Sink::new(job, bar, t, part);
    let mut put = |x, y, w: WStatsF| {
        let score = float_score(job.metric, &w, &prep.tsf, prep.tol_f);
        if matches!(job.metric, Metric::Pixel | Metric::PixelRms) {
            sink.put_tied(x, y, score, mean_square_float(w.ssd, &prep.tsf));
        } else {
            sink.put(x, y, score);
        }
    };
    let planes = float::Planes::new(job, t)?;
    let (width, level) = if planes.is_some() {
        (float::LANES, job.kernels.level)
    } else {
        (job.batch_width(), SimdLevel::Scalar)
    };
    for (yy, cols) in t.row_chunks(width) {
        job.check()?;
        let y = ys + yy;
        if let Some(planes) = &planes {
            // 右端で足りない分は直前の位置を計算し直す。採用するのは未処理の位置だけ。
            let left = cols.end - float::LANES;
            let stats = planes.stats(job, left, yy);
            for xx in cols {
                put(xs + xx, y, stats[xx - left]);
            }
            continue;
        }
        for xx in cols {
            let x = xs + xx;
            let w = match (job.route, job.metric) {
                (Route::Direct, Metric::Ssd) => WStatsF {
                    ssd: float_sum_at(job, x, y, |i, t| (i - t) * (i - t)),
                    ..WStatsF::default()
                },
                (Route::Direct, Metric::Ccorr) => WStatsF {
                    p: float_sum_at(job, x, y, |i, t| i * t),
                    ..WStatsF::default()
                },
                (Route::Direct, Metric::Sad) => WStatsF {
                    sad: float_sum_at(job, x, y, |i, t| (i - t).abs()),
                    ..WStatsF::default()
                },
                _ => reference::float_stats_at(job.img, prep, x, y),
            };
            put(x, y, w);
        }
    }
    let n = (tw * th) as u64;
    let counts = Counts {
        positions: n,
        evaluated: n,
        simd: Some(level),
        ..Counts::default()
    };
    Ok(sink.finish(t, counts))
}

#[cfg(test)]
mod tests {
    use super::{CHECK_ELEMENTS, RmsLimits, TILE_W, head_sum_limit, pixel_batches};

    /// 1 窓だけで目安を超えるときも、各回の比較を目安以内に収め、すべての画素を 1 回ずつ比べる。
    #[test]
    fn pixel_batches_bound_work_even_for_a_single_large_window() {
        for (w, h, width) in [
            (128, 128, TILE_W),
            (1024, 342, 1),
            (350_001, 1, 1),
            (1600, 2, TILE_W),
        ] {
            let template = vec![0; w * h * 3];
            let mut offset = 0;
            for (dx, dy, part) in pixel_batches::<3>(&template, w * 3, width) {
                assert_eq!((dy * w + dx) * 3, offset);
                assert!(part.len().is_multiple_of(3));
                assert!(part.len() * width <= CHECK_ELEMENTS);
                offset += part.len();
            }
            assert_eq!(offset, template.len());
        }
    }

    /// 最大の差が `reach` を超える窓は、差の二乗和が最小 (1 要素だけが違うときの D²) でも、どちらの上限も
    /// 超える。`reach` 以下の窓は、二乗和が最小なら捨てられない。
    #[test]
    fn rms_reach_is_the_largest_difference_that_can_still_pass() {
        let squares = [
            0u64,
            1,
            143,
            144,
            145,
            216,
            3_468,
            13_872,
            65_025,
            4_294_836_225,
            u64::MAX,
        ];
        let differences = [
            0u64, 1, 11, 12, 13, 14, 15, 58, 59, 117, 118, 254, 255, 256, 65_534, 65_535,
        ];
        for diff in [0u64, 1, 12, 13, 254, 255, 65_535, u64::MAX] {
            for squares in squares {
                let limits = RmsLimits::new(diff, squares);
                for d in differences {
                    assert_eq!(
                        limits.exclude(d, d * d),
                        d > limits.reach(),
                        "diff={diff} squares={squares} d={d}"
                    );
                }
            }
        }
        assert_eq!(RmsLimits::NONE.reach(), u64::MAX);
        assert_eq!(RmsLimits::new(u64::MAX, u64::MAX), RmsLimits::NONE);
        // 2×2 の RGB (12 要素) の既定のしきい値: 最大の差は 12 まで、二乗和は 216 まで
        assert_eq!(RmsLimits::new(12, 216).reach(), 14);
    }

    /// 窓の先頭の要素の差の絶対値の和が上限を超えるなら、その要素だけで、最大の差も二乗和も上限を超える
    /// (捨ててよい窓だけを捨てる)。その要素の差がすべて同じなら、その要素だけの最大の差と二乗和で
    /// 決めたときと同じ判定になる。
    #[test]
    fn head_sum_limit_excludes_only_windows_over_both_limits() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let mut excluded = 0;
        for round in 0..40_000 {
            let count = if round % 2 == 0 { 16 } else { 8 };
            // 上限は、小さい値から、8 ビットの窓では超えられない値まで
            let diff = next(300);
            let squares = match next(4) {
                0 => next(400),
                1 => next(20_000),
                2 => next(300_000),
                _ => next(2_000_000),
            };
            let limits = RmsLimits::new(diff, squares);
            let limit = head_sum_limit(diff, squares, count);
            assert_eq!(
                limit,
                if count == 16 {
                    limits.wide
                } else {
                    limits.narrow
                }
            );
            // 差は、全要素が同じ、少数の要素だけ大きい、ばらばら、の 3 通り
            let spread = next(3);
            let base = next(256);
            let differences: Vec<u64> = (0..count)
                .map(|i| match spread {
                    0 => base,
                    1 if i < 2 => base,
                    1 => next(4),
                    _ => next(base + 1),
                })
                .collect();
            let sum: u64 = differences.iter().sum();
            let largest = *differences.iter().max().unwrap();
            let total: u64 = differences.iter().map(|d| d * d).sum();
            if sum > limit {
                excluded += 1;
                assert!(
                    limits.exclude(largest, total),
                    "{differences:?} diff={diff} squares={squares}"
                );
            }
            if spread == 0 {
                assert_eq!(
                    sum > limit,
                    limits.exclude(largest, total),
                    "{differences:?} diff={diff} squares={squares}"
                );
            }
        }
        // 捨てる組も、捨てない組も、十分に通っている
        assert!((1_000..39_000).contains(&excluded), "excluded={excluded}");
        // 上限が無ければ、どの窓も捨てない (255 × 16 = 4,080 が和の最大)
        assert_eq!(head_sum_limit(u64::MAX, u64::MAX, 16), u64::MAX);
        assert!(head_sum_limit(u64::MAX, 0, 16) >= 4_080);
        assert!(head_sum_limit(0, u64::MAX, 16) >= 4_080);
        // 16×16 の RGB (768 要素) の既定のしきい値: 最大の差は 12 まで、二乗和は 13,872 まで
        assert_eq!(head_sum_limit(12, 13_872, 16), 471);
        assert_eq!(head_sum_limit(12, 13_872, 8), 333);
    }
}
