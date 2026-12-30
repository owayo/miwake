//! miwake のテンプレートマッチング。
//!
//! 結果は、全位置のスコアを定義どおりに計算する基準実装と同じになる。`u8` と `u16` の画像では
//! 座標・順序・スコアのビット列まで一致する。速さは、上界で捨てられる位置を計算しないことで得る。
//!
//! # 一致の順
//!
//! 一致は良い順に並ぶ。スコアが同じ一致は、次の順に並べる。
//!
//! 1. [`Metric::Pixel`] と [`Metric::PixelRms`] の一致は、差の二乗の平均 (照合する全要素の差の二乗和を、要素の数で割った値) が
//!    小さいもの。ほかの指標の一致は、この値を 0 とする。整数の画像では、割って丸めた値ではなく、
//!    正確な値どうしを比べる (要素の数が違うテンプレートの間でも、わずかな差で順が決まる)。
//! 2. 位置が上のもの、次に左のもの。
//! 3. テンプレートの番号が小さいもの ([`Matcher`] のとき)。
//!
//! [`find`] は、この順で最初の 1 件を返す (`limit` が 0 でない [`find_all`] の先頭と同じ)。
//!
//! ```no_run
//! use miwake_core::Image;
//! use miwake_match::{MatchOptions, Threshold, find, find_all};
//!
//! # fn demo(screen: &Image, icon: &Image) -> miwake_core::Result<()> {
//! // 最良の 1 件 (zncc で 0.8 以上)
//! if let Some(m) = find(screen, icon, &MatchOptions::default())? {
//!     println!("{} {} {:.3}", m.x, m.y, m.score);
//! }
//! // 0.9 以上の全件 (重なりは NMS で除く)
//! let opts = MatchOptions { threshold: Threshold::Value(0.9), ..MatchOptions::default() };
//! for m in find_all(screen, icon, &opts)? {
//!     println!("{m:?}");
//! }
//! # Ok(())
//! # }
//! ```

mod bound;
mod cache;
mod edge_map;
mod engine;
mod kernels;
mod metric;
mod prep;
mod reference;
mod score;
mod select;
mod stop;
mod window;

#[cfg(test)]
mod tests;

use std::sync::Arc;
use std::time::{Duration, Instant};

use miwake_core::simd::SimdLevel;
use miwake_core::{Cancel, Error, Image, ImageBuf, Rect, Result, SampleType};

use crate::bound::BlockPlan;
use crate::cache::{PreparedCache, TemplateData};
use crate::engine::{Job, Mode, Outcome, Route};
use crate::kernels::Kernels;
use crate::score::key_of;
use crate::select::{Cand, Candidates, nms};
use crate::stop::Stop;

pub use crate::metric::{Metric, Threshold};
pub use crate::prep::MaskMode;

/// 探索の経路。結果は変わらず、速さだけが変わる。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Path {
    /// 入力から選ぶ。
    #[default]
    Auto,
    /// 全位置を定義どおりに計算する基準実装。試験と調査用で、遅い。
    Reference,
    /// 全位置のスコアを求める。明示した場合、積和は FFT を使わずに直接計算する。
    Direct,
    /// ブロックの上界で位置を捨て、残りだけを厳密に計算する。使えない入力では `Direct` になる。
    Pruned,
}

impl Path {
    /// 名前。
    pub const fn name(self) -> &'static str {
        match self {
            Path::Auto => "auto",
            Path::Reference => "reference",
            Path::Direct => "direct",
            Path::Pruned => "pruned",
        }
    }

    /// 名前から作る。
    pub fn parse(name: &str) -> Result<Path> {
        match name.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Path::Auto),
            "reference" => Ok(Path::Reference),
            "direct" => Ok(Path::Direct),
            "pruned" => Ok(Path::Pruned),
            _ => Err(Error::invalid(format!(
                "unknown path {name:?} (expected auto, reference, direct or pruned)"
            ))),
        }
    }
}

/// 探索の設定。
#[derive(Clone, Debug)]
pub struct MatchOptions {
    /// 指標。既定は `auto`。
    pub metric: Metric,
    /// しきい値。既定は指標の既定値。
    pub threshold: Threshold,
    /// `exact` の許容差。要素の差 d が `d / 最大値 ≤ tolerance` なら一致とみなす。最大値は `u8` が 255、
    /// `u16` が 65535、`f32` が 1 (差をそのまま比べる)。整数の画像では、この不等式を満たす最大の差まで
    /// 許す (`tolerance × 最大値` を丸めた値ではない)。0 以上。既定は 0 (完全に一致)。
    pub tolerance: f64,
    /// 探す範囲。結果の座標は元の画像が基準。
    pub roi: Option<Rect>,
    /// マスク。既定はテンプレートのアルファ。
    pub mask: MaskMode,
    /// NMS の重なり (IoU) の上限。既定は 0.3。1 以上なら NMS をかけない。
    pub max_overlap: f64,
    /// 返す件数の上限 (NMS の後)。
    pub limit: Option<usize>,
    /// 経路。
    pub path: Path,
    /// 中止の合図。立っていれば、準備・探索・後処理のどの段階でも止めて [`Error::Cancelled`] を返す
    /// (途中までの結果は返さない)。
    pub cancel: Option<Cancel>,
    /// 制限時間 (呼び出した時点から数える)。超えたら、どの段階でも止めて [`Error::TimeLimit`] を返す。
    /// 中止の合図も立っていれば [`Error::Cancelled`] が先。時計で表せないほど長い時間
    /// ([`Duration::MAX`] など) は、制限なしと同じ。
    pub deadline: Option<Duration>,
    /// ブロックの一辺 (枝刈り)。調整と試験用。
    #[doc(hidden)]
    pub block: Option<u32>,
}

impl Default for MatchOptions {
    fn default() -> MatchOptions {
        MatchOptions {
            metric: Metric::Auto,
            threshold: Threshold::Default,
            tolerance: 0.0,
            roi: None,
            mask: MaskMode::Alpha,
            max_overlap: 0.3,
            limit: None,
            path: Path::Auto,
            cancel: None,
            deadline: None,
            block: None,
        }
    }
}

impl MatchOptions {
    /// NMS で上位候補が落ちる場合は、その次の候補も必要になる。
    /// 先頭の 1 件だけは、どんな重なりの設定でも必ず残る。
    fn keep_limit(&self) -> Option<usize> {
        self.limit.filter(|&k| k <= 1 || self.max_overlap >= 1.0)
    }
}

/// 検出した 1 件。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Match {
    /// テンプレートを置いた矩形の左上 (元の画像の座標)。
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    /// 指標の値。
    pub score: f64,
    /// テンプレートの番号 ([`Matcher`] のとき。単独の探索では 0)。
    pub template: u32,
}

impl Match {
    /// 矩形。
    pub fn rect(&self) -> Rect {
        Rect::new(self.x, self.y, self.width, self.height)
    }

    /// 矩形の中心。
    pub fn center(&self) -> (f64, f64) {
        self.rect().center()
    }

    /// 元画像の座標で、クリックなどに使う中心の整数座標。
    pub fn center_pixel(&self) -> (u64, u64) {
        self.rect().center_pixel()
    }
}

/// 探索の報告。経路、段階ごとの位置の数、所要時間。
///
/// [`Matcher`] では [`MatcherReport::per_template`] に登録順で記録する。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MatchReport {
    /// 実際に通った経路 (`Reference`、`Direct`、`Pruned` のどれか)。
    /// `Auto` で FFT を使った場合も、上界を求めたときは `Pruned`、それ以外は `Direct`。
    pub path: Path,
    /// 枝刈りのブロックの一辺。
    pub block: Option<u32>,
    /// 厳密な評価に使った実装の水準。差の計算を途中で打ち切った呼び出しを含む。
    /// 上界で全位置を捨てるなど、厳密な評価を呼ばなかったときは None。
    pub simd: Option<SimdLevel>,
    /// 探索した位置の数。
    pub positions: u64,
    /// 上界を計算した位置の数。同じ位置の上界を再計算しても 1 回と数える。
    pub bounded: u64,
    /// スコアを確定せずに捨てた位置の数。差の計算を途中で打ち切った位置を含む。
    pub pruned: u64,
    /// スコアを確定した位置の数。FFT で全位置を評価し直したときは `positions` と同じ。
    /// `evaluated + pruned == positions`。
    pub evaluated: u64,
    /// 探索が返した候補の数。数え方は入口で違う。
    ///
    /// - `find`: 最良の 1 件を選んだ後の数で、0 か 1 (しきい値を満たした位置の総数ではない)。
    /// - `find_all`: しきい値を満たした位置の数 (NMS と `limit` の前)。
    /// - [`Matcher`]: テンプレートごとの上の数の合計 (`find` ならテンプレートの数以下)。
    pub candidates: u64,
    /// 所要時間。
    pub elapsed: Duration,
}

/// 複数テンプレートでの探索の報告。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MatcherReport {
    /// 登録順の各テンプレートの経路、厳密な評価の実装、位置の数、所要時間。
    pub per_template: Vec<MatchReport>,
    /// 全テンプレートで探索した位置の数。
    pub positions: u64,
    /// 上界を計算した位置の合計。
    pub bounded: u64,
    /// スコアの確定前に捨てた位置の合計。
    pub pruned: u64,
    /// スコアを確定した位置の合計。
    pub evaluated: u64,
    /// 各テンプレートの候補数の合計。全体の選択、NMS と limit を適用する前の数。
    pub candidates: u64,
    /// 全体の選択または NMS を含む所要時間。
    pub elapsed: Duration,
}

impl MatcherReport {
    fn push(&mut self, mut other: MatchReport, started: Instant) {
        other.elapsed = started.elapsed();
        self.positions += other.positions;
        self.bounded += other.bounded;
        self.pruned += other.pruned;
        self.evaluated += other.evaluated;
        self.candidates += other.candidates;
        self.per_template.push(other);
    }
}

/// [`Matcher`] に渡すテンプレート。
#[derive(Clone, Debug)]
pub struct Template {
    pub image: Image,
    /// マスク。既定はアルファ。
    pub mask: MaskMode,
}

impl Template {
    pub fn new(image: Image) -> Template {
        Template {
            image,
            mask: MaskMode::Alpha,
        }
    }

    pub fn with_mask(mut self, mask: MaskMode) -> Template {
        self.mask = mask;
        self
    }
}

impl From<Image> for Template {
    fn from(image: Image) -> Template {
        Template::new(image)
    }
}

/// 複数のテンプレートをまとめて探す。NMS はテンプレートをまたいでかける。
///
/// 同じ並び・照合設定の次の画像では、登録したテンプレートの画素、マスク、統計と既定のブロック和を
/// 再利用する。探索領域の寸法と深度は呼び出しごとに検査する。
#[derive(Clone, Debug, Default)]
pub struct Matcher {
    templates: Vec<Template>,
    prepared: Arc<[PreparedCache]>,
}

impl Matcher {
    pub fn new(templates: impl IntoIterator<Item = impl Into<Template>>) -> Result<Matcher> {
        let templates: Vec<Template> = templates.into_iter().map(Into::into).collect();
        if templates.is_empty() {
            return Err(Error::invalid("a matcher needs at least one template"));
        }
        if templates.len() > u32::MAX as usize {
            return Err(Error::invalid("too many templates"));
        }
        let prepared = (0..templates.len())
            .map(|_| PreparedCache::default())
            .collect();
        Ok(Matcher {
            templates,
            prepared,
        })
    }

    pub fn templates(&self) -> &[Template] {
        &self.templates
    }

    /// 全テンプレートの中の最良の 1 件。スコアが同じなら、`pixel` と `pixel_rms` では差の二乗の平均が
    /// 小さいもの ([クレートの説明](crate#一致の順))、次に位置が上のもの、次に左のもの。位置も同じなら、
    /// テンプレートの番号が小さい方。`opts.mask` は使わない。
    ///
    /// `auto` はテンプレートごとに指標を決めるので、`pixel` と `zncc` の一致が混ざることがある。
    /// そのときも同じ順で、スコアが同じなら、差の二乗の平均を 0 とする `zncc` の一致が先になる
    /// (`pixel` の一致の差が 0 なら、位置で決まる)。
    pub fn find(&self, image: &Image, opts: &MatchOptions) -> Result<Option<Match>> {
        Ok(self.best(image, opts, false)?.0)
    }

    /// 全体の最良の1件と、各テンプレートの探索の報告。
    pub fn find_with_report(
        &self,
        image: &Image,
        opts: &MatchOptions,
    ) -> Result<(Option<Match>, MatcherReport)> {
        self.best(image, opts, true)
    }

    fn best(
        &self,
        image: &Image,
        opts: &MatchOptions,
        record: bool,
    ) -> Result<(Option<Match>, MatcherReport)> {
        let start = Instant::now();
        let stop = stop_of(opts, start);
        let mut best: Option<(Cand, (u32, u32))> = None;
        let mut report = MatcherReport::default();
        for (i, t) in self.templates.iter().enumerate() {
            let started = record.then(Instant::now);
            let (out, rep) = search(
                image,
                &t.image,
                &t.mask,
                opts,
                Mode::Best,
                i as u32,
                stop,
                Some(&self.prepared[i]),
            )?;
            if let Some(started) = started {
                report.push(rep, started);
            }
            for c in out.cands {
                if best.is_none_or(|(b, _)| select::better(&c, &b)) {
                    best = Some((c, (t.image.width(), t.image.height())));
                }
            }
        }
        stop.check()?;
        report.elapsed = start.elapsed();
        Ok((best.map(|(c, (w, h))| to_match(&c, w, h)), report))
    }

    /// 全テンプレートの、しきい値を満たす全件。`opts.mask` は使わない。
    pub fn find_all(&self, image: &Image, opts: &MatchOptions) -> Result<Vec<Match>> {
        Ok(self.all(image, opts, false)?.0)
    }

    /// 全体の NMS を適用した結果と、各テンプレートの探索の報告。
    pub fn find_all_with_report(
        &self,
        image: &Image,
        opts: &MatchOptions,
    ) -> Result<(Vec<Match>, MatcherReport)> {
        self.all(image, opts, true)
    }

    fn all(
        &self,
        image: &Image,
        opts: &MatchOptions,
        record: bool,
    ) -> Result<(Vec<Match>, MatcherReport)> {
        let start = Instant::now();
        let stop = stop_of(opts, start);
        let keep = opts.keep_limit();
        let mut cands = Candidates::new(keep);
        let mut report = MatcherReport::default();
        let dims: Vec<(u32, u32)> = self
            .templates
            .iter()
            .map(|t| (t.image.width(), t.image.height()))
            .collect();
        for (i, t) in self.templates.iter().enumerate() {
            let started = record.then(Instant::now);
            let (out, rep) = search(
                image,
                &t.image,
                &t.mask,
                opts,
                Mode::All { keep, record },
                i as u32,
                stop,
                Some(&self.prepared[i]),
            )?;
            if let Some(started) = started {
                report.push(rep, started);
            }
            cands.merge(out.cands, stop)?;
        }
        let kept = nms(cands.into_vec(), &dims, opts.max_overlap, opts.limit, stop)?;
        let matches = kept
            .iter()
            .map(|c| to_match(c, dims[c.tpl as usize].0, dims[c.tpl as usize].1))
            .collect();
        stop.check()?;
        report.elapsed = start.elapsed();
        Ok((matches, report))
    }
}

/// 最良の 1 件。しきい値を満たす位置が無ければ `None`。スコアが同じ位置からの選び方は、
/// [クレートの説明](crate#一致の順) のとおり。
pub fn find(image: &Image, template: &Image, opts: &MatchOptions) -> Result<Option<Match>> {
    Ok(find_with_report(image, template, opts)?.0)
}

/// [`find`] と、探索の報告。
pub fn find_with_report(
    image: &Image,
    template: &Image,
    opts: &MatchOptions,
) -> Result<(Option<Match>, MatchReport)> {
    let start = Instant::now();
    let stop = stop_of(opts, start);
    let (out, mut report) = search(image, template, &opts.mask, opts, Mode::Best, 0, stop, None)?;
    let m = out
        .cands
        .first()
        .map(|c| to_match(c, template.width(), template.height()));
    stop.check()?;
    report.elapsed = start.elapsed();
    Ok((m, report))
}

/// しきい値を満たす全件を NMS にかけ、良い順に並べたもの。NMS も同じ順 ([クレートの説明](crate#一致の順))
/// で確定していく。
pub fn find_all(image: &Image, template: &Image, opts: &MatchOptions) -> Result<Vec<Match>> {
    Ok(all(image, template, opts, false)?.0)
}

/// [`find_all`] と、探索の報告。
pub fn find_all_with_report(
    image: &Image,
    template: &Image,
    opts: &MatchOptions,
) -> Result<(Vec<Match>, MatchReport)> {
    all(image, template, opts, true)
}

fn all(
    image: &Image,
    template: &Image,
    opts: &MatchOptions,
    record: bool,
) -> Result<(Vec<Match>, MatchReport)> {
    let start = Instant::now();
    let stop = stop_of(opts, start);
    let mode = Mode::All {
        keep: opts.keep_limit(),
        record,
    };
    let (out, mut report) = search(image, template, &opts.mask, opts, mode, 0, stop, None)?;
    let dims = [(template.width(), template.height())];
    let kept = nms(out.cands, &dims, opts.max_overlap, opts.limit, stop)?;
    let matches = kept
        .iter()
        .map(|c| to_match(c, dims[0].0, dims[0].1))
        .collect();
    stop.check()?;
    report.elapsed = start.elapsed();
    Ok((matches, report))
}

/// 全位置のスコア。大きさ `(W-w+1)×(H-h+1)` の `f32` のグレーの画像 (ROI があれば ROI の中)。
///
/// スコアは出力の画像に直接書く (画像全体の大きさの一時の領域は使わない)。
pub fn score_map(image: &Image, template: &Image, opts: &MatchOptions) -> Result<Image> {
    score_map_buf(image, template, opts).map(ImageBuf::into_image)
}

/// [`score_map`] の出力を書き込み可能なまま受け取る。言語バインディングが出力を
/// そのまま外部の配列に渡すために使う。
#[doc(hidden)]
pub fn score_map_buf(image: &Image, template: &Image, opts: &MatchOptions) -> Result<ImageBuf> {
    let start = Instant::now();
    let stop = stop_of(opts, start);
    let (out, _) = search(image, template, &opts.mask, opts, Mode::Map, 0, stop, None)?;
    let map = out.map.expect("the map mode returns a score map");
    stop.check()?;
    Ok(map)
}

/// 呼び出しの中断の合図と期限 (`start` から `opts.deadline` 後)。単調時計で表せないほど先の期限は
/// 来ることがないので、期限なしとする (`start + d` は表せないと panic する)。
fn stop_of(opts: &MatchOptions, start: Instant) -> Stop<'_> {
    Stop {
        cancel: opts.cancel.as_ref(),
        deadline: opts.deadline.and_then(|d| start.checked_add(d)),
    }
}

fn to_match(c: &Cand, w: u32, h: u32) -> Match {
    Match {
        x: c.x,
        y: c.y,
        width: w,
        height: h,
        score: c.score,
        template: c.tpl,
    }
}

/// 1 つのテンプレートの探索。中断と期限は、入口、テンプレートの準備の中 (行ごと)、枝刈りの準備の前、
/// 探索の中 (タイルの行ごと、大きな窓では行の途中、後回しにした評価ごと) で確かめる。
fn search(
    image: &Image,
    template: &Image,
    mask: &MaskMode,
    opts: &MatchOptions,
    mode: Mode,
    tpl: u32,
    stop: Stop<'_>,
    cache: Option<&PreparedCache>,
) -> Result<(Outcome, MatchReport)> {
    stop.check()?;
    if opts.max_overlap.is_nan() || opts.max_overlap < 0.0 {
        return Err(Error::invalid(
            "max_overlap must be a number from 0 (no overlap) upward",
        ));
    }
    let area = match opts.roi {
        Some(r) => image.crop(r)?,
        None => image.clone(),
    };
    let (ox, oy) = opts.roi.map_or((0, 0), |r| (r.x, r.y));
    let owned;
    let shared;
    let data = if let Some(cache) = cache {
        shared = cache.get(&area, template, mask, opts.metric, opts.tolerance, stop)?;
        shared.as_ref()
    } else {
        owned = TemplateData::new(&area, template, mask, opts.metric, opts.tolerance, stop)?;
        &owned
    };
    let prep = &data.pixels;
    let metric = prep.resolve_metric(opts.metric);
    let thr_key = if mode == Mode::Map {
        None
    } else {
        opts.threshold.resolve(metric)?.map(|t| key_of(metric, t))
    };

    let prunable = mode != Mode::Map && metric.is_correlation() && BlockPlan::supported(prep);
    let route = match opts.path {
        Path::Reference => Route::Reference,
        Path::Direct => Route::Direct,
        Path::Pruned if prunable => Route::Pruned,
        Path::Pruned => Route::Direct,
        // 小さい窓でも最良の 1 件を探すときは、良い候補が見つかるほど上界で捨てられる。
        // 全件探索や、2×2 のブロックが取れない 1 行・1 列の窓、マスクのある窓は従来の境界を使う。
        Path::Auto if prunable => {
            let small = mode == Mode::Best && !prep.masked && prep.w.min(prep.h) >= 2;
            let min_pixels = if small { 64 } else { 256 };
            if prep.w * prep.h >= min_pixels {
                Route::Pruned
            } else {
                Route::Direct
            }
        }
        Path::Auto => Route::Direct,
    };
    let custom_plan;
    let plan = if route == Route::Pruned {
        let mb = match opts.block {
            Some(b) => {
                let b = b as usize;
                if !(1..=bound::MAX_BLOCK).contains(&b) {
                    return Err(Error::invalid(format!(
                        "block size must be between 1 and {}",
                        bound::MAX_BLOCK
                    )));
                }
                b
            }
            None => BlockPlan::default_block(prep),
        };
        // 枝刈りの準備はテンプレートの画素数 (上限は `BlockPlan::supported`) に比例するだけなので、前で確かめれば足りる
        stop.check()?;
        Some(if opts.block.is_none() {
            data.default_plan.get_or_init(|| BlockPlan::new(prep, mb))
        } else {
            custom_plan = BlockPlan::new(prep, mb);
            &custom_plan
        })
    } else {
        None
    };
    // 報告が不要でも、各テンプレートの寸法・しきい値・ブロックの検証までは行う。
    // 報告が要るときは、0 件・1 件でもしきい値を通る位置をすべて数える。
    let mode = match mode {
        Mode::All {
            keep: Some(0),
            record: false,
        } => {
            stop.check()?;
            return Ok((Outcome::default(), MatchReport::default()));
        }
        Mode::All {
            keep: Some(1),
            record: false,
        } => Mode::Best,
        mode => mode,
    };
    // 照合する要素が 9 個以下の整数の画像では、`pixel_rms` のスコアは `pixel` と同じビット列になる
    // (D を差の最大、Q を二乗和、n を要素の数とすると、D²n ≤ 9D² ≤ 9Q)。同点の順も同じなので、
    // 速い経路では `pixel` として探す。基準実装の経路は、定義の式のまま計算する
    let run_as = if metric == Metric::PixelRms
        && route != Route::Reference
        && prep.sample != SampleType::F32
        && prep.m() * prep.c() as u64 <= 9
    {
        Metric::Pixel
    } else {
        metric
    };
    let kernels = Kernels::select();
    let edges = if mode == Mode::Map && opts.path == Path::Auto && metric.is_correlation() {
        edge_map::TemplateEdges::new(prep, stop)?
    } else {
        None
    };
    let job = Job {
        budget: None,
        map_edges: edges.as_ref(),
        img: &area,
        prep,
        metric: run_as,
        thr_key,
        mode,
        route,
        plan,
        kernels,
        stop,
        tpl,
        lead: None,
    };
    let mut out = engine::run(&job, opts.path == Path::Auto)?;
    for c in &mut out.cands {
        c.x += ox;
        c.y += oy;
    }
    let report = MatchReport {
        path: match route {
            Route::Reference => Path::Reference,
            Route::Direct => Path::Direct,
            Route::Pruned => Path::Pruned,
        },
        block: plan.as_ref().map(|p| p.mb as u32),
        simd: out.counts.simd,
        positions: out.counts.positions,
        bounded: out.counts.bounded,
        pruned: out.counts.pruned,
        evaluated: out.counts.evaluated,
        candidates: match mode {
            Mode::Map => 0,
            Mode::Best => out.cands.len() as u64,
            Mode::All { .. } => out.counts.candidates,
        },
        elapsed: Duration::ZERO,
    };
    Ok((out, report))
}
