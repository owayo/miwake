//! miwake のテンプレートマッチング。
//!
//! 結果は、全位置のスコアを定義どおりに計算する基準実装と同じになる。`u8` と `u16` の画像では
//! 座標・順序・スコアのビット列まで一致する。速さは、上界で捨てられる位置を計算しないことで得る。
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
mod engine;
mod kernels;
mod metric;
mod prep;
mod reference;
mod score;
mod select;
mod window;

#[cfg(test)]
mod tests;

use std::time::{Duration, Instant};

use miwake_core::{Cancel, Error, Image, ImageBuf, Layout, PixelFormat, Rect, Result, SampleType};

use crate::bound::BlockPlan;
use crate::engine::{Job, Mode, Outcome, Route};
use crate::kernels::Kernels;
use crate::prep::Prepared;
use crate::score::key_of;
use crate::select::{Cand, nms};

#[doc(hidden)]
pub fn __prof_take() -> [u64; 4] {
    std::array::from_fn(|i| engine::PROF[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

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
    /// 全位置を整数のカーネルで厳密に計算する。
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
    /// 指標。既定は `zncc`。
    pub metric: Metric,
    /// しきい値。既定は指標の既定値。
    pub threshold: Threshold,
    /// `exact` の許容差 (`u8`・`u16` では最大値に対する比、`f32` では値そのもの)。既定は 0。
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
    /// 中止の合図。
    pub cancel: Option<Cancel>,
    /// 制限時間。超えたら [`Error::TimeLimit`]。
    pub deadline: Option<Duration>,
    /// ブロックの一辺 (枝刈り)。調整と試験用。
    #[doc(hidden)]
    pub block: Option<u32>,
}

impl Default for MatchOptions {
    fn default() -> MatchOptions {
        MatchOptions {
            metric: Metric::Zncc,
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
}

/// 探索の報告。経路、段階ごとの位置の数、所要時間。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MatchReport {
    /// 実際に通った経路 (`Reference`、`Direct`、`Pruned` のどれか)。
    pub path: Path,
    /// 枝刈りのブロックの一辺。
    pub block: Option<u32>,
    /// 厳密な評価のカーネルの SIMD の水準。
    pub simd: &'static str,
    /// 探索した位置の数。
    pub positions: u64,
    /// 上界を計算した位置の数。
    pub bounded: u64,
    /// 厳密に評価せずに捨てた位置の数。
    pub pruned: u64,
    /// 厳密に評価した位置の数。
    pub evaluated: u64,
    /// しきい値を満たした候補の数 (NMS の前)。
    pub candidates: u64,
    /// 所要時間。
    pub elapsed: Duration,
}

impl MatchReport {
    fn absorb(&mut self, other: &MatchReport) {
        self.positions += other.positions;
        self.bounded += other.bounded;
        self.pruned += other.pruned;
        self.evaluated += other.evaluated;
        self.candidates += other.candidates;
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
#[derive(Clone, Debug, Default)]
pub struct Matcher {
    templates: Vec<Template>,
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
        Ok(Matcher { templates })
    }

    pub fn templates(&self) -> &[Template] {
        &self.templates
    }

    /// 全テンプレートの中の最良の 1 件。同点はテンプレートの番号が小さい方。`opts.mask` は使わない。
    pub fn find(&self, image: &Image, opts: &MatchOptions) -> Result<Option<Match>> {
        Ok(self.find_with_report(image, opts)?.0)
    }

    pub fn find_with_report(
        &self,
        image: &Image,
        opts: &MatchOptions,
    ) -> Result<(Option<Match>, MatchReport)> {
        let start = Instant::now();
        let deadline = opts.deadline.map(|d| start + d);
        let mut best: Option<(Cand, (u32, u32))> = None;
        let mut report = MatchReport::default();
        for (i, t) in self.templates.iter().enumerate() {
            let (out, rep) = search(
                image,
                &t.image,
                &t.mask,
                opts,
                Mode::Best,
                i as u32,
                deadline,
            )?;
            report.absorb(&rep);
            report.path = rep.path;
            report.block = rep.block;
            report.simd = rep.simd;
            for c in out.cands {
                if best.is_none_or(|(b, _)| select::better(&c, &b)) {
                    best = Some((c, (t.image.width(), t.image.height())));
                }
            }
        }
        report.elapsed = start.elapsed();
        Ok((best.map(|(c, (w, h))| to_match(&c, w, h)), report))
    }

    /// 全テンプレートの、しきい値を満たす全件。`opts.mask` は使わない。
    pub fn find_all(&self, image: &Image, opts: &MatchOptions) -> Result<Vec<Match>> {
        Ok(self.find_all_with_report(image, opts)?.0)
    }

    pub fn find_all_with_report(
        &self,
        image: &Image,
        opts: &MatchOptions,
    ) -> Result<(Vec<Match>, MatchReport)> {
        let start = Instant::now();
        let deadline = opts.deadline.map(|d| start + d);
        let mut cands = Vec::new();
        let mut report = MatchReport::default();
        let dims: Vec<(u32, u32)> = self
            .templates
            .iter()
            .map(|t| (t.image.width(), t.image.height()))
            .collect();
        for (i, t) in self.templates.iter().enumerate() {
            let (out, rep) = search(
                image,
                &t.image,
                &t.mask,
                opts,
                Mode::All,
                i as u32,
                deadline,
            )?;
            report.absorb(&rep);
            report.path = rep.path;
            report.block = rep.block;
            report.simd = rep.simd;
            cands.extend(out.cands);
        }
        let kept = nms(cands, &dims, opts.max_overlap, opts.limit);
        report.elapsed = start.elapsed();
        Ok((
            kept.iter()
                .map(|c| to_match(c, dims[c.tpl as usize].0, dims[c.tpl as usize].1))
                .collect(),
            report,
        ))
    }
}

/// 最良の 1 件。しきい値を満たす位置が無ければ `None`。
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
    let deadline = opts.deadline.map(|d| start + d);
    let (out, mut report) = search(image, template, &opts.mask, opts, Mode::Best, 0, deadline)?;
    report.elapsed = start.elapsed();
    let m = out
        .cands
        .first()
        .map(|c| to_match(c, template.width(), template.height()));
    Ok((m, report))
}

/// しきい値を満たす全件を NMS にかけ、良い順に並べたもの。
pub fn find_all(image: &Image, template: &Image, opts: &MatchOptions) -> Result<Vec<Match>> {
    Ok(find_all_with_report(image, template, opts)?.0)
}

/// [`find_all`] と、探索の報告。
pub fn find_all_with_report(
    image: &Image,
    template: &Image,
    opts: &MatchOptions,
) -> Result<(Vec<Match>, MatchReport)> {
    let start = Instant::now();
    let deadline = opts.deadline.map(|d| start + d);
    let (out, mut report) = search(image, template, &opts.mask, opts, Mode::All, 0, deadline)?;
    let dims = [(template.width(), template.height())];
    let kept = nms(out.cands, &dims, opts.max_overlap, opts.limit);
    report.elapsed = start.elapsed();
    Ok((
        kept.iter()
            .map(|c| to_match(c, dims[0].0, dims[0].1))
            .collect(),
        report,
    ))
}

/// 全位置のスコア。大きさ `(W-w+1)×(H-h+1)` の `f32` のグレーの画像 (ROI があれば ROI の中)。
pub fn score_map(image: &Image, template: &Image, opts: &MatchOptions) -> Result<Image> {
    let start = Instant::now();
    let deadline = opts.deadline.map(|d| start + d);
    let (out, _) = search(image, template, &opts.mask, opts, Mode::Map, 0, deadline)?;
    let mut buf = ImageBuf::new(
        out.nx as u32,
        out.ny as u32,
        PixelFormat::new(SampleType::F32, Layout::Gray),
    )?;
    for y in 0..out.ny {
        buf.row_f32_mut(y as u32)
            .copy_from_slice(&out.map[y * out.nx..(y + 1) * out.nx]);
    }
    Ok(buf.into_image())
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

fn search(
    image: &Image,
    template: &Image,
    mask: &MaskMode,
    opts: &MatchOptions,
    mode: Mode,
    tpl: u32,
    deadline: Option<Instant>,
) -> Result<(Outcome, MatchReport)> {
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
    let prep = Prepared::new(&area, template, mask, opts.metric, opts.tolerance)?;
    let thr_key = if mode == Mode::Map {
        None
    } else {
        opts.threshold
            .resolve(opts.metric)?
            .map(|t| key_of(opts.metric, t))
    };

    let prunable = mode != Mode::Map && opts.metric.is_correlation() && BlockPlan::supported(&prep);
    let route = match opts.path {
        Path::Reference => Route::Reference,
        Path::Direct => Route::Direct,
        Path::Pruned if prunable => Route::Pruned,
        Path::Pruned => Route::Direct,
        Path::Auto if prunable && prep.w * prep.h >= 256 => Route::Pruned,
        Path::Auto => Route::Direct,
    };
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
            None => BlockPlan::default_block(&prep),
        };
        Some(BlockPlan::new(&prep, mb))
    } else {
        None
    };
    let kernels = Kernels::select();
    let job = Job {
        img: &area,
        prep: &prep,
        metric: opts.metric,
        thr_key,
        mode,
        route,
        plan: plan.as_ref(),
        kernels,
        cancel: opts.cancel.as_ref(),
        deadline,
        tpl,
    };
    let mut out = engine::run(&job)?;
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
        simd: kernels.level.name(),
        positions: out.counts.positions,
        bounded: out.counts.bounded,
        pruned: out.counts.pruned,
        evaluated: out.counts.evaluated,
        candidates: if mode == Mode::Map {
            0
        } else {
            out.cands.len() as u64
        },
        elapsed: Duration::ZERO,
    };
    Ok((out, report))
}
