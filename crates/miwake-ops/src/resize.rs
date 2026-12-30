//! 拡大と縮小。
//!
//! 横、縦の順に、分離した 2 回の畳み込みで再標本化する。座標は画素の中心を合わせ
//! (`src = (dst + 0.5) × src_len / dst_len - 0.5`)、縮小ではフィルタの台を縮小率に合わせて
//! 広げる。箱で縮小するときは、画素の中心の距離に代えて区間が重なる長さを重みにする。
//! 画像の外にはみ出すタップは捨て、残りの重みの和が 1 になるよう正規化し直す
//! (Pillow と同じ)。大きさが変わらない軸は、畳み込まずにそのまま写す (Mitchell のように
//! 補間しないフィルタでも、同じ大きさならぼけない)。
//!
//! 整数の画像は、重みを 14 ビットの固定小数 (重みの累積和を丸めた差。各重みの誤差は 1 未満で、
//! 和はちょうど `1 << 14`) にして整数で畳み込む。
//! 横の結果は 7 ビットの余分な精度を持って縦に渡し、最後にだけ丸めて (最近接、ちょうど半分は
//! 切り上げ) 0〜最大値に収める。積和の型は、重みから求めた値の上限に応じて `i32`、`i64`、
//! `i128` から選ぶので、あふれない。結果は OS・CPU・スレッド数によらずビット単位で同じになる。
//! 縦の畳み込みは入力の行を上から流しながら行い、途中の値はフィルタの台ほどの行数しか持たない
//! (縦横比の極端な画像でも、使うメモリは出力の数行ぶんで済む)。
//!
//! 非乗算のアルファを持つ画像は、色にアルファを掛けた値 (整数では丸めない積 `c × a`) を
//! 畳み込み、最後に色の積和をアルファの積和で割って戻す (丸めたアルファが 0 なら色は 0)。
//! 透明な画素の色がにじまず、一様な画像は色もアルファも変わらない。乗算済みの印のある画像は
//! そのまま畳み込み、整数では色をアルファ以下に収める。

use std::collections::VecDeque;
use std::marker::PhantomData;
use std::num::NonZeroU32;
use std::ops::{Add, AddAssign, Div, Mul, Sub};
use std::sync::OnceLock;

use miwake_core::{ColorSpace, Error, Image, ImageBuf, Rect, Result, SampleType};

use crate::pixel::{self, IntSample, SampleMath};

mod box_reduce;

/// 縦と横の両方を指定したときの合わせ方。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Fit {
    /// 指定した大きさにそのまま引き伸ばす (縦横比は保たない)。
    #[default]
    Stretch,
    /// 縦横比を保ち、指定した枠に収まる最大の大きさにする。
    Contain,
    /// 縦横比を保ち、指定した枠を覆う最小の大きさにしてから、中央を枠の大きさで切り出す。
    Cover,
}

impl Fit {
    /// 名前から作る (`stretch` / `contain` / `cover`)。大文字と小文字は区別しない。
    pub fn parse(name: &str) -> Result<Fit> {
        match name.trim().to_ascii_lowercase().as_str() {
            "stretch" => Ok(Fit::Stretch),
            "contain" => Ok(Fit::Contain),
            "cover" => Ok(Fit::Cover),
            other => Err(Error::invalid(format!(
                "unknown fit {other:?} (expected stretch, contain or cover)"
            ))),
        }
    }
}

/// 再標本化のフィルタ。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Filter {
    /// 最近傍。出力の画素の中心にある入力の画素を取る。
    Nearest,
    /// 箱 (台 0.5)。縮小では入力と出力の画素が重なる面積に応じて加重平均する。
    Box,
    /// 双線形 (三角、台 1)。
    Bilinear,
    /// 双 3 次 (Catmull-Rom、a = -0.5、台 2)。
    Bicubic,
    /// Mitchell-Netravali (B = C = 1/3、台 2)。
    Mitchell,
    /// Lanczos (3 ローブ、台 3)。
    #[default]
    Lanczos3,
}

impl Filter {
    /// 名前から作る。大文字と小文字は区別しない。
    ///
    /// `nearest`、`box`、`bilinear` (`linear`、`triangle`)、`bicubic` (`cubic`、`catmullrom`、
    /// `catmull-rom`)、`mitchell`、`lanczos3` (`lanczos`)。
    pub fn parse(name: &str) -> Result<Filter> {
        match name.trim().to_ascii_lowercase().as_str() {
            "nearest" => Ok(Filter::Nearest),
            "box" => Ok(Filter::Box),
            "bilinear" | "linear" | "triangle" => Ok(Filter::Bilinear),
            "bicubic" | "cubic" | "catmullrom" | "catmull-rom" => Ok(Filter::Bicubic),
            "mitchell" => Ok(Filter::Mitchell),
            "lanczos3" | "lanczos" => Ok(Filter::Lanczos3),
            other => Err(Error::invalid(format!(
                "unknown filter {other:?} (expected nearest, box, bilinear, bicubic, mitchell or lanczos3)"
            ))),
        }
    }

    /// 縮小しないときのフィルタの台 (半径)。
    fn support(self) -> f64 {
        match self {
            Filter::Nearest | Filter::Box => 0.5,
            Filter::Bilinear => 1.0,
            Filter::Bicubic | Filter::Mitchell => 2.0,
            Filter::Lanczos3 => 3.0,
        }
    }

    /// 中心から `x` 離れた位置の重み (正規化する前)。
    fn kernel(self, x: f64) -> f64 {
        match self {
            Filter::Nearest | Filter::Box => {
                if x > -0.5 && x <= 0.5 {
                    1.0
                } else {
                    0.0
                }
            }
            Filter::Bilinear => {
                let x = x.abs();
                if x < 1.0 { 1.0 - x } else { 0.0 }
            }
            Filter::Bicubic => {
                const A: f64 = -0.5;
                let x = x.abs();
                if x < 1.0 {
                    ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
                } else if x < 2.0 {
                    (((x - 5.0) * x + 8.0) * x - 4.0) * A
                } else {
                    0.0
                }
            }
            Filter::Mitchell => {
                const B: f64 = 1.0 / 3.0;
                const C: f64 = 1.0 / 3.0;
                let x = x.abs();
                if x < 1.0 {
                    ((12.0 - 9.0 * B - 6.0 * C) * x * x * x
                        + (-18.0 + 12.0 * B + 6.0 * C) * x * x
                        + (6.0 - 2.0 * B))
                        / 6.0
                } else if x < 2.0 {
                    ((-B - 6.0 * C) * x * x * x
                        + (6.0 * B + 30.0 * C) * x * x
                        + (-12.0 * B - 48.0 * C) * x
                        + (8.0 * B + 24.0 * C))
                        / 6.0
                } else {
                    0.0
                }
            }
            Filter::Lanczos3 => {
                if (-3.0..3.0).contains(&x) {
                    sinc(x) * sinc(x / 3.0)
                } else {
                    0.0
                }
            }
        }
    }
}

/// `sin(πx) / (πx)`。
fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        libm::sin(px) / px
    }
}

/// 出力の大きさの指定 ([`ResizeOptions::target`])。辺の長さは 0 にできない。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TargetSize {
    /// 幅だけ。高さは縦横比を保って決める。
    Width(NonZeroU32),
    /// 高さだけ。幅は縦横比を保って決める。
    Height(NonZeroU32),
    /// 幅と高さ。合わせ方は [`ResizeOptions::fit`] に従う。
    Size {
        /// 幅。
        width: NonZeroU32,
        /// 高さ。
        height: NonZeroU32,
    },
}

impl TargetSize {
    /// 省略できる幅と高さから作る。両方とも無いか、0 があればエラー。
    ///
    /// JSON や言語の拡張のキーワード引数 (`width`、`height`) から作るときに使う。
    pub fn from_sides(width: Option<u32>, height: Option<u32>) -> Result<TargetSize> {
        let side = |v: Option<u32>| match v {
            None => Ok(None),
            Some(v) => NonZeroU32::new(v).map(Some).ok_or(()),
        };
        match (side(width), side(height)) {
            (Ok(Some(width)), Ok(Some(height))) => Ok(TargetSize::Size { width, height }),
            (Ok(Some(width)), Ok(None)) => Ok(TargetSize::Width(width)),
            (Ok(None), Ok(Some(height))) => Ok(TargetSize::Height(height)),
            (Ok(None), Ok(None)) => Err(Error::invalid("resize needs a width, a height or both")),
            _ => {
                let show = |v: Option<u32>| v.map_or("auto".to_string(), |v| v.to_string());
                Err(Error::invalid(format!(
                    "resize width and height must be positive (got {}x{})",
                    show(width),
                    show(height)
                )))
            }
        }
    }

    /// 指定した幅。高さだけの指定なら `None`。
    pub fn width(self) -> Option<u32> {
        match self {
            TargetSize::Width(w) | TargetSize::Size { width: w, .. } => Some(w.get()),
            TargetSize::Height(_) => None,
        }
    }

    /// 指定した高さ。幅だけの指定なら `None`。
    pub fn height(self) -> Option<u32> {
        match self {
            TargetSize::Height(h) | TargetSize::Size { height: h, .. } => Some(h.get()),
            TargetSize::Width(_) => None,
        }
    }
}

/// [`resize`] の指定。
///
/// 大きさの無い指定には意味が無いので、`Default` は持たない。[`ResizeOptions::width`]、
/// [`ResizeOptions::height`]、[`ResizeOptions::size`] (0 はエラー) か [`ResizeOptions::new`] で
/// 作り、ほかの項目は既定 ([`Fit::Stretch`]、[`Filter::Lanczos3`]、`linear = false`) から
/// フィールドへの代入か `with_*` で変える。項目を足せるよう、構造体の式では作れない。
///
/// ```
/// use miwake_ops::resize::{Filter, Fit, ResizeOptions};
///
/// # fn main() -> miwake_core::Result<()> {
/// let thumb = ResizeOptions::width(320)?;
/// let cover = ResizeOptions::size(320, 240)?.with_fit(Fit::Cover).with_filter(Filter::Box);
/// assert_eq!(thumb.target.height(), None);
/// assert_eq!(cover.fit, Fit::Cover);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct ResizeOptions {
    /// 出力の大きさ。
    pub target: TargetSize,
    /// 幅と高さの両方を指定したときの合わせ方。
    pub fit: Fit,
    /// 再標本化のフィルタ。
    pub filter: Filter,
    /// sRGB の値をリニアに直してから計算し、sRGB に戻す。
    pub linear: bool,
}

impl ResizeOptions {
    /// 大きさ `target` の指定。ほかの項目は既定 ([`Fit::Stretch`]、[`Filter::Lanczos3`]、
    /// `linear = false`)。
    pub fn new(target: TargetSize) -> ResizeOptions {
        ResizeOptions {
            target,
            fit: Fit::Stretch,
            filter: Filter::Lanczos3,
            linear: false,
        }
    }

    /// 幅だけの指定 (高さは縦横比を保って決める)。0 はエラー。
    pub fn width(width: u32) -> Result<ResizeOptions> {
        TargetSize::from_sides(Some(width), None).map(ResizeOptions::new)
    }

    /// 高さだけの指定 (幅は縦横比を保って決める)。0 はエラー。
    pub fn height(height: u32) -> Result<ResizeOptions> {
        TargetSize::from_sides(None, Some(height)).map(ResizeOptions::new)
    }

    /// 幅と高さの指定 (合わせ方は [`ResizeOptions::fit`])。0 はエラー。
    pub fn size(width: u32, height: u32) -> Result<ResizeOptions> {
        TargetSize::from_sides(Some(width), Some(height)).map(ResizeOptions::new)
    }

    /// 合わせ方を変えたもの。
    pub fn with_fit(self, fit: Fit) -> ResizeOptions {
        ResizeOptions { fit, ..self }
    }

    /// フィルタを変えたもの。
    pub fn with_filter(self, filter: Filter) -> ResizeOptions {
        ResizeOptions { filter, ..self }
    }

    /// リニア光で計算するかどうかを変えたもの。
    pub fn with_linear(self, linear: bool) -> ResizeOptions {
        ResizeOptions { linear, ..self }
    }
}

/// 拡大または縮小する。
///
/// 幅と高さの片方だけなら、もう片方は縦横比を保って `max(1, round(...))` にする。両方なら
/// `fit` に従う ([`Fit::Contain`] は枠に収まる最大、[`Fit::Cover`] は枠を覆う最小にして
/// 中央を切り出す。切り出す位置は `floor((拡大縮小後 - 枠) / 2)`)。縦横比から決めた辺が
/// `u32` に収まらなければエラー。出力の大きさが入力と同じなら、入力をそのまま (複製、
/// [`Fit::Cover`] で切り出すときは切り出したビュー) 返す。
///
/// `linear` なら、色のチャネルを sRGB からリニアに直した浮動小数点で計算し、sRGB に戻す
/// (アルファはそのまま。色空間の印が [`ColorSpace::Linear`] の画像と [`Filter::Nearest`] では
/// 何もしない。印が `Unknown` の画像は sRGB とみなす)。整数の画像では、このときも結果は
/// ビット単位で同じになる。乗算済みの画像は、読むときに色をアルファで割ってからリニアにし、
/// 書き出すときに出力のアルファを掛け直す (丸めは最後の 1 回だけ)。
///
/// 乗算済みの整数の画像では、リンギングで色がアルファを超えないよう、色をアルファ以下に
/// 収める。`f32` の画像は `f64` で積和を取り、結果を 0〜1 に収めない (Lanczos などの
/// リンギングでわずかに範囲を外れることがある。非乗算のアルファを持つ画像では、アルファの
/// 積和がごく小さい画素の色が大きく外れることもある)。ICC プロファイルと色空間の印は引き継ぐ。
pub fn resize(img: &Image, opts: &ResizeOptions) -> Result<Image> {
    let target = target_for(img, opts)?;
    resample(img, target, opts.filter, opts.linear)
}

/// 指定した大きさにそのまま (縦横比を保たずに) 拡大または縮小する。
///
/// `resize` の [`Fit::Stretch`]、`linear = false` と同じ。
pub fn resize_exact(img: &Image, width: u32, height: u32, filter: Filter) -> Result<Image> {
    resize(
        img,
        &ResizeOptions::size(width, height)?.with_filter(filter),
    )
}

/// 出力の窓。入力を `virt_w` × `virt_h` に拡大縮小した画像の、(`x0`, `y0`) から
/// `out_w` × `out_h` を作る。拡大縮小した画像そのものは作らないので、その大きさは `u32` を
/// 超えてもよい ([`Fit::Cover`] で極端に細長い画像を切り出すとき)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Target {
    virt_w: u64,
    virt_h: u64,
    x0: u64,
    y0: u64,
    out_w: u32,
    out_h: u32,
}

impl Target {
    /// 切り出さない窓。
    fn full(width: u32, height: u32) -> Target {
        Target {
            virt_w: width as u64,
            virt_h: height as u64,
            x0: 0,
            y0: 0,
            out_w: width,
            out_h: height,
        }
    }
}

/// `len × num / den` を最近接 (ちょうど半分は切り上げ) に丸め、1 以上にする。
fn scale_len(len: u32, num: u32, den: u32) -> u64 {
    // 結果は (2^32 - 1)^2 + 1 以下なので u64 に収まる
    let v = (2 * len as u128 * num as u128 + den as u128) / (2 * den as u128);
    v.max(1) as u64
}

/// 縦横比から決めた出力の大きさ。`u32` に収まらなければエラー。
fn output_len(v: u64) -> Result<u32> {
    u32::try_from(v)
        .map_err(|_| Error::LimitExceeded(format!("resized image would be {v} pixels long")))
}

fn target_for(img: &Image, opts: &ResizeOptions) -> Result<Target> {
    let (w, h) = (img.width(), img.height());
    Ok(match opts.target {
        TargetSize::Width(tw) => {
            let tw = tw.get();
            Target::full(tw, output_len(scale_len(h, tw, w))?)
        }
        TargetSize::Height(th) => {
            let th = th.get();
            Target::full(output_len(scale_len(w, th, h))?, th)
        }
        TargetSize::Size { width, height } => {
            let (tw, th) = (width.get(), height.get());
            // 幅で決まるのは tw / w <= th / h のとき (Contain)、tw / w >= th / h のとき (Cover)
            let by_width = tw as u64 * h as u64;
            let by_height = th as u64 * w as u64;
            match opts.fit {
                Fit::Stretch => Target::full(tw, th),
                Fit::Contain => {
                    if by_width <= by_height {
                        Target::full(tw, scale_len(h, tw, w).min(th as u64) as u32)
                    } else {
                        Target::full(scale_len(w, th, h).min(tw as u64) as u32, th)
                    }
                }
                Fit::Cover => {
                    if by_width >= by_height {
                        let virt_h = scale_len(h, tw, w).max(th as u64);
                        Target {
                            virt_w: tw as u64,
                            virt_h,
                            x0: 0,
                            y0: (virt_h - th as u64) / 2,
                            out_w: tw,
                            out_h: th,
                        }
                    } else {
                        let virt_w = scale_len(w, th, h).max(tw as u64);
                        Target {
                            virt_w,
                            virt_h: th as u64,
                            x0: (virt_w - tw as u64) / 2,
                            y0: 0,
                            out_w: tw,
                            out_h: th,
                        }
                    }
                }
            }
        }
    })
}

fn resample(img: &Image, t: Target, filter: Filter, linear: bool) -> Result<Image> {
    let same_w = t.virt_w == img.width() as u64;
    let same_h = t.virt_h == img.height() as u64;
    // 大きさが変わらない軸は、切り出すだけ (そのときの x0、y0 は入力の中なので u32 に収まる)
    let crop = Rect::new(
        if same_w { t.x0 as u32 } else { 0 },
        if same_h { t.y0 as u32 } else { 0 },
        if same_w { t.out_w } else { img.width() },
        if same_h { t.out_h } else { img.height() },
    );
    let mut src = if crop == img.bounds() {
        img.clone()
    } else {
        img.crop(crop)?
    };
    if same_w && same_h {
        return Ok(src);
    }
    let linear =
        linear && filter != Filter::Nearest && img.format().color_space != ColorSpace::Linear;
    let mut buf = ImageBuf::new(t.out_w, t.out_h, src.format())?;
    if filter == Filter::Nearest {
        nearest(&src, &t, same_w, same_h, &mut buf);
    } else if let Some(block) = box_reduce::Block::new(&src, t, filter, linear) {
        block.reduce(&src, &mut buf);
    } else {
        let h = match same_w {
            true => None,
            false => {
                let mut weights = Weights::new(src.width(), t.virt_w, t.x0, t.out_w, filter)?;
                if t.virt_w > u64::from(t.out_w) {
                    src = weights.crop_columns(src)?;
                }
                Some(weights)
            }
        };
        let v = match same_h {
            true => None,
            false => Some(Weights::new(src.height(), t.virt_h, t.y0, t.out_h, filter)?),
        };
        let axes = Axes {
            h: h.as_ref(),
            v: v.as_ref(),
        };
        match (src.sample_type(), linear) {
            (SampleType::U8, false) => resample_int::<u8>(&src, &axes, &mut buf),
            (SampleType::U16, false) => resample_int::<u16>(&src, &axes, &mut buf),
            (SampleType::U8, true) => resample_float::<u8>(&src, &axes, true, &mut buf),
            (SampleType::U16, true) => resample_float::<u16>(&src, &axes, true, &mut buf),
            (SampleType::F32, linear) => resample_float::<f32>(&src, &axes, linear, &mut buf),
        }
    }
    Ok(buf.into_image().inherit_metadata(img))
}

/// 最近傍。出力の画素の中心 `(i + 0.5) × src / dst` を含む入力の画素を取る。
fn nearest(src: &Image, t: &Target, same_w: bool, same_h: bool, buf: &mut ImageBuf) {
    let index = |i: u32, offset: u64, src_len: u32, virt_len: u64, same: bool| {
        if same {
            i
        } else {
            let v =
                (2 * (offset as u128 + i as u128) + 1) * src_len as u128 / (2 * virt_len as u128);
            v.min(src_len as u128 - 1) as u32
        }
    };
    let xs: Vec<u32> = (0..t.out_w)
        .map(|i| index(i, t.x0, src.width(), t.virt_w, same_w))
        .collect();
    let ys: Vec<u32> = (0..t.out_h)
        .map(|i| index(i, t.y0, src.height(), t.virt_h, same_h))
        .collect();
    let bpp = src.bytes_per_pixel();
    let parallel = is_large_job(src, buf);
    let rows = pixel::default_band_rows(t.out_w);
    for_each_row_in_bands(buf, rows, parallel, |y, out| {
        pick_pixels(src.row(ys[y as usize]), &xs, out, bpp)
    });
}

/// 出力の各行で `f(行番号, 行のバイト列)` を呼ぶ ([`pixel::for_each_row`] と同じ形)。束の行数
/// `rows` と、並列にするかどうか `parallel` を呼び出し側が決める。
fn for_each_row_in_bands(
    buf: &mut ImageBuf,
    rows: usize,
    parallel: bool,
    f: impl Fn(u32, &mut [u8]) + Sync + Send,
) {
    let stride = buf.stride();
    pixel::for_each_band(buf, rows, parallel, |y0, band| {
        for (i, out) in band.chunks_exact_mut(stride).enumerate() {
            f(y0 + i as u32, out);
        }
    });
}

/// 行 `row` から、位置 `xs` の画素を順に集める。
fn pick_pixels(row: &[u8], xs: &[u32], out: &mut [u8], bpp: usize) {
    fn go<const N: usize>(row: &[u8], xs: &[u32], out: &mut [u8]) {
        let (row, _) = row.as_chunks::<N>();
        for (o, &x) in out.as_chunks_mut::<N>().0.iter_mut().zip(xs) {
            *o = row[x as usize];
        }
    }
    pixel::by_pixel_bytes!(bpp, N => go::<N>(row, xs, out))
}

/// 入力か出力が大きく、並列にする価値があるかどうか。
fn is_large_job(src: &Image, buf: &ImageBuf) -> bool {
    pixel::is_large(
        src.pixel_count()
            .max(buf.width() as u64 * buf.height() as u64),
    )
}

/// 1 つの軸の再標本化の重み。
///
/// 出力の位置 `i` は、入力の `[start[i], start[i] + taps[i])` (窓) を読む。窓の始まりと
/// 終わりは、どちらも `i` について減らない (縦の畳み込みはこれを前提に入力の行を流す)。
struct Weights<W> {
    /// 出力の位置ごとの、窓の始まり。
    start: Vec<usize>,
    /// 出力の位置ごとのタップの数 (1 以上)。
    taps: Vec<usize>,
    /// タップの数の最大 (`w` の 1 区画の大きさ)。
    ksize: usize,
    /// 縮小かどうか (入力のほうが長い)。
    shrink: bool,
    /// 重み。出力の位置ごとに `ksize` 個 (使わない分は 0)。
    w: Vec<W>,
}

impl<W> Weights<W> {
    /// Cover で出力に使う列だけを作業行に読み込む。元の幅で決めた重みと
    /// 端の窓を保ち、入力の切り出しに合わせて各窓の開始位置だけを移す。
    fn crop_columns(&mut self, src: Image) -> Result<Image> {
        let (lo, hi) = self.span(0, self.start.len());
        if lo == 0 && hi == src.width() as usize {
            return Ok(src);
        }
        let view = src.crop(Rect::new(lo as u32, 0, (hi - lo) as u32, src.height()))?;
        for start in &mut self.start {
            *start -= lo;
        }
        Ok(view)
    }

    /// 出力の位置 `[i0, i1)` が読む入力の範囲。
    fn span(&self, i0: usize, i1: usize) -> (usize, usize) {
        let lo = self.start[i0..i1].iter().copied().min().unwrap_or(0);
        let hi = (i0..i1).map(|i| self.end(i)).max().unwrap_or(lo);
        (lo, hi)
    }

    /// 出力の位置 `i` の窓の終わり (含まない)。
    fn end(&self, i: usize) -> usize {
        self.start[i] + self.taps[i]
    }

    /// 同じ窓で、重みだけを差し替える。
    fn with<V>(&self, w: Vec<V>) -> Weights<V> {
        Weights {
            start: self.start.clone(),
            taps: self.taps.clone(),
            ksize: self.ksize,
            shrink: self.shrink,
            w,
        }
    }

    /// 出力の位置 `i` の重み。
    fn of(&self, i: usize) -> &[W] {
        &self.w[i * self.ksize..][..self.taps[i]]
    }
}

/// 固定小数の重みのビット数。
const WEIGHT_BITS: u32 = 14;
/// 固定小数の 1。
const ONE: i32 = 1 << WEIGHT_BITS;
/// 横の結果に残す、余分な精度のビット数。
const EXTRA_BITS: u32 = 7;

impl Weights<f64> {
    /// 長さ `src_len` の軸を `virt_len` に拡大縮小したときの、出力の位置
    /// `[offset, offset + count)` の重み (正規化した `f64`)。
    ///
    /// 重みの表 (出力の位置の数 × タップの数の最大) がアドレス空間に収まらなければエラー。
    fn new(
        src_len: u32,
        virt_len: u64,
        offset: u64,
        count: u32,
        filter: Filter,
    ) -> Result<Weights<f64>> {
        let scale = src_len as f64 / virt_len as f64;
        let filterscale = scale.max(1.0);
        let support = filter.support() * filterscale;
        let inv = 1.0 / filterscale;
        let center = |i: usize| ((offset + i as u64) as f64 + 0.5) * scale;
        let shrink = src_len as u64 > virt_len;
        // 箱で縮小するときは、入力の 1 画素を virt_len、出力の 1 画素を src_len と数える。
        // 境界はすべて整数で、右端でも virt_len × src_len < 2^64。
        let box_interval = |i: usize| {
            (filter == Filter::Box && shrink).then(|| {
                let left = (offset + i as u64) * src_len as u64;
                (left, left + src_len as u64)
            })
        };
        let count = count as usize;
        let last = src_len as i64 - 1;
        let mut start = Vec::with_capacity(count);
        let mut taps = Vec::with_capacity(count);
        for i in 0..count {
            if let Some((left, right)) = box_interval(i) {
                let lo = left / virt_len;
                start.push(lo as usize);
                taps.push((right.div_ceil(virt_len) - lo) as usize);
                continue;
            }
            // 窓は Pillow と同じく、0.5 を足して 0 の方向に切り捨てる。丸めの誤差で空にならないよう
            // 少なくとも 1 タップにする (どちらの端も単調に増えるまま)
            let c = center(i);
            let lo = ((c - support + 0.5) as i64).clamp(0, last);
            let hi = ((c + support + 0.5) as i64).clamp(lo + 1, last + 1);
            start.push(lo as usize);
            taps.push((hi - lo) as usize);
        }
        let ksize = taps.iter().copied().max().unwrap_or(1);
        let len = count
            .checked_mul(ksize)
            .filter(|&n| n <= isize::MAX as usize / size_of::<f64>())
            .ok_or_else(|| {
                Error::LimitExceeded(format!(
                    "resampling {src_len} pixels to {count} needs too large a weight table"
                ))
            })?;
        let mut w = vec![0.0f64; len];
        for (i, k) in w.chunks_exact_mut(ksize).enumerate() {
            let lo = start[i];
            let k = &mut k[..taps[i]];
            if let Some((left, right)) = box_interval(i) {
                for (t, v) in k.iter_mut().enumerate() {
                    let x = (lo + t) as u64 * virt_len;
                    let overlap = right.min(x + virt_len) - left.max(x);
                    *v = overlap as f64 / src_len as f64;
                }
                continue;
            }
            let c = center(i);
            let mut sum = 0.0;
            for (t, v) in k.iter_mut().enumerate() {
                *v = filter.kernel(((lo + t) as f64 - c + 0.5) * inv);
                sum += *v;
            }
            if sum != 0.0 && sum.is_finite() {
                for v in k.iter_mut() {
                    *v /= sum;
                }
            } else {
                // 重みの和が 0 (起きないはずだが): 窓の平均にする
                let n = k.len() as f64;
                k.fill(1.0 / n);
            }
        }
        Ok(Weights {
            start,
            taps,
            ksize,
            shrink,
            w,
        })
    }

    /// 14 ビットの固定小数にした重みと、出力の位置ごとの重みの絶対値の和の最大。
    ///
    /// 重みの累積和を丸め、その差を各タップの重みにする (丸めの誤差を次のタップへ送る)。
    /// 各位置の和はちょうど `1 << 14` になり、各重みの誤差は 1 未満で、累積の誤差も 0.5 以下に
    /// 収まる。誤差を 1 つの重みにまとめて足すと、タップの多い強い縮小 (箱で 1000 分の 1 など)
    /// で重みが大きく偏るため、この方法を使う。
    fn fixed(&self) -> (Vec<i32>, u128) {
        let mut q = vec![0i32; self.w.len()];
        let mut max_abs = 0u128;
        for i in 0..self.start.len() {
            let taps = self.taps[i];
            let w = &self.w[i * self.ksize..][..taps];
            let qi = &mut q[i * self.ksize..][..taps];
            let mut exact = 0.0f64;
            let mut prev = 0i64;
            for (t, (&f, qv)) in w.iter().zip(qi.iter_mut()).enumerate() {
                exact += f;
                let cum = if t + 1 == taps {
                    ONE as i64
                } else {
                    (exact * ONE as f64).round() as i64
                };
                *qv = (cum - prev) as i32;
                prev = cum;
            }
            let abs: u128 = qi.iter().map(|&v| v.unsigned_abs() as u128).sum();
            max_abs = max_abs.max(abs);
        }
        (q, max_abs)
    }
}

/// 横と縦の重み。大きさが変わらない軸は `None`。
struct Axes<'a> {
    h: Option<&'a Weights<f64>>,
    v: Option<&'a Weights<f64>>,
}

/// 再標本化の計算の型 (整数の固定小数か、浮動小数点か)。
///
/// 行の束ごとの進め方 ([`run`]) は共通で、値の読み込み、積和、書き出しだけを差し替える。
trait Kernel: Sync {
    /// 重みの型。
    type W: Copy + Send + Sync;
    /// 途中の値 (読み込んだ行と、縦に渡す横の結果) の型。
    type Value: Copy + Default + Send + Sync;
    /// 積和の型。
    type Acc: Copy + Default + Send + Sync;
    /// 出力のサンプルの型。
    type Out: bytemuck::Pod;

    /// 入力の 1 行を、計算に使う値の列にする。
    fn load(&self, row: &[u8], out: &mut [Self::Value]);
    /// 1 行を横に畳み込み、出力の位置ごとの積和を `out` に書く。
    fn convolve(&self, w: &Weights<Self::W>, input: &[Self::Value], out: &mut [Self::Acc]);
    /// 横の積和を、縦に渡す値にする。
    fn carry(&self, acc: Self::Acc) -> Self::Value;
    /// 縦の 1 タップぶんを足す (`acc += row × w`)。
    fn add_row(&self, acc: &mut [Self::Acc], row: &[Self::Value], w: Self::W);
    /// 積和を出力のサンプルにする。`passes` は畳み込んだ回数 (1 か 2)。
    fn finish(&self, acc: &[Self::Acc], passes: u32, out: &mut [Self::Out]);
}

/// 出力のすべての行を計算する。
///
/// 縦に畳み込むときは、出力の行の束ごとに、その束が読む入力の行を上から順に横に畳み込みながら
/// 縦に畳み込む (拡大は [`gather`]、縮小は [`scatter`])。どちらも途中の値はフィルタの台ほどの
/// 行数しか持たないので、縦横比の極端な画像でも使うメモリは増えない。束の境目の入力の行は
/// 両方の束で計算するが、各行の結果は束の切り方によらない。
fn run<K: Kernel>(
    k: &K,
    src: &Image,
    h: Option<&Weights<K::W>>,
    v: Option<&Weights<K::W>>,
    buf: &mut ImageBuf,
) {
    let out_len = buf.width() as usize * src.channels();
    let stride = buf.stride();
    let parallel = is_large_job(src, buf);
    let Some(v) = v else {
        // 横だけ: 行ごとに読み、畳み込み、書き出す
        let Some(h) = h else {
            return;
        };
        let rows = pixel::default_band_rows(buf.width());
        pixel::for_each_band(buf, rows, parallel, |y0, band| {
            let mut load = vec![K::Value::default(); src.width() as usize * src.channels()];
            let mut acc = vec![K::Acc::default(); out_len];
            for (i, out) in band.chunks_exact_mut(stride).enumerate() {
                k.load(src.row(y0 + i as u32), &mut load);
                k.convolve(h, &load, &mut acc);
                k.finish(&acc, 1, pixel::cast_mut(out));
            }
        });
        return;
    };
    let rows = vertical_band_rows(buf.height(), src.height(), parallel);
    let passes = if h.is_some() { 2 } else { 1 };
    pixel::for_each_band(buf, rows, parallel, |y0, band| {
        let mut source = Rows::new(k, src, h, out_len);
        let outs = band.chunks_exact_mut(stride);
        if v.shrink {
            scatter(k, &mut source, v, y0 as usize, outs, out_len, passes);
        } else {
            gather(k, &mut source, v, y0 as usize, outs, out_len, passes);
        }
    });
}

/// 縦に渡す入力の行を作る。入力の行を読み、横の大きさが変わるなら横に畳み込む。
struct Rows<'a, K: Kernel> {
    k: &'a K,
    src: &'a Image,
    h: Option<&'a Weights<K::W>>,
    /// 読み込んだ入力の行。
    load: Vec<K::Value>,
    /// 横の積和。
    acc: Vec<K::Acc>,
}

impl<'a, K: Kernel> Rows<'a, K> {
    fn new(k: &'a K, src: &'a Image, h: Option<&'a Weights<K::W>>, out_len: usize) -> Self {
        let (load, acc) = if h.is_some() {
            let in_len = src.width() as usize * src.channels();
            (
                vec![K::Value::default(); in_len],
                vec![K::Acc::default(); out_len],
            )
        } else {
            (Vec::new(), Vec::new())
        };
        Rows {
            k,
            src,
            h,
            load,
            acc,
        }
    }

    /// 入力の行 `y` を、縦に渡す値にして `out` に書く。
    fn produce(&mut self, y: usize, out: &mut [K::Value]) {
        let row = self.src.row(y as u32);
        match self.h {
            Some(h) => {
                self.k.load(row, &mut self.load);
                self.k.convolve(h, &self.load, &mut self.acc);
                for (o, &a) in out.iter_mut().zip(&self.acc) {
                    *o = self.k.carry(a);
                }
            }
            None => self.k.load(row, out),
        }
    }
}

/// 拡大の縦の畳み込み。出力の行ごとに、窓の入力の行を輪のバッファから集めて足す。
///
/// バッファは窓の最大 (`ksize` 行) だけ持つ。窓は単調に進むので、各入力の行は束の中で 1 回だけ作る。
fn gather<'o, K: Kernel>(
    k: &K,
    source: &mut Rows<'_, K>,
    v: &Weights<K::W>,
    y0: usize,
    outs: impl Iterator<Item = &'o mut [u8]>,
    out_len: usize,
    passes: u32,
) {
    let cap = v.ksize;
    let mut ring = vec![K::Value::default(); cap * out_len];
    let mut held = vec![usize::MAX; cap];
    let mut acc = vec![K::Acc::default(); out_len];
    for (oy, out) in (y0..).zip(outs) {
        let (start, ws) = (v.start[oy], v.of(oy));
        // 窓は cap 行以下なので、窓の中の行どうしが同じ場所を取り合うことはない
        for sy in start..start + ws.len() {
            let slot = sy % cap;
            if held[slot] != sy {
                source.produce(sy, &mut ring[slot * out_len..][..out_len]);
                held[slot] = sy;
            }
        }
        acc.fill(K::Acc::default());
        for (sy, &w) in (start..).zip(ws) {
            k.add_row(&mut acc, &ring[(sy % cap) * out_len..][..out_len], w);
        }
        k.finish(&acc, passes, pixel::cast_mut(out));
    }
}

/// 縮小の縦の畳み込み。入力の行を上から 1 回ずつ作り、その行が窓に入る出力の行の積和に足す。
///
/// 積和を持つのは、窓が今の入力の行にかかっている出力の行 (フィルタの台ほどの行数) だけ。
/// 各出力の行には窓の中の順に足すので、[`gather`] と同じ結果になる。
fn scatter<'o, K: Kernel>(
    k: &K,
    source: &mut Rows<'_, K>,
    v: &Weights<K::W>,
    y0: usize,
    outs: impl ExactSizeIterator<Item = &'o mut [u8]>,
    out_len: usize,
    passes: u32,
) {
    let end = y0 + outs.len();
    let mut outs = outs;
    let (s0, s1) = v.span(y0, end);
    let mut row = vec![K::Value::default(); out_len];
    // 窓が始まって、まだ終わっていない出力の行 [done, started) の積和
    let mut active: VecDeque<Vec<K::Acc>> = VecDeque::new();
    let mut spare: Vec<Vec<K::Acc>> = Vec::new();
    let (mut done, mut started) = (y0, y0);
    for sy in s0..s1 {
        source.produce(sy, &mut row);
        while started < end && v.start[started] <= sy {
            let mut acc = spare.pop().unwrap_or_default();
            acc.clear();
            acc.resize(out_len, K::Acc::default());
            active.push_back(acc);
            started += 1;
        }
        for (oy, acc) in (done..).zip(active.iter_mut()) {
            let t = sy - v.start[oy];
            if t < v.taps[oy] {
                k.add_row(acc, &row, v.w[oy * v.ksize + t]);
            }
        }
        // 窓の終わりは単調に増えるので、終わる行は先頭から順に並ぶ
        while done < started && v.end(done) <= sy + 1 {
            let (Some(acc), Some(out)) = (active.pop_front(), outs.next()) else {
                return;
            };
            k.finish(&acc, passes, pixel::cast_mut(out));
            spare.push(acc);
            done += 1;
        }
    }
}

/// 縦に畳み込むときの、出力の行の束の大きさ。
///
/// 並列にしないなら 1 束にする。並列なら、入力で 64 行ほどを 1 束にして (束の境目で横の
/// 畳み込みを重ねて計算するぶんを小さくする)、スレッドの数の 2 倍以上の束に分ける。
/// 結果は束の切り方によらない。
fn vertical_band_rows(out_h: u32, src_h: u32, parallel: bool) -> usize {
    if !parallel {
        return out_h as usize;
    }
    let base = (64 * out_h as u64).div_ceil(src_h as u64).max(64);
    let threads = miwake_core::parallel::threads().max(1) as u64;
    let spread = (out_h as u64).div_ceil(threads.saturating_mul(2)).max(8);
    base.min(spread) as usize
}

/// 整数の積和の型 (`i32`、`i64`、`i128`)。
trait Acc:
    Copy
    + Default
    + Send
    + Sync
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + AddAssign
{
    /// 0。
    const ZERO: Self;
    /// 1。
    const ONE: Self;
    /// `i64` から作る (収まる値だけを渡す)。
    fn from_i64(v: i64) -> Self;
    /// `2^shift` で割って最近接に丸める (ちょうど半分は切り上げ)。
    fn shr_round(self, shift: u32) -> Self;
    /// 0〜`max` に収める。
    fn to_sample(self, max: u32) -> u32;
}

macro_rules! impl_acc {
    ($($t:ty),*) => {$(
        impl Acc for $t {
            const ZERO: $t = 0;
            const ONE: $t = 1;
            #[inline]
            fn from_i64(v: i64) -> $t {
                v as $t
            }
            #[inline]
            fn shr_round(self, shift: u32) -> $t {
                (self + (1 << (shift - 1))) >> shift
            }
            #[inline]
            fn to_sample(self, max: u32) -> u32 {
                if self <= 0 {
                    0
                } else if self >= max as $t {
                    max
                } else {
                    self as u32
                }
            }
        }
    )*};
}

impl_acc!(i32, i64, i128);

/// `p / d` を最近接に丸める (ちょうど半分は切り上げ)。`p >= 0`、`d > 0`。
#[inline]
fn div_round<A: Acc>(p: A, d: A) -> A {
    let q = p / d;
    let r = p - q * d;
    if r >= d - r { q + A::ONE } else { q }
}

/// アルファの扱い。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Alpha {
    /// アルファが無い。すべてのチャネルを同じに扱う。
    None,
    /// 非乗算のアルファ (位置)。色にアルファを掛けて畳み込み、最後にアルファの積和で割る。
    Straight(usize),
    /// 乗算済みのアルファ (位置)。そのまま畳み込み、整数では色をアルファ以下に収める。
    Premultiplied(usize),
}

impl Alpha {
    fn of(img: &Image) -> Alpha {
        match img.layout().alpha_index() {
            None => Alpha::None,
            Some(i) if img.format().premultiplied => Alpha::Premultiplied(i),
            Some(i) => Alpha::Straight(i),
        }
    }
}

/// 整数の画像を再標本化する。値の上限から積和の型を選ぶ。
fn resample_int<T: IntSample>(src: &Image, axes: &Axes<'_>, buf: &mut ImageBuf) {
    let alpha = Alpha::of(src);
    let load_max = if matches!(alpha, Alpha::Straight(_)) {
        T::MAX as u128 * T::MAX as u128
    } else {
        T::MAX as u128
    };
    let h = axes.h.map(Weights::fixed);
    let v = axes.v.map(Weights::fixed);
    let peak = peak_magnitude(load_max, h.as_ref().map(|q| q.1), v.as_ref().map(|q| q.1));
    let h = axes.h.zip(h.map(|q| q.0));
    let v = axes.v.zip(v.map(|q| q.0));
    if peak <= i32::MAX as u128 {
        run_int::<T, i32>(src, h, v, alpha, buf);
    } else if peak <= i64::MAX as u128 {
        run_int::<T, i64>(src, h, v, alpha, buf);
    } else {
        run_int::<T, i128>(src, h, v, alpha, buf);
    }
}

/// 整数の畳み込みの途中の値の絶対値の上限 (丸めのために足す値を含む)。
///
/// `load_max` は読み込んだ値の上限、`h` と `v` は各軸の重みの絶対値の和の最大。
fn peak_magnitude(load_max: u128, h: Option<u128>, v: Option<u128>) -> u128 {
    let mut value = load_max;
    let mut peak = value;
    if let Some(sh) = h {
        let acc = value * sh;
        peak = peak.max(acc);
        value = if v.is_some() {
            (acc >> EXTRA_BITS) + 2
        } else {
            acc
        };
    }
    if let Some(sv) = v {
        peak = peak.max(value * sv);
    }
    peak + (1 << (WEIGHT_BITS + EXTRA_BITS))
}

fn run_int<T: IntSample, A: Acc>(
    src: &Image,
    h: Option<(&Weights<f64>, Vec<i32>)>,
    v: Option<(&Weights<f64>, Vec<i32>)>,
    alpha: Alpha,
    buf: &mut ImageBuf,
) {
    let convert = |(axis, q): (&Weights<f64>, Vec<i32>)| {
        axis.with(q.into_iter().map(|w| A::from_i64(w as i64)).collect())
    };
    let h = h.map(convert);
    let v = v.map(convert);
    let k = IntKernel::<T, A> {
        channels: src.channels(),
        alpha,
        _marker: PhantomData,
    };
    run(&k, src, h.as_ref(), v.as_ref(), buf);
}

/// 整数の固定小数の計算。
struct IntKernel<T, A> {
    channels: usize,
    alpha: Alpha,
    _marker: PhantomData<fn() -> (T, A)>,
}

impl<T: IntSample, A: Acc> Kernel for IntKernel<T, A> {
    type W = A;
    type Value = A;
    type Acc = A;
    type Out = T;

    fn load(&self, row: &[u8], out: &mut [A]) {
        let row: &[T] = pixel::cast(row);
        let n = self.channels;
        match self.alpha {
            Alpha::None | Alpha::Premultiplied(_) => {
                for (o, &v) in out.iter_mut().zip(row) {
                    *o = A::from_i64(v.get() as i64);
                }
            }
            Alpha::Straight(ai) => {
                for (o, p) in out.chunks_exact_mut(n).zip(row.chunks_exact(n)) {
                    let a = p[ai].get() as i64;
                    for c in 0..n {
                        let v = p[c].get() as i64;
                        o[c] = A::from_i64(if c == ai { v } else { v * a });
                    }
                }
            }
        }
    }

    fn convolve(&self, w: &Weights<A>, input: &[A], out: &mut [A]) {
        fn go<A: Acc, const N: usize>(w: &Weights<A>, input: &[A], out: &mut [A]) {
            let (input, _) = input.as_chunks::<N>();
            for (i, o) in out.as_chunks_mut::<N>().0.iter_mut().enumerate() {
                let start = w.start[i];
                let ws = w.of(i);
                let mut acc = [A::ZERO; N];
                for (p, &wt) in input[start..start + ws.len()].iter().zip(ws) {
                    for c in 0..N {
                        acc[c] += p[c] * wt;
                    }
                }
                *o = acc;
            }
        }
        match self.channels {
            1 => go::<A, 1>(w, input, out),
            2 => go::<A, 2>(w, input, out),
            3 => go::<A, 3>(w, input, out),
            _ => go::<A, 4>(w, input, out),
        }
    }

    #[inline]
    fn carry(&self, acc: A) -> A {
        acc.shr_round(EXTRA_BITS)
    }

    fn add_row(&self, acc: &mut [A], row: &[A], w: A) {
        for (a, &r) in acc.iter_mut().zip(row) {
            *a += r * w;
        }
    }

    fn finish(&self, acc: &[A], passes: u32, out: &mut [T]) {
        let shift = if passes == 2 {
            WEIGHT_BITS + EXTRA_BITS
        } else {
            WEIGHT_BITS
        };
        let n = self.channels;
        match self.alpha {
            Alpha::None => {
                for (o, &a) in out.iter_mut().zip(acc) {
                    *o = T::from_u32(a.shr_round(shift).to_sample(T::MAX));
                }
            }
            Alpha::Premultiplied(ai) => {
                // リンギングで色がアルファを超えると乗算済みの値として正しくないので、収める
                for (o, a) in out.chunks_exact_mut(n).zip(acc.chunks_exact(n)) {
                    let alpha = a[ai].shr_round(shift).to_sample(T::MAX);
                    for c in 0..n {
                        let v = a[c].shr_round(shift).to_sample(T::MAX);
                        o[c] = T::from_u32(if c == ai { v } else { v.min(alpha) });
                    }
                }
            }
            Alpha::Straight(ai) => {
                for (o, a) in out.chunks_exact_mut(n).zip(acc.chunks_exact(n)) {
                    let acc_a = a[ai];
                    let alpha = acc_a.shr_round(shift).to_sample(T::MAX);
                    for c in 0..n {
                        let v = if c == ai {
                            alpha
                        } else if alpha == 0 || a[c] <= A::ZERO {
                            0
                        } else {
                            // 色の積和 (c × a の重み和) をアルファの積和で割ると、色に戻る。
                            // alpha >= 1 なら acc_a >= 2^(shift-1) > 0
                            div_round(a[c], acc_a).to_sample(T::MAX)
                        };
                        o[c] = T::from_u32(v);
                    }
                }
            }
        }
    }
}

// 2 のべき乗なので、区間番号を求める乗算で丸め誤差が出ない。
const SRGB_BINS: usize = 16_384;

/// リニアの [0, 1) を等分し、区間全体が同じ u8 に丸まるところだけ値を持つ。
/// 0 は式で計算する印。暗部の直線と累乗の切り替え点を含む 0〜10 は式に任せる。
struct SrgbU8([u8; SRGB_BINS]);

impl SrgbU8 {
    fn new() -> Self {
        // 各区間の両端で累乗を計算せず、各階調の下端をリニアに戻して表を埋める。
        // 逆変換と順変換の pow や丸めのずれを見込み、境界の両側を 1e-9 ずつ除く
        // (リニア値 1 での 1 ulp の 400 万倍以上、1 区間の 1/60000 未満)。
        const MARGIN: f64 = 1e-9;
        let mut table = [0; SRGB_BINS];
        let mut end = SRGB_BINS;
        for code in (11..=u8::MAX).rev() {
            let edge = pixel::srgb_to_linear((code as f64 - 0.5) / 255.0);
            let start = ((edge + MARGIN) * SRGB_BINS as f64) as usize + 1;
            table[start..end].fill(code);
            end = ((edge - MARGIN) * SRGB_BINS as f64) as usize;
        }
        Self(table)
    }

    fn for_output(samples: usize) -> Option<&'static Self> {
        static TABLE: OnceLock<SrgbU8> = OnceLock::new();
        // 初期化に 245 回の累乗が要る。小画像では初期化済みのときだけ使う。
        if samples < 512 {
            TABLE.get()
        } else {
            Some(TABLE.get_or_init(Self::new))
        }
    }

    #[inline]
    fn encode(&self, x: f64) -> u8 {
        // 負値と NaN は 0 番の区間、1 以上は表の外なので、いずれも式で計算する。
        let index = (x * SRGB_BINS as f64) as usize;
        match self.0.get(index) {
            Some(&v) if v != 0 => v,
            _ => u8::from_unit(pixel::linear_to_srgb(x)),
        }
    }
}

/// 浮動小数点で再標本化する (`f32` の画像と、`linear` のとき)。
fn resample_float<T: SampleMath>(src: &Image, axes: &Axes<'_>, linear: bool, buf: &mut ImageBuf) {
    // 乗算済みの画像は、リニアにするときだけアルファで割ってから扱う (sRGB の乗算済みの値は
    // そのままリニアにできない)。リニアにしないなら、値をそのまま畳み込む
    let weighted = match Alpha::of(src) {
        Alpha::Straight(i) => Some((i, false)),
        Alpha::Premultiplied(i) if linear => Some((i, true)),
        _ => None,
    };
    let k = FloatKernel::<T> {
        channels: src.channels(),
        weighted,
        linear,
        srgb_u8: if T::TYPE == SampleType::U8 && linear && !weighted.is_some_and(|(_, pm)| pm) {
            SrgbU8::for_output(buf.width() as usize * buf.height() as usize * src.channels())
        } else {
            None
        },
        _marker: PhantomData,
    };
    run(&k, src, axes.h, axes.v, buf);
}

/// 浮動小数点の計算。途中の値は `f32`、積和は `f64`。
struct FloatKernel<T> {
    channels: usize,
    /// アルファの位置と、入力と出力が乗算済みかどうか。あれば、非乗算の色にアルファ (生の値)
    /// を掛けて畳み込み、最後にアルファの積和で割る (乗算済みなら書き出すアルファを掛け直す)。
    /// アルファは生の値のまま畳み込むので、整数のアルファは正規化の誤差を持たない。
    weighted: Option<(usize, bool)>,
    /// 色を sRGB からリニアにして計算し、sRGB に戻す。
    linear: bool,
    /// 乗算済みでない u8 をリニアから sRGB に戻して丸める表。
    srgb_u8: Option<&'static SrgbU8>,
    _marker: PhantomData<fn() -> T>,
}

impl<T: SampleMath> FloatKernel<T> {
    /// GrayA・RGBA・BGRA はいずれもチャネル数が 2 のべき乗で、末尾がアルファ。
    #[inline]
    fn alpha_index(&self, i: usize) -> usize {
        debug_assert!(self.channels.is_power_of_two());
        debug_assert_eq!(self.weighted.unwrap().0, self.channels - 1);
        i | (self.channels - 1)
    }

    /// 整数の対応表を引けない場合。アルファを掛けた後の f32 まで含めて丸めを判定する。
    fn load_linear(&self, row: &[T], out: &mut [f32]) {
        let color = |i, v: T| {
            if let Some((_, true)) = self.weighted {
                let a = row[self.alpha_index(i)].unit();
                if a > 0.0 { v.unit() / a } else { 0.0 }
            } else {
                v.unit()
            }
        };
        crate::power::map(
            row,
            out,
            2.4,
            |i, v| (color(i, v) + 0.055) / 1.055,
            |i, v, power| {
                let a = if self.weighted.is_some() {
                    let ai = self.alpha_index(i);
                    let a = row[ai].raw();
                    if i == ai {
                        return a as f32;
                    }
                    if a == 0.0 {
                        return 0.0;
                    }
                    a
                } else {
                    1.0
                };
                let s = color(i, v);
                if s <= 0.040_45 {
                    (s / 12.92 * a) as f32
                } else {
                    power.round(|p| (p * a) as f32)
                }
            },
        );
    }

    /// u16 と f32 の逆変換。アルファで割ってから色を戻し、必要なら乗算し直す。
    fn finish_linear(&self, acc: &[f64], out: &mut [T]) {
        let color = |i, v| {
            if self.weighted.is_some() {
                v / acc[self.alpha_index(i)]
            } else {
                v
            }
        };
        crate::power::map(acc, out, 1.0 / 2.4, color, |i, v, power| {
            let alpha = if let Some((_, pm)) = self.weighted {
                let ai = self.alpha_index(i);
                let alpha = T::from_raw(acc[ai]);
                if i == ai {
                    return alpha;
                }
                if alpha.is_clear() {
                    return T::from_raw(0.0);
                }
                pm.then_some(alpha)
            } else {
                None
            };
            let sample = |s| match alpha {
                Some(a) => T::premultiplied(s, a),
                None => T::from_unit(s),
            };
            let x = color(i, v);
            if x <= 0.003_130_8 {
                sample(x * 12.92)
            } else {
                power.round(|p| sample(1.055 * p - 0.055))
            }
        });
    }

    /// 色の値を計算に使う値 (正規化した値。`linear` ならリニア) にする。
    #[inline]
    fn decode(&self, v: T) -> f64 {
        if self.linear { v.to_linear() } else { v.unit() }
    }

    /// 計算した色 (正規化した値) を書き出す前の値にする。
    #[inline]
    fn encode(&self, x: f64) -> f64 {
        if self.linear {
            pixel::linear_to_srgb(x)
        } else {
            x
        }
    }
}

impl<T: SampleMath> Kernel for FloatKernel<T> {
    type W = f64;
    type Value = f32;
    type Acc = f64;
    type Out = T;

    fn load(&self, row: &[u8], out: &mut [f32]) {
        let row: &[T] = pixel::cast(row);
        if self.linear && (T::TYPE == SampleType::F32 || self.weighted.is_some_and(|(_, pm)| pm)) {
            self.load_linear(row, out);
            return;
        }
        let n = self.channels;
        let Some((ai, _)) = self.weighted else {
            for (o, &v) in out.iter_mut().zip(row) {
                *o = self.decode(v) as f32;
            }
            return;
        };
        for (o, p) in out.chunks_exact_mut(n).zip(row.chunks_exact(n)) {
            let a = p[ai].raw();
            for c in 0..n {
                let v = if c == ai {
                    a
                } else if a == 0.0 {
                    // 透明な画素の色は混ぜない (f32 の NaN も持ち込まない)
                    0.0
                } else {
                    self.decode(p[c]) * a
                };
                o[c] = v as f32;
            }
        }
    }

    fn convolve(&self, w: &Weights<f64>, input: &[f32], out: &mut [f64]) {
        fn go<const N: usize>(w: &Weights<f64>, input: &[f32], out: &mut [f64]) {
            let (input, _) = input.as_chunks::<N>();
            for (i, o) in out.as_chunks_mut::<N>().0.iter_mut().enumerate() {
                let start = w.start[i];
                let ws = w.of(i);
                let mut acc = [0.0f64; N];
                for (p, &wt) in input[start..start + ws.len()].iter().zip(ws) {
                    for c in 0..N {
                        acc[c] += p[c] as f64 * wt;
                    }
                }
                *o = acc;
            }
        }
        match self.channels {
            1 => go::<1>(w, input, out),
            2 => go::<2>(w, input, out),
            3 => go::<3>(w, input, out),
            _ => go::<4>(w, input, out),
        }
    }

    #[inline]
    fn carry(&self, acc: f64) -> f32 {
        acc as f32
    }

    fn add_row(&self, acc: &mut [f64], row: &[f32], w: f64) {
        for (a, &r) in acc.iter_mut().zip(row) {
            *a += r as f64 * w;
        }
    }

    fn finish(&self, acc: &[f64], _passes: u32, out: &mut [T]) {
        if self.linear && T::TYPE != SampleType::U8 {
            self.finish_linear(acc, out);
            return;
        }
        let n = self.channels;
        if let Some(table) = self.srgb_u8 {
            let out: &mut [u8] = bytemuck::cast_slice_mut(out);
            if let Some((ai, _)) = self.weighted {
                // 非乗算の出力ではアルファの積和で割った後の色をそのまま表で丸められる。
                for (o, a) in out.chunks_exact_mut(n).zip(acc.chunks_exact(n)) {
                    let alpha = u8::from_raw(a[ai]);
                    for c in 0..n {
                        o[c] = if c == ai || alpha == 0 {
                            alpha
                        } else {
                            table.encode(a[c] / a[ai])
                        };
                    }
                }
            } else {
                for (o, &a) in out.iter_mut().zip(acc) {
                    *o = table.encode(a);
                }
            }
            return;
        }
        let Some((ai, premultiplied)) = self.weighted else {
            for (o, &a) in out.iter_mut().zip(acc) {
                *o = T::from_unit(self.encode(a));
            }
            return;
        };
        for (o, a) in out.chunks_exact_mut(n).zip(acc.chunks_exact(n)) {
            let alpha = T::from_raw(a[ai]);
            // 書き出したアルファが透明になる画素は、色も 0 にする
            let clear = alpha.is_clear();
            for c in 0..n {
                o[c] = if c == ai {
                    alpha
                } else if clear {
                    T::from_raw(0.0)
                } else {
                    // 色の積和をアルファの積和 (透明でないので正) で割ると、非乗算の色に戻る
                    let s = self.encode(a[c] / a[ai]);
                    if premultiplied {
                        T::premultiplied(s, alpha)
                    } else {
                        T::from_unit(s)
                    }
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use miwake_core::{Layout, PixelFormat};
    use proptest::prelude::*;

    use super::*;
    use crate::color;
    use crate::testutil::{self, bytes, every_pixel_is, gray_u8, noise_u8};

    const FILTERS: [Filter; 6] = [
        Filter::Nearest,
        Filter::Box,
        Filter::Bilinear,
        Filter::Bicubic,
        Filter::Mitchell,
        Filter::Lanczos3,
    ];

    fn size(w: Option<u32>, h: Option<u32>, fit: Fit) -> ResizeOptions {
        ResizeOptions::new(TargetSize::from_sides(w, h).unwrap()).with_fit(fit)
    }

    #[test]
    fn same_size_is_identity_for_every_filter() {
        let img = noise_u8(17, 9, Layout::Rgba, 1);
        for filter in FILTERS {
            let out = resize_exact(&img, 17, 9, filter).unwrap();
            assert!(out.same_pixels(&img), "{filter:?}");
            let out = resize(
                &img,
                &ResizeOptions::width(17)
                    .unwrap()
                    .with_linear(true)
                    .with_filter(filter),
            )
            .unwrap();
            assert!(out.same_pixels(&img), "{filter:?}");
        }
        // 片方の軸だけ大きさが変わるときも、変わらない軸はぼかさない
        let col = gray_u8(1, 4, &[0, 255, 0, 255]);
        let wide = resize_exact(&col, 3, 4, Filter::Mitchell).unwrap();
        assert_eq!(
            bytes(&wide),
            [0, 0, 0, 255, 255, 255, 0, 0, 0, 255, 255, 255]
        );
    }

    #[test]
    fn small_exact_values() {
        let row = gray_u8(4, 1, &[10, 20, 30, 41]);
        assert_eq!(
            bytes(&resize_exact(&row, 2, 1, Filter::Box).unwrap()),
            [15, 36]
        );
        assert_eq!(
            bytes(&resize_exact(&row, 2, 1, Filter::Nearest).unwrap()),
            [20, 41]
        );
        let two = gray_u8(2, 1, &[0, 100]);
        assert_eq!(
            bytes(&resize_exact(&two, 3, 1, Filter::Box).unwrap()),
            [0, 100, 100]
        );
        assert_eq!(
            bytes(&resize_exact(&two, 4, 1, Filter::Bilinear).unwrap()),
            [0, 25, 75, 100]
        );
        assert_eq!(
            bytes(&resize_exact(&two, 4, 1, Filter::Nearest).unwrap()),
            [0, 0, 100, 100]
        );
        // 縦も同じ
        let col = gray_u8(1, 2, &[0, 100]);
        assert_eq!(
            bytes(&resize_exact(&col, 1, 4, Filter::Bilinear).unwrap()),
            [0, 25, 75, 100]
        );
        // 2x2 の箱の平均 (縦横の 2 回で丸めは最後だけ)
        let sq = gray_u8(2, 2, &[0, 1, 1, 1]);
        assert_eq!(bytes(&resize_exact(&sq, 1, 1, Filter::Box).unwrap()), [1]);
        let sq = gray_u8(2, 2, &[0, 0, 1, 1]);
        assert_eq!(bytes(&resize_exact(&sq, 1, 1, Filter::Box).unwrap()), [1]);
        let sq = gray_u8(2, 2, &[0, 0, 0, 1]);
        assert_eq!(bytes(&resize_exact(&sq, 1, 1, Filter::Box).unwrap()), [0]);
    }

    #[test]
    fn box_splits_pixels_by_overlap() {
        let row = gray_u8(3, 1, &[0, 255, 0]);
        assert_eq!(
            bytes(&resize_exact(&row, 2, 1, Filter::Box).unwrap()),
            [85, 85]
        );
        // 2 番目の画素が 1:2 に分かれ、出力の各画素に占める割合は 1/4 と 1/2。
        let row =
            testutil::from_fn::<f32>(4, 1, Layout::Gray, |x, _, _| if x == 1 { 1.0 } else { 0.0 });
        let out = resize_exact(&row, 3, 1, Filter::Box).unwrap();
        assert_eq!(testutil::values::<f32>(&out), [0.25, 0.5, 0.0]);
    }

    #[test]
    fn box_keeps_a_line_centered_on_an_output_boundary() {
        let mut row = [0; 1366];
        row[1024] = 255;
        let out = resize_exact(&gray_u8(1366, 1, &row), 1280, 1, Filter::Box).unwrap();
        assert_eq!(&bytes(&out)[959..961], &[119, 119]);

        let mut col = [0; 720];
        col[22] = 255;
        let out = resize_exact(&gray_u8(1, 720, &col), 1, 224, Filter::Box).unwrap();
        assert_eq!(&bytes(&out)[6..8], &[40, 40]);

        let mut row = [0; 13];
        row[6] = 255;
        let out = resize_exact(&gray_u8(13, 1, &row), 6, 1, Filter::Box).unwrap();
        assert_eq!(bytes(&out), [0, 0, 59, 59, 0, 0]);
    }

    #[test]
    fn box_keeps_every_column_when_shrinking_small_images() {
        for src in 3..=72 {
            // 対角線だけ白くし、各行で別の列を試す。縮小するのは横だけ。
            let img = Image::from_fn_u8(
                src,
                src,
                Layout::Gray,
                |x, y, _| {
                    if x == y { 255 } else { 0 }
                },
            )
            .unwrap();
            for dst in 2..src {
                let out = resize_exact(&img, dst, src, Filter::Box).unwrap();
                for (x, row) in bytes(&out).chunks_exact(dst as usize).enumerate() {
                    assert!(row.iter().any(|&v| v > 0), "{src}->{dst} at {x}");
                }
            }
        }
    }

    #[test]
    fn box_handles_intervals_near_the_largest_image_edge() {
        let src = u32::MAX;
        let dst = src as u64 - 1;
        let w = Weights::new(src, dst, dst - 1, 1, Filter::Box).unwrap();
        assert_eq!(w.start, [src as usize - 2]);
        assert_eq!(w.of(0), &[1.0 / src as f64, dst as f64 / src as f64]);
    }

    /// 途中の値をすべて持つ素朴な 2 回の畳み込みで、`u8` のグレーを拡大縮小する。
    fn reference_gray(img: &Image, w: u32, h: u32, filter: Filter) -> Vec<u8> {
        let (sw, sh) = (img.width() as usize, img.height() as usize);
        let src = bytes(img);
        let axis = |s: u32, d: u32| {
            (s != d).then(|| {
                let wt = Weights::new(s, d as u64, 0, d, filter).unwrap();
                let q = wt.fixed().0;
                (wt, q)
            })
        };
        let hx = axis(sw as u32, w);
        let vy = axis(sh as u32, h);
        let dot = |(wt, q): &(Weights<f64>, Vec<i32>), i: usize, get: &dyn Fn(usize) -> i64| {
            (0..wt.taps[i])
                .map(|t| q[i * wt.ksize + t] as i64 * get(wt.start[i] + t))
                .sum::<i64>()
        };
        let (w, h) = (w as usize, h as usize);
        let mut mid = vec![0i64; sh * w];
        for y in 0..sh {
            for x in 0..w {
                mid[y * w + x] = match &hx {
                    Some(a) => {
                        let acc = dot(a, x, &|sx| src[y * sw + sx] as i64);
                        if vy.is_some() { (acc + 64) >> 7 } else { acc }
                    }
                    None => src[y * sw + x] as i64,
                };
            }
        }
        let shift = if hx.is_some() && vy.is_some() { 21 } else { 14 };
        let mut out = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let acc = match &vy {
                    Some(b) => dot(b, y, &|sy| mid[sy * w + x]),
                    None => mid[y * w + x],
                };
                out.push(((acc + (1 << (shift - 1))) >> shift).clamp(0, 255) as u8);
            }
        }
        out
    }

    #[test]
    fn streaming_matches_a_plain_two_pass_reference() {
        let cases = [
            (13, 7, 5, 29),
            (9, 40, 30, 3),
            (40, 9, 7, 9),
            (17, 17, 17, 5),
            (1, 3000, 300, 3),
            (300, 2, 7, 700),
            // 並列 (束に分ける) になる大きさ
            (600, 500, 640, 410),
            (700, 500, 300, 37),
            (500, 600, 300, 1300),
        ];
        for filter in &FILTERS[1..] {
            for (sw, sh, w, h) in cases {
                let img = noise_u8(sw, sh, Layout::Gray, sw * 31 + sh);
                let want = reference_gray(&img, w, h, *filter);
                for threads in [1, 3, 8] {
                    let got = testutil::with_threads(threads, || resize_exact(&img, w, h, *filter));
                    assert_eq!(
                        bytes(&got.unwrap()),
                        want,
                        "{filter:?} {sw}x{sh} -> {w}x{h}, {threads} threads"
                    );
                }
            }
        }
    }

    #[test]
    fn weights_sum_to_one_in_fixed_point() {
        for filter in FILTERS {
            for (src, dst) in [
                (7u32, 3u32),
                (3, 7),
                (100, 13),
                (13, 100),
                (5, 5),
                (1, 9),
                (9, 1),
                (5000, 3),
            ] {
                let w = Weights::new(src, dst as u64, 0, dst, filter).unwrap();
                let (q, max_abs) = w.fixed();
                for i in 0..dst as usize {
                    let qi = &q[i * w.ksize..][..w.taps[i]];
                    let s: i64 = qi.iter().map(|&v| v as i64).sum();
                    assert_eq!(s, ONE as i64, "{filter:?} {src}->{dst} at {i}");
                    let f: f64 = w.of(i).iter().sum();
                    assert!((f - 1.0).abs() < 1e-12);
                    assert!(w.start[i] + w.taps[i] <= src as usize);
                    // 各重みの誤差は 1 未満
                    for (&qv, &fv) in qi.iter().zip(w.of(i)) {
                        assert!((qv as f64 - fv * ONE as f64).abs() < 1.0);
                    }
                    // 窓は単調に進む
                    if i > 0 {
                        assert!(w.start[i - 1] <= w.start[i] && w.end(i - 1) <= w.end(i));
                    }
                }
                assert!(max_abs >= ONE as u128);
            }
        }
    }

    #[test]
    fn uniform_images_stay_uniform() {
        for filter in FILTERS {
            for (w, h) in [(1000, 700), (57, 31), (3, 2), (1, 1)] {
                let img =
                    Image::from_fn_u8(97, 61, Layout::Rgb, |_, _, c| [12, 200, 77][c]).unwrap();
                let out = resize_exact(&img, w, h, filter).unwrap();
                assert!(
                    every_pixel_is(&bytes(&out), &[12, 200, 77]),
                    "{filter:?} {w}x{h}"
                );
            }
        }
        // Lanczos3 の縮小: u16、半透明のアルファ付き、f32
        let u = testutil::from_fn::<u16>(203, 101, Layout::Gray, |_, _, _| 40_000);
        assert!(
            testutil::values::<u16>(&resize_exact(&u, 50, 25, Filter::Lanczos3).unwrap())
                .iter()
                .all(|&v| v == 40_000)
        );
        let a = Image::from_fn_u8(64, 48, Layout::Rgba, |_, _, c| [100, 50, 7, 3][c]).unwrap();
        let out = resize_exact(&a, 13, 7, Filter::Lanczos3).unwrap();
        assert!(every_pixel_is(&bytes(&out), &[100, 50, 7, 3]));
        let a16 = testutil::from_fn::<u16>(40, 30, Layout::Bgra, |_, _, c| [1, 65535, 30000, 2][c]);
        let out = resize_exact(&a16, 9, 31, Filter::Lanczos3).unwrap();
        assert!(every_pixel_is(
            &testutil::values::<u16>(&out),
            &[1, 65535, 30000, 2]
        ));
        let f = testutil::from_fn::<f32>(64, 64, Layout::GrayA, |_, _, c| [0.3, 0.5][c]);
        let out = testutil::values::<f32>(&resize_exact(&f, 10, 10, Filter::Lanczos3).unwrap());
        let near = |v: f32, want: f32| (v - want).abs() < 1e-6;
        assert!(
            out.as_chunks::<2>()
                .0
                .iter()
                .all(|p| near(p[0], 0.3) && near(p[1], 0.5))
        );
        // リニアで計算しても一様なまま
        let lin = resize(
            &img_rgb_uniform(),
            &ResizeOptions::width(31).unwrap().with_linear(true),
        )
        .unwrap();
        assert!(every_pixel_is(&bytes(&lin), &[12, 200, 77]));
    }

    fn img_rgb_uniform() -> Image {
        Image::from_fn_u8(100, 80, Layout::Rgb, |_, _, c| [12, 200, 77][c]).unwrap()
    }

    #[test]
    fn extreme_shrink_spreads_rounding_over_taps() {
        // 65536 タップの箱: 1 タップの重みは 0.25 / 16384。誤差を 1 つの重みにまとめると
        // 先頭の画素だけが残る
        let mut values = vec![0u8; 65536];
        values[0] = 255;
        let row = gray_u8(65536, 1, &values);
        assert_eq!(bytes(&resize_exact(&row, 1, 1, Filter::Box).unwrap()), [0]);
        let flat = gray_u8(65536, 1, &vec![200; 65536]);
        assert_eq!(
            bytes(&resize_exact(&flat, 1, 1, Filter::Box).unwrap()),
            [200]
        );
        // 箱で 1000 分の 1: 重みの偏りが無ければ、1 画素の 255 は平均に 0.255 しか効かない
        let mut values = vec![0u8; 1000];
        values[0] = 255;
        let row = gray_u8(1000, 1, &values);
        assert_eq!(bytes(&resize_exact(&row, 1, 1, Filter::Box).unwrap()), [0]);
    }

    #[test]
    fn cover_with_a_huge_virtual_size() {
        // 131072x1 を 1x65536 で覆うと、仮想の幅は 2^33 (u32 に収まらない)。中央の列は 65535
        let img = testutil::from_fn::<u16>(131072, 1, Layout::Gray, |x, _, _| x as u16);
        let opts = ResizeOptions::size(1, 65536)
            .unwrap()
            .with_fit(Fit::Cover)
            .with_filter(Filter::Nearest);
        let out = resize(&img, &opts).unwrap();
        assert_eq!((out.width(), out.height()), (1, 65536));
        assert!(testutil::values::<u16>(&out).iter().all(|&v| v == 65535));
        // 片方だけ指定して u32 に収まらない大きさになるならエラー
        let tall = gray_u8(1, 2, &[0, 0]);
        assert!(resize(&tall, &size(Some(u32::MAX), None, Fit::Stretch)).is_err());
    }

    #[test]
    fn premultiplied_colors_stay_below_alpha() {
        let img = Image::from_fn_u8(3, 1, Layout::GrayA, |x, _, c| {
            [[0, 255], [0, 0], [255, 255]][x as usize][c]
        })
        .unwrap()
        .with_premultiplied(true);
        for filter in FILTERS {
            for (w, h) in [(6, 1), (11, 3), (2, 1)] {
                let out = resize_exact(&img, w, h, filter).unwrap();
                assert!(out.format().premultiplied);
                let v = bytes(&out);
                let pixels = v.as_chunks::<2>().0;
                assert!(pixels.iter().all(|p| p[0] <= p[1]), "{filter:?} {v:?}");
            }
        }
    }

    #[test]
    fn alpha_ties_and_float_edge_cases() {
        let lin = ResizeOptions::size(1, 1)
            .unwrap()
            .with_filter(Filter::Box)
            .with_linear(true);
        // リニアでもアルファは生の値で平均するので、ちょうど半分は切り上がる
        let u = testutil::from_fn::<u16>(2, 1, Layout::GrayA, |x, _, c| [65535, x as u16][c]);
        assert_eq!(
            testutil::values::<u16>(&resize(&u, &lin).unwrap()),
            [65535, 1]
        );
        // 乗算済みをリニアにするときは、アルファで割ってから 1 回だけ丸める
        let pm = Image::from_fn_u8(2, 1, Layout::GrayA, |x, _, c| {
            [[8, 11], [9, 11]][x as usize][c]
        })
        .unwrap()
        .with_premultiplied(true);
        assert_eq!(bytes(&resize(&pm, &lin).unwrap()), [9, 11]);
        // f32 に書くとアルファが 0 になる画素は、色も 0
        let tiny = f32::from_bits(1);
        let f = testutil::from_fn::<f32>(2, 1, Layout::GrayA, |x, _, c| {
            [[1.0, tiny], [0.0, 0.0]][x as usize][c]
        });
        let out = testutil::values::<f32>(&resize_exact(&f, 1, 1, Filter::Box).unwrap());
        assert_eq!(out, [0.0, 0.0]);
        // 透明な画素の NaN は混ぜない
        let f = testutil::from_fn::<f32>(2, 1, Layout::GrayA, |x, _, c| {
            [[f32::NAN, 0.0], [1.0, 1.0]][x as usize][c]
        });
        let out = testutil::values::<f32>(&resize_exact(&f, 1, 1, Filter::Box).unwrap());
        assert_eq!(out, [1.0, 0.5]);
    }

    #[test]
    fn transparent_colors_do_not_bleed() {
        let img = Image::from_fn_u8(2, 1, Layout::Rgba, |x, _, c| {
            [[255, 0, 0, 255], [0, 0, 255, 0]][x as usize][c]
        })
        .unwrap();
        let out = resize_exact(&img, 1, 1, Filter::Box).unwrap();
        assert_eq!(bytes(&out), [255, 0, 0, 128]);
        let out = resize(
            &img,
            &ResizeOptions::size(1, 1)
                .unwrap()
                .with_filter(Filter::Box)
                .with_linear(true),
        )
        .unwrap();
        assert_eq!(bytes(&out), [255, 0, 0, 128]);
        // 乗算済みの印があれば、そのまま平均する
        let pm = img.with_premultiplied(true);
        let out = resize_exact(&pm, 1, 1, Filter::Box).unwrap();
        assert_eq!(bytes(&out), [128, 0, 128, 128]);
        assert!(out.format().premultiplied);
        // すべて透明なら色は 0
        let clear = Image::from_fn_u8(4, 4, Layout::GrayA, |_, _, c| [200, 0][c]).unwrap();
        assert_eq!(
            bytes(&resize_exact(&clear, 2, 2, Filter::Lanczos3).unwrap()),
            [0; 8]
        );
    }

    #[test]
    fn linear_u8_table_matches_rounding_boundaries() {
        let table = SrgbU8::new();
        let check = |x| {
            assert_eq!(
                table.encode(x),
                u8::from_unit(pixel::linear_to_srgb(x)),
                "{x:?}"
            );
        };
        // 逆変換した境界と、順変換の丸めが実際に切り替わる位置は数 ulp ずれることがある。
        for code in 0..u8::MAX {
            let edge = pixel::srgb_to_linear((code as f64 + 0.5) / 255.0);
            assert_eq!(table.0[(edge * SRGB_BINS as f64) as usize], 0);
            for bits in edge.to_bits() - 32..=edge.to_bits() + 32 {
                check(f64::from_bits(bits));
            }
        }
        for i in 0..=SRGB_BINS {
            let x = i as f64 / SRGB_BINS as f64;
            check(x.next_down());
            check(x);
            check(x.next_up());
        }
        for x in [
            -0.2_f64,
            0.003_130_8,
            1.2,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NAN,
        ] {
            check(x.next_down());
            check(x);
            check(x.next_up());
        }
    }

    #[test]
    fn linear_u8_resize_matches_direct_encoding() {
        for layout in Layout::ALL {
            let src = noise_u8(47, 37, layout, 41);
            let direct = FloatKernel::<u8> {
                channels: src.channels(),
                weighted: layout.alpha_index().map(|ai| (ai, false)),
                linear: true,
                srgb_u8: None,
                _marker: PhantomData,
            };
            for filter in FILTERS {
                for (w, h) in [(31, 23), (81, 57), (47, 29), (55, 37)] {
                    let opts = ResizeOptions::size(w, h)
                        .unwrap()
                        .with_filter(filter)
                        .with_linear(true);
                    let out = resize(&src, &opts).unwrap();
                    if filter == Filter::Nearest {
                        assert_nearest(&out, &src, (w, h), "linear");
                        continue;
                    }
                    let axis = |len, dst| {
                        (len != dst).then(|| Weights::new(len, dst as u64, 0, dst, filter).unwrap())
                    };
                    let x = axis(src.width(), w);
                    let y = axis(src.height(), h);
                    let mut buf = ImageBuf::new(w, h, src.format()).unwrap();
                    run(&direct, &src, x.as_ref(), y.as_ref(), &mut buf);
                    assert!(
                        out.same_pixels(&buf.into_image()),
                        "{layout:?} {filter:?} {w}x{h}"
                    );
                }
            }
        }
    }

    #[test]
    fn linear_conversion_matches_libm_before_and_after_alpha() {
        let mut colors = vec![
            0.0_f64,
            -0.0,
            -1.0,
            f32::from_bits(1) as f64,
            0.040_45,
            0.003_130_8,
            0.5,
            1.2,
            f32::MAX as f64,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for code in [0, 3000, 32_767, 65_534] {
            let edge = pixel::srgb_to_linear((code as f64 + 0.5) / 65_535.0);
            for i in edge.to_bits() - 32..=edge.to_bits() + 32 {
                colors.push(f64::from_bits(i));
            }
        }
        for weighted in [None, Some((1, false)), Some((1, true))] {
            let kernel = FloatKernel::<f32> {
                channels: 2,
                weighted,
                linear: true,
                srgb_u8: None,
                _marker: PhantomData,
            };
            let row: Vec<_> = colors.iter().flat_map(|&x| [x as f32, 0.375]).collect();
            let mut result = vec![0.0_f32; row.len()];
            kernel.load(bytemuck::cast_slice(&row), &mut result);
            for (p, out) in row.as_chunks::<2>().0.iter().zip(result.as_chunks::<2>().0) {
                let x = p[0] as f64;
                let expected = match weighted {
                    None => pixel::srgb_to_linear(x),
                    Some((_, false)) => pixel::srgb_to_linear(x) * 0.375,
                    Some((_, true)) => pixel::srgb_to_linear(x / 0.375) * 0.375,
                };
                assert_eq!(out[0].to_bits(), (expected as f32).to_bits());
            }
            let acc: Vec<_> = colors.iter().flat_map(|&x| [x, 0.375]).collect();
            kernel.finish(&acc, 2, &mut result);
            for (&x, out) in colors.iter().zip(result.as_chunks::<2>().0) {
                let expected = match weighted {
                    None => pixel::linear_to_srgb(x),
                    Some((_, false)) => pixel::linear_to_srgb(x / 0.375),
                    Some((_, true)) => pixel::linear_to_srgb(x / 0.375) * 0.375,
                };
                assert_eq!(out[0].to_bits(), (expected as f32).to_bits());
            }
        }
        let kernel = FloatKernel::<u16> {
            channels: 1,
            weighted: None,
            linear: true,
            srgb_u8: None,
            _marker: PhantomData,
        };
        let mut codes = vec![0; colors.len()];
        kernel.finish(&colors, 2, &mut codes);
        for (x, code) in colors.into_iter().zip(codes) {
            assert_eq!(code, u16::from_unit(pixel::linear_to_srgb(x)));
        }
    }

    #[test]
    fn linear_light_averages() {
        let img = gray_u8(2, 1, &[0, 255]);
        assert_eq!(
            bytes(&resize_exact(&img, 1, 1, Filter::Box).unwrap()),
            [128]
        );
        let lin = ResizeOptions::size(1, 1)
            .unwrap()
            .with_filter(Filter::Box)
            .with_linear(true);
        assert_eq!(bytes(&resize(&img, &lin).unwrap()), [188]);
        // リニアの印がある画像は、そのまま平均する
        let marked = img.with_color_space(ColorSpace::Linear);
        assert_eq!(bytes(&resize(&marked, &lin).unwrap()), [128]);
        let u = testutil::from_fn::<u16>(2, 1, Layout::Gray, |x, _, _| [0, 65535][x as usize]);
        let v = testutil::values::<u16>(&resize(&u, &lin).unwrap())[0];
        assert_eq!(v, u16::from_unit(pixel::linear_to_srgb(0.5)));
        let f = testutil::from_fn::<f32>(2, 1, Layout::Gray, |x, _, _| x as f32);
        let v = testutil::values::<f32>(&resize(&f, &lin).unwrap())[0];
        assert!((v as f64 - pixel::linear_to_srgb(0.5)).abs() < 1e-6);
        // 乗算済みの画像は、非乗算に戻してから計算する
        let pm = color::premultiply(
            &Image::from_fn_u8(2, 1, Layout::GrayA, |x, _, c| {
                [[0, 255], [255, 255]][x as usize][c]
            })
            .unwrap(),
        )
        .unwrap();
        let out = resize(&pm, &lin).unwrap();
        assert!(out.format().premultiplied);
        assert_eq!(bytes(&out), [188, 255]);
    }

    #[test]
    fn fit_sizes() {
        let img = noise_u8(400, 200, Layout::Gray, 1);
        let dims = |o: ResizeOptions| {
            let r = resize(&img, &o).unwrap();
            (r.width(), r.height())
        };
        assert_eq!(dims(size(Some(100), None, Fit::Stretch)), (100, 50));
        assert_eq!(dims(size(None, Some(50), Fit::Stretch)), (100, 50));
        assert_eq!(dims(size(Some(100), Some(100), Fit::Stretch)), (100, 100));
        assert_eq!(dims(size(Some(100), Some(100), Fit::Contain)), (100, 50));
        assert_eq!(dims(size(Some(300), Some(50), Fit::Contain)), (100, 50));
        assert_eq!(dims(size(Some(100), Some(100), Fit::Cover)), (100, 100));
        assert_eq!(dims(size(Some(300), Some(50), Fit::Cover)), (300, 50));
        assert_eq!(dims(size(Some(1), None, Fit::Stretch)), (1, 1));
        let small = noise_u8(3, 2, Layout::Gray, 1);
        assert_eq!(
            resize(&small, &size(Some(2), None, Fit::Stretch))
                .unwrap()
                .height(),
            1
        );
        assert_eq!(
            resize(&small, &size(None, Some(1), Fit::Stretch))
                .unwrap()
                .width(),
            2
        );
        // 大きさの無い指定と 0 の辺は、作るときにエラーになる
        assert!(TargetSize::from_sides(None, None).is_err());
        assert!(TargetSize::from_sides(Some(0), None).is_err());
        assert!(TargetSize::from_sides(Some(10), Some(0)).is_err());
        assert!(ResizeOptions::width(0).is_err());
        assert!(ResizeOptions::height(0).is_err());
        assert!(ResizeOptions::size(0, 10).is_err());
        assert!(resize_exact(&img, 0, 10, Filter::Box).is_err());
        assert!(resize_exact(&img, u32::MAX, u32::MAX, Filter::Box).is_err());
    }

    #[test]
    fn target_sides() {
        let w = TargetSize::from_sides(Some(3), None).unwrap();
        assert_eq!((w.width(), w.height()), (Some(3), None));
        let h = TargetSize::from_sides(None, Some(4)).unwrap();
        assert_eq!((h.width(), h.height()), (None, Some(4)));
        let both = TargetSize::from_sides(Some(3), Some(4)).unwrap();
        assert_eq!((both.width(), both.height()), (Some(3), Some(4)));
        let opts = ResizeOptions::size(3, 4).unwrap();
        assert_eq!(opts.target, both);
        assert_eq!(
            (opts.fit, opts.filter, opts.linear),
            (Fit::Stretch, Filter::Lanczos3, false)
        );
        let msg = TargetSize::from_sides(None, Some(0))
            .unwrap_err()
            .to_string();
        assert_eq!(msg, "resize width and height must be positive (got autox0)");
    }

    #[test]
    fn cover_is_the_center_of_the_full_resize() {
        let img = noise_u8(90, 40, Layout::Rgb, 5);
        for filter in FILTERS {
            let cover = resize(
                &img,
                &ResizeOptions::size(30, 30)
                    .unwrap()
                    .with_fit(Fit::Cover)
                    .with_filter(filter),
            )
            .unwrap();
            // 30 / 40 で高さが決まり、幅は round(90 × 30 / 40) = 68 (67.5 を切り上げ)
            let full = resize_exact(&img, 68, 30, filter).unwrap();
            let center = full.crop(Rect::new(19, 0, 30, 30)).unwrap();
            assert!(cover.same_pixels(&center), "{filter:?}");
        }
        // 縮尺が変わらなければ切り出すだけ
        let crop = resize(&img, &size(Some(60), Some(40), Fit::Cover)).unwrap();
        assert!(crop.same_pixels(&img.crop(Rect::new(15, 0, 60, 40)).unwrap()));
    }

    #[test]
    fn cover_loads_only_the_columns_in_the_filter_windows() {
        let img = noise_u8(4096, 1, Layout::Rgb, 7);
        let mut weights = Weights::new(4096, 2048, 960, 128, Filter::Lanczos3).unwrap();
        let view = weights.crop_columns(img.clone()).unwrap();
        assert!(view.same_pixels(&img.crop(Rect::new(1915, 0, 266, 1)).unwrap()));
        assert_eq!(weights.span(0, 128), (0, 266));
    }

    #[test]
    fn cover_of_a_wide_view_keeps_filter_margins_and_phase() {
        let img = testutil::strided(&noise_u8(121, 23, Layout::Rgba, 5));
        for filter in FILTERS {
            for (w, h) in [(9, 11), (19, 37)] {
                for linear in [false, true] {
                    let opts = ResizeOptions::size(w, h)
                        .unwrap()
                        .with_fit(Fit::Cover)
                        .with_filter(filter)
                        .with_linear(linear);
                    let t = target_for(&img, &opts).unwrap();
                    let full = resize(
                        &img,
                        &ResizeOptions::size(t.virt_w as u32, h)
                            .unwrap()
                            .with_filter(filter)
                            .with_linear(linear),
                    )
                    .unwrap();
                    let center = full.crop(Rect::new(t.x0 as u32, 0, w, h)).unwrap();
                    assert!(
                        resize(&img, &opts).unwrap().same_pixels(&center),
                        "{filter:?} {w}x{h}, linear={linear}"
                    );
                }
            }
        }
    }

    #[test]
    fn views_and_types() {
        let img = noise_u8(37, 29, Layout::Bgra, 8);
        let view = testutil::strided(&img);
        for filter in FILTERS {
            for (w, h) in [(11, 13), (80, 7), (37, 60)] {
                let a = resize_exact(&img, w, h, filter).unwrap();
                let b = resize_exact(&view, w, h, filter).unwrap();
                assert!(a.same_pixels(&b), "{filter:?} {w}x{h}");
            }
        }
        let u = testutil::noise_u16(23, 19, Layout::Rgb, 9);
        let a = resize_exact(&u, 10, 40, Filter::Bicubic).unwrap();
        assert!(
            a.same_pixels(&resize_exact(&testutil::strided(&u), 10, 40, Filter::Bicubic).unwrap())
        );
        assert_eq!(a.sample_type(), SampleType::U16);
        // u8 を u16 に広げてから縮めた結果は、u8 の結果とほぼ同じ
        let narrow = resize_exact(&img, 11, 13, Filter::Lanczos3).unwrap();
        let wide = resize_exact(
            &color::depth(&img, SampleType::U16).unwrap(),
            11,
            13,
            Filter::Lanczos3,
        )
        .unwrap();
        let back = color::depth(&wide, SampleType::U8).unwrap();
        for (a, b) in bytes(&narrow).iter().zip(bytes(&back)) {
            assert!((*a as i32 - b as i32).abs() <= 1);
        }
        let f = color::depth(&img, SampleType::F32).unwrap();
        let rf = color::depth(
            &resize_exact(&f, 11, 13, Filter::Lanczos3).unwrap(),
            SampleType::U8,
        )
        .unwrap();
        for (a, b) in bytes(&narrow).iter().zip(bytes(&rf)) {
            assert!((*a as i32 - b as i32).abs() <= 1);
        }
        let icc: std::sync::Arc<[u8]> = std::sync::Arc::from(vec![4u8]);
        let r = resize_exact(&img.with_icc_profile(Some(icc)), 5, 5, Filter::Box).unwrap();
        assert_eq!(r.icc_profile(), Some(&[4u8][..]));
    }

    /// 最近傍の結果を、画素ごとに `floor((i + 0.5) × 入力 / 出力)` の位置の入力の画素と比べる。
    fn assert_nearest(out: &Image, img: &Image, (w, h): (u32, u32), what: &str) {
        let (sw, sh) = (img.width() as u64, img.height() as u64);
        let pick = |i: u32, src: u64, dst: u32| {
            ((2 * i as u64 + 1) * src / (2 * dst as u64)).min(src - 1) as u32
        };
        testutil::assert_pixels_from(
            out,
            img,
            (w, h),
            |x, y| (pick(x, sw, w), pick(y, sh, h)),
            what,
        );
    }

    #[test]
    fn nearest_matches_a_per_pixel_reference_on_every_format() {
        for format in testutil::all_formats() {
            let img = testutil::noise(23, 17, format, 61);
            for src in [img.clone(), testutil::strided(&img)] {
                // 縮小、拡大、片方の軸だけ、1 画素
                for size in [(7, 5), (60, 40), (23, 50), (9, 17), (50, 3), (1, 1)] {
                    let out = resize_exact(&src, size.0, size.1, Filter::Nearest).unwrap();
                    assert_nearest(&out, &img, size, &format!("{format:?} -> {size:?}"));
                }
            }
        }
        // 行の束をいくつもまたぐ出力。入力か出力のどちらかが大きければ並列にする
        for (from, to) in [
            ((61, 47), (400, 500)),
            ((61, 47), (600, 500)),
            ((700, 400), (300, 450)),
            ((700, 400), (9, 7)),
        ] {
            for format in [
                PixelFormat::new(SampleType::U8, Layout::Rgb),
                PixelFormat::new(SampleType::U16, Layout::Bgra),
                PixelFormat::new(SampleType::F32, Layout::Rgb),
            ] {
                let img = testutil::noise(from.0, from.1, format, 62);
                let run = || resize_exact(&img, to.0, to.1, Filter::Nearest).unwrap();
                let one = testutil::with_threads(1, run);
                let eight = testutil::with_threads(8, run);
                assert!(one.same_pixels(&eight));
                assert_nearest(&one, &img, to, &format!("{format:?} {from:?} -> {to:?}"));
            }
        }
    }

    #[test]
    fn parse_names() {
        assert_eq!(Fit::parse("Cover").unwrap(), Fit::Cover);
        assert!(Fit::parse("fill").is_err());
        assert_eq!(Filter::parse("lanczos").unwrap(), Filter::Lanczos3);
        assert_eq!(Filter::parse(" BICUBIC ").unwrap(), Filter::Bicubic);
        assert_eq!(Filter::parse("triangle").unwrap(), Filter::Bilinear);
        assert!(Filter::parse("gaussian").is_err());
        assert_eq!(ResizeOptions::width(1).unwrap().filter, Filter::Lanczos3);
    }

    #[test]
    fn large_results_do_not_depend_on_threads() {
        let img = noise_u8(1000, 1000, Layout::Rgba, 13);
        testutil::assert_thread_invariant(|| {
            resize_exact(&img, 333, 271, Filter::Lanczos3).unwrap()
        });
        testutil::assert_thread_invariant(|| {
            resize_exact(&img, 1500, 1100, Filter::Bicubic).unwrap()
        });
        testutil::assert_thread_invariant(|| {
            resize_exact(&img, 1000, 37, Filter::Mitchell).unwrap()
        });
        testutil::assert_thread_invariant(|| {
            resize(&img, &ResizeOptions::width(640).unwrap().with_linear(true)).unwrap()
        });
        let rgb = noise_u8(600, 500, Layout::Rgb, 15);
        testutil::assert_thread_invariant(|| {
            resize(&rgb, &ResizeOptions::width(320).unwrap().with_linear(true)).unwrap()
        });
        let u = testutil::noise_u16(1000, 1000, Layout::Rgb, 14);
        testutil::assert_thread_invariant(|| resize_exact(&u, 499, 501, Filter::Lanczos3).unwrap());
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn uniform_stays_uniform(
            sw in 1u32..40, sh in 1u32..40, dw in 1u32..60, dh in 1u32..60,
            filter_index in 0usize..6, value in any::<u8>(), alpha in 1u8..=255,
        ) {
            let filter = FILTERS[filter_index];
            let img = Image::from_fn_u8(sw, sh, Layout::GrayA, |_, _, c| [value, alpha][c]).unwrap();
            let out = resize_exact(&img, dw, dh, filter).unwrap();
            prop_assert_eq!((out.width(), out.height()), (dw, dh));
            prop_assert!(every_pixel_is(&bytes(&out), &[value, alpha]));
        }

        #[test]
        fn nearest_picks_existing_pixels(sw in 1u32..30, dw in 1u32..90, seed in any::<u32>()) {
            let img = noise_u8(sw, 1, Layout::Gray, seed);
            let out = bytes(&resize_exact(&img, dw, 1, Filter::Nearest).unwrap());
            let src = bytes(&img);
            for (i, v) in out.iter().enumerate() {
                let x = ((2 * i as u64 + 1) * sw as u64 / (2 * dw as u64)) as usize;
                prop_assert_eq!(*v, src[x.min(sw as usize - 1)]);
            }
        }
    }
}
