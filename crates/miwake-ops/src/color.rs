//! 画素の形式の変換。グレー化、チャネルの並び、アルファの乗算、サンプルの型、
//! チャネルの分解と合成。

use miwake_core::{Error, Image, ImageBuf, Layout, PixelFormat, Result, Sample, SampleType};

use crate::pixel::{self, IntSample, SampleMath};

/// グレー化の重み。
///
/// `u8` と `u16` は、重みを 32768 倍して丸めた 15 ビットの固定小数で計算し、ちょうど半分は
/// 切り上げる (`(R × wr + G × wg + B × wb + 16384) >> 15`)。`f32` は `f64` で重みを掛けて
/// `f32` に丸める。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum GrayWeights {
    /// ITU-R BT.601 (0.299, 0.587, 0.114)。整数の重みは (9798, 19235, 3735) で、OpenCV の
    /// `cvtColor(COLOR_RGB2GRAY)` と同じ。
    #[default]
    Bt601,
    /// ITU-R BT.709 (0.2126, 0.7152, 0.0722)。整数の重みは (6966, 23436, 2366)。
    Bt709,
    /// R、G、B の平均。整数は `(R + G + B + 1) / 3`。
    Average,
}

impl GrayWeights {
    /// 名前から作る。大文字と小文字は区別しない。
    ///
    /// `bt601` (`bt.601`、`601`、`rec601`)、`bt709` (`bt.709`、`709`、`rec709`)、`average` (`avg`、
    /// `mean`)。
    pub fn parse(name: &str) -> Result<GrayWeights> {
        match name.trim().to_ascii_lowercase().as_str() {
            "bt601" | "bt.601" | "601" | "rec601" => Ok(GrayWeights::Bt601),
            "bt709" | "bt.709" | "709" | "rec709" => Ok(GrayWeights::Bt709),
            "average" | "avg" | "mean" => Ok(GrayWeights::Average),
            other => Err(Error::invalid(format!(
                "unknown gray weights {other:?} (expected bt601, bt709 or average)"
            ))),
        }
    }
}

/// 輝度を計算できるサンプルの型。
trait Luma: SampleMath {
    /// R、G、B から輝度を計算する。
    fn luma(r: Self, g: Self, b: Self, weights: GrayWeights) -> Self;
}

/// 整数の輝度 ([`GrayWeights`] の式)。重みの和はどちらも 32768 なので、`u16` の最大値でも
/// 途中の値は `65535 × 32768 + 16384 < 2^31` で `u32` に収まる。
#[inline]
fn luma_int(r: u32, g: u32, b: u32, weights: GrayWeights) -> u32 {
    match weights {
        GrayWeights::Bt601 => (r * 9798 + g * 19235 + b * 3735 + 16384) >> 15,
        GrayWeights::Bt709 => (r * 6966 + g * 23436 + b * 2366 + 16384) >> 15,
        GrayWeights::Average => (r + g + b + 1) / 3,
    }
}

impl Luma for u8 {
    #[inline]
    fn luma(r: u8, g: u8, b: u8, weights: GrayWeights) -> u8 {
        luma_int(r as u32, g as u32, b as u32, weights) as u8
    }
}

impl Luma for u16 {
    #[inline]
    fn luma(r: u16, g: u16, b: u16, weights: GrayWeights) -> u16 {
        luma_int(r as u32, g as u32, b as u32, weights) as u16
    }
}

impl Luma for f32 {
    #[inline]
    fn luma(r: f32, g: f32, b: f32, weights: GrayWeights) -> f32 {
        let (r, g, b) = (r as f64, g as f64, b as f64);
        let y = match weights {
            GrayWeights::Bt601 => 0.299 * r + 0.587 * g + 0.114 * b,
            GrayWeights::Bt709 => 0.2126 * r + 0.7152 * g + 0.0722 * b,
            GrayWeights::Average => (r + g + b) / 3.0,
        };
        y as f32
    }
}

/// グレーにする。
///
/// アルファがあれば `GrayA` (アルファはそのまま写す)、無ければ `Gray` を返す。グレーの入力は
/// そのまま (複製で) 返す。BGR の並びも R、G、B を正しく拾う。式は [`GrayWeights`] のとおり。
///
/// BT.601 の `u8` と `u16` は、OpenCV の `cvtColor(COLOR_RGB2GRAY)` と画素単位で一致する
/// (opencv-python 5.1.0 で、`u8` は全 2^24 色、`u16` は乱数の 262,144 画素で確かめた)。
/// `f32` は OpenCV が `f32` で計算するので丸めが違い、`[0, 1]` の入力で 2e-7 以内の差が出る。
/// `f32` の範囲外の値もそのまま計算する。乗算済みの画像は、乗算済みのまま計算する (重みの
/// 和は 1 なので、乗算済みの輝度になる)。
///
/// カラーの ICC プロファイルはグレーの画像には使えないので、引き継がない (色空間の印は残す)。
pub fn gray(img: &Image, weights: GrayWeights) -> Result<Image> {
    let layout = img.layout();
    if layout.is_gray() {
        return Ok(img.clone());
    }
    let out_layout = if layout.has_alpha() {
        Layout::GrayA
    } else {
        Layout::Gray
    };
    gray_as(img, out_layout, weights)
}

/// カラー画像から輝度を計算する。出力の並びに従ってアルファを追加・保持・削除する。
fn gray_as(img: &Image, layout: Layout, weights: GrayWeights) -> Result<Image> {
    let mut buf = ImageBuf::new_like_format(img, img.format().with_layout(layout))?;
    let alpha = layout.has_alpha();
    match img.sample_type() {
        SampleType::U8 => gray_rows::<u8>(img, &mut buf, alpha, weights),
        SampleType::U16 => gray_rows::<u16>(img, &mut buf, alpha, weights),
        SampleType::F32 => gray_rows::<f32>(img, &mut buf, alpha, weights),
    }
    Ok(buf.into_image())
}

fn gray_rows<T: Luma>(img: &Image, buf: &mut ImageBuf, alpha: bool, weights: GrayWeights) {
    use GrayWeights::*;
    let layout = img.layout();
    pixel::map_rows::<T, T, _>(img, buf, |s, d| match weights {
        Bt601 => gray_row(s, d, layout, alpha, |r, g, b| T::luma(r, g, b, Bt601)),
        Bt709 => gray_row(s, d, layout, alpha, |r, g, b| T::luma(r, g, b, Bt709)),
        Average => gray_row(s, d, layout, alpha, |r, g, b| T::luma(r, g, b, Average)),
    });
}

/// 重みと R・B の位置、アルファの有無を決めてから、固定長の画素を写す。
fn gray_row<T: SampleMath>(
    s: &[T],
    d: &mut [T],
    layout: Layout,
    alpha: bool,
    y: impl Fn(T, T, T) -> T,
) {
    let opaque = T::from_unit(1.0);
    match (layout, alpha) {
        (Layout::Rgb, false) => map_layout_row(s, d, |[r, g, b]| [y(r, g, b)]),
        (Layout::Bgr, false) => map_layout_row(s, d, |[b, g, r]| [y(r, g, b)]),
        (Layout::Rgba, false) => map_layout_row(s, d, |[r, g, b, _]| [y(r, g, b)]),
        (Layout::Bgra, false) => map_layout_row(s, d, |[b, g, r, _]| [y(r, g, b)]),
        (Layout::Rgb, true) => map_layout_row(s, d, |[r, g, b]| [y(r, g, b), opaque]),
        (Layout::Bgr, true) => map_layout_row(s, d, |[b, g, r]| [y(r, g, b), opaque]),
        (Layout::Rgba, true) => map_layout_row(s, d, |[r, g, b, a]| [y(r, g, b), a]),
        (Layout::Bgra, true) => map_layout_row(s, d, |[b, g, r, a]| [y(r, g, b), a]),
        _ => unreachable!("gray_as requires a color image"),
    }
}

/// 出力のチャネルの値の出どころ。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    /// 入力のこの番号のチャネル。
    Channel(usize),
    /// 最大値 (不透明のアルファ)。
    Opaque,
    /// 入力の R、G、B から BT.601 の輝度。
    Luma,
}

/// 並び `from` から `to` に直すときの、出力のチャネルごとの出どころ。
fn layout_plan(from: Layout, to: Layout) -> Vec<Source> {
    let mut plan = vec![Source::Opaque; to.channels()];
    match (to.rgb_indices(), from.rgb_indices()) {
        (Some(dst), Some(src)) => {
            for k in 0..3 {
                plan[dst[k]] = Source::Channel(src[k]);
            }
        }
        (Some(dst), None) => {
            for k in 0..3 {
                plan[dst[k]] = Source::Channel(0);
            }
        }
        (None, Some(_)) => plan[0] = Source::Luma,
        (None, None) => plan[0] = Source::Channel(0),
    }
    if let Some(a) = to.alpha_index() {
        plan[a] = from.alpha_index().map_or(Source::Opaque, Source::Channel);
    }
    plan
}

/// チャネルの並びを変える。
///
/// RGB と BGR の入れ替え、アルファの追加 (最大値、`f32` は 1) と削除、グレーからカラー
/// (同じ値を 3 つに複製)、カラーからグレー (BT.601、[`gray`] と同じ計算) を、組み合わせて
/// 行う。同じ並びなら入力をそのまま (複製で) 返す。乗算済みの画像からアルファを削ると、
/// 黒の上に合成した色になる (値はそのまま)。グレーとカラーの間を変えるときは、ICC
/// プロファイルを引き継がない。
pub fn to_layout(img: &Image, layout: Layout) -> Result<Image> {
    let from = img.layout();
    if from == layout {
        return Ok(img.clone());
    }
    let plan = layout_plan(from, layout);
    if plan[0] == Source::Luma {
        return gray_as(img, layout, GrayWeights::Bt601);
    }
    let format = img.format().with_layout(layout);
    let mut buf = ImageBuf::new_like_format(img, format)?;
    match img.sample_type() {
        SampleType::U8 => convert_layout::<u8>(img, &mut buf, &plan),
        SampleType::U16 => convert_layout::<u16>(img, &mut buf, &plan),
        SampleType::F32 => convert_layout::<f32>(img, &mut buf, &plan),
    }
    let out = buf.into_image();
    Ok(if from.is_gray() == layout.is_gray() {
        out.inherit_metadata(img)
    } else {
        out
    })
}

/// 行を固定長の画素に分け、各画素を `f` で写す。
fn map_layout_row<T: Sample, const N: usize, const M: usize>(
    s: &[T],
    d: &mut [T],
    f: impl Fn([T; N]) -> [T; M],
) {
    for (&p, o) in s.as_chunks::<N>().0.iter().zip(d.as_chunks_mut::<M>().0) {
        *o = f(p);
    }
}

fn convert_layout<T: SampleMath>(img: &Image, buf: &mut ImageBuf, plan: &[Source]) {
    use Source::{Channel as C, Opaque};

    let n = img.channels();
    let opaque = T::from_unit(1.0);
    pixel::map_rows::<T, T, _>(img, buf, |s, d| {
        // 出どころの判定を画素のループの外で済ませる。
        match (n, plan) {
            (1, [C(0), Opaque]) => map_layout_row(s, d, |[y]| [y, opaque]),
            (2, [C(0)]) => map_layout_row(s, d, |[y, _]| [y]),
            (1, [C(0), C(0), C(0)]) => map_layout_row(s, d, |[y]| [y; 3]),
            (2, [C(0), C(0), C(0)]) => map_layout_row(s, d, |[y, _]| [y; 3]),
            (1, [C(0), C(0), C(0), Opaque]) => map_layout_row(s, d, |[y]| [y, y, y, opaque]),
            (2, [C(0), C(0), C(0), C(1)]) => map_layout_row(s, d, |[y, a]| [y, y, y, a]),
            (3, [C(2), C(1), C(0)]) => map_layout_row(s, d, |[x, y, z]| [z, y, x]),
            (4, [C(2), C(1), C(0), C(3)]) => map_layout_row(s, d, |[x, y, z, a]| [z, y, x, a]),
            (3, [C(0), C(1), C(2), Opaque]) => map_layout_row(s, d, |[x, y, z]| [x, y, z, opaque]),
            (3, [C(2), C(1), C(0), Opaque]) => map_layout_row(s, d, |[x, y, z]| [z, y, x, opaque]),
            (4, [C(0), C(1), C(2)]) => map_layout_row(s, d, |[x, y, z, _]| [x, y, z]),
            (4, [C(2), C(1), C(0)]) => map_layout_row(s, d, |[x, y, z, _]| [z, y, x]),
            _ => unreachable!("unexpected layout conversion: {n} channels to {plan:?}"),
        }
    });
}

/// 色にアルファを掛けて、乗算済み (premultiplied) にする。
///
/// 整数は `round(c × a / max)` (`max` は奇数なので、ちょうど半分は起きない)、`f32` は `c × a`。
/// アルファの無い並びと、すでに乗算済みの画像は、そのまま (複製で) 返す。
pub fn premultiply(img: &Image) -> Result<Image> {
    let Some(alpha) = img.layout().alpha_index() else {
        return Ok(img.clone());
    };
    if img.format().premultiplied {
        return Ok(img.clone());
    }
    let mut format = img.format();
    format.premultiplied = true;
    let mut buf = ImageBuf::new_like_format(img, format)?;
    match img.sample_type() {
        SampleType::U8 => scale_by_alpha(img, &mut buf, alpha, times_alpha::<u8>),
        SampleType::U16 => scale_by_alpha(img, &mut buf, alpha, times_alpha::<u16>),
        SampleType::F32 => scale_by_alpha(img, &mut buf, alpha, |c: f32, a: f32| c * a),
    }
    Ok(buf.into_image().inherit_metadata(img))
}

/// 各画素の、アルファ以外のチャネルを `op(色, アルファ)` で写す。アルファはそのまま写す。
/// `alpha` はアルファのチャネルの番号。
fn scale_by_alpha<T: Sample>(
    img: &Image,
    buf: &mut ImageBuf,
    alpha: usize,
    op: impl Fn(T, T) -> T + Sync,
) {
    pixel::map_rows::<T, T, _>(img, buf, |s, d| match alpha {
        1 => map_layout_row(s, d, |[y, a]| [op(y, a), a]),
        3 => map_layout_row(s, d, |[x, y, z, a]| [op(x, a), op(y, a), op(z, a), a]),
        _ => unreachable!("unexpected alpha index: {alpha}"),
    });
}

/// 整数の色 `c` にアルファ `a` を掛ける ([`pixel::premultiply_int`])。
fn times_alpha<T: IntSample>(c: T, a: T) -> T {
    T::from_u32(pixel::premultiply_int(c.get(), a.get(), T::MAX))
}

/// 整数の色 `c` をアルファ `a` で割る ([`pixel::unpremultiply_int`])。
pub(crate) fn over_alpha<T: IntSample>(c: T, a: T) -> T {
    T::from_u32(pixel::unpremultiply_int(c.get(), a.get(), T::MAX))
}

/// 0 以下と NaN のアルファでは割らない。
#[inline]
pub(crate) fn over_alpha_f32(c: f32, a: f32) -> f32 {
    if a > 0.0 { c / a } else { 0.0 }
}

/// 乗算済みの色をアルファで割って、非乗算 (straight) に戻す。
///
/// 整数は `round(c × max / a)` (ちょうど半分は切り上げ) を最大値に収める。`f32` は `c / a`
/// (範囲外の値もそのまま)。アルファが 0 (`f32` は 0 以下) の画素の色は 0 にする。アルファの
/// 無い並びと、乗算済みの印の無い画像は、そのまま (複製で) 返す。
pub fn unpremultiply(img: &Image) -> Result<Image> {
    let Some(alpha) = img.layout().alpha_index() else {
        return Ok(img.clone());
    };
    if !img.format().premultiplied {
        return Ok(img.clone());
    }
    let mut format = img.format();
    format.premultiplied = false;
    let mut buf = ImageBuf::new_like_format(img, format)?;
    match img.sample_type() {
        SampleType::U8 => scale_by_alpha(img, &mut buf, alpha, over_alpha::<u8>),
        SampleType::U16 => scale_by_alpha(img, &mut buf, alpha, over_alpha::<u16>),
        SampleType::F32 => scale_by_alpha(img, &mut buf, alpha, over_alpha_f32),
    }
    Ok(buf.into_image().inherit_metadata(img))
}

/// サンプルの型を変える。
///
/// `u8` → `u16` は `v × 257`、`u16` → `u8` は `round(v / 257)`、整数 → `f32` は `v / max`、
/// `f32` → 整数は `round(clamp(v, 0, 1) × max)` (ちょうど半分は切り上げ、NaN は 0)。
/// 同じ型なら入力をそのまま (複製で) 返す。
pub fn depth(img: &Image, sample: SampleType) -> Result<Image> {
    let from = img.sample_type();
    if from == sample {
        return Ok(img.clone());
    }
    let mut buf = ImageBuf::new_like_format(img, img.format().with_sample(sample))?;
    match (from, sample) {
        (SampleType::U8, SampleType::U16) => {
            convert_samples::<u8, u16>(img, &mut buf, |v| v as u16 * 257)
        }
        (SampleType::U16, SampleType::U8) => convert_samples(img, &mut buf, u16_to_u8),
        (SampleType::U8, SampleType::F32) => {
            convert_samples::<u8, f32>(img, &mut buf, |v| v as f32 / 255.0)
        }
        (SampleType::U16, SampleType::F32) => {
            convert_samples::<u16, f32>(img, &mut buf, |v| v as f32 / 65535.0)
        }
        (SampleType::F32, SampleType::U8) => convert_samples(img, &mut buf, f32_to_u8),
        (SampleType::F32, SampleType::U16) => {
            convert_samples::<f32, u16>(img, &mut buf, |v| u16::from_unit(v as f64))
        }
        // 同じ型は上で返している
        _ => return Ok(img.clone()),
    }
    Ok(buf.into_image().inherit_metadata(img))
}

#[inline]
pub(crate) fn u16_to_u8(v: u16) -> u8 {
    ((v as u32 + 128) / 257) as u8
}

#[inline]
pub(crate) fn f32_to_u8(v: f32) -> u8 {
    u8::from_unit(v as f64)
}

fn convert_samples<S: Sample, D: Sample>(
    img: &Image,
    buf: &mut ImageBuf,
    f: impl Fn(S) -> D + Sync,
) {
    pixel::map_rows::<S, D, _>(img, buf, |s, d| {
        for (o, &v) in d.iter_mut().zip(s) {
            *o = f(v);
        }
    });
}

/// 1 つのチャネルを `Gray` の画像として取り出す。
///
/// `index` はメモリ上の番号 (BGR の 0 番は青)。範囲外ならエラー。`Gray` の入力はそのまま
/// (複製で) 返す。ICC プロファイルは引き継がない (色空間の印は残す)。
pub fn channel(img: &Image, index: usize) -> Result<Image> {
    let n = img.channels();
    if index >= n {
        return Err(Error::invalid(format!(
            "channel index {index} is out of range for a {} image with {n} channels",
            img.layout().name()
        )));
    }
    if img.layout() == Layout::Gray {
        return Ok(img.clone());
    }
    let mut buf = ImageBuf::new_like_plane(img);
    extract(img, index, &mut buf);
    Ok(buf.into_image())
}

/// すべてのチャネルを、メモリ上の順に `Gray` の画像として取り出す。ICC プロファイルは
/// 引き継がない (色空間の印は残す)。
pub fn split(img: &Image) -> Vec<Image> {
    if img.layout() == Layout::Gray {
        return vec![img.clone()];
    }
    (0..img.channels())
        .map(|index| {
            let mut buf = ImageBuf::new_like_plane(img);
            extract(img, index, &mut buf);
            buf.into_image()
        })
        .collect()
}

fn extract(img: &Image, index: usize, buf: &mut ImageBuf) {
    fn go<T: Sample>(img: &Image, index: usize, buf: &mut ImageBuf) {
        let n = img.channels();
        pixel::map_rows::<T, T, _>(img, buf, |s, d| {
            for (o, p) in d.iter_mut().zip(s.chunks_exact(n)) {
                *o = p[index];
            }
        });
    }
    match img.sample_type() {
        SampleType::U8 => go::<u8>(img, index, buf),
        SampleType::U16 => go::<u16>(img, index, buf),
        SampleType::F32 => go::<f32>(img, index, buf),
    }
}

/// `Gray` の画像を並べて、並び `layout` の画像を作る ([`split`] の逆)。
///
/// `planes` はメモリ上の順に、チャネル数と同じ数だけ渡す。すべて同じ大きさ、同じサンプルの
/// 型の `Gray` であること。出力は非乗算で、色空間の印は最初の画像から取る。
pub fn merge(planes: &[Image], layout: Layout) -> Result<Image> {
    let n = layout.channels();
    if planes.len() != n {
        return Err(Error::invalid(format!(
            "merging into {} needs {n} planes (got {})",
            layout.name(),
            planes.len()
        )));
    }
    let first = &planes[0];
    for (i, p) in planes.iter().enumerate() {
        if p.layout() != Layout::Gray {
            return Err(Error::invalid(format!(
                "plane {i} is {}, not gray",
                p.layout().name()
            )));
        }
        if (p.width(), p.height()) != (first.width(), first.height()) {
            return Err(Error::invalid(format!(
                "plane {i} is {}x{}, but plane 0 is {}x{}",
                p.width(),
                p.height(),
                first.width(),
                first.height()
            )));
        }
        if p.sample_type() != first.sample_type() {
            return Err(Error::invalid(format!(
                "plane {i} is {}, but plane 0 is {}",
                p.sample_type().name(),
                first.sample_type().name()
            )));
        }
    }
    let mut format = PixelFormat::new(first.sample_type(), layout);
    format.color_space = first.format().color_space;
    let mut buf = ImageBuf::new_like_format(first, format)?;
    fn go<T: Sample>(planes: &[Image], buf: &mut ImageBuf) {
        pixel::for_each_row(buf, |y, out| {
            let out: &mut [T] = pixel::cast_mut(out);
            match planes {
                [a] => out.copy_from_slice(pixel::cast(a.row(y))),
                [a, b] => merge_row(out, [a, b], y),
                [a, b, c] => merge_row(out, [a, b, c], y),
                [a, b, c, d] => merge_row(out, [a, b, c, d], y),
                _ => unreachable!("unexpected plane count"),
            }
        });
    }
    match first.sample_type() {
        SampleType::U8 => go::<u8>(planes, &mut buf),
        SampleType::U16 => go::<u16>(planes, &mut buf),
        SampleType::F32 => go::<f32>(planes, &mut buf),
    }
    Ok(buf.into_image())
}

/// 入力の各行から 1 サンプルずつ読み、出力の画素を一度で書く。
fn merge_row<T: Sample, const N: usize>(out: &mut [T], planes: [&Image; N], y: u32) {
    let rows = planes.map(|p| pixel::cast::<T>(p.row(y)));
    let pixels = out.as_chunks_mut::<N>().0;
    for row in rows {
        assert_eq!(row.len(), pixels.len());
    }
    for (x, pixel) in pixels.iter_mut().enumerate() {
        *pixel = std::array::from_fn(|c| rows[c][x]);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use proptest::prelude::*;

    use super::*;
    use crate::testutil::{self, bytes, noise_u8};

    /// 論理の (R, G, B) で指定した画素を、並び `layout` の画像にする。アルファは 200。
    fn rgb_pixels(layout: Layout, pixels: &[[u8; 3]]) -> Image {
        let idx = layout.rgb_indices().unwrap();
        Image::from_fn_u8(pixels.len() as u32, 1, layout, |x, _, c| {
            if Some(c) == layout.alpha_index() {
                200
            } else {
                pixels[x as usize][idx.iter().position(|&i| i == c).unwrap()]
            }
        })
        .unwrap()
    }

    #[test]
    fn gray_integer_formula_exact_values() {
        let px = [
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [12, 200, 77],
            [255, 255, 255],
            [0, 0, 250],
        ];
        for layout in [Layout::Rgb, Layout::Bgr] {
            let g = gray(&rgb_pixels(layout, &px), GrayWeights::Bt601).unwrap();
            assert_eq!(g.layout(), Layout::Gray);
            // 最後の画素は 250 × 0.114 = 28.5 だが、整数の重みでは 250 × 3735 / 32768 = 28.496 で
            // 28 (OpenCV と同じ)
            assert_eq!(bytes(&g), [76, 150, 29, 130, 255, 28]);
            let g = gray(&rgb_pixels(layout, &px), GrayWeights::Bt709).unwrap();
            assert_eq!(bytes(&g), [54, 182, 18, 151, 255, 18]);
            let g = gray(&rgb_pixels(layout, &px), GrayWeights::Average).unwrap();
            assert_eq!(bytes(&g), [85, 85, 85, 96, 255, 83]);
        }
        for layout in [Layout::Rgba, Layout::Bgra] {
            let g = gray(&rgb_pixels(layout, &px), GrayWeights::Bt601).unwrap();
            assert_eq!(g.layout(), Layout::GrayA);
            assert_eq!(&bytes(&g)[..6], &[76, 200, 150, 200, 29, 200]);
        }
    }

    #[test]
    fn gray_bgr_equals_rgb_on_noise() {
        let rgb = noise_u8(37, 23, Layout::Rgba, 7);
        let bgr = to_layout(&rgb, Layout::Bgra).unwrap();
        for w in [GrayWeights::Bt601, GrayWeights::Bt709, GrayWeights::Average] {
            let a = gray(&rgb, w).unwrap();
            let b = gray(&bgr, w).unwrap();
            assert!(a.same_pixels(&b));
            assert!(gray(&testutil::strided(&bgr), w).unwrap().same_pixels(&a));
            // 素朴な式と比べる
            let src = bytes(&rgb);
            let got = bytes(&a);
            let pairs = src.as_chunks::<4>().0.iter().zip(got.as_chunks::<2>().0);
            for (p, g) in pairs {
                let (r, gg, b) = (p[0] as u32, p[1] as u32, p[2] as u32);
                let want = match w {
                    GrayWeights::Bt601 => (r * 9798 + gg * 19235 + b * 3735 + 16384) >> 15,
                    GrayWeights::Bt709 => (r * 6966 + gg * 23436 + b * 2366 + 16384) >> 15,
                    GrayWeights::Average => (r + gg + b + 1) / 3,
                };
                assert_eq!(g, &[want as u8, p[3]]);
            }
        }
    }

    #[test]
    fn gray_u16_f32_and_gray_input() {
        let img = testutil::from_fn::<u16>(3, 1, Layout::Bgr, |x, _, c| {
            if c == 2 - x as usize { 65535 } else { 0 }
        });
        // BGR で x=0 は R、x=1 は G、x=2 は B
        assert_eq!(
            testutil::values::<u16>(&gray(&img, GrayWeights::Bt601).unwrap()),
            [19596, 38469, 7470]
        );
        let f = testutil::from_fn::<f32>(1, 1, Layout::Rgb, |_, _, c| [1.0, 0.5, 0.0][c]);
        let g = testutil::values::<f32>(&gray(&f, GrayWeights::Bt601).unwrap());
        assert!((g[0] - (0.299 + 0.5 * 0.587) as f32).abs() < 1e-6);
        let g = noise_u8(4, 4, Layout::GrayA, 1);
        assert!(gray(&g, GrayWeights::Bt709).unwrap().same_pixels(&g));
        // カラーの ICC は引き継がない
        let icc: Arc<[u8]> = Arc::from(vec![9u8]);
        let c = noise_u8(2, 2, Layout::Rgb, 1).with_icc_profile(Some(icc));
        assert!(
            gray(&c, GrayWeights::Bt601)
                .unwrap()
                .icc_profile()
                .is_none()
        );
        assert!(to_layout(&c, Layout::Bgr).unwrap().icc_profile().is_some());
    }

    /// opencv-python 5.1.0 の `cv2.cvtColor(.., cv2.COLOR_RGB2GRAY)` の出力。整数は、重みの和の
    /// 端数がちょうど半分の色 (切り上げる)、半分の 1 つ手前の色 (`u16` だけ。`u8` の色には無い)、
    /// 最大値、固定シードの乱数。
    const OPENCV_U8: [([u8; 3], u8); 12] = [
        ([0, 0, 250], 28),
        ([255, 255, 255], 255),
        ([1, 1, 1], 1),
        ([0, 12, 4], 8),
        ([85, 145, 105], 123),
        ([170, 110, 150], 133),
        ([78, 91, 115], 90),
        ([220, 217, 51], 199),
        ([205, 54, 26], 96),
        ([87, 0, 212], 50),
        ([162, 221, 159], 196),
        ([126, 201, 255], 185),
    ];
    const OPENCV_U16: [([u16; 3], u16); 16] = [
        ([65535, 65535, 65535], 65535),
        ([65535, 0, 0], 19596),
        ([0, 65535, 0], 38469),
        ([0, 0, 65535], 7470),
        ([0, 0, 16384], 1868),
        ([0, 0, 49152], 5603),
        ([0, 9973, 1959], 6078),
        ([0, 0, 28377], 3234),
        ([0, 0, 61145], 6969),
        ([0, 9973, 13952], 7444),
        ([58394, 3917, 10458], 20952),
        ([31892, 52228, 45059], 45330),
        ([50432, 20251, 50513], 32725),
        ([31995, 34707, 60057], 36786),
        ([423, 18268, 37544], 15129),
        ([63937, 64210, 1207], 56947),
    ];
    const OPENCV_F32: [([f32; 3], f32); 8] = [
        ([0.80766076, 0.93774825, 0.05362928], 0.79806256),
        ([0.69919705, 0.27691817, 0.596538], 0.4396162),
        ([0.51220816, 0.94721544, 0.51519334], 0.7678978),
        ([0.629809, 0.3049966, 0.7022824], 0.44740608),
        ([0.40064716, 0.9585965, 0.26960552], 0.71322465),
        ([0.07878876, 0.13753986, 0.5155078], 0.16306162),
        ([0.029181063, 0.07663697, 0.29014456], 0.08678752),
        ([0.79660785, 0.70664924, 0.43642855], 0.7027417),
    ];

    /// 論理の (R, G, B) の並び `px` から、並び `layout` のメモリ上のチャネル `c` の値を引く
    /// 関数を作る (アルファは `opaque`)。
    fn pick<T: Copy>(px: &[([T; 3], T)], layout: Layout, opaque: T) -> impl Fn(u32, usize) -> T {
        let idx = layout.rgb_indices().unwrap();
        move |x, c| match idx.iter().position(|&i| i == c) {
            Some(k) => px[x as usize].0[k],
            None => opaque,
        }
    }

    #[test]
    fn gray_bt601_matches_opencv() {
        for layout in [Layout::Rgb, Layout::Bgr, Layout::Bgra] {
            let name = layout.name();
            let out = if layout.has_alpha() {
                Layout::GrayA
            } else {
                Layout::Gray
            };
            // gray と to_layout は同じ式。どちらも OpenCV と一致する
            let check = |img: &Image| {
                let g = gray(img, GrayWeights::Bt601).unwrap();
                assert!(g.same_pixels(&to_layout(img, out).unwrap()), "{name}");
                to_layout(img, Layout::Gray).unwrap()
            };

            let f = pick(&OPENCV_U8, layout, 255);
            let img = Image::from_fn_u8(OPENCV_U8.len() as u32, 1, layout, |x, _, c| f(x, c));
            let want: Vec<u8> = OPENCV_U8.iter().map(|p| p.1).collect();
            assert_eq!(bytes(&check(&img.unwrap())), want, "{name}");

            let f = pick(&OPENCV_U16, layout, 65535);
            let img =
                testutil::from_fn::<u16>(OPENCV_U16.len() as u32, 1, layout, |x, _, c| f(x, c));
            let want: Vec<u16> = OPENCV_U16.iter().map(|p| p.1).collect();
            assert_eq!(testutil::values::<u16>(&check(&img)), want, "{name}");

            // f32 は OpenCV が f32 で計算するので、丸めの分だけ違ってよい
            let f = pick(&OPENCV_F32, layout, 1.0);
            let img =
                testutil::from_fn::<f32>(OPENCV_F32.len() as u32, 1, layout, |x, _, c| f(x, c));
            for (got, (_, want)) in testutil::values::<f32>(&check(&img)).iter().zip(OPENCV_F32) {
                assert!((got - want).abs() <= 2e-7, "{name}: {got} vs {want}");
            }
        }
    }

    #[test]
    fn premultiplied_metadata_requires_an_alpha_channel() {
        for layout in [Layout::Gray, Layout::Rgb, Layout::Bgr] {
            let img = Image::from_fn_u8(3, 2, layout, |x, y, c| (x + y + c as u32) as u8).unwrap();
            let marked = img.with_premultiplied(true);
            assert_eq!(img.to_packed_vec(), marked.to_packed_vec());
            assert!(!marked.format().premultiplied);
            assert!(
                !gray(&marked, GrayWeights::default())
                    .unwrap()
                    .format()
                    .premultiplied
            );
            assert!(
                !to_layout(&marked, Layout::Gray)
                    .unwrap()
                    .format()
                    .premultiplied
            );
            assert!(!to_layout(&marked, layout).unwrap().format().premultiplied);
        }
        let rgba = Image::from_fn_u8(2, 1, Layout::Rgba, |_, _, _| 60)
            .unwrap()
            .with_premultiplied(true);
        assert!(
            gray(&rgba, GrayWeights::default())
                .unwrap()
                .format()
                .premultiplied
        );
        assert!(rgba.relabel(Layout::Bgra).unwrap().format().premultiplied);
        assert!(
            !to_layout(&rgba, Layout::Rgb)
                .unwrap()
                .format()
                .premultiplied
        );
    }

    #[test]
    fn layout_conversions() {
        let img =
            Image::from_fn_u8(2, 1, Layout::Rgb, |x, _, c| (x * 10 + c as u32 + 1) as u8).unwrap();
        assert_eq!(
            bytes(&to_layout(&img, Layout::Bgr).unwrap()),
            [3, 2, 1, 13, 12, 11]
        );
        let rgba = to_layout(&img, Layout::Rgba).unwrap();
        assert_eq!(bytes(&rgba), [1, 2, 3, 255, 11, 12, 13, 255]);
        assert_eq!(
            bytes(&to_layout(&rgba, Layout::Bgra).unwrap()),
            [3, 2, 1, 255, 13, 12, 11, 255]
        );
        assert!(to_layout(&rgba, Layout::Rgb).unwrap().same_pixels(&img));
        let g = Image::from_fn_u8(2, 1, Layout::GrayA, |x, _, c| {
            (x * 100 + c as u32 * 7) as u8
        })
        .unwrap();
        assert_eq!(
            bytes(&to_layout(&g, Layout::Bgra).unwrap()),
            [0, 0, 0, 7, 100, 100, 100, 107]
        );
        assert_eq!(
            bytes(&to_layout(&g, Layout::Rgb).unwrap()),
            [0, 0, 0, 100, 100, 100]
        );
        assert_eq!(bytes(&to_layout(&g, Layout::Gray).unwrap()), [0, 100]);
        let px = rgb_pixels(Layout::Bgra, &[[255, 0, 0]]);
        assert_eq!(bytes(&to_layout(&px, Layout::GrayA).unwrap()), [76, 200]);
        assert_eq!(bytes(&to_layout(&px, Layout::Gray).unwrap()), [76]);
        let u = testutil::from_fn::<u16>(1, 1, Layout::Gray, |_, _, _| 5);
        assert_eq!(
            testutil::values::<u16>(&to_layout(&u, Layout::Rgba).unwrap()),
            [5, 5, 5, 65535]
        );
        let f = testutil::from_fn::<f32>(1, 1, Layout::Rgb, |_, _, c| c as f32);
        assert_eq!(
            testutil::values::<f32>(&to_layout(&f, Layout::Bgra).unwrap()),
            [2.0, 1.0, 0.0, 1.0]
        );
        // 乗算済みの印は、アルファが残るときだけ残す
        let pm = noise_u8(2, 2, Layout::Rgba, 3).with_premultiplied(true);
        assert!(to_layout(&pm, Layout::Bgra).unwrap().format().premultiplied);
        assert!(!to_layout(&pm, Layout::Rgb).unwrap().format().premultiplied);
    }

    #[test]
    fn layout_copies_f32_bits_without_arithmetic() {
        // ダイジェストで区別しない NaN の符号・ペイロードも、写すだけのチャネルでは残す。
        let values = [0x7fc0_1234, 0xffc0_5678, 0x8000_0000, 0x7fc0_9abc];
        for from in Layout::ALL {
            let img = testutil::from_fn::<f32>(19, 3, from, |x, y, c| {
                f32::from_bits(values[((x + y) as usize + c) % 4])
            });
            let img = testutil::strided(&img);
            for to in Layout::ALL {
                let out = to_layout(&img, to).unwrap();
                for (i, src) in layout_plan(from, to).into_iter().enumerate() {
                    if let Source::Channel(c) = src {
                        let want = channel(&img, c).unwrap();
                        assert!(
                            channel(&out, i).unwrap().same_pixels(&want),
                            "{from:?} -> {to:?}, {i}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn premultiply_round_trip() {
        let img = Image::from_fn_u8(4, 1, Layout::Rgba, |x, _, c| {
            [
                [255, 128, 0, 128],
                [100, 50, 25, 3],
                [9, 9, 9, 0],
                [77, 88, 99, 255],
            ][x as usize][c]
        })
        .unwrap();
        let p = premultiply(&img).unwrap();
        assert!(p.format().premultiplied);
        assert_eq!(
            bytes(&p),
            [128, 64, 0, 128, 1, 1, 0, 3, 0, 0, 0, 0, 77, 88, 99, 255]
        );
        assert!(premultiply(&p).unwrap().same_pixels(&p));
        let u = unpremultiply(&p).unwrap();
        assert!(!u.format().premultiplied);
        assert_eq!(
            bytes(&u),
            [255, 128, 0, 128, 85, 85, 0, 3, 0, 0, 0, 0, 77, 88, 99, 255]
        );
        // 印の無い画像と、アルファの無い画像はそのまま
        assert!(unpremultiply(&img).unwrap().same_pixels(&img));
        let rgb = noise_u8(3, 3, Layout::Rgb, 1);
        assert!(premultiply(&rgb).unwrap().same_pixels(&rgb));
        // 不透明なら往復で変わらない
        let opaque = Image::from_fn_u8(16, 16, Layout::GrayA, |x, y, c| {
            if c == 1 { 255 } else { (x * 16 + y) as u8 }
        })
        .unwrap();
        assert!(
            unpremultiply(&premultiply(&opaque).unwrap())
                .unwrap()
                .same_pixels(&opaque)
        );
        let u16img = testutil::from_fn::<u16>(1, 1, Layout::GrayA, |_, _, c| [65535, 32768][c]);
        assert_eq!(
            testutil::values::<u16>(&premultiply(&u16img).unwrap()),
            [32768, 32768]
        );
        let f = testutil::from_fn::<f32>(2, 1, Layout::GrayA, |x, _, c| {
            [[0.5, 0.5], [0.3, 0.0]][x as usize][c]
        });
        let pf = premultiply(&f).unwrap();
        assert_eq!(testutil::values::<f32>(&pf), [0.25, 0.5, 0.0, 0.0]);
        assert_eq!(
            testutil::values::<f32>(&unpremultiply(&pf).unwrap()),
            [0.5, 0.5, 0.0, 0.0]
        );
    }

    #[test]
    fn depth_conversions() {
        let img = Image::from_fn_u8(256, 1, Layout::Gray, |x, _, _| x as u8).unwrap();
        let wide = depth(&img, SampleType::U16).unwrap();
        assert_eq!(testutil::values::<u16>(&wide)[255], 65535);
        assert_eq!(testutil::values::<u16>(&wide)[1], 257);
        assert!(depth(&wide, SampleType::U8).unwrap().same_pixels(&img));
        let f = depth(&img, SampleType::F32).unwrap();
        assert_eq!(testutil::values::<f32>(&f)[51], 0.2);
        assert!(depth(&f, SampleType::U8).unwrap().same_pixels(&img));
        let u = testutil::from_fn::<u16>(4, 1, Layout::Gray, |x, _, _| {
            [128, 129, 385, 386][x as usize]
        });
        assert_eq!(bytes(&depth(&u, SampleType::U8).unwrap()), [0, 1, 1, 2]);
        let f = testutil::from_fn::<f32>(5, 1, Layout::Gray, |x, _, _| {
            [0.5, -1.0, 2.0, f32::NAN, 0.6 / 255.0][x as usize]
        });
        assert_eq!(
            bytes(&depth(&f, SampleType::U8).unwrap()),
            [128, 0, 255, 0, 1]
        );
        assert_eq!(
            testutil::values::<u16>(&depth(&f, SampleType::U16).unwrap())[0],
            32768
        );
        let fu = depth(
            &testutil::from_fn::<u16>(1, 1, Layout::Gray, |_, _, _| 65535),
            SampleType::F32,
        )
        .unwrap();
        assert_eq!(testutil::values::<f32>(&fu), [1.0]);
        assert!(depth(&img, SampleType::U8).unwrap().same_pixels(&img));
    }

    #[test]
    fn split_merge_round_trip() {
        for layout in Layout::ALL {
            let img = noise_u8(9, 4, layout, 11);
            let planes = split(&testutil::strided(&img));
            assert_eq!(planes.len(), layout.channels());
            for (i, p) in planes.iter().enumerate() {
                assert!(p.same_pixels(&channel(&img, i).unwrap()));
            }
            assert!(merge(&planes, layout).unwrap().same_pixels(&img));
            let views: Vec<_> = planes.iter().map(testutil::strided).collect();
            assert!(merge(&views, layout).unwrap().same_pixels(&img));
        }
        let img = noise_u8(3, 2, Layout::Bgr, 1);
        assert_eq!(
            bytes(&channel(&img, 2).unwrap()),
            bytes(&img)
                .iter()
                .skip(2)
                .step_by(3)
                .copied()
                .collect::<Vec<_>>()
        );
        assert!(channel(&img, 3).is_err());
        let planes = split(&img);
        assert!(merge(&planes[..2], Layout::Rgb).is_err());
        assert!(
            merge(
                &[planes[0].clone(), planes[1].clone(), img.clone()],
                Layout::Rgb
            )
            .is_err()
        );
        let small = noise_u8(2, 2, Layout::Gray, 1);
        assert!(merge(&[planes[0].clone(), planes[1].clone(), small], Layout::Rgb).is_err());
        let wide = depth(&planes[0], SampleType::U16).unwrap();
        assert!(merge(&[wide, planes[1].clone(), planes[2].clone()], Layout::Rgb).is_err());
        let f = testutil::from_fn::<f32>(2, 2, Layout::Rgba, |x, y, c| {
            (x + y) as f32 + c as f32 * 0.25
        });
        assert!(merge(&split(&f), Layout::Rgba).unwrap().same_pixels(&f));
    }

    #[test]
    fn large_results_do_not_depend_on_threads() {
        let img = noise_u8(1000, 1000, Layout::Bgra, 12);
        testutil::assert_thread_invariant(|| gray(&img, GrayWeights::Bt601).unwrap());
        testutil::assert_thread_invariant(|| premultiply(&img).unwrap());
        testutil::assert_thread_invariant(|| to_layout(&img, Layout::Rgb).unwrap());
    }

    /// 操作ごとの結果の列を作る関数。
    type Op = dyn Fn(&Image) -> Vec<Result<Image>>;

    /// すべての形式と乗算済みの印の有無で、端の値 (透明、負、NaN のアルファを含む) を混ぜた画像と
    /// その切り出したビューに当てた結果 (画素、形式、ICC、エラー) を固定する。行の束をいくつも
    /// またぐ大きさは、1 スレッドと 8 スレッドで同じことも確かめる。
    #[test]
    fn results_are_pinned_on_every_format() {
        let small = testutil::every_kind_of_image(9, 7, 81);
        // 300x400 は直列で 2 束、600x500 は並列
        let large = [
            (300, 400, SampleType::U8, Layout::Rgba, true),
            (600, 500, SampleType::U16, Layout::Bgra, false),
            (600, 500, SampleType::F32, Layout::GrayA, true),
        ]
        .map(|(w, h, sample, layout, premultiplied)| {
            testutil::noise_with_edges(w, h, PixelFormat::new(sample, layout), 82)
                .with_premultiplied(premultiplied)
        });
        let ops: [(&str, &Op); 7] = [
            ("gray", &|img| {
                [GrayWeights::Bt601, GrayWeights::Bt709, GrayWeights::Average]
                    .map(|w| gray(img, w))
                    .into()
            }),
            ("to_layout", &|img| {
                Layout::ALL.map(|l| to_layout(img, l)).into()
            }),
            ("premultiply", &|img| vec![premultiply(img)]),
            ("unpremultiply", &|img| vec![unpremultiply(img)]),
            ("depth", &|img| {
                [SampleType::U8, SampleType::U16, SampleType::F32]
                    .map(|s| depth(img, s))
                    .into()
            }),
            // 範囲外の番号も含む
            ("channel", &|img| {
                (0..=img.channels()).map(|i| channel(img, i)).collect()
            }),
            ("split_merge", &|img| {
                let planes = split(img);
                let merged = merge(&planes, img.layout());
                planes.into_iter().map(Ok).chain([merged]).collect()
            }),
        ];
        let got: Vec<(&str, u64)> = ops
            .iter()
            .map(|&(name, op)| {
                let one = testutil::with_threads(1, || testutil::digest_results(&large, op));
                let eight = testutil::with_threads(8, || testutil::digest_results(&large, op));
                assert_eq!(one, eight, "{name} differs between 1 and 8 threads");
                let mut d = testutil::Digest::new();
                d.count(testutil::digest_results(&small, op));
                d.count(one);
                (name, d.finish())
            })
            .collect();
        testutil::assert_digests(
            &got,
            &[
                ("gray", 0x002F5EB438A2A5E1),
                ("to_layout", 0x714E108FB72EC7C3),
                ("premultiply", 0x5E36ED8C0110AEB6),
                ("unpremultiply", 0x5689CE84344F4598),
                ("depth", 0xF84F21FA6A762F4F),
                ("channel", 0x40C939C7894CAA9C),
                ("split_merge", 0xB0D3F175B973DBB6),
            ],
        );
    }

    proptest! {
        #[test]
        fn layout_round_trips(seed in any::<u32>(), from in 0usize..6, to in 0usize..6) {
            let (from, to) = (Layout::ALL[from], Layout::ALL[to]);
            let img = noise_u8(5, 3, from, seed);
            let there = to_layout(&img, to).unwrap();
            prop_assert_eq!(there.layout(), to);
            // 色の情報を落とさない変換は、往復で元に戻る
            if from.is_gray() == to.is_gray() && (!from.has_alpha() || to.has_alpha()) {
                prop_assert!(to_layout(&there, from).unwrap().same_pixels(&img));
            }
        }

        #[test]
        fn depth_round_trips(v in any::<u8>(), w in any::<u16>()) {
            let img = Image::from_fn_u8(1, 1, Layout::Gray, |_, _, _| v).unwrap();
            prop_assert!(depth(&depth(&img, SampleType::U16).unwrap(), SampleType::U8).unwrap().same_pixels(&img));
            prop_assert!(depth(&depth(&img, SampleType::F32).unwrap(), SampleType::U8).unwrap().same_pixels(&img));
            let u = testutil::from_fn::<u16>(1, 1, Layout::Gray, |_, _, _| w);
            prop_assert!(depth(&depth(&u, SampleType::F32).unwrap(), SampleType::U16).unwrap().same_pixels(&u));
            let narrow = bytes(&depth(&u, SampleType::U8).unwrap())[0];
            prop_assert_eq!(narrow as f64, (w as f64 / 257.0).round());
        }
    }
}
