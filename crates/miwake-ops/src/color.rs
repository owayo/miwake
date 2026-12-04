//! 画素の形式の変換。グレー化、チャネルの並び、アルファの乗算、サンプルの型、
//! チャネルの分解と合成。

use miwake_core::{Error, Image, ImageBuf, Layout, PixelFormat, Result, SampleType};

use crate::pixel::{self, IntSample, Sample};

/// グレー化の重み。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum GrayWeights {
    /// ITU-R BT.601 (0.299, 0.587, 0.114)。
    #[default]
    Bt601,
    /// ITU-R BT.709 (0.2126, 0.7152, 0.0722)。
    Bt709,
    /// R、G、B の平均。
    Average,
}

impl GrayWeights {
    /// 名前から作る。大文字と小文字は区別しない。
    ///
    /// `bt601` (`601`、`rec601`)、`bt709` (`709`、`rec709`)、`average` (`avg`、`mean`)。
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
trait Luma: Sample {
    /// R、G、B から輝度を計算する。
    fn luma(r: Self, g: Self, b: Self, weights: GrayWeights) -> Self;
}

/// 整数の輝度。BT.601 と BT.709 は 14 ビットの固定小数で、0.5 を足して切り捨てる。
/// BT.601 の係数 (4899, 9617, 1868) は OpenCV の 14 ビットのもの。平均は `(R + G + B + 1) / 3`。
#[inline]
fn luma_int(r: u32, g: u32, b: u32, weights: GrayWeights) -> u32 {
    match weights {
        GrayWeights::Bt601 => (r * 4899 + g * 9617 + b * 1868 + 8192) >> 14,
        GrayWeights::Bt709 => (r * 3483 + g * 11718 + b * 1183 + 8192) >> 14,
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
/// そのまま (複製で) 返す。BGR の並びも R、G、B を正しく拾う。`u8` と `u16` は 14 ビットの
/// 固定小数で計算する。OpenCV 4.x の `cvtColor(RGB2GRAY)` は `u8` を 15 ビットの係数で計算する
/// ので、1 だけ違う画素がある (`(R, G, B) = (0, 0, 250)` はこちらが 29、OpenCV は 28)。`f32` は
/// `f64` で重みを掛けて `f32` に戻す (範囲外の値もそのまま)。乗算済みの画像は、乗算済みの
/// まま計算する (重みの和は 1 なので、乗算済みの輝度になる)。
///
/// カラーの ICC プロファイルはグレーの画像には使えないので、引き継がない (色空間の印は残す)。
pub fn gray(img: &Image, weights: GrayWeights) -> Result<Image> {
    let layout = img.layout();
    let Some(rgb) = layout.rgb_indices() else {
        return Ok(img.clone());
    };
    let out_layout = if layout.has_alpha() {
        Layout::GrayA
    } else {
        Layout::Gray
    };
    let mut buf = ImageBuf::new(
        img.width(),
        img.height(),
        img.format().with_layout(out_layout),
    )?;
    let alpha = layout.alpha_index();
    match img.sample_type() {
        SampleType::U8 => gray_rows::<u8>(img, &mut buf, rgb, alpha, weights),
        SampleType::U16 => gray_rows::<u16>(img, &mut buf, rgb, alpha, weights),
        SampleType::F32 => gray_rows::<f32>(img, &mut buf, rgb, alpha, weights),
    }
    Ok(buf.into_image())
}

fn gray_rows<T: Luma>(
    img: &Image,
    buf: &mut ImageBuf,
    rgb: [usize; 3],
    alpha: Option<usize>,
    weights: GrayWeights,
) {
    let n = img.channels();
    let on = if alpha.is_some() { 2 } else { 1 };
    pixel::map_rows::<T, T, _>(img, buf, |s, d| {
        for (p, o) in s.chunks_exact(n).zip(d.chunks_exact_mut(on)) {
            o[0] = T::luma(p[rgb[0]], p[rgb[1]], p[rgb[2]], weights);
            if let Some(a) = alpha {
                o[1] = p[a];
            }
        }
    });
}

/// 出力のチャネルの値の出どころ。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    /// 入力のこの番号のチャネル。
    Channel(usize),
    /// 最大値 (不透明のアルファ)。
    Opaque,
    /// 入力の R、G、B (この番号) から BT.601 の輝度。
    Luma([usize; 3]),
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
        (None, Some(src)) => plan[0] = Source::Luma(src),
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
    let mut format = img.format().with_layout(layout);
    format.premultiplied = format.premultiplied && from.has_alpha() && layout.has_alpha();
    let mut buf = ImageBuf::new(img.width(), img.height(), format)?;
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

fn convert_layout<T: Luma>(img: &Image, buf: &mut ImageBuf, plan: &[Source]) {
    let n = img.channels();
    let on = plan.len();
    let opaque = T::from_unit(1.0);
    pixel::map_rows::<T, T, _>(img, buf, |s, d| {
        for (p, o) in s.chunks_exact(n).zip(d.chunks_exact_mut(on)) {
            for (v, src) in o.iter_mut().zip(plan) {
                *v = match *src {
                    Source::Channel(c) => p[c],
                    Source::Opaque => opaque,
                    Source::Luma([r, g, b]) => T::luma(p[r], p[g], p[b], GrayWeights::Bt601),
                };
            }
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
    let mut buf = ImageBuf::new(img.width(), img.height(), format)?;
    let n = img.channels();
    match img.sample_type() {
        SampleType::U8 => premultiply_rows::<u8>(img, &mut buf, n, alpha),
        SampleType::U16 => premultiply_rows::<u16>(img, &mut buf, n, alpha),
        SampleType::F32 => pixel::map_rows::<f32, f32, _>(img, &mut buf, |s, d| {
            for (p, o) in s.chunks_exact(n).zip(d.chunks_exact_mut(n)) {
                let a = p[alpha];
                for c in 0..n {
                    o[c] = if c == alpha { a } else { p[c] * a };
                }
            }
        }),
    }
    Ok(buf.into_image().inherit_metadata(img))
}

fn premultiply_rows<T: IntSample>(img: &Image, buf: &mut ImageBuf, n: usize, alpha: usize) {
    pixel::map_rows::<T, T, _>(img, buf, |s, d| {
        for (p, o) in s.chunks_exact(n).zip(d.chunks_exact_mut(n)) {
            let a = p[alpha].get();
            for c in 0..n {
                o[c] = if c == alpha {
                    p[c]
                } else {
                    T::from_u32(pixel::premultiply_int(p[c].get(), a, T::MAX))
                };
            }
        }
    });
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
    let mut buf = ImageBuf::new(img.width(), img.height(), format)?;
    let n = img.channels();
    match img.sample_type() {
        SampleType::U8 => unpremultiply_rows::<u8>(img, &mut buf, n, alpha),
        SampleType::U16 => unpremultiply_rows::<u16>(img, &mut buf, n, alpha),
        SampleType::F32 => pixel::map_rows::<f32, f32, _>(img, &mut buf, |s, d| {
            for (p, o) in s.chunks_exact(n).zip(d.chunks_exact_mut(n)) {
                let a = p[alpha];
                for c in 0..n {
                    o[c] = if c == alpha {
                        a
                    } else if a > 0.0 {
                        p[c] / a
                    } else {
                        0.0
                    };
                }
            }
        }),
    }
    Ok(buf.into_image().inherit_metadata(img))
}

fn unpremultiply_rows<T: IntSample>(img: &Image, buf: &mut ImageBuf, n: usize, alpha: usize) {
    pixel::map_rows::<T, T, _>(img, buf, |s, d| {
        for (p, o) in s.chunks_exact(n).zip(d.chunks_exact_mut(n)) {
            let a = p[alpha].get();
            for c in 0..n {
                o[c] = if c == alpha {
                    p[c]
                } else {
                    T::from_u32(pixel::unpremultiply_int(p[c].get(), a, T::MAX))
                };
            }
        }
    });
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
    let mut buf = ImageBuf::new(img.width(), img.height(), img.format().with_sample(sample))?;
    match (from, sample) {
        (SampleType::U8, SampleType::U16) => {
            convert_samples::<u8, u16>(img, &mut buf, |v| v as u16 * 257)
        }
        (SampleType::U16, SampleType::U8) => {
            convert_samples::<u16, u8>(img, &mut buf, |v| ((v as u32 + 128) / 257) as u8)
        }
        (SampleType::U8, SampleType::F32) => {
            convert_samples::<u8, f32>(img, &mut buf, |v| v as f32 / 255.0)
        }
        (SampleType::U16, SampleType::F32) => {
            convert_samples::<u16, f32>(img, &mut buf, |v| v as f32 / 65535.0)
        }
        (SampleType::F32, SampleType::U8) => {
            convert_samples::<f32, u8>(img, &mut buf, |v| u8::from_unit(v as f64))
        }
        (SampleType::F32, SampleType::U16) => {
            convert_samples::<f32, u16>(img, &mut buf, |v| u16::from_unit(v as f64))
        }
        // 同じ型は上で返している
        _ => return Ok(img.clone()),
    }
    Ok(buf.into_image().inherit_metadata(img))
}

fn convert_samples<S: bytemuck::Pod, D: bytemuck::Pod>(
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
    let mut buf = ImageBuf::new(img.width(), img.height(), plane_format(img))?;
    extract(img, index, &mut buf);
    Ok(buf.into_image())
}

/// すべてのチャネルを、メモリ上の順に `Gray` の画像として取り出す。
///
/// # Panics
///
/// 画素数の上限 (`miwake_core::limits::set_max_pixels`) を、入力の画素数より小さく下げた
/// あとに呼んだとき (出力を確保できない)。
pub fn split(img: &Image) -> Vec<Image> {
    if img.layout() == Layout::Gray {
        return vec![img.clone()];
    }
    (0..img.channels())
        .map(|index| {
            let mut buf = pixel::alloc_infallible(img.width(), img.height(), plane_format(img));
            extract(img, index, &mut buf);
            buf.into_image()
        })
        .collect()
}

/// 取り出した 1 チャネルの画像の形式。
fn plane_format(img: &Image) -> PixelFormat {
    let mut format = PixelFormat::new(img.sample_type(), Layout::Gray);
    format.color_space = img.format().color_space;
    format
}

fn extract(img: &Image, index: usize, buf: &mut ImageBuf) {
    fn go<T: bytemuck::Pod + Send + Sync>(img: &Image, index: usize, buf: &mut ImageBuf) {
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
    let mut buf = ImageBuf::new(first.width(), first.height(), format)?;
    fn go<T: bytemuck::Pod + Send + Sync>(planes: &[Image], buf: &mut ImageBuf) {
        let n = planes.len();
        let stride = buf.stride();
        pixel::for_each_band_auto(buf, |y0, band| {
            for (i, out) in band.chunks_exact_mut(stride).enumerate() {
                let out: &mut [T] = pixel::cast_mut(out);
                for (c, plane) in planes.iter().enumerate() {
                    let src: &[T] = pixel::cast(plane.row(y0 + i as u32));
                    for (o, &v) in out.chunks_exact_mut(n).zip(src) {
                        o[c] = v;
                    }
                }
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use proptest::prelude::*;

    use super::*;
    use crate::testutil::{self, bytes, noise_u8, values_f32, values_u16};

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
            // 最後の画素は 250 × 0.114 = 28.5 で、切り上げて 29 (OpenCV 4.x の 15 ビットの係数では 28)
            assert_eq!(bytes(&g), [76, 150, 29, 130, 255, 29]);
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
                    GrayWeights::Bt601 => (r * 4899 + gg * 9617 + b * 1868 + 8192) >> 14,
                    GrayWeights::Bt709 => (r * 3483 + gg * 11718 + b * 1183 + 8192) >> 14,
                    GrayWeights::Average => (r + gg + b + 1) / 3,
                };
                assert_eq!(g, &[want as u8, p[3]]);
            }
        }
    }

    #[test]
    fn gray_u16_f32_and_gray_input() {
        let img = testutil::from_fn_u16(3, 1, Layout::Bgr, |x, _, c| {
            if c == 2 - x as usize { 65535 } else { 0 }
        });
        // BGR で x=0 は R、x=1 は G、x=2 は B
        assert_eq!(
            values_u16(&gray(&img, GrayWeights::Bt601).unwrap()),
            [19596, 38467, 7472]
        );
        let f = testutil::from_fn_f32(1, 1, Layout::Rgb, |_, _, c| [1.0, 0.5, 0.0][c]);
        let g = values_f32(&gray(&f, GrayWeights::Bt601).unwrap());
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
        let u = testutil::from_fn_u16(1, 1, Layout::Gray, |_, _, _| 5);
        assert_eq!(
            values_u16(&to_layout(&u, Layout::Rgba).unwrap()),
            [5, 5, 5, 65535]
        );
        let f = testutil::from_fn_f32(1, 1, Layout::Rgb, |_, _, c| c as f32);
        assert_eq!(
            values_f32(&to_layout(&f, Layout::Bgra).unwrap()),
            [2.0, 1.0, 0.0, 1.0]
        );
        // 乗算済みの印は、アルファが残るときだけ残す
        let pm = noise_u8(2, 2, Layout::Rgba, 3).with_premultiplied(true);
        assert!(to_layout(&pm, Layout::Bgra).unwrap().format().premultiplied);
        assert!(!to_layout(&pm, Layout::Rgb).unwrap().format().premultiplied);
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
        let u16img = testutil::from_fn_u16(1, 1, Layout::GrayA, |_, _, c| [65535, 32768][c]);
        assert_eq!(values_u16(&premultiply(&u16img).unwrap()), [32768, 32768]);
        let f = testutil::from_fn_f32(2, 1, Layout::GrayA, |x, _, c| {
            [[0.5, 0.5], [0.3, 0.0]][x as usize][c]
        });
        let pf = premultiply(&f).unwrap();
        assert_eq!(values_f32(&pf), [0.25, 0.5, 0.0, 0.0]);
        assert_eq!(
            values_f32(&unpremultiply(&pf).unwrap()),
            [0.5, 0.5, 0.0, 0.0]
        );
    }

    #[test]
    fn depth_conversions() {
        let img = Image::from_fn_u8(256, 1, Layout::Gray, |x, _, _| x as u8).unwrap();
        let wide = depth(&img, SampleType::U16).unwrap();
        assert_eq!(values_u16(&wide)[255], 65535);
        assert_eq!(values_u16(&wide)[1], 257);
        assert!(depth(&wide, SampleType::U8).unwrap().same_pixels(&img));
        let f = depth(&img, SampleType::F32).unwrap();
        assert_eq!(values_f32(&f)[51], 0.2);
        assert!(depth(&f, SampleType::U8).unwrap().same_pixels(&img));
        let u = testutil::from_fn_u16(4, 1, Layout::Gray, |x, _, _| {
            [128, 129, 385, 386][x as usize]
        });
        assert_eq!(bytes(&depth(&u, SampleType::U8).unwrap()), [0, 1, 1, 2]);
        let f = testutil::from_fn_f32(5, 1, Layout::Gray, |x, _, _| {
            [0.5, -1.0, 2.0, f32::NAN, 0.6 / 255.0][x as usize]
        });
        assert_eq!(
            bytes(&depth(&f, SampleType::U8).unwrap()),
            [128, 0, 255, 0, 1]
        );
        assert_eq!(values_u16(&depth(&f, SampleType::U16).unwrap())[0], 32768);
        let fu = depth(
            &testutil::from_fn_u16(1, 1, Layout::Gray, |_, _, _| 65535),
            SampleType::F32,
        )
        .unwrap();
        assert_eq!(values_f32(&fu), [1.0]);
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
        let f = testutil::from_fn_f32(2, 2, Layout::Rgba, |x, y, c| {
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
            let u = testutil::from_fn_u16(1, 1, Layout::Gray, |_, _, _| w);
            prop_assert!(depth(&depth(&u, SampleType::F32).unwrap(), SampleType::U16).unwrap().same_pixels(&u));
            let narrow = bytes(&depth(&u, SampleType::U8).unwrap())[0];
            prop_assert_eq!(narrow as f64, (w as f64 / 257.0).round());
        }
    }
}
