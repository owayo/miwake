//! 幾何の操作。余白 ([`pad`])、切り詰め ([`trim`])、反転、90 度単位の回転、縦の連結。
//!
//! 余白、切り詰め、反転、90 度単位の回転はサンプルの型と並びを保ち、ICC プロファイルと
//! 色空間の印を引き継ぐ。[`vertical_join`] は入力を 8 bit RGB にそろえる。

use miwake_core::{
    ColorSpace, Error, Image, ImageBuf, Layout, PixelFormat, Rect, Result, SampleType,
};
use rayon::prelude::*;

use crate::pixel::{self, SampleMath};

/// 画像を左にそろえて縦に連結する。出力は 8 bit RGB で、幅が足りない行の右側は黒になる。
pub fn vertical_join(images: &[Image]) -> Result<Image> {
    let first = images
        .first()
        .ok_or_else(|| Error::invalid("vertical_join needs at least one image"))?;
    let width = images.iter().map(Image::width).max().unwrap_or(0);
    let height = images
        .iter()
        .try_fold(0u32, |h, img| h.checked_add(img.height()))
        .ok_or_else(|| Error::LimitExceeded("combined height exceeds u32".into()))?;
    let mut out = ImageBuf::new(width, height, PixelFormat::new(SampleType::U8, Layout::Rgb))?;
    let mut y0 = 0;
    for img in images {
        let straight = crate::color::unpremultiply(img)?;
        let bytes = crate::color::depth(&straight, SampleType::U8)?;
        let rgb = crate::color::to_layout(&bytes, Layout::Rgb)?;
        for y in 0..rgb.height() {
            out.row_mut(y0 + y)[..rgb.row_bytes()].copy_from_slice(rgb.row(y));
        }
        y0 += rgb.height();
    }
    // 異なるプロファイルを持つ画素を一つのプロファイルで表すことはできない。
    let out = out.into_image();
    if images.iter().all(|im| {
        im.format().color_space == first.format().color_space
            && im.icc_profile() == first.icc_profile()
    }) {
        if images.iter().any(|img| img.layout().is_gray()) {
            Ok(out.with_color_space(first.format().color_space))
        } else {
            Ok(out.inherit_metadata(first))
        }
    } else {
        Ok(out.with_color_space(ColorSpace::Unknown))
    }
}

/// [`pad`] の余白の埋め方。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum PadMode {
    /// 指定した色 (`fill`) で埋める。
    #[default]
    Constant,
    /// 端の画素を延ばす (OpenCV の `BORDER_REPLICATE`、numpy の `edge`)。
    Edge,
    /// 端の画素を軸に折り返す。端の画素は繰り返さない
    /// (OpenCV の `BORDER_REFLECT_101`、numpy の `reflect`)。
    ///
    /// 画像より大きい余白も周期的に折り返す。幅 (高さ) が 1 なら [`PadMode::Edge`] と同じ。
    Reflect,
}

impl PadMode {
    /// 名前から作る。大文字と小文字は区別しない。
    ///
    /// `constant`、`edge` (`replicate`)、`reflect` (`reflect101`、`reflect_101`)。
    pub fn parse(name: &str) -> Result<PadMode> {
        match name.trim().to_ascii_lowercase().as_str() {
            "constant" => Ok(PadMode::Constant),
            "edge" | "replicate" => Ok(PadMode::Edge),
            "reflect" | "reflect101" | "reflect_101" => Ok(PadMode::Reflect),
            other => Err(Error::invalid(format!(
                "unknown pad mode {other:?} (expected constant, edge or reflect)"
            ))),
        }
    }
}

/// 余白を足す。
///
/// 左右上下にそれぞれ `left`、`right`、`top`、`bottom` 画素を足した画像を返す。
/// `fill` は [`PadMode::Constant`] のときの色で、0〜1 に正規化した値で渡す。長さ 1 なら
/// 色のチャネルすべてに同じ値を置き、アルファは 1 (不透明) にする。長さがチャネル数なら
/// そのまま (メモリ上の順、BGR なら B、G、R の順) 使う。それ以外の長さと、有限でない値は
/// エラー。整数の画像では丸めて収め、`f32` の画像では範囲外の値もそのまま書く。
/// [`PadMode::Edge`] と [`PadMode::Reflect`] では `fill` を見ない (空でよい)。
///
/// 余白が無ければ入力をそのまま (複製で) 返す。
pub fn pad(
    img: &Image,
    left: u32,
    top: u32,
    right: u32,
    bottom: u32,
    mode: PadMode,
    fill: &[f64],
) -> Result<Image> {
    let fill_px = if mode == PadMode::Constant {
        let values = pixel::expand_color(fill, img.layout(), "fill")?;
        pixel::encode_pixel(&values, img.sample_type())
    } else {
        Vec::new()
    };
    let (w, h) = (img.width(), img.height());
    let too_large = || {
        Error::LimitExceeded(format!(
            "padding a {w}x{h} image by {left},{top},{right},{bottom} is too large"
        ))
    };
    let out_w = w
        .checked_add(left)
        .and_then(|v| v.checked_add(right))
        .ok_or_else(too_large)?;
    let out_h = h
        .checked_add(top)
        .and_then(|v| v.checked_add(bottom))
        .ok_or_else(too_large)?;
    if out_w == w && out_h == h {
        return Ok(img.clone());
    }
    let mut buf = ImageBuf::new(out_w, out_h, img.format())?;
    let bpp = img.bytes_per_pixel();
    let row_bytes = img.row_bytes();
    let left_map: Vec<Option<u32>> = (0..left as i64)
        .map(|i| source_index(i - left as i64, w, mode))
        .collect();
    let right_map: Vec<Option<u32>> = (0..right as i64)
        .map(|i| source_index(w as i64 + i, w, mode))
        .collect();
    let fill_row = fill_px.repeat(if mode == PadMode::Constant {
        out_w as usize
    } else {
        0
    });
    pixel::for_each_row(&mut buf, |y, out| {
        let Some(sy) = source_index(y as i64 - top as i64, h, mode) else {
            out.copy_from_slice(&fill_row);
            return;
        };
        let src = img.row(sy);
        let (l, rest) = out.split_at_mut(left as usize * bpp);
        let (mid, r) = rest.split_at_mut(row_bytes);
        mid.copy_from_slice(src);
        fill_side(l, &left_map, src, &fill_px, bpp);
        fill_side(r, &right_map, src, &fill_px, bpp);
    });
    Ok(buf.into_image().inherit_metadata(img))
}

/// 余白の位置 `i` (画像の座標。負や `len` 以上もある) に写す入力の位置。
/// [`PadMode::Constant`] で画像の外なら `None`。
fn source_index(i: i64, len: u32, mode: PadMode) -> Option<u32> {
    let n = len as i64;
    if (0..n).contains(&i) {
        return Some(i as u32);
    }
    match mode {
        PadMode::Constant => None,
        PadMode::Edge => Some(i.clamp(0, n - 1) as u32),
        PadMode::Reflect => {
            if n == 1 {
                return Some(0);
            }
            // 周期 2(n-1) で折り返す。端の画素は繰り返さない
            let period = 2 * (n - 1);
            let m = i.rem_euclid(period);
            Some(if m < n { m } else { period - m } as u32)
        }
    }
}

/// 余白の列を、入力の行 `src` の画素か `fill` で埋める。
fn fill_side(out: &mut [u8], map: &[Option<u32>], src: &[u8], fill: &[u8], bpp: usize) {
    for (o, m) in out.chunks_exact_mut(bpp).zip(map) {
        match m {
            Some(x) => o.copy_from_slice(&src[*x as usize * bpp..][..bpp]),
            None => o.copy_from_slice(fill),
        }
    }
}

/// 背景と同じ色の縁を切り落とす。
///
/// 背景の色 `background` (0〜1 に正規化した値。規則は [`pad`] の `fill` と同じ。`None` なら
/// 左上の画素) との差が、すべてのチャネルで `fuzz` (正規化した値) 以下の画素を背景とみなし、
/// 背景でない画素を囲む最小の矩形で切り出す。アルファのある並びでは、アルファも比べる。
/// 比較には 1e-9 (正規化した値) の余裕を持たせ、`fuzz = 2/255` でちょうど 2 段の差が
/// 背景に入るようにする。戻り値は、切り出したビュー (元のバッファを共有する) と、入力の
/// 座標での矩形。すべてが背景なら `(0, 0, 1, 1)` を切り出す。
///
/// `f32` の画像は生の値で比べる。NaN の画素は背景とみなさない。`fuzz` が負か有限でなければ
/// エラー。
pub fn trim(img: &Image, fuzz: f64, background: Option<&[f64]>) -> Result<(Image, Rect)> {
    if !(fuzz.is_finite() && fuzz >= 0.0) {
        return Err(Error::invalid(format!(
            "fuzz must be a finite non-negative number (got {fuzz})"
        )));
    }
    let background = match background {
        Some(values) => pixel::expand_color(values, img.layout(), "background")?,
        None => {
            let bpp = img.bytes_per_pixel();
            pixel::decode_pixel(&img.row(0)[..bpp], img.sample_type())
        }
    };
    let found = match img.sample_type() {
        SampleType::U8 => content_box_u8(img, &background, fuzz),
        // 1 チャネルのサンプル数 (画素数) が階調数に満たないときは直接比べる。
        SampleType::U16 if img.pixel_count() < 65_536 => {
            content_box_direct::<u16>(img, &background, fuzz)
        }
        SampleType::U16 => content_box_u16(img, &background, fuzz),
        SampleType::F32 => content_box_direct::<f32>(img, &background, fuzz),
    };
    let rect = found.unwrap_or(Rect::new(0, 0, 1, 1));
    Ok((img.crop(rect)?, rect))
}

/// [`trim`] の比較に持たせる余裕 (正規化した値)。
///
/// `fuzz = 2/255` のような指定で、ちょうど 2 段の差が丸めの誤差で外れないようにする。
/// `u16` の 1 段 (約 1.5e-5) よりずっと小さい。
const FUZZ_EPSILON: f64 = 1e-9;

/// `u8` の画像で、背景でない画素を囲む矩形を探す。
fn content_box_u8(img: &Image, background: &[f64], fuzz: f64) -> Option<Rect> {
    let n = img.channels();
    // チャネルごとに、各値が背景の範囲に入るかどうかの表を作る
    let tables: Vec<Vec<bool>> = background
        .iter()
        .map(|&bg| {
            (0..=u8::MAX)
                .map(|v| (v.unit() - bg).abs() <= fuzz + FUZZ_EPSILON)
                .collect()
        })
        .collect();
    content_box(img, |y| {
        let row = img.row(y);
        let is_background = |p: &[u8]| p.iter().zip(&tables).all(|(&v, t)| t[v as usize]);
        row_extent(row, n, is_background)
    })
}

/// 大きい `u16` 画像では、背景に含まれる値の範囲をチャネルごとに一度だけ求める。
fn content_box_u16(img: &Image, background: &[f64], fuzz: f64) -> Option<Rect> {
    let ranges: Vec<_> = background
        .iter()
        .map(|&bg| background_range(bg, fuzz))
        .collect();
    content_box(img, |y| {
        row_extent(img.row_u16(y), img.channels(), |p| {
            p.iter()
                .zip(&ranges)
                .all(|(&v, r)| r.contains(&u32::from(v)))
        })
    })
}

/// 差は画素値に対して単調。直接比較と同じ式を二分探索し、境界での丸めもそろえる。
fn background_range(bg: f64, fuzz: f64) -> std::ops::Range<u32> {
    let limit = fuzz + FUZZ_EPSILON;
    let boundary = |lower: bool| {
        let (mut lo, mut hi) = (0, 65_536);
        while lo < hi {
            let mid = (lo + hi) / 2;
            let diff = (mid as u16).unit() - bg;
            let before = if lower { diff < -limit } else { diff <= limit };
            if before {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    };
    boundary(true)..boundary(false)
}

/// 小さい `u16` の画像と `f32` の画像では、各サンプルを直接背景と比べる。
fn content_box_direct<T: SampleMath>(img: &Image, background: &[f64], fuzz: f64) -> Option<Rect> {
    let n = img.channels();
    content_box(img, |y| {
        let row: &[T] = pixel::cast(img.row(y));
        let is_background = |p: &[T]| {
            p.iter()
                .zip(background)
                .all(|(&v, &bg)| (v.unit() - bg).abs() <= fuzz + FUZZ_EPSILON)
        };
        row_extent(row, n, is_background)
    })
}

/// 1 行の中で、背景でない最初と最後の画素の位置。
fn row_extent<T>(row: &[T], n: usize, is_background: impl Fn(&[T]) -> bool) -> Option<(u32, u32)> {
    let mut pixels = row.chunks_exact(n);
    let first = pixels.position(|p| !is_background(p))?;
    let last = row
        .chunks_exact(n)
        .rposition(|p| !is_background(p))
        .unwrap_or(first);
    Some((first as u32, last as u32))
}

/// 行ごとの範囲 `extent(y)` をまとめて、背景でない画素を囲む矩形にする。
fn content_box(img: &Image, extent: impl Fn(u32) -> Option<(u32, u32)> + Sync) -> Option<Rect> {
    type Bounds = Option<(u32, u32, u32, u32)>;
    let merge = |a: Bounds, b: Bounds| -> Bounds {
        match (a, b) {
            (Some(a), Some(b)) => Some((a.0.min(b.0), a.1.max(b.1), a.2.min(b.2), a.3.max(b.3))),
            (a, None) => a,
            (None, b) => b,
        }
    };
    let per_row = |y: u32| extent(y).map(|(x0, x1)| (x0, x1, y, y));
    let h = img.height();
    let bounds = if pixel::is_large(img.pixel_count()) {
        miwake_core::parallel::install(|| {
            (0..h).into_par_iter().map(per_row).reduce(|| None, merge)
        })
    } else {
        (0..h).map(per_row).fold(None, merge)
    };
    bounds.map(|(x0, x1, y0, y1)| Rect::new(x0, y0, x1 - x0 + 1, y1 - y0 + 1))
}

/// 上下を反転する。
pub fn flip_vertical(img: &Image) -> Image {
    let h = img.height();
    let mut buf = ImageBuf::new_like(img);
    pixel::for_each_row(&mut buf, |y, out| out.copy_from_slice(img.row(h - 1 - y)));
    buf.into_image().inherit_metadata(img)
}

/// 左右を反転する。
pub fn flip_horizontal(img: &Image) -> Image {
    let bpp = img.bytes_per_pixel();
    let mut buf = ImageBuf::new_like(img);
    pixel::for_each_row(&mut buf, |y, out| reverse_pixels(img.row(y), out, bpp));
    buf.into_image().inherit_metadata(img)
}

/// 時計回りに `turns` × 90 度回す。負なら反時計回り (4 で割った余りで決まる)。
///
/// 0 回 (4 の倍数) なら入力をそのまま (複製で) 返す。
pub fn rotate90(img: &Image, turns: i32) -> Image {
    match turns.rem_euclid(4) {
        0 => img.clone(),
        1 => rotate_quarter(img, true),
        2 => rotate_half(img),
        _ => rotate_quarter(img, false),
    }
}

/// 180 度回す (上下と左右の反転)。
fn rotate_half(img: &Image) -> Image {
    let h = img.height();
    let bpp = img.bytes_per_pixel();
    let mut buf = ImageBuf::new_like(img);
    pixel::for_each_row(&mut buf, |y, out| {
        reverse_pixels(img.row(h - 1 - y), out, bpp)
    });
    buf.into_image().inherit_metadata(img)
}

/// 画素の順を逆にして写す。
fn reverse_pixels(src: &[u8], out: &mut [u8], bpp: usize) {
    fn go<const N: usize>(src: &[u8], out: &mut [u8]) {
        let (src, _) = src.as_chunks::<N>();
        for (o, s) in out.as_chunks_mut::<N>().0.iter_mut().zip(src.iter().rev()) {
            *o = *s;
        }
    }
    pixel::by_pixel_bytes!(bpp, N => go::<N>(src, out))
}

/// 90 度回す。`clockwise` なら時計回り、そうでなければ反時計回り。
fn rotate_quarter(img: &Image, clockwise: bool) -> Image {
    let (w, h) = (img.width(), img.height());
    let mut buf = ImageBuf::new_like_transposed(img);
    let geometry = Quarter {
        clockwise,
        src_width: w as usize,
        src_height: h as usize,
        out_stride: buf.stride(),
    };
    let (raw, offset, stride) = img.raw();
    let parallel = pixel::is_large(img.pixel_count());
    pixel::for_each_band(&mut buf, 64, parallel, |y0, band| {
        let src = Source {
            raw,
            offset,
            stride,
        };
        let y0 = y0 as usize;
        pixel::by_pixel_bytes!(img.bytes_per_pixel(), N => geometry.band::<N>(&src, y0, band))
    });
    buf.into_image().inherit_metadata(img)
}

/// 入力の画像の下にあるバッファ。
struct Source<'a> {
    raw: &'a [u8],
    offset: usize,
    stride: usize,
}

/// 90 度の回転の向きと大きさ。
struct Quarter {
    clockwise: bool,
    src_width: usize,
    src_height: usize,
    out_stride: usize,
}

impl Quarter {
    /// 出力の `y0` 行目からの束を埋める。
    ///
    /// 出力の 1 行は入力の 1 列にあたる。キャッシュに収まるよう、出力の列を 64 ずつの塊に
    /// して、入力の同じ行の近くを続けて読む。
    fn band<const N: usize>(&self, src: &Source<'_>, y0: usize, band: &mut [u8]) {
        const BLOCK: usize = 64;
        let rows = band.len() / self.out_stride;
        let h = self.src_height;
        for xb in (0..h).step_by(BLOCK) {
            let xe = (xb + BLOCK).min(h);
            for i in 0..rows {
                let yo = y0 + i;
                // 時計回り: out[yo][xo] = in[h-1-xo][yo]、反時計回り: out[yo][xo] = in[xo][w-1-yo]
                let sx = if self.clockwise {
                    yo
                } else {
                    self.src_width - 1 - yo
                };
                let out = &mut band[i * self.out_stride..][..self.out_stride];
                let col = src.offset + sx * N;
                if self.clockwise {
                    for xo in xb..xe {
                        let s = col + (h - 1 - xo) * src.stride;
                        out[xo * N..xo * N + N].copy_from_slice(&src.raw[s..s + N]);
                    }
                } else {
                    for xo in xb..xe {
                        let s = col + xo * src.stride;
                        out[xo * N..xo * N + N].copy_from_slice(&src.raw[s..s + N]);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use miwake_core::{Layout, PixelFormat};
    use proptest::prelude::*;

    use super::*;
    use crate::testutil::{self, bytes, gray_u8, noise_u8};

    #[test]
    fn pad_modes_small() {
        let img = gray_u8(3, 1, &[1, 2, 3]);
        let c = pad(&img, 2, 0, 2, 0, PadMode::Constant, &[9.0 / 255.0]).unwrap();
        assert_eq!(bytes(&c), [9, 9, 1, 2, 3, 9, 9]);
        let e = pad(&img, 2, 0, 2, 0, PadMode::Edge, &[]).unwrap();
        assert_eq!(bytes(&e), [1, 1, 1, 2, 3, 3, 3]);
        let r = pad(&img, 2, 0, 2, 0, PadMode::Reflect, &[]).unwrap();
        assert_eq!(bytes(&r), [3, 2, 1, 2, 3, 2, 1]);
        // 画像より大きい余白も周期的に折り返す (numpy の reflect と同じ)
        let big = pad(&img, 5, 0, 5, 0, PadMode::Reflect, &[]).unwrap();
        assert_eq!(bytes(&big), [2, 1, 2, 3, 2, 1, 2, 3, 2, 1, 2, 3, 2]);
        // 幅 1 の折り返しは端の延長と同じ
        let one = gray_u8(1, 1, &[7]);
        let r1 = pad(&one, 2, 1, 2, 1, PadMode::Reflect, &[]).unwrap();
        assert_eq!(bytes(&r1), [7; 15]);
    }

    #[test]
    fn pad_2d_and_fill_rules() {
        let img = Image::from_fn_u8(2, 2, Layout::Rgba, |x, y, c| {
            (10 * (y * 2 + x) + c as u32) as u8
        })
        .unwrap();
        let p = pad(&img, 1, 1, 0, 0, PadMode::Constant, &[1.0]).unwrap();
        assert_eq!((p.width(), p.height()), (3, 3));
        // 長さ 1 の fill はアルファを 1 にする
        assert_eq!(&p.row(0)[..4], &[255, 255, 255, 255]);
        assert_eq!(&p.row(1)[4..12], img.row(0));
        let p = pad(&img, 0, 0, 1, 0, PadMode::Constant, &[0.0, 0.2, 0.4, 0.6]).unwrap();
        assert_eq!(&p.row(1)[8..12], &[0, 51, 102, 153]);
        assert!(pad(&img, 1, 0, 0, 0, PadMode::Constant, &[0.0, 0.0]).is_err());
        assert!(pad(&img, 1, 0, 0, 0, PadMode::Constant, &[]).is_err());
        assert!(pad(&img, 1, 0, 0, 0, PadMode::Edge, &[]).is_ok());
        let edge = pad(&img, 1, 2, 1, 2, PadMode::Edge, &[]).unwrap();
        assert_eq!(&edge.row(0)[..4], &img.row(0)[..4]);
        assert_eq!(&edge.row(5)[12..16], &img.row(1)[4..8]);
        // 余白が無ければそのまま
        assert!(
            pad(&img, 0, 0, 0, 0, PadMode::Constant, &[0.0])
                .unwrap()
                .same_pixels(&img)
        );
        assert!(pad(&img, u32::MAX, 0, 0, 0, PadMode::Edge, &[]).is_err());
    }

    #[test]
    fn pad_matches_reference_on_views() {
        let img = noise_u8(7, 5, Layout::Bgr, 1);
        let view = testutil::strided(&img);
        for mode in [PadMode::Constant, PadMode::Edge, PadMode::Reflect] {
            let a = pad(&img, 4, 9, 11, 3, mode, &[0.25]).unwrap();
            let b = pad(&view, 4, 9, 11, 3, mode, &[0.25]).unwrap();
            assert!(a.same_pixels(&b));
            // 素朴な実装と比べる
            for y in 0..a.height() {
                for x in 0..a.width() {
                    let sx = source_index(x as i64 - 4, 7, mode);
                    let sy = source_index(y as i64 - 9, 5, mode);
                    let got = &a.row(y)[x as usize * 3..][..3];
                    match (sx, sy) {
                        (Some(sx), Some(sy)) => {
                            assert_eq!(got, &img.row(sy)[sx as usize * 3..][..3])
                        }
                        _ => assert_eq!(got, &[64, 64, 64]),
                    }
                }
            }
        }
    }

    /// 余白の位置 `i` (画像の座標) に写す入力の位置を、式を使わずに端から 1 歩ずつ歩いて求める。
    fn walk(i: i64, len: u32, mode: PadMode) -> Option<u32> {
        let n = len as i64;
        if (0..n).contains(&i) {
            return Some(i as u32);
        }
        match mode {
            PadMode::Constant => None,
            PadMode::Edge => Some(if i < 0 { 0 } else { len - 1 }),
            PadMode::Reflect => {
                // 近い方の端から外へ出た歩数だけ、端で向きを変えながら中を歩く
                let (mut pos, mut dir, steps) = if i < 0 {
                    (0, 1, -i)
                } else {
                    (n - 1, -1, i - (n - 1))
                };
                for _ in 0..steps {
                    if !(0..n).contains(&(pos + dir)) {
                        dir = -dir;
                    }
                    if (0..n).contains(&(pos + dir)) {
                        pos += dir;
                    }
                }
                Some(pos as u32)
            }
        }
    }

    /// `fill = [0.25]` を書いた 1 画素 (色は 4 分の 1、アルファは最大)。
    fn quarter_pixel(format: PixelFormat) -> Vec<u8> {
        let alpha = format.layout.alpha_index();
        (0..format.channels())
            .flat_map(|c| {
                let opaque = Some(c) == alpha;
                match format.sample {
                    SampleType::U8 => vec![if opaque { 255 } else { 64 }],
                    SampleType::U16 => (if opaque { 65535u16 } else { 16384 })
                        .to_ne_bytes()
                        .to_vec(),
                    SampleType::F32 => (if opaque { 1.0f32 } else { 0.25 }).to_ne_bytes().to_vec(),
                }
            })
            .collect()
    }

    /// `pad` の結果を、画素ごとに歩いて求めた入力の位置と比べる。
    fn assert_padded(out: &Image, img: &Image, pads: [u32; 4], mode: PadMode, what: &str) {
        let [left, top, right, bottom] = pads;
        let (w, h) = (img.width(), img.height());
        assert_eq!(
            (out.width(), out.height()),
            (w + left + right, h + top + bottom),
            "{what}"
        );
        assert_eq!(out.format(), img.format(), "{what}");
        let fill = quarter_pixel(img.format());
        let xs: Vec<Option<u32>> = (0..out.width() as i64)
            .map(|x| walk(x - left as i64, w, mode))
            .collect();
        for y in 0..out.height() {
            let sy = walk(y as i64 - top as i64, h, mode);
            for x in 0..out.width() {
                let want = match (xs[x as usize], sy) {
                    (Some(sx), Some(sy)) => testutil::pixel_at(img, sx, sy),
                    _ => &fill[..],
                };
                assert_eq!(testutil::pixel_at(out, x, y), want, "{what} at ({x}, {y})");
            }
        }
    }

    #[test]
    fn pad_matches_a_walked_reference_on_every_format() {
        const MODES: [PadMode; 3] = [PadMode::Constant, PadMode::Edge, PadMode::Reflect];
        for format in testutil::all_formats() {
            let img = testutil::noise(7, 5, format, 31);
            for src in [img.clone(), testutil::strided(&img)] {
                for mode in MODES {
                    // 画像より大きい余白 (負の座標と、幅・高さを超える座標) と、片側だけの余白
                    for pads in [[4, 9, 11, 3], [0, 0, 2, 1], [0, 6, 0, 0], [15, 0, 0, 0]] {
                        let [left, top, right, bottom] = pads;
                        let out = pad(&src, left, top, right, bottom, mode, &[0.25]).unwrap();
                        let what = format!("{format:?} {mode:?} {pads:?}");
                        assert_padded(&out, &img, pads, mode, &what);
                    }
                }
            }
        }
        // 出力が行の束をいくつもまたぐ大きさ (310x689 は直列、610x789 は並列)
        for (w, h) in [(300, 400), (600, 500)] {
            for format in [
                PixelFormat::new(SampleType::U8, Layout::Rgb),
                PixelFormat::new(SampleType::U16, Layout::Bgr),
                PixelFormat::new(SampleType::F32, Layout::Rgba),
            ] {
                let img = testutil::noise(w, h, format, 32);
                for mode in MODES {
                    let run = || pad(&img, 3, 130, 7, 159, mode, &[0.25]).unwrap();
                    let one = testutil::with_threads(1, run);
                    let eight = testutil::with_threads(8, run);
                    assert!(one.same_pixels(&eight));
                    let what = format!("{w}x{h} {format:?} {mode:?}");
                    assert_padded(&one, &img, [3, 130, 7, 159], mode, &what);
                }
            }
        }
    }

    #[test]
    fn flips_and_rotations_match_a_per_pixel_reference_on_every_format() {
        let check = |src: &Image, img: &Image, what: &str| {
            let (w, h) = (img.width(), img.height());
            let named = |op: &str| format!("{op} {what}");
            testutil::assert_pixels_from(
                &flip_vertical(src),
                img,
                (w, h),
                |x, y| (x, h - 1 - y),
                &named("flip_vertical"),
            );
            testutil::assert_pixels_from(
                &flip_horizontal(src),
                img,
                (w, h),
                |x, y| (w - 1 - x, y),
                &named("flip_horizontal"),
            );
            testutil::assert_pixels_from(
                &rotate90(src, 2),
                img,
                (w, h),
                |x, y| (w - 1 - x, h - 1 - y),
                &named("rotate 180"),
            );
            // 時計回りは out[y][x] = in[h - 1 - x][y]、反時計回りは out[y][x] = in[x][w - 1 - y]
            testutil::assert_pixels_from(
                &rotate90(src, 1),
                img,
                (h, w),
                |x, y| (y, h - 1 - x),
                &named("rotate 90"),
            );
            testutil::assert_pixels_from(
                &rotate90(src, 3),
                img,
                (h, w),
                |x, y| (w - 1 - y, x),
                &named("rotate 270"),
            );
        };
        for format in testutil::all_formats() {
            let img = testutil::noise(11, 6, format, 41);
            check(&img, &img, &format!("{format:?}"));
            check(&testutil::strided(&img), &img, &format!("{format:?} view"));
        }
        // 行の束をいくつもまたぐ大きさ (400x500 は直列、600x500 は並列)
        for (w, h) in [(400, 500), (600, 500)] {
            for format in [
                PixelFormat::new(SampleType::U8, Layout::GrayA),
                PixelFormat::new(SampleType::U16, Layout::Rgb),
                PixelFormat::new(SampleType::F32, Layout::Bgra),
            ] {
                let img = testutil::noise(w, h, format, 42);
                for threads in [1, 8] {
                    testutil::with_threads(threads, || {
                        check(&img, &img, &format!("{w}x{h} {format:?} {threads} threads"));
                    });
                }
            }
        }
    }

    #[test]
    fn pad_u16_and_f32() {
        let img =
            testutil::from_fn::<u16>(2, 1, Layout::GrayA, |x, _, c| (x * 1000 + c as u32) as u16);
        let p = pad(&img, 1, 0, 0, 0, PadMode::Constant, &[0.5]).unwrap();
        assert_eq!(p.row_u16(0), &[32768, 65535, 0, 1, 1000, 1001]);
        let f = testutil::from_fn::<f32>(1, 1, Layout::Gray, |_, _, _| 0.25);
        let p = pad(&f, 0, 0, 1, 0, PadMode::Constant, &[1.5]).unwrap();
        assert_eq!(p.row_f32(0), &[0.25, 1.5]);
    }

    #[test]
    fn trim_finds_content() {
        let mut values = vec![5u8; 8 * 6];
        values[2 * 8 + 3] = 9;
        values[4 * 8 + 5] = 7;
        let img = gray_u8(8, 6, &values);
        let (t, r) = trim(&img, 0.0, None).unwrap();
        assert_eq!(r, Rect::new(3, 2, 3, 3));
        assert_eq!(bytes(&t), [9, 5, 5, 5, 5, 5, 5, 5, 7]);
        // fuzz で小さな差を背景とみなす
        let (_, r) = trim(&img, 2.0 / 255.0, None).unwrap();
        assert_eq!(r, Rect::new(3, 2, 1, 1));
        let (_, r) = trim(&img, 4.0 / 255.0, None).unwrap();
        assert_eq!(r, Rect::new(0, 0, 1, 1));
        // 背景の色を指定する
        let (_, r) = trim(&img, 0.0, Some(&[9.0 / 255.0])).unwrap();
        assert_eq!(r, Rect::new(0, 0, 8, 6));
        assert!(trim(&img, -1.0, None).is_err());
        assert!(trim(&img, f64::NAN, None).is_err());
        assert!(trim(&img, 0.0, Some(&[0.0, 0.0])).is_err());
        // 切り出したビューでも同じ
        let (_, r2) = trim(&testutil::strided(&img), 0.0, None).unwrap();
        assert_eq!(r2, Rect::new(3, 2, 3, 3));
    }

    #[test]
    fn u16_background_ranges_match_direct_comparisons() {
        for (bg, fuzz) in [
            (0.0, 0.0),
            (1.0, 0.0),
            (0.5, 0.0),
            (0.5, 0.5),
            (128.0 / 65535.0, 2.0 / 65535.0),
            (-0.1, 0.01),
            (1.1, 0.1),
            (f64::MAX, f64::MAX),
        ] {
            let range = background_range(bg, fuzz);
            for v in 0..=u16::MAX {
                assert_eq!(
                    range.contains(&u32::from(v)),
                    (v.unit() - bg).abs() <= fuzz + FUZZ_EPSILON
                );
            }
        }
    }

    #[test]
    fn u16_trim_keeps_the_fuzz_boundary_on_each_channel() {
        for layout in [Layout::Gray, Layout::Rgb, Layout::Rgba] {
            for (w, h) in [(16, 16), (64, 64), (255, 257), (256, 256), (65_537, 1)] {
                let img = testutil::from_fn::<u16>(w, h, layout, |x, y, c| {
                    let bg = (c as u16 + 1) * 1_000;
                    match (x, y, c) {
                        (0, 0, _) => bg,
                        (2, 0, 0) => bg - 3,
                        _ if x == w - 4 && y == h - 1 && c == layout.channels() - 1 => bg + 3,
                        _ => bg + 2,
                    }
                });
                let view = testutil::strided(&img);
                let (out, rect) = trim(&view, 2.0 / 65535.0, None).unwrap();
                assert_eq!(rect, Rect::new(2, 0, w - 5, h), "{layout:?} {w}x{h}");
                assert!(out.same_pixels(&img.crop(rect).unwrap()));
                assert_eq!(
                    trim(&view, 3.0 / 65535.0, None).unwrap().1,
                    Rect::new(0, 0, 1, 1)
                );
            }
        }
    }

    #[test]
    fn trim_alpha_and_float() {
        // 色は同じでもアルファが違えば背景ではない
        let img = Image::from_fn_u8(4, 3, Layout::Rgba, |x, y, c| {
            if c == 3 && x == 2 && y == 1 {
                0
            } else if c == 3 {
                255
            } else {
                10
            }
        })
        .unwrap();
        let (_, r) = trim(&img, 0.0, None).unwrap();
        assert_eq!(r, Rect::new(2, 1, 1, 1));
        let f = testutil::from_fn::<f32>(5, 4, Layout::Gray, |x, y, _| {
            if (x, y) == (1, 2) {
                0.5
            } else if (x, y) == (3, 0) {
                f32::NAN
            } else {
                0.0
            }
        });
        let (t, r) = trim(&f, 0.1, None).unwrap();
        assert_eq!(r, Rect::new(1, 0, 3, 3));
        assert_eq!(t.row_f32(2), &[0.5, 0.0, 0.0]);
        let u =
            testutil::from_fn::<u16>(
                3,
                3,
                Layout::Gray,
                |x, y, _| if (x, y) == (2, 2) { 300 } else { 0 },
            );
        let (_, r) = trim(&u, 0.0, None).unwrap();
        assert_eq!(r, Rect::new(2, 2, 1, 1));
        let (_, r) = trim(&u, 300.0 / 65535.0, None).unwrap();
        assert_eq!(r, Rect::new(0, 0, 1, 1));
    }

    #[test]
    fn flips_and_rotations_small() {
        // 2x3: [a b] [c d] [e f]
        let img = gray_u8(2, 3, &[1, 2, 3, 4, 5, 6]);
        assert_eq!(bytes(&flip_vertical(&img)), [5, 6, 3, 4, 1, 2]);
        assert_eq!(bytes(&flip_horizontal(&img)), [2, 1, 4, 3, 6, 5]);
        let cw = rotate90(&img, 1);
        assert_eq!((cw.width(), cw.height()), (3, 2));
        assert_eq!(bytes(&cw), [5, 3, 1, 6, 4, 2]);
        let ccw = rotate90(&img, -1);
        assert_eq!(bytes(&ccw), [2, 4, 6, 1, 3, 5]);
        assert_eq!(bytes(&rotate90(&img, 3)), bytes(&ccw));
        assert_eq!(bytes(&rotate90(&img, 2)), [6, 5, 4, 3, 2, 1]);
        assert_eq!(bytes(&rotate90(&img, -2)), [6, 5, 4, 3, 2, 1]);
        assert!(rotate90(&img, 8).same_pixels(&img));
    }

    #[test]
    fn identities_on_all_types() {
        let imgs = [
            noise_u8(13, 7, Layout::Rgb, 2),
            testutil::noise_u16(9, 11, Layout::Bgra, 3),
            testutil::from_fn::<f32>(6, 5, Layout::GrayA, |x, y, c| {
                x as f32 * 0.1 - y as f32 + c as f32
            }),
            noise_u8(70, 130, Layout::GrayA, 4),
        ];
        for img in &imgs {
            for src in [img.clone(), testutil::strided(img)] {
                let mut r = src.clone();
                for _ in 0..4 {
                    r = rotate90(&r, 1);
                }
                assert!(r.same_pixels(img));
                assert!(rotate90(&rotate90(&src, 1), -1).same_pixels(img));
                assert!(rotate90(&rotate90(&src, 2), 2).same_pixels(img));
                assert!(flip_vertical(&flip_vertical(&src)).same_pixels(img));
                assert!(flip_horizontal(&flip_horizontal(&src)).same_pixels(img));
                let both = flip_horizontal(&flip_vertical(&src));
                assert!(both.same_pixels(&rotate90(&src, 2)));
            }
        }
    }

    #[test]
    fn metadata_is_inherited() {
        let icc: std::sync::Arc<[u8]> = std::sync::Arc::from(vec![1u8, 2, 3]);
        let img = noise_u8(3, 2, Layout::Rgb, 5).with_icc_profile(Some(icc));
        assert_eq!(rotate90(&img, 1).icc_profile(), Some(&[1u8, 2, 3][..]));
        assert_eq!(flip_vertical(&img).icc_profile(), Some(&[1u8, 2, 3][..]));
        let p = pad(&img, 1, 1, 1, 1, PadMode::Edge, &[]).unwrap();
        assert_eq!(p.icc_profile(), Some(&[1u8, 2, 3][..]));
    }

    #[test]
    fn large_results_do_not_depend_on_threads() {
        let img = noise_u8(1000, 1000, Layout::Rgb, 6);
        testutil::assert_thread_invariant(|| rotate90(&img, 1));
        testutil::assert_thread_invariant(|| rotate90(&img, 3));
        testutil::assert_thread_invariant(|| flip_horizontal(&img));
        testutil::assert_thread_invariant(|| pad(&img, 3, 5, 7, 9, PadMode::Reflect, &[]).unwrap());
        let mut values = vec![0u8; 1000 * 1000];
        values[123_456] = 1;
        values[654_321] = 1;
        let sparse = gray_u8(1000, 1000, &values);
        let one = testutil::with_threads(1, || trim(&sparse, 0.0, None).unwrap().1);
        let eight = testutil::with_threads(8, || trim(&sparse, 0.0, None).unwrap().1);
        assert_eq!(one, eight);
        assert_eq!(one, Rect::new(321, 123, 136, 532));
    }

    proptest! {
        #[test]
        fn rotate_and_flip_identities(w in 1u32..20, h in 1u32..20, seed in any::<u32>(), turns in -9i32..9, layout_index in 0usize..6) {
            let layout = Layout::ALL[layout_index];
            let img = noise_u8(w, h, layout, seed);
            let r = rotate90(&img, turns);
            prop_assert!(rotate90(&r, -turns).same_pixels(&img));
            let swapped = turns.rem_euclid(2) == 1;
            prop_assert_eq!((r.width(), r.height()), if swapped { (h, w) } else { (w, h) });
            prop_assert!(flip_vertical(&flip_vertical(&img)).same_pixels(&img));
            prop_assert!(flip_horizontal(&flip_horizontal(&img)).same_pixels(&img));
            // 時計回りの 90 度は、転置して左右を反転したものと同じ
            let cw = rotate90(&img, 1);
            for y in 0..cw.height() {
                for x in 0..cw.width() {
                    let c = layout.channels();
                    let src = &img.row(h - 1 - x)[y as usize * c..][..c];
                    prop_assert_eq!(&cw.row(y)[x as usize * c..][..c], src);
                }
            }
        }
    }
}
