//! 書き出しの前提の検査と、書き出しのための画素の並べ替えと、乗算済みアルファの戻し。

use miwake_core::{Error, Image, Layout, Result, SampleType};

/// u8 のサンプルしか書けない形式 (`format` は文の中の形式の名前) で、画像のサンプルの型を確かめる。
pub(crate) fn require_u8(img: &Image, format: &str) -> Result<()> {
    if img.sample_type() != SampleType::U8 {
        return Err(Error::unsupported(format!(
            "{format} can only store u8 samples (got {}); convert with depth() first",
            img.sample_type().name()
        )));
    }
    Ok(())
}

/// 幅と高さが、形式 (`format` は文の中の形式の名前) の上限 `max` 以下であることを確かめる。
pub(crate) fn check_max_side(img: &Image, format: &str, max: u32) -> Result<()> {
    let (width, height) = (img.width(), img.height());
    if width > max || height > max {
        return Err(Error::encode(format!(
            "{format} is limited to {max}x{max} pixels (got {width}x{height})"
        )));
    }
    Ok(())
}

/// アルファの乗算を戻せるサンプル。
pub(crate) trait Sample: Copy {
    /// 乗算済みの値 `self` を、アルファ `alpha` で割って非乗算に戻す。アルファが 0 なら 0。
    fn unpremultiply(self, alpha: Self) -> Self;
}

impl Sample for u8 {
    fn unpremultiply(self, alpha: u8) -> u8 {
        if alpha == 0 {
            return 0;
        }
        let a = alpha as u32;
        ((self as u32 * 255 + a / 2) / a).min(255) as u8
    }
}

impl Sample for u16 {
    fn unpremultiply(self, alpha: u16) -> u16 {
        if alpha == 0 {
            return 0;
        }
        let a = alpha as u64;
        ((self as u64 * 65535 + a / 2) / a).min(65535) as u16
    }
}

/// `Gray` / `GrayA` / `Rgb` / `Rgba` の順に並べるとき、出力の各チャネルに置く入力のチャネル。
///
/// `Bgr` と `Bgra` は R と B を入れ替える。
pub(crate) fn canonical_order(layout: Layout) -> &'static [usize] {
    match layout {
        Layout::Gray => &[0],
        Layout::GrayA => &[0, 1],
        Layout::Rgb => &[0, 1, 2],
        Layout::Rgba => &[0, 1, 2, 3],
        Layout::Bgr => &[2, 1, 0],
        Layout::Bgra => &[2, 1, 0, 3],
    }
}

/// 乗算済みのアルファを戻すときの、アルファのチャネルの位置。戻さなくてよければ `None`。
pub(crate) fn premultiplied_alpha(img: &Image) -> Option<usize> {
    if img.format().premultiplied {
        img.layout().alpha_index()
    } else {
        None
    }
}

/// 1 行を並べ替える。`order[k]` は出力の k 番目のチャネルに置く入力のチャネル。
///
/// `alpha` が `Some` なら、その位置のアルファで色のチャネルを非乗算に戻す。
pub(crate) fn map_row<T: Sample>(
    src: &[T],
    channels: usize,
    order: &[usize],
    alpha: Option<usize>,
    dst: &mut [T],
) {
    let n = order.len();
    match alpha {
        None => {
            for (s, d) in src.chunks_exact(channels).zip(dst.chunks_exact_mut(n)) {
                for (o, &i) in d.iter_mut().zip(order) {
                    *o = s[i];
                }
            }
        }
        Some(ai) => {
            for (s, d) in src.chunks_exact(channels).zip(dst.chunks_exact_mut(n)) {
                let a = s[ai];
                for (o, &i) in d.iter_mut().zip(order) {
                    *o = if i == ai { a } else { s[i].unpremultiply(a) };
                }
            }
        }
    }
}

/// エンコーダーに渡す、行を詰めた画素。切り抜きのコピーは画像のまま持ち、
/// エンコードが終わったら作業領域を画像のプールに戻す。
pub(crate) enum PackedPixels<'a> {
    Borrowed(&'a [u8]),
    Copied(Image),
    Converted(Vec<u8>),
}

impl PackedPixels<'_> {
    pub(crate) fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Borrowed(bytes) => bytes,
            Self::Copied(img) => img.packed_bytes().expect("Image::copy packs the rows"),
            Self::Converted(bytes) => bytes,
        }
    }
}

/// `u8` の画像を、行を詰めて `order` の順に並べたバイト列にする。
/// 並べ替えも乗算の戻しも要らず、行が詰まっていれば借りる。
pub(crate) fn packed_u8<'a>(img: &'a Image, order: &[usize]) -> PackedPixels<'a> {
    let alpha = premultiplied_alpha(img);
    let identity = order.len() == img.channels() && order.iter().enumerate().all(|(k, &i)| k == i);
    if identity && alpha.is_none() {
        return match img.packed_bytes() {
            Some(bytes) => PackedPixels::Borrowed(bytes),
            None => PackedPixels::Copied(img.copy()),
        };
    }
    let row_len = img.width() as usize * order.len();
    let mut out = vec![0u8; row_len * img.height() as usize];
    for (y, dst) in out.chunks_exact_mut(row_len).enumerate() {
        map_row(img.row(y as u32), img.channels(), order, alpha, dst);
    }
    PackedPixels::Converted(out)
}

/// `u16` の画像を、行を詰めて `order` の順に並べた、ビッグエンディアンのバイト列にする。
pub(crate) fn packed_u16_be(img: &Image, order: &[usize]) -> Vec<u8> {
    let alpha = premultiplied_alpha(img);
    let row_len = img.width() as usize * order.len();
    let mut out = Vec::with_capacity(row_len * 2 * img.height() as usize);
    let mut tmp = vec![0u16; row_len];
    for y in 0..img.height() {
        map_row(img.row_u16(y), img.channels(), order, alpha, &mut tmp);
        for v in &tmp {
            out.extend_from_slice(&v.to_be_bytes());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_u8_borrows_tight_rows_and_skips_padding_in_views() {
        for layout in [Layout::Gray, Layout::GrayA, Layout::Rgb, Layout::Rgba] {
            let img = Image::from_fn_u8(5, 3, layout, |x, y, c| (40 * y + 5 * x + c as u32) as u8)
                .unwrap();
            let order = canonical_order(layout);
            assert!(matches!(packed_u8(&img, order), PackedPixels::Borrowed(_)));
            let view = img.crop(miwake_core::Rect::new(1, 1, 3, 2)).unwrap();
            let bytes = packed_u8(&view, order);
            assert!(matches!(bytes, PackedPixels::Copied(_)));
            let c = layout.channels();
            assert_eq!(
                bytes.as_bytes(),
                [&img.row(1)[c..4 * c], &img.row(2)[c..4 * c]].concat()
            );
        }
    }

    #[test]
    fn packed_u8_still_reorders_and_unpremultiplies_views() {
        let img = Image::from_fn_u8(3, 2, Layout::Bgra, |_, _, c| [10, 20, 30, 85][c]).unwrap();
        let view = img.crop(miwake_core::Rect::new(1, 0, 1, 2)).unwrap();
        assert_eq!(
            packed_u8(&view, canonical_order(Layout::Bgra)).as_bytes(),
            &[30, 20, 10, 85].repeat(2)
        );
        assert_eq!(
            packed_u8(&view.with_premultiplied(true), &[0, 1, 2, 3]).as_bytes(),
            &[30, 60, 90, 85].repeat(2)
        );
    }

    #[test]
    fn unpremultiply_rounds_and_clamps() {
        assert_eq!(128u8.unpremultiply(255), 128);
        assert_eq!(64u8.unpremultiply(128), 128);
        assert_eq!(200u8.unpremultiply(100), 255);
        assert_eq!(10u8.unpremultiply(0), 0);
        assert_eq!(32768u16.unpremultiply(65535), 32768);
        assert_eq!(1000u16.unpremultiply(2000), 32768);
        assert_eq!(5u16.unpremultiply(0), 0);
    }

    #[test]
    fn map_row_reorders_and_unpremultiplies() {
        let src = [10u8, 20, 30, 128, 1, 2, 3, 0];
        let mut dst = [0u8; 8];
        map_row(&src, 4, &[2, 1, 0, 3], None, &mut dst);
        assert_eq!(dst, [30, 20, 10, 128, 3, 2, 1, 0]);
        map_row(&src, 4, &[0, 1, 2, 3], Some(3), &mut dst);
        assert_eq!(dst, [20, 40, 60, 128, 0, 0, 0, 0]);
        let mut rgb = [0u8; 6];
        map_row(&src, 4, &[0, 1, 2], None, &mut rgb);
        assert_eq!(rgb, [10, 20, 30, 1, 2, 3]);
    }
}
