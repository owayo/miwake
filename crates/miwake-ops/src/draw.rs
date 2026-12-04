//! 描画。

use miwake_core::{Error, Image, ImageBuf, Rect, Result};

use crate::pixel;

/// 矩形の枠を描いた画像を返す。
///
/// 枠は矩形の内側に `thickness` 画素の太さで描く (矩形の外にははみ出さない)。
/// `thickness` が矩形の幅か高さの半分以上なら、矩形を塗りつぶす。画像の外にはみ出す部分は
/// 切り捨てる (画像の外の辺は描かれない)。画素は混ぜずに置き換える。
///
/// `color` は 0〜1 に正規化した値で、規則は [`pad`](crate::geometry::pad) の `fill` と同じ
/// (長さ 1 なら色のチャネルすべてに同じ値・アルファは 1、長さがチャネル数ならメモリ上の順)。
/// 値はそのまま書くので、乗算済みの画像には乗算済みの値を渡す。空の矩形と、`thickness` が
/// 0 のときはエラー。
pub fn draw_rect(img: &Image, rect: Rect, color: &[f64], thickness: u32) -> Result<Image> {
    if rect.is_empty() {
        return Err(Error::invalid(format!("rectangle {rect} is empty")));
    }
    if thickness == 0 {
        return Err(Error::invalid("thickness must be positive"));
    }
    let values = pixel::expand_color(color, img.layout(), "color")?;
    let px = pixel::encode_pixel(&values, img.sample_type());
    let bpp = img.bytes_per_pixel();
    let (w, h) = (img.width() as u64, img.height() as u64);
    let t = thickness as u64;
    let (x0, y0, x1, y1) = (rect.x as u64, rect.y as u64, rect.right(), rect.bottom());
    // 縁の帯: 上下は [y0, y0+t) と [y1-t, y1)、左右は [x0, x0+t) と [x1-t, x1)
    let top_end = (y0 + t).min(y1);
    let bottom_start = y1.saturating_sub(t).max(y0);
    let left_end = (x0 + t).min(x1);
    let right_start = x1.saturating_sub(t).max(x0);
    // 画像の中の列の範囲に切る
    let clip = |a: u64, b: u64| (a.min(w) as usize, b.min(w) as usize);
    let full = clip(x0, x1);
    let left = clip(x0, left_end);
    let right = clip(right_start, x1);

    let mut buf = ImageBuf::new(img.width(), img.height(), img.format())?;
    let stride = buf.stride();
    pixel::for_each_band_auto(&mut buf, |band_y0, band| {
        for (i, out) in band.chunks_exact_mut(stride).enumerate() {
            let y = band_y0 as u64 + i as u64;
            out.copy_from_slice(img.row(y as u32));
            if y < y0 || y >= y1 || y >= h {
                continue;
            }
            if y < top_end || y >= bottom_start {
                paint(out, full, &px, bpp);
            } else {
                paint(out, left, &px, bpp);
                paint(out, right, &px, bpp);
            }
        }
    });
    Ok(buf.into_image().inherit_metadata(img))
}

/// 行 `out` の画素 `[a, b)` を `px` で塗る。
fn paint(out: &mut [u8], (a, b): (usize, usize), px: &[u8], bpp: usize) {
    if a < b {
        for o in out[a * bpp..b * bpp].chunks_exact_mut(bpp) {
            o.copy_from_slice(px);
        }
    }
}

#[cfg(test)]
mod tests {
    use miwake_core::{Layout, PixelFormat, SampleType};

    use super::*;
    use crate::testutil::{self, bytes, noise_u8, values_f32, values_u16};

    fn blank(w: u32, h: u32) -> Image {
        Image::from_packed(
            w,
            h,
            PixelFormat::new(SampleType::U8, Layout::Gray),
            &vec![0; (w * h) as usize],
        )
        .unwrap()
    }

    fn picture(img: &Image) -> Vec<String> {
        (0..img.height())
            .map(|y| {
                img.row(y)
                    .iter()
                    .map(|&v| if v == 0 { '.' } else { '#' })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn outline_and_fill() {
        let img = blank(7, 6);
        let r = draw_rect(&img, Rect::new(1, 1, 5, 4), &[1.0], 1).unwrap();
        assert_eq!(
            picture(&r),
            [
                ".......", ".#####.", ".#...#.", ".#...#.", ".#####.", "......."
            ]
        );
        let r = draw_rect(&img, Rect::new(0, 0, 7, 6), &[1.0], 2).unwrap();
        assert_eq!(
            picture(&r),
            [
                "#######", "#######", "##...##", "##...##", "#######", "#######"
            ]
        );
        // 太さが高さの半分以上なら塗りつぶし
        let r = draw_rect(&img, Rect::new(1, 1, 5, 4), &[1.0], 2).unwrap();
        assert_eq!(
            picture(&r),
            [
                ".......", ".#####.", ".#####.", ".#####.", ".#####.", "......."
            ]
        );
        let r = draw_rect(&img, Rect::new(2, 2, 3, 3), &[1.0], 100).unwrap();
        assert_eq!(picture(&r)[3], "..###..");
        assert!(draw_rect(&img, Rect::new(0, 0, 0, 3), &[1.0], 1).is_err());
        assert!(draw_rect(&img, Rect::new(0, 0, 2, 3), &[1.0], 0).is_err());
        assert!(draw_rect(&img, Rect::new(0, 0, 2, 3), &[1.0, 0.0], 1).is_err());
    }

    #[test]
    fn clipped_at_image_edges() {
        let img = blank(6, 4);
        // 右下にはみ出す矩形は、画像の外の辺が描かれない
        let r = draw_rect(&img, Rect::new(3, 2, 10, 10), &[1.0], 1).unwrap();
        assert_eq!(picture(&r), ["......", "......", "...###", "...#.."]);
        // 完全に外なら何も描かない
        let r = draw_rect(&img, Rect::new(10, 10, 3, 3), &[1.0], 1).unwrap();
        assert!(r.same_pixels(&img));
        let r = draw_rect(&img, Rect::new(u32::MAX - 1, 0, u32::MAX, 3), &[1.0], 5).unwrap();
        assert!(r.same_pixels(&img));
    }

    #[test]
    fn colors_and_types() {
        let img = noise_u8(4, 3, Layout::Bgra, 1);
        let r = draw_rect(&img, Rect::new(0, 0, 1, 1), &[0.0, 0.2, 0.4, 0.6], 1).unwrap();
        assert_eq!(&r.row(0)[..4], &[0, 51, 102, 153]);
        assert_eq!(&r.row(0)[4..], &img.row(0)[4..]);
        assert_eq!(r.row(1), img.row(1));
        let r = draw_rect(&testutil::strided(&img), Rect::new(1, 1, 1, 1), &[0.5], 3).unwrap();
        assert_eq!(&r.row(1)[4..8], &[128, 128, 128, 255]);
        let u = testutil::noise_u16(3, 3, Layout::GrayA, 2);
        let r = draw_rect(&u, Rect::new(1, 0, 2, 2), &[1.0], 1).unwrap();
        assert_eq!(&r.row_u16(0)[2..], &[65535, 65535, 65535, 65535]);
        assert_eq!(values_u16(&r)[..2], values_u16(&u)[..2]);
        let f = testutil::from_fn_f32(2, 1, Layout::Gray, |_, _, _| 0.5);
        assert_eq!(
            values_f32(&draw_rect(&f, Rect::new(1, 0, 1, 1), &[2.0], 1).unwrap()),
            [0.5, 2.0]
        );
        assert_eq!(
            bytes(&draw_rect(&blank(2, 1), Rect::new(0, 0, 1, 1), &[-1.0], 1).unwrap()),
            [0, 0]
        );
    }

    #[test]
    fn large_results_do_not_depend_on_threads() {
        let img = noise_u8(1000, 1000, Layout::Rgb, 4);
        testutil::assert_thread_invariant(|| {
            draw_rect(&img, Rect::new(100, 200, 700, 500), &[1.0, 0.0, 0.5], 9).unwrap()
        });
    }
}
