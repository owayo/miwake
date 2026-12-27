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
    let mut drawing = Drawing::new(img);
    drawing.rect(rect, color, thickness)?;
    Ok(drawing.into_image())
}

/// 画素 `center` を中心に、半径 `radius` の円の内側に輪郭を描く。
/// 半径と線幅は正の画素数。線幅が半径以上なら塗りつぶす。
/// 色の指定、置き換え、画像の端での切り詰めは [`draw_rect`] と同じ。
pub fn draw_circle(
    img: &Image,
    center: (u64, u64),
    radius: u32,
    color: &[f64],
    thickness: u32,
) -> Result<Image> {
    let mut drawing = Drawing::new(img);
    drawing.circle(center, radius, color, thickness)?;
    Ok(drawing.into_image())
}

/// 複数の輪郭を同じ出力バッファに描く。元の画像と、それを共有するビューは変えない。
pub struct Drawing<'a> {
    img: &'a Image,
    buf: Option<ImageBuf>,
}

impl<'a> Drawing<'a> {
    /// 最初の図形の引数を検査し終えるまでバッファは確保しない。
    pub fn new(img: &'a Image) -> Self {
        Self { img, buf: None }
    }

    /// ここまでの描画結果を返す。何も描いていなければ入力の画素を共有する。
    pub fn into_image(self) -> Image {
        match self.buf {
            Some(buf) => buf.into_image().inherit_metadata(self.img),
            None => self.img.clone(),
        }
    }

    /// [`draw_rect`] と同じ規則で矩形を描く。
    pub fn rect(&mut self, rect: Rect, color: &[f64], thickness: u32) -> Result<()> {
        if rect.is_empty() {
            return Err(Error::invalid(format!("rectangle {rect} is empty")));
        }
        let w = u64::from(self.img.width());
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

        self.draw(y0..y1, color, thickness, |y| {
            if y < top_end || y >= bottom_start {
                [full, (0, 0)]
            } else {
                [left, right]
            }
        })
    }

    /// [`draw_circle`] と同じ規則で円を描く。
    pub fn circle(
        &mut self,
        (cx, cy): (u64, u64),
        radius: u32,
        color: &[f64],
        thickness: u32,
    ) -> Result<()> {
        if radius == 0 {
            return Err(Error::invalid("radius must be positive"));
        }
        let outer = u64::from(radius);
        let inner = u64::from(radius.saturating_sub(thickness));
        let width = u64::from(self.img.width());
        let rows = cy.saturating_sub(outer)..cy.saturating_add(outer + 1);
        self.draw(rows, color, thickness, |y| {
            let dy = y.abs_diff(cy);
            // 円盤とこの行が重なる半開区間。dy <= r <= u32::MAX なので二乗は u64 に収まる。
            let span = |r: u64| {
                let dx = (r * r - dy * dy).isqrt();
                let left = cx.saturating_sub(dx).min(width);
                let right = cx.saturating_add(dx + 1).min(width);
                (left as usize, right as usize)
            };
            let (left, right) = span(outer);
            if inner == 0 || dy > inner {
                [(left, right), (0, 0)]
            } else {
                let (a, b) = span(inner);
                [(left, a), (b, right)]
            }
        })
    }

    /// 最初の図形は全行を写しながら描く。以降は輪郭と重なる行だけを更新する。
    fn draw(
        &mut self,
        rows: std::ops::Range<u64>,
        color: &[f64],
        thickness: u32,
        spans: impl Fn(u64) -> [(usize, usize); 2] + Sync + Send,
    ) -> Result<()> {
        if thickness == 0 {
            return Err(Error::invalid("thickness must be positive"));
        }
        let img = self.img;
        let values = pixel::expand_color(color, img.layout(), "color")?;
        let px = pixel::encode_pixel(&values, img.sample_type());
        let bpp = img.bytes_per_pixel();
        let height = u64::from(img.height());
        let rows = rows.start.min(height) as u32..rows.end.min(height) as u32;
        let paint_row = |row: u32, out: &mut [u8]| {
            for span in spans(u64::from(row)) {
                paint(out, span, &px, bpp);
            }
        };
        if let Some(buf) = &mut self.buf {
            for row in rows {
                paint_row(row, buf.row_mut(row));
            }
        } else {
            let mut buf = ImageBuf::new_like(img);
            pixel::for_each_row(&mut buf, |row, out| {
                out.copy_from_slice(img.row(row));
                if rows.contains(&row) {
                    paint_row(row, out);
                }
            });
            self.buf = Some(buf);
        }
        Ok(())
    }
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
    use crate::testutil::{self, bytes, gray_u8, noise_u8};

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
    fn consecutive_shapes_keep_the_first_output_buffer() {
        let img = gray_u8(7, 6, &[0; 42]);
        let mut drawing = Drawing::new(&img);
        assert!(drawing.circle((1, 1), 2, &[], 1).is_err());
        assert!(drawing.buf.is_none());

        drawing.rect(Rect::new(0, 0, 7, 6), &[1.0], 1).unwrap();
        let first = drawing.buf.as_ref().unwrap().row(0).as_ptr();
        for i in 1..256 {
            if i % 2 == 0 {
                drawing.rect(Rect::new(2, 2, 3, 2), &[0.0], 1).unwrap();
            } else {
                drawing.circle((3, 3), 1, &[0.5], 1).unwrap();
            }
            assert_eq!(drawing.buf.as_ref().unwrap().row(0).as_ptr(), first);
        }
        let result = drawing.into_image();
        assert_eq!(result.row(0), &[255; 7]);
        assert_eq!(result.row(3), &[255, 0, 128, 128, 128, 0, 255]);
        assert_eq!(img.row(3), &[0; 7]);
    }

    #[test]
    fn outline_and_fill() {
        let img = gray_u8(7, 6, &[0; 42]);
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
        let img = gray_u8(6, 4, &[0; 24]);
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
        assert_eq!(
            testutil::values::<u16>(&r)[..2],
            testutil::values::<u16>(&u)[..2]
        );
        let f = testutil::from_fn::<f32>(2, 1, Layout::Gray, |_, _, _| 0.5);
        assert_eq!(
            testutil::values::<f32>(&draw_rect(&f, Rect::new(1, 0, 1, 1), &[2.0], 1).unwrap()),
            [0.5, 2.0]
        );
        assert_eq!(
            bytes(&draw_rect(&gray_u8(2, 1, &[0; 2]), Rect::new(0, 0, 1, 1), &[-1.0], 1).unwrap()),
            [0, 0]
        );
    }

    #[test]
    fn circles_match_squared_distances_on_every_format() {
        for format in testutil::all_formats() {
            let src = testutil::strided(&testutil::noise(13, 9, format, 42));
            let (color, px) = frame_color(format);
            for (center, r, t) in [
                ((6, 4), 4, 1),
                ((0, 0), 5, 2),
                ((14, 6), 6, 3),
                ((9, 7), 3, 3),
                ((0, 1), 1, u32::MAX),
                ((u64::from(u32::MAX), 1), u32::MAX, 1),
            ] {
                let out = draw_circle(&src, center, r, &color, t).unwrap();
                assert_eq!(out.format(), format);
                for y in 0..src.height() {
                    for x in 0..src.width() {
                        let dx = u128::from(center.0.abs_diff(u64::from(x)));
                        let dy = u128::from(center.1.abs_diff(u64::from(y)));
                        let d2 = dx * dx + dy * dy;
                        let on_circle =
                            d2 <= u128::from(r).pow(2) && (t >= r || d2 > u128::from(r - t).pow(2));
                        let want = if on_circle {
                            &px
                        } else {
                            testutil::pixel_at(&src, x, y)
                        };
                        assert_eq!(
                            testutil::pixel_at(&out, x, y),
                            want,
                            "{center:?} {r} {t} at {x},{y}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn circle_validates_arguments_and_clips_distant_centers() {
        let img = gray_u8(6, 4, &[0; 24]);
        for center in [(u64::MAX, 0), (0, u64::MAX)] {
            let out = draw_circle(&img, center, u32::MAX, &[1.0], 1).unwrap();
            assert!(out.same_pixels(&img));
        }
        assert!(draw_circle(&img, (0, 0), 0, &[1.0], 1).is_err());
        assert!(draw_circle(&img, (0, 0), 3, &[1.0], 0).is_err());
        assert!(draw_circle(&img, (0, 0), 3, &[1.0, 0.0], 1).is_err());
    }

    #[test]
    fn large_results_do_not_depend_on_threads() {
        let img = noise_u8(1000, 1000, Layout::Rgb, 4);
        testutil::assert_thread_invariant(|| {
            draw_rect(&img, Rect::new(100, 200, 700, 500), &[1.0, 0.0, 0.5], 9).unwrap()
        });
        testutil::assert_thread_invariant(|| {
            draw_circle(&img, (450, 450), 350, &[1.0, 0.0, 0.5], 9).unwrap()
        });
    }

    /// チャネルごと (メモリ上の順) の色 `[0.25, 1, 0, 0.5]` と、それを書いた 1 画素。
    fn frame_color(format: PixelFormat) -> (Vec<f64>, Vec<u8>) {
        let n = format.channels();
        let px = match format.sample {
            SampleType::U8 => [64u8, 255, 0, 128][..n].to_vec(),
            SampleType::U16 => [16384u16, 65535, 0, 32768][..n]
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect(),
            SampleType::F32 => [0.25f32, 1.0, 0.0, 0.5][..n]
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect(),
        };
        ([0.25, 1.0, 0.0, 0.5][..n].to_vec(), px)
    }

    /// `draw_rect` の結果を画素ごとに確かめる。矩形の中で、どれかの辺から `thickness` 画素以内の
    /// 画素だけが色に置き換わり、ほかは入力のまま。
    fn assert_frame(out: &Image, img: &Image, rect: Rect, thickness: u32, px: &[u8], what: &str) {
        assert_eq!((out.width(), out.height()), (img.width(), img.height()));
        assert_eq!(out.format(), img.format(), "{what}");
        let t = thickness as u64;
        let (x0, y0) = (rect.x as u64, rect.y as u64);
        let (x1, y1) = (x0 + rect.width as u64, y0 + rect.height as u64);
        for row in 0..img.height() {
            for col in 0..img.width() {
                let (x, y) = (col as u64, row as u64);
                let inside = (x0..x1).contains(&x) && (y0..y1).contains(&y);
                let on_frame =
                    inside && (x - x0 < t || x1 - 1 - x < t || y - y0 < t || y1 - 1 - y < t);
                let want = if on_frame {
                    px
                } else {
                    testutil::pixel_at(img, col, row)
                };
                assert_eq!(
                    testutil::pixel_at(out, col, row),
                    want,
                    "{what} at ({col}, {row})"
                );
            }
        }
    }

    #[test]
    fn frames_replace_exact_pixels_on_every_format() {
        let frames = [
            (Rect::new(2, 1, 8, 6), 2),
            (Rect::new(0, 0, 13, 9), 1),
            // 右下にはみ出す矩形、塗りつぶしになる太さ、画像の外の矩形
            (Rect::new(9, 5, 20, 20), 3),
            (Rect::new(3, 3, 5, 4), 9),
            (Rect::new(40, 40, 3, 3), 1),
            (Rect::new(u32::MAX - 2, 1, u32::MAX, u32::MAX), u32::MAX),
        ];
        for format in testutil::all_formats() {
            let img = testutil::noise(13, 9, format, 51);
            let (color, px) = frame_color(format);
            for src in [img.clone(), testutil::strided(&img)] {
                for (rect, thickness) in frames {
                    let out = draw_rect(&src, rect, &color, thickness).unwrap();
                    let what = format!("{format:?} {rect} thickness {thickness}");
                    assert_frame(&out, &img, rect, thickness, &px, &what);
                }
            }
        }
        // 行の束をいくつもまたぐ大きさ (400x500 は直列、600x500 は並列)
        for (w, h) in [(400, 500), (600, 500)] {
            for format in [
                PixelFormat::new(SampleType::U8, Layout::Bgr),
                PixelFormat::new(SampleType::U16, Layout::Rgba),
                PixelFormat::new(SampleType::F32, Layout::GrayA),
            ] {
                let img = testutil::noise(w, h, format, 52);
                let (color, px) = frame_color(format);
                let rect = Rect::new(37, 101, 300, 350);
                let run = || draw_rect(&img, rect, &color, 60).unwrap();
                let one = testutil::with_threads(1, run);
                let eight = testutil::with_threads(8, run);
                assert!(one.same_pixels(&eight));
                assert_frame(&one, &img, rect, 60, &px, &format!("{w}x{h} {format:?}"));
            }
        }
    }
}
