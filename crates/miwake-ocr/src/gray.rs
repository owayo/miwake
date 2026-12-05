//! グレー化。モデルの入力の色の変換 (`gray_bt601_q8`) と同じ式で、画像を 1 チャネルの `u8` にする。
//!
//! 色のチャネルをまず 8 bit にし、`gray = (77·R + 150·G + 29·B) >> 8` (整数、切り捨て) を計算する。
//! グレーの画像は値をそのまま使う (係数の和が 256 なので、R = G = B なら式でも同じ値になる)。
//! アルファがある画像は、グレー化した文字を白い背景に合成する。
//!
//! 8 bit への直し方は、`u16` は `(v + 128) / 257` (最近接)、`f32` は 1 以上 (NaN を含む) を 255、
//! 0 以下を 0 として `v × 255` を最近接 (ちょうど半分は 0 から遠い方) に丸める。

use miwake_core::{Image, PixelFormat, SampleType};

use crate::plane::Plane;

/// 画像をグレーにする。どの形式の画像も受け付ける。
pub(crate) fn to_gray(image: &Image) -> Plane {
    let (w, h) = (image.width() as usize, image.height() as usize);
    let format = image.format();
    let mut data = Vec::with_capacity(w * h);
    for y in 0..image.height() {
        match image.sample_type() {
            SampleType::U8 => push_row(image.row(y), format, |v| v, &mut data),
            SampleType::U16 => push_row(image.row_u16(y), format, u16_to_u8, &mut data),
            SampleType::F32 => push_row(image.row_f32(y), format, f32_to_u8, &mut data),
        }
    }
    Plane::from_vec(w, h, data)
}

fn push_row<T: Copy>(row: &[T], format: PixelFormat, to_u8: impl Fn(T) -> u8, out: &mut Vec<u8>) {
    let pixels = row.chunks_exact(format.layout.channels());
    let gray = |p: &[T]| match format.layout.rgb_indices() {
        None => to_u8(p[0]),
        Some([r, g, b]) => gray_q8(to_u8(p[r]), to_u8(p[g]), to_u8(p[b])),
    };
    match format.layout.alpha_index() {
        None => out.extend(pixels.map(gray)),
        Some(a) if format.premultiplied => {
            out.extend(pixels.map(|p| gray(p).saturating_add(255 - to_u8(p[a]))));
        }
        Some(a) => out.extend(pixels.map(|p| {
            let alpha = u16::from(to_u8(p[a]));
            ((u16::from(gray(p)) * alpha + 255 * (255 - alpha) + 127) / 255) as u8
        })),
    }
}

/// `(77·R + 150·G + 29·B) >> 8`。
#[inline]
pub(crate) fn gray_q8(r: u8, g: u8, b: u8) -> u8 {
    ((77 * r as u16 + 150 * g as u16 + 29 * b as u16) >> 8) as u8
}

#[inline]
fn u16_to_u8(v: u16) -> u8 {
    ((v as u32 + 128) / 257) as u8
}

#[inline]
fn f32_to_u8(v: f32) -> u8 {
    let clamped = if v >= 1.0 || v.is_nan() {
        1.0
    } else {
        v.max(0.0)
    };
    (clamped * 255.0).round() as u8
}

#[cfg(test)]
mod tests {
    use miwake_core::Layout;

    use super::*;

    fn image(w: u32, sample: SampleType, layout: Layout, bytes: Vec<u8>) -> Image {
        Image::from_packed(w, 1, PixelFormat::new(sample, layout), &bytes).unwrap()
    }

    fn u8s(w: u32, layout: Layout, v: &[u8]) -> Image {
        image(w, SampleType::U8, layout, v.to_vec())
    }

    fn u16s(w: u32, layout: Layout, v: &[u16]) -> Image {
        image(
            w,
            SampleType::U16,
            layout,
            v.iter().flat_map(|x| x.to_ne_bytes()).collect(),
        )
    }

    fn f32s(w: u32, layout: Layout, v: &[f32]) -> Image {
        image(
            w,
            SampleType::F32,
            layout,
            v.iter().flat_map(|x| x.to_ne_bytes()).collect(),
        )
    }

    #[test]
    fn color_layouts_use_the_q8_weights_and_composite_over_white() {
        let rgb = u8s(2, Layout::Rgb, &[255, 0, 0, 10, 200, 30]);
        // 77 × 255 / 256 = 76.7 は切り捨てる
        assert_eq!(to_gray(&rgb).data, [76, gray_q8(10, 200, 30)]);
        let bgra = u8s(1, Layout::Bgra, &[30, 200, 10, 0]);
        assert_eq!(to_gray(&bgra).data, [255]);
        let rgba = u8s(1, Layout::Rgba, &[10, 200, 30, 7]);
        assert_eq!(to_gray(&rgba).data, [251]);
        let gray_alpha = u8s(2, Layout::GrayA, &[0, 0, 254, 255]);
        assert_eq!(to_gray(&gray_alpha).data, [255, 254]);
        let bgra = u8s(2, Layout::Bgra, &[0, 0, 128, 128, 30, 200, 10, 255]);
        assert_eq!(
            to_gray(&bgra.with_premultiplied(true)).data,
            [165, gray_q8(10, 200, 30)]
        );
        assert_eq!(to_gray(&bgra).data, [146, gray_q8(10, 200, 30)]);
        // 係数の和は 256 なので、R = G = B の値は変わらない
        for v in 0..=255u8 {
            assert_eq!(gray_q8(v, v, v), v);
        }
    }

    #[test]
    fn wider_samples_are_rounded_to_eight_bits_first() {
        let g16 = u16s(4, Layout::Gray, &[0, 128, 129, 65535]);
        assert_eq!(to_gray(&g16).data, [0, 0, 1, 255]);
        let rgb16 = u16s(1, Layout::Rgb, &[65535, 0, 0]);
        assert_eq!(to_gray(&rgb16).data, [76]);
        assert_eq!(to_gray(&u16s(1, Layout::GrayA, &[0, 32896])).data, [127]);
        assert_eq!(to_gray(&f32s(1, Layout::GrayA, &[0.0, 0.5])).data, [127]);
        let f = f32s(6, Layout::Gray, &[-1.0, 0.25, 0.75, 0.5, 2.0, f32::NAN]);
        assert_eq!(to_gray(&f).data, [0, 64, 191, 128, 255, 255]);
    }

    #[test]
    fn strided_views_read_only_their_pixels() {
        let parent = Image::from_fn_u8(6, 4, Layout::Rgb, |x, y, c| {
            (x * 40 + y * 7 + c as u32) as u8
        })
        .unwrap();
        let view = parent.crop(miwake_core::Rect::new(2, 1, 3, 2)).unwrap();
        let g = to_gray(&view);
        assert_eq!((g.width, g.height), (3, 2));
        for y in 0..2 {
            for x in 0..3 {
                let p = &parent.row(y as u32 + 1)[(x + 2) * 3..(x + 2) * 3 + 3];
                assert_eq!(g.at(x, y), gray_q8(p[0], p[1], p[2]));
            }
        }
    }
}
