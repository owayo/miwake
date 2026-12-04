//! 行のモデルの入力。行の矩形を切り出し、モデルの [`InputSpec`] に従って高さを合わせ、正規化する。
//!
//! 縮尺は縦横比を保ち、内容の幅は [`InputSpec::content_width`]、入力の幅は
//! [`InputSpec::input_width`]。標本の位置は `dst × src / dst` (半画素のずれなし)、端は複製する
//! 双線形補間で、計算はすべて `f32` (積と和を別々に丸める)。補間した値を整数に丸めずに
//! [`Normalize::apply`](miwake_nn::Normalize::apply) で正規化し、すべてのチャネルに入れる。内容より
//! 右は [`InputSpec::pad_value`]。
//!
//! 縦書きの列は 90° 回して横書きの行にする (列の上が行の左、列の右端が行の上)。

use miwake_core::Rect;
use miwake_nn::{InputSpec, Tensor};

use crate::plane::Plane;

/// 行の入力と、その中の内容の幅。
pub(crate) struct LineInput {
    pub tensor: Tensor,
    pub content_width: usize,
}

/// ページの中の矩形を画像に収めた範囲 `(x0, y0, x1, y1)` (右と下は含まない)。
pub(crate) fn clip(rect: &Rect, width: usize, height: usize) -> (usize, usize, usize, usize) {
    let (w, h) = (width as u32, height as u32);
    (
        rect.x.min(w) as usize,
        rect.y.min(h) as usize,
        rect.x.saturating_add(rect.width).min(w) as usize,
        rect.y.saturating_add(rect.height).min(h) as usize,
    )
}

/// グレー `gray` の矩形 `rect` を入力にする。`vertical` なら 90° 回す。矩形が画像に重ならなければ
/// `None`。
pub(crate) fn line_input(
    gray: &Plane,
    rect: &Rect,
    vertical: bool,
    spec: &InputSpec,
) -> Option<LineInput> {
    let (x0, y0, x1, y1) = clip(rect, gray.width, gray.height);
    let (raw_w, raw_h) = (x1 - x0, y1 - y0);
    if raw_w == 0 || raw_h == 0 {
        return None;
    }
    let (crop_w, crop_h) = if vertical {
        (raw_h, raw_w)
    } else {
        (raw_w, raw_h)
    };
    let content_width = spec.content_width(crop_w, crop_h)?;
    let width = spec.input_width(content_width);
    let height = spec.height;
    let plane = height * width;
    let mut data = vec![spec.pad_value; spec.channels * plane];

    // 回した後の (行, 列) の画素
    let sample = |cy: usize, cx: usize| -> f32 {
        if vertical {
            gray.at(x0 + raw_w - 1 - cy, y0 + cx) as f32
        } else {
            gray.at(x0 + cx, y0 + cy) as f32
        }
    };
    // 最初のチャネルを計算し、ほかのチャネルに写す
    let first = &mut data[..plane];
    for ry in 0..height {
        let src_y = ry as f32 * crop_h as f32 / height as f32;
        let y_lo = (src_y as usize).min(crop_h - 1);
        let y_hi = (y_lo + 1).min(crop_h - 1);
        let yf = src_y - y_lo as f32;
        let out = &mut first[ry * width..ry * width + content_width];
        for (rx, v) in out.iter_mut().enumerate() {
            let src_x = rx as f32 * crop_w as f32 / content_width as f32;
            let x_lo = (src_x as usize).min(crop_w - 1);
            let x_hi = (x_lo + 1).min(crop_w - 1);
            let xf = src_x - x_lo as f32;
            let p00 = sample(y_lo, x_lo);
            let p10 = sample(y_lo, x_hi);
            let p01 = sample(y_hi, x_lo);
            let p11 = sample(y_hi, x_hi);
            let top = p00 + (p10 - p00) * xf;
            let bottom = p01 + (p11 - p01) * xf;
            *v = spec.normalize.apply(top + (bottom - top) * yf);
        }
    }
    for c in 1..spec.channels {
        data.copy_within(0..plane, c * plane);
    }
    let tensor = Tensor::new(spec.shape(width).to_vec(), data).ok()?;
    Some(LineInput {
        tensor,
        content_width,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::tiny_model;

    fn spec() -> InputSpec {
        tiny_model().meta().recognition().unwrap().input.clone()
    }

    fn plane(w: usize, h: usize, f: impl Fn(usize, usize) -> u8) -> Plane {
        Plane::from_vec(
            w,
            h,
            (0..h)
                .flat_map(|y| (0..w).map(move |x| (x, y)))
                .map(|(x, y)| f(x, y))
                .collect(),
        )
    }

    #[test]
    fn the_line_is_scaled_to_the_model_height_and_padded() {
        let spec = spec();
        // 試験のモデルは高さ 8、幅 8〜64 の 8 の倍数
        assert_eq!((spec.channels, spec.height), (3, 8));
        let gray = plane(40, 30, |_, _| 255);
        let input = line_input(&gray, &Rect::new(5, 10, 20, 16), false, &spec).unwrap();
        // 20 × 8 / 16 = 10 → 16
        assert_eq!(input.content_width, 10);
        assert_eq!(input.tensor.shape(), [1, 3, 8, 16]);
        let data = input.tensor.data();
        let white = spec.normalize.apply(255.0);
        for c in 0..3 {
            for y in 0..8 {
                let row = &data[(c * 8 + y) * 16..(c * 8 + y + 1) * 16];
                assert!(row[..10].iter().all(|&v| v == white));
                assert!(row[10..].iter().all(|&v| v == spec.pad_value));
            }
        }
    }

    #[test]
    fn samples_follow_the_asymmetric_bilinear_rule() {
        let spec = spec();
        // 高さ 8 の行はそのままの大きさ
        let gray = plane(8, 8, |x, y| (x * 30 + y) as u8);
        let input = line_input(&gray, &Rect::new(0, 0, 8, 8), false, &spec).unwrap();
        assert_eq!(input.tensor.shape(), [1, 3, 8, 8]);
        for y in 0..8 {
            for x in 0..8 {
                let expected = spec.normalize.apply(gray.at(x, y) as f32);
                assert_eq!(input.tensor.data()[y * 8 + x], expected);
            }
        }
        // 2 倍に拡大すると、奇数の列は隣との平均。最後の列は端を複製する
        let gray = plane(4, 4, |x, _| (x * 10) as u8);
        let input = line_input(&gray, &Rect::new(0, 0, 4, 4), false, &spec).unwrap();
        let row: Vec<f32> = input.tensor.data()[..8].to_vec();
        let expected: Vec<f32> = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 30.0]
            .iter()
            .map(|&p| spec.normalize.apply(p))
            .collect();
        assert_eq!(row, expected);
    }

    #[test]
    fn vertical_columns_are_rotated() {
        let spec = spec();
        // 幅 8・高さ 16 の列。回すと、列の上が左、列の右端が上になる
        let gray = plane(8, 16, |x, y| (x * 16 + y) as u8);
        let input = line_input(&gray, &Rect::new(0, 0, 8, 16), true, &spec).unwrap();
        assert_eq!(input.content_width, 16);
        assert_eq!(input.tensor.shape(), [1, 3, 8, 16]);
        for ry in 0..8 {
            for rx in 0..16 {
                let expected = spec.normalize.apply(gray.at(7 - ry, rx) as f32);
                assert_eq!(input.tensor.data()[ry * 16 + rx], expected, "({rx}, {ry})");
            }
        }
    }

    #[test]
    fn rectangles_are_clipped_to_the_image() {
        let spec = spec();
        let gray = plane(20, 10, |x, y| (x + y) as u8);
        let clipped = line_input(&gray, &Rect::new(1, 1, 19, 9), false, &spec).unwrap();
        let overflowing =
            line_input(&gray, &Rect::new(1, 1, u32::MAX, u32::MAX), false, &spec).unwrap();
        assert_eq!(clipped.tensor, overflowing.tensor);
        for rect in [
            Rect::new(20, 0, 1, 10),
            Rect::new(0, 10, 20, 1),
            Rect::new(3, 3, 0, 5),
        ] {
            assert!(line_input(&gray, &rect, false, &spec).is_none());
            assert!(line_input(&gray, &rect, true, &spec).is_none());
        }
        // 長い行は最大の幅に収める
        let gray = plane(1000, 8, |_, _| 0);
        let input = line_input(&gray, &Rect::new(0, 0, 1000, 8), false, &spec).unwrap();
        assert_eq!(input.content_width, spec.max_width);
        assert_eq!(input.tensor.shape()[3], spec.max_width);
    }
}
