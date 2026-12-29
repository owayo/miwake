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

/// 行の入力の幅の上限の、モデルが一度に受ける幅 ([`InputSpec::max_width`]) に対する倍率。
///
/// 配布しているモデルでは 8,192 画素で、縦横比がおよそ 170 の行まで縮めずに読む。これより長い行は、この
/// 幅に収める。細長い飾りや罫線を行として読むときの、時間とメモリの上限にもなる。
const LONGEST: usize = 4;

/// 高さ `crop_height`・幅 `crop_width` の行画像を縮尺したときの、内容の幅と入力の幅。どちらかが 0 なら
/// `None`。
///
/// モデルが一度に受ける幅に収まる行は、[`InputSpec::content_width`] と [`InputSpec::input_width`] の
/// とおり。収まらない行は、横だけを縮めずに自然な幅のままにし ([`LONGEST`] 倍まで)、窓に分けて読む
/// ([`crate::long_line`])。
pub(crate) fn line_width(
    spec: &InputSpec,
    crop_width: usize,
    crop_height: usize,
) -> Option<(usize, usize)> {
    let content = spec.content_width(crop_width, crop_height)?;
    if content < spec.max_width {
        return Some((content, spec.input_width(content)));
    }
    let scale = spec.height as f32 / crop_height as f32;
    let natural = (crop_width as f32 * scale).round() as usize;
    let content = natural.clamp(spec.max_width, spec.max_width * LONGEST);
    Some((content, content.next_multiple_of(spec.width_multiple)))
}

/// 横書きの指定領域で、上下に同じ地が広く残るときだけ、拡縮する範囲を狭める。
/// `rect` は画像内に収まることを呼び出し側で確認済み。返す行の座標は変えない。
pub(crate) fn trim_row_margins(gray: &Plane, rect: Rect) -> Rect {
    let h = rect.height;
    // 1 字に近い枠や、上下から 1/12 ずつ取れない小さな枠はそのまま読む。
    if h < 12 || rect.width / 2 < h {
        return rect;
    }
    let row = |y: u32| &gray.row((rect.y + y) as usize)[rect.x as usize..rect.right() as usize];
    // 上下各 1/5 の全画素が同じ明るさの範囲にあること。緩やかな濃淡を許し、
    // 端に文字の一部や枠線があれば詰めない。
    let mut low = u8::MAX;
    let mut high = u8::MIN;
    for y in 0..h.div_ceil(5) {
        for &v in row(y).iter().chain(row(h - 1 - y)) {
            low = low.min(v);
            high = high.max(v);
            if high - low > 24 {
                return rect;
            }
        }
    }
    // 中央に横棒や点しかない行を避ける。上下両方に、地と区別できる画が要る。
    for y in [h / 3, h - 1 - h / 3] {
        if !row(y)
            .iter()
            .any(|&v| v.saturating_sub(high) >= 64 || low.saturating_sub(v) >= 64)
        {
            return rect;
        }
    }
    // 詰めた後も入力の高さの 1/8 以上の余白を上下に残す。
    let trim = h / 12;
    Rect::new(rect.x, rect.y + trim, rect.width, h - 2 * trim)
}

/// グレー `gray` の矩形 `rect` を入力にする。`vertical` なら 90° 回す。矩形が画像に重ならなければ
/// `None`。
pub(crate) fn line_input(
    gray: &Plane,
    rect: &Rect,
    vertical: bool,
    spec: &InputSpec,
) -> Option<LineInput> {
    let area = rect.intersection(&gray.bounds())?;
    let (x0, y0) = (area.x as usize, area.y as usize);
    let (raw_w, raw_h) = (area.width as usize, area.height as usize);
    let (crop_w, crop_h) = if vertical {
        (raw_h, raw_w)
    } else {
        (raw_w, raw_h)
    };
    let (content_width, width) = line_width(spec, crop_w, crop_h)?;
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
    use crate::testutil::{plane, tiny_model};

    fn spec() -> InputSpec {
        tiny_model().meta().recognition().unwrap().input.clone()
    }

    #[test]
    fn wide_margins_are_trimmed_inside_the_given_row_on_light_and_dark_backgrounds() {
        let rect = Rect::new(4, 3, 64, 24);
        for background in [0, 255] {
            let page = plane(72, 30, |x, y| {
                let outside = !(4..68).contains(&x) || !(3..27).contains(&y);
                if outside || ((8..22).contains(&y) && x % 8 == 5) {
                    255 - background
                } else {
                    background
                }
            });
            assert_eq!(trim_row_margins(&page, rect), Rect::new(4, 5, 64, 20));
        }
    }

    #[test]
    fn keep_tight_noisy_faint_or_ambiguous_rows_intact() {
        let rect = Rect::new(0, 0, 64, 24);
        for (top, bottom, ink, speck) in [
            (4, 19, 0, None),
            (5, 20, 0, None),
            (5, 19, 0, Some((63, 23))),
            (5, 19, 200, None),
            (11, 13, 0, None),
            (5, 12, 0, None),
            (5, 19, 255, None),
        ] {
            let page = plane(64, 24, |x, y| {
                if ((top..bottom).contains(&y) && x % 8 == 3) || speck == Some((x, y)) {
                    ink
                } else {
                    255
                }
            });
            assert_eq!(trim_row_margins(&page, rect), rect);
        }
        for (w, h) in [(24, 24), (64, 11)] {
            let rect = Rect::new(0, 0, w, h);
            let page = plane(w as usize, h as usize, |_, y| {
                if (h / 4..h - h / 4).contains(&(y as u32)) {
                    0
                } else {
                    255
                }
            });
            assert_eq!(trim_row_margins(&page, rect), rect);
        }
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
    }

    #[test]
    fn long_lines_keep_their_width_up_to_four_times_the_model_width() {
        let spec = spec();
        assert_eq!(
            (spec.height, spec.max_width, spec.width_multiple),
            (8, 64, 8)
        );
        let gray = plane(1000, 8, |x, _| (x % 251) as u8);
        // (矩形の幅, 内容の幅, 入力の幅)。高さがモデルと同じなので、縮めなければ矩形の幅のまま
        for (width, content, input) in [
            (63, 63, 64),
            (64, 64, 64),
            (65, 65, 72),
            (200, 200, 200),
            (256, 256, 256),
            (257, 256, 256),
            (1000, 256, 256),
        ] {
            let rect = Rect::new(0, 0, width, 8);
            let line = line_input(&gray, &rect, false, &spec).unwrap();
            assert_eq!(line.content_width, content, "{width}");
            assert_eq!(line.tensor.shape(), [1, 3, 8, input], "{width}");
            if width <= 256 {
                let row = &line.tensor.data()[..input];
                let want = (0..content).map(|x| spec.normalize.apply((x % 251) as f32));
                assert!(row[..content].iter().copied().eq(want), "{width}");
                assert!(
                    row[content..].iter().all(|&v| v == spec.pad_value),
                    "{width}"
                );
            }
        }
    }
}
