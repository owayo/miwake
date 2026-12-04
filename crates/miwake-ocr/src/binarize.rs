//! 暗い背景の反転と二値化。二値の画像は 0 が前景 (文字)、255 が背景。

use crate::diagnostics::{Binarization, BinarizeMethod, Inversion};
use crate::plane::Plane;

/// Otsu のしきい値。この値以下が暗い側。
pub(crate) fn otsu_threshold(gray: &Plane) -> u8 {
    let mut histogram = [0u64; 256];
    for &v in &gray.data {
        histogram[v as usize] += 1;
    }
    let total = gray.data.len() as f64;
    let mut sum_total = 0.0;
    for (i, &count) in histogram.iter().enumerate() {
        sum_total += i as f64 * count as f64;
    }
    let mut sum_bg = 0.0;
    let mut weight_bg = 0.0;
    let mut max_variance = 0.0;
    let mut best = 0u8;
    for (i, &count) in histogram.iter().enumerate() {
        weight_bg += count as f64;
        if weight_bg == 0.0 {
            continue;
        }
        let weight_fg = total - weight_bg;
        if weight_fg == 0.0 {
            break;
        }
        sum_bg += i as f64 * count as f64;
        let mean_bg = sum_bg / weight_bg;
        let mean_fg = (sum_total - sum_bg) / weight_fg;
        let variance = weight_bg * weight_fg * (mean_bg - mean_fg).powi(2);
        if variance > max_variance {
            max_variance = variance;
            best = i as u8;
        }
    }
    best
}

/// 余白のある、または複数行の、暗い地に明るい文字の画像を反転する。
///
/// 画像の大半 (6 割以上) と縁 (4 分の 3 以上) が Otsu の暗い側にあり、明るい画素が左右に広がって
/// いない (左右の余白が高さの 2 倍より広い) か、明るい文字の行が複数あるときに反転する。灰色の紙の
/// 暗い文字や、白い紙を囲む黒い枠は反転しない。
pub(crate) fn invert_padded_dark_background(gray: &mut Plane) -> Inversion {
    let (h, w) = (gray.height, gray.width);
    let threshold = otsu_threshold(gray);
    let dark = gray.data.iter().filter(|&&v| v <= threshold).count();
    let mut inversion = Inversion {
        threshold,
        dark_fraction: if gray.data.is_empty() {
            0.0
        } else {
            dark as f64 / gray.data.len() as f64
        },
        inverted: false,
    };
    if (dark as f64) < gray.data.len() as f64 * 0.6 {
        return inversion;
    }
    let mut left = w;
    let mut right = 0;
    for y in 0..h {
        for (x, &v) in gray.row(y).iter().enumerate() {
            if v > threshold {
                left = left.min(x);
                right = right.max(x + 1);
            }
        }
    }
    if left >= right {
        return inversion;
    }
    if w - (right - left) <= h.saturating_mul(2) && !has_multiple_text_rows(gray, threshold, true) {
        return inversion;
    }
    let mut border = 0usize;
    let mut dark_border = 0usize;
    for x in 0..w {
        border += 1;
        dark_border += usize::from(gray.at(x, 0) <= threshold);
        if h > 1 {
            border += 1;
            dark_border += usize::from(gray.at(x, h - 1) <= threshold);
        }
    }
    for y in 1..h.saturating_sub(1) {
        border += 1;
        dark_border += usize::from(gray.at(0, y) <= threshold);
        if w > 1 {
            border += 1;
            dark_border += usize::from(gray.at(w - 1, y) <= threshold);
        }
    }
    if (dark_border as f64) >= border as f64 * 0.75 {
        for v in &mut gray.data {
            *v = 255 - *v;
        }
        inversion.inverted = true;
    }
    inversion
}

/// 文字の行が複数あるか。前景の帯 (前景が幅の 1% 以上ある行の連なり) の多くに、左右に離れた
/// 3 つ以上のインクの塊があれば真。1 字の離れた画は数えない。
///
/// `bright` が真なら `threshold` より明るい画素、偽なら `threshold` 以下の画素が前景。
pub(crate) fn has_multiple_text_rows(gray: &Plane, threshold: u8, bright: bool) -> bool {
    let (height, width) = (gray.height, gray.width);
    let minimum = (width / 100).max(1);
    let foreground = |v: u8| {
        if bright {
            v > threshold
        } else {
            v <= threshold
        }
    };
    let mut columns = vec![false; width];
    let mut bands = 0;
    let mut text_bands = 0;
    let mut in_band = false;
    for y in 0..=height {
        let has_ink = y < height
            && gray
                .row(y)
                .iter()
                .filter(|&&v| foreground(v))
                .take(minimum)
                .count()
                == minimum;
        if has_ink {
            in_band = true;
            for (column, &v) in columns.iter_mut().zip(gray.row(y)) {
                *column |= foreground(v);
            }
        } else if in_band {
            bands += 1;
            let groups = columns
                .iter()
                .fold((0, false), |(n, previous), &ink| {
                    (n + usize::from(ink && !previous), ink)
                })
                .0;
            text_bands += usize::from(groups >= 3);
            columns.fill(false);
            in_band = false;
        }
    }
    text_bands >= 2 && text_bands * 2 > bands
}

/// しきい値以下を前景 (0)、それより明るい画素を背景 (255) にする。
fn binarize_at(gray: &Plane, threshold: u8) -> Plane {
    gray.map(|v| if v <= threshold { 0 } else { 255 })
}

/// Sauvola の局所的な二値化。`window` は窓の一辺、`k` は感度。窓は画像の端で切り詰める。
fn sauvola(gray: &Plane, window: usize, k: f32) -> Plane {
    let (h, w) = (gray.height, gray.width);
    let half = (window / 2) as i64;
    // 積分画像 (上と左に 0 の行と列を足す)
    let iw = w + 1;
    let mut integral = vec![0i64; (h + 1) * iw];
    let mut integral_sq = vec![0i64; (h + 1) * iw];
    for y in 0..h {
        let mut row_sum = 0i64;
        let mut row_sum_sq = 0i64;
        for x in 0..w {
            let v = gray.at(x, y) as i64;
            row_sum += v;
            row_sum_sq += v * v;
            integral[(y + 1) * iw + x + 1] = integral[y * iw + x + 1] + row_sum;
            integral_sq[(y + 1) * iw + x + 1] = integral_sq[y * iw + x + 1] + row_sum_sq;
        }
    }
    let mut out = vec![0u8; h * w];
    for y in 0..h {
        let y1 = (y as i64 - half).max(0) as usize;
        let y2 = ((y as i64 + half) as usize).min(h - 1);
        for x in 0..w {
            let x1 = (x as i64 - half).max(0) as usize;
            let x2 = ((x as i64 + half) as usize).min(w - 1);
            let count = ((y2 - y1 + 1) * (x2 - x1 + 1)) as f32;
            let sum = integral[(y2 + 1) * iw + x2 + 1]
                - integral[y1 * iw + x2 + 1]
                - integral[(y2 + 1) * iw + x1]
                + integral[y1 * iw + x1];
            let sum_sq = integral_sq[(y2 + 1) * iw + x2 + 1]
                - integral_sq[y1 * iw + x2 + 1]
                - integral_sq[(y2 + 1) * iw + x1]
                + integral_sq[y1 * iw + x1];
            let mean = sum as f32 / count;
            let variance = (sum_sq as f32 / count) - mean * mean;
            let std = variance.max(0.0).sqrt();
            let threshold = mean * (1.0 + k * (std / 128.0 - 1.0));
            out[y * w + x] = if (gray.at(x, y) as f32) < threshold {
                0
            } else {
                255
            };
        }
    }
    Plane::from_vec(w, h, out)
}

/// 二値化する。Otsu の前景の割合が 1% 以上 60% 未満ならその結果を、それ以外は Sauvola (窓 15、
/// k = 0.2) を使う。
pub(crate) fn binarize_adaptive(gray: &Plane) -> (Plane, Binarization) {
    let threshold = otsu_threshold(gray);
    let otsu = binarize_at(gray, threshold);
    let foreground = otsu.data.iter().filter(|&&v| v == 0).count();
    let foreground_ratio = foreground as f32 / otsu.data.len() as f32;
    let sauvola_needed = !(0.01..0.60).contains(&foreground_ratio);
    let binarization = Binarization {
        threshold,
        foreground_ratio,
        method: if sauvola_needed {
            BinarizeMethod::Sauvola
        } else {
            BinarizeMethod::Otsu
        },
    };
    if sauvola_needed {
        (sauvola(gray, 15, 0.2), binarization)
    } else {
        (otsu, binarization)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn otsu_splits_two_levels_at_the_darker_one() {
        let p = plane(10, 4, |x, _| if x < 3 { 40 } else { 200 });
        assert_eq!(otsu_threshold(&p), 40);
        // 1 色だけなら 0
        assert_eq!(otsu_threshold(&plane(3, 3, |_, _| 77)), 0);
    }

    #[test]
    fn dark_background_is_inverted_before_binarization() {
        let mut gray = plane(80, 24, |x, y| {
            if (6..18).contains(&y) && (8..28).contains(&x) {
                230
            } else {
                24
            }
        });
        let inversion = invert_padded_dark_background(&mut gray);
        assert!(inversion.inverted);
        assert_eq!(gray.at(0, 0), 231);
        assert_eq!(gray.at(12, 10), 25);
        let (binary, b) = binarize_adaptive(&gray);
        assert_eq!(b.method, BinarizeMethod::Otsu);
        assert_eq!(binary.at(0, 0), 255);
        assert_eq!(binary.at(12, 10), 0);
    }

    #[test]
    fn dark_paper_with_darker_text_keeps_its_polarity() {
        let mut gray = plane(80, 24, |x, y| {
            if (6..18).contains(&y) && (8..28).contains(&x) {
                0
            } else {
                90
            }
        });
        let original = gray.clone();
        assert!(!invert_padded_dark_background(&mut gray).inverted);
        assert_eq!(gray, original);
    }

    #[test]
    fn rows_of_separated_ink_count_as_text_rows() {
        // 3 つの塊の帯が 2 つ
        let rows = plane(60, 20, |x, y| {
            u8::from(!(((2..6).contains(&y) || (12..16).contains(&y)) && x % 20 < 5)) * 255
        });
        assert!(has_multiple_text_rows(&rows, 0, false));
        // 帯が 1 つなら偽
        let one = plane(60, 20, |x, y| {
            u8::from(!((2..6).contains(&y) && x % 20 < 5)) * 255
        });
        assert!(!has_multiple_text_rows(&one, 0, false));
    }

    #[test]
    fn sparse_ink_falls_back_to_sauvola() {
        let p = plane(200, 100, |x, y| if x == 50 && y == 50 { 0 } else { 255 });
        let (binary, b) = binarize_adaptive(&p);
        assert_eq!(b.method, BinarizeMethod::Sauvola);
        assert!(b.foreground_ratio < 0.01);
        assert_eq!(binary.at(50, 50), 0);
        assert_eq!(binary.at(0, 0), 255);
    }
}
