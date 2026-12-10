//! 暗い背景の反転と二値化。二値の画像は 0 が前景 (文字)、255 が背景。

use crate::diagnostics::{Binarization, BinarizeMethod, Inversion};
use crate::plane::Plane;
use crate::profile::has_multiple_text_rows;

/// 二値の画像の前景 (インク) が表すもの。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ink {
    /// 文字の画。
    Strokes,
    /// 明るい文字のまわりの縁。暗い地のページを反転しなかったときは、局所のしきい値が、文字に近い
    /// 地を前景にする (文字の画は抜ける)。
    Rims,
}

impl Binarization {
    /// 二値の画像のインクが表すもの。Otsu の暗い側が 6 割以上のまま二値化したページは、縁になる。
    pub(crate) fn ink(&self) -> Ink {
        if self.foreground_ratio >= 0.6 {
            Ink::Rims
        } else {
            Ink::Strokes
        }
    }
}

/// Otsu のしきい値。この値以下が暗い側。
pub(crate) fn otsu_threshold(histogram: &[usize; 256], pixels: usize) -> u8 {
    let total = pixels as f64;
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

/// 余白のある、または複数行の、暗い地に明るい文字の画像か。`threshold` は Otsu のしきい値、`dark` は
/// その暗い側の画素の数。
///
/// 画像の大半 (6 割以上) と縁 (4 分の 3 以上) が Otsu の暗い側にあり、明るい画素が左右に広がって
/// いない (左右の余白が高さの 2 倍より広い) か、明るい文字の行が複数あれば真。灰色の紙の暗い文字や、
/// 白い紙を囲む黒い枠は偽。
fn is_padded_dark_background(gray: &Plane, threshold: u8, dark: usize) -> bool {
    let (h, w) = (gray.height, gray.width);
    if dark == gray.data.len() || (dark as f64) < gray.data.len() as f64 * 0.6 {
        return false;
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
        return false;
    }
    if w - (right - left) <= h.saturating_mul(2) && !has_multiple_text_rows(gray, |v| v > threshold)
    {
        return false;
    }
    has_dark_border(gray, threshold)
}

/// 明るい地に、地より明るい文字の画像か。`threshold` と `foreground_ratio` はいまの Otsu のしきい値と
/// その暗い側の割合、`binary` はその二値の画像。
///
/// 余白の狭い 1 行の白い文字は [`is_padded_dark_background`] から外れ、Sauvola では紙だけが残る。
/// 二値の画像に前景が無く、輝度の下半分が空で、縁と面積の大半を地が占めるときだけ真。
fn is_pale_text_on_light(
    gray: &Plane,
    histogram: &[usize; 256],
    threshold: u8,
    foreground_ratio: f32,
    binary: &Plane,
) -> bool {
    (0.60..=0.99).contains(&foreground_ratio)
        && threshold >= 128
        && !binary.data.contains(&0)
        && has_pale_contrast(histogram)
        && has_dark_border(gray, threshold)
}

/// 画素の明暗を反転する。値ごとの画素の数 `histogram` も、反転した画素のものにする。
fn invert(gray: &mut Plane, histogram: &mut [usize; 256]) {
    for v in &mut gray.data {
        *v = 255 - *v;
    }
    histogram.reverse();
}

/// 縁の画素の 4 分の 3 以上が、しきい値以下 (暗い側) か。
fn has_dark_border(gray: &Plane, threshold: u8) -> bool {
    let (h, w) = (gray.height, gray.width);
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
    (dark_border as f64) >= border as f64 * 0.75
}

/// しきい値以下を前景 (0)、それより明るい画素を背景 (255) にする。
fn binarize_at(gray: &Plane, threshold: u8) -> Plane {
    gray.map(|v| if v <= threshold { 0 } else { 255 })
}

/// 全画素が明るい側にあり、丸め誤差だけでは説明できない輝度差があるか。
fn has_pale_contrast(histogram: &[usize; 256]) -> bool {
    histogram
        .iter()
        .position(|&n| n != 0)
        .is_some_and(|low| low >= 128 && histogram.iter().skip(low + 8).any(|&n| n != 0))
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

/// 暗い背景の反転と二値化。反転したときは `gray` の画素も反転する。
///
/// Otsu のしきい値を求め、暗い地の画像 ([`is_padded_dark_background`]) なら反転してしきい値を
/// 求め直し、二値化する。まだ反転していなければ、明るい地の明るい文字 ([`is_pale_text_on_light`]) を
/// 確かめ、当たれば反転して Otsu で二値化し直す。[`Inversion`] のしきい値と暗い側の割合は、どちらの
/// 反転でも、最初に求めた値。反転の判定と二値化で、画素のヒストグラムを共用する。
pub(crate) fn binarize_page(gray: &mut Plane) -> (Inversion, Plane, Binarization) {
    let mut histogram = [0usize; 256];
    for &v in &gray.data {
        histogram[v as usize] += 1;
    }
    let pixels = gray.data.len();
    let split = |bins: &[usize; 256]| {
        let threshold = otsu_threshold(bins, pixels);
        (
            threshold,
            bins[..=usize::from(threshold)].iter().sum::<usize>(),
        )
    };
    let (mut threshold, mut foreground) = split(&histogram);
    let mut inversion = Inversion {
        threshold,
        dark_fraction: if pixels == 0 {
            0.0
        } else {
            foreground as f64 / pixels as f64
        },
        inverted: false,
    };
    if is_padded_dark_background(gray, threshold, foreground) {
        invert(gray, &mut histogram);
        inversion.inverted = true;
        (threshold, foreground) = split(&histogram);
    }
    let foreground_ratio = foreground as f32 / pixels as f32;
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
    let binary = if !sauvola_needed {
        binarize_at(gray, threshold)
    } else if gray
        .data
        .first()
        .is_some_and(|&v| histogram[v as usize] == pixels)
    {
        // 単色なら局所窓の分散は 0。どの画素も Sauvola のしきい値 (平均 × 0.8) を下回らない。
        Plane::from_vec(gray.width, gray.height, vec![255; pixels])
    } else {
        sauvola(gray, 15, 0.2)
    };
    // 反対の極性で文字を探すのは、まだ反転していないときだけ
    if !inversion.inverted
        && is_pale_text_on_light(gray, &histogram, threshold, foreground_ratio, &binary)
    {
        invert(gray, &mut histogram);
        inversion.inverted = true;
        let (threshold, foreground) = split(&histogram);
        let recovered = Binarization {
            threshold,
            foreground_ratio: foreground as f32 / pixels as f32,
            method: BinarizeMethod::Otsu,
        };
        return (inversion, binarize_at(gray, threshold), recovered);
    }
    (inversion, binary, binarization)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::plane;

    #[test]
    fn otsu_splits_two_levels_at_the_darker_one() {
        let mut p = plane(10, 4, |x, _| if x < 3 { 40 } else { 200 });
        assert_eq!(binarize_page(&mut p).0.threshold, 40);
    }

    #[test]
    fn uniform_pages_match_sauvola_at_every_intensity() {
        for value in 0..=255 {
            let mut p = plane(17, 16, |_, _| value);
            let reference = sauvola(&p, 15, 0.2);
            let (inversion, binary, b) = binarize_page(&mut p);
            assert_eq!(inversion.threshold, 0);
            assert!(!inversion.inverted);
            assert_eq!(b.method, BinarizeMethod::Sauvola);
            assert_eq!(binary, reference);
        }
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
        let (inversion, binary, b) = binarize_page(&mut gray);
        assert!(inversion.inverted);
        assert_eq!(gray.at(0, 0), 231);
        assert_eq!(gray.at(12, 10), 25);
        assert_eq!((inversion.threshold, b.threshold), (24, 25));
        assert_eq!(b.method, BinarizeMethod::Otsu);
        assert_eq!(binary.at(0, 0), 255);
        assert_eq!(binary.at(12, 10), 0);
    }

    #[test]
    fn pale_single_line_is_recovered_only_when_the_background_has_contrast() {
        // 1 行で左右の余白の合計が高さの 2 倍に満たない。背景も文字も明るい。
        let block = |x, y| (5..18).contains(&y) && (8..86).contains(&x) && x % 13 < 3;
        for (paper, ink, expected) in [(185, 250, true), (185, 187, false), (185, 185, false)] {
            let mut gray = plane(96, 24, |x, y| if block(x, y) { ink } else { paper });
            let (inversion, binary, _) = binarize_page(&mut gray);
            assert_eq!(inversion.inverted, expected);
            assert_eq!(binary.at(0, 0), 255);
            assert_eq!(binary.at(14, 8), if expected { 0 } else { 255 });
        }
    }

    #[test]
    fn the_inversion_record_keeps_the_first_threshold() {
        let otsu = |threshold, foreground_ratio| Binarization {
            threshold,
            foreground_ratio,
            method: BinarizeMethod::Otsu,
        };
        // 暗い地の反転。反転の記録は反転の前のしきい値と暗い側の割合、二値化の記録は反転の後のもの
        let mut gray = plane(80, 24, |x, y| {
            if (6..18).contains(&y) && (8..28).contains(&x) {
                230
            } else {
                24
            }
        });
        let (inversion, _, b) = binarize_page(&mut gray);
        assert_eq!(
            inversion,
            Inversion {
                threshold: 24,
                dark_fraction: 1680.0 / 1920.0,
                inverted: true
            }
        );
        assert_eq!(b, otsu(25, 240.0 / 1920.0));
        // 明るい地の明るい文字の反転でも、反転の記録は最初の値のまま。二値化の記録は、反転した
        // 画素で求め直したしきい値
        let mut gray = plane(96, 24, |x, y| {
            if (5..18).contains(&y) && (8..86).contains(&x) && x % 13 < 3 {
                250
            } else {
                185
            }
        });
        let (inversion, binary, b) = binarize_page(&mut gray);
        assert_eq!(
            inversion,
            Inversion {
                threshold: 185,
                dark_fraction: 2070.0 / 2304.0,
                inverted: true
            }
        );
        assert_eq!(b, otsu(5, 234.0 / 2304.0));
        assert_eq!((gray.at(0, 0), gray.at(14, 8)), (70, 5));
        assert_eq!(binary.data.iter().filter(|&&v| v == 0).count(), 234);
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
        assert!(!binarize_page(&mut gray).0.inverted);
        assert_eq!(gray, original);
    }

    #[test]
    fn sparse_ink_falls_back_to_sauvola() {
        let mut p = plane(200, 100, |x, y| if x == 50 && y == 50 { 0 } else { 255 });
        let (_, binary, b) = binarize_page(&mut p);
        assert_eq!(b.method, BinarizeMethod::Sauvola);
        assert!(b.foreground_ratio < 0.01);
        assert_eq!(binary.at(50, 50), 0);
        assert_eq!(binary.at(0, 0), 255);
    }
}
