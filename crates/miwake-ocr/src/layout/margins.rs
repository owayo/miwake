//! 行の前後の長い余白を切り詰め、横書きの行の上下に余白を含める。

use miwake_core::Rect;

use super::glyphs::band_ink;
use super::shapes::is_filled_surface;
use super::{GLYPH_FRAME_ASPECT, Lines};
use crate::binarize::Ink;
use crate::plane::{Plane, ink_bounds};
use crate::result::Direction;

/// 古典的な検出の横書きの行の枠の、上下それぞれに含める余白の上限の、広げる前の枠の高さに対する
/// 割合 (分子, 分母)。学習した検出の枠が字のまわりに持つ余白 (字の高さの 1〜2 割) に近い値
/// ([`include_row_margins`])。
const ROW_MARGIN: (u64, u64) = (1, 8);
/// 字形を確かめずに上下に余白を含める行の高さの下限。6〜7 画素の行は [`include_row_margins`] を参照。
const ROW_MARGIN_MIN_HEIGHT: u32 = 8;
/// 字が 1 つの行とみなす、行のインクの外接矩形の幅の、高さに対する割合の上限 (分子, 分母)。ほぼ
/// 正方形か、それより細い形 (上下に積んだ字を見分けるときと同じ上限)。全角の字が 2 つ並ぶ
/// 行は、ふつうこの上限を超える (16 px の「有償」のインクは 31×15 px で、幅が高さの 2.07 倍)。半角の
/// 2 字までの行は、超えないことが多い。字が 1 つの行には、上下の余白を含めない
/// ([`include_row_margins`])。
const ROW_MARGIN_GLYPH_ASPECT: (u64, u64) = (3, 2);

/// 行の前後の余白 (横書きは左右、縦書きは上下) を切り詰める。射影の行はページの幅いっぱい、列は
/// ページの高さいっぱいなので、そのまま縮尺すると、短い行が入力の最大の幅に押し込まれる。行の
/// あとに長い余白が続く入力は、行末の句読点も読み落としやすい。
///
/// インクの前後に行の太さ (横書きは高さ、縦書きは幅) の 1/4 (1 以上) を残し、捨てる長さが行の
/// 太さの 2 倍を超えるときだけ切り詰める。1 字の枠 (行が 1 つで、ページの行の向きの長さが、
/// もう一方の長さの 2 倍以下) はそのまま。
pub(super) fn trim_line_ends(binary: &Plane, mut rects: Vec<Rect>, vertical: bool) -> Vec<Rect> {
    // 矩形の (行の向きの始まり, 行の向きの長さ, 行の太さ)
    let along = |r: &Rect| {
        if vertical {
            (r.y, r.height, r.width)
        } else {
            (r.x, r.width, r.height)
        }
    };
    let (_, length, thickness) = along(&binary.bounds());
    if rects.len() == 1 && f64::from(length) <= f64::from(thickness) * f64::from(GLYPH_FRAME_ASPECT)
    {
        return rects;
    }
    for rect in &mut rects {
        let Some(area) = rect.intersection(&binary.bounds()) else {
            continue;
        };
        let ink = ink_bounds(binary, area);
        if ink.is_empty() {
            continue;
        }
        let (start, length, _) = along(&area);
        let (ink_start, ink_length, _) = along(&ink);
        // 残す余白と、切り詰めるかどうかは、画像に収める前の行の太さで決める
        let (_, _, thickness) = along(rect);
        let pad = (thickness / 4).max(1);
        let first = ink_start.saturating_sub(pad).max(start);
        let last = (ink_start + ink_length)
            .saturating_add(pad)
            .min(start + length);
        if length - (last - first) > thickness.saturating_mul(2) {
            if vertical {
                (rect.y, rect.height) = (first, last - first);
            } else {
                (rect.x, rect.width) = (first, last - first);
            }
        }
    }
    rects
}

/// 古典的な検出の横書きの行の枠に、上下の余白を含める。
///
/// 射影と連結成分の行の枠は、インクのある走査線だけの帯で、字の上下に余白が無い (左右は、
/// [`trim_line_ends`] が切り詰めるときも、行の高さの 1/4 を残す)。学習した検出の枠は、字の
/// まわりに余白を含む。余白の無い枠は、最上段の走査線がそのままモデルの入力の上端になり、
/// 小さい字を形の近い字に読み違えやすい (16 px の「償」を「價」)。
///
/// 自前の入力面を持たない横書きの行 ([`super::Candidate::normalized`] が `None`) を、上下に同じ数の
/// 走査線だけ広げる。
///
/// - 通常は高さ [`ROW_MARGIN_MIN_HEIGHT`] 以上の行に、枠の高さの [`ROW_MARGIN`] (端数は切り上げ)
///   まで。小さい字の行は、インクが字の画で、枠の上下の端まで届くときに限り、字形 ([`band_ink`])
///   も見る。高さ 6〜7 画素で字があれば 1 画素まで、高さ 10〜12 画素で字が 2 つ以上あり、インクが
///   外接矩形の半分以上を占めれば 4 画素まで。
/// - 広げるのは、枠のすぐ外から続く、枠の列の範囲に二値の画像 `binary` のインクが無い走査線だけ。
///   インクのある走査線の手前と、ページの端で止まる。上と下で数えて、少ないほうに合わせる。片側に
///   1 本も無ければ、広げない (下だけに余白のある入力は、余白の無い入力より読み違えが多い。上下が
///   同じ数なら、行の中心も動かない)。
/// - 左右は変えない。地の色で足すこともしない (実画面で測ると、地の色の帯を足した入力は、
///   読み違えが増えた)。
/// - 字が 1 つの行 (インクの外接矩形の幅が、高さの [`ROW_MARGIN_GLYPH_ASPECT`] まで) は、広げない。
///   1 枚に 1 字の画像で測ると、余白を含めた枠は、仮名と漢字の読み違えが増えた (英数字と記号は
///   減ったが、合計は増える)。インクの無い枠も、ここで戻る。
/// - ページと明暗が逆の面の帯 ([`is_filled_surface`]。`ink` が字の画のページだけ) は、広げない。
///   帯の上下の端は面の地で、字のインクではない (中の字は、面の中に余白を持つ)。広げると、面の
///   上下に、ページの地の帯が付く。
///
/// 行ごとに、広げる前の枠と二値の画像だけから決める (ほかの行の広げた枠は見ない)。上下に並ぶ
/// 2 行の間が狭いときは、どちらの枠も、間のインクの無い走査線を含む (枠が重なるのは、インクの無い
/// 走査線だけ)。候補の数と順、ルビ、色面から取り出したラベル、縦書きの行は変えない。
/// [`crate::diagnostics::LayoutInfo::lines`] も、広げた後の矩形にする。検出の各段の記録は変えない (広げる前の矩形は、
/// 左右を切り詰めた後のもので、色面のあるページの
/// [`PanelRefinement::before`](crate::diagnostics::PanelRefinement::before) のほかには残らない)。
pub(crate) fn include_row_margins(binary: &Plane, ink: Ink, lines: &mut Lines) {
    debug_assert_eq!(lines.layout.lines.len(), lines.candidates.len());
    for (candidate, line) in lines.candidates.iter_mut().zip(&mut lines.layout.lines) {
        if candidate.direction == Direction::Horizontal && candidate.normalized.is_none() {
            candidate.rect = with_row_margins(binary, ink, candidate.rect);
            *line = candidate.rect;
        }
    }
}

/// 行の枠 `rect` を、[`include_row_margins`] の決まりで上下に広げた矩形。広げないときは `rect`。
fn with_row_margins(binary: &Plane, ink: Ink, rect: Rect) -> Rect {
    if rect.height < 6 || !binary.bounds().contains(&rect) {
        return rect;
    }
    let small = if ink == Ink::Strokes && matches!(rect.height, 6 | 7 | 10..=12) {
        band_ink(binary, rect, Direction::Horizontal)
    } else {
        None
    };
    let inked = small.map_or_else(|| ink_bounds(binary, rect), |band| band.bounds);
    let (wide, tall) = ROW_MARGIN_GLYPH_ASPECT;
    if tall * u64::from(inked.width) <= wide * u64::from(inked.height) {
        return rect;
    }
    if ink == Ink::Strokes && is_filled_surface(binary, inked, Direction::Horizontal) {
        return rect;
    }
    let most = match small.filter(|band| band.bounds.height == rect.height) {
        // 先頭の 2 字が触れていても、残りに字形があればよい。点や縦線の並びは広げない。
        Some(band) if rect.height < ROW_MARGIN_MIN_HEIGHT && band.glyphs > 0 => 1,
        _ if rect.height < ROW_MARGIN_MIN_HEIGHT => return rect,
        // 画の密な小さい字は、上下 2 画素では余分な字を読みやすい。
        Some(band)
            if band.glyphs >= 2
                && 2 * band.pixels >= inked.width as usize * inked.height as usize =>
        {
            4
        }
        _ => {
            let (numerator, denominator) = ROW_MARGIN;
            (u64::from(rect.height) * numerator).div_ceil(denominator) as usize
        }
    };
    let xs = rect.x as usize..rect.right() as usize;
    let blank = |y: usize| !binary.row(y)[xs.clone()].contains(&0);
    let (top, bottom) = (rect.y as usize, rect.bottom() as usize);
    let above = (1..=most.min(top)).take_while(|&k| blank(top - k)).count();
    let below = (bottom..binary.height.min(bottom + most))
        .take_while(|&y| blank(y))
        .count();
    let margin = above.min(below) as u32;
    Rect::new(
        rect.x,
        rect.y - margin,
        rect.width,
        rect.height + 2 * margin,
    )
}

#[cfg(test)]
mod tests;
