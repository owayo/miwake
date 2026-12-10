//! 面の、ラベルにする前のインクと、その射影の行。
//!
//! ページの行は、二値の画像の射影の行 (ラベルにならない罫線・点・絵も含む) のインクの範囲で、ルビの
//! 親子を決める。面の中でも同じ材料で決めるために、検出器が面の地と分けた画素と、面をページとして
//! 二値にしたときのインク ([`page_ink`]) を、ラベルとは別に持つ。

use std::ops::Range;

use miwake_core::Rect;
use miwake_ops::components::Labels;

use crate::binarize::{Ink, binarize_page};
use crate::plane::Plane;
use crate::profile::{runs, upper_median};

/// 面 (帯の中の矩形 `panel`。番号 `id` の成分の外接矩形) の中の位置が、面の地の内側か (行か列の
/// どちらかで、成分の画素にはさまれているか) を返す関数。座標は面の左上が原点。
///
/// 面の辺まで届く罫や印 (見出しの右から右辺までの横罫など) は、辺の側に地が無いので、片方の向きで
/// だけはさまれる。どちらの向きでもはさまれない、角の丸みの外や面の縁の枠は、面の外 (ページの地) と
/// して入れない。隣り合う 2 つの辺に届く角の印 (札など) も、角の丸みの外と分けられないので入らない。
pub(super) fn enclosure(surfaces: &Labels, id: u32, panel: Rect) -> impl Fn(usize, usize) -> bool {
    let (left, top) = (panel.x as usize, panel.y as usize);
    let (width, height) = (panel.width as usize, panel.height as usize);
    // 行ごと・列ごとの、成分の画素の最初から最後までの範囲
    let mut rows = vec![width..0; height];
    let mut cols = vec![height..0; width];
    for (y, row) in rows.iter_mut().enumerate() {
        for (x, &s) in surfaces.row((top + y) as u32)[left..left + width]
            .iter()
            .enumerate()
        {
            if s == id {
                row.start = row.start.min(x);
                row.end = x + 1;
                cols[x].start = cols[x].start.min(y);
                cols[x].end = y + 1;
            }
        }
    }
    move |x, y| rows[y].contains(&x) || cols[x].contains(&y)
}

/// 面 (`width` × `height`、面の左上が原点) を、面の地がページの地のページとして二値にしたとき
/// ([`binarize_page`]) のインク。`luma` は輝度 (ページのグレーと同じ値)、`inside` は面の地の内側か
/// ([`enclosure`])、`ground` は地の輝度、`light_text` は字が地より明るい面か。
///
/// 色のついた印 (黄色い点など) は、ラベルを探すときの面 (RGB の最小や最大) では地に近くても、輝度で
/// ページの二値化に見える。字が明るい面は、明暗を反転して暗い字のページとして二値にする (ページの反転の
/// 判定に頼らない)。面の外と、字と逆の側の画素 (字が明るい面の、地より暗い画素など) は、地の輝度で
/// 埋める。それでもページの判定が明暗を反転したときと、インクが字の縁になるとき (字の側の画素が面の
/// 大半) は、何も返さない。
pub(super) fn page_ink(
    width: usize,
    height: usize,
    luma: impl Fn(usize, usize) -> u8,
    inside: impl Fn(usize, usize) -> bool,
    ground: u8,
    light_text: bool,
) -> Vec<bool> {
    // 字の側を暗くした値
    let toward_text = |v: u8| if light_text { 255 - v } else { v };
    let ground = toward_text(ground);
    let data = (0..height)
        .flat_map(|y| (0..width).map(move |x| (x, y)))
        .map(|(x, y)| {
            if inside(x, y) {
                toward_text(luma(x, y)).min(ground)
            } else {
                ground
            }
        })
        .collect();
    let mut gray = Plane::from_vec(width, height, data);
    let (inversion, binary, binarization) = binarize_page(&mut gray);
    if inversion.inverted || binarization.ink() == Ink::Rims {
        return vec![false; width * height];
    }
    binary.data.iter().map(|&v| v == 0).collect()
}

/// 面の、ラベルにする前のインク (検出器が面の地と分けた画素と、ページの二値化に見える画素)。`area` は
/// ページの座標。
pub(super) struct PanelInk {
    area: Rect,
    bits: Vec<bool>,
}

impl PanelInk {
    /// `area` (ページの座標) の画素ごとの、インクかどうか。`ink(x, y)` の座標は `area` の左上が原点。
    pub(super) fn new(area: Rect, ink: impl Fn(usize, usize) -> bool) -> PanelInk {
        let (width, height) = (area.width as usize, area.height as usize);
        let bits = (0..height)
            .flat_map(|y| (0..width).map(move |x| (x, y)))
            .map(|(x, y)| ink(x, y))
            .collect();
        PanelInk { area, bits }
    }
}

/// インク `ink` の射影の行ごとの、インクの範囲 (ページの座標)。上から順。`excluded` (ページの座標) の
/// 中の画素は数えない。
///
/// 行の分け方は、ページの横書きの行の射影 (`layout` の `lines_by_projection`) と同じ。行の画素の数は
/// 面の幅の 1% (1 以上) で打ち切って数え、全部の行を横切る細い縦罫の分 (いちばん少ない行の数が下限に
/// 満たないとき、その数) は、行を広げる根拠にしない。数が `min(下限, その数 + 3)` 以上の行の連なりを芯に、
/// 芯の上下に、芯の高さの 1/3 (2〜8 行) まで、縦罫の分より多いインクの行を広げる。重なるか接する行は
/// まとめる。2 行以上で、下限に届く行が 2 つ続くか、字の幅のインクの並びがある行だけを残し、
/// 短い行 (面の高さの 1/50 と行の高さの中央値の半分の小さい方 (どちらも 2 以上) より低い行) を捨てる。
///
/// 行のインクの範囲は、行の中の数える画素の外接矩形 (縦罫やラベルにならないインクも含む)。
pub(super) fn ink_rows(ink: &PanelInk, excluded: &[Rect]) -> Vec<Rect> {
    let (w, h) = (ink.area.width as usize, ink.area.height as usize);
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let mut bits = ink.bits.clone();
    for rect in excluded.iter().filter_map(|r| r.intersection(&ink.area)) {
        let (left, top) = (
            (rect.x - ink.area.x) as usize,
            (rect.y - ink.area.y) as usize,
        );
        for y in top..top + rect.height as usize {
            bits[y * w + left..y * w + left + rect.width as usize].fill(false);
        }
    }
    let at = |x: usize, y: usize| bits[y * w + x];
    let minimum = (w as f32 * 0.01).max(1.0) as usize;
    let counts: Vec<usize> = (0..h)
        .map(|y| {
            bits[y * w..(y + 1) * w]
                .iter()
                .filter(|&&b| b)
                .take(minimum)
                .count()
        })
        .collect();
    let floor = counts
        .iter()
        .min()
        .copied()
        .filter(|&n| n < minimum)
        .unwrap_or(0);
    let seed = minimum.min(floor + 3);
    let mut bands: Vec<Range<usize>> = Vec::new();
    for core in runs(0..h, 0, |y| counts[y] >= seed) {
        let reach = (core.len() / 3).clamp(2, 8);
        let above = counts[..core.start]
            .iter()
            .rev()
            .take(reach)
            .take_while(|&&n| n > floor)
            .count();
        let below = counts[core.end..]
            .iter()
            .take(reach)
            .take_while(|&&n| n > floor)
            .count();
        let band = core.start - above..core.end + below;
        if let Some(last) = bands.last_mut()
            && band.start <= last.end
        {
            last.end = last.end.max(band.end);
        } else {
            bands.push(band);
        }
    }
    // 離れた縦罫と小さな記号を合わせて、横に長い字の並びと数えない
    let spans_text_width = |rows: &Range<usize>| {
        runs(0..w, rows.len(), |x| rows.clone().any(|y| at(x, y)))
            .any(|span| span.len() > rows.len())
    };
    bands.retain(|rows| {
        rows.len() >= 2
            && (counts[rows.clone()]
                .windows(2)
                .any(|pair| pair == [minimum, minimum])
                || spans_text_width(rows))
    });
    let mut heights: Vec<usize> = bands.iter().map(|rows| rows.len()).collect();
    if let Some(median) = upper_median(&mut heights) {
        let shortest = (h / 50).max(2).min((median / 2).max(2));
        bands.retain(|rows| rows.len() >= shortest);
    }
    bands
        .into_iter()
        .filter_map(|rows| {
            let ys: Vec<usize> = rows.clone().filter(|&y| counts[y] > 0).collect();
            let (&top, &bottom) = (ys.first()?, ys.last()?);
            let xs = (0..w).filter(|&x| rows.clone().any(|y| at(x, y)));
            let (left, right) = xs.fold((w, 0), |(l, r), x| (l.min(x), r.max(x + 1)));
            Some(Rect::new(
                ink.area.x + left as u32,
                ink.area.y + top as u32,
                (right - left) as u32,
                (bottom + 1 - top) as u32,
            ))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 幅 400・高さ 60 の面 (ページの左上 (10, 20) から) のインク。行の画素の数の下限は 4。`ink(x, y)` は
    /// 面の中の座標。
    fn panel(ink: impl Fn(usize, usize) -> bool) -> PanelInk {
        PanelInk::new(Rect::new(10, 20, 400, 60), ink)
    }

    #[test]
    fn rows_are_split_by_blank_rows_and_keep_ink_that_is_not_a_label() {
        // 上の行: 字 (x 12..40、y 5..15) と、その右の高さの中央の横罫 (x 50..90、y 9..11)。下の行は
        // 1 行あけて y 16..30 (x 12..80)
        let ink = panel(|x, y| {
            let glyphs = (10..40).contains(&x) && (5..15).contains(&y) && x % 6 < 4;
            let rule = (50..90).contains(&x) && (9..11).contains(&y);
            let lower = (10..80).contains(&x) && (16..30).contains(&y) && x % 6 < 4;
            glyphs || rule || lower
        });
        assert_eq!(
            ink_rows(&ink, &[]),
            [Rect::new(22, 25, 78, 10), Rect::new(22, 36, 68, 14)]
        );
        // 接する行は 1 つの行
        let touching = panel(|x, y| (10..80).contains(&x) && (5..30).contains(&y) && x % 6 < 4);
        assert_eq!(ink_rows(&touching, &[]), [Rect::new(22, 25, 68, 25)]);
    }

    #[test]
    fn a_thin_rule_across_every_row_does_not_join_them_and_excluded_ink_is_not_counted() {
        // 左端の縦罫 (x 0..2) が全部の行を横切る。行の芯は縦罫の分より多いインクの行で、行の範囲は縦罫を含む
        let ink = panel(|x, y| {
            let rule = x < 2;
            let rows = (20..80).contains(&x) && ((5..15).contains(&y) || (25..40).contains(&y));
            rule || rows
        });
        assert_eq!(
            ink_rows(&ink, &[]),
            [Rect::new(10, 25, 80, 10), Rect::new(10, 45, 80, 15)]
        );
        // 除いた矩形の中のインクは、行にも行の範囲にも数えない
        assert_eq!(
            ink_rows(&ink, &[Rect::new(10, 20, 2, 60)]),
            [Rect::new(30, 25, 60, 10), Rect::new(30, 45, 60, 15)]
        );
    }
}
