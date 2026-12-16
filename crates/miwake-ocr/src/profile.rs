//! 射影の走査。行や列を順に見て、前景の数と、前景が続く範囲を調べる。
//!
//! どの画素を前景と見るかと、前景が足りるかの下限は、呼び出す側が決めて渡す。

use std::ops::Range;

use crate::plane::Plane;

/// `occupied` が真の位置の連なり。間の空きが `gap` 以下の連なりはつなぐ。半開区間を先頭から返す。
pub(crate) fn runs(
    range: Range<usize>,
    gap: usize,
    occupied: impl Fn(usize) -> bool,
) -> impl Iterator<Item = Range<usize>> {
    let mut positions = range.filter(move |&p| occupied(p)).peekable();
    std::iter::from_fn(move || {
        let start = positions.next()?;
        let mut end = start + 1;
        while let Some(p) = positions.next_if(|&p| p - end <= gap) {
            end = p + 1;
        }
        Some(start..end)
    })
}

/// `occupied` が真の最初の位置から最後の位置までの範囲。真の位置が無ければ `None`。
pub(crate) fn extent(
    range: Range<usize>,
    occupied: impl Fn(usize) -> bool,
) -> Option<Range<usize>> {
    let mut positions = range.filter(|&p| occupied(p));
    let first = positions.next()?;
    Some(first..positions.next_back().unwrap_or(first) + 1)
}

/// 行 `row` に、`ink` が真の画素が `minimum` 個以上あるか。
pub(crate) fn row_has_ink(row: &[u8], minimum: usize, ink: impl Fn(u8) -> bool) -> bool {
    row.iter().filter(|&&v| ink(v)).take(minimum).count() >= minimum
}

/// 列ごとの、`ink` が真の画素の数。
pub(crate) fn column_counts(plane: &Plane, ink: impl Fn(u8) -> bool) -> Vec<usize> {
    let mut counts = vec![0usize; plane.width];
    for y in 0..plane.height {
        for (count, &v) in counts.iter_mut().zip(plane.row(y)) {
            *count += usize::from(ink(v));
        }
    }
    counts
}

/// [`has_multiple_text_rows`] が、行を前景の帯に数える画素の数の下限。幅の 1% (1 以上) を整数で
/// 計算する。
pub(crate) fn band_ink_minimum(width: usize) -> usize {
    (width / 100).max(1)
}

/// 文字の行が複数あるか。前景の帯 (`ink` が真の画素が幅の 1% 以上ある行の連なり) の多くに、左右に
/// 離れた 3 つ以上のインクの塊があれば真。1 字の離れた画は数えない。
pub(crate) fn has_multiple_text_rows(plane: &Plane, ink: impl Fn(u8) -> bool + Copy) -> bool {
    let minimum = band_ink_minimum(plane.width);
    // 帯の中で前景のあった列。帯ごとに使い回す
    let mut columns = vec![false; plane.width];
    let mut bands = 0;
    let mut text_bands = 0;
    for band in runs(0..plane.height, 0, |y| {
        row_has_ink(plane.row(y), minimum, ink)
    }) {
        columns.fill(false);
        for y in band {
            for (column, &v) in columns.iter_mut().zip(plane.row(y)) {
                *column |= ink(v);
            }
        }
        let groups = runs(0..columns.len(), 0, |x| columns[x]).count();
        bands += 1;
        text_bands += usize::from(groups >= 3);
    }
    text_bands >= 2 && text_bands * 2 > bands
}

/// 縦書きの 1 列で、字 1 つ分の升目の周期として試す範囲。列の幅の 4/5 (8 以上) から 7/5 まで。
pub(crate) fn glyph_pitches(width: usize) -> std::ops::RangeInclusive<usize> {
    (width * 4 / 5).max(8)..=width * 7 / 5
}

/// 行ごとのインク量を、ある周期で畳んだ平均の様子。
pub(crate) struct Fold {
    /// 畳んだ平均の鋭さ (分散 ÷ 平均²)。同じ周期で余白が繰り返すほど大きい。
    pub sharpness: f64,
    /// 畳んだ平均の平均。
    pub mean: f64,
    /// 谷 (前後の位相と合わせた和が最も小さい位相)。升目の境の位相になる。
    pub phase: usize,
    /// 谷の位相と、その前後の位相の、畳んだ平均の和 (谷の位相は 2 倍に数える)。
    pub valley: f64,
}

/// `rows` の `range` の行のインク量を、周期 `pitch` で畳む。位相は `rows` の先頭から数える。
/// 1 行のインクは `limit` で頭打ちにする。`pitch` が 0 か、インクが無ければ `None`。
pub(crate) fn fold(
    rows: &[usize],
    range: Range<usize>,
    pitch: usize,
    limit: usize,
) -> Option<Fold> {
    if pitch == 0 {
        return None;
    }
    let mut sums = vec![0.0; pitch];
    let mut counts = vec![0u32; pitch];
    for y in range {
        sums[y % pitch] += rows[y].min(limit) as f64;
        counts[y % pitch] += 1;
    }
    for (sum, n) in sums.iter_mut().zip(counts) {
        *sum /= f64::from(n.max(1));
    }
    let mean = sums.iter().sum::<f64>() / pitch as f64;
    if mean == 0.0 {
        return None;
    }
    let variance = sums.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / pitch as f64;
    let valley = |i: usize| sums[(i + pitch - 1) % pitch] + 2.0 * sums[i] + sums[(i + 1) % pitch];
    let phase = (0..pitch).min_by(|&a, &b| valley(a).total_cmp(&valley(b)))?;
    Some(Fold {
        sharpness: variance / (mean * mean),
        mean,
        phase,
        valley: valley(phase),
    })
}

/// 行ごとのインク量を升目の周期で畳む。複数の字で繰り返す余白が最も揃う周期と位相を採る。
///
/// `rows` は列の幅 `width` の中の、行ごとのインクの数。位相は `rows` の先頭から数えた、升目の境の
/// 位置。インクの範囲が幅の 2 倍に満たない列と、字の間の余白がそろわない列は `None`。
pub(crate) fn grid(rows: &[usize], width: usize) -> Option<(usize, usize)> {
    let first = rows.iter().position(|&v| v > 0)?;
    let last = rows.iter().rposition(|&v| v > 0)?;
    if last - first < 2 * width {
        return None;
    }
    let mut best = None;
    let mut score = 0.0;
    for pitch in glyph_pitches(width) {
        let Some(fold) = fold(rows, first..last + 1, pitch, width / 2) else {
            continue;
        };
        // 谷の浅い周期は、字の間の余白が揃っていない。
        if fold.sharpness > score && fold.valley <= 1.8 * fold.mean {
            score = fold.sharpness;
            best = Some((pitch, fold.phase));
        }
    }
    best
}

/// 上側の中央値 (小さい順に並べたときの、0 から数えて `len / 2` 番目)。`values` の並びは変わる。
/// 空なら `None`。
pub(crate) fn upper_median<T: Ord + Copy>(values: &mut [T]) -> Option<T> {
    if values.is_empty() {
        return None;
    }
    let middle = values.len() / 2;
    Some(*values.select_nth_unstable(middle).1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::plane;

    /// `#` の位置が占有された並びの連なり。`(先頭, 末尾の次)` の列。
    fn runs_of(pattern: &str, gap: usize) -> Vec<(usize, usize)> {
        let occupied: Vec<bool> = pattern.chars().map(|c| c == '#').collect();
        runs(0..occupied.len(), gap, |p| occupied[p])
            .map(|run| (run.start, run.end))
            .collect()
    }

    #[test]
    fn runs_are_half_open_and_close_at_the_end_of_the_range() {
        assert!(runs_of("", 0).is_empty());
        assert!(runs_of("....", 3).is_empty());
        assert_eq!(runs_of("#", 0), [(0, 1)]);
        assert_eq!(runs_of(".##..#", 0), [(1, 3), (5, 6)]);
        assert_eq!(runs_of("##.###", 0), [(0, 2), (3, 6)]);
        // 範囲の外の位置は見ない
        let found: Vec<_> = runs(2..5, 0, |p| p != 3).collect();
        assert_eq!(found, [2..3, 4..5]);
        assert_eq!(runs(4..4, 0, |_| true).count(), 0);
    }

    #[test]
    fn runs_join_gaps_up_to_the_given_width() {
        // 空きがちょうど gap ならつなぎ、1 つ広ければ分ける
        assert_eq!(runs_of("#..#", 2), [(0, 4)]);
        assert_eq!(runs_of("#...#", 2), [(0, 1), (4, 5)]);
        assert_eq!(runs_of("#..#...#.#", 2), [(0, 4), (7, 10)]);
        // 端の空きは連なりに入れない
        assert_eq!(runs_of("..#.#..", 1), [(2, 5)]);
    }

    #[test]
    fn the_extent_spans_the_first_and_last_occupied_positions() {
        assert_eq!(extent(0..8, |p| p == 2 || p == 6), Some(2..7));
        assert_eq!(extent(0..8, |p| p == 5), Some(5..6));
        assert_eq!(extent(3..6, |p| p != 4), Some(3..6));
        assert_eq!(extent(0..8, |_| false), None);
        assert_eq!(extent(4..4, |_| true), None);
    }

    #[test]
    fn a_row_has_ink_from_the_minimum_count() {
        let row = [0, 255, 0, 255, 255];
        assert!(row_has_ink(&row, 2, |v| v == 0));
        assert!(!row_has_ink(&row, 3, |v| v == 0));
        assert!(row_has_ink(&row, 3, |v| v > 128));
        assert!(!row_has_ink(&[], 1, |_| true));
    }

    #[test]
    fn columns_count_their_ink() {
        let p = plane(4, 3, |x, y| if x > y { 0 } else { 255 });
        assert_eq!(column_counts(&p, |v| v == 0), [0, 1, 2, 3]);
        assert_eq!(column_counts(&p, |v| v != 0), [3, 2, 1, 0]);
        assert!(column_counts(&plane(0, 3, |_, _| 0), |_| true).is_empty());
    }

    #[test]
    fn rows_of_separated_ink_count_as_text_rows() {
        // 3 つの塊の帯が 2 つ
        let rows = plane(60, 20, |x, y| {
            u8::from(!(((2..6).contains(&y) || (12..16).contains(&y)) && x % 20 < 5)) * 255
        });
        assert!(has_multiple_text_rows(&rows, |v| v == 0));
        // 帯が 1 つなら偽
        let one = plane(60, 20, |x, y| {
            u8::from(!((2..6).contains(&y) && x % 20 < 5)) * 255
        });
        assert!(!has_multiple_text_rows(&one, |v| v == 0));
    }

    #[test]
    fn text_rows_need_three_groups_in_most_bands() {
        // 帯は下端まで続いてもよい。明るい画素を前景にする
        let bands = |groups: [usize; 3]| {
            plane(60, 15, move |x, y| {
                let band = y / 5;
                u8::from(y % 5 >= 2 && x % 10 < 4 && x / 10 < groups[band]) * 200
            })
        };
        assert!(has_multiple_text_rows(&bands([3, 3, 3]), |v| v > 100));
        // 塊が 3 つ以上の帯が 2 つあり、帯の半分より多い
        assert!(has_multiple_text_rows(&bands([3, 2, 4]), |v| v > 100));
        assert!(!has_multiple_text_rows(&bands([3, 2, 2]), |v| v > 100));
        // 4 つの帯のうち 2 つでは、半分を超えない
        let four = plane(60, 20, |x, y| {
            let groups = [3, 3, 1, 1][y / 5];
            u8::from(y % 5 >= 2 && x % 10 < 4 && x / 10 < groups) * 200
        });
        assert!(!has_multiple_text_rows(&four, |v| v > 100));
        assert!(!has_multiple_text_rows(&plane(0, 0, |_, _| 0), |_| true));
    }

    #[test]
    fn glyph_pitches_span_the_width_of_a_column() {
        assert_eq!(glyph_pitches(16), 12..=22);
        assert_eq!(glyph_pitches(30), 24..=42);
        // 8 より小さい周期は試さない。狭い列では範囲が空になる。
        assert_eq!(glyph_pitches(9), 8..=12);
        assert!(glyph_pitches(5).is_empty());
    }

    #[test]
    fn folding_at_the_pitch_of_the_rows_finds_the_gap() {
        // 高さ 6 の帯が 8 行ごとに並ぶ。1 行のインクは 4 で頭打ちになる。
        let rows: Vec<usize> = (0..64).map(|y| if y % 8 < 6 { 10 } else { 0 }).collect();
        let at = |pitch| fold(&rows, 0..rows.len(), pitch, 4).unwrap();
        let exact = at(8);
        assert_eq!((exact.mean, exact.phase, exact.valley), (3.0, 6, 4.0));
        assert!((exact.sharpness - 1.0 / 3.0).abs() < 1e-12);
        // 周期の倍数でも同じ鋭さになり、合わない周期ではならされる。
        assert!((at(16).sharpness - exact.sharpness).abs() < 1e-12);
        assert!(at(7).sharpness < exact.sharpness / 10.0);
        // 位相は rows の先頭から数え、範囲の外の行は見ない。
        let part = fold(&rows, 8..14, 8, 4).unwrap();
        assert_eq!((part.mean, part.phase), (3.0, 6));
        assert!(fold(&rows, 6..8, 8, 4).is_none());
        assert!(fold(&rows, 0..rows.len(), 0, 4).is_none());
        assert!(fold(&[], 0..0, 8, 4).is_none());
    }

    #[test]
    fn the_upper_median_takes_the_higher_of_two_middle_values() {
        assert_eq!(upper_median::<u32>(&mut []), None);
        assert_eq!(upper_median(&mut [7u8]), Some(7));
        assert_eq!(upper_median(&mut [9u32, 1]), Some(9));
        assert_eq!(upper_median(&mut [5usize, 1, 3]), Some(3));
        assert_eq!(upper_median(&mut [4u32, 8, 2, 6]), Some(6));
    }
}
