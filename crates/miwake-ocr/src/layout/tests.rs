use std::ops::Range;

use super::*;
use crate::testutil::plane;

/// 255 の地に、`ink(x, y)` が真の画素を 0 にした二値の画像。
pub(super) fn binary(w: usize, h: usize, ink: impl Fn(usize, usize) -> bool) -> Plane {
    plane(w, h, |x, y| if ink(x, y) { 0 } else { 255 })
}

// 二値のページから直接作る試験では、グレーの原画像も同じ。
pub(super) fn detect_lines(binary: &Plane, ink: Ink, ruby_separation: bool) -> Result<Lines> {
    super::detect_lines(binary, binary, ink, ruby_separation)
}

pub(super) fn mask(p: &Plane) -> Image {
    ink_mask(p).unwrap()
}

pub(super) fn spans(rects: &[Rect]) -> Vec<(u32, u32, u32, u32)> {
    rects
        .iter()
        .map(|r| (r.x, r.y, r.width, r.height))
        .collect()
}

/// 大きさ `size` の字を `left` から `count` 字 (送りは `size + 2`) 並べた、上端 `top` の行の、字の
/// 画素か。字は画の太さ `stroke` の「口」の形で、上端と下端を字ごとに 0〜2 画素ずらす (行の上端と
/// 下端の走査線は、字の一部しか通らない)。
pub(super) fn glyphs(
    (x, y): (usize, usize),
    (left, top): (usize, usize),
    count: usize,
    (size, stroke): (usize, usize),
) -> bool {
    let pitch = size + 2;
    if !(left..left + count * pitch).contains(&x) {
        return false;
    }
    let (k, column) = ((x - left) / pitch, (x - left) % pitch);
    let (from, to) = (top + k % 3, top + size - (k + 1) % 3);
    column < size
        && (from..to).contains(&y)
        && (column < stroke || column >= size - stroke || y < from + stroke || y >= to - stroke)
}

/// 横書きのページ `page` (幅 `width`・高さ `height`) を、行の上が右になるように回した縦書きの
/// ページ (幅 `height`・高さ `width`)。横書きの行は右から並ぶ列に、行の上のルビは列の右のルビになる。
pub(super) fn turned(width: usize, height: usize, page: impl Fn(usize, usize) -> bool) -> Plane {
    binary(height, width, |x, y| page(y, height - 1 - x))
}

/// 高さ `height` の横書きのページの矩形 `(x, y, 幅, 高さ)` の、[`turned`] で回したページでの位置。
pub(super) fn turned_span(height: u32, (x, y, w, h): (u32, u32, u32, u32)) -> (u32, u32, u32, u32) {
    (height - y - h, x, h, w)
}

/// 矩形 `(xs, ys)` の縁 (太さ 2) の画素か (「口」の形)。
pub(super) fn outline((x, y): (usize, usize), xs: Range<usize>, ys: Range<usize>) -> bool {
    xs.contains(&x)
        && ys.contains(&y)
        && (x < xs.start + 2 || x >= xs.end - 2 || y < ys.start + 2 || y >= ys.end - 2)
}

#[test]
fn dropping_lines_renumbers_the_end_marks_and_removes_the_broken_ones() {
    // x 0・20・40・60・80 の 5 行。組は (0, 1)、(2, 4)、(3, 4)
    let regions: Vec<_> = (0..5)
        .map(|k| LineRegion::new(Rect::new(20 * k, 0, 10, 10)))
        .collect();
    let blank = binary(100, 20, |_, _| false);
    let ink = Rect::new(1, 2, 3, 4);
    let pair = |column, mark| EndMark {
        column,
        mark,
        ink,
        reading: None,
    };
    let mut lines = given_lines(&blank, &regions);
    lines.end_marks = vec![pair(0, 1), pair(2, 4), pair(3, 4)];
    // 横棒の枠の組と、横棒の隣の字の枠の組も、同じに振り直す
    let bar = |line, bar| EndBar {
        line,
        bar,
        trailing: true,
    };
    let glyph = |line, glyph| EndGlyph { line, glyph };
    lines.end_bars = vec![bar(0, 1), bar(2, 4)];
    lines.end_glyphs = vec![glyph(1, 0), glyph(4, 2)];
    // 何も落とさなければ、組はそのまま
    lines.retain(|_| true);
    assert_eq!(lines.end_marks, [pair(0, 1), pair(2, 4), pair(3, 4)]);
    assert_eq!(lines.end_bars, [bar(0, 1), bar(2, 4)]);
    assert_eq!(lines.end_glyphs, [glyph(1, 0), glyph(4, 2)]);
    // x 20 と 60 の行を落とす。句読点の行が消えた (0, 1) と、列が消えた (3, 4) は外れ、(2, 4) は
    // 残した行の番号 (1, 2) になる。行の順は変わらない
    lines.retain(|c| ![20, 60].contains(&c.rect.x));
    let xs: Vec<_> = lines.candidates.iter().map(|c| c.rect.x).collect();
    assert_eq!(xs, [0, 40, 80]);
    assert!(
        lines
            .layout
            .lines
            .iter()
            .copied()
            .eq(lines.candidates.iter().map(|c| c.rect))
    );
    assert_eq!(lines.end_marks, [pair(1, 2)]);
    assert_eq!(lines.end_bars, [bar(1, 2)]);
    assert_eq!(lines.end_glyphs, [glyph(2, 1)]);
    // 全部を落とすと、組も無い
    lines.retain(|_| false);
    assert!(lines.candidates.is_empty() && lines.end_marks.is_empty());
    assert!(lines.layout.lines.is_empty());
    assert!(lines.end_bars.is_empty() && lines.end_glyphs.is_empty());
}

#[test]
fn ruby_of_the_detected_line_goes_to_the_same_index() {
    // 2 行の本文と、そのすぐ上のルビ (射影では本文と同じ行になる)
    let p = binary(400, 120, |x, y| {
        ((10..18).contains(&y) && (28..34).contains(&x))
            || ((18..40).contains(&y) && x % 40 < 25 && x < 300)
            || ((70..78).contains(&y) && (28..34).contains(&x))
            || ((78..100).contains(&y) && x % 40 < 25 && x < 300)
    });
    let lines = detect_lines(&p, Ink::Strokes, true).unwrap();
    assert_eq!(lines.orientation.used, Orientation::Horizontal);
    assert_eq!(lines.layout.method, LineMethod::Projection);
    assert_eq!(
        spans(&lines.layout.detected),
        [(0, 10, 400, 30), (0, 70, 400, 30)]
    );
    let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
    assert_eq!(spans(&rects), [(0, 18, 300, 22), (0, 78, 300, 22)]);
    assert_eq!(lines.candidates[0].ruby, [Rect::new(28, 10, 6, 8)]);
    assert_eq!(lines.candidates[1].ruby, [Rect::new(28, 70, 6, 8)]);
    assert!(
        lines
            .candidates
            .iter()
            .all(|c| c.direction == Direction::Horizontal)
    );

    let without = detect_lines(&p, Ink::Strokes, false).unwrap();
    assert!(without.layout.ruby.is_none());
    assert!(without.candidates.iter().all(|c| c.ruby.is_empty()));
    // 右の余白は行の高さの 1/4 を残して切り詰める
    assert_eq!(without.candidates[0].rect, Rect::new(0, 10, 307, 30));
}

#[test]
fn detached_ruby_belongs_to_the_body_and_ordinary_strokes_stay_inside() {
    let p = binary(200, 100, |x, y| {
        ((10..16).contains(&y) && (50..82).contains(&x))
            || ((20..38).contains(&y) && (25..145).contains(&x) && x % 25 < 17)
            || ((21..25).contains(&y) && (69..73).contains(&x))
    });
    let on = detect_lines(&p, Ink::Strokes, true).unwrap();
    let off = detect_lines(&p, Ink::Strokes, false).unwrap();
    assert_eq!(on.candidates.len(), 1);
    assert_eq!(off.candidates.len(), 1);
    assert_eq!(on.candidates[0].rect, off.candidates[0].rect);
    assert_eq!(on.candidates[0].ruby, [Rect::new(50, 10, 32, 6)]);
    assert!(off.candidates[0].ruby.is_empty());

    let plain = binary(200, 60, |x, y| {
        ((20..38).contains(&y) && x < 120 && x % 25 < 17)
            || ((21..25).contains(&y) && (69..73).contains(&x))
    });
    let on = detect_lines(&plain, Ink::Strokes, true).unwrap();
    let off = detect_lines(&plain, Ink::Strokes, false).unwrap();
    assert_eq!(on.candidates, off.candidates);
}

#[test]
fn a_page_without_lines_still_records_the_ruby_separation() {
    let blank = binary(100, 100, |_, _| false);
    let lines = detect_lines(&blank, Ink::Strokes, true).unwrap();
    assert_eq!(lines.layout.method, LineMethod::Components);
    assert!(lines.layout.detected.is_empty());
    assert_eq!(lines.layout.ruby, Some(Vec::new()));
    assert!(lines.candidates.is_empty());
    assert!(
        detect_lines(&blank, Ink::Strokes, false)
            .unwrap()
            .layout
            .ruby
            .is_none()
    );
}
