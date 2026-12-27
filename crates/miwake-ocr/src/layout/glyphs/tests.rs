use super::*;
use crate::binarize::Ink;
use crate::layout::regions::lines_by_projection;
use crate::layout::tests::{binary, detect_lines, turned, turned_span};

#[test]
fn strokes_of_one_glyph_are_merged_only_in_a_glyph_frame() {
    let p = binary(40, 40, |x, y| (5..10).contains(&y) && (10..30).contains(&x));
    let rects = vec![Rect::new(0, 5, 40, 5), Rect::new(0, 15, 40, 20)];
    assert_eq!(
        merge_strokes_of_one_glyph(rects.clone(), 40, 40, &p),
        [Rect::new(0, 5, 40, 30)]
    );
    // 横長のページや、低すぎるインクはまとめない
    assert_eq!(
        merge_strokes_of_one_glyph(rects.clone(), 100, 40, &p),
        rects
    );
    let low = vec![Rect::new(0, 5, 40, 3), Rect::new(0, 10, 40, 3)];
    assert_eq!(merge_strokes_of_one_glyph(low.clone(), 40, 40, &p), low);
}

/// 升目 `(left, top, width, height)` に描いた田の形の字 (画の太さ 1) の画素か。
fn field(x: usize, y: usize, (left, top, width, height): (usize, usize, usize, usize)) -> bool {
    let (dx, dy) = (x.wrapping_sub(left), y.wrapping_sub(top));
    let stroke = |d: usize, side: usize| d == 0 || d == side - 1 || d == side / 2;
    dx < width && dy < height && (stroke(dx, width) || stroke(dy, height))
}

/// 升目 `cells` に田の形の字を描いた、幅 `w`・高さ `h` の二値の画像。
fn fields(w: usize, h: usize, cells: &[(usize, usize, usize, usize)]) -> Plane {
    binary(w, h, |x, y| cells.iter().any(|&cell| field(x, y, cell)))
}

#[test]
fn close_halves_of_one_or_two_glyphs_on_a_wide_page_merge() {
    // 上下の画が 1 画素だけ離れた字。上は下より少し幅が広い。2 字のときはインクの幅が
    // 高さの 2 倍を超える。小さい字では空きの 1 画素が帯の高さの 1/6 にもなる。
    let one = fields(160, 56, &[(62, 12, 36, 18), (65, 31, 30, 17)]);
    let two = fields(
        160,
        56,
        &[
            (42, 11, 36, 19),
            (82, 11, 36, 19),
            (45, 31, 30, 17),
            (85, 31, 34, 17),
        ],
    );
    let small = fields(64, 24, &[(25, 5, 14, 6), (26, 12, 12, 6)]);
    for p in [one, two, small] {
        let rows = lines_by_projection(&p);
        assert_eq!(rows.len(), 2);
        let lines = detect_lines(&p, Ink::Strokes, true).unwrap();
        assert_eq!(lines.layout.after_ruby, rows);
        assert_eq!(lines.layout.after_merge, [union(rows[0], rows[1])]);
        assert_eq!(lines.candidates.len(), 1);
    }
}

#[test]
fn three_parts_on_a_wide_page_must_fit_one_cell() {
    // 「意」のような 3 段。各段が近くても、全体が 1 字より横長なら別の行のまま。
    for (width, expected) in [(30, 1), (60, 3)] {
        let p = fields(
            144,
            48,
            &[
                (42, 8, width, 10),
                (46, 19, width - 8, 9),
                (43, 29, width - 2, 9),
            ],
        );
        let rows = lines_by_projection(&p);
        assert_eq!(rows.len(), 3);
        assert_eq!(
            merge_strokes_of_one_glyph(rows, 144, 48, &p).len(),
            expected
        );
    }
}

#[test]
fn independent_rows_on_a_wide_page_stay_separate() {
    // 2 字ずつの 2 行。行間が 1 画素でも、各行に正方形の字が並んでいる。
    let words = fields(
        160,
        56,
        &[
            (62, 11, 17, 17),
            (81, 11, 17, 17),
            (62, 29, 17, 17),
            (81, 29, 17, 17),
        ],
    );
    for p in [
        words,
        // 1 字ずつの 2 行
        fields(160, 56, &[(71, 11, 17, 17), (71, 29, 17, 17)]),
        // 上下の空きが大きい
        fields(160, 56, &[(62, 8, 36, 17), (62, 31, 36, 17)]),
        // 上下のインクが左右にずれている
        fields(160, 56, &[(45, 11, 36, 17), (75, 29, 36, 17)]),
        // 2 字の幅を超える長い行
        fields(160, 56, &[(25, 11, 110, 17), (25, 29, 110, 17)]),
    ] {
        let rows = lines_by_projection(&p);
        assert_eq!(rows.len(), 2);
        assert_eq!(merge_strokes_of_one_glyph(rows.clone(), 160, 56, &p), rows);
    }
}

#[test]
fn two_rows_of_words_in_a_glyph_frame_stay_two_lines() {
    // 2 字の語と 3 字の語の 2 行 (字は 14 画素、行の送りは 24 画素)。下の行の 1 字目は、左右に
    // 離れた偏 (幅 5) と旁 (幅 7) からなる。上の行は塊が 2 つなので、文字の行が複数ある
    // ページにならない
    let p = fields(
        64,
        56,
        &[
            (8, 8, 14, 14),
            (24, 8, 14, 14),
            (8, 32, 5, 14),
            (15, 32, 7, 14),
            (24, 32, 14, 14),
            (40, 32, 14, 14),
        ],
    );
    assert!(!has_multiple_text_rows(&p, |v| v == 0));
    let rows = vec![Rect::new(0, 8, 64, 14), Rect::new(0, 32, 64, 14)];
    assert_eq!(lines_by_projection(&p), rows);
    assert_eq!(merge_strokes_of_one_glyph(rows.clone(), 64, 56, &p), rows);
    let lines = detect_lines(&p, Ink::Strokes, false).unwrap();
    assert_eq!(lines.layout.after_merge, rows);
    assert!(!lines.layout.merged_strokes);
    assert_eq!(lines.candidates.len(), 2);
}

#[test]
fn one_glyph_on_each_of_two_rows_stays_two_lines() {
    // 1 字ずつの 2 行 (上 / 下)。どちらの帯も正方形の字で、上下に画が広がる
    let p = fields(32, 56, &[(9, 8, 14, 14), (9, 32, 14, 14)]);
    let rows = vec![Rect::new(0, 8, 32, 14), Rect::new(0, 32, 32, 14)];
    assert_eq!(lines_by_projection(&p), rows);
    assert_eq!(merge_strokes_of_one_glyph(rows.clone(), 32, 56, &p), rows);
}

#[test]
fn glyphs_touching_at_a_thin_stroke_are_counted_one_by_one() {
    // 下の行の 3 字は、下端の 1 画素の横画で 1 つの塊につながる (小さい字の語)
    let words = fields(
        64,
        56,
        &[
            (8, 8, 14, 14),
            (24, 8, 14, 14),
            (8, 32, 14, 14),
            (24, 32, 14, 14),
            (40, 32, 14, 14),
        ],
    );
    let p = binary(64, 56, |x, y| {
        words.at(x, y) == 0 || (y == 45 && (8..54).contains(&x))
    });
    let rows = vec![Rect::new(0, 8, 64, 14), Rect::new(0, 32, 64, 14)];
    let glyphs = |p: &Plane, row: Rect, direction: Direction| {
        band_ink(p, row, direction).map(|band| band.glyphs)
    };
    assert_eq!(glyphs(&p, rows[0], Direction::Horizontal), Some(2));
    assert_eq!(glyphs(&p, rows[1], Direction::Horizontal), Some(3));
    assert_eq!(merge_strokes_of_one_glyph(rows.clone(), 64, 56, &p), rows);
    // 縦書きの列 (行の上が右になるように回したページ) も、同じ数になる。向きを取り違えると、列の
    // 全体が 1 つの塊になり、字を 1 つずつ数えられない
    let column = turned(64, 56, |x, y| p.at(x, y) == 0);
    for (row, count) in [(rows[0], 2), (rows[1], 3)] {
        let (x, y, w, h) = turned_span(56, (row.x, row.y, row.width, row.height));
        let rect = Rect::new(x, y, w, h);
        assert_eq!(glyphs(&column, rect, Direction::Vertical), Some(count));
        assert_ne!(glyphs(&column, rect, Direction::Horizontal), Some(count));
    }
}

#[test]
fn dots_and_close_parts_of_one_glyph_are_still_merged() {
    let merged = |p: &Plane| {
        let rows = lines_by_projection(p);
        assert_eq!(rows.len(), 2);
        merge_strokes_of_one_glyph(rows, 40, 40, p).len() == 1
    };
    let dot = |x: usize, y: usize, left: usize, top: usize| {
        (left..left + 4).contains(&x) && (top..top + 4).contains(&y)
    };
    // ∴ と ：。インクの詰まった点は字ではない
    assert!(merged(&binary(40, 40, |x, y| {
        dot(x, y, 18, 10) || dot(x, y, 10, 26) || dot(x, y, 26, 26)
    })));
    assert!(merged(&binary(40, 40, |x, y| {
        dot(x, y, 18, 8) || dot(x, y, 18, 28)
    })));
    // 偏と旁の切れ目が同じ行にそろい、2 字 × 2 行に見える字。帯の間の空き (1 画素) が、
    // 帯の高さの 1/6 に足りない
    let close = [
        (6, 6, 13, 13),
        (21, 6, 13, 13),
        (6, 20, 13, 13),
        (21, 20, 13, 13),
    ];
    assert!(merged(&fields(40, 40, &close)));
    // 帯の間が空いていても、その行に細い画が残るなら、1 字の部分 (細い画が無ければ、2 字 ×
    // 2 行として分ける)
    let apart = [
        (6, 6, 13, 13),
        (21, 6, 13, 13),
        (6, 23, 13, 13),
        (21, 23, 13, 13),
    ];
    let open = fields(40, 40, &apart);
    assert!(!merged(&open));
    assert!(merged(&binary(40, 40, |x, y| {
        open.at(x, y) == 0 || (y == 21 && (10..30).contains(&x))
    })));
}

#[test]
fn stacked_strokes_of_one_glyph_are_still_merged() {
    let merged = |ink: &dyn Fn(usize, usize) -> bool| {
        let p = binary(40, 40, ink);
        let rows = lines_by_projection(&p);
        assert!((2..=4).contains(&rows.len()), "{rows:?}");
        merge_strokes_of_one_glyph(rows, 40, 40, &p).len() == 1
    };
    let bar =
        |x: usize, y: usize, xs: Range<usize>, ys: Range<usize>| xs.contains(&x) && ys.contains(&y);
    // 二: 短い横画と長い横画
    assert!(merged(
        &|x, y| bar(x, y, 14..26, 10..12) || bar(x, y, 8..32, 28..30)
    ));
    // 三: 横画が 3 本
    assert!(merged(&|x, y| {
        bar(x, y, 13..27, 9..11) || bar(x, y, 11..29, 19..21) || bar(x, y, 8..32, 29..31)
    }));
    // こ: はねの付いた 2 本の横画
    assert!(merged(&|x, y| {
        bar(x, y, 12..28, 10..12)
            || bar(x, y, 26..28, 12..14)
            || bar(x, y, 10..30, 28..30)
            || bar(x, y, 10..12, 26..28)
    }));
    // う: 上の短い画と、下の、ほぼ正方形の曲がった画
    assert!(merged(&|x, y| {
        bar(x, y, 16..24, 6..8)
            || bar(x, y, 10..28, 12..14)
            || bar(x, y, 26..28, 12..26)
            || bar(x, y, 14..28, 24..26)
            || bar(x, y, 14..16, 26..32)
    }));
    // き: 2 本の横画を縦の画が貫く上の部分と、下の曲がった画
    assert!(merged(&|x, y| {
        bar(x, y, 8..30, 6..8)
            || bar(x, y, 10..28, 11..13)
            || bar(x, y, 17..19, 4..20)
            || bar(x, y, 12..26, 26..28)
            || bar(x, y, 12..14, 24..26)
    }));
}

#[test]
fn a_tiny_mark_keeps_the_frame_height() {
    let dot = vec![Rect::new(10, 30, 4, 4)];
    assert_eq!(
        keep_frame_for_tiny_mark(dot.clone(), 40, 40),
        [Rect::new(10, 0, 4, 40)]
    );
    assert_eq!(keep_frame_for_tiny_mark(dot.clone(), 100, 40), dot);
    let tall = vec![Rect::new(10, 5, 4, 30)];
    assert_eq!(keep_frame_for_tiny_mark(tall.clone(), 40, 40), tall);
}

#[test]
fn a_glyph_frame_is_at_most_twice_as_long_as_it_is_wide() {
    assert!(is_glyph_frame(40, 40));
    assert!(is_glyph_frame(80, 40) && is_glyph_frame(40, 80));
    assert!(!is_glyph_frame(81, 40) && !is_glyph_frame(40, 81));
    // 高さや幅の無いページは枠ではない
    assert!(!is_glyph_frame(40, 0) && !is_glyph_frame(0, 40) && !is_glyph_frame(0, 0));
}
