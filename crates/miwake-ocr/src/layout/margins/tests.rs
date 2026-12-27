use std::ops::Range;

use super::*;
use crate::layout::given_lines;
use crate::layout::tests::{binary, detect_lines, spans};
use crate::result::LineRegion;

#[test]
fn horizontal_margins_are_trimmed_with_context() {
    let p = binary(1200, 32, |x, y| {
        (8..20).contains(&y) && (12..100).contains(&x) && x % 20 < 9
    });
    let trimmed = trim_line_ends(&p, vec![Rect::new(0, 8, 1200, 12)], false);
    // インク 20..89 の左右に 3 画素
    assert_eq!(trimmed, [Rect::new(17, 8, 75, 12)]);
    // 1 字の枠と、小さな記号の枠はそのまま
    let mut p = binary(80, 80, |_, _| false);
    p.data[65 * 80 + 40] = 0;
    for rect in [Rect::new(0, 60, 80, 8), Rect::new(0, 0, 80, 80)] {
        assert_eq!(trim_line_ends(&p, vec![rect], false), [rect]);
    }
}

#[test]
fn vertical_margins_are_trimmed_with_context() {
    // 縦書きの列は、上下を切り詰める (横書きの行の左右と同じ決まり)
    let p = binary(32, 1200, |x, y| {
        (8..20).contains(&x) && (12..100).contains(&y) && y % 20 < 9
    });
    let trimmed = trim_line_ends(&p, vec![Rect::new(8, 0, 12, 1200)], true);
    // インク 20..89 の上下に 3 画素
    assert_eq!(trimmed, [Rect::new(8, 17, 12, 75)]);
    // 捨てる高さが列の幅の 2 倍 (24) 以下なら、そのまま
    let short = Rect::new(8, 10, 12, 99);
    assert_eq!(trim_line_ends(&p, vec![short], true), [short]);
    let longer = Rect::new(8, 10, 12, 100);
    assert_eq!(
        trim_line_ends(&p, vec![longer], true),
        [Rect::new(8, 17, 12, 75)]
    );
    // 1 字の枠と、インクの無い列はそのまま
    let mut p = binary(80, 80, |_, _| false);
    p.data[40 * 80 + 65] = 0;
    for rect in [Rect::new(60, 0, 8, 80), Rect::new(0, 0, 80, 80)] {
        assert_eq!(trim_line_ends(&p, vec![rect], true), [rect]);
    }
    let blank = binary(32, 1200, |_, _| false);
    let column = Rect::new(8, 0, 12, 1200);
    assert_eq!(trim_line_ends(&blank, vec![column], true), [column]);
}

/// 幅 200 のページの、走査線 `rows` に並ぶ字 (幅 12、間 8。x 40 から 6 つ) のインクか。
fn word(x: usize, y: usize, rows: Range<usize>) -> bool {
    rows.contains(&y) && (40..160).contains(&x) && (x - 40) % 20 < 12
}

#[test]
fn a_projected_line_takes_blank_rows_above_and_below() {
    // 高さ 16 の行 (y 24..40)。射影の行は、インクのある走査線だけの帯で、左右は高さの 1/4 を残す
    let page = binary(200, 64, |x, y| word(x, y, 24..40));
    let mut lines = detect_lines(&page, Ink::Strokes, false).unwrap();
    assert_eq!(spans(&lines.layout.lines), [(36, 24, 120, 16)]);
    include_row_margins(&page, Ink::Strokes, &mut lines);
    // 上下に、高さの 1/8 (2 行) ずつ広がる。左右と、その前の段の記録は変わらない
    assert_eq!(spans(&lines.layout.lines), [(36, 22, 120, 20)]);
    assert_eq!(lines.candidates[0].rect, lines.layout.lines[0]);
    assert_eq!(spans(&lines.layout.after_tiny_mark), [(0, 24, 200, 16)]);
    assert_eq!(lines.layout.trimmed, [true]);
    assert_eq!(lines.candidates.len(), 1);
    // 自前の入力面を持つ行と、縦書きの行は変えない (候補を作るために、領域を渡したときの行を
    // 使う。エンジンは、渡した領域の行には呼ばない)
    let rect = Rect::new(36, 24, 120, 16);
    let regions = [
        LineRegion::new(rect),
        LineRegion::new(rect),
        LineRegion::new(rect).direction(Direction::Vertical),
    ];
    let mut lines = given_lines(&page, &regions);
    lines.candidates[1].normalized = Some(Plane::from_vec(1, 1, vec![255]));
    include_row_margins(&page, Ink::Strokes, &mut lines);
    let expected = [(36, 22, 120, 20), (36, 24, 120, 16), (36, 24, 120, 16)];
    assert_eq!(spans(&lines.layout.lines), expected);
    let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
    assert_eq!(spans(&rects), expected);
}

#[test]
fn row_margins_are_an_eighth_of_the_height_from_eight_rows_up() {
    // 幅 120 のページの y 20 から、高さ `height` の縦線の並び (幅 100)。上下に 20 行ずつの地が
    // ある。余白は高さの 1/8 の切り上げで、高さが 8 に満たない帯 (字のかけら、点、罫) は広げない
    for (height, margin) in [
        (2, 0),
        (7, 0),
        (8, 1),
        (9, 2),
        (16, 2),
        (17, 3),
        (24, 3),
        (25, 4),
        (40, 5),
    ] {
        let page = binary(120, 40 + height as usize, |x, y| {
            (20..20 + height as usize).contains(&y) && (8..108).contains(&x) && x % 4 < 2
        });
        assert_eq!(
            with_row_margins(&page, Ink::Strokes, Rect::new(8, 20, 100, height)),
            Rect::new(8, 20 - margin, 100, height + 2 * margin),
            "{height}"
        );
    }
}

#[test]
fn small_row_margins_allow_touching_letters() {
    // 幅 5・4・4 の H 字形。先頭の 2 字は隙間なく並び、最後の字の前だけ 1 列空く。
    for (height, margin) in [(5, 0), (6, 1), (7, 1)] {
        let page = binary(27, 20, |x, y| {
            (7..7 + height).contains(&y)
                && (6..20).contains(&x)
                && (matches!(x, 6 | 10 | 11 | 14 | 16 | 19) || (y == 10 && x != 15))
        });
        let mut lines = detect_lines(&page, Ink::Strokes, false).unwrap();
        assert_eq!(spans(&lines.layout.lines), [(0, 7, 27, height as u32)]);
        include_row_margins(&page, Ink::Strokes, &mut lines);
        let expected = Rect::new(0, 7 - margin, 27, height as u32 + 2 * margin);
        assert_eq!(lines.layout.lines, [expected]);
        assert_eq!(lines.candidates[0].rect, expected);
        let rect = Rect::new(0, 7, 27, height as u32);
        assert_eq!(with_row_margins(&page, Ink::Rims, rect), rect);
    }
}

#[test]
fn small_row_margins_depend_on_the_density_of_the_strokes() {
    // 正方形の字を 2 つ置く。縦横とも外枠だけなら疎、内側にも 2 本ずつ画を足すと密。
    for height in 10..=12 {
        let rect = Rect::new(0, 6, 36, height as u32);
        let stroke = |pos: usize, dense| {
            pos == 0 || pos == height - 1 || (dense && (pos == 3 || pos == height - 4))
        };
        let word = |x, y, dense| {
            (6..6 + height).contains(&y)
                && (6..6 + 2 * height + 1).contains(&x)
                && (x - 6) % (height + 1) < height
                && (stroke((x - 6) % (height + 1), dense) || stroke(y - 6, dense))
        };
        for (dense, margin) in [(false, 2), (true, 4)] {
            let page = binary(36, 22, |x, y| word(x, y, dense));
            assert_eq!(
                with_row_margins(&page, Ink::Strokes, rect),
                Rect::new(0, 6 - margin, 36, rect.height + 2 * margin)
            );
        }
        // 縦線の並びはインクが多くても、字形がないので従来の 2 画素まで。
        let bars = binary(36, 22, |x, y| (6..6 + height).contains(&y) && x % 3 < 2);
        assert_eq!(
            with_row_margins(&bars, Ink::Strokes, rect),
            Rect::new(0, 4, 36, rect.height + 4)
        );
        // 1 字の行はそのまま。隣の行まで 1 行しか空いていなければ、上下とも 1 行だけ広げる。
        let single = binary(36, 22, |x, y| x < 6 + height && word(x, y, true));
        assert_eq!(with_row_margins(&single, Ink::Strokes, rect), rect);
        let near = binary(36, 22, |x, y| word(x, y, true) || y == 4);
        assert_eq!(
            with_row_margins(&near, Ink::Strokes, rect),
            Rect::new(0, 5, 36, rect.height + 2)
        );
    }
}

#[test]
fn row_margins_are_equal_on_both_sides_and_stop_at_ink_and_at_the_page() {
    // 高さ 16 の行 (y 20..36、x 8..56)
    let line = |x: usize, y: usize| (20..36).contains(&y) && (8..56).contains(&x) && x % 4 < 2;
    let rect = Rect::new(8, 20, 48, 16);
    let grown = |page: &Plane| with_row_margins(page, Ink::Strokes, rect);
    assert_eq!(grown(&binary(64, 56, line)), Rect::new(8, 18, 48, 20));
    // 枠の 2 行上 (y 18) か 2 行下 (y 37) にインクがあると、そちらは 1 行だけ。反対の側も 1 行に
    // 合わせる
    for y0 in [18, 37] {
        let near = binary(64, 56, |x, y| line(x, y) || (y == y0 && x == 20));
        assert_eq!(grown(&near), Rect::new(8, 19, 48, 18), "{y0}");
    }
    // すぐ上 (y 19) か、すぐ下 (y 36) にインクがあると、広げない
    for y0 in [19, 36] {
        let touching = binary(64, 56, |x, y| line(x, y) || (y == y0 && x == 20));
        assert_eq!(grown(&touching), rect, "{y0}");
    }
    // 枠の列の範囲の外のインクは、数えない
    let aside = binary(64, 56, |x, y| {
        line(x, y) || ((19..=36).contains(&y) && !(8..56).contains(&x))
    });
    assert_eq!(grown(&aside), Rect::new(8, 18, 48, 20));
    // ページの端。上に 1 行しか無ければ 1 行ずつ、1 行も無ければ広げない (下の端も同じ)
    let near_top = binary(64, 56, |x, y| line(x, y + 19));
    assert_eq!(
        with_row_margins(&near_top, Ink::Strokes, Rect::new(8, 1, 48, 16)),
        Rect::new(8, 0, 48, 18)
    );
    let at_top = binary(64, 56, |x, y| line(x, y + 20));
    let top = Rect::new(8, 0, 48, 16);
    assert_eq!(with_row_margins(&at_top, Ink::Strokes, top), top);
    assert_eq!(grown(&binary(64, 37, line)), Rect::new(8, 19, 48, 18));
    assert_eq!(grown(&binary(64, 36, line)), rect);
    // ページからはみ出す矩形は、そのまま
    let outside = Rect::new(8, 20, 64, 16);
    assert_eq!(
        with_row_margins(&binary(64, 56, line), Ink::Strokes, outside),
        outside
    );
}

#[test]
fn a_row_of_one_glyph_keeps_its_rect() {
    // 高さ 16 の行。インクの幅が高さの 3/2 倍 (24) までは、字が 1 つの行とみなして広げない
    // (細い字も同じ)。それより 1 画素でも広ければ、広げる
    for (width, grows) in [(4, false), (16, false), (24, false), (25, true), (32, true)] {
        let page = binary(64, 56, |x, y| {
            (20..36).contains(&y) && (8..8 + width).contains(&x) && (x % 4 < 2 || x == 7 + width)
        });
        let rect = Rect::new(8, 20, width as u32, 16);
        let expected = if grows {
            Rect::new(8, 18, width as u32, 20)
        } else {
            rect
        };
        assert_eq!(
            with_row_margins(&page, Ink::Strokes, rect),
            expected,
            "{width}"
        );
        // 枠が広くても、インクの幅で決める (1 字の画像の行は、ページの幅の枠になる)
        let whole = Rect::new(0, 20, 64, 16);
        let expected = if grows {
            Rect::new(0, 18, 64, 20)
        } else {
            whole
        };
        assert_eq!(
            with_row_margins(&page, Ink::Strokes, whole),
            expected,
            "{width}"
        );
    }
    // インクの無い枠も、そのまま (インクの外接矩形が空で、幅が高さの 3/2 倍までに当たる)
    let blank = binary(64, 56, |_, _| false);
    let rect = Rect::new(8, 20, 48, 16);
    assert_eq!(with_row_margins(&blank, Ink::Strokes, rect), rect);
}

#[test]
fn a_filled_band_keeps_its_rect() {
    // 明暗が逆の面の帯 (y 20..60 の塗り。中に字の抜け)。帯の上下の端は面の地なので、広げない
    let band = binary(120, 80, |x, y| {
        let hole = (32..48).contains(&y) && (30..90).contains(&x) && x % 20 < 12;
        (20..60).contains(&y) && (10..110).contains(&x) && !hole
    });
    let rect = Rect::new(10, 20, 100, 40);
    assert!(is_filled_surface(&band, rect, Direction::Horizontal));
    assert_eq!(with_row_margins(&band, Ink::Strokes, rect), rect);
    // 局所のしきい値の二値の画像 (インクは字のまわりの縁) では、面の帯と見ない
    assert_eq!(
        with_row_margins(&band, Ink::Rims, rect),
        Rect::new(10, 15, 100, 50)
    );
}

#[test]
fn lines_with_a_narrow_gap_share_its_blank_rows() {
    // 高さ 16 の 2 行 (y 10..26 と 27..43) の間は 1 行。どちらの枠も、その 1 行を含み、反対の
    // 側も 1 行だけ広がる。行ごとに、広げる前の枠から決めるので、順には依らない
    let page = binary(200, 64, |x, y| word(x, y, 10..26) || word(x, y, 27..43));
    let mut lines = detect_lines(&page, Ink::Strokes, false).unwrap();
    assert_eq!(
        spans(&lines.layout.lines),
        [(36, 10, 120, 16), (36, 27, 120, 16)]
    );
    include_row_margins(&page, Ink::Strokes, &mut lines);
    assert_eq!(
        spans(&lines.layout.lines),
        [(36, 9, 120, 18), (36, 26, 120, 18)]
    );
    lines.candidates.reverse();
    lines.layout.lines.reverse();
    let mut again = detect_lines(&page, Ink::Strokes, false).unwrap();
    again.candidates.reverse();
    again.layout.lines.reverse();
    include_row_margins(&page, Ink::Strokes, &mut again);
    assert_eq!(again.layout.lines, lines.layout.lines);
}
