use super::*;
use crate::diagnostics::LineMethod;
use crate::layout::regions::columns;
use crate::layout::shapes::inside_column_frame;
use crate::layout::tests::{binary, detect_lines, glyphs, spans};
use crate::layout::{Candidate, Lines, ruled_columns};
use crate::testutil::plane;

#[test]
fn orientation_follows_the_sharper_projection() {
    let bars = binary(200, 100, |x, y| {
        ((20..30).contains(&y) || (60..70).contains(&y)) && (10..190).contains(&x)
    });
    assert_eq!(
        detect_orientation(&bars, Ink::Strokes).detected,
        Orientation::Horizontal
    );
    let columns = binary(200, 200, |x, y| {
        (10..190).contains(&y)
            && ((20..35).contains(&x) || (80..95).contains(&x) || (140..155).contains(&x))
    });
    assert_eq!(
        detect_orientation(&columns, Ink::Strokes).detected,
        Orientation::Vertical
    );
    let blank = binary(100, 100, |_, _| false);
    let empty = detect_orientation(&blank, Ink::Strokes);
    assert_eq!((empty.row_sharpness, empty.column_sharpness), (0.0, 0.0));
    assert_eq!(empty.used, Orientation::Horizontal);
    assert!(looks_vertical(100, 150));
    assert!(!looks_vertical(100, 149));
}

#[test]
fn wide_vertical_pages_keep_every_column_in_reading_order() {
    for columns in [2, 3, 5, 8, 32] {
        let page = binary(16 + columns * 24, 120, |x, y| {
            (8..8 + columns * 24).contains(&x)
                && (x - 8) % 24 < 11
                && (10..106).contains(&y)
                && (y - 10) % 12 < 10
        });
        let lines = detect_lines(&page, Ink::Strokes, false).unwrap();
        assert_eq!(lines.orientation.used, Orientation::Vertical);
        assert!(lines.layout.panel_refinement.is_none());
        assert_eq!(lines.candidates.len(), columns);
        for (i, line) in lines.candidates.iter().enumerate() {
            assert_eq!(line.direction, Direction::Vertical);
            assert_eq!(line.rect.x as usize, 8 + (columns - 1 - i) * 24);
        }
        // 同じ字を横に詰め、行間を広く取ったページ。
        let horizontal = binary(page.height, page.width, |x, y| page.at(y, x) == 0);
        assert_eq!(
            detect_lines(&horizontal, Ink::Strokes, false)
                .unwrap()
                .candidates
                .len(),
            columns
        );
        assert_ne!(
            detect_orientation(&horizontal, Ink::Strokes).used,
            Orientation::Vertical
        );
    }
}

#[test]
fn square_glyphs_in_a_single_column_can_outweigh_the_projections() {
    let page = binary(20, 156, |x, y| {
        (2..18).contains(&x) && (8..148).contains(&y) && (y - 8) % 20 < 15
    });
    let lines = detect_lines(&page, Ink::Strokes, false).unwrap();
    assert_ne!(lines.orientation.detected, Orientation::Vertical);
    assert_eq!(lines.orientation.used, Orientation::Vertical);
    assert_eq!(spans(&lines.layout.lines), [(2, 0, 16, 156)]);

    // 同じ幅の帯でも、薄い横書きの行や、間が大きく空いたラベルはまとめない。
    for (height, pitch) in [(4, 20), (15, 44)] {
        let p = binary(20, 200, |x, y| (2..18).contains(&x) && y % pitch < height);
        assert_ne!(
            detect_orientation(&p, Ink::Strokes).used,
            Orientation::Vertical
        );
    }
}

/// 横書きの短い行を `pitch` 行ごとに積んだページ。行は、幅 `glyph` の字を `gap` の空きで並べたもの。
fn stacked_rows(
    (left, width): (usize, usize),
    (glyph, gap, count): (usize, usize, usize),
    (height, pitch, rows): (usize, usize, usize),
) -> Plane {
    binary(width, rows * pitch, |x, y| {
        let inside = (left..left + count * (glyph + gap)).contains(&x);
        inside && (x - left) % (glyph + gap) < glyph && y % pitch < height
    })
}

#[test]
fn margins_do_not_turn_stacked_rows_into_columns() {
    // 14 px の 2 桁の数のように、幅 7 の字が 1 画素の空きで 2 つ並ぶ高さ 10 の行を、22 行ごとに 5 つ
    for left in [1, 6, 30] {
        for width in [40, 50, 62, 73] {
            let page = stacked_rows((left, left + width), (7, 1, 2), (10, 22, 5));
            if !looks_vertical(page.width as u32, page.height as u32) {
                continue;
            }
            assert_ne!(
                detect_orientation(&page, Ink::Strokes).used,
                Orientation::Vertical,
                "margin {left}, width {width}"
            );
        }
    }
    // 字の間が射影でつながり、列の帯が 1 本になる行。幅 24 の帯を、高さ 11 で 7 つ
    let page = binary(72, 7 * 16, |x, y| (8..32).contains(&x) && y % 16 < 11);
    let info = detect_orientation(&page, Ink::Strokes);
    assert_eq!(info.detected, Orientation::Vertical);
    assert_ne!(info.used, Orientation::Vertical);
}

#[test]
fn margins_leave_columns_vertical() {
    // 横と縦を入れ替えると、字の間隔が詰まった縦の列になる。列の間は字の間より広い
    for left in [1, 6, 30] {
        let rows = stacked_rows((left, left + 150), (10, 2, 10), (10, 22, 3));
        let page = binary(rows.height, rows.width, |x, y| rows.at(y, x) == 0);
        assert!(looks_vertical(page.width as u32, page.height as u32));
        assert_eq!(
            detect_orientation(&page, Ink::Strokes).used,
            Orientation::Vertical,
            "margin {left}"
        );
    }
}

/// `#` をインクにした二値のページ。
fn drawn(art: &str) -> Plane {
    let rows: Vec<_> = art.lines().map(str::as_bytes).collect();
    binary(rows[0].len(), rows.len(), |x, y| rows[y][x] == b'#')
}

/// 幅 16 の列を x 8 から置いた、幅 32 のページ。`bands` は列のインクのある行の範囲。
fn column_page(height: usize, bands: &[Range<usize>]) -> Plane {
    binary(32, height, |x, y| {
        (8..24).contains(&x) && bands.iter().any(|band| band.contains(&y))
    })
}

fn is_single_glyph_column(page: &Plane, ink: Ink) -> bool {
    let rows: Vec<f64> = (0..page.height)
        .map(|y| page.row(y).iter().filter(|&&v| v == 0).count() as f64)
        .collect();
    let columns: Vec<f64> = column_counts(page, |v| v == 0)
        .into_iter()
        .map(|n| n as f64)
        .collect();
    has_single_glyph_column(page, ink, &rows, &columns)
}

#[test]
fn touching_and_broken_glyphs_still_make_a_single_column() {
    // 明るい地に BIZ UDGothic 16 px で組んだ縦の 1 列を二値化したもの。字と字が触れた行の帯は
    // 2〜3 字分の高さになり、「覧」「認」は 1 行の空きで 2 つに割れ、「一」は 1 行しかない。
    for (art, glyphs) in [
        // 通知の一覧を表示する
        (
            include_str!("../../../tests/data/vertical-column-1.txt"),
            10,
        ),
        // 一時停止中の申請
        (include_str!("../../../tests/data/vertical-column-2.txt"), 8),
        // 承認済みの一覧
        (include_str!("../../../tests/data/vertical-column-3.txt"), 7),
    ] {
        let page = drawn(art);
        assert_eq!((page.width, page.height), (32, 16 * glyphs + 16));
        let lines = detect_lines(&page, Ink::Strokes, false).unwrap();
        assert_ne!(lines.orientation.detected, Orientation::Vertical);
        assert_eq!(lines.orientation.used, Orientation::Vertical);
        assert_eq!(lines.candidates.len(), 1, "{glyphs} glyphs");
        assert_eq!(lines.candidates[0].direction, Direction::Vertical);
        // 文字のまわりの縁がインクのページは、升目に区切らない。
        assert!(!is_single_glyph_column(&page, Ink::Rims));
    }
}

#[test]
fn a_column_is_cut_into_glyph_cells_only_at_breaks_between_glyphs() {
    // 字の高さの帯は 4 本で、インクの範囲の半分に届かない (「認」と「覧」が割れ、「一」は 1 行)。
    let broken = [
        1..15,
        17..24,
        25..31,
        32..47,
        50..63,
        66..78,
        87..88,
        97..102,
        103..111,
    ];
    assert!(is_single_glyph_column(
        &column_page(120, &broken),
        Ink::Strokes
    ));
    assert!(!is_single_glyph_column(
        &column_page(120, &broken),
        Ink::Rims
    ));
    // 「一」が先頭や末尾に来ても、端の半端な升目は空の升目に数えない (字の高さの帯は 2 本)。
    for bands in [
        [7..8, 17..31, 33..37, 38..47, 49..59, 60..63, 65..79],
        [1..15, 17..21, 22..31, 33..43, 44..47, 49..63, 71..72],
    ] {
        assert!(
            is_single_glyph_column(&column_page(88, &bands), Ink::Strokes),
            "{bands:?}"
        );
    }

    // 字の高さの帯が 2 本あっても、塗り面は升目に切らない (切る位置の上下でインクが続く)。
    let figure = column_page(112, &[8..23, 24..39, 40..104]);
    assert!(!is_single_glyph_column(&figure, Ink::Strokes));
    // 高さ 16 の升目を 8 行目から順に詰めた列。升目は、空 (`None`) か、高さ 15 の字。
    // `Some(gap)` の字は、升目の上から `gap` 行目が空いて 2 つに割れている (0 は割れていない字)。
    let column = |cells: &[Option<usize>]| {
        let mut bands = Vec::new();
        for (k, cell) in cells.iter().enumerate() {
            let top = 8 + 16 * k;
            match *cell {
                None => {}
                Some(0) => bands.push(top..top + 15),
                Some(gap) => bands.extend([top..top + gap, top + gap + 1..top + 15]),
            }
        }
        column_page(16 * cells.len() + 16, &bands)
    };
    let whole = Some(0);
    // 割れた字が続く列も、升目に区切ると字の高さになる (字の高さの帯は 3 本)。
    let packed = [
        whole,
        whole,
        Some(6),
        Some(9),
        Some(7),
        Some(4),
        Some(10),
        whole,
    ];
    assert!(is_single_glyph_column(&column(&packed), Ink::Strokes));
    // 途中の升目が空なら、字の間を空けたラベルの並び。
    let mut spaced = packed;
    spaced[5] = None;
    assert!(!is_single_glyph_column(&column(&spaced), Ink::Strokes));
    // 字の高さの帯が 1 本だけの列は、升目で確かめない。
    assert!(!is_single_glyph_column(
        &column(&packed[1..7]),
        Ink::Strokes
    ));
}

#[test]
fn rows_of_small_glyphs_are_not_cut_into_glyph_cells() {
    // 幅 32 に小さい字が 4 つ並んだ高さ 7 の行を、8 行ごとに 16 行積む。字の位置は行ごとにずれ、
    // 列の間の空きはそろわない。`joined` の行は、下の行と画でつながる。
    let page = |joined: &[usize]| {
        binary(32, 136, |x, y| {
            let (line, row) = ((y.max(4) - 4) / 8, (y.max(4) - 4) % 8);
            (4..132).contains(&y)
                && if row < 7 {
                    (x + 3 * line) % 8 < 6
                } else {
                    joined.contains(&line) && x % 8 == 2
                }
        })
    };
    // 3 行分の帯 (高さ 23) が 2 本あり、4 行分の升目にも区切れる。しかし行は、字より小さい周期で
    // 繰り返している。
    let stacked = page(&[0, 1, 4, 5]);
    assert!(!is_single_glyph_column(&stacked, Ink::Strokes));
    assert_eq!(
        detect_orientation(&stacked, Ink::Strokes).used,
        Orientation::Horizontal
    );
}

/// 縦書きの `count` 列のページ (高さ 192)。列は右から 32 画素ごとに置く。本文は 14 × 14 の字を
/// 16 画素ごとに 10 字 (y 17 から)、ルビは本文の 2 画素右に 7 × 7 の字を置く。`ruby` は、ルビの
/// 字の上端の、本文の 1 字目の升目の上端 (y 16) からの位置。
fn ruby_columns(count: usize, ruby: &[usize]) -> Plane {
    let width = 32 * count + 16;
    binary(width, 192, |x, y| {
        (0..count).any(|k| {
            let left = width - 32 - 32 * k;
            let body = (left + 1..left + 15).contains(&x)
                && (16..176).contains(&y)
                && (y - 16) % 16 >= 1
                && (y - 16) % 16 < 15;
            let annotation = (left + 17..left + 24).contains(&x)
                && ruby.iter().any(|&top| (17 + top..24 + top).contains(&y));
            body || annotation
        })
    })
}

#[test]
fn ruby_beside_glyph_columns_makes_a_page_vertical_at_any_aspect() {
    let words: Vec<_> = [0, 1, 2, 4, 5, 8, 9, 10, 14, 15]
        .iter()
        .map(|half| 8 * half)
        .collect();
    for (ruby, what) in [
        // 3・2・3・2 字の 4 語を、本文の字の半分の送りで並べる
        (words, "words"),
        // 字ごとに 1 字の読みを、字の上端 (肩付き) か上下の中央 (中付き) に置く
        ((0..10).map(|k| 16 * k).collect(), "one kana at the top"),
        (
            (0..10).map(|k| 16 * k + 4).collect(),
            "one kana at the middle",
        ),
    ] {
        // 高さが幅の 1.33 倍と 0.71 倍のページ。ルビが列の間を埋めるので、列の間の余白は狭い。
        for count in [4, 8] {
            let page = ruby_columns(count, &ruby);
            let orientation = detect_orientation(&page, Ink::Strokes);
            assert!(!orientation.looks_vertical);
            assert_eq!(
                orientation.used,
                Orientation::Vertical,
                "{what}, {count} columns"
            );
            let lines = detect_lines(&page, Ink::Strokes, true).unwrap();
            assert_eq!(lines.layout.method, LineMethod::Columns);
            assert_eq!(lines.candidates.len(), count);
            let (first, last) = (ruby[0] as u32, ruby[ruby.len() - 1] as u32);
            for (k, line) in lines.candidates.iter().enumerate() {
                let left = page.width as u32 - 32 - 32 * k as u32;
                assert_eq!(line.direction, Direction::Vertical);
                assert_eq!(line.rect.x, left + 1);
                let ruby = Rect::new(left + 17, 17 + first, 7, last - first + 7);
                assert_eq!(line.ruby, [ruby]);
            }
        }
    }
}

/// 縦書きの列 (16 × 16 の「口」の字を 18 画素ごとに `count` 字、上端 `top`、左端 `left`) の、字の画素か。
/// 字ごとに、左端と右端を 0〜2 画素ずらす。
fn glyph_column((x, y): (usize, usize), (left, top): (usize, usize), count: usize) -> bool {
    glyphs((y, x), (top, left), count, (16, 2))
}

#[test]
fn caps_of_a_thin_box_stay_out_of_the_column_but_text_bars_stay_inside() {
    for (closed, touching) in [(true, false), (false, false), (true, true)] {
        let img = binary(85, 160, |x, y| {
            let frame = (12..62).contains(&x) && (y == 8 || y == 148)
                || (x == 12 || x == 61) && (8..149).contains(&y) && (closed || y != 30);
            let text = (26..46).contains(&x) && [21, 59, 95, 136].contains(&y);
            frame || text || (touching && y == 9 && (15..59).contains(&x))
        });
        let col = Rect::new(26, 0, 20, 160);
        let clipped = inside_column_frame(&img, col, ink_bounds(&img, col));
        if closed && !touching {
            let inner = clipped.unwrap();
            assert_eq!(inner.y, 9);
            assert_eq!(inner.bottom(), 148);
            assert_eq!(ink_bounds(&img, inner), Rect::new(26, 21, 20, 116));
        } else {
            assert!(clipped.is_none());
        }
    }
}

fn ruled_dark_page(badge: Option<Rect>) -> Plane {
    plane(200, 160, |x, y| {
        if let Some(r) = badge
            && r.x as usize <= x
            && x < r.right() as usize
            && r.y as usize <= y
            && y < r.bottom() as usize
        {
            return if x == r.x as usize + 3 && (r.y as usize + 2..r.y as usize + 7).contains(&y) {
                32
            } else {
                236
            };
        }
        // この升目は本文一字の代わりに独立したラベルが載る。
        if badge.is_some() && (89..109).contains(&x) && (51..69).contains(&y) {
            return 32;
        }
        let text = [40, 90, 140]
            .iter()
            .any(|&left| glyph_column((x, y), (left, 16), 7));
        let rule = [30, 80, 130]
            .iter()
            .any(|&left| (left..left + 7).contains(&x))
            && (10..148).contains(&y);
        if text || rule { 236 } else { 32 }
    })
}

#[test]
fn dark_ruled_columns_have_local_inputs_and_keep_the_page_polarity() {
    let page = ruled_dark_page(None);
    let input = page.to_image().unwrap();
    let engine = crate::testutil::tiny_engine();
    for ruby_separation in [false, true] {
        let prep = engine
            .prepare(
                &input,
                &crate::Options {
                    ruby_separation,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(!prep.inversion.inverted && prep.inverted_gray.is_none());
        assert_eq!(prep.orientation.used, Orientation::Vertical);
        assert_eq!(prep.layout.ruled_columns.as_ref().unwrap().rules.len(), 3);
        assert_eq!(prep.lines.len(), 3);
        assert!(
            prep.lines
                .iter()
                .all(|l| l.direction == Direction::Vertical)
        );
        assert!(prep.lines.windows(2).all(|p| p[0].rect.x > p[1].rect.x));
    }
}

#[test]
fn a_frame_and_its_dividers_leave_the_same_text_columns_as_the_unruled_page() {
    let text = |x, y| {
        [36, 82, 128]
            .iter()
            .any(|&left| glyph_column((x, y), (left, 16), 7))
    };
    let unruled = binary(190, 162, text);
    for ruby in [false, true] {
        let clean = detect_lines(&unruled, Ink::Strokes, ruby).unwrap();
        assert_eq!(clean.candidates.len(), 3);
        for grid in [false, true] {
            let ruled = binary(190, 162, |x, y| {
                let frame = (16..168).contains(&x)
                    && ((6..9).contains(&y) || (149..152).contains(&y))
                    || (6..152).contains(&y) && ((16..19).contains(&x) || (165..168).contains(&x));
                let divider = grid && (9..149).contains(&y) && (65..68).contains(&x);
                text(x, y) || frame || divider
            });
            assert_eq!(columns(&ruled).len(), 1);
            let got = detect_lines(&ruled, Ink::Strokes, ruby).unwrap();
            assert_eq!(got.orientation.used, Orientation::Vertical);
            let spans = |page: &Plane, lines: &Lines| {
                lines
                    .candidates
                    .iter()
                    .map(|line| (ink_bounds(page, line.rect), line.direction, &line.ruby))
                    .map(|(bounds, dir, ruby)| (bounds, dir, ruby.clone()))
                    .collect::<Vec<_>>()
            };
            assert_eq!(spans(&ruled, &got), spans(&unruled, &clean));

            let mut touching = ruled.clone();
            touching.data[9 * 190 + 38..9 * 190 + 50].fill(0);
            assert!(ruled_columns::columns_in_frame(&touching).is_none());
        }
    }
}

#[test]
fn regularly_spaced_solid_squares_inside_a_frame_are_not_text_columns() {
    let page = binary(190, 162, |x, y| {
        let frame = (16..168).contains(&x) && (y == 6 || y == 151)
            || (6..152).contains(&y) && (x == 16 || x == 167);
        let square = [36, 82, 128]
            .iter()
            .any(|&left| (left..left + 16).contains(&x))
            && (16..141).contains(&y)
            && (y - 16) % 18 < 16;
        frame || square
    });
    assert!(ruled_columns::columns_in_frame(&page).is_none());
}

#[test]
fn a_dark_grid_with_a_solid_frame_recovers_its_columns() {
    let gray = ruled_dark_page(None);
    let framed = plane(200, 160, |x, y| {
        let in_outer = (20..174).contains(&x) && (4..154).contains(&y);
        let in_inner = (26..168).contains(&x) && (10..148).contains(&y);
        if in_outer && !in_inner {
            236
        } else {
            gray.at(x, y)
        }
    });
    let engine = crate::testutil::tiny_engine();
    let prep = engine
        .prepare(&framed.to_image().unwrap(), &Default::default())
        .unwrap();
    assert!(!prep.inversion.inverted);
    assert_eq!(prep.orientation.used, Orientation::Vertical);
    assert_eq!(prep.layout.ruled_columns.unwrap().rules.len(), 7);
    assert_eq!(prep.lines.len(), 3);
}

#[test]
fn a_small_badge_retains_its_original_input_in_the_ruled_columns() {
    let badge = Rect::new(95, 52, 7, 9);
    let gray = ruled_dark_page(Some(badge));
    let (inversion, binary, how) = crate::binarize::binarize_page(&mut gray.clone());
    let label = Candidate::label(
        badge,
        plane(11, 13, |x, y| if x == 4 && y > 2 { 0 } else { 255 }),
    );
    for ruby in [false, true] {
        let mut initial = crate::layout::detect_lines(&binary, &gray, how.ink(), ruby).unwrap();
        initial.candidates = vec![label.clone()];
        ruled_columns::recover(&gray, inversion.threshold, ruby, &mut initial).unwrap();
        assert_eq!(initial.orientation.used, Orientation::Mixed);
        assert_eq!(
            initial.layout.ruled_columns.as_ref().unwrap().labels,
            [badge]
        );
        assert!(initial.candidates.contains(&label));
        assert_eq!(
            initial.layout.lines,
            initial
                .candidates
                .iter()
                .map(|c| c.rect)
                .collect::<Vec<_>>()
        );
        let mut overlaps = crate::layout::detect_lines(&binary, &gray, how.ink(), ruby).unwrap();
        let second = Candidate::label(Rect::new(100, 56, 7, 9), plane(7, 9, |_, _| 63));
        overlaps.candidates = vec![label.clone(), second.clone()];
        ruled_columns::recover(&gray, inversion.threshold, ruby, &mut overlaps).unwrap();
        assert_eq!(overlaps.candidates, [label.clone(), second]);
    }
}

/// 縦長でない縦書きのページ (幅 240・高さ 200)。右から、ページの列 2 本 (x 200・168)、見出しの列
/// (x 136、3 字)、8 画素あけて明暗が逆の面 (x 88..128、y 8..192。中に縦書きの 1 列の字の抜け)。
fn vertical_page_with_a_panel(x: usize, y: usize) -> bool {
    let panel =
        (88..128).contains(&x) && (8..192).contains(&y) && !glyph_column((x, y), (100, 16), 9);
    glyph_column((x, y), (200, 16), 9)
        || glyph_column((x, y), (168, 16), 7)
        || glyph_column((x, y), (136, 16), 3)
        || panel
}

#[test]
fn rules_beside_vertical_columns_do_not_hide_the_glyph_spacing() {
    for border in [false, true] {
        let page = binary(200, 160, |x, y| {
            let text = [40, 90, 140]
                .iter()
                .any(|&left| glyph_column((x, y), (left, 16), 7));
            let divider = (70..72).contains(&x) && (8..152).contains(&y);
            let frame = (24..170).contains(&x)
                && (6..154).contains(&y)
                && (!(26..168).contains(&x) || !(8..152).contains(&y));
            text || divider || (border && frame)
        });
        let orientation = detect_orientation(&page, Ink::Strokes);
        assert!(!orientation.looks_vertical);
        assert_eq!(orientation.used, Orientation::Vertical);
        assert_eq!(
            detect_lines(&page, Ink::Strokes, false)
                .unwrap()
                .layout
                .method,
            LineMethod::Columns
        );
        assert_ne!(
            detect_orientation(&page, Ink::Rims).used,
            Orientation::Vertical
        );
    }
}

#[test]
fn four_rows_of_single_character_table_cells_beside_a_rule_stay_horizontal() {
    let page = binary(200, 160, |x, y| {
        [40, 90, 140]
            .iter()
            .any(|&left| glyph_column((x, y), (left, 16), 4))
            || ((70..72).contains(&x) && (8..96).contains(&y))
    });
    assert_ne!(
        detect_orientation(&page, Ink::Strokes).used,
        Orientation::Vertical
    );
}

#[test]
fn a_panel_column_does_not_make_a_vertical_page_horizontal() {
    // 面の列は、どの行にもインク (面の地) があるので、行の射影を 1 本の帯にし、字の間の空きを
    // 隠す。面の列を除いた射影では、字の列が詰めて並び、列の間に広い余白があるので、縦書き
    let page = binary(240, 200, vertical_page_with_a_panel);
    let orientation = detect_orientation(&page, Ink::Strokes);
    assert!(!orientation.looks_vertical);
    assert_eq!(orientation.used, Orientation::Vertical);
    let lines = detect_lines(&page, Ink::Strokes, true).unwrap();
    assert_eq!(lines.layout.method, LineMethod::Columns);
    let lefts: Vec<u32> = lines.candidates.iter().map(|c| c.rect.x).collect();
    assert_eq!(lefts, [200, 168, 136, 88]);
    assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
    // 局所のしきい値の二値の画像 (Ink::Rims) では、面の帯を見分けないので、今までどおり
    assert_ne!(
        detect_orientation(&page, Ink::Rims).used,
        Orientation::Vertical
    );
}

#[test]
fn horizontal_pages_beside_filled_bands_stay_horizontal() {
    // 横書きのメニュー (16 × 16 の字の 5 行) の左に、幅 32 の塗りの帯 (ページの高さ)
    let menu = binary(240, 180, |x, y| {
        let item = (0..5).any(|k| glyphs((x, y), (56, 16 + 32 * k), 3 + k % 3, (16, 2)));
        item || (0..32).contains(&x)
    });
    // 1 字のセルを 4 段 (18 画素ごと) に詰めた 2 列の表。中央の太い罫 (幅 16) の左右 2 画素に
    // セルがある。罫を除いても、列の間は 2 画素の空白で、罫の幅を足した広い間にはならない
    let table = binary(120, 116, |x, y| {
        let rule = (52..68).contains(&x) && (8..108).contains(&y);
        rule || glyph_column((x, y), (34, 18), 4) || glyph_column((x, y), (70, 18), 4)
    });
    // 横書きの 1 行の右に、幅 32 の塗りの帯
    let line = binary(320, 48, |x, y| {
        glyphs((x, y), (16, 16), 12, (16, 2)) || (288..320).contains(&x)
    });
    // 横書きの 6 行と、右端の幅 12 のスクロールバー (塗りの溝)
    let scroll = binary(320, 220, |x, y| {
        (0..6).any(|k| glyphs((x, y), (16, 16 + 32 * k), 14, (16, 2))) || (308..320).contains(&x)
    });
    for (page, what) in [
        (menu, "menu"),
        (table, "table"),
        (line, "line"),
        (scroll, "scroll"),
    ] {
        let orientation = detect_orientation(&page, Ink::Strokes);
        assert!(!orientation.looks_vertical, "{what}");
        assert_ne!(orientation.used, Orientation::Vertical, "{what}");
    }
}

/// 横書きの表。`groups` 組のラベルの列と値の列を 16 画素あけて横に並べ、`rows` 行を
/// `pitch` 画素ごとに置く。ラベルは 16 画素の升目 `label` 字の幅 (左右に 1 画素あける。行ごとに
/// 字の形が違うので、列の射影では字の間が埋まる) で、行の画素目 `row` のうち `label_rows(row)`
/// が真の行に置く。値は幅 `value` の字で、行の `value_rows` 画素目に、ラベルの 2 画素右に置く。
fn label_table(
    groups: usize,
    rows: usize,
    pitch: usize,
    (label, label_rows): (usize, fn(usize) -> bool),
    (value, value_rows): (usize, Range<usize>),
) -> Plane {
    let group = 16 * label + 1 + value;
    let width = 16 + groups * group + (groups - 1) * 16 + 16;
    binary(width, 16 + rows * pitch + 16, |x, y| {
        if !(16..16 + rows * pitch).contains(&y) {
            return false;
        }
        let row = (y - 16) % pitch;
        (0..groups).any(|g| {
            let left = 16 + g * (group + 16);
            let glyphs = (left + 1..left + 16 * label - 1).contains(&x) && label_rows(row);
            let number =
                (left + 16 * label + 1..left + group).contains(&x) && value_rows.contains(&row);
            glyphs || number
        })
    })
}

/// 行の 1〜14 画素目を占めるラベル。
fn glyph(row: usize) -> bool {
    (1..15).contains(&row)
}

#[test]
fn tables_of_labels_and_values_stay_horizontal_on_pages_that_are_not_tall() {
    for (page, what) in [
        // 2 字のラベルの列は、行の帯 (1 字の高さ) が列の幅より低く、字の列にならない
        (
            label_table(2, 6, 24, (2, glyph), (7, 5..15)),
            "two-glyph labels",
        ),
        // 1 字のラベルの列は字の列になるが、値は本文と同じ大きさの字 (高さが列の幅の 3/4 ほど)
        (
            label_table(3, 7, 20, (1, glyph), (8, 4..15)),
            "one-glyph labels",
        ),
        // 値が小さい字 (高さが列の幅の 3/5 以下) でも、行ごとに 1 つずつ、ラベルと下端がそろう
        (
            label_table(3, 7, 20, (1, glyph), (8, 7..15)),
            "small values",
        ),
        // ラベルの下の画が離れていて (行の 0〜11 画素目と 16 画素目)、値の下端 (15 画素目) より
        // 1 画素下で終わる。値の下端の行で本文の列が空いていても、行の値と数える
        (
            label_table(3, 7, 20, (1, |row| row < 12 || row == 16), (8, 8..16)),
            "a label with a detached stroke below the value",
        ),
    ] {
        // 値の列は、ラベルの列の右に付いた細い列 (ルビの列の形) になる
        let (_, columns, _) = projections(&page);
        let annotated = AnnotatedColumns::find(&page, &columns).expect(what);
        assert!(
            !annotated.is_ruby_beside_glyph_columns(&page, Ink::Strokes),
            "{what}"
        );
        let orientation = detect_orientation(&page, Ink::Strokes);
        assert!(!orientation.looks_vertical, "{what}");
        assert_ne!(orientation.used, Orientation::Vertical, "{what}");
    }
}

#[test]
fn tall_pages_take_the_ruby_columns_only_when_the_projections_are_mixed() {
    // 値を行の上端に置いた表 (肩付きのルビと同じ形) を、下に余白を足して縦長にしたページ。
    // 縦長でないページなら、ルビの付いた列と見分けない形。縦長のページは、射影の鋭さが横書き
    // なら、今までどおり、細い列が本文の右に付いていても横書きにする。
    let table = label_table(3, 7, 20, (1, glyph), (8, 1..9));
    let page = binary(table.width, 320, |x, y| {
        y < table.height && table.at(x, y) == 0
    });
    let (_, columns, info) = projections(&page);
    assert!(info.looks_vertical);
    assert_eq!(info.detected, Orientation::Horizontal);
    let annotated = AnnotatedColumns::find(&page, &columns).unwrap();
    assert!(annotated.is_ruby_beside_glyph_columns(&page, Ink::Strokes));
    assert_eq!(
        detect_orientation(&page, Ink::Strokes).used,
        Orientation::Horizontal
    );
}
