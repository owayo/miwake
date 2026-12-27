use miwake_core::Image;

use super::*;
use crate::binarize::Ink;
use crate::diagnostics::LineMethod;
use crate::layout::tests::{binary, detect_lines, glyphs, outline, spans, turned, turned_span};

/// ページの 2 行 (y 10・42)、見出し (y 74..90、x 20..144)、そのすぐ下 (8 画素あけた y 98 から) の
/// 高さ `height` の面のインクか。面は、ページと明暗が逆 (二値の画像では地がインク) で、中の 1 行の
/// 字がインクの抜けになる。
fn heading_above_a_panel(x: usize, y: usize, height: usize) -> bool {
    let page = glyphs((x, y), (20, 10), 12, (16, 2))
        || glyphs((x, y), (20, 42), 9, (16, 2))
        || glyphs((x, y), (20, 74), 7, (16, 2));
    let panel = (16..384).contains(&x)
        && (98..98 + height).contains(&y)
        && !glyphs((x, y), (40, 98 + (height - 16) / 2), 12, (16, 2));
    page || panel
}

#[test]
fn a_line_just_above_a_panel_of_reverse_brightness_is_not_its_ruby() {
    // 面は、射影では 1 行 (帯) になり、見出しは帯に対してルビの大きさと位置の条件に合う。帯は字の
    // 行ではないので、見出しは帯のルビにならず、ルビを分けるかによらず行に残る
    for height in [63, 64] {
        let page = binary(400, 98 + height + 16, |x, y| {
            heading_above_a_panel(x, y, height)
        });
        let band = (0, 98, 400, height as u32);
        for ruby in [false, true] {
            let lines = detect_lines(&page, Ink::Strokes, ruby).unwrap();
            assert_eq!(lines.layout.method, LineMethod::Projection);
            let detected = [(0, 10, 400, 16), (0, 42, 400, 16), (0, 74, 400, 16), band];
            assert_eq!(spans(&lines.layout.detected), detected);
            assert_eq!(
                spans(&lines.layout.after_ruby),
                detected,
                "{height}, {ruby}"
            );
            let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
            assert_eq!(
                spans(&rects),
                [
                    (16, 10, 222, 16),
                    (16, 42, 168, 16),
                    (16, 74, 132, 16),
                    band
                ]
            );
            assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
            if let Some(splits) = &lines.layout.ruby {
                assert_eq!(splits.len(), 4);
                assert!(splits.iter().all(|split| split.ruby.is_empty()));
            }
        }
    }
}

#[test]
fn a_line_just_above_a_panel_is_kept_when_the_panel_is_read_label_by_label() {
    use crate::Options;
    use crate::diagnostics::LineOrigin::{Kept, PanelLabel};
    use miwake_core::Layout;

    // 高さ 64 の帯は、面の中のラベルに分け直す (63 の帯は分け直さない)。見出しは、どちらでも帯の
    // 前に、そのまま残る
    let engine = crate::testutil::tiny_engine();
    for height in [63, 64] {
        let image = Image::from_fn_u8(400, 98 + height + 16, Layout::Gray, |x, y, _| {
            if heading_above_a_panel(x as usize, y as usize, height as usize) {
                30
            } else {
                235
            }
        })
        .unwrap();
        for ruby_separation in [false, true] {
            let options = Options {
                ruby_separation,
                ..Options::default()
            };
            let prep = engine.prepare(&image, &options).unwrap();
            // 見出しの行 (y 74..90) の矩形は、上下に 2 行ずつの余白を含む
            assert_eq!(prep.layout.lines[2], Rect::new(16, 72, 132, 20));
            assert!(prep.lines.iter().all(|line| line.ruby.is_empty()));
            let refinement = prep.layout.panel_refinement.as_ref();
            assert_eq!(refinement.is_some(), height == 64, "{height}");
            if let Some(refinement) = refinement {
                let (kept, labels) = refinement.origins.split_at(3);
                assert_eq!(kept, [Kept(0), Kept(1), Kept(2)]);
                // 分け直す前の記録は、余白を含める前の矩形のまま
                assert_eq!(refinement.before[2], Rect::new(16, 74, 132, 16));
                assert!(!labels.is_empty());
                assert!(labels.iter().all(|&origin| origin == PanelLabel(3)));
            } else {
                assert_eq!(prep.layout.lines.len(), 4);
            }
        }
    }
}

#[test]
fn ruby_stays_with_bold_underlined_and_boxed_lines() {
    // 3 行の本文の上に、2 画素あけてルビ (高さ 7)。本文は、太字 (画の太さ 5) の行、下端に 3 画素の
    // 下線を付けた行、3 画素の枠で囲んだ行。太字の行はインクの割合が高いが、上端と下端の走査線は
    // 字の一部しか通らない。下線の行は、下端の側だけ、幅の全体がインクの走査線が続く。枠の行は
    // 上下とも続くが、インクの割合が低い。どれも面の帯ではないので、ルビは本文に付く
    let p = binary(400, 170, |x, y| {
        let ruby =
            |top| glyphs((x, y), (56, top), 4, (7, 1)) || glyphs((x, y), (164, top), 3, (7, 1));
        let bold = ruby(10) || glyphs((x, y), (20, 19), 14, (16, 5));
        let underlined = ruby(60)
            || glyphs((x, y), (20, 69), 14, (16, 2))
            || ((85..88).contains(&y) && (20..270).contains(&x));
        let frame = (119..144).contains(&y)
            && (14..292).contains(&x)
            && !((122..141).contains(&y) && (17..289).contains(&x));
        let boxed = ruby(110) || frame || glyphs((x, y), (20, 124), 14, (16, 2));
        bold || underlined || boxed
    });
    let lines = detect_lines(&p, Ink::Strokes, true).unwrap();
    assert_eq!(lines.layout.method, LineMethod::Projection);
    assert_eq!(lines.layout.detected.len(), 6);
    let bodies: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
    assert_eq!(
        spans(&bodies),
        [(16, 19, 258, 16), (16, 69, 258, 19), (8, 119, 290, 25)]
    );
    for (line, top) in lines.candidates.iter().zip([10, 60, 110]) {
        assert_eq!(line.ruby, [Rect::new(56, top, 133, 7)]);
    }
    let without = detect_lines(&p, Ink::Strokes, false).unwrap();
    assert_eq!(without.candidates.len(), 3);
}

#[test]
fn rules_along_a_line_are_left_out_of_its_text_ink() {
    // 14 字の行 (y 10..26) の下端に続く、3 画素の下線。罫を除くと、字のインクだけが残る
    let text = |x: usize, y: usize| glyphs((x, y), (20, 10), 14, (16, 2));
    let underline = |x: usize, y: usize| (26..29).contains(&y) && (20..270).contains(&x);
    let p = binary(300, 40, |x, y| text(x, y) || underline(x, y));
    let row = ink_bounds(&p, p.bounds());
    assert_eq!(row, Rect::new(20, 10, 250, 19));
    let letters = Rect::new(20, 10, 250, 16);
    assert_eq!(text_ink(&p, row, Direction::Horizontal), letters);
    // 上下の罫 (上は 2 画素あけた 2 画素の線)
    let ruled = binary(300, 40, |x, y| {
        text(x, y) || underline(x, y) || ((6..8).contains(&y) && (20..270).contains(&x))
    });
    let row = ink_bounds(&ruled, ruled.bounds());
    assert_eq!(row, Rect::new(20, 6, 250, 23));
    assert_eq!(text_ink(&ruled, row, Direction::Horizontal), letters);
    // 縦書きの列の傍線
    let column = turned(300, 40, |x, y| text(x, y) || underline(x, y));
    let (x, y, w, h) = turned_span(40, (20, 10, 250, 16));
    assert_eq!(
        text_ink(
            &column,
            ink_bounds(&column, column.bounds()),
            Direction::Vertical
        ),
        Rect::new(x, y, w, h)
    );
    // 罫の無い行、罫だけの行、1 字の中の長い画 (行が 1 字の枠より長くない) は、そのまま
    let plain = binary(300, 40, text);
    assert_eq!(text_ink(&plain, letters, Direction::Horizontal), letters);
    let line = binary(300, 40, underline);
    let bar = Rect::new(20, 26, 250, 3);
    assert_eq!(text_ink(&line, bar, Direction::Horizontal), bar);
    let glyph = binary(40, 40, |x, y| outline((x, y), 8..36, 10..31));
    let frame = Rect::new(8, 10, 28, 21);
    assert_eq!(text_ink(&glyph, frame, Direction::Horizontal), frame);
}

#[test]
fn ruby_of_a_heading_above_a_panel_goes_to_the_heading() {
    // 見出し (y 69..85) の上に 2 画素あけてルビ (y 60..67)、見出しのすぐ下に明暗が逆の面 (高さ 48)
    let p = binary(400, 157, |x, y| {
        let panel = (16..384).contains(&x)
            && (93..141).contains(&y)
            && !glyphs((x, y), (40, 109), 12, (16, 2));
        glyphs((x, y), (24, 60), 3, (7, 1)) || glyphs((x, y), (20, 69), 7, (16, 2)) || panel
    });
    let on = detect_lines(&p, Ink::Strokes, true).unwrap();
    let rects: Vec<Rect> = on.candidates.iter().map(|c| c.rect).collect();
    assert_eq!(spans(&rects), [(16, 69, 132, 16), (0, 93, 400, 48)]);
    assert_eq!(on.candidates[0].ruby, [Rect::new(24, 60, 25, 7)]);
    assert!(on.candidates[1].ruby.is_empty());
    let off = detect_lines(&p, Ink::Strokes, false).unwrap();
    let rects: Vec<Rect> = off.candidates.iter().map(|c| c.rect).collect();
    assert_eq!(spans(&rects), [(16, 69, 132, 16), (0, 93, 400, 48)]);
}

#[test]
fn a_line_above_a_panel_is_not_the_ruby_of_the_line_below_the_panel() {
    // 上から、高さ 10 の短い見出し、160 × 18 の帯 (明暗が逆の面)、高さ 47 の題を、中央にそろえて
    // 2 画素ずつあけて積んだページ。見出しは、大きさと位置では帯と題のどちらのルビにもなれ、親が
    // 決まらないので行に残る。帯を親子の候補から外しても、帯をはさむ題のルビにはしない
    let p = binary(300, 100, |x, y| {
        let band = (70..230).contains(&x)
            && (20..38).contains(&y)
            && !glyphs((x, y), (90, 24), 10, (10, 1));
        glyphs((x, y), (127, 8), 4, (10, 1)) || band || glyphs((x, y), (101, 40), 2, (48, 6))
    });
    for ruby in [false, true] {
        let lines = detect_lines(&p, Ink::Strokes, ruby).unwrap();
        assert_eq!(lines.layout.method, LineMethod::Projection);
        let detected = [(0, 8, 300, 10), (0, 20, 300, 18), (0, 40, 300, 47)];
        assert_eq!(spans(&lines.layout.detected), detected);
        assert_eq!(spans(&lines.layout.after_ruby), detected, "{ruby}");
        assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
    }
}

#[test]
fn a_column_just_right_of_a_panel_of_reverse_brightness_is_not_its_ruby() {
    // 見出しの行と面を、縦書きに回したページ。面は、射影では 1 列 (帯) になり、すぐ右の見出しの列は、
    // 帯に対してルビの大きさと位置の条件に合う。帯は字の列ではないので、見出しの列は帯のルビに
    // ならず、ルビを分けるかによらず列に残る
    for width in [32, 64] {
        let height = 98 + width + 16;
        let page = turned(400, height, |x, y| heading_above_a_panel(x, y, width));
        let rows = [(0, 10, 400, 16), (0, 42, 400, 16), (0, 74, 400, 16)];
        let detected: Vec<_> = rows
            .into_iter()
            .chain([(0, 98, 400, width as u32)])
            .map(|r| turned_span(height as u32, r))
            .collect();
        for ruby in [false, true] {
            let lines = detect_lines(&page, Ink::Strokes, ruby).unwrap();
            assert_eq!(lines.layout.method, LineMethod::Columns);
            assert_eq!(spans(&lines.layout.detected), detected);
            assert_eq!(spans(&lines.layout.after_ruby), detected, "{width}, {ruby}");
            assert_eq!(lines.candidates.len(), 4);
            assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
        }
    }
}

#[test]
fn ruby_of_a_column_just_right_of_a_panel_goes_to_the_column() {
    // 見出しの列 (幅 16) の右に 2 画素あけてルビの列 (幅 7)、見出しの列のすぐ左に明暗が逆の面
    // (幅 48)。ルビは見出しの列に付き、面の列には付かない
    let p = turned(400, 157, |x, y| {
        let panel = (16..384).contains(&x)
            && (93..141).contains(&y)
            && !glyphs((x, y), (40, 109), 12, (16, 2));
        glyphs((x, y), (24, 60), 3, (7, 1)) || glyphs((x, y), (20, 69), 7, (16, 2)) || panel
    });
    let on = detect_lines(&p, Ink::Strokes, true).unwrap();
    assert_eq!(on.layout.method, LineMethod::Columns);
    assert_eq!(on.candidates.len(), 2);
    assert_eq!(
        spans(&on.candidates[0].ruby),
        [turned_span(157, (24, 60, 25, 7))]
    );
    assert!(on.candidates[1].ruby.is_empty());
    let off = detect_lines(&p, Ink::Strokes, false).unwrap();
    assert_eq!(off.candidates.len(), 2);
}

#[test]
fn a_column_right_of_a_panel_is_not_the_ruby_of_the_column_left_of_the_panel() {
    // 右から、ページの 2 列 (幅 16)、幅 10 の短い見出しの列、18 × 160 の帯 (明暗が逆の面)、幅 47 の
    // 題の列を並べたページ。見出しから題までは、上下の中央にそろえて 2 画素ずつあける。見出しの列は、
    // 大きさと位置では帯と題のどちらのルビにもなれ、親が決まらないので列に残る。帯を親子の候補から
    // 外しても、帯をはさむ題のルビにはしない
    let p = turned(300, 150, |x, y| {
        let page = glyphs((x, y), (40, 4), 12, (16, 2)) || glyphs((x, y), (40, 28), 12, (16, 2));
        let band = (70..230).contains(&x)
            && (70..88).contains(&y)
            && !glyphs((x, y), (90, 74), 10, (10, 1));
        let heading = glyphs((x, y), (127, 58), 4, (10, 1));
        page || heading || band || glyphs((x, y), (101, 90), 2, (48, 6))
    });
    let rows = [(0, 4, 300, 16), (0, 28, 300, 16), (0, 58, 300, 10)];
    let detected: Vec<_> = rows
        .into_iter()
        .chain([(0, 70, 300, 18), (0, 90, 300, 47)])
        .map(|r| turned_span(150, r))
        .collect();
    for ruby in [false, true] {
        let lines = detect_lines(&p, Ink::Strokes, ruby).unwrap();
        assert_eq!(lines.layout.method, LineMethod::Columns);
        assert_eq!(spans(&lines.layout.detected), detected);
        assert_eq!(spans(&lines.layout.after_ruby), detected, "{ruby}");
        assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
    }
}

#[test]
fn ruby_stays_with_bold_side_lined_and_boxed_columns() {
    // 太字 (画の太さ 5) の列、左に 3 画素の傍線を引いた列、3 画素の枠で囲んだ列の、右に 2 画素
    // あけてルビの列 (幅 7)。太字の列は字と字の間が空き、傍線の列は左の側だけ続き、枠の列は
    // インクの割合が低い。どれも面の帯ではないので、ルビは本文の列に付く
    let p = turned(400, 170, |x, y| {
        let ruby =
            |top| glyphs((x, y), (56, top), 4, (7, 1)) || glyphs((x, y), (164, top), 3, (7, 1));
        let bold = ruby(10) || glyphs((x, y), (20, 19), 14, (16, 5));
        let side_lined = ruby(60)
            || glyphs((x, y), (20, 69), 14, (16, 2))
            || ((85..88).contains(&y) && (20..270).contains(&x));
        let frame = (119..144).contains(&y)
            && (14..292).contains(&x)
            && !((122..141).contains(&y) && (17..289).contains(&x));
        let boxed = ruby(110) || frame || glyphs((x, y), (20, 124), 14, (16, 2));
        bold || side_lined || boxed
    });
    let lines = detect_lines(&p, Ink::Strokes, true).unwrap();
    assert_eq!(lines.layout.method, LineMethod::Columns);
    assert_eq!(lines.layout.detected.len(), 6);
    assert_eq!(lines.candidates.len(), 3);
    for (line, top) in lines.candidates.iter().zip([10, 60, 110]) {
        assert_eq!(spans(&line.ruby), [turned_span(170, (56, top, 133, 7))]);
    }
    let without = detect_lines(&p, Ink::Strokes, false).unwrap();
    assert_eq!(without.candidates.len(), 3);
}

#[test]
fn a_column_of_filled_glyphs_is_not_a_panel_band() {
    // 縦書きの列の左右の端の画素の列は、字の幅がそろうと、多くの字が通る。塗りの字 (14 × 14 を
    // 16 画素ごと) の列は、端の画素の列が長さの 7/8 を通り、インクの割合も 3/5 を超えるが、字と字の
    // 間にインクの無い行があるので、面の帯ではない。途切れない塗りは帯
    let filled = binary(30, 200, |x, y| {
        (8..22).contains(&x) && (20..180).contains(&y) && (y - 20) % 16 < 14
    });
    let bounds = ink_bounds(&filled, filled.bounds());
    assert!(!is_filled_surface(&filled, bounds, Direction::Vertical));
    let panel = binary(30, 200, |x, y| {
        (8..22).contains(&x)
            && (20..180).contains(&y)
            && !((11..19).contains(&x) && (y - 20) % 16 < 8)
    });
    let bounds = ink_bounds(&panel, panel.bounds());
    assert!(is_filled_surface(&panel, bounds, Direction::Vertical));
}

/// ページの 2 行 (y 10・42)、見出し (y 74..90、x 20..144)、そのすぐ下 (8 画素あけた y 98 から) の
/// 高さ `height`・線の太さ `line` の枠 (x 16..384) のインクか。枠の中は地で、中の 1 行の字が上下の
/// 中央にある。
fn heading_above_a_frame(x: usize, y: usize, height: usize, line: usize) -> bool {
    let page = glyphs((x, y), (20, 10), 12, (16, 2))
        || glyphs((x, y), (20, 42), 9, (16, 2))
        || glyphs((x, y), (20, 74), 7, (16, 2));
    let inside =
        (16 + line..384 - line).contains(&x) && (98 + line..98 + height - line).contains(&y);
    let frame = (16..384).contains(&x) && (98..98 + height).contains(&y) && !inside;
    page || frame || glyphs((x, y), (40, 98 + (height - 16) / 2), 12, (16, 2))
}

#[test]
fn a_line_just_above_a_frame_is_not_its_ruby() {
    // 枠の線が 2 画素以上なら、射影は枠の全体を 1 行にし、見出しは、その行の高さ (枠の高さ) に
    // 対して、ルビの大きさと位置の条件に合う。見出しは枠の中の字と同じ大きさで、ルビの大きさ
    // ではないので、枠の行のルビにならず、ルビを分けるかによらず行に残る
    for (height, line) in [(32, 2), (32, 3), (48, 2), (63, 3)] {
        let page = binary(400, 98 + height + 16, |x, y| {
            heading_above_a_frame(x, y, height, line)
        });
        let detected = [
            (0, 10, 400, 16),
            (0, 42, 400, 16),
            (0, 74, 400, 16),
            (0, 98, 400, height as u32),
        ];
        for ruby in [false, true] {
            let lines = detect_lines(&page, Ink::Strokes, ruby).unwrap();
            assert_eq!(lines.layout.method, LineMethod::Projection);
            assert_eq!(spans(&lines.layout.detected), detected, "{height}, {line}");
            assert_eq!(
                spans(&lines.layout.after_ruby),
                detected,
                "{height}, {line}, {ruby}"
            );
            assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
        }
    }
}

#[test]
fn a_line_just_above_a_frame_is_kept_when_the_frame_is_read_label_by_label() {
    use crate::Options;
    use crate::diagnostics::LineOrigin::{Kept, PanelLabel};
    use miwake_core::Layout;

    // 高さ 64 の枠の行は、枠の中のラベルに分け直す。見出しは、枠の行の前に、そのまま残る
    let engine = crate::testutil::tiny_engine();
    let image = Image::from_fn_u8(400, 98 + 64 + 16, Layout::Gray, |x, y, _| {
        if heading_above_a_frame(x as usize, y as usize, 64, 3) {
            30
        } else {
            235
        }
    })
    .unwrap();
    for ruby_separation in [false, true] {
        let options = Options {
            ruby_separation,
            ..Options::default()
        };
        let prep = engine.prepare(&image, &options).unwrap();
        // 見出しの行 (y 74..90) の矩形は、上下に 2 行ずつの余白を含む
        assert_eq!(prep.layout.lines[2], Rect::new(16, 72, 132, 20));
        assert!(prep.lines.iter().all(|line| line.ruby.is_empty()));
        let refinement = prep.layout.panel_refinement.as_ref().unwrap();
        let (kept, labels) = refinement.origins.split_at(3);
        assert_eq!(kept, [Kept(0), Kept(1), Kept(2)]);
        assert!(!labels.is_empty());
        assert!(labels.iter().all(|&origin| origin == PanelLabel(3)));
    }
}

#[test]
fn a_column_just_right_of_a_frame_is_not_its_ruby() {
    // 見出しの行と枠を、縦書きに回したページ。すぐ右の見出しの列は、枠の中の字と同じ大きさなので、
    // 枠の列のルビにならない
    for (width, line) in [(32, 2), (48, 3)] {
        let height = 98 + width + 16;
        let page = turned(400, height, |x, y| heading_above_a_frame(x, y, width, line));
        let rows = [(0, 10, 400, 16), (0, 42, 400, 16), (0, 74, 400, 16)];
        let detected: Vec<_> = rows
            .into_iter()
            .chain([(0, 98, 400, width as u32)])
            .map(|r| turned_span(height as u32, r))
            .collect();
        for ruby in [false, true] {
            let lines = detect_lines(&page, Ink::Strokes, ruby).unwrap();
            assert_eq!(lines.layout.method, LineMethod::Columns);
            assert_eq!(spans(&lines.layout.detected), detected, "{width}, {line}");
            assert_eq!(
                spans(&lines.layout.after_ruby),
                detected,
                "{width}, {line}, {ruby}"
            );
            assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
        }
    }
}

#[test]
fn ruby_just_outside_a_frame_stays_with_the_framed_line() {
    // 本文の 1 行 (高さ 16) を、線の太さ `line`・中の余白 `pad` の枠で囲み、枠の 2 画素上にルビ
    // (高さ 7)。ルビは枠の中の字に対してもルビの大きさなので、枠の行に付くかは今までどおり枠の
    // 行の高さで決まる (余白 8 の枠は高さ 38 で、ルビは 1/5 に届かず付かない)
    for (line, pad, attached) in [(2, 2, true), (3, 3, true), (3, 6, true), (3, 8, false)] {
        let top = 20;
        let body = top + line + pad;
        let bottom = body + 16 + pad + line;
        let p = binary(400, bottom + 20, |x, y| {
            let inside =
                (14 + line..292 - line).contains(&x) && (top + line..bottom - line).contains(&y);
            let frame = (14..292).contains(&x) && (top..bottom).contains(&y) && !inside;
            let ruby = glyphs((x, y), (56, top - 9), 4, (7, 1))
                || glyphs((x, y), (164, top - 9), 3, (7, 1));
            ruby || frame || glyphs((x, y), (20, body), 14, (16, 2))
        });
        let lines = detect_lines(&p, Ink::Strokes, true).unwrap();
        let ruby = Rect::new(56, top as u32 - 9, 133, 7);
        let rubies: Vec<Rect> = lines
            .candidates
            .iter()
            .flat_map(|c| c.ruby.clone())
            .collect();
        assert_eq!(rubies == [ruby], attached, "{line}, {pad}");
    }
}

/// 線の太さ 2 の枠 (x 30..174、y `top`..`top + height`) と、枠の上下の中央の、大きさ `size` の字
/// 9 字 (x 40 から) のインクか。
fn framed_word(x: usize, y: usize, top: usize, height: usize, size: usize) -> bool {
    let inside = (32..172).contains(&x) && (top + 2..top + height - 2).contains(&y);
    let frame = (30..174).contains(&x) && (top..top + height).contains(&y) && !inside;
    frame || glyphs((x, y), (40, top + (height - size) / 2), 9, (size, 1))
}

#[test]
fn a_small_line_with_two_possible_parents_stays_in_the_body_above_a_frame() {
    // 上から、高さ 8 の小見出し、高さ 14 の行、高さ 36 の枠 (中の字 12・10) を、2 画素ずつあけて、
    // 横の位置をそろえて置く。小見出しは、大きさと位置では 14 の行と枠のどちらのルビにもなれ、親が
    // 決まらないので本文に残る。14 の行は枠の行が親に決まるが、枠の中の字より大きいのでルビに
    // しない。中の字 10 (上限 6) の枠を親の候補から外すと、小見出しが 14 の行のルビになってしまう
    for inner in [12, 10] {
        let p = binary(240, 90, |x, y| {
            glyphs((x, y), (40, 10), 10, (8, 1))
                || glyphs((x, y), (40, 20), 7, (14, 2))
                || framed_word(x, y, 36, 36, inner)
        });
        for ruby in [false, true] {
            let lines = detect_lines(&p, Ink::Strokes, ruby).unwrap();
            let detected = [(0, 10, 240, 8), (0, 20, 240, 14), (0, 36, 240, 36)];
            assert_eq!(spans(&lines.layout.detected), detected);
            assert_eq!(spans(&lines.layout.after_ruby), detected, "{inner}, {ruby}");
            assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
        }
    }
}

#[test]
fn ruby_of_a_heading_above_a_frame_goes_to_the_heading() {
    // 見出し (y 69..85) の上に 2 画素あけてルビ (y 60..67)、見出しのすぐ下 (8 画素あけた y 93 から) に
    // 高さ 48・線の太さ 3 の枠 (中の字 16)。見出しは枠の行のルビにならないので、見出しのルビは
    // 見出しに付く (見出しが枠の行の子のままだと、子の行を親にする親子は外れる)
    let p = binary(400, 157, |x, y| {
        let inside = (19..381).contains(&x) && (96..138).contains(&y);
        let frame = (16..384).contains(&x) && (93..141).contains(&y) && !inside;
        glyphs((x, y), (24, 60), 3, (7, 1))
            || glyphs((x, y), (20, 69), 7, (16, 2))
            || frame
            || glyphs((x, y), (40, 109), 12, (16, 2))
    });
    let on = detect_lines(&p, Ink::Strokes, true).unwrap();
    let rects: Vec<Rect> = on.candidates.iter().map(|c| c.rect).collect();
    assert_eq!(spans(&rects), [(16, 69, 132, 16), (0, 93, 400, 48)]);
    assert_eq!(on.candidates[0].ruby, [Rect::new(24, 60, 25, 7)]);
    assert!(on.candidates[1].ruby.is_empty());
}

#[test]
fn ruby_one_pixel_over_the_limit_for_the_framed_text_stays_with_the_frame() {
    // 高さ 24 の枠の中に高さ 12 の語、枠の 2 画素上に高さ 8 の読み。読みは、枠の中の字の 3/5
    // (7.2) を端数の分だけ超えるが、上限を整数の画素に切り上げる (8) ので、枠の行のルビに付く
    let p = binary(240, 70, |x, y| {
        glyphs((x, y), (60, 20), 4, (8, 1)) || framed_word(x, y, 30, 24, 12)
    });
    let lines = detect_lines(&p, Ink::Strokes, true).unwrap();
    assert_eq!(lines.candidates.len(), 1);
    assert_eq!(lines.candidates[0].ruby, [Rect::new(60, 20, 38, 8)]);
}

#[test]
fn a_frame_is_lines_around_a_line_of_text() {
    // 線だけの枠 (線の太さ 2、中に字の行) は、枠の中の字の範囲を返す
    let framed = binary(300, 40, |x, y| {
        let inside = (12..288).contains(&x) && (6..34).contains(&y);
        ((10..290).contains(&x) && (4..36).contains(&y) && !inside)
            || glyphs((x, y), (20, 12), 10, (16, 2))
    });
    let bounds = ink_bounds(&framed, framed.bounds());
    assert_eq!(
        framed_content(&framed, bounds, Direction::Horizontal),
        Some(Rect::new(20, 12, 178, 16))
    );
    // 1 字の中の囲み (「回」の形) は、行の向きに長くないので枠でない
    let glyph = binary(60, 60, |x, y| {
        let outer = (10..50).contains(&x) && (10..50).contains(&y);
        let outer_inside = (14..46).contains(&x) && (14..46).contains(&y);
        let inner = (22..38).contains(&x) && (22..38).contains(&y);
        let inner_inside = (25..35).contains(&x) && (25..35).contains(&y);
        (outer && !outer_inside) || (inner && !inner_inside)
    });
    let bounds = ink_bounds(&glyph, glyph.bounds());
    assert_eq!(framed_content(&glyph, bounds, Direction::Horizontal), None);
    // 囲みの字を並べた行は、上下の端の走査線が字の間で切れる。上下に罫を引いた行は、左右の端の
    // 画素の列がつながらない
    let boxes = binary(300, 40, |x, y| {
        (10..290).contains(&x) && (8..32).contains(&y) && (x - 10) % 28 < 26 && {
            let (cx, cy) = ((x - 10) % 28, y - 8);
            !(3..23).contains(&cx) || !(3..21).contains(&cy)
        }
    });
    let ruled = binary(300, 40, |x, y| {
        ((10..290).contains(&x) && ((4..6).contains(&y) || (34..36).contains(&y)))
            || glyphs((x, y), (20, 12), 10, (16, 2))
    });
    for page in [boxes, ruled] {
        let bounds = ink_bounds(&page, page.bounds());
        assert_eq!(framed_content(&page, bounds, Direction::Horizontal), None);
    }
}

#[test]
fn a_surface_has_room_for_a_line_between_its_edges() {
    // 塗りは、上端と下端の 3 本ずつの地の間に、字の入る中があるときだけ面の帯 (高さ 9 以上)。
    // 罫や 1 字の離れた点ほどの塗りは、帯にしない
    for height in [8, 9] {
        let page = binary(40, 20, |x, y| {
            (5..35).contains(&x) && (2..2 + height).contains(&y)
        });
        let bounds = ink_bounds(&page, page.bounds());
        assert_eq!(
            is_filled_surface(&page, bounds, Direction::Horizontal),
            height >= 9,
            "{height}"
        );
        // 縦書きの列は、太さ (幅) で同じに決める
        let column = binary(20, 40, |x, y| page.at(y, x) == 0);
        let bounds = ink_bounds(&column, column.bounds());
        assert_eq!(
            is_filled_surface(&column, bounds, Direction::Vertical),
            height >= 9,
            "{height}"
        );
    }
}

#[test]
fn a_filled_label_above_a_large_line_is_not_its_ruby() {
    // 大きい字の行 (高さ 32) のすぐ上の、塗りの札 (高さ 14。中に明るい字)。札は字の行ではないので、
    // 大きさと位置がルビの条件に合っても、行のルビにしない
    let p = binary(400, 80, |x, y| {
        let label =
            (30..110).contains(&x) && (8..22).contains(&y) && !glyphs((x, y), (40, 11), 6, (8, 1));
        label || glyphs((x, y), (20, 28), 10, (32, 4))
    });
    let lines = detect_lines(&p, Ink::Strokes, true).unwrap();
    assert_eq!(
        spans(&lines.layout.after_ruby),
        [(0, 8, 400, 14), (0, 28, 400, 32)]
    );
    assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
}

/// 幅 128 の小さいページの、見出し (y 8..24。16 px の字 3 つ) と、そのすぐ下 (8 画素あけた y 32
/// から) の高さ `height` の面の帯 (x 8..120。中に 16 px の字 4 つのインクの抜け) のインクか。
fn heading_and_panel(x: usize, y: usize, height: usize) -> bool {
    let panel = (8..120).contains(&x)
        && (32..32 + height).contains(&y)
        && !glyphs((x, y), (16, 32 + (height - 16) / 2), 4, (16, 2));
    glyphs((x, y), (8, 8), 3, (16, 2)) || panel
}

#[test]
fn a_heading_and_a_panel_band_on_a_small_page_are_not_strokes_of_one_glyph() {
    // ページは 1 字の枠の形 (縦横の比が 2 以下) で、行は見出しと帯の 2 つ。帯は 1 字の画ではない
    // ので、まとめない。まとめた矩形 (見出しの上端から帯の下端まで) が 64 に届かない (帯 32 で
    // 56。1 行として読まれ、見出しと面の中の字が混ざる) ときも、届く (帯 48・64。面の中のラベルに
    // 置き換わり、見出しが消える) ときも
    for height in [32, 48, 64] {
        let page = binary(128, 32 + height + 8, |x, y| heading_and_panel(x, y, height));
        for ruby in [false, true] {
            let lines = detect_lines(&page, Ink::Strokes, ruby).unwrap();
            assert!(!lines.layout.merged_strokes, "{height}, {ruby}");
            let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
            assert_eq!(
                spans(&rects),
                [(4, 8, 60, 16), (0, 32, 128, height as u32)],
                "{height}, {ruby}"
            );
        }
    }
    // 帯を面の中のラベルに分け直しても、見出しは行に残る
    let engine = crate::testutil::tiny_engine();
    let image = Image::from_fn_u8(128, 104, miwake_core::Layout::Gray, |x, y, _| {
        if heading_and_panel(x as usize, y as usize, 64) {
            30
        } else {
            235
        }
    })
    .unwrap();
    let prep = engine.prepare(&image, &crate::Options::default()).unwrap();
    assert!(!prep.layout.merged_strokes);
    // 見出しの行 (y 8..24) の矩形は、上下に 2 行ずつの余白を含む
    assert_eq!(prep.layout.lines[0], Rect::new(4, 6, 60, 20));
}

#[test]
fn boxed_strokes_of_one_glyph_are_not_a_panel_below_a_heading() {
    // 「員」の形。上の「口」と中央の「目」は太い画で囲まれ、「目」の高さはほかの各部分の
    // 1.5 倍を超える。横画の間の抜けは左右の縦画まで続く。
    let page = binary(89, 89, |x, y| {
        let mouth = (24..66).contains(&x)
            && (16..30).contains(&y)
            && !((28..62).contains(&x) && (20..26).contains(&y));
        let eye = (20..70).contains(&x)
            && (34..63).contains(&y)
            && !(((24..66).contains(&x) && ((38..42).contains(&y) || (55..59).contains(&y)))
                || ((25..65).contains(&x) && (46..51).contains(&y)));
        let legs = (65..76).contains(&y) && ((16..30).contains(&x) || (60..74).contains(&x));
        mouth || eye || legs
    });
    for ruby in [false, true] {
        let lines = detect_lines(&page, Ink::Strokes, ruby).unwrap();
        assert_eq!(lines.layout.detected.len(), 3);
        assert!(lines.layout.merged_strokes);
        assert_eq!(lines.candidates.len(), 1);
        assert_eq!(lines.layout.after_merge, [Rect::new(0, 16, 89, 60)]);
    }
}

#[test]
fn filled_strokes_of_one_glyph_are_still_merged() {
    // 大きい字の太い画も、面の帯と同じ塗りの形になる。「!」の縦の画は横長ではなく、「二」の横の
    // 画は、ほぼ同じ太さ (1 画素の差) の画と並ぶので、1 字の離れた画としてまとめる
    let exclamation = binary(64, 56, |x, y| {
        (28..36).contains(&x) && ((6..34).contains(&y) || (40..48).contains(&y))
    });
    let two = binary(80, 64, |x, y| {
        (10..70).contains(&x) && ((14..24).contains(&y) || (40..51).contains(&y))
    });
    // 角張った太い「旦」。上の「日」(36 × 28、画の太さ 5) は、塗りの割合が 6 割を超え、上端と下端が
    // 埋まるので、面の帯と同じ形になる。帯の上に行が無いので、下の「一」とまとめる
    let dawn = binary(64, 64, |x, y| {
        let sun = (14..50).contains(&x)
            && (12..40).contains(&y)
            && (!(19..45).contains(&x) || !((17..24).contains(&y) || (29..35).contains(&y)));
        sun || ((10..54).contains(&x) && (44..48).contains(&y))
    });
    for page in [exclamation, two, dawn] {
        let lines = detect_lines(&page, Ink::Strokes, false).unwrap();
        assert_eq!(lines.layout.after_ruby.len(), 2);
        assert!(lines.layout.merged_strokes);
        assert_eq!(lines.candidates.len(), 1);
    }
}

#[test]
fn detached_rules_do_not_enter_recognition_or_join_the_remaining_words() {
    // ほぼ正方形のページで、罫線を外したあと、残る 3 行を 1 字の離れた画としてまとめない。
    let page = binary(160, 124, |x, y| {
        let words = (12..146).contains(&x)
            && (x - 12) % 16 < 12
            && ((x - 12) % 16 < 2 || ![16, 62, 108].contains(&y))
            && [(10..22), (56..68), (102..114)]
                .iter()
                .any(|r| r.contains(&y));
        let rules = (8..152).contains(&x) && ((37..40).contains(&y) || (86..91).contains(&y));
        words || rules
    });
    for ruby in [false, true] {
        let lines = detect_lines(&page, Ink::Strokes, ruby).unwrap();
        assert_eq!(lines.layout.detected.len(), 5);
        assert_eq!(lines.candidates.len(), 3);
        assert!(!lines.layout.merged_strokes);
        for (line, y) in lines.candidates.iter().zip([10, 56, 102]) {
            assert_eq!((line.rect.y, line.rect.height), (y, 12));
            assert!(line.ruby.is_empty());
        }
    }
}

#[test]
fn removing_a_rule_does_not_enlarge_the_remaining_word_to_the_page() {
    let page = binary(160, 124, |x, y| {
        let word = (12..146).contains(&x)
            && (10..22).contains(&y)
            && (x - 12) % 16 < 12
            && (y != 16 || (x - 12) % 16 < 2);
        word || (8..152).contains(&x) && (37..40).contains(&y)
    });
    for ruby in [false, true] {
        let lines = detect_lines(&page, Ink::Strokes, ruby).unwrap();
        assert_eq!(lines.layout.detected.len(), 2);
        assert_eq!(lines.candidates.len(), 1);
        let body = lines.candidates[0].rect;
        assert_eq!((body.y, body.height), (10, 12));
        assert_eq!(body.intersection(&Rect::new(8, 37, 144, 3)), None);
    }
}
