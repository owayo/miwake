use std::ops::Range;

use super::*;
use crate::binarize::Ink;
use crate::diagnostics::LineMethod;
use crate::layout::glyphs::is_glyph_frame;
use crate::layout::tests::{
    binary, detect_lines, glyphs, mask, outline, spans, turned, turned_span,
};
use crate::plane::ink_bounds;

#[test]
fn small_components_above_the_body_are_ruby() {
    // 本文の字は 2 つ。小さな成分は、左の字の上と、字の間の上。右の字には、かからない
    let p = binary(200, 50, |x, y| {
        ((5..15).contains(&y) && ((20..30).contains(&x) || (40..50).contains(&x)))
            || ((20..45).contains(&y) && ((10..40).contains(&x) || (50..80).contains(&x)))
    });
    let split = separate_ruby(&mask(&p), &p, &Rect::new(0, 0, 200, 50), false).unwrap();
    assert_eq!(spans(&split.ruby), [(20, 5, 10, 10), (40, 5, 10, 10)]);
    assert_eq!(split.body, Rect::new(10, 20, 70, 25));
    // 縦書きでは右の小さな成分 (上の字の右だけ)
    let p = binary(80, 200, |x, y| {
        ((10..35).contains(&y) || (50..75).contains(&y)) && (5..35).contains(&x)
            || (15..25).contains(&y) && (50..60).contains(&x)
    });
    let split = separate_ruby(&mask(&p), &p, &Rect::new(0, 0, 80, 200), true).unwrap();
    assert_eq!(spans(&split.ruby), [(50, 15, 10, 10)]);
    assert_eq!(split.body, Rect::new(5, 10, 30, 65));
    // 本文の 2 字が、下端の下線で 1 つの成分につながる行。下線は字ではないので、小さな成分の
    // かからない右の字が、ルビの無い本文の字になる
    let p = binary(200, 50, |x, y| {
        ((5..15).contains(&y) && (15..35).contains(&x))
            || ((20..45).contains(&y) && ((10..40).contains(&x) || (50..80).contains(&x)))
            || ((45..48).contains(&y) && (10..80).contains(&x))
    });
    let split = separate_ruby(&mask(&p), &p, &Rect::new(0, 0, 200, 50), false).unwrap();
    assert_eq!(spans(&split.ruby), [(15, 5, 20, 10)]);
    assert_eq!(split.body, Rect::new(10, 20, 70, 28));
    // 同じ大きさの成分だけならルビは無い。範囲外の行はそのまま
    let p = binary(200, 50, |x, y| (15..35).contains(&y) && x % 40 < 20);
    assert!(
        separate_ruby(&mask(&p), &p, &Rect::new(0, 0, 200, 50), false)
            .unwrap()
            .ruby
            .is_empty()
    );
    let outside = Rect::new(u32::MAX, u32::MAX, 2, 2);
    assert_eq!(
        separate_ruby(&mask(&p), &p, &outside, false).unwrap().body,
        outside
    );
}

#[test]
fn small_components_over_every_glyph_of_the_body_are_not_taken_as_ruby() {
    // どの字にも小さな成分がかかる行は、字の上 (縦書きは右) の部分と見分けられないので、取り出さない
    let whole = Rect::new(0, 0, 200, 50);
    let row = |over: &[(usize, usize)]| {
        binary(200, 50, |x, y| {
            ((5..15).contains(&y) && over.iter().any(|&(from, to)| (from..to).contains(&x)))
                || ((20..45).contains(&y) && ((10..40).contains(&x) || (50..80).contains(&x)))
        })
    };
    // 字ごとに 1 つ (字の上の部分)、字ごとに 2 つ (⺮ の形)、行の全部にかかる 1 つ
    for over in [
        vec![(15, 35), (55, 75)],
        vec![(12, 22), (27, 37), (52, 62), (67, 77)],
        vec![(10, 80)],
    ] {
        let p = row(&over);
        let split = separate_ruby(&mask(&p), &p, &whole, false).unwrap();
        assert_eq!((split.body, split.ruby.len()), (whole, 0), "{over:?}");
    }
    // 小さな成分が左の字の上だけなら、ルビ
    let p = row(&[(15, 35)]);
    let split = separate_ruby(&mask(&p), &p, &whole, false).unwrap();
    assert_eq!(spans(&split.ruby), [(15, 5, 20, 10)]);
    // 縦書き
    let whole = Rect::new(0, 0, 80, 200);
    let p = binary(80, 200, |x, y| {
        ((10..35).contains(&y) || (50..75).contains(&y)) && (5..35).contains(&x)
            || ((15..25).contains(&y) || (55..65).contains(&y)) && (50..60).contains(&x)
    });
    let split = separate_ruby(&mask(&p), &p, &whole, true).unwrap();
    assert_eq!((split.body, split.ruby.len()), (whole, 0));
}

/// 上下に分かれる字の画素か。上の部分は、3 本の縦画を下端の横画でつないだ形 (幅 20・高さ 8)、下の
/// 部分は、画の太さ 2 の「口」の形 (幅 28・高さ 21)。字の左上は `(left, top)`、字は 28 × 32 で、
/// 上の部分と下の部分の間に、インクの無い走査線が 3 本ある。上の部分は、下の部分に対して、ルビの
/// 位置と大きさ ([`can_attach`]) になる。
fn split_glyph((x, y): (usize, usize), (left, top): (usize, usize)) -> bool {
    let (dx, dy) = (x.wrapping_sub(left), y.wrapping_sub(top));
    let upper = (4..24).contains(&dx) && dy < 8 && (dy >= 6 || (dx - 4) % 9 < 2);
    let lower =
        dx < 28 && (11..32).contains(&dy) && !((2..26).contains(&dx) && (13..30).contains(&dy));
    upper || lower
}

#[test]
fn the_upper_part_of_a_glyph_stays_in_the_line_of_its_lower_part() {
    assert!(can_attach(
        Rect::new(14, 8, 20, 8),
        Rect::new(10, 19, 28, 21),
        Direction::Horizontal
    ));
    // 1 字の枠のページ、横長のページ、字が 2 つ並ぶ横長のページ。どれも、上の部分は、ルビとして
    // 外れずに、下の部分の行に入る。ルビを分けるときも、ルビの矩形は付かない
    for (width, lefts, line) in [
        (48, vec![10], (0, 8, 48, 32)),
        (200, vec![86], (78, 8, 44, 32)),
        (200, vec![60, 92], (52, 8, 76, 32)),
    ] {
        let p = binary(width, 48, |x, y| {
            lefts.iter().any(|&left| split_glyph((x, y), (left, 8)))
        });
        let w = width as u32;
        for ruby in [false, true] {
            let lines = detect_lines(&p, Ink::Strokes, ruby).unwrap();
            assert_eq!(lines.layout.method, LineMethod::Projection);
            assert_eq!(
                spans(&lines.layout.detected),
                [(0, 8, w, 8), (0, 19, w, 21)]
            );
            assert_eq!(
                spans(&lines.layout.after_ruby),
                [(0, 8, w, 32)],
                "{width}, {ruby}"
            );
            assert!(!lines.layout.merged_strokes);
            let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
            assert_eq!(spans(&rects), [line], "{width}, {ruby}");
            assert!(lines.candidates[0].ruby.is_empty());
            if let Some(splits) = &lines.layout.ruby {
                assert_eq!(splits.len(), 1);
                assert!(splits[0].ruby.is_empty());
            }
        }
    }
}

#[test]
fn a_band_over_one_glyph_is_ruby_when_the_line_has_a_glyph_without_it() {
    // 上下に分かれる字と同じ形の横に、上の部分の無い字 (下の部分と同じ「口」の形) が並ぶ行。上の
    // 帯が字の上の部分なら、行のどの字にも上の部分があるはずなので、帯はルビ
    let p = binary(200, 48, |x, y| {
        split_glyph((x, y), (60, 8)) || outline((x, y), 92..120, 19..40)
    });
    for ruby in [false, true] {
        let lines = detect_lines(&p, Ink::Strokes, ruby).unwrap();
        let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
        assert_eq!(spans(&lines.layout.after_ruby), [(0, 19, 200, 21)]);
        assert_eq!(spans(&rects), [(55, 19, 70, 21)], "{ruby}");
        let band: &[Rect] = if ruby {
            &[Rect::new(64, 8, 20, 8)]
        } else {
            &[]
        };
        assert_eq!(lines.candidates[0].ruby, band);
    }
}

#[test]
fn a_band_over_every_glyph_is_ruby_on_a_line_of_four_glyph_cells_or_more() {
    // 上下に分かれる字の形 (升目は 28 × 32) を、4 画素あけて並べた行。上の部分は、字の形の塊では
    // ないので、帯が字の並びだとは言えず、帯のかからない字も無い
    let page = |count: usize| {
        binary(200, 48, |x, y| {
            (0..count).any(|k| split_glyph((x, y), (10 + 32 * k, 8)))
        })
    };
    // 5 字の行 (長さ 156) は、升目の太さ (32) の 4 倍 (128) 以上。その数の字の全部が、同じ高さで
    // 上下に分かれて並ぶことは、ふつう無いので、帯はルビ
    for ruby in [false, true] {
        let lines = detect_lines(&page(5), Ink::Strokes, ruby).unwrap();
        assert_eq!(spans(&lines.layout.after_ruby), [(0, 19, 200, 21)]);
        assert_eq!(lines.candidates.len(), 1, "{ruby}");
        let band: &[Rect] = if ruby {
            &[Rect::new(14, 8, 148, 8)]
        } else {
            &[]
        };
        assert_eq!(lines.candidates[0].ruby, band);
    }
    // 4 字の行 (長さ 124) と 3 字の行 (長さ 92) は届かないので、帯を、字の上の部分として行に入れる
    // (4 字の行は、左右の余白が行の高さの 2 倍に届かないので、切り詰めない)
    for (count, line) in [(4, (0, 8, 200, 32)), (3, (2, 8, 108, 32))] {
        for ruby in [false, true] {
            let lines = detect_lines(&page(count), Ink::Strokes, ruby).unwrap();
            assert_eq!(spans(&lines.layout.after_ruby), [(0, 8, 200, 32)]);
            let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
            assert_eq!(spans(&rects), [line], "{count}, {ruby}");
            assert!(lines.candidates[0].ruby.is_empty());
        }
    }
}

#[test]
fn a_band_of_glyph_shapes_is_ruby_on_a_short_line_too() {
    // 本文 (20 画素の「口」の形。y 18..38) の全部の字の上に、3 画素あけて、小さい字 (9 画素の「口」の
    // 形。y 6..15) が 2 つずつ並ぶ行。帯のかからない字は無く、3 字の行 (長さ 64) も 1 字の行
    // (長さ 20) も、升目 (帯の上端から本文の下端までの 32) の 4 倍に届かないが、帯は、字の形の塊が
    // 2 つ以上並ぶ字の行なので、ルビ
    let body = |x: usize, y: usize, count: usize| {
        (0..count).any(|k| outline((x, y), 20 + 22 * k..40 + 22 * k, 18..38))
    };
    let ink = |x: usize, y: usize, count: usize| {
        (0..2 * count).any(|i| outline((x, y), 20 + 11 * i..29 + 11 * i, 6..15))
            || body(x, y, count)
    };
    let page = |count: usize| binary(200, 44, |x, y| ink(x, y, count));
    for (count, length) in [(3, 64), (1, 20)] {
        for ruby in [false, true] {
            let lines = detect_lines(&page(count), Ink::Strokes, ruby).unwrap();
            assert_eq!(spans(&lines.layout.after_ruby), [(0, 18, 200, 20)]);
            assert_eq!(lines.candidates.len(), 1, "{count}, {ruby}");
            let band: &[Rect] = if ruby {
                &[Rect::new(20, 6, length, 9)]
            } else {
                &[]
            };
            assert_eq!(lines.candidates[0].ruby, band, "{count}");
        }
    }
    // 本文が 2 字で、小さい字が 1 字に 1 つずつ (字の形の塊が、ちょうど 2 つ) でも、ルビ。合わせた形
    // (42 × 32) は 1 字の升目に収まるので、塊の数だけで決まる
    let pair = binary(200, 44, |x, y| {
        outline((x, y), 25..34, 6..15) || outline((x, y), 47..56, 6..15) || body(x, y, 2)
    });
    for ruby in [false, true] {
        let lines = detect_lines(&pair, Ink::Strokes, ruby).unwrap();
        assert_eq!(
            spans(&lines.layout.after_ruby),
            [(0, 18, 200, 20)],
            "{ruby}"
        );
        let band: &[Rect] = if ruby {
            &[Rect::new(25, 6, 31, 9)]
        } else {
            &[]
        };
        assert_eq!(lines.candidates[0].ruby, band);
    }
    // 縦書きの列 (行の上が右になるように回したページ) も同じ。塊は、列の向きに数える (行の向きに
    // 数えると、帯の全体が 1 つの細長い塊になり、字の形の塊が無い)
    let column = turned(200, 44, |x, y| ink(x, y, 3));
    let [band, own] = [(20, 6, 64, 9), (20, 18, 64, 20)].map(|span| {
        let (x, y, w, h) = turned_span(44, span);
        Rect::new(x, y, w, h)
    });
    assert_eq!(ink_bounds(&column, band), band);
    assert_eq!(ink_bounds(&column, own), own);
    assert!(!has_bare_glyph(&column, band, own, Direction::Vertical));
    assert!(is_ruby_band(&column, band, own, Direction::Vertical));
    // 小さい字の代わりに、塗りの塊 (字の形ではない印。5 × 8) が並ぶ帯は、字の行だとは言えないので、
    // 字の上の部分として行に入れる
    let marks = binary(200, 44, |x, y| {
        (0..6).any(|i| (22 + 11 * i..27 + 11 * i).contains(&x)) && (7..15).contains(&y)
            || body(x, y, 3)
    });
    for ruby in [false, true] {
        let lines = detect_lines(&marks, Ink::Strokes, ruby).unwrap();
        assert_eq!(spans(&lines.layout.after_ruby), [(0, 7, 200, 31)], "{ruby}");
        assert!(lines.candidates[0].ruby.is_empty());
    }
}

#[test]
fn several_glyph_shapes_can_be_parts_of_a_single_glyph() {
    // 「哭」「咒」のように、横長の下の部分の上に「口」が 2 つ並ぶ。上と下の間は 1 画素と 4 画素。
    let mouths = |top| {
        binary(48, 48, |x, y| {
            outline((x, y), 11..21, 8..18)
                || outline((x, y), 27..37, 8..18)
                || outline((x, y), 8..40, top..40)
        })
    };
    // 「単」の上の 3 つの点。斜めの画がそれぞれ字の形の塊になる。
    let dots = binary(48, 48, |x, y| {
        (8..15).contains(&y)
            && [11, 22, 33].into_iter().any(|left| {
                let start = left + (y - 8) / 2;
                (start..start + 2).contains(&x)
            })
            || outline((x, y), 8..40, 16..40)
    });
    // 「ぶ」のように、上の画と濁点は右に寄り、下の左右の画は中央の画から離れている。
    let marks = binary(48, 48, |x, y| {
        outline((x, y), 17..25, 8..16)
            || outline((x, y), 30..38, 8..16)
            || outline((x, y), 17..28, 20..40)
            || outline((x, y), 8..15, 26..38)
            || outline((x, y), 31..40, 26..38)
    });
    for (page, height, top, count) in [
        (mouths(19), 10, 19, 2),
        (mouths(22), 10, 22, 2),
        (dots, 7, 16, 3),
        (marks, 8, 20, 2),
    ] {
        let band = ink_bounds(&page, Rect::new(0, 8, 48, height));
        let own = Rect::new(8, top, 32, 40 - top);
        let direction = Direction::Horizontal;
        assert!(can_attach(band, own, direction));
        assert_eq!(band_ink(&page, band, direction).unwrap().glyphs, count);
        assert!(!has_bare_glyph(&page, band, own, direction));
        for ruby in [false, true] {
            let lines = detect_lines(&page, Ink::Strokes, ruby).unwrap();
            assert_eq!(lines.layout.detected.len(), 2);
            assert_eq!(spans(&lines.layout.after_ruby), [(0, 8, 48, 32)], "{top}");
            assert_eq!(lines.candidates.len(), 1);
            assert!(lines.candidates[0].ruby.is_empty());
        }
    }
}

#[test]
fn a_short_stroke_beside_the_lower_part_is_not_a_narrow_digit() {
    // 「ぶ」の左の画は上端近くまで届くが、下まで届かない。「3回」の「3」は細くても高い。
    for digit in [false, true] {
        let page = binary(48, 48, |x, y| {
            outline((x, y), 17..25, 8..16)
                || outline((x, y), 30..38, 8..16)
                || outline((x, y), 8..16, 22..if digit { 40 } else { 35 })
                || outline((x, y), 18..40, 20..40)
        });
        let band = Rect::new(17, 8, 21, 8);
        let own = Rect::new(8, 20, 32, 20);
        assert!(has_bare_glyph(&page, band, own, Direction::Horizontal));
        assert_eq!(is_ruby_band(&page, band, own, Direction::Horizontal), digit);
    }
}

#[test]
fn a_small_ruby_or_caption_can_fit_in_a_single_cell_too() {
    // 合わせた形がほぼ正方形でも、本文の 1/4 の大きさのルビ (短いものと、正方形に近い字の上の
    // 長いもの)、2 桁の値の上の見出し、本文から離れた見出しは、行に入れない。
    let small = binary(64, 64, |x, y| {
        outline((x, y), 23..31, 10..18)
            || outline((x, y), 33..41, 10..18)
            || outline((x, y), 12..52, 20..52)
    });
    let wide_ruby = binary(64, 64, |x, y| {
        [19, 28, 37]
            .into_iter()
            .any(|left| outline((x, y), left..left + 8, 10..18))
            || outline((x, y), 14..50, 20..52)
    });
    let caption = |top, pair| {
        binary(64, 64, |x, y| {
            outline((x, y), 19..29, 8..18)
                || outline((x, y), 35..45, 8..18)
                || if pair {
                    outline((x, y), 16..31, top..top + 20) || outline((x, y), 33..48, top..top + 20)
                } else {
                    outline((x, y), 16..48, top..top + 20)
                }
        })
    };
    for (page, band, top) in [
        (small, Rect::new(23, 10, 18, 8), 20),
        (wide_ruby, Rect::new(19, 10, 26, 8), 20),
        (caption(20, true), Rect::new(19, 8, 26, 10), 20),
        (caption(24, false), Rect::new(19, 8, 26, 10), 24),
    ] {
        let lines = detect_lines(&page, Ink::Strokes, true).unwrap();
        assert_eq!(lines.candidates.len(), 1);
        assert_eq!(lines.candidates[0].ruby, [band]);
        assert_eq!(lines.layout.after_ruby[0].y, top);
    }
}

#[test]
fn short_ruby_over_one_glyph_allows_rounding_by_one_pixel() {
    // 高さ 6 の小さい字。幅 8 は高さの 6/5 を切り上げた幅。塗りつぶしや長い横画は除く。
    for (width, solid, expected) in [(8, false, true), (8, true, false), (9, false, false)] {
        let page = binary(22, 35, |x, y| {
            outline((x, y), 5..17, 11..25)
                || ((7..7 + width).contains(&x)
                    && (3..9).contains(&y)
                    && (solid || x == 7 || x == 6 + width || matches!(y, 3 | 8)))
        });
        let band = Rect::new(7, 3, width as u32, 6);
        let body = Rect::new(5, 11, 12, 14);
        assert_eq!(
            is_ruby_band(&page, band, body, Direction::Horizontal),
            expected
        );
    }
}

#[test]
fn short_ruby_beside_a_low_glyph_reaches_the_rounded_edge() {
    // 高さ 17 の本文。2 字目は上から 4〜5 行目には 1 画素、6 行目には複数の画素がある。
    let page = binary(43, 40, |x, y| {
        outline((x, y), 10..15, 2..9)
            || outline((x, y), 4..20, 12..29)
            || (x == 27 && (15..17).contains(&y))
            || outline((x, y), 25..36, 17..26)
    });
    let result = detect_lines(&page, Ink::Strokes, true).unwrap();
    assert_eq!(result.candidates.len(), 1);
    assert_eq!(result.candidates[0].ruby, [Rect::new(10, 2, 5, 7)]);
}

#[test]
fn short_ruby_on_the_first_of_two_underlined_glyphs() {
    // 下線は字に接している。本文の矩形には下線を残し、ルビの判定だけで除く。
    for touching in [false, true] {
        // 2 字の境目に 1 画素ずつ画の先が残る場合もある。
        let page = binary(44, 40, |x, y| {
            outline((x, y), 8..15, 2..9)
                || outline((x, y), 4..21, 12..28)
                || outline((x, y), 23..39, 12..28)
                || (touching && matches!((x, y), (21, 25) | (22, 24)))
                || ((4..39).contains(&x) && (28..30).contains(&y))
        });
        let result = detect_lines(&page, Ink::Strokes, true).unwrap();
        assert_eq!(result.layout.after_ruby, [Rect::new(0, 12, 44, 18)]);
        assert_eq!(result.candidates[0].ruby, [Rect::new(8, 2, 7, 7)]);
    }
}

#[test]
fn a_glyph_shape_beyond_the_cell_of_a_single_glyph_is_ruby() {
    // 1 字の本文 (20 × 20 の「口」の形) の上に、3 画素あけて、小さい字 (9 × 9 の「口」の形) が 1 つ。
    // 帯の字の形の塊は 1 つだけで、字の並びとは言えないが、帯と本文を合わせた形 (20 × 32) は、
    // 1 字の升目に収まらない (高さが幅の 4/3 倍以上) ので、帯は本文の字の升目の外にある字 (ルビ)
    let page = |band: fn(usize, usize) -> bool, body: fn(usize, usize) -> bool| {
        binary(100, 48, move |x, y| band(x, y) || body(x, y))
    };
    let small = |x: usize, y: usize| outline((x, y), 35..44, 10..19);
    let one = |x: usize, y: usize| outline((x, y), 30..50, 22..42);
    for ruby in [false, true] {
        let lines = detect_lines(&page(small, one), Ink::Strokes, ruby).unwrap();
        assert_eq!(
            spans(&lines.layout.after_ruby),
            [(0, 22, 100, 20)],
            "{ruby}"
        );
        let band: &[Rect] = if ruby {
            &[Rect::new(35, 10, 9, 9)]
        } else {
            &[]
        };
        assert_eq!(lines.candidates[0].ruby, band);
    }
    // 帯が塗りの塊 (i の点のような、字の形ではない印。8 × 8) なら、細い字の一部でありうるので、
    // 行に入れる
    let dot = |x: usize, y: usize| (36..44).contains(&x) && (11..19).contains(&y);
    // 本文が 2 字で、小さい字が 2 字の間の上にあるとき (どちらの字にもかかる) は、合わせた形
    // (44 × 32) が 1 字の升目に収まるので、字の上の部分と見分けられず、行に入れる
    let two =
        |x: usize, y: usize| outline((x, y), 18..38, 22..42) || outline((x, y), 42..62, 22..42);
    for (page, top, name) in [(page(dot, one), 11, "dot"), (page(small, two), 10, "two")] {
        for ruby in [false, true] {
            let lines = detect_lines(&page, Ink::Strokes, ruby).unwrap();
            assert_eq!(
                spans(&lines.layout.after_ruby),
                [(0, top, 100, 42 - top)],
                "{name}, {ruby}"
            );
            assert!(lines.candidates[0].ruby.is_empty());
        }
    }
    // 境は、合わせた太さが、行の向きの長さの 4/3 倍。横書きも縦書きも同じ
    for vertical in [false, true] {
        let direction = if vertical {
            Direction::Vertical
        } else {
            Direction::Horizontal
        };
        for (width, ruby) in [(24, true), (25, false)] {
            let shapes = move |x: usize, y: usize| {
                outline((x, y), 30..39, 10..19) || outline((x, y), 30..30 + width, 22..42)
            };
            let spans = [(30, 10, 9, 9), (30, 22, width as u32, 20)];
            let (p, spans) = if vertical {
                (turned(96, 48, shapes), spans.map(|s| turned_span(48, s)))
            } else {
                (binary(96, 48, shapes), spans)
            };
            let [band, own] = spans.map(|(x, y, w, h)| Rect::new(x, y, w, h));
            assert_eq!(ink_bounds(&p, band), band);
            assert_eq!(ink_bounds(&p, own), own);
            assert_eq!(band_ink(&p, band, direction).map(|ink| ink.glyphs), Some(1));
            assert!(!has_bare_glyph(&p, band, own, direction));
            assert_eq!(
                is_ruby_band(&p, band, own, direction),
                ruby,
                "{width}, {vertical}"
            );
        }
    }
}

#[test]
fn the_shapes_in_a_band_count_only_from_five_pixels() {
    // 帯は、画の太さ 1 の「口」の形が 2 つ (字の形の塊が 2 つ)。本文は、帯と同じ幅の「口」の形が
    // 1 つで、帯のかからない字は無い。帯の太さが 5 画素以上のときだけ、塊の形を見て、帯を字の行
    // (ルビ) とする。本文に対する太さの割合 (1/4 でも) は、問わない
    let page = |size: usize, body: usize| {
        binary(64, 48, move |x, y| {
            let hollow = |left: usize| {
                (left..left + size).contains(&x)
                    && (4..4 + size).contains(&y)
                    && (x == left || x == left + size - 1 || y == 4 || y == 3 + size)
            };
            let (top, right) = (6 + size, 11 + 2 * size);
            hollow(10) || hollow(11 + size) || outline((x, y), 10..right, top..top + body)
        })
    };
    for (size, body, ruby) in [
        (5, 12, true),
        (5, 20, true),
        (4, 10, false),
        (4, 16, false),
        (6, 24, true),
    ] {
        let p = page(size, body);
        let width = 2 * size as u32 + 1;
        let band = Rect::new(10, 4, width, size as u32);
        let own = Rect::new(10, 6 + size as u32, width, body as u32);
        assert_eq!(ink_bounds(&p, band), band);
        assert_eq!(ink_bounds(&p, own), own);
        let direction = Direction::Horizontal;
        assert_eq!(band_ink(&p, band, direction).map(|ink| ink.glyphs), Some(2));
        assert!(!has_bare_glyph(&p, band, own, direction));
        assert_eq!(
            is_ruby_band(&p, band, own, direction),
            ruby,
            "{size}, {body}"
        );
    }
}

#[test]
fn wide_stroke_above_one_of_two_glyphs_stays_with_the_text() {
    // 「草っ」の形。2 字目が下の部分の上端まで届いても、1 字目の横画はルビではない。
    // 同じ矩形でも、小さい字が離れて並ぶならルビとして残す。
    for joined in [false, true] {
        let page = binary(96, 56, |x, y| {
            let top = (10..46).contains(&x)
                && (8..17).contains(&y)
                && (matches!(x, 18..=20 | 34..=36)
                    || (11..14).contains(&y) && (joined || x % 9 < 6));
            top || outline((x, y), 9..47, 18..46) || outline((x, y), 53..81, 20..44)
        });
        let band = Rect::new(10, 8, 36, 9);
        let own = Rect::new(9, 18, 72, 28);
        assert!(has_bare_glyph(&page, band, own, Direction::Horizontal));
        assert_eq!(
            is_ruby_band(&page, band, own, Direction::Horizontal),
            !joined
        );
    }
}

#[test]
fn a_rule_or_a_frame_does_not_hide_the_glyphs_without_ruby_of_a_short_line() {
    // 3 字の行 (長さ 52。字の升目の 4 倍に届かない) の先頭の字の上に、字の形ではない帯 (高さ 6 の
    // 塗りの塊)。行は、下端に 3 画素の下線を付けたものと、3 画素の枠で囲んだもの。下線と枠の線は、
    // 行の字を 1 つにつなぐが、字ではないので、帯のかからない 2 字目と 3 字目が、ルビの無い本文の
    // 字になり、帯はルビ
    let ruby = |x: usize, y: usize| (20..36).contains(&x) && (10..16).contains(&y);
    let underlined = binary(120, 50, |x, y| {
        ruby(x, y)
            || glyphs((x, y), (20, 19), 3, (16, 2))
            || ((35..38).contains(&y) && (20..72).contains(&x))
    });
    let boxed = binary(120, 60, |x, y| {
        let frame = (19..44).contains(&y)
            && (14..78).contains(&x)
            && !((22..41).contains(&y) && (17..75).contains(&x));
        ruby(x, y) || frame || glyphs((x, y), (20, 24), 3, (16, 2))
    });
    for (page, body) in [(&underlined, (0, 19, 120, 19)), (&boxed, (0, 19, 120, 25))] {
        let lines = detect_lines(page, Ink::Strokes, true).unwrap();
        assert_eq!(lines.layout.detected.len(), 2);
        assert_eq!(spans(&lines.layout.after_ruby), [body]);
        assert_eq!(lines.candidates.len(), 1);
        assert_eq!(lines.candidates[0].ruby, [Rect::new(20, 10, 16, 6)]);
    }
}

#[test]
fn a_stroke_between_the_upper_part_and_the_lower_part_joins_the_line_too() {
    // 上から、上の部分 (高さ 9 の「口」の形)、2 画素の横画、下の部分 (高さ 19 の「口」の形)。横画は
    // 細すぎてルビの大きさではなく、どの行の親でも子でもない。上の部分と一緒に、下の部分の行に入る
    let glyph = |x: usize, y: usize, left: usize| {
        outline((x, y), left + 4..left + 24, 6..15)
            || ((left - 2..left + 30).contains(&x) && (18..20).contains(&y))
            || outline((x, y), left..left + 28, 23..42)
    };
    for (width, left, line) in [(48, 10, (0, 6, 48, 36)), (160, 66, (55, 6, 50, 36))] {
        let p = binary(width, 48, |x, y| glyph(x, y, left));
        let w = width as u32;
        for ruby in [false, true] {
            let lines = detect_lines(&p, Ink::Strokes, ruby).unwrap();
            assert_eq!(
                spans(&lines.layout.detected),
                [(0, 6, w, 9), (0, 18, w, 2), (0, 23, w, 19)]
            );
            assert_eq!(spans(&lines.layout.after_ruby), [(0, 6, w, 36)]);
            let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
            assert_eq!(spans(&rects), [line], "{width}, {ruby}");
            assert!(lines.candidates[0].ruby.is_empty());
        }
    }
}

#[test]
fn a_small_line_is_not_joined_to_a_line_across_the_ruby_of_that_line() {
    // 上から、本文と同じ幅の印の並び (6 × 8 の塗りの塊。字の形ではない)、本文の先頭の字にかかる
    // ルビ (7 × 7 の塗りの塊が 2 つ。字の並びには見えないが、本文の 2 字目から先にはかからない
    // ので、ルビ)、本文 (高さ 32)。印の並びは、本文に対してルビの位置と大きさで、本文のどの字にも
    // かかり、字の行だとも言えないので、ルビとは言えない。本文との間にルビがあるので、本文の字の
    // 上の部分でもない。行のまま残る
    let p = binary(220, 70, |x, y| {
        ((0..15).any(|i| (20 + 12 * i..26 + 12 * i).contains(&x)) && (10..18).contains(&y))
            || (((20..27).contains(&x) || (29..36).contains(&x)) && (21..28).contains(&y))
            || glyphs((x, y), (20, 30), 5, (32, 3))
    });
    let annotation = Rect::new(20, 21, 16, 7);
    assert!(!rules::is_text_run(&p, annotation, Direction::Horizontal));
    for ruby in [false, true] {
        let lines = detect_lines(&p, Ink::Strokes, ruby).unwrap();
        assert_eq!(
            spans(&lines.layout.detected),
            [(0, 10, 220, 8), (0, 21, 220, 7), (0, 30, 220, 32)]
        );
        let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
        assert_eq!(
            spans(&rects),
            [(18, 10, 178, 8), (0, 30, 220, 32)],
            "{ruby}"
        );
        assert!(lines.candidates[0].ruby.is_empty());
        let band: &[Rect] = if ruby { &[annotation] } else { &[] };
        assert_eq!(lines.candidates[1].ruby, band);
    }
}

#[test]
fn a_page_with_a_small_line_kept_apart_is_not_one_glyph() {
    // 上の試験と同じ並びを、1 字の枠の形のページ (96 × 64) に収めたもの。印の並び (y 10..18) は、
    // 本文 (y 30..62) との間にルビ (y 21..28) があるので、本文に入れない。残った 2 行の間には
    // ルビのインクがあり、上下に積んだ字の行とは見分けられないが、1 字の画としてまとめない
    let marks = |x: usize, y: usize| {
        (0..6).any(|i| (18 + 10 * i..23 + 10 * i).contains(&x)) && (10..18).contains(&y)
    };
    let p = binary(96, 64, |x, y| {
        marks(x, y)
            || outline((x, y), 20..27, 21..28)
            || outline((x, y), 29..36, 21..28)
            || outline((x, y), 16..46, 30..62)
            || outline((x, y), 50..80, 30..62)
    });
    assert!(is_glyph_frame(96, 64));
    for ruby in [false, true] {
        let lines = detect_lines(&p, Ink::Strokes, ruby).unwrap();
        assert_eq!(
            spans(&lines.layout.after_ruby),
            [(0, 10, 96, 8), (0, 30, 96, 32)]
        );
        assert!(!lines.layout.merged_strokes, "{ruby}");
        let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
        assert_eq!(spans(&rects), [(16, 10, 59, 8), (0, 30, 96, 32)]);
        assert!(lines.candidates[0].ruby.is_empty());
        let band: &[Rect] = if ruby {
            &[Rect::new(20, 21, 16, 7)]
        } else {
            &[]
        };
        assert_eq!(lines.candidates[1].ruby, band);
    }
    // ルビが無ければ、印の並びは本文に入り、1 行になる
    let p = binary(96, 64, |x, y| {
        marks(x, y) || outline((x, y), 16..46, 30..62) || outline((x, y), 50..80, 30..62)
    });
    let lines = detect_lines(&p, Ink::Strokes, true).unwrap();
    assert_eq!(spans(&lines.layout.after_ruby), [(0, 10, 96, 52)]);
    assert!(lines.candidates[0].ruby.is_empty());

    // 本文の下に、もう 1 行 (y 66..78) あるページ (96 × 84)。印の並びとルビが無ければ、本文と下の
    // 行は、1 字の離れた画としてまとまる。ルビ (字の形ではない塗りの塊) の付いた本文の上に、行の
    // まま残した印の並びがあるページは、1 字の画ではないので、3 行のまま残す
    let lower = |x: usize, y: usize| {
        outline((x, y), 16..46, 30..62)
            || outline((x, y), 50..80, 30..62)
            || outline((x, y), 16..80, 66..78)
    };
    let annotation = |x: usize, y: usize| {
        ((20..27).contains(&x) || (29..36).contains(&x)) && (21..28).contains(&y)
    };
    assert!(is_glyph_frame(96, 84));
    let plain = binary(96, 84, lower);
    let lines = detect_lines(&plain, Ink::Strokes, false).unwrap();
    assert!(lines.layout.merged_strokes);
    assert_eq!(lines.candidates.len(), 1);
    let p = binary(96, 84, |x, y| {
        marks(x, y) || annotation(x, y) || lower(x, y)
    });
    for ruby in [false, true] {
        let lines = detect_lines(&p, Ink::Strokes, ruby).unwrap();
        assert_eq!(
            spans(&lines.layout.after_ruby),
            [(0, 10, 96, 8), (0, 30, 96, 32), (0, 66, 96, 12)],
            "{ruby}"
        );
        assert!(!lines.layout.merged_strokes, "{ruby}");
        assert_eq!(lines.candidates.len(), 3);
    }
}

#[test]
fn a_line_that_took_a_band_in_is_not_split_into_ruby_again() {
    // 本文の字 (「口」の形。y 25..45) の右上に、本文と同じ行になる小さな塊 (y 17..25) があり、
    // その上に、同じ幅の帯 (y 6..14)。帯は、本文の行に対してルビの位置と大きさだが、帯のかからない
    // 字 (「口」の形) が行の上端に届かないので、行に入る。入れた後の行を成分で見直すと、小さな
    // 塊も帯も本文より上の成分になり、「口」の形が、どちらもかからない字になるが、決めたことは変えない
    let block = |x: usize, y: usize, ys: Range<usize>| (44..52).contains(&x) && ys.contains(&y);
    let p = binary(96, 52, |x, y| {
        block(x, y, 6..14) || block(x, y, 17..25) || outline((x, y), 16..36, 25..45)
    });
    // 線だけの枠 (y 17..41) で囲まれた 1 字 (y 21..37) と、枠のすぐ上の、字と同じ幅の帯 (y 8..15)。
    // 帯は、枠の中のただ 1 つの字にかかるので、行に入る。入れた後の行を成分で見直すと、枠の左右の
    // 辺が、帯のかからない字に見える
    let framed = binary(128, 48, |x, y| {
        let frame = (17..41).contains(&y)
            && (20..80).contains(&x)
            && !((19..39).contains(&y) && (22..78).contains(&x));
        (43..57).contains(&x) && (8..15).contains(&y) || frame || outline((x, y), 41..59, 21..37)
    });
    for (page, line) in [(&p, (0, 6, 96, 39)), (&framed, (0, 8, 128, 33))] {
        for ruby in [false, true] {
            let lines = detect_lines(page, Ink::Strokes, ruby).unwrap();
            assert_eq!(lines.layout.detected.len(), 2);
            assert_eq!(spans(&lines.layout.after_ruby), [line], "{ruby}");
            assert_eq!(lines.candidates.len(), 1);
            assert!(lines.candidates[0].ruby.is_empty(), "{ruby}");
            if let Some(splits) = &lines.layout.ruby {
                assert_eq!(splits.len(), 1);
                assert!(splits[0].ruby.is_empty());
            }
        }
    }
}

#[test]
fn ink_in_the_rows_between_the_two_parts_is_in_the_line_wherever_it_lies() {
    // 上の部分 (y 6..15) と下の部分 (y 23..42) の間の走査線 (y 18..20) にある、右に離れた短い線。
    // 射影の行はページの幅いっぱいの帯なので、字が上下に分かれていなければ、この線は、はじめから
    // 字と同じ行にある。上下に分かれる字でも、同じ 1 行にする
    let mark = |x: usize, y: usize| (132..142).contains(&x) && (18..20).contains(&y);
    let split = binary(160, 48, |x, y| {
        outline((x, y), 64..84, 6..15) || mark(x, y) || outline((x, y), 60..88, 23..42)
    });
    let whole = binary(160, 48, |x, y| outline((x, y), 60..88, 6..42) || mark(x, y));
    for (page, rows) in [(&split, 3), (&whole, 1)] {
        for ruby in [false, true] {
            let lines = detect_lines(page, Ink::Strokes, ruby).unwrap();
            assert_eq!(lines.layout.detected.len(), rows);
            let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
            assert_eq!(spans(&rects), [(0, 6, 160, 36)], "{rows}, {ruby}");
            assert!(lines.candidates[0].ruby.is_empty());
        }
    }
}

/// 上の帯 (6 × 8 の塗りの塊が 6 つ。y 6..14) と、その下の大きい字 (32 画素の字が 2 つ。y 28..60)
/// のページ (192 × 64) の画素か。`beside` なら、間の走査線 (y 16..26) の右に離れた所に、10 画素の
/// 字が 3 つ並ぶ。上の帯は、大きい字の行に対してルビの位置と大きさで、どの字にもかかる。塗りの
/// 塊は字の形ではないので、帯が字の行だとは言えない (字の上の部分と見分けられない)。
fn band_over_a_word((x, y): (usize, usize), beside: bool) -> bool {
    let word = |left: usize, top: usize, count: usize, size: usize, gap: usize| {
        (0..count).any(|i| {
            let from = left + i * (size + gap);
            outline((x, y), from..from + size, top..top + size)
        })
    };
    let band = (0..6).any(|i| (12 + 12 * i..18 + 12 * i).contains(&x)) && (6..14).contains(&y);
    band || (beside && word(136, 16, 3, 10, 2)) || word(12, 28, 2, 32, 4)
}

#[test]
fn a_run_of_text_beside_the_rows_between_stays_a_line_of_its_own() {
    // 上の帯は、大きい字のどれにもかかるので、その行に入る。間の走査線の右に離れた 3 字は、帯とも
    // 大きい字とも左右に重ならない別の文字列なので、行のまま残し、大きい字の行の矩形にも入れない
    let p = binary(192, 64, |x, y| band_over_a_word((x, y), true));
    // 行を残したページは、1 字の枠の形でも、1 字の画としてまとめない (`apart`)
    let detected = [(0, 6, 192, 8), (0, 16, 192, 10), (0, 28, 192, 32)];
    let rects = detected.map(|(x, y, w, h)| Rect::new(x, y, w, h));
    let rows = RubyRows::settle(
        &p,
        &rects,
        &rects.map(|r| ink_bounds(&p, r)),
        &[LineShape::Text; 3],
        &[Some(2), None, None],
        Direction::Horizontal,
    );
    assert_eq!(rows.hosts, [Some(2), None, None]);
    assert!(rows.apart);
    for ruby in [false, true] {
        let lines = detect_lines(&p, Ink::Strokes, ruby).unwrap();
        assert_eq!(spans(&lines.layout.detected), detected);
        assert_eq!(
            spans(&lines.layout.after_ruby),
            [(0, 16, 192, 10), (12, 6, 68, 54)],
            "{ruby}"
        );
        let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
        assert_eq!(spans(&rects), [(134, 16, 38, 10), (12, 6, 68, 54)]);
        assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
    }
    // 離れた 3 字が無ければ、大きい字の行は、ページの幅のまま、上の帯まで広がる
    let p = binary(192, 64, |x, y| band_over_a_word((x, y), false));
    let lines = detect_lines(&p, Ink::Strokes, false).unwrap();
    assert_eq!(spans(&lines.layout.after_ruby), [(0, 6, 192, 54)]);
    // 離れた所にあるのが 2 字の短い表示 (9 × 10 の字が 2 つ。長さ 20 は、太さ 10 の 2 倍を
    // 超えない) でも、字の形の塊が 2 つ並ぶので、別の文字列として、行のまま残す
    let short = binary(192, 64, |x, y| {
        band_over_a_word((x, y), false)
            || outline((x, y), 136..145, 16..26)
            || outline((x, y), 147..156, 16..26)
    });
    // 間の走査線に、大きい字の真上を通る 1 行の文 (10 画素の字が 9 つ。x 4..110。大きい字より
    // 長いので、大きい字のルビの候補ではない) があるとき。帯とも大きい字とも左右に重なり、矩形を
    // 分けられないので、帯も入れない。字の行をはさんで上にある帯は、大きい字の上の部分ではない。
    // 3 行のまま残り、1 字の画としても、まとめない
    let over = binary(192, 64, |x, y| {
        band_over_a_word((x, y), false)
            || (0..9).any(|i| outline((x, y), 4 + 12 * i..14 + 12 * i, 16..26))
    });
    for ruby in [false, true] {
        let lines = detect_lines(&over, Ink::Strokes, ruby).unwrap();
        assert_eq!(
            spans(&lines.layout.after_ruby),
            [(0, 6, 192, 8), (0, 16, 192, 10), (0, 28, 192, 32)],
            "{ruby}"
        );
        assert!(!lines.layout.merged_strokes);
        assert_eq!(lines.candidates.len(), 3);
        assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
    }
    let label = Rect::new(136, 16, 20, 10);
    assert!(!rules::is_text_run(&short, label, Direction::Horizontal));
    // 細い字 (3 × 10 の字が 5 つ) の並びは、字の形の塊にならないが、長さが太さの 2 倍を超え、
    // 字間の空きと、上下に分かれた画があるので、同じく、行のまま残す
    let narrow = binary(192, 64, |x, y| {
        let letters = (0..5).any(|i| {
            let left = 136 + 5 * i;
            (left..left + 3).contains(&x) && (x != left + 1 || y == 16 || y == 25)
        });
        band_over_a_word((x, y), false) || (letters && (16..26).contains(&y))
    });
    let letters = Rect::new(136, 16, 23, 10);
    assert!(rules::is_text_run(&narrow, letters, Direction::Horizontal));
    let glyphs =
        |p: &Plane, row: Rect| band_ink(p, row, Direction::Horizontal).map(|ink| ink.glyphs);
    assert_eq!(glyphs(&short, label), Some(2));
    assert_eq!(glyphs(&narrow, letters), Some(0));
    for (page, line) in [(&short, (134, 16, 24, 10)), (&narrow, (134, 16, 27, 10))] {
        for ruby in [false, true] {
            let lines = detect_lines(page, Ink::Strokes, ruby).unwrap();
            assert_eq!(
                spans(&lines.layout.after_ruby),
                [(0, 16, 192, 10), (12, 6, 68, 54)],
                "{ruby}"
            );
            let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
            assert_eq!(spans(&rects), [line, (12, 6, 68, 54)]);
            assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
        }
    }
}

#[test]
fn rows_merge_into_one_glyph_only_if_they_did_before_a_band_was_taken_in() {
    // 余白の広いページ (96 × 96) の中央に、2 字の語が上下に 2 行 (字は 16 画素、行の間は 2 画素)。
    // 上の行の字の上に、2 画素あけて、字の形ではない印 (6 × 6 の塗りの塊)。印の帯を入れる前の
    // 2 行は、まとめた高さ 34 がページの 4 割に届かず、1 字の画ではない。印の帯は上の行に入り、
    // まとめた高さは 42 (ページの 4 割以上) になるが、入れる前に 1 字の画ではなかったので、
    // 下の行とは、まとめない
    let words = |x: usize, y: usize| {
        [32, 50].iter().any(|&top| {
            outline((x, y), 30..46, top..top + 16) || outline((x, y), 50..66, top..top + 16)
        })
    };
    let marks = |x: usize, y: usize| {
        ((35..41).contains(&x) || (55..61).contains(&x)) && (24..30).contains(&y)
    };
    let p = binary(96, 96, |x, y| marks(x, y) || words(x, y));
    for ruby in [false, true] {
        let lines = detect_lines(&p, Ink::Strokes, ruby).unwrap();
        assert_eq!(
            spans(&lines.layout.detected),
            [(0, 24, 96, 6), (0, 32, 96, 16), (0, 50, 96, 16)]
        );
        assert_eq!(
            spans(&lines.layout.after_ruby),
            [(0, 24, 96, 24), (0, 50, 96, 16)]
        );
        assert!(!lines.layout.merged_strokes, "{ruby}");
        assert_eq!(lines.candidates.len(), 2);
        assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
    }
    // 印の帯が無いページは、今までどおり 2 行
    let plain = binary(96, 96, words);
    let lines = detect_lines(&plain, Ink::Strokes, false).unwrap();
    assert_eq!(lines.candidates.len(), 2);
    assert!(!lines.layout.merged_strokes);

    // 上から、上の部分 (上下に分かれる字の上の部分の形。y 4..12)、中の部分 (y 15..31)、下の部分
    // (y 35..45) の 3 つに分かれる 1 字。上の部分を入れる前の 2 行 (中と下) は、1 字の画として
    // まとまるので、上の部分を中の部分の行に入れた後も、下の部分とまとめて 1 行にする
    let glyph = binary(48, 48, |x, y| {
        split_glyph((x, y), (10, 4)) && y < 12
            || outline((x, y), 10..38, 15..31)
            || outline((x, y), 10..38, 35..45)
    });
    for ruby in [false, true] {
        let lines = detect_lines(&glyph, Ink::Strokes, ruby).unwrap();
        assert_eq!(
            spans(&lines.layout.detected),
            [(0, 4, 48, 8), (0, 15, 48, 16), (0, 35, 48, 10)]
        );
        assert_eq!(
            spans(&lines.layout.after_ruby),
            [(0, 4, 48, 27), (0, 35, 48, 10)]
        );
        assert!(lines.layout.merged_strokes, "{ruby}");
        let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
        assert_eq!(spans(&rects), [(0, 4, 48, 41)]);
    }

    // 2 字の語が上下に 2 行 (80 × 64)。上の行の字の上に、字の形ではない印 (5 × 8 の塗りの塊)。
    // 印と字の間の走査線 (y 14) に字の画があり、印は、上の行と同じ射影の行の中の、本文より外の
    // 成分になる。成分のルビを取り出すとき (`--ruby`) も、印はルビとは言えないので取り出さず、
    // 上の行は高さ 28 のまま。印を取り出したときの 2 行 (高さ 20 と 20) は、上下に積んだ語で、
    // 1 字の画ではなかったので、取り出さなくなった後も、まとめない
    let stacked = binary(80, 64, |x, y| {
        let marks = [20, 31, 44, 55]
            .iter()
            .any(|&left| (left..left + 5).contains(&x) && (6..14).contains(&y));
        let strokes = y == 14 && ((26..30).contains(&x) || (50..54).contains(&x));
        let upper = outline((x, y), 18..38, 15..34) || outline((x, y), 42..62, 15..34);
        let lower = outline((x, y), 18..38, 40..60) || outline((x, y), 42..62, 40..60);
        marks || strokes || upper || lower
    });
    let lines = detect_lines(&stacked, Ink::Strokes, true).unwrap();
    assert_eq!(
        spans(&lines.layout.detected),
        [(0, 6, 80, 28), (0, 40, 80, 20)]
    );
    assert_eq!(
        spans(&lines.layout.after_ruby),
        [(0, 6, 80, 28), (0, 40, 80, 20)]
    );
    assert!(!lines.layout.merged_strokes);
    assert_eq!(lines.candidates.len(), 2);
    assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
}

#[test]
fn rows_of_words_stay_apart_when_one_of_them_takes_a_band_in() {
    // 2 字の語が上下に 2 行 (字は 20 画素、行の間は 6 画素)。上の行の字の上に、2 画素あけて、
    // 字の形ではない印 (5 × 8 の塗りの塊。⺮ のような、字の上の部分) が 2 つずつ並ぶ。印の帯は、
    // 上の行のどの字にもかかるので、上の行に入る。入れた後の上の行は高さ 30 で、下の行 (高さ 20)
    // との比が 3/4 に届かず、入れた後の矩形では、上下に積んだ字の行に見えない。入れる前の行で
    // 確かめて、1 字の画としてまとめない
    let page = |band: bool| {
        binary(80, 64, |x, y| {
            let small = [20, 31, 44, 55]
                .iter()
                .any(|&left| (left..left + 5).contains(&x) && (4..12).contains(&y));
            let words = [14, 40].iter().any(|&top| {
                outline((x, y), 18..38, top..top + 20) || outline((x, y), 42..62, top..top + 20)
            });
            band && small || words
        })
    };
    assert!(is_glyph_frame(80, 64));
    for ruby in [false, true] {
        let lines = detect_lines(&page(true), Ink::Strokes, ruby).unwrap();
        assert_eq!(
            spans(&lines.layout.detected),
            [(0, 4, 80, 8), (0, 14, 80, 20), (0, 40, 80, 20)]
        );
        assert_eq!(
            spans(&lines.layout.after_ruby),
            [(0, 4, 80, 30), (0, 40, 80, 20)]
        );
        assert!(!lines.layout.merged_strokes, "{ruby}");
        let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
        assert_eq!(spans(&rects), [(0, 4, 80, 30), (0, 40, 80, 20)]);
        assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
    }
    // 印の帯が無いページは、今までどおり 2 行
    let lines = detect_lines(&page(false), Ink::Strokes, false).unwrap();
    assert_eq!(
        spans(&lines.layout.after_ruby),
        [(0, 14, 80, 20), (0, 40, 80, 20)]
    );
    assert!(!lines.layout.merged_strokes);
}

#[test]
fn columns_take_or_leave_what_lies_between_like_rows() {
    // 横書きの試験のページを、行の上が右になるように回した縦書きの列で、列の決まりを確かめる
    let found = [Some(2), None, None];
    let shapes = [LineShape::Text; 3];
    let settle = |p: &Plane, height: u32, rows: [(u32, u32, u32, u32); 3]| {
        let rect = |span| {
            let (x, y, w, h) = turned_span(height, span);
            Rect::new(x, y, w, h)
        };
        let width = p.height as u32;
        let detected = rows.map(|(_, y, _, h)| rect((0, y, width, h)));
        let bounds = rows.map(rect);
        for (row, ink) in detected.iter().zip(&bounds) {
            assert_eq!(ink_bounds(p, *row), *ink);
        }
        RubyRows::settle(p, &detected, &bounds, &shapes, &found, Direction::Vertical)
    };
    // 右の部分と左の部分の間の列にある、上下に離れた短い線は、同じ列に入る
    let mark = turned(160, 48, |x, y| {
        outline((x, y), 64..84, 6..15)
            || ((132..142).contains(&x) && (18..20).contains(&y))
            || outline((x, y), 60..88, 23..42)
    });
    let rows = settle(
        &mark,
        48,
        [(64, 6, 20, 9), (132, 18, 10, 2), (60, 23, 28, 19)],
    );
    assert_eq!(rows.owners, [None; 3]);
    assert_eq!(rows.hosts, [Some(2), Some(2), None]);
    assert_eq!(rows.rows[2], Rect::new(6, 0, 36, 160));
    assert!(!rows.apart);
    // 間の列にある、上下に離れた字の並びは、列のまま残り、広げた列の矩形に入らない
    let text = turned(192, 64, |x, y| band_over_a_word((x, y), true));
    let rows = settle(
        &text,
        64,
        [(12, 6, 66, 8), (136, 16, 34, 10), (12, 28, 68, 32)],
    );
    assert_eq!(rows.owners, [None; 3]);
    assert_eq!(rows.hosts, [Some(2), None, None]);
    assert_eq!(
        spans(&rows.rows),
        [(50, 0, 8, 192), (38, 0, 10, 192), (4, 12, 54, 68)]
    );
    assert!(rows.apart);
}

#[test]
fn a_band_is_ruby_from_four_glyph_cells_of_text_on() {
    // 本文 (太さ 16) と、2 画素あけた帯 (太さ 7) が、同じ長さで続く。本文は 1 つの連なりで、帯の
    // かからない字は無い。帯が字の一部なら、字の升目は 25。本文の長さが 100 から、帯はルビ
    for vertical in [false, true] {
        let direction = if vertical {
            Direction::Vertical
        } else {
            Direction::Horizontal
        };
        for (length, ruby) in [(99, false), (100, true), (101, true)] {
            let page = |x: usize, y: usize| {
                (10..10 + length).contains(&x) && ((10..17).contains(&y) || (19..35).contains(&y))
            };
            let spans = [(10, 10, length as u32, 7), (10, 19, length as u32, 16)];
            let (p, spans) = if vertical {
                (turned(130, 45, page), spans.map(|s| turned_span(45, s)))
            } else {
                (binary(130, 45, page), spans)
            };
            let [band, own] = spans.map(|(x, y, w, h)| Rect::new(x, y, w, h));
            assert_eq!(ink_bounds(&p, band), band);
            assert_eq!(ink_bounds(&p, own), own);
            assert!(!has_bare_glyph(&p, band, own, direction));
            assert_eq!(
                is_ruby_band(&p, band, own, direction),
                ruby,
                "{length}, {vertical}"
            );
        }
    }
}

#[test]
fn columns_settle_their_ruby_like_rows() {
    // 上の 2 つの試験の横書きのページを、行の上が右になるように回した縦書きの列。右の部分は、
    // 列のどの字にもかかるなら列に入り、かからない字があればルビ
    let height = 48;
    let found = [Some(1), None];
    let shapes = [LineShape::Text; 2];
    let settle = |p: &Plane, band: (u32, u32, u32, u32), own: (u32, u32, u32, u32)| {
        let rect = |span| {
            let (x, y, w, h) = turned_span(height, span);
            Rect::new(x, y, w, h)
        };
        let detected = [rect((0, 8, 200, 8)), rect((0, 19, 200, 21))];
        let bounds = [rect(band), rect(own)];
        assert_eq!(ink_bounds(p, detected[0]), bounds[0]);
        assert_eq!(ink_bounds(p, detected[1]), bounds[1]);
        RubyRows::settle(p, &detected, &bounds, &shapes, &found, Direction::Vertical)
    };
    let split = turned(200, 48, |x, y| {
        split_glyph((x, y), (60, 8)) || split_glyph((x, y), (92, 8))
    });
    let rows = settle(&split, (64, 8, 52, 8), (60, 19, 60, 21));
    assert_eq!(rows.owners, [None, None]);
    assert_eq!(rows.hosts, [Some(1), None]);
    assert_eq!(spans(&rows.rows), [(32, 0, 8, 200), (8, 0, 32, 200)]);
    assert!(!rows.apart);
    let bare = turned(200, 48, |x, y| {
        split_glyph((x, y), (60, 8)) || outline((x, y), 92..120, 19..40)
    });
    let rows = settle(&bare, (64, 8, 20, 8), (60, 19, 60, 21));
    assert_eq!(rows.owners, [Some(1), None]);
    assert_eq!(rows.hosts, [None, None]);
    assert_eq!(spans(&rows.rows), [(32, 0, 8, 200), (8, 0, 21, 200)]);
}
