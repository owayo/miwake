use super::*;
use crate::layout::tests::{binary, mask, spans};

#[test]
fn the_three_one_percent_rules_differ_only_on_very_wide_pages() {
    // 行の射影は f32、列の射影は f64、文字の行が複数あるかの判定は整数で 1% を計算する
    let rows = row_ink_minimum;
    let columns = column_ink_minimum;
    let bands = crate::profile::band_ink_minimum;
    for (size, minimum) in [
        (0, 1),
        (1, 1),
        (199, 1),
        (200, 2),
        (1920, 19),
        (16_777_298, 167_772),
    ] {
        assert_eq!(
            (rows(size), columns(size), bands(size)),
            (minimum, minimum, minimum),
            "{size}"
        );
    }
    // f32 は 16,777,299 を 16,777,300 に丸めてから掛けるので、1 多い
    let size = 16_777_299;
    assert_eq!(
        (rows(size), columns(size), bands(size)),
        (167_773, 167_772, 167_772)
    );
}

#[test]
fn projection_finds_rows_and_drops_specks() {
    for height in [800, 1600] {
        let p = binary(1200, height, |x, y| {
            // 高さ 8 の行が 48 本
            ((8..8 + 48 * 16).contains(&y)
                && (y - 8) % 16 < 8
                && (12..252).contains(&x)
                && x % 12 < 6)
                // 1・2 画素の点は行にしない
                || (y == height - 1 && x == 24)
                || ((height - 4..height - 2).contains(&y) && (12..36).contains(&x))
        });
        let lines = lines_by_projection(&p);
        assert_eq!(lines.len(), 48, "height {height}");
        for (i, line) in lines.iter().enumerate() {
            assert_eq!((line.y, line.height), (8 + i as u32 * 16, 8));
        }
    }
    // 1 画素の高さの行は捨て、下端まで続く行も閉じる
    let p = binary(200, 8, |x, y| {
        (y < 2 && x == 0) || ((y == 3 || y >= 6) && x < 2)
    });
    assert_eq!(spans(&lines_by_projection(&p)), [(0, 6, 200, 2)]);
}

#[test]
fn short_rows_include_thin_strokes_on_wide_pages() {
    for width in [320, 1280, 2560] {
        let page = binary(width, 120, |x, y| {
            // 2 字の本文に、1 画素しかない上端と下端を付ける。
            ((20..32).contains(&y) || (70..82).contains(&y))
                && ((40..46).contains(&x) || (57..63).contains(&x))
                || [18, 19, 32, 33, 68, 69, 82, 83].contains(&y) && x == 42
                || y == 50  // 水平罫線
                || (x == 300 && y == 105)
        });
        assert_eq!(
            spans(&lines_by_projection(&page)),
            [(0, 18, width as u32, 16), (0, 68, width as u32, 16)]
        );
    }
    // 全高の縦罫線と離れた小さな図形を、一つの横長の行として拾わない。
    let ruled = binary(1280, 80, |x, y| {
        (400..403).contains(&x)
            || ((90..96).contains(&x) && (50..58).contains(&y))
            || ((30..40).contains(&x) || (45..55).contains(&x)) && (11..21).contains(&y)
    });
    assert_eq!(spans(&lines_by_projection(&ruled)), [(0, 11, 1280, 10)]);
}

#[test]
fn components_group_by_vertical_overlap() {
    let p = binary(400, 200, |x, y| {
        ((20..40).contains(&y) && [50..70, 80..100, 110..130].iter().any(|r| r.contains(&x)))
            || ((120..140).contains(&y) && [50..70, 80..100].iter().any(|r| r.contains(&x)))
            // 小さな点は捨てる
            || (x, y) == (10, 10)
    });
    assert_eq!(
        spans(&lines_by_components(&mask(&p)).unwrap()),
        [(50, 20, 80, 20), (50, 120, 50, 20)]
    );
    let blank = binary(100, 100, |_, _| false);
    assert!(lines_by_components(&mask(&blank)).unwrap().is_empty());
}

#[test]
fn columns_are_ordered_from_the_right() {
    let p = binary(100, 100, |x, _| {
        (10..15).contains(&x) || (50..55).contains(&x)
    });
    assert_eq!(spans(&columns(&p)), [(50, 0, 5, 100), (10, 0, 5, 100)]);
    // 幅 1 の列は捨てる
    let p = binary(100, 100, |x, _| x == 99);
    assert!(columns(&p).is_empty());
}

#[test]
fn components_share_a_line_from_half_the_height_of_the_lower_one() {
    let line = Rect::new(0, 10, 50, 20);
    // 高さ 8 の成分は、4 行が重なれば同じ行
    assert!(shares_a_line(&line, &Rect::new(60, 26, 9, 8)));
    assert!(!shares_a_line(&line, &Rect::new(60, 27, 9, 8)));
    assert!(shares_a_line(&Rect::new(60, 6, 9, 8), &line));
    assert!(!shares_a_line(&Rect::new(60, 5, 9, 8), &line));
    // 高さ 7 の成分は、3 行では足りない (3 × 2 < 7)
    assert!(shares_a_line(&line, &Rect::new(60, 26, 9, 7)));
    assert!(!shares_a_line(&line, &Rect::new(60, 27, 9, 7)));
    // 接するだけなら別の行
    assert!(!shares_a_line(&line, &Rect::new(60, 30, 9, 8)));
}
