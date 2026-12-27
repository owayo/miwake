//! 明暗が逆の面の中と外に縦書きの列があるページ。面の中だけインクの極性を変え、
//! 字の射影からページの列を読んで、各列をその地の明るさに合わせて認識する。

use miwake_core::{Rect, Result};

use super::orientation::is_glyph_column;
use super::regions::columns;
use super::shapes::is_filled_surface;
use super::{Lines, detect_page_lines};
use crate::Direction;
use crate::binarize::{Ink, binarize_at, border_is_dark, otsu_threshold};
use crate::diagnostics::Orientation;
use crate::plane::{Plane, ink_bounds};
use crate::vertical_marks::panel_column_input;

/// 高さ 24 以上の面の左辺には、8 行おきの走査線が少なくとも 3 本当たる。3 本を結ぶ 17 画素に
/// 明暗の境が続かないページでは二値画像を作らず戻る。字の縦画や罫もここを通るので、射影の後で
/// 面の四辺を確かめる。
fn may_have_panel(gray: &Plane, threshold: u8, dark: bool) -> bool {
    const STEP: usize = 8;
    let edge =
        |row: &[u8], x: usize| (row[x - 1] <= threshold) == dark && (row[x] <= threshold) != dark;
    (0..gray.height - 2 * STEP).step_by(STEP).any(|y| {
        let top = gray.row(y);
        let mid = gray.row(y + STEP);
        let bottom = gray.row(y + 2 * STEP);
        (1..gray.width).any(|x| {
            edge(top, x)
                && edge(mid, x)
                && edge(bottom, x)
                && (y + 1..y + 2 * STEP).all(|k| edge(gray.row(k), x))
        })
    })
}

/// 面の四辺を同じ地が囲み、面が塗りの列の形をしているか。途中で色の変わる列、枠、太い字を外す。
fn panel(binary: &Plane, rect: Rect) -> bool {
    if rect.x == 0
        || rect.y == 0
        || rect.right() >= binary.width as u64
        || rect.bottom() >= binary.height as u64
        || rect.width < 16
        || rect.height < 24
        || rect.height < rect.width
        || !is_filled_surface(binary, rect, Direction::Vertical)
    {
        return false;
    }
    let xs = rect.x as usize..rect.right() as usize;
    let ys = rect.y as usize..rect.bottom() as usize;
    [ys.start, ys.end - 1]
        .iter()
        .all(|&y| binary.row(y)[xs.clone()].iter().all(|&v| v == 0))
        && ys
            .clone()
            .all(|y| binary.at(xs.start, y) == 0 && binary.at(xs.end - 1, y) == 0)
}

fn contains_column(panel: Rect, column: Rect) -> bool {
    panel.x <= column.x && column.right() <= panel.right()
}

fn glyphs(binary: &Plane, rect: Rect) -> bool {
    let xs = rect.x as usize..rect.right() as usize;
    is_glyph_column(binary, Ink::Strokes, xs.clone(), |y| {
        binary.row(y)[xs.clone()].contains(&0)
    })
}

/// 面の中だけを反転する。二値の面では面の中の字が前景になり、グレーでは明るい地に暗い字になる。
fn invert_panels(plane: &mut Plane, panels: &[Rect]) {
    for rect in panels {
        for y in rect.y as usize..rect.bottom() as usize {
            let base = y * plane.width;
            for v in &mut plane.data[base + rect.x as usize..base + rect.right() as usize] {
                *v = 255 - *v;
            }
        }
    }
}

/// 明暗が逆の面の内外で縦に並ぶ字を確かめ、各列の入力にその地に合わせたグレーを使う。
pub(crate) fn detect(gray: &Plane, threshold: u8, ruby: bool) -> Result<Option<Lines>> {
    if gray.width < 16 || gray.height < 24 {
        return Ok(None);
    }
    let Some(dark) = border_is_dark(gray, threshold) else {
        return Ok(None);
    };
    if !may_have_panel(gray, threshold, dark) {
        return Ok(None);
    }
    let binary = gray.map(|v| if (v <= threshold) == dark { 255 } else { 0 });
    let panels: Vec<_> = columns(&binary)
        .into_iter()
        .map(|r| ink_bounds(&binary, r))
        .filter(|&r| panel(&binary, r))
        .collect();
    if panels.is_empty() {
        return Ok(None);
    }
    drop(binary);
    let mut normalized = if dark {
        gray.map(|v| 255 - v)
    } else {
        gray.clone()
    };
    invert_panels(&mut normalized, &panels);
    // 面とページの地を同じ側にそろえると、面の広さがしきい値に与える影響が消える。
    let histogram = normalized.histogram(0..normalized.width, 0..normalized.height);
    let threshold = otsu_threshold(&histogram, normalized.data.len());
    let binary = binarize_at(&normalized, threshold);
    let rects = columns(&binary);
    // 面に正方形の字が縦に並ぶ列があり、面の外にも同じ形の列があること。
    // 空の面を字の列には数えない。ほかの向きの字や絵を含む面が混じるページは見送る。
    let columns_of_glyphs: Vec<_> = rects.into_iter().filter(|&r| glyphs(&binary, r)).collect();
    if !columns_of_glyphs
        .iter()
        .any(|&r| !panels.iter().any(|&p| contains_column(p, r)))
    {
        return Ok(None);
    }
    let mut has_panel_text = false;
    for &p in &panels {
        if columns_of_glyphs.iter().any(|&r| contains_column(p, r)) {
            has_panel_text = true;
        } else if !ink_bounds(&binary, p).is_empty() {
            return Ok(None);
        }
    }
    if !has_panel_text {
        return Ok(None);
    }
    let mut lines = detect_page_lines(&binary, &normalized, Ink::Strokes, ruby, &panels)?;
    if lines.orientation.used != Orientation::Vertical {
        return Ok(None);
    }
    for c in &mut lines.candidates {
        c.normalized = Some(panel_column_input(&normalized, &binary, c.rect));
    }
    lines.layout.vertical_panels = panels;
    Ok(Some(lines))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::plane;

    // 面の中の 2 列と、ページの 2 列。四角い字を縦に積む。
    fn screen(dark: bool, panel_text: bool, page_text: bool) -> Plane {
        plane(200, 200, |x, y| {
            let inside = (12..86).contains(&x) && (8..192).contains(&y);
            let glyph = [22, 55, 123, 160].iter().any(|&left| {
                (left..left + 15).contains(&x) && (24..150).contains(&y) && (y - 24) % 19 < 15
            });
            let ink = glyph && if inside { panel_text } else { page_text };
            if dark ^ inside ^ ink { 22 } else { 233 }
        })
    }

    #[test]
    fn upright_text_on_both_grounds_is_read_in_right_to_left_order() {
        let mut first = None;
        for dark in [false, true] {
            let gray = screen(dark, true, true);
            for ruby in [false, true] {
                let found = detect(&gray, 120, ruby).unwrap().unwrap();
                let xs: Vec<_> = found.candidates.iter().map(|c| c.rect.x).collect();
                assert_eq!(xs, [160, 123, 55, 22]);
                assert!(
                    found
                        .candidates
                        .iter()
                        .all(|c| c.direction == Direction::Vertical && c.ruby.is_empty())
                );
                if let Some(ref expected) = first {
                    assert_eq!(&found.candidates, expected);
                } else {
                    first = Some(found.candidates);
                }
            }
        }
    }

    #[test]
    fn a_second_empty_panel_preserves_the_text_panel_but_a_horizontal_label_is_not_dropped() {
        let gray = screen(false, true, true);
        for label in [false, true] {
            let mut page = gray.clone();
            for y in 8..192 {
                for x in 92..114 {
                    let inside_label = label && (95..111).contains(&x) && (50..56).contains(&y);
                    page.data[y * page.width + x] = if inside_label { 233 } else { 22 };
                }
            }
            let found = detect(&page, 120, false).unwrap();
            if label {
                assert!(found.is_none());
            } else {
                let lines = found.unwrap();
                assert_eq!(lines.layout.vertical_panels.len(), 2);
                assert_eq!(
                    lines
                        .candidates
                        .iter()
                        .map(|c| c.rect.x)
                        .collect::<Vec<_>>(),
                    [160, 123, 55, 22]
                );
            }
        }
    }

    #[test]
    fn an_outside_column_does_not_obscure_the_unique_parent_of_panel_ruby() {
        use crate::layout::LineShape;
        use crate::layout::ruby_rows::parents_among_text_lines;

        let page = Rect::new(65, 20, 32, 150);
        let parent = Rect::new(100, 36, 12, 100);
        let ruby = Rect::new(113, 45, 7, 26);
        let rects = [page, parent, ruby];
        let shapes = [LineShape::Text; 3];
        assert_eq!(
            parents_among_text_lines(&rects, &shapes, Direction::Vertical, &[])[2],
            None
        );
        let panel = Rect::new(99, 8, 71, 250);
        assert_eq!(
            parents_among_text_lines(&rects, &shapes, Direction::Vertical, &[panel])[2],
            Some(1)
        );
    }

    #[test]
    fn a_small_page_label_beside_a_panel_stays_on_the_page() {
        let binary = plane(160, 280, |x, y| {
            let body = [62, 120].iter().any(|&left| (left..left + 16).contains(&x))
                && (40..200).contains(&y)
                && (y - 40) % 20 < 16;
            let label = (81..88).contains(&x) && (47..72).contains(&y) && y % 9 < 7;
            if body || label { 0 } else { 255 }
        });
        let found = |panels: &[Rect]| {
            detect_page_lines(&binary, &binary, Ink::Strokes, true, panels)
                .unwrap()
                .candidates
        };
        // 面の境がなければ、右側にある小さい列はルビになる。
        assert_eq!(found(&[]).len(), 2);
        let panel = Rect::new(20, 8, 60, 250);
        let kept = found(&[panel]);
        assert_eq!(kept.len(), 3);
        assert!(kept.iter().all(|c| c.ruby.is_empty()));
    }

    #[test]
    fn a_solid_decoration_or_an_isolated_panel_is_left_to_the_page_detector() {
        for dark in [false, true] {
            for (inside, outside) in [(false, true), (true, false)] {
                assert!(
                    detect(&screen(dark, inside, outside), 120, false)
                        .unwrap()
                        .is_none()
                );
            }
        }
    }
}
