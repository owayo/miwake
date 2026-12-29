//! 小さな横書きの見出し。単色の地にある罫線や、行をまたぐ端の飾りを見分ける。

use std::ops::Range;

use miwake_core::{Rect, Result};

use super::{Lines, detect_page_lines, include_row_margins, rules};
use crate::binarize::{Ink, binarize_at, otsu_threshold};
use crate::plane::{Plane, ink_bounds};
use crate::profile::{extent, runs};
use crate::result::Direction;

/// 幅いっぱいの罫線と、隅のごく短い枠の残り。本文と空行を隔てた最初と最後の帯だけを見る。
fn frame_edge(gray: &Plane, ground: u8, mut rows: Range<usize>) -> bool {
    let (w, h) = (gray.width, gray.height);
    if rows.len() > h / 8 || rows.start.min(h - rows.end) > h / 6 {
        return false;
    }
    rows.all(|y| {
        let row = gray.row(y);
        if row[0] != ground && row.iter().all(|&v| v == row[0]) {
            return true;
        }
        let n = h / 8;
        // 端から続く塗りだけを許し、離れた点や短い横画を拾わない。
        let left = row
            .iter()
            .take_while(|&&v| v != ground && v == row[0])
            .count();
        let right = row
            .iter()
            .rev()
            .take_while(|&&v| v != ground && v == row[w - 1])
            .count();
        left.max(right) <= n && row[left..w - right].iter().all(|&v| v == ground)
    })
}

/// 片側を縦に走る細長い三角形。幅が一方向に変わる塗りと、文字から離す空白列を求める。
fn wedge(gray: &Plane, ground: u8, left: bool) -> Option<usize> {
    let (w, h) = (gray.width, gray.height);
    let at = |x, y| gray.at(if left { x } else { w - 1 - x }, y);
    let ys = extent(0..h, |y| at(0, y) != ground)?;
    if ys.len() < h.div_ceil(2) {
        return None;
    }
    let color = at(0, ys.start);
    let width = |y| (0..w).take_while(|&x| at(x, y) == color).count();
    let (a, b) = (width(ys.start), width(ys.end - 1));
    let widest = a.max(b);
    if a.min(b) > 2 || widest < 3 || widest > ys.len() / 4 {
        return None;
    }
    let mut previous = a;
    for y in 0..h {
        let n = width(y);
        if ys.contains(&y) {
            // 斜辺は 1 行で 1 画素まで動く。端だけが太い縦画は残す。
            if n == 0
                || n.abs_diff(previous) > 1
                || (a < b && n < previous)
                || (a > b && n > previous)
            {
                return None;
            }
            previous = n;
        }
        if !(n..widest + 2).all(|x| at(x, y) == ground) {
            return None;
        }
    }
    Some(widest)
}

/// 左右の端に何かが写り、単色の地が過半を占める小さな横長の画像に限る。
/// 枠の辺は本文と離れた帯、三角形は行間を埋め、全体を一つの帯にする。
fn interior(gray: &Plane) -> Option<(Rect, u8)> {
    let (w, h) = (gray.width, gray.height);
    if !(12..=96).contains(&h) || w < h * 3 / 2 {
        return None;
    }
    let side = gray.at(0, h / 2);
    if (0..h).all(|y| gray.at(0, y) == side && gray.at(w - 1, y) == side) {
        return None;
    }
    let histogram = gray.histogram(0..w, 0..h);
    let ground = histogram.iter().position(|&n| n > w * h / 2)? as u8;

    let mut bands = runs(0..h, 0, |y| gray.row(y).iter().any(|&v| v != ground));
    let first = bands.next()?;
    let mut ys = 0..h;
    let mut xs = 0..w;
    if let Some(last) = bands.last() {
        if frame_edge(gray, ground, first.clone()) {
            ys.start = first.end;
        }
        if frame_edge(gray, ground, last.clone()) {
            ys.end = last.start;
        }
    } else if let Some(n) = wedge(gray, ground, false) {
        xs.end -= n;
    } else if let Some(n) = wedge(gray, ground, true) {
        xs.start += n;
    }
    let rect = Rect::new(
        xs.start as u32,
        ys.start as u32,
        xs.len() as u32,
        ys.len() as u32,
    );
    (rect != gray.bounds()).then_some((rect, ground))
}

/// 濃い枠があると、ページのしきい値では枠だけが残り、薄い本文は消える。
/// 枠の内側に地より明るい画か暗い画の一方だけがあれば、地を白、画を黒まで伸ばす。
fn normalize(gray: &Plane, rect: Rect, ground: u8) -> Option<Plane> {
    let xs = rect.x as usize..rect.right() as usize;
    let ys = rect.y as usize..rect.bottom() as usize;
    let hist = gray.histogram(xs.clone(), ys.clone());
    let low = hist.iter().position(|&n| n != 0)? as u8;
    let high = hist.iter().rposition(|&n| n != 0)? as u8;
    if low == high || low != ground && high != ground {
        return None;
    }
    let mut clean = Plane::from_vec(gray.width, gray.height, vec![255; gray.data.len()]);
    for y in ys {
        for x in xs.clone() {
            let diff = u16::from(gray.at(x, y).abs_diff(ground));
            clean.data[y * gray.width + x] = 255 - (diff * 255 / u16::from(high - low)) as u8;
        }
    }
    Some(clean)
}

/// 枠を外すと横書きの語が残ること。三角形なら、実際に 2 行以上に分かれること。
/// 単独の横棒や点、縦書きの列などは元のページで検出する。
pub(super) fn detect(gray: &Plane, ruby: bool) -> Result<Option<Lines>> {
    let Some((inside, ground)) = interior(gray) else {
        return Ok(None);
    };
    let Some(clean) = normalize(gray, inside, ground) else {
        return Ok(None);
    };
    let threshold = otsu_threshold(
        &clean.histogram(0..gray.width, 0..gray.height),
        gray.data.len(),
    );
    let binary = binarize_at(&clean, threshold);
    let mut lines = detect_page_lines(&binary, &clean, Ink::Strokes, ruby, &[])?;
    let horizontal = Direction::Horizontal;
    let text = lines
        .candidates
        .iter()
        .filter(|line| {
            let b = ink_bounds(&binary, line.rect);
            line.direction == horizontal
                && b.height >= 6
                && rules::is_text_run(&binary, b, horizontal)
        })
        .count();
    let needed = if inside.width == gray.width as u32 {
        1
    } else {
        2
    };
    if text < needed {
        return Ok(None);
    }
    // 余白も同じ二値画像で決める。行に入力面を持たせると、ページ側で余白は二重に付かない。
    include_row_margins(&binary, Ink::Strokes, &mut lines);
    for (line, rect) in lines.candidates.iter_mut().zip(&mut lines.layout.lines) {
        let Some(body) = line.rect.intersection(&inside) else {
            return Ok(None);
        };
        let rows = body.y as usize..body.bottom() as usize;
        let cols = body.x as usize..body.right() as usize;
        let data = rows
            .clone()
            .flat_map(|y| clean.row(y)[cols.clone()].iter().copied())
            .collect();
        line.normalized = Some(Plane::from_vec(cols.len(), rows.len(), data));
        line.rect = body;
        *rect = body;
    }
    Ok(Some(lines))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LineRegion;
    use crate::Options;
    use crate::layout::tests::{binary, glyphs};
    use crate::testutil::{paint, tiny_engine};

    fn rows(page: &Plane, ruby_separation: bool) -> Vec<Rect> {
        let prep = tiny_engine()
            .prepare(
                &page.to_image().unwrap(),
                &Options {
                    ruby_separation,
                    ..Default::default()
                },
            )
            .unwrap();
        let rects: Vec<_> = prep.lines.iter().map(|line| line.rect).collect();
        assert_eq!(rects, prep.layout.lines);
        rects
    }

    #[test]
    fn edge_rules_and_corner_fragments_leave_the_body_and_its_margins() {
        for pad in [0, 6] {
            let h = 44 + 2 * pad;
            let body = binary(104, h, |x, y| glyphs((x, y), (12, 12 + pad), 4, (18, 2)));
            let expected = rows(&body, true);
            assert_eq!(expected, [Rect::new(0, pad as u32 + 9, 104, 24)]);
            for (ground, ink, edge) in [(64, 160, 4), (64, 88, 4), (200, 170, 0)] {
                for width in [104, 3] {
                    let mut page = body.map(|v| if v == 0 { ink } else { ground });
                    paint(&mut page, 0..width, pad..pad + 2, edge);
                    paint(&mut page, 104 - width..104, h - pad - 3..h - pad, edge);
                    assert_eq!(rows(&page, true), expected, "{pad} {ground} {ink} {width}");
                }
            }
        }
    }

    #[test]
    fn a_tapered_edge_does_not_bridge_text_rows() {
        for pad in [0, 8] {
            let body = binary(120, 56 + 2 * pad, |x, y| {
                [4, 32]
                    .iter()
                    .any(|top| glyphs((x, y), (18, top + pad), 4, (18, 2)))
                    || (99..102).contains(&x) && (46 + pad..49 + pad).contains(&y)
            });
            for (ground, ink) in [(224, 64), (224, 202), (62, 98)] {
                let mut page = body.map(|v| if v == 0 { ink } else { ground });
                for dy in 0..56 {
                    paint(&mut page, 119 - dy / 6..120, pad + dy..pad + dy + 1, 16);
                }
                for ruby in [false, true] {
                    let actual = rows(&page, ruby);
                    assert_eq!(actual.len(), 2, "{pad} {ground} {ink}");
                    for (line, top) in actual.iter().zip([4, 32]) {
                        let top = (top + pad) as u32;
                        assert_eq!((line.y, line.height), (top - 3, 24));
                        assert!(line.x <= 18 && line.right() >= 102);
                        assert!(line.right() <= 110);
                    }
                }
            }
        }
    }

    #[test]
    fn a_heading_inside_a_larger_image_keeps_the_coordinates_of_both_rows() {
        let engine = tiny_engine();
        let options = Options::default();
        let (dx, dy) = (31, 74);
        let mut page = binary(220, 160, |x, y| {
            [4, 32]
                .iter()
                .any(|top| glyphs((x, y), (dx + 18, dy + top), 4, (18, 2)))
        });
        for y in 0..56 {
            paint(&mut page, dx + 119 - y / 6..dx + 120, dy + y..dy + y + 1, 0);
        }
        let image = page.to_image().unwrap();
        let roi = Rect::new(dx as u32, dy as u32, 120, 56);
        let mut expected = engine
            .recognize(&image.crop(roi).unwrap(), &options)
            .unwrap();
        assert_eq!(expected.lines.len(), 2);
        expected.width = image.width();
        expected.height = image.height();
        for line in &mut expected.lines {
            assert!(line.bbox.right() <= 110);
            line.bbox.x += roi.x;
            line.bbox.y += roi.y;
        }
        assert_eq!(
            engine.recognize_in(&image, roi, &options).unwrap(),
            expected
        );
    }

    #[test]
    fn given_lines_isolated_strokes_and_ruby_are_preserved() {
        let mut page = binary(104, 52, |x, y| {
            glyphs((x, y), (8, 22), 4, (18, 2)) || glyphs((x, y), (12, 12), 3, (7, 1))
        });
        let options = Options {
            ruby_separation: true,
            ..Default::default()
        };
        let expected = tiny_engine()
            .prepare(&page.to_image().unwrap(), &options)
            .unwrap();
        assert_eq!(expected.lines.len(), 1);
        assert!(!expected.layout.ruby.as_ref().unwrap()[0].ruby.is_empty());
        paint(&mut page, 0..104, 0..2, 0);
        paint(&mut page, 0..104, 49..52, 0);
        let input = page.to_image().unwrap();
        let result = tiny_engine().prepare(&input, &options).unwrap();
        assert_eq!(result.layout.lines, expected.layout.lines);
        assert_eq!(result.layout.ruby, expected.layout.ruby);
        let rule = Rect::new(0, 0, 104, 2);
        let given = tiny_engine()
            .prepare_lines(&input, &[LineRegion::new(rule)], &Options::default())
            .unwrap();
        assert_eq!(given.layout.lines, [rule]);
        let isolated = binary(96, 40, |_, y| y < 2);
        assert_eq!(rows(&isolated, true), [Rect::new(0, 0, 96, 2)]);
    }

    #[test]
    fn the_edge_must_be_separate_from_letters_and_marks() {
        let mut page = binary(120, 56, |x, y| {
            [6, 32]
                .iter()
                .any(|top| glyphs((x, y), (16, *top), 4, (18, 2)))
        });
        // 端にある小さい点の並びと、途中で太さの変わる縦画は残す。
        let mut dots = page.clone();
        paint(&mut dots, 0..2, 0..2, 0);
        paint(&mut dots, 4..6, 0..2, 0);
        assert!(detect(&dots, true).unwrap().is_none());
        paint(&mut page, 119..120, 0..56, 0);
        paint(&mut page, 113..120, 54..56, 0);
        assert!(detect(&page, true).unwrap().is_none());
        // 三角形と文字のあいだに空白列がない。
        for y in 0..56 {
            paint(&mut page, 119 - y / 6..120, y..y + 1, 0);
        }
        paint(&mut page, 108..114, 48..50, 0);
        assert!(detect(&page, true).unwrap().is_none());
    }
}
