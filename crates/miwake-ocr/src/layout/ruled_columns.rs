//! 暗地の縦の本文。罫を外すと従来の明暗判定・字列の判定がどちらも成立する場合だけ、
//! その列の認識入力を明るい地にそろえる。元のページのグレーと二値は保持する。

use miwake_core::{Rect, Result};
use miwake_ops::components::{Connectivity, connected_components};

use super::orientation::{has_spaced_columns, is_glyph_column, vertical_rule};
use super::regions::column_runs;
use super::shapes::frame_interior;
use super::{Lines, detect_lines};
use crate::binarize::{Ink, STROKE_SOLIDITY, binarize_page, ground_pixels, hull_area};
use crate::diagnostics::{Orientation, RuledColumns};
use crate::plane::{Plane, ink_bounds};
use crate::profile::{column_counts, runs};
use crate::vertical_marks::panel_column_input;

/// 地との中間調まで含めた明るい成分で、塗りの面の内部に暗い画があるか。傾いた面や角丸の面は
/// 外接矩形より凸包の方がよく合う。暗い画が片辺まで達するラベルも、上下両側の塗りで捉える。
fn possible_labels(gray: &Plane, cutoff: u8, threshold: u8) -> Result<Vec<Rect>> {
    let weak = gray.map(|v| if v >= cutoff { 255 } else { 0 });
    let labels = connected_components(&weak.to_image()?, Connectivity::Four)?;
    let components = labels.components();
    let mut strong = vec![0u64; components.len()];
    let mut extents: Vec<Vec<(u32, u32, u32)>> = vec![Vec::new(); components.len()];
    for y in 0..labels.height() {
        for (x, &id) in labels.row(y).iter().enumerate() {
            if id == 0 {
                continue;
            }
            let i = id as usize - 1;
            if components[i].bounds.width < 3 || components[i].bounds.height < 3 {
                continue;
            }
            strong[i] += u64::from(gray.at(x, y as usize) > threshold);
            let x = x as u32;
            match extents[i].last_mut() {
                Some((last, _, right)) if *last == y => *right = x + 1,
                _ => extents[i].push((y, x, x + 1)),
            }
        }
    }
    let mut panels = Vec::new();
    for ((c, rows), strong) in components.iter().zip(extents).zip(strong) {
        let r = c.bounds;
        if rows.len() < 3 {
            continue;
        }
        let dark_inside = |strips: &[(u32, u32, u32)]| {
            strips.windows(3).any(|w| {
                let left = w[0].1.max(w[2].1) + 1;
                let right = w[0].2.min(w[2].2).saturating_sub(1);
                (left..right).any(|x| gray.at(x as usize, w[1].0 as usize) < cutoff)
            })
        };
        let hull = hull_area(&rows);
        // 細い明るい字のにじみは一画素外までで、にじみを含めると凸包が埋まることがある。
        // 塗りの面なら強い明るさだけでも面積があるか、明るい縁の一画素内側にも中間色の地が残る。
        let raised_ground = || {
            ((r.y + 1) as usize..r.bottom() as usize - 1).any(|y| {
                ((r.x + 1) as usize..r.right() as usize - 1).any(|x| {
                    gray.at(x, y) >= cutoff
                        && (y - 1..=y + 1)
                            .all(|yy| gray.row(yy)[x - 1..=x + 1].iter().all(|&v| v <= threshold))
                })
            })
        };
        if c.pixels as f64 >= STROKE_SOLIDITY * hull
            && dark_inside(&rows)
            && (strong as f64 >= 0.6 * hull || raised_ground())
        {
            panels.push(r);
            continue;
        }
        // 矩形のバッジが隣の字と接すると、成分全体の凸包は塗りの形にならない。
        // 左右の辺が動かず、上下に塗りの縁がある区間だけを同じ基準で調べる。
        for strip in rows.chunk_by(|a, b| a.1 == b.1 && a.2 == b.2) {
            let (top, left, right) = strip[0];
            let width = (right - left) as usize;
            if width < 5 || strip.len() < 5 {
                continue;
            }
            let pixels = |y: u32| &gray.row(y as usize)[left as usize..right as usize];
            let full = |y: u32| pixels(y).iter().all(|&v| v >= cutoff);
            // 横画一本で囲む「画」「目」の一部を面にしない。上下とも二走査線分の塗りを要する。
            if !strip
                .iter()
                .take(2)
                .chain(strip.iter().rev().take(2))
                .all(|r| full(r.0))
            {
                continue;
            }
            let lit = strip
                .iter()
                .flat_map(|r| pixels(r.0))
                .filter(|&&v| v > threshold)
                .count();
            if lit as f64 >= STROKE_SOLIDITY * (width * strip.len()) as f64 && dark_inside(strip) {
                panels.push(Rect::new(left, top, width as u32, strip.len() as u32));
            }
        }
    }
    Ok(panels)
}

fn clear(plane: &mut Plane, rect: Rect, value: u8) {
    for y in rect.y as usize..rect.bottom() as usize {
        let start = y * plane.width + rect.x as usize;
        plane.data[start..start + rect.width as usize].fill(value);
    }
}

/// ページのインクを囲む枠の四辺。角まで途切れず塗られた辺だけを消し、字に接した画は残す。
/// 格子の上下の辺を除くと、列間の縦罫も独立した長方形になる。
fn outer_frame(bright: &Plane) -> Option<(Rect, [Rect; 4])> {
    let outer = ink_bounds(bright, bright.bounds());
    if u64::from(outer.height) * 2 < bright.height as u64
        || u64::from(outer.width) * 2 < bright.width as u64
    {
        return None;
    }
    let inner = frame_interior(bright, outer)?;
    let edges = [
        Rect::new(outer.x, outer.y, outer.width, inner.y - outer.y),
        Rect::new(
            outer.x,
            inner.bottom() as u32,
            outer.width,
            (outer.bottom() - inner.bottom()) as u32,
        ),
        Rect::new(outer.x, inner.y, inner.x - outer.x, inner.height),
        Rect::new(
            inner.right() as u32,
            inner.y,
            (outer.right() - inner.right()) as u32,
            inner.height,
        ),
    ];
    let solid = |r: &Rect| {
        (r.y as usize..r.bottom() as usize)
            .all(|y| !bright.row(y)[r.x as usize..r.right() as usize].contains(&255))
    };
    edges.iter().all(solid).then_some((inner, edges))
}

/// 閉じた外枠で一本に見える複数の縦列。枠内に端から端まで通る独立した縦罫は
/// 字の間隔に数えず、五段以上の字と複数の列が残るときに本文の範囲を返す。
pub(super) fn columns_in_frame(binary: &Plane) -> Option<Vec<Rect>> {
    let (inside, _) = outer_frame(binary)?;
    let xs = inside.x as usize..inside.right() as usize;
    let ys = inside.y as usize..inside.bottom() as usize;
    let mut counts = vec![0f64; binary.width];
    let mut rows = vec![0f64; binary.height];
    for (y, row) in ys.clone().zip(&mut rows[ys.clone()]) {
        for (&pixel, count) in binary.row(y)[xs.clone()]
            .iter()
            .zip(&mut counts[xs.clone()])
        {
            if pixel == 0 {
                *count += 1.0;
                *row += 1.0;
            }
        }
    }
    let bands: Vec<_> = runs(xs.clone(), 0, |x| counts[x] > 0.0).collect();
    for band in bands {
        if ys.len() >= 5 * band.len() && band.clone().all(|x| counts[x] == ys.len() as f64) {
            counts[band.clone()].fill(0.0);
            for row in &mut rows[ys.clone()] {
                *row -= band.len() as f64;
            }
        }
    }
    // 枠に接する字や、端まで届く図形を新しい列の境で切らない。
    if rows[ys.start] != 0.0
        || rows[ys.end - 1] != 0.0
        || counts[xs.start] != 0.0
        || counts[xs.end - 1] != 0.0
        || !has_spaced_columns(&rows, &counts, 5)
    {
        return None;
    }
    let result: Vec<_> = column_runs(binary.width, binary.height, |x| counts[x] as usize)
        .iter()
        .filter_map(|c| c.intersection(&inside))
        .collect();
    // 同じ大きさの塗った升が並ぶ図も、字の外形と同じ間隔になる。
    // 別々の二列で、字の大きさと、離れた画が二字分以上あることを確かめる。
    let mut text = result
        .iter()
        .filter(|&&rect| has_glyph_strokes(binary, rect));
    text.nth(1).is_some().then_some(result)
}

fn has_glyph_strokes(binary: &Plane, rect: Rect) -> bool {
    let xs = rect.x as usize..rect.right() as usize;
    let ys = rect.y as usize..rect.bottom() as usize;
    let pixels = ys
        .clone()
        .flat_map(|y| binary.row(y)[xs.clone()].iter().copied())
        .collect();
    let strip = Plane::from_vec(xs.len(), ys.len(), pixels);
    let ink = |y: usize| strip.row(y).contains(&0);
    let separate_strokes = |y: usize| {
        runs(0..strip.width, 0, |x| strip.at(x, y) == 0)
            .nth(1)
            .is_some()
    };
    is_glyph_column(&strip, Ink::Strokes, 0..strip.width, ink)
        && runs(0..strip.height, 0, ink)
            .filter(|band| band.clone().any(separate_strokes))
            .nth(1)
            .is_some()
}

pub(crate) fn recover(gray: &Plane, threshold: u8, ruby: bool, original: &mut Lines) -> Result<()> {
    if original.orientation.used == Orientation::Vertical || gray.height < 5 {
        return Ok(());
    }
    let h = gray.height;
    let w = gray.width;
    let ground = gray.at(0, 0);
    if ground > threshold
        || [gray.at(w - 1, 0), gray.at(0, h - 1), gray.at(w - 1, h - 1)]
            .iter()
            .any(|&v| v != ground)
        || !(0..w).any(|x| {
            [h / 4, h / 2, h - 1 - h / 4]
                .iter()
                .all(|&y| gray.at(x, y) > threshold)
        })
        || gray.data.iter().any(|&v| v < ground)
    {
        return Ok(());
    }
    let mut bright = gray.map(|v| if v > threshold { 0 } else { 255 });
    let mut rects = outer_frame(&bright).map_or_else(Vec::new, |(_, edges)| edges.to_vec());
    for &r in &rects {
        clear(&mut bright, r, 255);
    }
    let counts: Vec<f64> = column_counts(&bright, |v| v == 0)
        .into_iter()
        .map(|n| n as f64)
        .collect();
    for band in runs(0..w, 0, |x| counts[x] != 0.0) {
        if let Some(ys) = vertical_rule(&bright, band.clone(), 0..h, &counts)
            && ys.len() >= h.div_ceil(2)
        {
            rects.push(Rect::new(
                band.start as u32,
                ys.start as u32,
                band.len() as u32,
                ys.len() as u32,
            ));
        }
    }
    if rects.is_empty()
        || !ground_pixels(gray, threshold, 0..w, 0..h)
            .data
            .iter()
            .all(|&v| v == u8::MAX || v == ground)
    {
        return Ok(());
    }
    let mut clean = gray.clone();
    for &r in &rects {
        clear(&mut clean, r, ground);
    }
    let cutoff = ground.midpoint(threshold).max(ground.saturating_add(1));
    let panels = possible_labels(&clean, cutoff, threshold)?;
    let mut keep = Vec::new();
    for &r in &panels {
        // 面のラベルの独立した入力があるときに限る。本文と一つの横行にまとめられた画が
        // あれば、その行の画素を失わないよう、これまでの候補を使う。
        let mut contained = original
            .candidates
            .iter()
            .filter(|c| r.intersection(&c.rect).is_some());
        let Some(label) = contained.next() else {
            return Ok(());
        };
        if !r.contains(&label.rect) || label.normalized.is_none() || contained.next().is_some() {
            return Ok(());
        }
        keep.push(label.clone());
        clear(&mut clean, r, ground);
    }
    let (inversion, binary, binarization) = binarize_page(&mut clean);
    if !inversion.inverted || binarization.ink() != Ink::Strokes {
        return Ok(());
    }
    let cols: Vec<f64> = column_counts(&binary, |v| v == 0)
        .into_iter()
        .map(|n| n as f64)
        .collect();
    let rows: Vec<f64> = (0..h)
        .map(|y| binary.row(y).iter().filter(|&&v| v == 0).count() as f64)
        .collect();
    if !has_spaced_columns(&rows, &cols, 5) {
        return Ok(());
    }
    let mut found = detect_lines(&binary, &clean, Ink::Strokes, ruby)?;
    if found.orientation.used != Orientation::Vertical {
        return Ok(());
    }
    for c in &mut found.candidates {
        c.normalized = Some(panel_column_input(&clean, &binary, c.rect));
    }
    if !keep.is_empty() {
        found.orientation.used = Orientation::Mixed;
    }
    insert_labels(&mut found, keep);
    found.layout.ruled_columns = Some(RuledColumns {
        rules: rects,
        labels: found
            .candidates
            .iter()
            .filter(|c| c.direction == crate::Direction::Horizontal)
            .map(|c| c.rect)
            .collect(),
    });
    found.layout.lines = found.candidates.iter().map(|c| c.rect).collect();
    *original = found;
    Ok(())
}

/// 縦列と同じ位置のラベルはその列の後に上から並べる。列の外では右からの順を保つ。
fn insert_labels(found: &mut Lines, mut labels: Vec<super::Candidate>) {
    let column_x = |r: Rect| {
        let x = r.center().0;
        found
            .layout
            .lines
            .iter()
            .find(|c| f64::from(c.x) <= x && x < c.right() as f64)
            .map_or(x, |c| c.center().0)
    };
    labels.sort_by_key(|c| c.rect.y);
    for label in labels {
        let x = column_x(label.rect);
        let index = found.candidates.partition_point(|c| column_x(c.rect) >= x);
        found.candidates.insert(index, label);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::plane;

    #[test]
    fn labels_in_one_column_keep_top_to_bottom_order_and_their_own_ruby() {
        use super::super::Candidate;
        let gray = plane(60, 90, |_, _| 255);
        let mut found = detect_lines(&gray, &gray, Ink::Strokes, false).unwrap();
        let column = Rect::new(22, 0, 15, 90);
        found.layout.lines = vec![column];
        let mut v = Candidate::label(column, gray.clone());
        v.direction = crate::Direction::Vertical;
        found.candidates = vec![v];
        let mut top = Candidate::label(Rect::new(23, 15, 7, 9), gray.clone());
        top.ruby = vec![Rect::new(22, 12, 4, 3)];
        let bottom = Candidate::label(Rect::new(23, 51, 12, 8), gray);
        insert_labels(&mut found, vec![bottom.clone(), top.clone()]);
        assert_eq!(found.candidates[1..], [top, bottom]);
    }

    #[test]
    fn a_faint_background_inside_a_badge_is_distinct_from_an_antialiased_stroke() {
        let rect = Rect::new(4, 4, 6, 10);
        for badge in [false, true] {
            let gray = plane(16, 20, |x, y| {
                if !(4..10).contains(&x) || !(4..14).contains(&y) {
                    return 24;
                }
                let edge = (x - 4).min(9 - x).min(y - 4).min(13 - y);
                if edge == 0 {
                    236
                } else if edge == 1 || (badge && (y == 7 || y == 10)) {
                    96
                } else {
                    24
                }
            });
            assert_eq!(
                possible_labels(&gray, 72, 124).unwrap().contains(&rect),
                badge
            );
        }
    }

    #[test]
    fn dark_ink_inside_a_badge_touching_a_letter_is_kept() {
        let badge = Rect::new(12, 26, 16, 19);
        let gray = plane(48, 64, |x, y| {
            let preceding = (12..38).contains(&x) && (8..10).contains(&y)
                || (13..15).contains(&x) && (8..26).contains(&y);
            let face = (12..28).contains(&x) && (26..45).contains(&y);
            let digit = (20..22).contains(&x) && (28..43).contains(&y);
            if preceding || (face && !digit) {
                236
            } else {
                24
            }
        });
        assert!(possible_labels(&gray, 72, 124).unwrap().contains(&badge));
    }
}
