//! Isolate bright strokes when a texture or gradient breaks up the control surface.

use super::{Candidate, Direction, Plane, label_input, native_contrast_input};
use miwake_core::{Rect, Result};
use miwake_ops::components::{Connectivity, Labels, connected_components};

const FIELD_INK: u8 = 144;

fn joined_strokes(light: &Plane, threshold: u8, gap: usize) -> Result<Labels> {
    // Join neighboring strokes horizontally. A clear scanline still separates stacked labels.
    let mut mask = light.map(|v| if v >= threshold { 255 } else { 0 });
    for row in mask.data.chunks_exact_mut(light.width) {
        let mut previous = None;
        for x in 0..row.len() {
            if row[x] != 0 {
                if let Some(start) = previous
                    && x - start <= gap
                {
                    row[start..x].fill(255);
                }
                previous = Some(x + 1);
            }
        }
    }
    connected_components(&mask.to_image()?, Connectivity::Eight)
}

pub(super) fn collect(light: &Plane, band: Rect, groups: &mut Vec<Vec<Candidate>>) -> Result<()> {
    let components = joined_strokes(light, 208, 9)?;
    for component in components.components() {
        let r = component.bounds;
        let (w, h) = (r.width as usize, r.height as usize);
        if h < 8
            || w < h * 2
            || r.x == 0
            || r.y == 0
            || r.right() >= u64::from(band.width)
            || r.bottom() >= u64::from(band.height)
        {
            continue;
        }
        let xs = r.x as usize..r.right() as usize;
        let ys = r.y as usize..r.bottom() as usize;
        let mut histogram = [0usize; 256];
        for y in ys.clone() {
            for &v in &light.row(y)[xs.clone()] {
                histogram[v as usize] += 1;
            }
        }
        let ink: usize = histogram[208..].iter().sum();
        if ink * 12 < w * h || ink * 2 > w * h {
            continue;
        }
        // Estimate the backing surface from the darker quarter of the line.
        // Antialiased strokes of a bold label can cover more than half its box.
        let mut count = 0;
        let bg = histogram
            .iter()
            .position(|&n| {
                count += n;
                count * 4 >= w * h
            })
            .unwrap() as u8;
        if bg > 144 {
            continue;
        }
        groups.push(vec![Candidate {
            rect: Rect::new(band.x + r.x, band.y + r.y, r.width, r.height),
            direction: Direction::Horizontal,
            ruby: Vec::new(),
            normalized: Some(native_contrast_input(light, xs, ys, bg)),
        }]);
    }
    Ok(())
}

/// A flat field can meet an adjoining surface of similar color, leaving no closed
/// background component. Use the background around the ink to recover its bounds.
pub(super) fn collect_flat_fields(
    light: &Plane,
    band: Rect,
    groups: &mut Vec<Vec<Candidate>>,
) -> Result<()> {
    let components = joined_strokes(light, FIELD_INK, 9)?;
    for component in components.components() {
        let r = component.bounds;
        let (x, y, w, h) = (
            r.x as usize,
            r.y as usize,
            r.width as usize,
            r.height as usize,
        );
        if h < 7
            || w < 3
            || w > 8 * h
            || w * 4 < h
            || x < 2
            || y < 2
            || x + w + 2 > light.width
            || y + h + 2 > light.height
        {
            continue;
        }
        let rect = Rect::new(band.x + r.x, band.y + r.y, r.width, r.height);
        let mut overlaps = groups.iter_mut().flatten().filter(|line| {
            rect.intersection(&line.rect)
                .is_some_and(|i| i.area() * 2 >= line.rect.area().min(rect.area()))
        });
        let existing = overlaps.next();
        if overlaps.next().is_some() {
            continue;
        }
        // Keep an existing complete line. Replace a truncated line only when the
        // new field encloses it and recovers at least a quarter of one dimension.
        if let Some(old) = &existing {
            let extends_line = w >= (old.rect.width as usize * 5).div_ceil(4)
                || h >= (old.rect.height as usize * 5).div_ceil(4);
            if !extends_line || !rect.contains(&old.rect) {
                continue;
            }
        }
        let Some(bg) = field_background(light, x, y, w, h) else {
            continue;
        };
        let candidate = Candidate {
            rect,
            direction: Direction::Horizontal,
            ruby: Vec::new(),
            normalized: Some(label_input(light, x..x + w, y..y + h, bg)?),
        };
        if let Some(old) = existing {
            *old = candidate;
        } else {
            groups.push(vec![candidate]);
        }
    }
    Ok(())
}

// Check the ring outside the strokes. One side can be next to a separator.
fn field_background(light: &Plane, x: usize, y: usize, w: usize, h: usize) -> Option<u8> {
    let mut border: Vec<u8> = (x..x + w)
        .flat_map(|xx| [light.at(xx, y - 2), light.at(xx, y + h + 1)])
        .chain((y..y + h).flat_map(|yy| [light.at(x - 2, yy), light.at(x + w + 1, yy)]))
        .collect();
    let middle = border.len() / 2;
    let bg = *border.select_nth_unstable(middle).1;
    if bg > 110 || border.iter().filter(|&&v| v.abs_diff(bg) <= 18).count() * 4 < border.len() * 3 {
        return None;
    }
    // Do not treat fragments of a word as separate fields when there is
    // more ink immediately beside them at the same baseline.
    let gap = (h / 2).clamp(3, 10);
    let neighbors = [
        x.saturating_sub(gap)..x,
        x + w..(x + w + gap).min(light.width),
    ];
    if neighbors.iter().any(|range| {
        (y..y + h)
            .filter(|&yy| light.row(yy)[range.clone()].iter().any(|&v| v >= FIELD_INK))
            .count()
            * 4
            > h
    }) {
        return None;
    }
    let ink = (y..y + h)
        .map(|yy| {
            light.row(yy)[x..x + w]
                .iter()
                .filter(|&&c| c >= FIELD_INK)
                .count()
        })
        .sum::<usize>();
    if ink * 12 < w * h || ink * 4 > w * h * 3 {
        return None;
    }
    Some(bg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{Seen, plane, projected, seen_groups};

    /// 暗い地 (20) の上の 41 × 10 の縦線の列 (240)。線の間の画素は、先頭から `low` 個が 30、残りが
    /// `rest`。
    fn striped(low: usize, rest: u8) -> Plane {
        let mut between = 0;
        let mut pixels = Vec::with_capacity(70 * 30);
        for y in 0..30 {
            for x in 0..70 {
                pixels.push(if !(12..53).contains(&x) || !(8..18).contains(&y) {
                    20
                } else if (x - 12) % 8 < 3 {
                    240
                } else {
                    between += 1;
                    if between <= low { 30 } else { rest }
                });
            }
        }
        Plane::from_vec(70, 30, pixels)
    }

    /// 暗い地 (32) の上の、幅 `w`・高さ 12 の縦線の列 (204)。右端の列も線。
    fn field(w: usize) -> Plane {
        plane(128, 64, |x, y| {
            let inside = (40..40 + w).contains(&x) && (20..32).contains(&y);
            if inside && ((x - 40) % 8 < 3 || x + 1 == 40 + w) {
                204
            } else {
                32
            }
        })
    }

    /// [`field`] の面 (帯の左上は `(10, 7)`) に平らな面の検出を通した後のグループ。`known` は先に
    /// 見つかっていた行 (1 行が 1 グループ)。
    fn read_field(w: usize, known: &[Rect]) -> Vec<Vec<Seen>> {
        let mut groups = known.iter().map(|&rect| vec![projected(rect)]).collect();
        collect_flat_fields(&field(w), Rect::new(10, 7, 128, 64), &mut groups).unwrap();
        seen_groups(&groups)
    }

    /// 入力面を持たない行の [`Seen`]。
    fn line(x: u32, y: u32, w: u32, h: u32) -> Seen {
        ((x, y, w, h), (0, 0, 0))
    }

    /// 幅 30 の [`field`] のラベル。
    const FIELD: Seen = ((50, 27, 30, 12), (114, 48, 0x8d5d_ab13_8738_fea5));

    #[test]
    fn the_surface_behind_strokes_is_the_lower_quartile_of_their_box() {
        let read = |low, rest| {
            let mut groups = Vec::new();
            collect(&striped(low, rest), Rect::new(5, 6, 70, 30), &mut groups).unwrap();
            seen_groups(&groups)
        };
        // 枠は 410 画素。小さい方から 103 番目 (410 / 4 の切り上げ) が面の明るさ。103 番目が 30 なら
        // 行にし、線の間の明るい画素 (150) なら面が明るすぎるので捨てる
        assert_eq!(
            read(103, 150),
            [vec![((17, 14, 41, 10), (51, 14, 0x8e8d_4bfc_519b_20c7))]]
        );
        assert!(read(102, 150).is_empty());
        // 面は 144 まで
        assert_eq!(
            read(102, 144),
            [vec![((17, 14, 41, 10), (51, 14, 0xf7b8_f785_603f_90df))]]
        );
        assert!(read(102, 145).is_empty());
    }

    #[test]
    fn a_field_that_half_overlaps_known_lines_is_not_added() {
        assert_eq!(read_field(30, &[]), [vec![FIELD]]);
        // 同じ大きさの行と、幅 30 のうち 15 列 (ちょうど半分) が重なれば足さず、14 列なら足す
        assert_eq!(
            read_field(30, &[Rect::new(65, 27, 30, 12)]),
            [vec![line(65, 27, 30, 12)]]
        );
        assert_eq!(
            read_field(30, &[Rect::new(66, 27, 30, 12)]),
            [vec![line(66, 27, 30, 12)], vec![FIELD]]
        );
        // 半分は、小さい方 (4 × 4) の面積で測る
        assert_eq!(
            read_field(30, &[Rect::new(78, 35, 4, 4)]),
            [vec![line(78, 35, 4, 4)]]
        );
        assert_eq!(
            read_field(30, &[Rect::new(79, 35, 4, 4)]),
            [vec![line(79, 35, 4, 4)], vec![FIELD]]
        );
        // 2 つの行と重なる面は、どちらも置き換えない
        let two = [Rect::new(50, 27, 10, 12), Rect::new(70, 27, 10, 12)];
        assert_eq!(
            read_field(30, &two),
            [vec![line(50, 27, 10, 12)], vec![line(70, 27, 10, 12)]]
        );
    }

    #[test]
    fn a_field_replaces_one_enclosed_line_when_it_is_a_quarter_larger() {
        let other = Rect::new(0, 0, 3, 3);
        let replaced = [vec![FIELD], vec![line(0, 0, 3, 3)]];
        // 幅 25 の行は、幅が 32 (25 × 5 / 4 の切り上げ) 以上の面で、元の位置のまま置き換える
        let old = Rect::new(52, 27, 25, 12);
        let kept = [vec![line(52, 27, 25, 12)], vec![line(0, 0, 3, 3)]];
        assert_eq!(read_field(30, &[old, other]), kept);
        assert_eq!(read_field(31, &[old, other]), kept);
        assert_eq!(
            read_field(32, &[old, other]),
            [
                vec![((50, 27, 32, 12), (120, 48, 0x558d_572f_51ed_1b15))],
                vec![line(0, 0, 3, 3)]
            ]
        );
        // 幅 24 の行は、幅 30 (24 × 5 / 4) でちょうど届く
        assert_eq!(
            read_field(30, &[Rect::new(52, 27, 24, 12), other]),
            replaced
        );
        // 高さ 9 の行は高さ 12 (9 × 5 / 4 の切り上げ) で届き、高さ 10 の行は届かない
        assert_eq!(read_field(30, &[Rect::new(51, 28, 29, 9), other]), replaced);
        assert_eq!(
            read_field(30, &[Rect::new(51, 28, 29, 10), other]),
            [vec![line(51, 28, 29, 10)], vec![line(0, 0, 3, 3)]]
        );
        // 面からはみ出す行は置き換えない
        assert_eq!(
            read_field(30, &[Rect::new(49, 27, 20, 12), other]),
            [vec![line(49, 27, 20, 12)], vec![line(0, 0, 3, 3)]]
        );
    }

    #[test]
    fn a_single_glyph_and_a_clipped_row_are_kept_once() {
        let (w, h) = (128, 64);
        let mut pixels = vec![32; w * h];
        for y in 12..24 {
            pixels[y * w + 17..y * w + 19].fill(204);
            if y < 16 {
                pixels[y * w + 15..y * w + 17].fill(204);
            }
        }
        for y in 36..48 {
            for x in 61..91 {
                if (x - 61) % 9 < 3 || y == 36 {
                    pixels[y * w + x] = 204;
                }
            }
        }
        let band = Rect::new(10, 7, w as u32, h as u32);
        let clipped = Candidate {
            rect: Rect::new(75, 46, 25, 9),
            direction: Direction::Horizontal,
            ruby: Vec::new(),
            normalized: None,
        };
        let mut groups = vec![vec![clipped]];
        let plane = Plane::from_vec(w, h, pixels);
        collect_flat_fields(&plane, band, &mut groups).unwrap();
        collect_flat_fields(&plane, band, &mut groups).unwrap();
        let boxes: Vec<_> = groups.iter().flatten().map(|c| c.rect).collect();
        assert_eq!(boxes, [Rect::new(71, 43, 30, 12), Rect::new(25, 19, 4, 12)]);
    }

    #[test]
    fn textured_surface_retains_two_distinct_rows_and_discards_a_solid_highlight() {
        let (w, h) = (160, 84);
        let mut pixels = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let stroke = (25..80).contains(&x)
                    && (x - 25) % 10 < 4
                    && ((15..31).contains(&y) || (36..48).contains(&y));
                let highlight = (99..141).contains(&x) && (29..39).contains(&y);
                pixels.push(if stroke || highlight {
                    240
                } else {
                    ((x + 3 * y) % 96) as u8
                });
            }
        }
        let mut groups = Vec::new();
        collect(
            &Plane::from_vec(w, h, pixels),
            Rect::new(2, 5, w as u32, h as u32),
            &mut groups,
        )
        .unwrap();
        assert_eq!(
            groups.iter().flatten().map(|c| c.rect).collect::<Vec<_>>(),
            [Rect::new(27, 20, 54, 16), Rect::new(27, 41, 54, 12)]
        );
    }
}
