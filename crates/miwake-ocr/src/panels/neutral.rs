//! Text on light or dark, weakly colored surfaces in a merged projection band.

use super::{Candidate, Direction, Plane, label_input, native_contrast_input, runs};
use miwake_core::{Rect, Result};
use miwake_ops::components::{Connectivity, Labels, connected_components};
use std::ops::Range;

/// Quantized luminance keeps separate controls distinct even if adjacent backgrounds
/// have similar chroma. Inspect only bins large enough to contain a control.
pub(super) fn collect(
    neutral: &[u8],
    bins: [usize; 9],
    light: &Plane,
    dark: &Plane,
    band: Rect,
    groups: &mut Vec<Vec<Candidate>>,
) -> Result<()> {
    for (bin, count) in bins.into_iter().enumerate() {
        if count < 128 {
            continue;
        }
        let mask = Plane::from_vec(
            light.width,
            light.height,
            neutral
                .iter()
                .map(|&b| if usize::from(b) == bin { 255 } else { 0 })
                .collect(),
        );
        let surfaces = connected_components(&mask.to_image()?, Connectivity::Four)?;
        let contrast = if bin < 4 { light } else { dark };
        for (index, component) in surfaces.components().iter().enumerate() {
            let panel = component.bounds;
            if panel.height < 14
                || panel.width < 24
                || panel.width < panel.height
                || component.pixels * 3 < panel.area() * 2
            {
                continue;
            }
            let mut labels = Vec::new();
            neutral_labels(
                contrast,
                &surfaces,
                index as u32 + 1,
                panel,
                band,
                &mut labels,
            )?;
            labels.retain(|label| {
                !groups.iter().flatten().any(|known| {
                    known
                        .rect
                        .intersection(&label.rect)
                        .is_some_and(|i| i.area() * 2 >= label.rect.area().min(known.rect.area()))
                })
            });
            if !labels.is_empty() {
                groups.push(labels);
            }
        }
    }
    Ok(())
}

/// Find rows of contrasting ink surrounded by the same connected background. Buttons
/// and dialogs may contain several rows and independent counters separated by icons.
fn neutral_labels(
    contrast: &Plane,
    surfaces: &Labels,
    id: u32,
    panel: Rect,
    band: Rect,
    labels: &mut Vec<Candidate>,
) -> Result<()> {
    let left = panel.x as usize;
    let top = panel.y as usize;
    let width = panel.width as usize;
    let height = panel.height as usize;
    let (ink, bg) = foreground(contrast, surfaces, id, panel);
    for block in runs(1..width - 1, (height / 2).clamp(12, 32), |x| {
        (1..height - 1).any(|y| ink[y * width + x])
    }) {
        for row in runs(1..height - 1, 0, |y| {
            ink[y * width + block.start..y * width + block.end].contains(&true)
        }) {
            if row.len() < 5 {
                continue;
            }
            for group in runs(block.clone(), row.len().clamp(8, 24), |x| {
                row.clone().any(|y| ink[y * width + x])
            }) {
                for (columns, local_rows) in split_stacked(&ink, width, group, row.clone()) {
                    let Some((columns, rows)) = trim_ink(&ink, width, columns, local_rows) else {
                        continue;
                    };
                    // Require a strong stroke as well as faint ink. Otherwise a
                    // neighboring solid surface can look like one large glyph.
                    let strong = bg + (255 - bg) / 2;
                    if !rows.clone().any(|y| {
                        contrast.row(top + y)[left + columns.start..left + columns.end]
                            .iter()
                            .any(|&v| v > strong)
                    }) || !has_side_margins(surfaces, id, panel, &columns, &rows)
                    {
                        continue;
                    }
                    let first = rows.start;
                    let bottom = rows.end;
                    let h = rows.len();
                    let rect = Rect::new(
                        band.x + panel.x + columns.start as u32,
                        band.y + panel.y + first as u32,
                        columns.len() as u32,
                        h as u32,
                    );
                    let xs = left + columns.start..left + columns.end;
                    let ys = top + first..top + bottom;
                    let input = if h >= 14 && bg <= 48 && xs.len() >= h * 6 {
                        native_contrast_input(contrast, xs, ys, bg)
                    } else {
                        label_input(contrast, xs, ys, bg)?
                    };
                    labels.push(Candidate {
                        rect,
                        direction: Direction::Horizontal,
                        ruby: Vec::new(),
                        normalized: Some(input),
                    });
                }
            }
        }
    }
    Ok(())
}

/// A two-line unit next to a large value shares its baseline band, but has a
/// horizontal gutter of its own. Keep the uninterrupted digits in one field.
fn split_stacked(
    ink: &[bool],
    stride: usize,
    group: Range<usize>,
    row: Range<usize>,
) -> Vec<(Range<usize>, Range<usize>)> {
    let mut out = Vec::new();
    let mut rest = group.start;
    for part in runs(group.clone(), (row.len() / 4).max(3), |x| {
        row.clone().any(|y| ink[y * stride + x])
    }) {
        if part.len() < row.len() || part == group {
            continue;
        }
        let stack = runs(row.clone(), 0, |y| {
            ink[y * stride + part.start..y * stride + part.end].contains(&true)
        });
        if stack.len() < 2
            || !stack
                .iter()
                .all(|r| r.len() >= 4 && r.len() * 3 <= row.len() * 2)
        {
            continue;
        }
        if rest < part.start {
            out.push((rest..part.start, row.clone()));
        }
        out.extend(stack.into_iter().map(|r| (part.clone(), r)));
        rest = part.end;
    }
    if rest < group.end {
        out.push((rest..group.end, row));
    }
    out
}

fn foreground(contrast: &Plane, surfaces: &Labels, id: u32, panel: Rect) -> (Vec<bool>, u8) {
    let left = panel.x as usize;
    let top = panel.y as usize;
    let width = panel.width as usize;
    let height = panel.height as usize;
    let mut hist = [0usize; 256];
    let mut rows = vec![width..0; height];
    let mut cols = vec![height..0; width];
    for (y, row) in rows.iter_mut().enumerate() {
        for (x, (&c, &s)) in contrast.row(top + y)[left..left + width]
            .iter()
            .zip(&surfaces.row((top + y) as u32)[left..left + width])
            .enumerate()
        {
            if s == id {
                hist[c as usize] += 1;
                row.start = row.start.min(x);
                row.end = x + 1;
                cols[x].start = cols[x].start.min(y);
                cols[x].end = y + 1;
            }
        }
    }
    let bg = hist.iter().enumerate().max_by_key(|&(_, n)| n).unwrap().0 as u8;
    // Antialiasing can leave an entire punctuation mark lighter than the body
    // of a glyph. Include the outer strokes when finding the line bounds.
    let threshold = bg + (255 - bg) / 3;
    let mut ink = vec![false; width * height];
    for y in 1..height - 1 {
        for x in rows[y].clone() {
            ink[y * width + x] = cols[x].contains(&y) && contrast.at(left + x, top + y) > threshold;
        }
    }
    (ink, bg)
}

fn trim_ink(
    ink: &[bool],
    width: usize,
    columns: Range<usize>,
    local_rows: Range<usize>,
) -> Option<(Range<usize>, Range<usize>)> {
    let mut ys = local_rows
        .filter(|&y| ink[y * width + columns.start..y * width + columns.end].contains(&true));
    let first = ys.next()?;
    let bottom = ys.next_back().unwrap_or(first) + 1;
    let h = bottom - first;
    let mut occupied = columns.filter(|&x| (first..bottom).any(|y| ink[y * width + x]));
    let x0 = occupied.next()?;
    let columns = x0..occupied.next_back().unwrap_or(x0) + 1;
    if h < 5 || columns.len() < 3 || columns.len() < h / 3 {
        return None;
    }
    Some((columns, first..bottom))
}

fn has_side_margins(
    surfaces: &Labels,
    id: u32,
    panel: Rect,
    columns: &Range<usize>,
    rows: &Range<usize>,
) -> bool {
    let (left, top, width) = (panel.x as usize, panel.y as usize, panel.width as usize);
    let side_background = rows
        .clone()
        .filter(|&y| {
            let scan = surfaces.row((top + y) as u32);
            scan[left + columns.start.saturating_sub(4)..left + columns.start].contains(&id)
                && scan[left + columns.end..left + (columns.end + 4).min(width)].contains(&id)
        })
        .count();
    side_background * 2 >= rows.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{STACKED_UNIT_LABELS, Seen, plane, projected, seen_groups, stacked_unit};

    /// 帯の面 (`w` × `h`、画素は `gray(x, y)`) を、無彩色の面の検出だけに通す。`origin` は帯の
    /// 左上のページ座標、`known` はほかの検出が先に見つけたグループ。
    fn detect(
        (w, h): (usize, usize),
        origin: (u32, u32),
        known: Vec<Vec<Candidate>>,
        gray: impl Fn(usize, usize) -> u8,
    ) -> Vec<Vec<Candidate>> {
        let light = plane(w, h, gray);
        let dark = light.map(|v| 255 - v);
        let neutral: Vec<u8> = light
            .data
            .iter()
            .map(|&v| ((u16::from(v) + 16) / 32) as u8)
            .collect();
        let mut bins = [0usize; 9];
        for &bin in &neutral {
            bins[bin as usize] += 1;
        }
        let band = Rect::new(origin.0, origin.1, w as u32, h as u32);
        let mut groups = known;
        collect(&neutral, bins, &light, &dark, band, &mut groups).unwrap();
        groups
    }

    /// 暗い面 (40) の上の、幅 28・高さ 10 の縦線の列 (値は `ink(x)`)。`other(x, y)` が `Some` の
    /// 画素は、線でなければその値。
    fn bars(
        ink: impl Fn(usize) -> u8,
        other: impl Fn(usize, usize) -> Option<u8>,
    ) -> impl Fn(usize, usize) -> u8 {
        move |x, y| {
            if (30..60).contains(&x) && (15..25).contains(&y) && (x - 30) % 6 < 4 {
                ink(x)
            } else {
                other(x, y).unwrap_or(40)
            }
        }
    }

    /// [`bars`] の面 (90 × 40、帯の左上は `(3, 5)`) から取り出すラベル。
    fn read_bars(
        ink: impl Fn(usize) -> u8,
        other: impl Fn(usize, usize) -> Option<u8>,
        known: Vec<Vec<Candidate>>,
    ) -> Vec<Vec<Seen>> {
        seen_groups(&detect((90, 40), (3, 5), known, bars(ink, other)))
    }

    /// [`bars`] の線がすべて同じ値のときのラベル。高さが 12 以下なので、上下に 1 行の余白を足して
    /// 3 倍に拡大した入力面になる。
    const BARS: Seen = ((33, 20, 28, 10), (108, 42, 0x476e_e801_1697_ab45));

    /// 暗い面 (`bg`) の上の、高さ `h`・幅 `w` の縦線の列。線の左右の端の列は中より暗く、枠の
    /// すぐ外には 1 画素の薄い縁がある。
    fn soft_bars(h: usize, bg: u8, w: usize) -> impl Fn(usize, usize) -> u8 {
        move |x, y| {
            let (left, top) = (20, 13);
            let rows = top..top + h;
            let line = (left..left + w).contains(&x) && (x - left) % 8 < 4;
            if line && rows.contains(&y) {
                if matches!((x - left) % 8, 0 | 3) {
                    170
                } else {
                    230
                }
            } else if (line && (y + 1 == top || y == top + h))
                || (rows.contains(&y) && (x + 1 == left || x == left + w))
            {
                90
            } else {
                bg
            }
        }
    }

    /// [`soft_bars`] の面 (帯の左上は `(7, 2)`) から取り出すラベル。
    fn read_soft_bars(h: usize, bg: u8, w: usize) -> Vec<Vec<Candidate>> {
        detect((w + 40, h + 26), (7, 2), Vec::new(), soft_bars(h, bg, w))
    }

    /// 線の左の 4 列を、面と同じ明るさで面とはつながっていない島にする。島は `rows` 行で、
    /// まわりを 1 画素の別の明るさ (100) が囲む。
    fn island(rows: usize) -> impl Fn(usize, usize) -> Option<u8> {
        move |x, y| {
            let ring = (25..30).contains(&x) && (14..16 + rows).contains(&y);
            let inside = (26..29).contains(&x) && (15..15 + rows).contains(&y);
            (ring && !inside).then_some(100)
        }
    }

    #[test]
    fn a_stacked_unit_is_split_beside_digits_that_span_both_rows() {
        let groups = detect((160, 48), (12, 9), Vec::new(), stacked_unit);
        assert_eq!(seen_groups(&groups), [STACKED_UNIT_LABELS.to_vec()]);
    }

    #[test]
    fn a_label_needs_the_surface_on_both_sides_of_half_its_rows() {
        let none = |_: usize, _: usize| None::<u8>;
        assert_eq!(read_bars(|_| 230, none, Vec::new()), [vec![BARS]]);
        for side in [26..30, 58..62] {
            // 線のすぐ横の 4 列が面でない行が 5 行 (10 行のちょうど半分) なら残し、6 行なら捨てる
            let blocked = |rows: usize| {
                let other = |x: usize, y: usize| {
                    (side.contains(&x) && (15..15 + rows).contains(&y)).then_some(100)
                };
                read_bars(|_| 230, other, Vec::new())
            };
            assert_eq!(blocked(5), [vec![BARS]], "{side:?}");
            assert!(blocked(6).is_empty(), "{side:?}");
            // 片側にしか面が無い
            assert!(blocked(10).is_empty(), "{side:?}");
        }
        // 4 列のうち 1 列でも面が見えれば、その行は数える
        for side in [27..30, 58..61] {
            let other =
                |x: usize, y: usize| (side.contains(&x) && (15..25).contains(&y)).then_some(100);
            assert_eq!(read_bars(|_| 230, other, Vec::new()), [vec![BARS]]);
        }
        // 同じ明るさでも、面とつながっていない島は面に数えない (島の行と、島を囲む下の 1 行)
        assert_eq!(read_bars(|_| 230, island(4), Vec::new()), [vec![BARS]]);
        assert!(read_bars(|_| 230, island(5), Vec::new()).is_empty());
    }

    #[test]
    fn a_label_needs_a_stroke_stronger_than_its_faint_ink() {
        let none = |_: usize, _: usize| None::<u8>;
        // 面 (40) から白までの半分 (147) より明るい画素が要る
        assert_eq!(read_bars(|_| 148, none, Vec::new()), [vec![BARS]]);
        assert!(read_bars(|_| 147, none, Vec::new()).is_empty());
        // インクは、面から白までの 1/3 (111) より明るい画素。最後の線が 112 なら行に入り、111 なら
        // 入らない
        let last = |value: u8| move |x: usize| if x >= 54 { value } else { 230 };
        assert_eq!(
            read_bars(last(112), none, Vec::new()),
            [vec![((33, 20, 28, 10), (108, 42, 0x3817_6e0f_2c94_91dd))]]
        );
        assert_eq!(
            read_bars(last(111), none, Vec::new()),
            [vec![((33, 20, 22, 10), (90, 42, 0x12c2_54fa_326a_dd99))]]
        );
    }

    #[test]
    fn a_label_that_half_overlaps_a_known_line_is_dropped() {
        let none = |_: usize, _: usize| None::<u8>;
        let read = |known: Rect| read_bars(|_| 230, none, vec![vec![projected(known)]]);
        let kept = |known: (u32, u32, u32, u32)| vec![vec![(known, (0, 0, 0))], vec![BARS]];
        let dropped = |known: (u32, u32, u32, u32)| vec![vec![(known, (0, 0, 0))]];
        // 同じ大きさの行と、幅 28 のうち 14 列 (ちょうど半分) が重なれば捨て、13 列なら残す
        assert_eq!(read(Rect::new(47, 20, 28, 10)), dropped((47, 20, 28, 10)));
        assert_eq!(read(Rect::new(48, 20, 28, 10)), kept((48, 20, 28, 10)));
        // 半分は、小さい方 (4 × 4) の面積で測る
        assert_eq!(read(Rect::new(59, 26, 4, 4)), dropped((59, 26, 4, 4)));
        assert_eq!(read(Rect::new(60, 26, 4, 4)), kept((60, 26, 4, 4)));
    }

    #[test]
    fn long_lines_on_a_dark_surface_keep_their_own_contrast() {
        let read = |h, bg, w| seen_groups(&read_soft_bars(h, bg, w));
        // 高さ 14 以上、面が 48 以下、幅が高さの 6 倍以上なら、面との差をそのまま反転した入力面。
        // 行の外の 1 画素と、左右に高さの 1/3、上下に 1 画素の面の色が付く
        let native = read_soft_bars(14, 48, 84);
        assert_eq!(
            seen_groups(&native),
            [vec![((27, 15, 84, 14), (96, 18, 0xd9a4_7b84_43f1_6f05))]]
        );
        let input = native[0][0].normalized.as_ref().unwrap();
        assert_eq!(input.row(0)[..12], [207; 12]);
        assert_eq!(
            input.row(1)[..12],
            [207, 207, 207, 207, 207, 207, 165, 165, 165, 165, 207, 207]
        );
        assert_eq!(
            input.row(2)[..12],
            [207, 207, 207, 207, 207, 165, 85, 25, 25, 85, 207, 207]
        );
        // 条件を 1 つずつ外すと、インクの最大を黒、面を白に伸ばした入力面になる
        let stretched = read_soft_bars(13, 48, 84);
        assert_eq!(
            seen_groups(&stretched),
            [vec![((27, 15, 84, 13), (94, 13, 0x19bc_352d_f657_447d))]]
        );
        let input = stretched[0][0].normalized.as_ref().unwrap();
        assert_eq!(
            input.row(0)[..12],
            [255, 255, 255, 255, 255, 85, 0, 0, 85, 255, 255, 255]
        );
        assert_eq!(
            read(14, 49, 84),
            [vec![((27, 15, 84, 14), (94, 14, 0x72ae_181a_17eb_3b15))]]
        );
        assert_eq!(
            read(14, 48, 83),
            [vec![((27, 15, 83, 14), (93, 14, 0x9ad7_d5dd_8473_830f))]]
        );
        // 高さ 12 以下は、上下に 1 行の余白を足して 3 倍に拡大する。13 は拡大しない
        assert_eq!(
            read(12, 48, 84),
            [vec![((27, 15, 84, 12), (276, 48, 0x92a0_414d_bbd0_ca7d))]]
        );
    }
}
