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
