//! 背景の罫線などで射影が画面やカード列を一行にまとめた場合、その領域の
//! 色面・明暗のそろった面を探し、面内の文字の列と行を分ける。

mod neutral;
mod strokes;

use std::ops::Range;

use miwake_core::{Image, Rect, Result, SampleType};
use miwake_ops::color::{depth, premultiply};
use miwake_ops::components::{Connectivity, connected_components};
use miwake_ops::resize::{Filter, resize_exact};

use crate::Direction;
use crate::diagnostics::LineMethod;
use crate::layout::{Candidate, Lines};
use crate::plane::Plane;

pub(crate) fn refine(image: &Image, lines: &mut Lines) -> Result<()> {
    let merged = |c: &Candidate| {
        c.direction == Direction::Horizontal
            && c.rect.height >= 64
            && (c.rect.height >= image.height().div_ceil(3) || c.rect.width / c.rect.height >= 6)
            && c.rect.width >= image.width().div_ceil(2)
    };
    if !lines.candidates.iter().any(merged) {
        return Ok(());
    }
    let mut refined = Vec::new();
    let mut changed = false;
    for c in std::mem::take(&mut lines.candidates) {
        if merged(&c) {
            let labels = labels_in_band(image, c.rect)?;
            if !labels.is_empty() {
                refined.extend(labels);
                changed = true;
                continue;
            }
        }
        refined.push(c);
    }
    if changed {
        lines.layout.method = LineMethod::ColorPanels;
        lines.layout.lines = refined.iter().map(|c| c.rect).collect();
    }
    lines.candidates = refined;
    Ok(())
}

fn labels_in_band(image: &Image, band: Rect) -> Result<Vec<Candidate>> {
    let view = depth(&image.crop(band)?, SampleType::U8)?;
    let view = if view.layout().has_alpha() && !view.format().premultiplied {
        premultiply(&view)?
    } else {
        view
    };
    let [r, g, b] = view.layout().rgb_indices().unwrap_or([0; 3]);
    let alpha = view.layout().alpha_index();
    let mut color = Vec::with_capacity(band.area() as usize);
    let mut light = Vec::with_capacity(color.capacity());
    let mut dark = Vec::with_capacity(color.capacity());
    let mut neutral = Vec::with_capacity(color.capacity());
    let mut bins = [0usize; 9];
    for row in view.rows() {
        for p in row.chunks_exact(view.channels()) {
            let lo = p[r].min(p[g]).min(p[b]);
            let hi = p[r].max(p[g]).max(p[b]);
            let white = alpha.map_or(0, |a| 255 - p[a]);
            let luma = crate::gray::gray_q8(p[r], p[g], p[b]).saturating_add(white);
            let saturated = hi - lo >= 48;
            color.push(if saturated { 255 } else { 0 });
            light.push(lo.saturating_add(white));
            dark.push(255 - hi.saturating_add(white));
            let bin = if saturated {
                255
            } else {
                ((u16::from(luma) + 16) / 32) as u8
            };
            neutral.push(bin);
            if !saturated {
                bins[bin as usize] += 1;
            }
        }
    }
    let plane = |data| Plane::from_vec(band.width as usize, band.height as usize, data);
    let components = connected_components(&plane(color).to_image()?, Connectivity::Four)?;
    let light = plane(light);
    let dark = plane(dark);
    let mut groups = Vec::new();
    for component in components.components() {
        let panel = component.bounds;
        // Reject thin rules, icons, and loose clusters of colored illustrations.
        if panel.height < 12
            || panel.width / 2 < panel.height
            || component.pixels * 5 < panel.area() * 4
        {
            continue;
        }
        let mut labels = Vec::new();
        panel_labels(&light, panel, band, &mut labels)?;
        if !labels.is_empty() {
            groups.push(labels);
        }
    }
    neutral::collect(&neutral, bins, &light, &dark, band, &mut groups)?;
    if groups.is_empty() {
        strokes::collect(&light, band, &mut groups)?;
    }
    strokes::collect_flat_fields(&light, band, &mut groups)?;
    // The order of the intensity bins does not reflect the page reading order.
    // Order adjacent controls from left to right, keeping their stacked captions together.
    groups.sort_by_key(|group| group[0].rect.y);
    let mut remaining = groups.as_mut_slice();
    while let Some(first) = remaining.first() {
        let anchor = first[0].rect;
        let end =
            remaining.partition_point(|group| group[0].rect.y <= anchor.y + anchor.height / 2);
        let (row, tail) = remaining.split_at_mut(end);
        row.sort_by_key(|group| group[0].rect.x);
        remaining = tail;
    }
    Ok(groups.into_iter().flatten().collect())
}

/// Runs of occupied positions, joining gaps no wider than `gap`.
fn runs(range: Range<usize>, gap: usize, occupied: impl Fn(usize) -> bool) -> Vec<Range<usize>> {
    let mut runs: Vec<Range<usize>> = Vec::new();
    for p in range.filter(|&p| occupied(p)) {
        if let Some(last) = runs.last_mut()
            && p - last.end <= gap
        {
            last.end = p + 1;
        } else {
            runs.push(p..p + 1);
        }
    }
    runs
}

fn panel_labels(light: &Plane, panel: Rect, band: Rect, labels: &mut Vec<Candidate>) -> Result<()> {
    // Leave out borders and highlights at the corners.
    let inset = (panel.height / 5) as usize;
    let side = (panel.height / 8).max(2) as usize;
    let xs = panel.x as usize + side..panel.right() as usize - side;
    let ys = panel.y as usize + inset..panel.bottom() as usize - inset;
    let mut histogram = [0usize; 256];
    for y in ys.clone() {
        for &v in &light.row(y)[xs.clone()] {
            histogram[v as usize] += 1;
        }
    }
    let mut count = 0;
    let background = histogram
        .iter()
        .position(|n| {
            count += n;
            count >= (xs.len() * ys.len()).div_ceil(2)
        })
        .unwrap_or(255) as u8;
    let similar =
        &histogram[background.saturating_sub(24) as usize..=background.saturating_add(24) as usize];
    if background > 207 || similar.iter().sum::<usize>() * 3 < xs.len() * ys.len() * 2 {
        return Ok(());
    }
    let threshold = background + (255 - background) / 2;
    let ink = |x, y| light.at(x, y) > threshold;
    for block in runs(xs, ys.len() / 2, |x| ys.clone().any(|y| ink(x, y))) {
        for row in runs(ys.clone(), 0, |y| block.clone().any(|x| ink(x, y))) {
            if row.len() < 5 {
                continue;
            }
            let mut cols = block.clone().filter(|&x| row.clone().any(|y| ink(x, y)));
            let Some(first) = cols.next() else { continue };
            let end = cols.next_back().unwrap_or(first) + 1;
            if end - first < row.len() / 3 || end - first < 3 {
                continue;
            }
            // The gaps on either side should expose the panel background. Bright detail
            // inside an illustration can otherwise look like an isolated character.
            let surround = row
                .clone()
                .flat_map(|y| [first - 2, first - 1, end, end + 1].map(|x| light.at(x, y)))
                .filter(|v| v.abs_diff(background) <= 24)
                .count();
            if surround < row.len() * 2 {
                continue;
            }
            let rect = Rect::new(
                band.x + first as u32,
                band.y + row.start as u32,
                (end - first) as u32,
                row.len() as u32,
            );
            labels.push(Candidate {
                rect,
                direction: Direction::Horizontal,
                ruby: Vec::new(),
                normalized: Some(label_input(light, first..end, row, background)?),
            });
        }
    }
    Ok(())
}

/// Dark strokes on a naturally light background, with their original antialiasing.
/// One pixel around the thresholded box retains weak serifs and diagonal endpoints.
fn native_contrast_input(contrast: &Plane, xs: Range<usize>, ys: Range<usize>, bg: u8) -> Plane {
    let padx = ys.len().div_ceil(3);
    let pady = (ys.len() / 8).max(1);
    let xs = xs.start.saturating_sub(1)..(xs.end + 1).min(contrast.width);
    let ys = ys.start.saturating_sub(1)..(ys.end + 1).min(contrast.height);
    let width = xs.len() + 2 * padx;
    let height = ys.len() + 2 * pady;
    let mut pixels = vec![255 - bg; width * height];
    for (row, y) in pixels.chunks_exact_mut(width).skip(pady).zip(ys) {
        for (out, &v) in row[padx..].iter_mut().zip(&contrast.row(y)[xs.clone()]) {
            *out = 255 - v;
        }
    }
    Plane::from_vec(width, height, pixels)
}

fn label_input(light: &Plane, xs: Range<usize>, ys: Range<usize>, background: u8) -> Result<Plane> {
    // Preserve faint edge samples and give the recognizer a text margin of its own;
    // taking the margin from the page can include the next line of a stacked caption.
    let small = ys.len() <= 12;
    let margin = usize::from(small);
    let padx = ys.len().div_ceil(3);
    let width = xs.len() + 2 * padx;
    let rows = ys.start - margin..ys.end + margin;
    let height = rows.len() + 2 * margin;
    let mut pixels = vec![255; width * height];
    let peak = rows
        .clone()
        .flat_map(|y| &light.row(y)[xs.clone()])
        .copied()
        .max()
        .unwrap_or(255);
    for (out, y) in pixels.chunks_exact_mut(width).skip(margin).zip(rows) {
        for (out, &v) in out[padx..].iter_mut().zip(&light.row(y)[xs.clone()]) {
            *out = 255
                - (u16::from(v.saturating_sub(background)) * 255 / u16::from(peak - background))
                    as u8;
        }
    }
    let input = Plane::from_vec(width, height, pixels);
    if !small {
        return Ok(input);
    }
    // Cubic interpolation keeps small counters and diacritics distinct when enlarged.
    let enlarged = resize_exact(
        &input.to_image()?,
        width as u32 * 3,
        height as u32 * 3,
        Filter::Bicubic,
    )?;
    Ok(Plane::from_vec(
        enlarged.width() as usize,
        enlarged.height() as usize,
        enlarged.to_packed_vec(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Engine, Options, testutil::tiny_model};
    use miwake_core::Layout;

    fn screen(labels: bool) -> Image {
        Image::from_fn_u8(384, 160, Layout::Rgb, |x, y, c| {
            if x < 48 {
                return 35;
            }
            if !(88..310).contains(&x) || !(50..90).contains(&y) {
                return 240;
            }
            let caption = (105..140).contains(&x)
                && x % 5 != 4
                && ((61..69).contains(&y) || (71..79).contains(&y));
            let value = (246..270).contains(&x) && x % 6 < 4 && (63..78).contains(&y);
            if labels && (caption || value) {
                245
            } else {
                [26, 85, 143][c]
            }
        })
        .unwrap()
    }

    #[test]
    fn dense_projection_separates_stacked_labels_and_a_neighboring_value() {
        let engine = Engine::new(tiny_model()).unwrap();
        let image = screen(true);
        let opts = Options::default();
        let prep = engine.prepare(&image, &opts).unwrap();
        assert_eq!(prep.layout.method, LineMethod::ColorPanels);
        assert_eq!(
            prep.layout.lines,
            [
                Rect::new(105, 61, 34, 8),
                Rect::new(105, 71, 34, 8),
                Rect::new(246, 63, 22, 15),
            ]
        );
        let result = engine.recognize(&image, &opts).unwrap();
        for (i, line) in result.lines.iter().enumerate() {
            assert_eq!(*line, engine.trace_line(&prep, i, &opts).unwrap().line);
        }
    }

    #[test]
    fn reads_light_and_dark_controls_in_visual_order() {
        let image = Image::from_fn_u8(420, 160, Layout::Gray, |x, y, _| {
            if x < 28 {
                return 24;
            }
            let left = (58..198).contains(&x);
            let right = (220..360).contains(&x);
            if !((left || right) && (52..96).contains(&y)) {
                return 170;
            }
            let field = if left { 86..146 } else { 246..306 };
            let ink = field.contains(&x) && (65..82).contains(&y) && (x - field.start) % 10 < 6;
            match (left, ink) {
                (true, true) => 48,
                (true, false) => 240,
                (false, true) => 245,
                (false, false) => 35,
            }
        })
        .unwrap();
        let groups = labels_in_band(&image, image.bounds()).unwrap();
        assert_eq!(
            groups.iter().map(|c| c.rect).collect::<Vec<_>>(),
            [Rect::new(86, 65, 56, 17), Rect::new(246, 65, 56, 17)]
        );
    }

    #[test]
    fn empty_color_surface_does_not_replace_the_projected_line() {
        let engine = Engine::new(tiny_model()).unwrap();
        let prep = engine.prepare(&screen(false), &Options::default()).unwrap();
        assert_ne!(prep.layout.method, LineMethod::ColorPanels);
        assert_eq!(prep.lines.len(), 1);
    }
}
