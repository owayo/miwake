//! Isolate bright strokes when a texture or gradient breaks up the control surface.

use super::{Candidate, Direction, Plane, native_contrast_input};
use miwake_core::{Rect, Result};
use miwake_ops::components::{Connectivity, connected_components};

pub(super) fn collect(light: &Plane, band: Rect, groups: &mut Vec<Vec<Candidate>>) -> Result<()> {
    // Join neighboring strokes horizontally. A clear scanline still separates stacked labels.
    let mut mask = light.map(|v| if v >= 208 { 255 } else { 0 });
    for row in mask.data.chunks_exact_mut(light.width) {
        let mut previous = None;
        for x in 0..row.len() {
            if row[x] != 0 {
                if let Some(start) = previous
                    && x - start <= 9
                {
                    row[start..x].fill(255);
                }
                previous = Some(x + 1);
            }
        }
    }
    let components = connected_components(&mask.to_image()?, Connectivity::Eight)?;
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

#[cfg(test)]
mod tests {
    use super::*;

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
