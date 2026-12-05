//! Exact horizontal correlation for byte images with runs of equal pixels.
//!
//! If P(x) = Σ I(x+j)T(j), with T zero outside its row, then
//! P(x)-2P(x-1)+P(x-2) = Σ (I(x+j-1)-I(x+j-2))(T(j-1)-T(j)).
//! Only pairs of nonzero differences contribute. Add the contributions from all
//! template rows before integrating twice. Two ordinary dot products anchor each tile row.

use miwake_core::{Image, Result, SampleType};

use crate::prep::Prepared;
use crate::stop::Stop;

struct Edge {
    x: usize,
    delta: [i32; 3],
}

pub(crate) struct TemplateEdges {
    width: usize,
    rows: Vec<Vec<Edge>>,
}

fn color(pixel: &[u8], channels: usize) -> [i32; 3] {
    if channels == 1 {
        [i32::from(pixel[0]), 0, 0]
    } else {
        [
            i32::from(pixel[0]),
            i32::from(pixel[1]),
            i32::from(pixel[2]),
        ]
    }
}

fn difference(a: [i32; 3], b: [i32; 3]) -> [i32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

impl TemplateEdges {
    pub(crate) fn new(prep: &Prepared, stop: Stop<'_>) -> Result<Option<Self>> {
        // Bound halo work and scratch per tile. Wrapping sums recover the exact
        // unsigned dot product provided its final value fits in u32.
        if prep.sample != SampleType::U8
            || prep.masked
            || !(8..=256).contains(&prep.w)
            || prep.h > 256
            || prep.w * prep.h < 256
            || prep.q_max() > u128::from(u32::MAX)
        {
            return Ok(None);
        }
        let budget = prep.w * prep.h / 3;
        let mut rows = Vec::with_capacity(prep.h);
        let mut total = 0;
        for row in prep.t8.chunks_exact(prep.row_len()) {
            stop.check()?;
            let mut prev = [0; 3];
            let mut edges = Vec::new();
            for (j, pixel) in row.chunks_exact(prep.cpp).enumerate() {
                let value = color(pixel, prep.c());
                if prev != value {
                    edges.push(Edge {
                        x: prep.w - j,
                        delta: difference(prev, value),
                    });
                }
                prev = value;
            }
            if prev != [0; 3] {
                edges.push(Edge { x: 0, delta: prev });
            }
            total += edges.len();
            if total > budget {
                return Ok(None);
            }
            rows.push(edges);
        }
        Ok(Some(Self {
            width: prep.w,
            rows,
        }))
    }
}

pub(crate) struct TileEdges<'a> {
    template: &'a TemplateEdges,
    image_rows: Vec<Vec<Edge>>,
    second: Vec<u32>,
}

impl<'a> TileEdges<'a> {
    pub(crate) fn new(
        template: &'a TemplateEdges,
        img: &Image,
        xs: usize,
        ys: usize,
        tw: usize,
        th: usize,
        stop: Stop<'_>,
    ) -> Result<Option<Self>> {
        if tw < 16 {
            return Ok(None);
        }
        let width = tw + template.width - 1;
        let height = th + template.rows.len() - 1;
        let cpp = img.channels();
        let channels = img.layout().color_channels();
        let mut image_rows = Vec::with_capacity(height);
        let mut total = 0;
        for y in ys..ys + height {
            stop.check()?;
            let row = &img.row(y as u32)[xs * cpp..(xs + width) * cpp];
            let mut prev = color(row, channels);
            let mut edges = Vec::new();
            for (x, pixel) in row.chunks_exact(cpp).enumerate().skip(1) {
                let value = color(pixel, channels);
                if value != prev {
                    edges.push(Edge {
                        x,
                        delta: difference(value, prev),
                    });
                }
                prev = value;
            }
            total += edges.len();
            if total > width * height / 4 {
                return Ok(None);
            }
            image_rows.push(edges);
        }
        Ok(Some(Self {
            template,
            image_rows,
            second: vec![0; width + template.width],
        }))
    }

    pub(crate) fn dots(&mut self, yy: usize, tw: usize, first: u32, next: u32) -> &[u32] {
        self.second.fill(0);
        let w = self.template.width;
        for (trow, irow) in self.template.rows.iter().zip(&self.image_rows[yy..]) {
            for source in irow {
                let dest = &mut self.second[source.x..=source.x + w];
                let a = source.delta;
                for tap in trow {
                    let b = tap.delta;
                    let change = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
                    dest[tap.x] = dest[tap.x].wrapping_add(change as u32);
                }
            }
        }
        let dots = &mut self.second[w - 1..w - 1 + tw];
        dots[0] = first;
        dots[1] = next;
        let mut slope = next.wrapping_sub(first);
        let mut value = next;
        for dot in &mut dots[2..] {
            slope = slope.wrapping_add(*dot);
            value = value.wrapping_add(slope);
            *dot = value;
        }
        dots
    }
}
