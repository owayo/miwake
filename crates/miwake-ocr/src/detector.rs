//! DB の確率を元の画像上の行に戻す。認識用の画素は元の解像度のまま使う。

mod order;

use std::path::Path;

use miwake_core::{Error, Image, Layout, Rect, Result, SampleType};
use miwake_nn::{Model, RunOptions, Symbol, Tensor};
use miwake_ops::color::{depth, premultiply, to_layout};
use miwake_ops::components::{Connectivity, connected_components};

use crate::diagnostics::{DetectionInfo, LayoutInfo, LineMethod, Orientation, RubySplit};
use crate::layout::{Candidate, Lines, detect_orientation, ruby};
use crate::plane::Plane;
use crate::{Direction, Options};

pub(crate) struct Detector {
    model: Model,
    scale: f64,
}

// 解像度の低い単文字と、認識高に近い切り出し済みの行には、ページ用の DB を掛けない。
pub(crate) fn is_page(image: &Image) -> bool {
    image.width().min(image.height()) > 64 && image.width().max(image.height()) > 96
}

impl Detector {
    pub(crate) fn open(path: &Path, scale: f64) -> Result<Self> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(Error::invalid("detector scale must be positive and finite"));
        }
        let model = Model::open(path)?;
        if model.meta().detection().is_none() {
            return Err(Error::unsupported("expected a DB text detection model"));
        }
        Ok(Self { model, scale })
    }

    pub(crate) fn detect(
        &self,
        image: &Image,
        binary: &Plane,
        options: &Options,
        record: bool,
    ) -> Result<(Lines, Option<DetectionInfo>)> {
        let spec = self.model.meta().detection().expect("checked when opening");
        let scale = self
            .scale
            .min(spec.width.max as f64 / f64::from(image.width()))
            .min(spec.height.max as f64 / f64::from(image.height()));
        let width = dimension(image.width(), scale, &spec.width);
        let height = dimension(image.height(), scale, &spec.height);
        let input = detector_input(image, width, height)?;
        let map = self.model.run(
            &input,
            &RunOptions {
                execution: options.execution.clone(),
                ..RunOptions::default()
            },
        )?;
        if map.shape() != [1, 1, height, width] {
            return Err(Error::unsupported(
                "detector output must be a page-sized probability map",
            ));
        }
        let regions = regions(map.data(), width, height, image.width(), image.height())?;
        let bounds = regions.iter().map(|&(rect, _)| rect).collect::<Vec<_>>();
        let lines = arrange(&bounds, binary, options.ruby_separation);
        let info = record.then(|| DetectionInfo {
            width,
            height,
            probabilities: map.into_parts().1,
            regions,
        });
        Ok((lines, info))
    }
}

fn dimension(size: u32, scale: f64, axis: &Symbol) -> usize {
    let step = axis.multiple_of;
    let units = (f64::from(size) * scale / step as f64).round_ties_even() as usize;
    units.clamp(axis.min.div_ceil(step), axis.max / step) * step
}

fn detector_input(image: &Image, width: usize, height: usize) -> Result<Tensor> {
    let bytes = depth(image, SampleType::U8)?;
    let bgr = if bytes.layout().has_alpha() {
        let bgra = premultiply(&to_layout(&bytes, Layout::Bgra)?)?;
        Image::from_fn_u8(bytes.width(), bytes.height(), Layout::Bgr, |x, y, c| {
            let pixel = &bgra.row(y)[4 * x as usize..];
            pixel[c].saturating_add(255 - pixel[3])
        })?
    } else {
        to_layout(&bytes, Layout::Bgr)?
    };
    let axis = |src: u32, dst: usize| {
        (0..dst)
            .map(|i| {
                let p = ((i as f64 + 0.5) * f64::from(src) / dst as f64 - 0.5)
                    .clamp(0.0, f64::from(src - 1));
                let lo = p as usize;
                (lo, (lo + 1).min(src as usize - 1), (p - lo as f64) as f32)
            })
            .collect::<Vec<_>>()
    };
    let xs = axis(bgr.width(), width);
    let ys = axis(bgr.height(), height);
    let mut data = vec![0.0; width * height * 3];
    for (y, &(y0, y1, fy)) in ys.iter().enumerate() {
        let (a, b) = (bgr.row(y0 as u32), bgr.row(y1 as u32));
        for (x, &(x0, x1, fx)) in xs.iter().enumerate() {
            for c in 0..3 {
                let row = |s: &[u8]| {
                    (1.0 - fx) * f32::from(s[3 * x0 + c]) + fx * f32::from(s[3 * x1 + c])
                };
                let pixel = ((1.0 - fy) * row(a) + fy * row(b)).round();
                data[(c * height + y) * width + x] =
                    (pixel / 255.0 - [0.485, 0.456, 0.406][c]) / [0.229, 0.224, 0.225][c];
            }
        }
    }
    Tensor::new(vec![1, 3, height, width], data)
}

/// 水平・垂直の行を想定し、確率の成分を軸に平行な矩形として広げる。
fn regions(
    map: &[f32],
    width: usize,
    height: usize,
    page_w: u32,
    page_h: u32,
) -> Result<Vec<(Rect, f32)>> {
    let mask = Image::from_fn_u8(width as u32, height as u32, Layout::Gray, |x, y, _| {
        u8::from(map[y as usize * width + x as usize] > 0.20)
    })?;
    let labels = connected_components(&mask, Connectivity::Eight)?;
    let axis = |p: f64, input: usize, page: u32| {
        (p * f64::from(page) / input as f64)
            .round()
            .clamp(0.0, f64::from(page)) as u32
    };
    let mut found = Vec::new();
    for component in labels.components() {
        let r = component.bounds;
        if r.width.min(r.height) < 4 {
            continue;
        }
        let total: f64 = (r.y as usize..r.bottom() as usize)
            .map(|y| {
                map[y * width + r.x as usize..y * width + r.right() as usize]
                    .iter()
                    .map(|&p| f64::from(p))
                    .sum::<f64>()
            })
            .sum();
        let score = (total / r.area() as f64) as f32;
        if score < 0.45 {
            continue;
        }
        // 輪郭の端は端の画素の中心どうし。右・下端を半開区間の端と混同しない。
        let (w, h) = (f64::from(r.width - 1), f64::from(r.height - 1));
        let pad = 1.4 * w * h / (2.0 * (w + h));
        let x = axis(f64::from(r.x) - pad, width, page_w);
        let right = axis(f64::from(r.x) + w + pad, width, page_w);
        let y = axis(f64::from(r.y) - pad, height, page_h);
        let bottom = axis(f64::from(r.y) + h + pad, height, page_h);
        if right - x > 3 && bottom - y > 3 {
            found.push((Rect::new(x, y, right - x, bottom - y), score));
            if found.len() == 3000 {
                break;
            }
        }
    }
    Ok(found)
}

fn arrange(bounds: &[Rect], binary: &Plane, include_ruby: bool) -> Lines {
    let dirs = order::directions(bounds);
    // 認識用には広げた枠を使うが、その余白は隣のルビや本文に重なる。
    // 外周を除いた範囲の実際のインクで、古典検出と同じ親子判定をする。
    let ink: Vec<_> = bounds
        .iter()
        .map(|&r| {
            let inset = r.width.min(r.height) / 8;
            let area = Rect::new(
                r.x + inset,
                r.y + inset,
                r.width - 2 * inset,
                r.height - 2 * inset,
            );
            ruby::ink_bounds(binary, area)
        })
        .collect();
    let owners = ruby::parents(&ink, |i| dirs[i]);
    let mut annotations = vec![Vec::new(); bounds.len()];
    for (i, owner) in owners.iter().enumerate() {
        if let Some(parent) = *owner {
            annotations[parent].push(bounds[i]);
        }
    }
    let candidates: Vec<_> = order::reading_order(bounds, &dirs, &owners)
        .into_iter()
        .map(|i| Candidate {
            rect: bounds[i],
            direction: dirs[i],
            ruby: if include_ruby {
                std::mem::take(&mut annotations[i])
            } else {
                vec![]
            },
            normalized: None,
        })
        .collect();
    let mut orientation = detect_orientation(binary);
    let horizontal = candidates
        .iter()
        .any(|c| c.direction == Direction::Horizontal);
    let vertical = candidates
        .iter()
        .any(|c| c.direction == Direction::Vertical);
    orientation.used = match (horizontal, vertical) {
        (true, false) => Orientation::Horizontal,
        (false, true) => Orientation::Vertical,
        _ => Orientation::Mixed,
    };
    let ruby = include_ruby.then(|| {
        candidates
            .iter()
            .map(|c| RubySplit {
                body: c.rect,
                ruby: c.ruby.clone(),
            })
            .collect()
    });
    let lines: Vec<_> = candidates.iter().map(|c| c.rect).collect();
    let layout = LayoutInfo {
        method: LineMethod::Learned,
        detected: bounds.to_vec(),
        ruby,
        after_ruby: lines.clone(),
        merged_strokes: false,
        after_merge: Vec::new(),
        tiny_mark_frame: false,
        after_tiny_mark: Vec::new(),
        trimmed: Vec::new(),
        panel_refinement: None,
        lines,
    };
    Lines {
        orientation,
        layout,
        candidates,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use miwake_core::PixelFormat;

    #[test]
    fn component_bounds_clip_and_scale_each_axis_independently() {
        let mut map = vec![0.0; 32 * 32];
        for y in 8..14 {
            map[y * 32..y * 32 + 10].fill(0.8);
        }
        // しきい値以下の枠、小さすぎる成分は返さない。
        for y in 20..24 {
            map[y * 32 + 17..y * 32 + 22].fill(0.3);
        }
        map[31 * 32 + 31] = 1.0;
        let result = regions(&map, 32, 32, 64, 96).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].0, Rect::new(0, 17, 23, 29));
        assert!((result[0].1 - 0.8).abs() < 1e-5);
    }

    #[test]
    fn touching_crop_margins_do_not_turn_vertical_ruby_into_body_text() {
        let mut binary = Plane::from_vec(60, 120, vec![255; 60 * 120]);
        for y in 10..100 {
            binary.data[y * 60 + 10..y * 60 + 28].fill(0);
        }
        for y in 24..50 {
            binary.data[y * 60 + 32..y * 60 + 40].fill(0);
        }
        let parent = Rect::new(7, 7, 24, 96);
        let child = Rect::new(29, 20, 14, 34);
        for flag in [false, true] {
            let lines = arrange(&[child, parent], &binary, flag);
            assert_eq!(lines.layout.lines, [parent]);
            let expected = if flag { vec![child] } else { vec![] };
            assert_eq!(lines.candidates[0].ruby, expected);
        }
    }

    #[test]
    fn inputs_are_bgr_composited_on_white_at_half_pixel_centers() {
        let fmt = PixelFormat::new(SampleType::U8, Layout::Rgba);
        let img = Image::from_packed(2, 1, fmt, &[255, 0, 0, 255, 0, 0, 0, 0]).unwrap();
        let input = detector_input(&img, 1, 1).unwrap();
        assert_eq!(input.shape(), [1, 3, 1, 1]);
        let expected = [
            (128.0 / 255.0 - 0.485) / 0.229,
            (128.0 / 255.0 - 0.456) / 0.224,
            (1.0 - 0.406) / 0.225,
        ];
        assert_eq!(input.data(), expected);
        assert!(!is_page(&img));
    }
}
