//! DB の確率を元の画像上の行に戻す。認識用の画素は元の解像度のまま使う。

mod order;
pub(crate) mod tail;

use std::path::{Path, PathBuf};

use miwake_core::{Error, Image, Layout, Rect, Result, SampleType};
use miwake_nn::{Model, RunOptions, Symbol, Tensor};
use miwake_ops::color::{depth, premultiply, to_layout};
use miwake_ops::components::{Connectivity, connected_components};

use crate::diagnostics::{DetectionInfo, LayoutInfo, LineMethod, RubySplit};
use crate::layout::{Candidate, Lines, Shorter, orientation_of, ruby};
use crate::plane::Plane;
use crate::{Direction, Options};

pub(crate) struct Detector {
    model: Model,
    scale: f64,
    path: PathBuf,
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
        let model = Model::open(path)
            .and_then(|model| match model.meta().detection() {
                Some(_) => Ok(model),
                None => Err(Error::unsupported("expected a DB text detection model")),
            })
            .map_err(|e| e.with_context(path.display().to_string()))?;
        Ok(Self {
            model,
            scale,
            path: path.to_owned(),
        })
    }

    /// 検出モデルを読んだファイル。
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// 指定した入力の倍率 (画像ごとに、モデルの入力の上限に収める前の値)。
    pub(crate) fn scale(&self) -> f64 {
        self.scale
    }

    /// 検出モデル。
    pub(crate) fn model(&self) -> &Model {
        &self.model
    }

    /// ページの行を検出する。`gray` と `binary` は、ページのグレー (暗い背景の反転の後) と二値の画像。
    pub(crate) fn detect(
        &self,
        image: &Image,
        gray: &Plane,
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
        let bgr = bgr_on_white(image)?;
        let input = detector_input(&bgr, width, height)?;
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
        // 色のチャネルが無い画像では、色を見ない
        let colors = image.format().layout.rgb_indices().map(|_| &bgr);
        let lines = arrange(&bounds, gray, colors, binary, options.ruby_separation);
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

/// 画像を、8 bit の BGR にする。アルファがあれば、白い背景に合成する。
fn bgr_on_white(image: &Image) -> Result<Image> {
    let bytes = depth(image, SampleType::U8)?;
    if bytes.layout().has_alpha() {
        let bgra = premultiply(&to_layout(&bytes, Layout::Bgra)?)?;
        Image::from_fn_u8(bytes.width(), bytes.height(), Layout::Bgr, |x, y, c| {
            let pixel = &bgra.row(y)[4 * x as usize..];
            pixel[c].saturating_add(255 - pixel[3])
        })
    } else {
        to_layout(&bytes, Layout::Bgr)
    }
}

/// 8 bit の BGR の画像 `bgr` ([`bgr_on_white`]) を、検出モデルの入力の大きさにする。
fn detector_input(bgr: &Image, width: usize, height: usize) -> Result<Tensor> {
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

/// 本文の枠 `rect` から、ルビのインク `ruby` がかかる端を切り落とす。`own` は本文のインクの範囲。
///
/// 切るのは、ルビが本文のインクの外にある側だけ (横書きは上下、縦書きは左右)。本文のインクは残る。
fn without_ruby(
    mut rect: Rect,
    own: Rect,
    direction: Direction,
    ruby: impl Iterator<Item = Rect>,
) -> Rect {
    if own.is_empty() {
        return rect;
    }
    for r in ruby {
        if rect.intersection(&r).is_none() {
            continue;
        }
        // 重なるので、ルビの終わりは枠の始まりより後、ルビの始まりは枠の終わりより前にある
        match direction {
            Direction::Horizontal if r.bottom() <= u64::from(own.y) => {
                let top = r.bottom() as u32;
                rect.height -= top - rect.y;
                rect.y = top;
            }
            Direction::Horizontal if u64::from(r.y) >= own.bottom() => rect.height = r.y - rect.y,
            Direction::Vertical if u64::from(r.x) >= own.right() => rect.width = r.x - rect.x,
            Direction::Vertical if r.right() <= u64::from(own.x) => {
                let left = r.right() as u32;
                rect.width -= left - rect.x;
                rect.x = left;
            }
            _ => {}
        }
    }
    rect
}

/// 検出の枠 `bounds` を、読む順の行にする。`gray` と `binary` は、ページのグレーと二値の画像。
/// `colors` は、検出モデルに渡すのと同じ 8 bit の BGR の画像 ([`bgr_on_white`]。色の無いページは
/// `None`)。
///
/// 親が決まったルビの枠は行から外し、本文の枠からそのインクのかかる端を切る。縦書きの列の枠は、
/// 行末の小さい字 (どの検出の枠にも入らなかった句読点) まで延ばす ([`tail::find`])。新しく列の枠に
/// 入る範囲に、ほかの枠 (延ばした後の枠を含む) が重なる列は、延ばさない。検出が枠を出した字は、
/// その枠の行のままにする。延ばした列の候補には、延ばす前の枠 ([`Candidate::unextended`]) を付ける。
fn arrange(
    bounds: &[Rect],
    gray: &Plane,
    colors: Option<&Image>,
    binary: &Plane,
    include_ruby: bool,
) -> Lines {
    let dirs = order::directions(bounds);
    // 認識用には広げた枠を使うが、その余白は隣のルビや本文に重なる。枠ごとに、その行自身の
    // インクの範囲を取り出して、古典検出と同じ親子判定をする。
    let ink: Vec<_> = bounds
        .iter()
        .zip(&dirs)
        .map(|(&r, &d)| ruby::own_ink(binary, r, d))
        .collect();
    let owners = ruby::parents(&ink, |i| dirs[i]);
    let mut annotations = vec![Vec::new(); bounds.len()];
    for (i, owner) in owners.iter().enumerate() {
        if let Some(parent) = *owner {
            annotations[parent].push(bounds[i]);
        }
    }
    // 親が決まったルビのインクは、どの本文の枠にも残さない (上の行のルビの下端や、次の行の
    // ルビの上端が、広げた枠にかかる)
    let ruby_ink: Vec<_> = (0..bounds.len())
        .filter(|&j| owners[j].is_some() && !ink[j].is_empty())
        .map(|j| (dirs[j], ink[j]))
        .collect();
    let mut rects: Vec<_> = (0..bounds.len())
        .map(|i| {
            let ruby = ruby_ink
                .iter()
                .filter(|(direction, _)| *direction == dirs[i]);
            without_ruby(bounds[i], ink[i], dirs[i], ruby.map(|&(_, r)| r))
        })
        .collect();
    // 縦書きの列の行末。形が縦長の枠だけを見る (近くの枠から向きを借りた短い枠は、列の根拠が弱い)。
    // ルビの枠は列ではない
    let tails: Vec<_> = (0..bounds.len())
        .map(|i| {
            let column =
                owners[i].is_none() && order::anchor(bounds[i]) == Some(Direction::Vertical);
            column.then(|| tail::find(gray, colors, rects[i])).flatten()
        })
        .collect();
    // 列を延ばすのは、新しく枠に入る範囲に、ほかの枠が重ならないときだけ。ほかの枠は、検出の枠と、
    // 列なら延ばした後の枠の、どちらも見る (延ばすと、重なりの画素が 2 つの枠に入る)。検出が枠を
    // 出した字 (句読点だけを囲んだ枠も) は、その枠の行のままにする
    // 延ばした列には、延ばす前の枠も残す。延ばした先が句読点かは、画素からは決まらないので、
    // 両方の枠を読んで確かめる ([`crate::Engine::recognize`])
    let mut shorter = vec![None; bounds.len()];
    for (i, tail) in tails.iter().enumerate() {
        let Some(tail) = tail else { continue };
        let reaches = |j: usize| {
            let longer = tails[j].as_ref().map(|other| other.frame);
            let mut frames = [Some(bounds[j]), longer].into_iter().flatten();
            frames.any(|r| tail.reaches(r))
        };
        if (0..bounds.len()).all(|j| j == i || !reaches(j)) {
            let cut = u64::from(tail.mark().y) < rects[i].bottom();
            shorter[i] = Some((rects[i], cut));
            rects[i] = tail.frame;
        }
    }
    // 読む順は、検出の枠で決める (延ばした枠で、列の並びの判定を変えない)
    let candidates: Vec<_> = order::reading_order(bounds, &dirs, &owners)
        .into_iter()
        .map(|i| Candidate {
            rect: rects[i],
            direction: dirs[i],
            ruby: if include_ruby {
                std::mem::take(&mut annotations[i])
            } else {
                vec![]
            },
            normalized: None,
            unextended: shorter[i].map(|(rect, cut)| Shorter {
                rect,
                normalized: None,
                cut,
            }),
        })
        .collect();
    let orientation = orientation_of(binary, candidates.iter().map(|c| c.direction));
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

    /// 色の無いページの [`super::arrange`]。
    fn arrange(bounds: &[Rect], gray: &Plane, binary: &Plane, include_ruby: bool) -> Lines {
        super::arrange(bounds, gray, None, binary, include_ruby)
    }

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
            let lines = arrange(&[child, parent], &binary, &binary, flag);
            assert_eq!(lines.layout.lines, [parent]);
            let expected = if flag { vec![child] } else { vec![] };
            assert_eq!(lines.candidates[0].ruby, expected);
        }
    }

    #[test]
    fn tight_frames_and_frames_that_cover_the_ruby_still_find_the_parent() {
        // 横書きの 2 行。本文は y 14..30 と 42..58、ルビは本文の 2 画素上の y 6..12 と 34..40
        let mut binary = Plane::from_vec(120, 60, vec![255; 120 * 60]);
        for (rows, columns) in [
            (14..30, 10..110),
            (42..58, 10..110),
            (6..12, 20..60),
            (34..40, 20..60),
        ] {
            for y in rows {
                binary.data[y * 120 + columns.start..y * 120 + columns.end].fill(0);
            }
        }
        // 1 行目の枠はインクにぴったりで、ルビの枠は本文の上端にかかる。2 行目の枠は、自分のルビの
        // 下の 3 行を含み、ルビの枠はその本文の上の 2 行を含む
        let first = Rect::new(10, 14, 100, 16);
        let first_ruby = Rect::new(18, 4, 44, 12);
        let second = Rect::new(8, 37, 104, 23);
        let second_ruby = Rect::new(18, 32, 44, 12);
        for flag in [false, true] {
            let lines = arrange(
                &[first_ruby, first, second_ruby, second],
                &binary,
                &binary,
                flag,
            );
            // 本文の枠は、ルビのインクの終わり (y 40) から始まる
            let trimmed = Rect::new(8, 40, 104, 20);
            assert_eq!(lines.layout.lines, [first, trimmed]);
            assert_eq!(lines.layout.detected.len(), 4);
            let ruby: Vec<_> = lines.candidates.iter().map(|c| c.ruby.clone()).collect();
            if flag {
                assert_eq!(ruby, [vec![first_ruby], vec![second_ruby]]);
            } else {
                assert_eq!(ruby, [vec![], vec![]]);
            }
        }
        // 親の無いルビの大きさの枠は、行として残り、ほかの枠も切らない
        let lines = arrange(&[first, second_ruby], &binary, &binary, true);
        assert_eq!(lines.layout.lines, [first, second_ruby]);
    }

    /// 横書きの配置を、ルビが本文の右に来る縦書きの配置に回す (上が右、左が上)。
    fn turned(page: &Plane, rects: &[Rect]) -> (Plane, Vec<Rect>) {
        let (w, h) = (page.height, page.width);
        let data = (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| page.at(y, w - 1 - x))
            .collect();
        let rects = rects
            .iter()
            .map(|r| Rect::new(w as u32 - r.y - r.height, r.x, r.height, r.width))
            .collect();
        (Plane::from_vec(w, h, data), rects)
    }

    #[test]
    fn a_frame_gives_up_the_rows_of_the_next_ruby_but_never_its_measured_body() {
        // 1 行目の本文 (y 14..30)、2 行目のルビ (y 32..40、左)、2 行目の本文 (y 42..58)。2 行目のルビと
        // 同じ高さの右に、1 行目の離れた画 (y 32..36、x 100..104) がある
        let mut page = Plane::from_vec(120, 64, vec![255; 120 * 64]);
        for (rows, columns) in [
            (14..30, 10..110),
            (32..36, 100..104),
            (32..40, 20..60),
            (42..58, 10..110),
        ] {
            for y in rows {
                page.data[y * 120 + columns.start..y * 120 + columns.end].fill(0);
            }
        }
        // 1 行目の枠は 2 行目のルビの上の 2 行を、2 行目の枠はルビの下の 2 行を含む
        let frames = [
            Rect::new(8, 12, 104, 22),
            Rect::new(18, 30, 44, 12),
            Rect::new(8, 38, 104, 22),
        ];
        // 切った後の枠。1 行目はルビの始まり (y 32) まで、2 行目はルビの終わり (y 40) から。
        // 1 行目の離れた画は、ルビと同じ帯にあって外へ続くので、本文の範囲には数えていない。
        // 枠が途中までしか含んでいなかった分も合わせて、枠から外れる
        let cut = [Rect::new(8, 12, 104, 20), Rect::new(8, 40, 104, 20)];
        let bodies = [Rect::new(10, 14, 100, 16), Rect::new(10, 42, 100, 16)];
        for vertical in [false, true] {
            let (page, frames, cut, bodies) = if vertical {
                let (turned_page, frames) = turned(&page, &frames);
                (
                    turned_page,
                    frames,
                    turned(&page, &cut).1,
                    turned(&page, &bodies).1,
                )
            } else {
                (page.clone(), frames.to_vec(), cut.to_vec(), bodies.to_vec())
            };
            let lines = arrange(&frames, &page, &page, true);
            assert_eq!(lines.layout.lines, cut, "vertical: {vertical}");
            assert!(lines.candidates[0].ruby.is_empty());
            assert_eq!(lines.candidates[1].ruby, [frames[1]]);
            // 本文として測ったインクは、切った後の枠に残っている
            for (line, body) in lines.layout.lines.iter().zip(&bodies) {
                assert!(line.contains(body), "vertical: {vertical}");
            }
        }
    }

    #[test]
    fn a_ruby_with_two_possible_parents_stays_a_line_and_cuts_nothing() {
        // 本文 (y 14..30) と、その上のルビ (y 4..12)。本文には、重なる 2 つの枠が付いている
        let mut page = Plane::from_vec(120, 40, vec![255; 120 * 40]);
        for (rows, columns) in [(14..30, 10..110), (4..12, 40..64)] {
            for y in rows {
                page.data[y * 120 + columns.start..y * 120 + columns.end].fill(0);
            }
        }
        // どちらの本文の枠も、ルビの下の 2 行を含む
        let ruby = Rect::new(38, 2, 28, 12);
        let whole = Rect::new(8, 10, 104, 22);
        let part = Rect::new(30, 10, 82, 22);
        let mut expected = vec![ruby, whole, part];
        for frames in [[ruby, whole, part], [part, ruby, whole]] {
            let lines = arrange(&frames, &page, &page, true);
            let mut found = lines.layout.lines.clone();
            found.sort_by_key(|r| (r.y, r.x));
            expected.sort_by_key(|r| (r.y, r.x));
            assert_eq!(found, expected);
            assert!(lines.candidates.iter().all(|c| c.ruby.is_empty()));
        }
        // 枠が 1 つなら親が決まり、ルビの行は本文の枠から外れる
        let lines = arrange(&[ruby, whole], &page, &page, true);
        assert_eq!(lines.layout.lines, [Rect::new(8, 12, 104, 20)]);
        assert_eq!(lines.candidates[0].ruby, [ruby]);
    }

    #[test]
    fn the_ruby_of_the_next_line_is_cut_from_the_end_of_a_frame() {
        let own = Rect::new(10, 14, 100, 16);
        let frame = Rect::new(8, 9, 104, 27);
        let cut =
            |ruby: &[Rect], direction| without_ruby(frame, own, direction, ruby.iter().copied());
        // 上のルビの終わりと、下のルビの始まりで切る。重ならないルビと、本文のインクに重なる
        // 矩形では切らない
        let above = Rect::new(20, 6, 40, 6);
        let below = Rect::new(20, 34, 40, 6);
        assert_eq!(
            cut(&[above, below], Direction::Horizontal),
            Rect::new(8, 12, 104, 22)
        );
        assert_eq!(
            cut(&[Rect::new(20, 0, 40, 6)], Direction::Horizontal),
            frame
        );
        assert_eq!(
            cut(&[Rect::new(20, 10, 40, 6)], Direction::Horizontal),
            frame
        );
        // 縦書きは左右を切る
        let own = Rect::new(14, 10, 16, 100);
        let frame = Rect::new(9, 8, 27, 104);
        let right = Rect::new(32, 20, 6, 30);
        let left = Rect::new(4, 20, 8, 30);
        assert_eq!(
            without_ruby(frame, own, Direction::Vertical, [right, left].into_iter()),
            Rect::new(12, 8, 20, 104)
        );
        // 本文のインクが分からない枠は切らない
        assert_eq!(
            without_ruby(
                frame,
                Rect::default(),
                Direction::Vertical,
                [right].into_iter()
            ),
            frame
        );
    }

    #[test]
    fn inputs_are_bgr_composited_on_white_at_half_pixel_centers() {
        let fmt = PixelFormat::new(SampleType::U8, Layout::Rgba);
        let img = Image::from_packed(2, 1, fmt, &[255, 0, 0, 255, 0, 0, 0, 0]).unwrap();
        let input = detector_input(&bgr_on_white(&img).unwrap(), 1, 1).unwrap();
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
