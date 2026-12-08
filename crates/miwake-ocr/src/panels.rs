//! 背景の罫線などで射影が画面やカード列を一行にまとめた場合、その領域の
//! 色面・明暗のそろった面を探し、面内の文字の列と行を分ける。
//!
//! 帯 (まとめられた行) ごとに、[`planes`] が画素を検出器の使う面に分け、色面 ([`color`])、明暗の
//! そろった面 ([`neutral`])、面が途切れた所の線と平らな面 ([`strokes`]) の順にラベルを探す。

mod color;
mod geometry;
mod input;
mod neutral;
mod planes;
mod strokes;

use miwake_core::{Image, Rect, Result};

use crate::Direction;
use crate::diagnostics::{LineMethod, LineOrigin, PanelRefinement};
use crate::layout::{Candidate, Lines};
use planes::BandPlanes;

/// 射影が大きな領域を 1 行にまとめた横書きの行を、その中のラベルに分け直す。ラベルが見つからない
/// 行はそのまま残す。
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
    let mut origins = Vec::new();
    for (parent, c) in std::mem::take(&mut lines.candidates)
        .into_iter()
        .enumerate()
    {
        if merged(&c) {
            let labels = labels_in_band(image, c.rect)?;
            if !labels.is_empty() {
                origins.extend(std::iter::repeat_n(
                    LineOrigin::PanelLabel(parent),
                    labels.len(),
                ));
                refined.extend(labels);
                changed = true;
                continue;
            }
        }
        refined.push(c);
        origins.push(LineOrigin::Kept(parent));
    }
    if changed {
        let final_lines = refined.iter().map(|c| c.rect).collect();
        lines.layout.panel_refinement = Some(PanelRefinement {
            method: lines.layout.method,
            before: std::mem::replace(&mut lines.layout.lines, final_lines),
            origins,
        });
        lines.layout.method = LineMethod::ColorPanels;
    }
    lines.candidates = refined;
    Ok(())
}

/// 帯 `band` の中のラベルを、読む順に返す。
///
/// 検出器の順には意味がある。明暗のそろった面は、先に見つかったラベルと重なるラベルを捨てる。線は、
/// それまでに何も見つからなかったときだけ探す。平らな面は、先に見つかった行を置き換えることがある。
fn labels_in_band(image: &Image, band: Rect) -> Result<Vec<Candidate>> {
    let planes = BandPlanes::new(image, band)?;
    let mut groups = Vec::new();
    color::collect(&planes, band, &mut groups)?;
    neutral::collect(&planes, band, &mut groups)?;
    if groups.is_empty() {
        strokes::collect(&planes.light, band, &mut groups)?;
    }
    strokes::collect_flat_fields(&planes.light, band, &mut groups)?;
    Ok(reading_order(groups))
}

/// グループ (1 つの面のラベルの列) を読む順に並べて、ラベルの列にする。
///
/// 見つけた順 (明るさの段の順など) は、ページを読む順と関係が無い。先頭のラベルの上端で並べ、上端が
/// 行の最初のグループの上端 + 高さの半分までのグループを同じ行として、左から読む。グループの中の順は
/// 変えないので、1 つの面の上下 2 段は離れない。
fn reading_order(mut groups: Vec<Vec<Candidate>>) -> Vec<Candidate> {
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
    groups.into_iter().flatten().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Options;
    use crate::testutil::{STACKED_UNIT_LABELS, seen, stacked_unit, tiny_engine};
    use miwake_core::{Layout, PixelFormat, SampleType};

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

    /// 帯 `(12, 9, 160, 48)` に [`stacked_unit`] を置いたページのグレーの値。帯の外は別の明るさ。
    fn stacked_page(x: u32, y: u32) -> u8 {
        if (12..172).contains(&x) && (9..57).contains(&y) {
            stacked_unit((x - 12) as usize, (y - 9) as usize)
        } else {
            90
        }
    }

    /// 灰色のページに 4 つの面。暗い面 3 つには明るい 1 行、明るい面には暗い 2 段の行がある。
    fn controls() -> Image {
        Image::from_fn_u8(540, 84, Layout::Gray, |x, y, _| {
            // (左端, 面の明るさ, 文字の明るさ, 文字の行の上端, 行の高さ)
            let surfaces: [(u32, u8, u8, &[u32], u32); 4] = [
                (10, 35, 245, &[39], 16),
                (150, 240, 48, &[30, 42], 8),
                (300, 35, 245, &[30], 16),
                (420, 35, 245, &[38], 16),
            ];
            for (left, surface, ink, tops, height) in surfaces {
                if (left..left + 110).contains(&x) && (20..64).contains(&y) {
                    let text = (left + 20..left + 80).contains(&x)
                        && (x - left - 20) % 10 < 6
                        && tops.iter().any(|&top| (top..top + height).contains(&y));
                    return if text { ink } else { surface };
                }
            }
            170
        })
        .unwrap()
    }

    #[test]
    fn a_band_is_read_the_same_in_every_pixel_format() {
        let band = Rect::new(12, 9, 160, 48);
        let (w, h) = (200, 70);
        let from_fn = |layout, f: &dyn Fn(u8, usize) -> u8| {
            Image::from_fn_u8(w, h, layout, |x, y, c| f(stacked_page(x, y), c)).unwrap()
        };
        let packed = |sample, bytes: Vec<u8>| {
            Image::from_packed(w, h, PixelFormat::new(sample, Layout::Gray), &bytes).unwrap()
        };
        let pixels = || (0..h).flat_map(|y| (0..w).map(move |x| stacked_page(x, y)));
        // アルファのある形式では、面を半透明の灰色 (白い紙に重ねると 224)、文字を黒の濃淡で描く
        let straight = |v: u8, c: usize| match (v, c) {
            (224, 3) => 155,
            (224, _) => 204,
            (_, 3) => 255 - v,
            _ => 0,
        };
        let premultiplied = |v: u8, c: usize| match (v, c) {
            (224, 3) => 155,
            (224, _) => 124,
            (_, 3) => 255 - v,
            _ => 0,
        };
        let images = [
            from_fn(Layout::Gray, &|v, _| v),
            from_fn(Layout::Rgba, &|v, c| if c == 3 { 255 } else { v }),
            from_fn(Layout::Rgba, &straight),
            from_fn(Layout::Rgba, &premultiplied).with_premultiplied(true),
            packed(
                SampleType::U16,
                pixels()
                    .flat_map(|v| (u16::from(v) * 257).to_ne_bytes())
                    .collect(),
            ),
            packed(
                SampleType::F32,
                pixels()
                    .flat_map(|v| (f32::from(v) / 255.0).to_ne_bytes())
                    .collect(),
            ),
        ];
        for image in &images {
            let labels = labels_in_band(image, band).unwrap();
            assert_eq!(
                labels.iter().map(seen).collect::<Vec<_>>(),
                STACKED_UNIT_LABELS,
                "{:?}",
                image.format()
            );
        }
    }

    #[test]
    fn groups_are_read_in_rows_and_their_labels_stay_together() {
        let image = controls();
        let labels = labels_in_band(&image, image.bounds()).unwrap();
        // 上端が、行の最初のグループの上端 + 高さの半分 (30 + 8) までのグループが同じ行。行の中は
        // 左から。明るい面の 2 段は、右の面の行をはさまずに続ける
        assert_eq!(
            labels.iter().map(|c| seen(c).0).collect::<Vec<_>>(),
            [
                (170, 30, 56, 8),
                (170, 42, 56, 8),
                (320, 30, 56, 16),
                (440, 38, 56, 16),
                (30, 39, 56, 16),
            ]
        );
    }

    #[test]
    fn dense_projection_separates_stacked_labels_and_a_neighboring_value() {
        let engine = tiny_engine();
        let image = screen(true);
        let opts = Options::default();
        let prep = engine.prepare(&image, &opts).unwrap();
        assert_eq!(prep.layout.method, LineMethod::ColorPanels);
        let panels = prep.layout.panel_refinement.as_ref().unwrap();
        assert_eq!(panels.method, LineMethod::Projection);
        assert_eq!(panels.before, [image.bounds()]);
        assert_eq!(panels.origins, [LineOrigin::PanelLabel(0); 3]);
        assert_eq!(prep.layout.trimmed, [false]);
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
        let engine = tiny_engine();
        let prep = engine.prepare(&screen(false), &Options::default()).unwrap();
        assert_ne!(prep.layout.method, LineMethod::ColorPanels);
        assert!(prep.layout.panel_refinement.is_none());
        assert_eq!(prep.lines.len(), 1);
    }
}
