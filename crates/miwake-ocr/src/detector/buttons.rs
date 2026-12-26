//! 平らな面に明るい字が並ぶボタンのラベル。細い字では、検出の成分の外接矩形のうち、
//! 字の無い部分が大きく、いくつもの字が続けて採点に届かないことがある。
//!
//! 検出した成分の周りに四辺がそろった面があるときだけ、面から字の並びを測る。
//! 新しい行を作るには、離れた複数の成分と、余白に囲まれた一列の画の両方を求める。
use miwake_core::{Image, Rect};

use super::{REGION_LIMIT, Regions};
use crate::gray::gray_q8;
use crate::profile::{extent, runs};

/// 補うのは、行が見つからなかった面か、字が枠の外に残った面。別々に検出した行はまとめない。
pub(super) fn complete(image: &Image, found: &Regions) -> Vec<Rect> {
    let mut frames: Vec<_> = found.strong.iter().map(|r| r.rect).collect();
    let mut seen = std::collections::HashSet::new();
    for seed in found.weak.iter().chain(&found.strong) {
        let Some(panel) = surface(image, seed.rect) else {
            continue;
        };
        if !seen.insert(panel) {
            continue;
        }
        let Some(ink) = label(image, panel) else {
            continue;
        };
        let mut hits = frames
            .iter()
            .enumerate()
            .filter(|(_, r)| r.intersection(&panel).is_some());
        let hit = hits.next();
        if hits.next().is_some() {
            continue;
        }
        let ground = light(row(image, panel.y as usize)[panel.x as usize]);
        // label が確認した余白の範囲内で、認識用の枠を広げる。
        let pad = ink.height / 4;
        let frame = Rect::new(
            ink.x - pad,
            ink.y - pad,
            ink.width + 2 * pad,
            ink.height + 2 * pad,
        );
        if let Some((i, rect)) = hit {
            // 検出した字に続く画が半字分を超えてはみ出すときだけ延ばす。
            let half = u64::from(ink.height) / 2;
            if !panel.contains(rect)
                || (u64::from(rect.x) <= u64::from(ink.x) + half
                    && rect.right() + half >= ink.right())
                || !found
                    .strong
                    .get(i)
                    .is_some_and(|r| on_ink(image, r.core, ink, ground))
            {
                continue;
            }
            frames[i] = crate::geometry::union(*rect, frame);
        } else if frames.len() < REGION_LIMIT {
            // 1 字の画が分かれただけのときは行を作らない。
            let mut left = u64::MAX;
            let mut right = 0;
            for region in &found.weak {
                if on_ink(image, region.core, ink, ground) {
                    let x = region.core.center_pixel().0;
                    left = left.min(x);
                    right = right.max(x);
                }
            }
            if right.saturating_sub(left) >= u64::from(ink.height) {
                frames.push(frame);
            }
        }
    }
    frames
}

/// 広げる前の成分の半分以上が字の列にあり、明るい画にかかるか。
fn on_ink(image: &Image, core: Rect, ink: Rect, ground: u8) -> bool {
    let Some(part) = core.intersection(&ink) else {
        return false;
    };
    part.area() >= core.area().div_ceil(2)
        && (part.y as usize..part.bottom() as usize).any(|y| {
            row(image, y)[part.x as usize..part.right() as usize]
                .iter()
                .any(|&pixel| bright(pixel, ground))
        })
}

fn row(image: &Image, y: usize) -> &[[u8; 3]] {
    image.row(y as u32).as_chunks::<3>().0
}

fn light([b, g, r]: [u8; 3]) -> u8 {
    gray_q8(r, g, b)
}

/// 成分の上の余白を横切る、地の色の連なりから、左右の辺の位置を決める。
fn surface(image: &Image, rect: Rect) -> Option<Rect> {
    let (x, y) = rect.center_pixel();
    let (x, y, h) = (x as usize, y as usize, rect.height as usize);
    // 字の一部しか検出されていないこともある。枠の中心から高さの 2 倍までを探す。
    (y.saturating_sub(2 * h)..y)
        .rev()
        .step_by((h / 4).max(1))
        .find_map(|probe| {
            let line = row(image, probe);
            let ground = line[x];
            // 黒と白へそれぞれ 1/4 以上の明暗差がある面。字の明るさはこの面から決める。
            if !(64..192).contains(&light(ground)) {
                return None;
            }
            let from = x.saturating_sub(16 * h);
            let left = from + line[from..x].iter().rposition(|&p| p != ground)? + 1;
            let right = x + line[x..(x + 16 * h).min(line.len())]
                .iter()
                .position(|&p| p != ground)?;
            if right - left < 2 * h || left >= rect.x as usize || right <= rect.right() as usize {
                return None;
            }
            let side = |iy| {
                let r = row(image, iy);
                r[left] == ground
                    && r[right - 1] == ground
                    && r[left - 1] != ground
                    && r[right] != ground
            };
            let top = (probe.saturating_sub(4 * h)..probe)
                .rev()
                .find(|&iy| !side(iy))?
                + 1;
            let bottom =
                (probe + 1..(probe + 4 * h).min(image.height() as usize)).find(|&iy| !side(iy))?;
            if bottom <= y
                || bottom - top > right - left
                || ![top, bottom - 1]
                    .iter()
                    .all(|&iy| row(image, iy)[left..right].iter().all(|&p| p == ground))
            {
                return None;
            }
            Some(Rect::new(
                left as u32,
                top as u32,
                (right - left) as u32,
                (bottom - top) as u32,
            ))
        })
}

fn bright(pixel: [u8; 3], ground: u8) -> bool {
    light(pixel) > ground + (255 - ground) / 3
}

/// 面の中の字の列を測る。輪郭や塗りつぶしだけの印、離れた印や複数行を除く。
fn label(image: &Image, panel: Rect) -> Option<Rect> {
    let xs = panel.x as usize..panel.right() as usize;
    let ys = panel.y as usize..panel.bottom() as usize;
    let bg = row(image, ys.start)[xs.start];
    let ground = light(bg);
    let mut columns = vec![0usize; xs.len()];
    let mut rows = vec![false; ys.len()];
    for (i, y) in ys.clone().enumerate() {
        for (count, &pixel) in columns.iter_mut().zip(&row(image, y)[xs.clone()]) {
            if pixel == bg {
                continue;
            }
            if light(pixel) < ground {
                return None;
            }
            if bright(pixel, ground) {
                *count += 1;
                rows[i] = true;
            }
        }
    }
    let band = extent(0..ys.len(), |i| rows[i])?;
    let h = band.len();
    if h < 8
        || band.start < h / 4
        || ys.len() - band.end < h / 4
        || !rows[band.clone()].iter().all(|&b| b)
    {
        return None;
    }
    let groups: Vec<_> = runs(0..columns.len(), 0, |x| columns[x] != 0).collect();
    let span = groups.first()?.start..groups.last()?.end;
    if groups.len() < 3
        || span.len() < 2 * h
        || span.start < h / 4
        || xs.len() - span.end < h / 4
        || groups
            .windows(2)
            .any(|ab| ab[1].start - ab[0].end > h * 3 / 5)
    {
        return None;
    }
    // 横棒だけの列や塗りつぶした記号を除き、字の高さまで画がある塊が少なくとも二つあること。
    let mut tall = None;
    for group in groups {
        let pixels: usize = columns[group.clone()].iter().sum();
        let occupied = |i| {
            row(image, ys.start + i)[xs.start + group.start..xs.start + group.end]
                .iter()
                .any(|&p| bright(p, ground))
        };
        let height = extent(band.clone(), occupied)?.len();
        if height * 3 >= h * 2 && group.len() >= h / 3 && pixels * 3 < group.len() * height * 2 {
            // 同じ印が繰り返されるだけの列を、字の並びとしない。
            let profile = &columns[group];
            if tall.is_some_and(|p| p != profile) {
                return Some(Rect::new(
                    (xs.start + span.start) as u32,
                    (ys.start + band.start) as u32,
                    span.len() as u32,
                    h as u32,
                ));
            }
            tall = Some(profile);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detector::Region;
    use crate::testutil::{paint, plane};

    fn button(left: u8, right: u8, icon: bool) -> Image {
        let mut page = plane(112, 56, |_, _| 20);
        paint(&mut page, 8..104, 8..48, 90);
        // 斜めの画、細い横画、縦横の画。いずれも枠と面の境には触れない。
        for y in 20..36 {
            let x = 24 + (35 - y) * 13 / 15;
            paint(&mut page, x..x + 3, y..y + 1, left);
        }
        paint(&mut page, 48..64, 27..29, 220);
        paint(&mut page, 72..75, 20..36, right);
        paint(&mut page, 72..88, 26..29, right);
        if icon {
            // 並んだ塗りつぶしの印。
            for x in [24, 48, 72] {
                paint(&mut page, x..x + 16, 20..36, 220);
            }
        }
        crate::detector::bgr_on_white(&page.to_image().unwrap()).unwrap()
    }

    fn region(x: u32, score: f32) -> Region {
        Region {
            core: Rect::new(x + 3, 23, 10, 10),
            rect: Rect::new(x - 2, 18, 20, 20),
            score,
        }
    }

    #[test]
    fn completes_a_single_label_backed_by_two_missed_components() {
        let image = button(220, 220, false);
        let mut found = Regions {
            strong: vec![],
            weak: vec![region(24, 0.38), region(72, 0.31)],
        };
        let frames = complete(&image, &found);
        assert_eq!(frames.len(), 1);
        assert!(frames[0].contains(&Rect::new(24, 20, 64, 16)));
        found.weak.reverse();
        assert_eq!(complete(&image, &found), frames);
    }

    #[test]
    fn extends_a_fragment_but_leaves_an_existing_full_frame_alone() {
        let image = button(220, 220, false);
        let mut found = Regions {
            strong: vec![region(72, 0.55)],
            weak: vec![],
        };
        let frames = complete(&image, &found);
        assert_eq!(frames.len(), 1);
        assert!(frames[0].contains(&Rect::new(24, 20, 64, 16)));
        let full = Rect::new(16, 16, 80, 24);
        found.strong[0].rect = full;
        assert_eq!(complete(&image, &found), [full]);
        // 面内でも検出の成分が字の隙間にあれば、字の列を取り込まない。
        let mut gap = region(72, 0.55);
        gap.core = Rect::new(65, 22, 5, 8);
        found.strong = vec![gap];
        assert_eq!(complete(&image, &found), [found.strong[0].rect]);
    }

    #[test]
    fn does_not_read_single_marks_or_runs_of_icons() {
        let mut found = Regions {
            strong: vec![],
            weak: vec![region(24, 0.38), region(72, 0.31)],
        };
        assert!(complete(&button(90, 90, false), &found).is_empty());
        assert!(complete(&button(220, 220, true), &found).is_empty());
        assert!(complete(&button(100, 100, false), &found).is_empty());
        found.weak.pop();
        assert!(complete(&button(220, 220, false), &found).is_empty());
    }

    #[test]
    fn rejects_repeated_outlines_and_keeps_distinct_frames() {
        let mut page = plane(112, 56, |_, _| 20);
        paint(&mut page, 8..104, 8..48, 110);
        for x in [24, 48, 72] {
            paint(&mut page, x..x + 16, 20..36, 210);
            paint(&mut page, x + 2..x + 14, 22..34, 110);
        }
        let icons = crate::detector::bgr_on_white(&page.to_image().unwrap()).unwrap();
        let mut found = Regions {
            strong: vec![],
            weak: vec![region(24, 0.38), region(72, 0.31)],
        };
        assert!(complete(&icons, &found).is_empty());
        found.strong = vec![region(24, 0.63), region(72, 0.72)];
        found.weak = vec![region(48, 0.31)];
        let frames = complete(&button(220, 220, false), &found);
        assert_eq!(frames, [found.strong[0].rect, found.strong[1].rect]);
    }
}
