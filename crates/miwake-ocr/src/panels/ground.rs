//! 反転しなかった暗いページの、明るい面の上の、ページの地の行。
//!
//! 暗い地のページでも、明るい面がページの大きな部分を占めると、ページは反転されない。二値の画像では
//! ページの地がインクになり、射影は、ページ全体か、面と見出しを 1 つの帯にまとめる。帯を面のラベルに
//! 置き換えると、地の上の明るい字の行は、平らな面のラベル (幅の制限がある) にしか残らないか、局所の
//! しきい値で縁になって面の帯のルビとして外れ、消える。明るい面の上の、ページの地の範囲を、明るい画を
//! 前景にした二値の画像で、ページの行の検出 ([`detect_lines`]) を使って読み直す。

use miwake_core::{Image, Rect, Result};
use miwake_ops::components::{Connectivity, connected_components};

use super::geometry::overlaps_half_of_smaller;
use super::input::label_input;
use super::planes::BandPlanes;
use crate::binarize::Ink;
use crate::diagnostics::Orientation;
use crate::layout::{Candidate, detect_lines};
use crate::plane::Plane;

/// 明るい面と、その上のページの地から読んだ行。
pub(super) struct GroundLines {
    /// 明るい面 (ページの座標)。
    pub(super) panel: Rect,
    /// 行を探した範囲 (面の上の、ページの地の帯。ページの座標)。
    pub(super) range: Rect,
    /// 読んだ行と各行のルビ (ページの座標)。ルビを出力しないときも、既存行との照合まで保持する。
    pub(super) lines: Vec<Candidate>,
}

/// 反転しなかったページ (グレー `gray`、反転を判定した Otsu のしきい値 `threshold`) の、明るい面ごとの、
/// 面の上のページの地の行。地が暗くないページと、明るい面の無いページでは空。
///
/// - ページの地: しきい値以下の画素の 4 近傍の成分のうち、ページの縁の画素の 3/4 以上を占めるもの。
/// - 明るい面: 明るさの段 (4 以上。暗い字の段) の 4 近傍の成分で、ページの端に接せず、幅がページの幅の
///   半分以上、ほかは明暗のそろった面と同じ大きさと形 (幅 24 以上、高さ 14 以上、幅が高さ以上、外接
///   矩形の 2/3 以上を埋める)。外接矩形のすぐ外の 3/4 以上がページの地。
/// - 範囲: 面の上端から、1 つ上の明るい面の下端 (無ければページの上端) まで (面の縁の 2 画素は除く)。
///   面の下は見ない。
/// - 行: 範囲の中の、しきい値より明るい画素をインクにした二値の画像 (外接矩形の 2/3 以上を埋める、
///   幅 24 以上・高さ 14 以上の塗りは除く) の、ページの行の検出の横書きの行。行のすぐ上と下の行、行の
///   中のインクでない画素の、どれも 3/4 以上がページの地のものだけを残す。ルビは、ページの行と同じ
///   決まりで分ける。
pub(super) fn find(
    image: &Image,
    gray: &Plane,
    threshold: u8,
    include_ruby: bool,
) -> Result<Vec<GroundLines>> {
    let Some(ground) = page_ground(image, gray, threshold)? else {
        return Ok(Vec::new());
    };
    let planes = BandPlanes::new(image, image.bounds())?;
    let panels = light_panels(&planes, &ground)?;
    let mut found = Vec::new();
    let mut top = 0;
    for panel in panels {
        let range_top = top;
        top = panel.bottom() as usize + 2;
        let bottom = (panel.y as usize).saturating_sub(2);
        if bottom < range_top + 8 {
            continue;
        }
        let range = Rect::new(
            0,
            range_top as u32,
            gray.width as u32,
            (bottom - range_top) as u32,
        );
        let read = lines_in(gray, &ground, threshold, range, include_ruby)?;
        if !read.lines.is_empty() {
            found.push(GroundLines { panel, ..read });
        }
    }
    Ok(found)
}

/// ページの地の画素 (行優先)。しきい値以下の画素の 4 近傍の成分のうち、ページの縁の画素の 3/4 以上を
/// 占めるもの。無ければ `None`。
fn page_ground(image: &Image, gray: &Plane, threshold: u8) -> Result<Option<Vec<bool>>> {
    let (w, h) = (gray.width, gray.height);
    if w < 26 || h < 16 {
        return Ok(None);
    }
    let border: Vec<(usize, usize)> = (0..w)
        .flat_map(|x| [(x, 0), (x, h - 1)])
        .chain((1..h - 1).flat_map(|y| [(0, y), (w - 1, y)]))
        .collect();
    // 縁の暗い画素が 3/4 に届かないページ (明るい地のページの大半) は、成分を作らずに外す
    let dark = border
        .iter()
        .filter(|&&(x, y)| gray.at(x, y) <= threshold)
        .count();
    if dark * 4 < border.len() * 3 {
        return Ok(None);
    }
    // 面が幅の半分以上を占め、矩形の 2/3 以上を同じ段の画素で埋めるなら、少なくとも 1 行はその幅の
    // 2/3 以上が明るい。アルファを合成する画像以外は、画素を段に分ける前にグレーの行で除外できる。
    let panel_width = w.div_ceil(2).max(24);
    if !image.layout().has_alpha()
        && !gray
            .data
            .chunks_exact(w)
            .any(|row| row.iter().filter(|&&v| v >= 112).count() * 3 >= panel_width * 2)
    {
        return Ok(None);
    }
    let mask = gray.map(|v| if v <= threshold { 255 } else { 0 });
    let labels = connected_components(&mask.to_image()?, Connectivity::Four)?;
    let mut counts = vec![0usize; labels.len() + 1];
    for &(x, y) in &border {
        counts[labels.label(x as u32, y as u32) as usize] += 1;
    }
    let Some((id, &count)) = counts.iter().enumerate().skip(1).max_by_key(|&(_, &n)| n) else {
        return Ok(None);
    };
    if count * 4 < border.len() * 3 {
        return Ok(None);
    }
    let id = id as u32;
    Ok(Some(labels.as_slice().iter().map(|&l| l == id).collect()))
}

/// ページの地の上の明るい面 ([`find`])。上から順。
fn light_panels(planes: &BandPlanes, ground: &[bool]) -> Result<Vec<Rect>> {
    let (w, h) = (planes.light.width, planes.light.height);
    let on_ground = |x: usize, y: usize| ground[y * w + x];
    let mut panels = Vec::new();
    for (level, &count) in planes.level_counts.iter().enumerate().skip(4) {
        if count * 3 < w.div_ceil(2).max(24) * 14 * 2 {
            continue;
        }
        let mask = Plane::from_vec(
            w,
            h,
            planes
                .level
                .iter()
                .map(|&l| if usize::from(l) == level { 255 } else { 0 })
                .collect(),
        );
        let surfaces = connected_components(&mask.to_image()?, Connectivity::Four)?;
        for component in surfaces.components() {
            let b = component.bounds;
            let (x, y) = (b.x as usize, b.y as usize);
            let (right, bottom) = (b.right() as usize, b.bottom() as usize);
            if x == 0
                || y == 0
                || right >= w
                || bottom >= h
                || (b.width as usize) < w.div_ceil(2)
                || b.width < 24
                || b.height < 14
                || b.width < b.height
                || component.pixels * 3 < b.area() * 2
            {
                continue;
            }
            // 外接矩形のすぐ外の輪
            let ring: Vec<(usize, usize)> = (x - 1..=right)
                .flat_map(|xx| [(xx, y - 1), (xx, bottom)])
                .chain((y..bottom).flat_map(|yy| [(x - 1, yy), (right, yy)]))
                .collect();
            let grounded = ring.iter().filter(|&&(xx, yy)| on_ground(xx, yy)).count();
            if grounded * 4 >= ring.len() * 3 {
                panels.push(b);
            }
        }
    }
    panels.sort_by_key(|p| p.y);
    Ok(panels)
}

/// 範囲 `range` (ページの座標) の、ページの地の上の横書きの行 ([`find`])。面は空のまま返す。
fn lines_in(
    gray: &Plane,
    ground: &[bool],
    threshold: u8,
    range: Rect,
    include_ruby: bool,
) -> Result<GroundLines> {
    let (page_w, page_h) = (gray.width, gray.height);
    let (left, top) = (range.x as usize, range.y as usize);
    let (w, h) = (range.width as usize, range.height as usize);
    let local_gray = Plane::from_vec(
        w,
        h,
        (top..top + h)
            .flat_map(|y| gray.row(y)[left..left + w].iter().copied())
            .collect(),
    );
    let mut binary: Vec<u8> = local_gray
        .data
        .iter()
        .map(|&v| if v > threshold { 0 } else { 255 })
        .collect();
    // 塗りの面 (ボタンなど) は字の画ではないので、インクに数えない
    let ink = Plane::from_vec(w, h, binary.iter().map(|&v| 255 - v).collect());
    let blocks = connected_components(&ink.to_image()?, Connectivity::Four)?;
    for block in blocks.components() {
        let b = block.bounds;
        if b.width >= 24 && b.height >= 14 && block.pixels * 3 >= b.area() * 2 {
            for y in b.y as usize..b.bottom() as usize {
                binary[y * w + b.x as usize..y * w + b.right() as usize].fill(255);
            }
        }
    }
    let binary = Plane::from_vec(w, h, binary);
    let shift = |r: &Rect| Rect::new(left as u32 + r.x, top as u32 + r.y, r.width, r.height);
    // ルビの親子は、ルビを記録しないときも決める (ルビを外した本文の行と、ルビの切れ端に読めている今の
    // 行を、ルビの有無で同じに扱うため)
    let separated = detect_lines(&binary, &local_gray, Ink::Strokes, true)?;
    let mut read = GroundLines {
        panel: Rect::new(0, 0, 0, 0),
        range,
        lines: Vec::new(),
    };
    if separated.orientation.used == Orientation::Vertical {
        return Ok(read);
    }
    let on_ground = |x: usize, y: usize| ground[y * page_w + x];
    let mostly_ground = |count: usize, total: usize| total > 0 && count * 4 >= total * 3;
    // 地の明るさ (範囲の中の地の画素の、いちばん多い値)
    let mut histogram = [0usize; 256];
    for y in top..top + h {
        for x in left..left + w {
            if on_ground(x, y) {
                histogram[usize::from(gray.at(x, y))] += 1;
            }
        }
    }
    let background = histogram
        .iter()
        .enumerate()
        .max_by_key(|&(_, &n)| n)
        .map_or(0, |(v, _)| v as u8);
    let on_page_ground = |candidate: &Candidate| {
        let rect = shift(&candidate.rect);
        let xs = rect.x as usize..rect.right() as usize;
        let ys = rect.y as usize..rect.bottom() as usize;
        if candidate.direction != crate::Direction::Horizontal
            || ys.start == 0
            || ys.end >= page_h
            || xs.is_empty()
        {
            return false;
        }
        // 行のすぐ上と下の行、行の中の暗い画素の、どれもページの地
        let edge = |y: usize| xs.clone().filter(|&x| on_ground(x, y)).count();
        let (dark, dark_ground) = ys
            .clone()
            .flat_map(|y| xs.clone().map(move |x| (x, y)))
            .filter(|&(x, y)| gray.at(x, y) <= threshold)
            .fold((0, 0), |(d, g), (x, y)| {
                (d + 1, g + usize::from(on_ground(x, y)))
            });
        mostly_ground(edge(ys.start - 1), xs.len())
            && mostly_ground(edge(ys.end), xs.len())
            && mostly_ground(dark_ground, dark)
            && ys
                .clone()
                .any(|y| gray.row(y)[xs.clone()].iter().any(|&v| v > background))
    };
    // ルビを出力しない場合も、地の確認を通った親との対応を残す。別の地の親を棄却した後で、その
    // ルビだけが、同じ位置にある既存の本文行を消すことを防ぐ。
    let parents: Vec<_> = separated
        .candidates
        .iter()
        .filter(|c| !include_ruby && !c.ruby.is_empty() && on_page_ground(c))
        .map(|c| (c.rect, c.ruby.clone()))
        .collect();
    let detected = if include_ruby {
        separated
    } else {
        detect_lines(&binary, &local_gray, Ink::Strokes, false)?
    };
    for candidate in detected.candidates {
        if !on_page_ground(&candidate) {
            continue;
        }
        let local = candidate.rect;
        let rect = shift(&local);
        let xs = rect.x as usize..rect.right() as usize;
        let ys = rect.y as usize..rect.bottom() as usize;
        let mut line = Candidate::label(rect, label_input(gray, xs, ys, background)?);
        if include_ruby {
            line.ruby = candidate.ruby.iter().map(shift).collect();
        } else {
            let mut matches = parents
                .iter()
                .filter(|(body, _)| overlaps_half_of_smaller(body, &local));
            if let Some((_, ruby)) = matches.next()
                && matches.next().is_none()
            {
                line.ruby = ruby.iter().map(shift).collect();
            }
        }
        read.lines.push(line);
    }
    Ok(read)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rejected_parent_cannot_remove_a_separate_line_at_its_ruby() {
        // 上下に同じ親子を描く。下の親だけ別の地に載せ、そのルビと重なる位置に既存の独立行を置く。
        let (w, h) = (200, 115);
        let gray = Plane::from_vec(
            w,
            h,
            (0..h)
                .flat_map(|y| {
                    (0..w).map(move |x| {
                        let body = (24..96).contains(&x)
                            && ((30..50).contains(&y) || (82..102).contains(&y));
                        let ruby = (30..90).contains(&x)
                            && ((18..26).contains(&y) || (70..78).contains(&y));
                        if (body || ruby) && x % 6 < 4 { 240 } else { 24 }
                    })
                })
                .collect(),
        );
        let ground: Vec<_> = (0..h)
            .flat_map(|y| (0..w).map(move |x| !(y >= 80 && (10..130).contains(&x))))
            .collect();
        let region = gray.bounds();
        let lower_ruby = Rect::new(30, 70, 58, 8);
        // 座標を確認し、下の親子も同じ地なら有効な組であることを確かめておく。
        let both = lines_in(&gray, &vec![true; w * h], 136, region, true).unwrap();
        assert!(
            both.lines
                .iter()
                .any(|line| line.ruby.contains(&lower_ruby))
        );
        for include_ruby in [false, true] {
            let found = lines_in(&gray, &ground, 136, region, include_ruby).unwrap();
            let existing = vec![Candidate::label(lower_ruby, gray.clone())];
            let (added, removed) =
                super::super::ground_line_changes(found.lines, &[0], &existing, include_ruby);
            assert_eq!(added.len(), 1);
            assert_eq!(added[0].rect.y, 30);
            assert_eq!(added[0].ruby.len(), usize::from(include_ruby));
            assert!(removed.is_empty());
        }
    }
}
