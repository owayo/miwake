//! 射影と連結成分から行や列を検出し、枠や罫線を見分ける。

use miwake_core::{Image, Rect, Result};
use miwake_ops::components::{Connectivity, connected_components};

use super::shapes::{framed_content, inside_column_frame, is_filled_surface};
use super::{LineShape, Page, ruled_columns, rules};
use crate::binarize::Ink;
use crate::diagnostics::LineMethod;
use crate::geometry::union;
use crate::plane::{Plane, ink_bounds};
use crate::profile::{column_counts, runs, upper_median};
use crate::result::Direction;

/// ルビや罫線を除く前の行。矩形・インクの範囲・形は、いずれも検出した順に並ぶ。
pub(super) struct Regions {
    pub(super) method: LineMethod,
    pub(super) direction: Direction,
    pub(super) rects: Vec<Rect>,
    pub(super) bounds: Vec<Rect>,
    pub(super) shapes: Vec<LineShape>,
}

pub(super) fn detect(
    page: &mut Page<'_>,
    gray: &Plane,
    ink: Ink,
    direction: Direction,
) -> Result<Regions> {
    let binary = page.binary;
    let vertical = direction == Direction::Vertical;
    // 横書きは射影を先に使い、行が見つからないときだけ連結成分を使う (連結成分は、上下に離れた画を
    // 持つ字 (ニ、三) を別の行に分けてしまう)
    let (method, mut detected_rects) = if vertical {
        let mut rects = columns(binary);
        if let [one] = rects.as_slice()
            && u64::from(one.width) * 2 >= binary.width as u64
            && ink == Ink::Strokes
            && let Some(inner) = ruled_columns::columns_in_frame(binary)
        {
            rects = inner;
        }
        (LineMethod::Columns, rects)
    } else {
        let lines = lines_by_projection(binary);
        if lines.is_empty() {
            (LineMethod::Components, lines_by_components(page.mask()?)?)
        } else {
            (LineMethod::Projection, lines)
        }
    };

    let mut bounds: Vec<_> = detected_rects
        .iter()
        .map(|&r| ink_bounds(binary, r))
        .collect();
    if vertical && ink == Ink::Strokes {
        for (column, bounds) in detected_rects.iter_mut().zip(&mut bounds) {
            if let Some(interior) = inside_column_frame(binary, *column, *bounds) {
                *column = interior;
                *bounds = ink_bounds(binary, interior);
            }
        }
    }
    // 明暗が逆の面の帯は、字の行ではないので、ルビの親にも子にもしない。線だけの枠で囲まれた行の
    // ルビは、枠の中の字に対してもルビの大きさであること。見分けるのは、ページ全体のしきい値で
    // 二値化したページの、射影の行と列だけ (局所のしきい値の二値の画像 (Ink::Rims) で地がインクに
    // なるのは、面ではなく、明るい字のまわり)
    let projected = matches!(method, LineMethod::Projection | LineMethod::Columns);
    let mut shapes = if projected && ink == Ink::Strokes {
        let mut shapes: Vec<_> = bounds
            .iter()
            .map(|&b| {
                if is_filled_surface(binary, b, direction) {
                    LineShape::Surface
                } else {
                    framed_content(binary, b, direction).map_or(LineShape::Text, LineShape::Framed)
                }
            })
            .collect();
        rules::mark(binary, gray, &bounds, direction, &mut shapes);
        shapes
    } else {
        vec![LineShape::Text; bounds.len()]
    };
    // 本文がなく、射影で拾わない太さ 1 画素の罫線だけのときは、連結成分の行になる。
    rules::mark_full_length(binary, gray, &bounds, direction, &mut shapes);
    Ok(Regions {
        method,
        direction,
        rects: detected_rects,
        bounds,
        shapes,
    })
}

/// 行を前景のある行と数える画素の数の下限。ページの幅の 1% (1 以上) を `f32` で計算する。
///
/// [`column_ink_minimum`] と [`band_ink_minimum`](crate::profile::band_ink_minimum) は計算の型が違い、
/// とても広いページでは値が 1 違う。
fn row_ink_minimum(width: usize) -> usize {
    (width as f32 * 0.01).max(1.0) as usize
}

/// 列を前景のある列と数える画素の数の下限。ページの高さの 1% (1 以上) を `f64` で計算する。
pub(super) fn column_ink_minimum(height: usize) -> usize {
    (height as f64 * 0.01).max(1.0) as usize
}

pub(super) fn minimum_column_width(width: usize, height: usize) -> usize {
    (width.min(height) / 50).max(2)
}

/// 画素が少ない帯を独立した行に加えるとき、横に文字が並ぶ幅があるかを見る。
/// すでに十分な前景のある帯にはこの条件を課さないので、1 字の行も残る。
fn spans_text_width(binary: &Plane, rows: std::ops::Range<usize>) -> bool {
    let height = rows.len();
    // 離れた縦罫線と小さな記号を合わせて、横に長い文字列と数えない。
    runs(0..binary.width, height, |x| {
        rows.clone().any(|y| binary.at(x, y) == 0)
    })
    .any(|span| span.len() > height)
}

/// 横書きの行の芯を探し、その上下に続く細い画も同じ行に含める。
pub(super) fn lines_by_projection(binary: &Plane) -> Vec<Rect> {
    let (h, w) = (binary.height, binary.width);
    if h == 0 || w == 0 {
        return Vec::new();
    }
    let minimum = row_ink_minimum(w);
    let counts: Vec<_> = (0..h)
        .map(|y| {
            binary
                .row(y)
                .iter()
                .filter(|&&v| v == 0)
                .take(minimum)
                .count()
        })
        .collect();
    // 細い縦罫線が全行を横切る場合、その画素だけの走査線へ行を広げない。
    let floor = counts
        .iter()
        .min()
        .copied()
        .filter(|&n| n < minimum)
        .unwrap_or(0);
    let seed = minimum.min(floor + 3);
    let mut bands: Vec<std::ops::Range<usize>> = Vec::new();
    for core in runs(0..h, 0, |y| counts[y] >= seed) {
        let reach = (core.len() / 3).clamp(2, 8);
        let above = counts[..core.start]
            .iter()
            .rev()
            .take(reach)
            .take_while(|&&n| n > floor)
            .count();
        let below = counts[core.end..]
            .iter()
            .take(reach)
            .take_while(|&&n| n > floor)
            .count();
        let band = core.start - above..core.end + below;
        if let Some(last) = bands.last_mut()
            && band.start <= last.end
        {
            last.end = last.end.max(band.end);
        } else {
            bands.push(band);
        }
    }
    let mut lines: Vec<Rect> = bands
        .into_iter()
        .filter(|rows| {
            rows.len() >= 2
                && (counts[rows.clone()]
                    .windows(2)
                    .any(|pair| pair == [minimum, minimum])
                    || spans_text_width(binary, rows.clone()))
        })
        .map(|rows| Rect::new(0, rows.start as u32, w as u32, rows.len() as u32))
        .collect();
    let mut heights: Vec<u32> = lines.iter().map(|r| r.height).collect();
    if let Some(median) = upper_median(&mut heights) {
        let minimum = (h / 50).max(2).min((median as usize / 2).max(2));
        lines.retain(|r| r.height as usize >= minimum);
    }
    lines
}

/// 連結成分 (8 近傍) を縦の重なりで行にまとめる。`ink` は前景が 0 でないマスク。
///
/// 外接矩形の面積がページの 1/10000 (16 以上) 未満か、半分を超える成分は捨てる。成分を上から順に、
/// 縦の重なりが低い方の高さの半分以上ある最初の行に足し、無ければ新しい行にする。
///
/// 成分の番号は、最も上の行の最も左の画素の順。成分は上から並んでいるので、行も上端の順にでき、
/// 上端が同じ行は見つけた順に並ぶ。
fn lines_by_components(ink: &Image) -> Result<Vec<Rect>> {
    let labels = connected_components(ink, Connectivity::Eight)?;
    debug_assert!(labels.components().is_sorted_by_key(|c| c.bounds.y));
    let total = ink.width() as u64 * ink.height() as u64;
    let min_area = (total / 10000).max(16);
    let max_area = total / 2;
    let components = labels
        .components()
        .iter()
        .map(|c| c.bounds)
        .filter(|b| (min_area..=max_area).contains(&b.area()));
    let mut lines: Vec<Rect> = Vec::new();
    for c in components {
        match lines.iter_mut().find(|line| shares_a_line(line, &c)) {
            Some(line) => *line = union(*line, c),
            None => lines.push(c),
        }
    }
    Ok(lines)
}

/// 2 つの矩形の縦の重なりが、低い方の高さの半分以上か。
fn shares_a_line(a: &Rect, b: &Rect) -> bool {
    let top = a.y.max(b.y);
    let bottom = (a.y + a.height).min(b.y + b.height);
    let lower = a.height.min(b.height);
    bottom > top && lower > 0 && (bottom - top) * 2 >= lower
}

/// 列ごとの射影で縦書きの列を探す。前景が高さの 1% 以上ある列を右から並べる。
/// 細い帯を除く幅の下限はページの短辺を基準にし、列が増えても横幅に比例して大きくしない。
pub(super) fn columns(binary: &Plane) -> Vec<Rect> {
    let counts = column_counts(binary, |v| v == 0);
    column_runs(binary.width, binary.height, |x| counts[x])
}

/// 幅 `width`・高さ `height` のページの、列 x ごとの前景の数 `count(x)` から、[`columns`] と同じ
/// 決まりで列を探す。
pub(super) fn column_runs(
    width: usize,
    height: usize,
    count: impl Fn(usize) -> usize,
) -> Vec<Rect> {
    if height == 0 || width == 0 {
        return Vec::new();
    }
    let minimum = column_ink_minimum(height);
    let min_width = minimum_column_width(width, height);
    let mut rects: Vec<Rect> = runs(0..width, 0, |x| count(x) >= minimum)
        .filter(|xs| xs.len() >= min_width)
        .map(|xs| Rect::new(xs.start as u32, 0, xs.len() as u32, height as u32))
        .collect();
    rects.sort_by_key(|r| std::cmp::Reverse(r.x));
    rects
}

#[cfg(test)]
mod tests;
