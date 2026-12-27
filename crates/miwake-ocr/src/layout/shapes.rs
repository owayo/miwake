//! 罫線、枠、明暗が逆の面と、そこにある字のインクの範囲。

use std::ops::Range;

use miwake_core::Rect;

use super::GLYPH_FRAME_ASPECT;
use super::glyphs::band_ink;
use crate::plane::{Plane, ink_bounds};
use crate::profile::runs;
use crate::result::Direction;

/// 明暗が逆の面の帯 ([`is_filled_surface`]) の、インクの範囲に占めるインクの割合の下限 (分子, 分母)。
/// 中に明るい字の行を詰めた面でも 8 割近い。枠で囲んだ行は、上下の枠の走査線が続いても 5 割に届かない。
const SURFACE_INK: (usize, usize) = (3, 5);
/// 面の地の走査線と見る、走査線のインクが、インクの範囲の幅に占める割合の下限 (分子, 分母)。字の行の
/// 上端と下端の走査線は、字の一部しか通らないので、太字の行でも 5 割ほど。字の上端と下端がそろう行
/// (「回」の並び) は届くことがあるが、インクの割合 ([`SURFACE_INK`]) が低い。
pub(super) const SURFACE_ROW_FILL: (usize, usize) = (4, 5);
/// 面の帯の、上端の側と下端の側のそれぞれに続く、面の地の走査線の数の下限。
const SURFACE_EDGE_ROWS: usize = 3;
/// 1 字の離れた画をまとめないページの、面の帯の高さが、ほかの行の高さに対して持つ比の下限
/// (分子, 分母)。見出しの下の面は、見出しの 2 倍ほどの高さから。大きい字の、太さの揃った横の画
/// (「二」) どうしの差 (1 画素ほど) は、ここに届かない。
const PANEL_OVER_LINES: (u64, u64) = (3, 2);

/// ルビの親子を決めるときの、行の形。
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum LineShape {
    /// 字の行。
    Text,
    /// 本文から離れた罫線や枠の辺。認識候補から外す。
    Rule,
    /// 明暗が逆の面の帯 ([`is_filled_surface`])。ルビの親にも子にもしない。
    Surface,
    /// 線だけの枠で囲まれた行 ([`framed_content`])。値は、枠の線の内側のインクの範囲。
    Framed(Rect),
}

/// 行 (`bounds` の添字 `lines`) のうちに、明暗が逆の面の帯 (`shapes[i]` が [`LineShape::Surface`]) で、
/// 横長 (幅が高さより大きい) で、ほかのどの行よりも [`PANEL_OVER_LINES`] 倍以上高く、上に別の行がある
/// ものがあるか。
///
/// 見出しと、そのすぐ下の面の帯だけのページは、1 字の枠の形をしていても、1 字の離れた画ではない
/// ([`super::glyphs::merge_strokes_of_one_glyph`] でまとめない)。大きい字の太い画も、面の帯と同じ塗りの形になる
/// ことがあるが、縦の画 (「!」) は横長ではなく、横の画 (「二」「三」) は同じ太さの画と並ぶので、
/// ほかの行より際立って高い横長の帯にはならない。字の上の部分が塗りの帯に見える太い字 (角張った
/// 「旦」の「日」) は、帯の上に行が無い。「員」の「目」のように上にも画があれば、枠の中の
/// 抜けの形で見分ける ([`has_only_horizontal_gaps`])。
pub(super) fn has_panel_band(
    binary: &Plane,
    bounds: &[Rect],
    shapes: &[LineShape],
    lines: &[usize],
) -> bool {
    let (numerator, denominator) = PANEL_OVER_LINES;
    let taller = |band: Rect, line: Rect| {
        u64::from(band.height) * denominator >= u64::from(line.height) * numerator
    };
    lines.iter().any(|&i| {
        let band = bounds[i];
        shapes[i] == LineShape::Surface
            && band.width > band.height
            && lines.iter().all(|&j| j == i || taller(band, bounds[j]))
            && lines
                .iter()
                .any(|&j| j != i && bounds[j].bottom() <= u64::from(band.y))
            && !has_only_horizontal_gaps(binary, band)
    })
}

/// 「口」「目」のように、抜けが横画の間だけにあるか。抜けのある走査線では、左右の縦画
/// (それぞれ幅の 1/6 まで) の間が一続きに抜ける。塗りつぶしや、中に字の形の抜けがある面は残す。
fn has_only_horizontal_gaps(binary: &Plane, band: Rect) -> bool {
    let xs = band.x as usize..band.right() as usize;
    let stroke = 1..=xs.len() / 6;
    let mut found = false;
    for y in band.y as usize..band.bottom() as usize {
        let row = binary.row(y);
        let mut gaps = runs(xs.clone(), 0, |x| row[x] != 0);
        let Some(gap) = gaps.next() else {
            continue;
        };
        if !stroke.contains(&(gap.start - xs.start))
            || !stroke.contains(&(xs.end - gap.end))
            || gaps.next().is_some()
        {
            return false;
        }
        found = true;
    }
    found
}

/// 範囲 `range` を、1 つにつながったインク (`ink` が真の位置の連なり) が、長さの
/// [`SURFACE_ROW_FILL`] 以上通るか (罫や枠の線の走査線)。
pub(super) fn is_ruled(range: Range<usize>, ink: impl Fn(usize) -> bool) -> bool {
    let (fill, whole) = SURFACE_ROW_FILL;
    let longest = runs(range.clone(), 0, ink).map(|run| run.len()).max();
    longest.unwrap_or(0) * whole >= range.len() * fill
}

/// 行 (縦書きは列) のインクの範囲 `bounds` から、行に沿う罫 (下線、上下の罫、縦書きの傍線) を除いた、
/// 字のインクの範囲。
///
/// 罫は、行の太さの向きの端から続く走査線 (縦書きは画素の列) で、1 つにつながったインクが、行の
/// 長さの [`SURFACE_ROW_FILL`] 以上を通るもの (枠の線と同じ見方。[`frame_interior`])。行の向きに
/// 太さの 1.5 倍以上の長さがあり、罫を除くと 1 字の枠より長くなるか、2 字以上が並ぶ行で見る。
/// 「旦」の下の横画のように 1 字の中の長い画は、罫ではない。
pub(super) fn text_ink(binary: &Plane, bounds: Rect, direction: Direction) -> Rect {
    let (length, thickness) = match direction {
        Direction::Horizontal => (bounds.width, bounds.height),
        Direction::Vertical => (bounds.height, bounds.width),
    };
    if 2 * u64::from(length) < 3 * u64::from(thickness) {
        return bounds;
    }
    let xs = bounds.x as usize..bounds.right() as usize;
    let ys = bounds.y as usize..bounds.bottom() as usize;
    // 行の太さの向きの位置 (横書きは走査線、縦書きは画素の列) が、罫か
    let ruled = |p: usize| match direction {
        Direction::Horizontal => is_ruled(xs.clone(), |x| binary.at(x, p) == 0),
        Direction::Vertical => is_ruled(ys.clone(), |y| binary.at(p, y) == 0),
    };
    let across = match direction {
        Direction::Horizontal => ys.clone(),
        Direction::Vertical => xs.clone(),
    };
    let leading = across.clone().take_while(|&p| ruled(p)).count();
    let trailing = across.clone().rev().take_while(|&p| ruled(p)).count();
    if leading + trailing == 0 || leading + trailing >= across.len() {
        return bounds;
    }
    let (start, len) = (leading as u32, (across.len() - leading - trailing) as u32);
    let text = ink_bounds(
        binary,
        match direction {
            Direction::Horizontal => Rect::new(bounds.x, bounds.y + start, bounds.width, len),
            Direction::Vertical => Rect::new(bounds.x + start, bounds.y, len, bounds.height),
        },
    );
    // 短い行で両端に線があるときは「口」などの一部かもしれない。片側の下線だけを除く。
    let long = |height| f64::from(length) > f64::from(height) * f64::from(GLYPH_FRAME_ASPECT);
    if long(thickness)
        || ((leading == 0 || trailing == 0)
            && (long(len) || band_ink(binary, text, direction).is_some_and(|ink| ink.glyphs >= 2)))
    {
        text
    } else {
        bounds
    }
}

/// 行 (縦書きは列) のインクの範囲 `bounds` が、線だけの枠で囲まれた行なら、枠の線の内側のインクの範囲。
///
/// 枠は、上下の端の走査線と左右の端の画素の列が、どれも 1 つにつながったインクで、辺の長さの
/// [`SURFACE_ROW_FILL`] 以上を通る範囲。線の太さは、端から続く、その形の走査線 (画素の列) の数。
/// 行の向きに 1 字の枠より長い (長さが太さの [`GLYPH_FRAME_ASPECT`] 倍を超える) ものだけを枠とする。
///
/// - 1 字の中の囲み (「回」「国」) は、行の向きに長くない。
/// - 囲みの字を並べた行 (「回回回」) は、上下の端の走査線が字の間で切れる。
/// - 下線や、上下の罫だけの行は、左右の端の画素の列がつながらない。
/// - 角の丸い枠 (台詞の枠) は、端の走査線と画素の列が丸みの分だけ短く、丸みが辺の長さの 1/10 を
///   超えると届かない。
/// - 枠の中にインクが無ければ、枠の行としない。
pub(super) fn framed_content(binary: &Plane, bounds: Rect, direction: Direction) -> Option<Rect> {
    let (length, thickness) = match direction {
        Direction::Horizontal => (bounds.width, bounds.height),
        Direction::Vertical => (bounds.height, bounds.width),
    };
    if f64::from(length) <= f64::from(thickness) * f64::from(GLYPH_FRAME_ASPECT) {
        return None;
    }
    let inside = frame_interior(binary, bounds)?;
    let content = ink_bounds(binary, inside);
    (content.width > 0 && content.height > 0).then_some(content)
}

/// 四辺それぞれに長く続くインクがあり、内側に余地がある枠の、線を含まない内側。
pub(super) fn frame_interior(binary: &Plane, bounds: Rect) -> Option<Rect> {
    let xs = bounds.x as usize..bounds.right() as usize;
    let ys = bounds.y as usize..bounds.bottom() as usize;
    let row_is_line = |y: usize| is_ruled(xs.clone(), |x| binary.at(x, y) == 0);
    let column_is_line = |x: usize| is_ruled(ys.clone(), |y| binary.at(x, y) == 0);
    let top = ys.clone().take_while(|&y| row_is_line(y)).count();
    let bottom = ys.clone().rev().take_while(|&y| row_is_line(y)).count();
    let left = xs.clone().take_while(|&x| column_is_line(x)).count();
    let right = xs.clone().rev().take_while(|&x| column_is_line(x)).count();
    if top == 0
        || bottom == 0
        || left == 0
        || right == 0
        || top + bottom >= ys.len()
        || left + right >= xs.len()
    {
        return None;
    }
    Some(Rect::new(
        bounds.x + left as u32,
        bounds.y + top as u32,
        (xs.len() - left - right) as u32,
        (ys.len() - top - bottom) as u32,
    ))
}

/// 射影の行 (縦書きは列) のインクの範囲 `bounds` が、ページと明暗が逆の面 (明るいページの暗い面、
/// 暗いページの明るい面) の帯か。`direction` は行の向き。
///
/// ページ全体のしきい値の二値の画像では、明暗が逆の面は地の全体がインクになり、射影は面の全体を
/// 1 つの行 (縦書きは列) にする。帯の太さ (横書きは高さ、縦書きは幅) は字の行の太さではないので、
/// ルビの大きさの比 ([`crate::ruby::parents`]) が意味を持たない。インクの割合が [`SURFACE_INK`] 以上で、太さの
/// 両端 (横書きは上端と下端、縦書きは左端と右端) の [`SURFACE_EDGE_ROWS`] 本ずつの走査線 (縦書きは
/// 画素の列) が、どれも行の長さの [`SURFACE_ROW_FILL`] 以上インク (面の地) の範囲を、面の帯とする。
///
/// - 字の行は、両端の走査線が字の一部しか通らない。太字の行も、字の間が空く。
/// - 下線を引いた行は、下端の側だけが続く。
/// - 枠で囲んだ行や、上下に罫を引いた行は、両端が続いても、インクの割合が低い。
/// - 面は、両端の側の地と、その間の字の入る中からなる。太さが [`SURFACE_EDGE_ROWS`] の 3 倍に
///   満たない塗り (罫、1 字の離れた点) は、帯にしない。
/// - 縦書きの字の列は、列の幅が字の幅でそろうので、左右の端の画素の列も多くの字が通る。字と字の間
///   には、列の幅のどこにもインクの無い行があるので、どの行にもインクのある面の地と分かれる。
pub(super) fn is_filled_surface(binary: &Plane, bounds: Rect, direction: Direction) -> bool {
    let vertical = direction == Direction::Vertical;
    // 行の向きの長さと、それを横切る太さ
    let (length, thickness) = if vertical {
        (bounds.height as usize, bounds.width as usize)
    } else {
        (bounds.width as usize, bounds.height as usize)
    };
    if thickness < 3 * SURFACE_EDGE_ROWS {
        return false;
    }
    let xs = bounds.x as usize..bounds.right() as usize;
    let ys = bounds.y as usize..bounds.bottom() as usize;
    if vertical && ys.clone().any(|y| !binary.row(y)[xs.clone()].contains(&0)) {
        return false;
    }
    // 太さの向きの位置 `p` (横書きは走査線 y、縦書きは画素の列 x) にある、範囲の中のインクの数
    let ink_at = |p: usize| {
        if vertical {
            ys.clone().filter(|&y| binary.at(p, y) == 0).count()
        } else {
            binary.row(p)[xs.clone()]
                .iter()
                .filter(|&&v| v == 0)
                .count()
        }
    };
    let across = if vertical { xs.clone() } else { ys.clone() };
    let (fill, whole) = SURFACE_ROW_FILL;
    let mut edges = across
        .clone()
        .take(SURFACE_EDGE_ROWS)
        .chain(across.clone().rev().take(SURFACE_EDGE_ROWS));
    if !edges.all(|p| ink_at(p) * whole >= length * fill) {
        return false;
    }
    let (share, whole) = SURFACE_INK;
    across.map(ink_at).sum::<usize>() * whole >= length * thickness * share
}

/// 薄い枠の左右の辺が列射影の幅に届かず、中央の列に上下の辺だけが入る場合。
/// 本文の左右に延びる二辺と、それを結ぶ縦の辺を確かめてから、枠の内側に認識範囲を収める。
pub(super) fn inside_column_frame(binary: &Plane, column: Rect, bounds: Rect) -> Option<Rect> {
    if bounds.width != column.width || u64::from(bounds.height) <= 2 * u64::from(bounds.width) {
        return None;
    }
    let xs = column.x as usize..column.right() as usize;
    let top = binary.row(bounds.y as usize);
    if xs.start == 0
        || xs.end == binary.width
        || top[xs.start - 1] != 0
        || top[xs.end] != 0
        || top[xs.clone()].contains(&255)
    {
        return None;
    }
    let bottom = binary.row(bounds.bottom() as usize - 1);
    if bottom[xs.clone()].contains(&255) {
        return None;
    }
    let left = top[..xs.start]
        .iter()
        .rposition(|&v| v != 0)
        .map_or(0, |x| x + 1);
    let right = xs.end + top[xs.end..].iter().take_while(|&&v| v == 0).count();
    if bottom[left..right].contains(&255)
        || (bounds.y as usize..bounds.bottom() as usize)
            .any(|y| binary.at(left, y) != 0 || binary.at(right - 1, y) != 0)
    {
        return None;
    }
    let frame = Rect::new(left as u32, bounds.y, (right - left) as u32, bounds.height);
    let inside = frame_interior(binary, frame)?;
    // 上下で枠とみなした全走査線が左右の辺を結ぶこと。上下端に接した本文の横画を枠の厚みに含めない。
    if (bounds.y..inside.y)
        .chain(inside.bottom() as u32..bounds.bottom() as u32)
        .any(|y| binary.row(y as usize)[left..right].contains(&255))
    {
        return None;
    }
    if inside.x >= column.x || inside.right() <= column.right() {
        return None;
    }
    let result = Rect::new(column.x, inside.y, column.width, inside.height);
    // 枠から少なくとも一行離れた本文だけを対象にする。枠に接した横画は切り落とさない。
    let ys = result.y as usize..result.bottom() as usize;
    let blank = |y: usize| !binary.row(y)[xs.clone()].contains(&0);
    (blank(ys.start) && blank(ys.end - 1)).then_some(result)
}

#[cfg(test)]
mod tests;
