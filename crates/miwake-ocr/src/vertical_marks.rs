//! 縦書きの行の認識用の入力面。升目の右上にある句読点と、横長に回ったかぎかっこを認識用の字形に
//! 戻し、列の左右に余白を足す。

use std::ops::Range;

use miwake_core::Rect;

use crate::layout::ruby::{ink_bounds, own_ink};
use crate::plane::Plane;
use crate::profile::{fold, glyph_pitches};
use crate::result::Direction;

/// 列の左右に付ける余白の、本文のインクの幅に対する割合 (分子, 分母)。左右それぞれの値。
const SIDE_MARGIN: (usize, usize) = (1, 2);

#[derive(Clone, Copy)]
enum Mark {
    Dot,
    Bracket,
}

/// 升目の中で見つけた、認識用の字形に直す字と、そのインクの範囲。
#[derive(Clone, Copy)]
struct Found {
    mark: Mark,
    ink: Rect,
}

/// 行ごとのインク量を升目の周期で畳む。複数の字で繰り返す余白が最も揃う周期と位相を採る。
///
/// `rows` は列の幅 `width` の中の、行ごとのインクの数。位相は `rows` の先頭から数えた、升目の境の
/// 位置。インクの範囲が幅の 2 倍に満たない列と、字の間の余白がそろわない列は `None`。
pub(crate) fn grid(rows: &[usize], width: usize) -> Option<(usize, usize)> {
    let first = rows.iter().position(|&v| v > 0)?;
    let last = rows.iter().rposition(|&v| v > 0)?;
    if last - first < 2 * width {
        return None;
    }
    let mut best = None;
    let mut score = 0.0;
    for pitch in glyph_pitches(width) {
        let Some(fold) = fold(rows, first..last + 1, pitch, width / 2) else {
            continue;
        };
        // 谷の浅い周期は、字の間の余白が揃っていない。
        if fold.sharpness > score && fold.valley <= 1.8 * fold.mean {
            score = fold.sharpness;
            best = Some((pitch, fold.phase));
        }
    }
    best
}

fn classify(binary: &Plane, ink: Rect, frame: Rect, pitch: usize) -> Option<Mark> {
    let em = pitch as f64;
    let (w, h) = (f64::from(ink.width), f64::from(ink.height));
    let (cx, cy) = ink.center();
    if (0.07 * em..=0.46 * em).contains(&w)
        && (0.10 * em..=0.47 * em).contains(&h)
        && cx - f64::from(frame.x) >= 0.59 * f64::from(frame.width)
        && cy - f64::from(frame.y) <= 0.48 * em
    {
        return Some(Mark::Dot);
    }
    if w < 0.42 * em || h < 0.14 * em || h > 0.52 * em || w < 1.55 * h {
        return None;
    }
    // 右上または左下で交わる横棒と縦棒が、ともに輪郭の端まで連続する場合だけ回す。
    let xs = ink.x as usize..ink.right() as usize;
    let ys = ink.y as usize..ink.bottom() as usize;
    let bar = ys.clone().max_by_key(|&y| {
        binary.row(y)[xs.clone()]
            .iter()
            .filter(|&&v| v == 0)
            .count()
    })?;
    let leg = xs
        .clone()
        .max_by_key(|&x| ys.clone().filter(|&y| binary.at(x, y) == 0).count())?;
    let row_ink = binary.row(bar)[xs.clone()]
        .iter()
        .filter(|&&v| v == 0)
        .count();
    let col_ink = ys.clone().filter(|&y| binary.at(leg, y) == 0).count();
    let (x, y) = ((leg - xs.start) as f64 / w, (bar - ys.start) as f64 / h);
    (row_ink as f64 >= 0.77 * w
        && col_ink as f64 >= 0.78 * h
        && ((x >= 0.68 && y <= 0.35) || (x <= 0.32 && y >= 0.55)))
        .then_some(Mark::Bracket)
}

/// 元画像と出力の座標を分け、候補の外の余白と、ほかの字をそのまま残す。
///
/// 句読点は、升目の左下へ動かす。動かす量は、インクが升目からはみ出さない範囲に収める (升目の
/// 中ほどにある点や、左寄りの点を、升目の外へ出して欠けさせない)。
fn rewrite_cell(
    gray: &Plane,
    output: &mut Plane,
    line: Rect,
    frame: Rect,
    pitch: usize,
    found: Found,
) {
    let (x, y) = (frame.x as usize, frame.y as usize);
    let (w, h) = (frame.width as usize, frame.height as usize);
    let (left, top) = ((frame.x - line.x) as usize, (frame.y - line.y) as usize);
    let histogram = gray.histogram(x..x + w, y..y + h);
    let background = histogram
        .iter()
        .enumerate()
        .max_by_key(|(_, count)| *count)
        .expect("256 gray levels")
        .0 as u8;
    let stride = output.width;
    for row in output.data[top * stride..(top + h) * stride].chunks_exact_mut(stride) {
        row[left..left + w].fill(background);
    }
    let shift = (pitch as f64 * 0.55).round() as usize;
    let ink = found.ink;
    let shift_x = shift.min((ink.x - frame.x) as usize) as isize;
    let shift_y = shift.min((frame.bottom() - ink.bottom()) as usize) as isize;
    let center_x = (w as f64 - 1.0) / 2.0;
    let center_y = (pitch as f64 - 1.0) / 2.0;
    for sy in 0..h {
        for sx in 0..w {
            let (dx, dy) = match found.mark {
                Mark::Dot => (sx as isize - shift_x, sy as isize + shift_y),
                Mark::Bracket => (
                    (center_x + sy as f64 - center_y).round() as isize,
                    (top as f64 + center_y - sx as f64 + center_x).round() as isize - top as isize,
                ),
            };
            if (0..w as isize).contains(&dx) && (0..h as isize).contains(&dy) {
                output.data[(top + dy as usize) * stride + left + dx as usize] =
                    gray.at(x + sx, y + sy);
            }
        }
    }
}

/// 面の四方に足す画素の数。
#[derive(Clone, Copy, Default)]
struct Padding {
    left: usize,
    top: usize,
    right: usize,
    bottom: usize,
}

/// `source` の矩形 `rect` を写し、四方に `padding` の画素を `fill` で足した面。
fn padded(source: &Plane, rect: Rect, padding: Padding, fill: u8) -> Plane {
    let (x, y) = (rect.x as usize, rect.y as usize);
    let (w, h) = (rect.width as usize, rect.height as usize);
    let width = padding.left + w + padding.right;
    let mut data = vec![fill; width * (padding.top + h + padding.bottom)];
    let rows = data[padding.top * width..].chunks_exact_mut(width).take(h);
    for (row, out) in rows.enumerate() {
        out[padding.left..padding.left + w].copy_from_slice(&source.row(y + row)[x..x + w]);
    }
    Plane::from_vec(width, padding.top + h + padding.bottom, data)
}

/// 行の矩形 `rect` の地の色。二値の画像でインクでない画素の、最も多い値。インクしか無ければ白。
fn background(gray: &Plane, binary: &Plane, rect: Rect) -> u8 {
    let xs = rect.x as usize..rect.right() as usize;
    let mut histogram = [0usize; 256];
    for y in rect.y as usize..rect.bottom() as usize {
        let pixels = gray.row(y)[xs.clone()].iter();
        for (&value, &ink) in pixels.zip(&binary.row(y)[xs.clone()]) {
            histogram[value as usize] += usize::from(ink != 0);
        }
    }
    let (value, count) = histogram
        .iter()
        .enumerate()
        .max_by_key(|(_, count)| **count)
        .expect("256 gray levels");
    if *count == 0 { 255 } else { value as u8 }
}

/// 升目 `cell` (行の矩形 `rect` の上端からの行の範囲) の、列 `column` の幅の矩形。
fn frame(rect: Rect, column: Rect, cell: &Range<usize>) -> Rect {
    Rect::new(
        column.x,
        rect.y + cell.start as u32,
        column.width,
        cell.len() as u32,
    )
}

/// 升目ごとの、認識用の字形に直す字。
fn find(
    binary: &Plane,
    rect: Rect,
    column: Rect,
    cells: &[Range<usize>],
    pitch: usize,
) -> Vec<Option<Found>> {
    let found = |cell| {
        let frame = frame(rect, column, cell);
        let ink = ink_bounds(binary, frame);
        if ink.is_empty() {
            return None;
        }
        classify(binary, ink, frame, pitch).map(|mark| Found { mark, ink })
    };
    cells.iter().map(found).collect()
}

/// 行の矩形 `rect` を写し、升目ごとの字 `marks` を直した面。
fn rewrite_cells(
    gray: &Plane,
    rect: Rect,
    column: Rect,
    cells: &[Range<usize>],
    marks: &[Option<Found>],
    pitch: usize,
) -> Plane {
    let mut out = padded(gray, rect, Padding::default(), 0);
    for (cell, found) in cells.iter().zip(marks) {
        if let Some(found) = *found {
            rewrite_cell(
                gray,
                &mut out,
                rect,
                frame(rect, column, cell),
                pitch,
                found,
            );
        }
    }
    out
}

/// 縦書きの行 `rect` の、升目の右上にある句読点と、横長に回ったかぎかっこを、認識用の字形に直した面。
/// 直す字が無ければ `None`。
///
/// 行の矩形が字のすぐ外で終わっていると、端の升目が 1 字分に足りない。字は升目の中で動かすので、
/// 足りない行を地の色で補った升目の上で見分けて直す (補わないと、動かした句読点が面の外へ出て
/// 消え、かっこは升目の中心からずれた所で回る)。補った行は、その升目の字を直したときだけ面に残す。
/// 残した面は、矩形より上下に長い。
///
/// 升目に区切るのは、行の高さが列の幅の 3 倍以上あるときだけ (1 字の高さを決めるには、字の間が
/// 複数要る。字が 2 つの列は、字の中の空きを字の間と取り違えやすい)。字のすぐ外で終わる矩形は、
/// 行末の句読点の升目が欠けた分だけ短いので、その升目は 1 字分に数える。
pub(crate) fn normalize(gray: &Plane, binary: &Plane, rect: Rect) -> Option<Plane> {
    let column = ink_bounds(binary, rect);
    let (x, y, w, h) = (
        column.x as usize,
        rect.y as usize,
        column.width as usize,
        rect.height as usize,
    );
    // 非常に太い図や塗り面を字の列とみなさない。
    if !(8..=192).contains(&w) {
        return None;
    }
    let rows: Vec<_> = (y..y + h)
        .map(|cy| binary.row(cy)[x..x + w].iter().filter(|&&p| p == 0).count())
        .collect();
    let (pitch, phase) = grid(&rows, w)?;
    // 推定した境界のすぐそばに空行があるなら、字の画をまたがないようにそこへ寄せる。
    let radius = (pitch / 9).max(1);
    let cut = |center: usize| {
        (center.saturating_sub(radius)..=(center + radius).min(h))
            .min_by_key(|&cy| (rows.get(cy).copied().unwrap_or(0), cy.abs_diff(center)))
            .unwrap_or(h)
    };
    // 升目 (矩形の上端からの行の範囲)。
    let mut cells: Vec<Range<usize>> = Vec::new();
    let mut top = 0;
    for start in (phase..h).step_by(pitch).chain(std::iter::once(h)) {
        let end = if start == h { h } else { cut(start) };
        if end > top {
            cells.push(top..end);
            top = end;
        }
    }
    // インクのある端の升目が、1 字分に足りない行の数。
    let missing = |cell: &Range<usize>| {
        let inked = rows[cell.clone()].iter().any(|&n| n > 0);
        if inked {
            pitch.saturating_sub(cell.len())
        } else {
            0
        }
    };
    let (lead, tail) = match cells.as_slice() {
        [first, .., last] => (missing(first), missing(last)),
        _ => (0, 0),
    };
    if lead == 0 && tail == 0 {
        if h < 3 * w {
            return None;
        }
        let marks = find(binary, rect, column, &cells, pitch);
        let any = marks.iter().any(Option::is_some);
        return any.then(|| rewrite_cells(gray, rect, column, &cells, &marks, pitch));
    }
    // 端の升目を 1 字分に補った面。
    let padding = Padding {
        top: lead,
        bottom: tail,
        ..Padding::default()
    };
    let fill = background(gray, binary, rect);
    let (gray, binary) = (
        padded(gray, rect, padding, fill),
        padded(binary, rect, padding, 255),
    );
    let bounds = gray.bounds();
    let last = cells.len() - 1;
    for cell in &mut cells {
        *cell = cell.start + lead..cell.end + lead;
    }
    cells[0].start = 0;
    cells[last].end = gray.height;
    let column = Rect::new(column.x - rect.x, 0, column.width, bounds.height);
    let marks = find(&binary, bounds, column, &cells, pitch);
    // 行末の句読点の升目は、補った高さで数える
    let dot_at_the_end = matches!(marks[last], Some(found) if matches!(found.mark, Mark::Dot));
    let height = h + if dot_at_the_end { tail } else { 0 };
    if height < 3 * w || marks.iter().all(Option::is_none) {
        return None;
    }
    let plane = rewrite_cells(&gray, bounds, column, &cells, &marks, pitch);
    // 字を直さなかった端の升目は、補った行を落として、矩形の端に戻す。
    let top = if marks[0].is_some() { 0 } else { lead };
    let bottom = plane.height - if marks[last].is_some() { 0 } else { tail };
    let kept = Rect::new(0, top as u32, bounds.width, (bottom - top) as u32);
    Some(if kept == bounds {
        plane
    } else {
        padded(&plane, kept, Padding::default(), 0)
    })
}

/// 縦書きの行 `rect` の認識用の入力面。矩形の画素をそのまま読めばよいときは `None`。
///
/// 句読点とかっこを認識用の字形に直し ([`normalize`])、列の左右に地の色の余白を足す。余白は、
/// 本文のインク ([`own_ink`]) の幅の [`SIDE_MARGIN`] が、左右それぞれに付くまで足す。矩形の中で
/// 本文の外側にある幅 (検出の枠の余白、同じ枠に入ったルビ) は、その分だけ足さない。行を 90° 回した
/// 入力では、行の上下の余白になる。余白の無い行は、行の端の句読点を読み落としやすい。
///
/// 面は、矩形の中の画素だけで決まる。本文の幅も、矩形の外の画素を見ずに決める (隣の列のインクが
/// 矩形のすぐ外にあるかどうかで、余白の幅を変えない)。
pub(crate) fn line_plane(gray: &Plane, binary: &Plane, rect: Rect) -> Option<Plane> {
    let marks = normalize(gray, binary, rect);
    let inside = padded(binary, rect, Padding::default(), 255);
    let body = own_ink(&inside, inside.bounds(), Direction::Vertical);
    if body.is_empty() {
        return marks;
    }
    let wanted = body.width as usize * SIDE_MARGIN.0 / SIDE_MARGIN.1;
    let short = |room: u64| wanted.saturating_sub(room as usize);
    let padding = Padding {
        left: short(u64::from(body.x)),
        right: short(inside.bounds().right() - body.right()),
        ..Padding::default()
    };
    if padding.left == 0 && padding.right == 0 {
        return marks;
    }
    let fill = background(gray, binary, rect);
    Some(match marks {
        Some(plane) => padded(&plane, plane.bounds(), padding, fill),
        None => padded(gray, rect, padding, fill),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 升目の中の字。
    #[derive(Clone, Copy)]
    enum Glyph {
        /// 升目を埋める字
        Full,
        /// 縦書き用の字形の句読点 (升目の右上)
        Dot,
        /// 横書きの位置の句読点 (升目の左下)
        Low,
        /// 縦書き用の字形の始めかぎかっこ (升目の下半分にある横長の字。右上に角)
        Bracket,
    }
    use Glyph::{Bracket, Dot, Full, Low};

    /// 幅 20、升目の高さ 20 の縦書きの列を、幅 `width` の面の `left` から描く。升目の境は 20 行ごと。
    fn column_at(glyphs: &[Glyph], width: usize, left: usize, paper: u8, ink: u8) -> Plane {
        let mut p = Plane::from_vec(
            width,
            20 * glyphs.len(),
            vec![paper; width * 20 * glyphs.len()],
        );
        let mut fill = |cell: usize, xs: Range<usize>, ys: Range<usize>| {
            for y in ys {
                let row = (cell * 20 + y) * width + left;
                p.data[row + xs.start..row + xs.end].fill(ink);
            }
        };
        for (cell, glyph) in glyphs.iter().enumerate() {
            match glyph {
                Full => fill(cell, 1..19, 2..19),
                Dot => fill(cell, 14..18, 2..6),
                Low => fill(cell, 2..6, 13..17),
                Bracket => {
                    fill(cell, 3..17, 10..12);
                    fill(cell, 15..17, 10..18);
                }
            }
        }
        p
    }

    /// 明るい地 (245) に暗い字 (15) の、幅 20 の列。
    fn column(glyphs: &[Glyph]) -> Plane {
        column_at(glyphs, 20, 0, 245, 15)
    }

    /// 暗い画素をインクにした二値の面。
    fn mask(p: &Plane) -> Plane {
        p.map(|v| if v < 128 { 0 } else { 255 })
    }

    fn count(p: &Plane, value: u8) -> usize {
        p.data.iter().filter(|&&v| v == value).count()
    }

    #[test]
    fn a_vertical_dot_moves_to_the_horizontal_position_only_on_the_model_input() {
        let image = column(&[Full, Full, Full, Dot, Full, Full]);
        let changed = normalize(&image, &mask(&image), image.bounds()).unwrap();
        assert_eq!((changed.width, changed.height), (20, 120));
        assert_eq!(changed.at(15, 63), 245);
        assert_eq!(image.at(15, 63), 15);
        assert_eq!(changed.at(4, 74), 15);
        assert_eq!(&changed.data[..20 * 60], &image.data[..20 * 60]);
        let stacked = column(&[Full, Full, Full, Low, Full, Full]);
        assert!(normalize(&stacked, &mask(&stacked), stacked.bounds()).is_none());
    }

    #[test]
    fn marks_in_end_cells_cut_by_the_rect_are_rewritten_in_whole_cells() {
        // 行頭の始めかぎかっこと、行末の句点。ページの高さの列では、どちらの升目も 1 字分ある
        let image = column(&[Bracket, Full, Full, Full, Full, Dot]);
        let binary = mask(&image);
        let whole = normalize(&image, &binary, image.bounds()).unwrap();
        assert_eq!((whole.width, whole.height), (20, 120));
        // かっこは升目の中心で回り (縦の画が 3〜16 行目)、句点は左下へ動く。画素は欠けない
        assert_eq!((whole.at(4, 10), whole.at(10, 5)), (245, 15));
        assert_eq!((whole.at(15, 103), whole.at(4, 114)), (245, 15));
        assert_eq!(count(&whole, 15), count(&image, 15));
        // 矩形を字のインクぎりぎりにすると、端の升目は 10 行と 6 行しか無い。足りない行を補って、
        // ページの高さの列と同じ面にする (補わないと、かっこは半分が、句点は全部が面の外へ出る)
        let ink = ink_bounds(&binary, image.bounds());
        assert_eq!((ink.y, ink.bottom()), (10, 106));
        let tight = Rect::new(0, ink.y, 20, ink.height);
        let cut = normalize(&image, &binary, tight).unwrap();
        assert_eq!((cut.width, cut.height), (20, 120));
        assert_eq!(cut.data, whole.data);
        // 升目に 2 行だけ足りないときも、動かした句点 (升目の 15〜18 行目) が欠けない
        let mut lower = column(&[Full, Full, Full, Full, Full, Dot]);
        lower.data[100 * 20..].fill(245);
        for y in 104..108 {
            lower.data[y * 20 + 14..y * 20 + 18].fill(15);
        }
        let short = normalize(&lower, &mask(&lower), Rect::new(0, 0, 20, 118)).unwrap();
        assert_eq!((short.height, short.at(4, 118)), (120, 15));
        assert_eq!(count(&short, 15), count(&lower, 15));
        // 地の色は、矩形のインクでない画素から決める (暗い地に明るい字でも、地の色で補う)
        let dark = column_at(&[Bracket, Full, Full, Full, Full, Dot], 20, 0, 20, 235);
        let light_ink = dark.map(|v| if v > 128 { 0 } else { 255 });
        let cut = normalize(&dark, &light_ink, tight).unwrap();
        assert_eq!(
            (cut.height, count(&cut, 20) + count(&cut, 235)),
            (120, 20 * 120)
        );
        assert_eq!(count(&cut, 235), count(&dark, 235));
    }

    #[test]
    fn end_cells_without_a_mark_keep_the_rows_of_the_rect() {
        // 直す字は 4 つ目の升目だけ。両端の升目は 18 行と 19 行で 1 字分に足りないが、面は矩形のまま
        let image = column(&[Full, Full, Full, Dot, Full, Full]);
        let binary = mask(&image);
        let whole = normalize(&image, &binary, image.bounds()).unwrap();
        let ink = ink_bounds(&binary, image.bounds());
        assert_eq!((ink.y, ink.bottom()), (2, 119));
        let cut = normalize(&image, &binary, Rect::new(0, ink.y, 20, ink.height)).unwrap();
        assert_eq!((cut.width, cut.height), (20, 117));
        assert_eq!(&cut.data[..], &whole.data[2 * 20..119 * 20]);
        // 端の升目の字は、1 字分の升目の中の位置で見分ける。行頭の升目の右下にある小さい字は、
        // 矩形がそのすぐ上から始まっていても、升目の右上の句読点としない
        let mut low = column(&[Full; 6]);
        low.data[..20 * 20].fill(245);
        for y in 12..16 {
            low.data[y * 20 + 14..y * 20 + 18].fill(15);
        }
        assert!(normalize(&low, &mask(&low), Rect::new(0, 12, 20, 108)).is_none());
    }

    #[test]
    fn three_cells_are_enough_when_the_rect_ends_at_the_ink() {
        // 2 字と句点の列。矩形がインクぎりぎりだと、高さは幅の 3 倍に足りない (44 < 54)。字のある
        // 升目が 3 つあるので、升目に区切って句点を動かす
        let image = column(&[Full, Full, Dot]);
        let binary = mask(&image);
        let ink = ink_bounds(&binary, image.bounds());
        assert_eq!((ink.y, ink.height, ink.width), (2, 44, 18));
        let cut = normalize(&image, &binary, Rect::new(0, 2, 20, 44)).unwrap();
        assert_eq!((cut.height, cut.at(15, 41), cut.at(4, 52)), (58, 245, 15));
        assert_eq!(count(&cut, 15), count(&image, 15));
        // 1 字と句点の列は、字の間が 1 つしか無いので、区切らない
        let two = column(&[Full, Dot]);
        assert!(normalize(&two, &mask(&two), two.bounds()).is_none());
    }

    #[test]
    fn a_column_shorter_than_three_widths_is_not_cut_into_cells() {
        // かっこと 2 字の列。ページの高さの矩形 (幅の 3 倍以上) なら区切る。字に詰めた矩形は高さが
        // 足りず、行末に句読点も無いので、区切らない (字が少ない列は、字の中の空きを字の間と
        // 取り違えやすく、離れた画をかっこと見て回してしまう)
        let image = column(&[Bracket, Full, Full]);
        let binary = mask(&image);
        assert!(normalize(&image, &binary, image.bounds()).is_some());
        let ink = ink_bounds(&binary, image.bounds());
        assert_eq!((ink.y, ink.height), (10, 49));
        assert!(normalize(&image, &binary, Rect::new(0, 10, 20, 49)).is_none());
        // 升目が欠けていない列も同じ。字送り 17 の 3 字 (高さ 51) は、幅 18 の 3 倍に足りない
        let mut image = Plane::from_vec(20, 51, vec![245; 20 * 51]);
        for (xs, ys) in [(1..19, 2..16), (14..18, 19..23), (1..19, 36..50)] {
            for y in ys {
                image.data[y * 20 + xs.start..y * 20 + xs.end].fill(15);
            }
        }
        assert!(normalize(&image, &mask(&image), image.bounds()).is_none());
    }

    #[test]
    fn a_dot_stays_inside_its_cell_when_it_moves() {
        // 升目の中ほど (7〜10 行目) にある点。0.55 字分 (11 行) 下げると升目を 2 行はみ出すので、
        // 升目の下端までにする
        let mut image = column(&[Full; 6]);
        image.data[100 * 20..].fill(245);
        for y in 107..111 {
            image.data[y * 20 + 14..y * 20 + 18].fill(15);
        }
        let moved = normalize(&image, &mask(&image), image.bounds()).unwrap();
        assert_eq!(
            (moved.height, moved.at(4, 116), moved.at(4, 119)),
            (120, 15, 15)
        );
        assert_eq!(count(&moved, 15), count(&image, 15));
        // 升目の左から 10 列目に始まる点。左へは 10 列だけ動かす
        let mut image = column(&[Full; 6]);
        image.data[100 * 20..].fill(245);
        for y in 102..106 {
            image.data[y * 20 + 11..y * 20 + 15].fill(15);
        }
        let moved = normalize(&image, &mask(&image), image.bounds()).unwrap();
        assert_eq!(
            (moved.at(1, 114), moved.at(4, 114), moved.at(5, 114)),
            (15, 15, 245)
        );
        assert_eq!(count(&moved, 15), count(&image, 15));
    }

    #[test]
    fn the_plane_does_not_depend_on_pixels_outside_the_rect() {
        // 矩形の左端 (x = 9) に細い画がある列。矩形のすぐ外 (x = 8) にインクがあっても無くても、
        // 同じ面になる
        let mut inside = column_at(&[Full; 6], 40, 10, 245, 15);
        for y in 30..50 {
            inside.data[y * 40 + 9] = 15;
        }
        let mut outside = inside.clone();
        for y in 30..50 {
            outside.data[y * 40 + 8] = 15;
            outside.data[y * 40 + 32] = 15;
        }
        let rect = Rect::new(9, 0, 22, 120);
        let plane = line_plane(&inside, &mask(&inside), rect).unwrap();
        assert_eq!(plane.width, 22 + 10 + 8);
        let other = line_plane(&outside, &mask(&outside), rect).unwrap();
        assert_eq!((other.width, &other.data), (plane.width, &plane.data));
    }

    #[test]
    fn a_vertical_line_gets_side_margins_of_half_the_body_width() {
        // インクぎりぎりの列 (幅 18)。左右に 9 画素ずつ、地の色の余白が付く
        let image = column(&[Full; 6]);
        let binary = mask(&image);
        let plane = line_plane(&image, &binary, Rect::new(1, 0, 18, 120)).unwrap();
        assert_eq!((plane.width, plane.height), (36, 120));
        for y in 0..120 {
            let row = plane.row(y);
            assert!(row[..9].iter().chain(&row[27..]).all(|&v| v == 245));
            assert_eq!(&row[9..27], &image.row(y)[1..19]);
        }
        // 矩形の中の余白の分は足さない (左右に 1 画素ずつある矩形、左にだけある矩形)
        let plane = line_plane(&image, &binary, image.bounds()).unwrap();
        assert_eq!(
            (plane.width, plane.row(50)[8..28] == *image.row(50)),
            (36, true)
        );
        let plane = line_plane(&image, &binary, Rect::new(0, 0, 19, 120)).unwrap();
        assert_eq!(
            (plane.width, plane.row(50)[8..27] == image.row(50)[..19]),
            (36, true)
        );
        // 余白が足りている矩形は、面を作らない。直す字があれば、矩形と同じ幅の面になる
        let wide = column_at(&[Full; 6], 40, 10, 245, 15);
        assert!(line_plane(&wide, &mask(&wide), wide.bounds()).is_none());
        let wide = column_at(&[Full, Full, Dot, Full, Full, Full], 40, 10, 245, 15);
        let plane = line_plane(&wide, &mask(&wide), wide.bounds()).unwrap();
        assert_eq!((plane.width, plane.height, plane.at(14, 54)), (40, 120, 15));
        // 直した字と余白は、同じ面に入る
        let marked = column(&[Full, Full, Dot, Full, Full, Full]);
        let plane = line_plane(&marked, &mask(&marked), Rect::new(1, 0, 18, 120)).unwrap();
        assert_eq!(
            (plane.width, plane.at(9 + 3, 54), plane.at(9 + 14, 43)),
            (36, 15, 245)
        );
        // 暗い地に明るい字の列は、暗い地の色で足す
        let dark = column_at(&[Full; 6], 20, 0, 20, 235);
        let light_ink = dark.map(|v| if v > 128 { 0 } else { 255 });
        let plane = line_plane(&dark, &light_ink, Rect::new(1, 0, 18, 120)).unwrap();
        assert_eq!(
            (plane.width, plane.at(0, 50), plane.at(35, 50)),
            (36, 20, 20)
        );
        // インクの無い矩形は、面を作らない
        assert!(line_plane(&image, &binary, Rect::new(0, 0, 1, 120)).is_none());
    }

    #[test]
    fn side_margins_are_measured_from_the_body_not_from_a_ruby_in_the_same_rect() {
        // 本文 (幅 18) の右に、ルビ (幅 8) が同じ矩形に入っている。余白は本文の幅の半分 (9) で、
        // 右はルビの分の幅があるので足さない
        let mut image = column_at(&[Full; 6], 30, 0, 245, 15);
        for y in 24..76 {
            image.data[y * 30 + 21..y * 30 + 29].fill(15);
        }
        let binary = mask(&image);
        let body = own_ink(&binary, image.bounds(), Direction::Vertical);
        assert_eq!((body.x, body.width), (1, 18));
        let plane = line_plane(&image, &binary, image.bounds()).unwrap();
        assert_eq!((plane.width, plane.height), (38, 120));
        for y in 0..120 {
            assert!(plane.row(y)[..8].iter().all(|&v| v == 245));
            assert_eq!(&plane.row(y)[8..], image.row(y));
        }
    }

    #[test]
    fn horizontal_strokes_without_a_corner_are_not_brackets() {
        let mut p = Plane::from_vec(24, 24, vec![255; 24 * 24]);
        p.data[16 * 24 + 3..16 * 24 + 22].fill(0);
        assert!(classify(&p, ink_bounds(&p, p.bounds()), p.bounds(), 24).is_none());
        for y in 16..23 {
            p.data[y * 24 + 21] = 0;
        }
        assert!(matches!(
            classify(&p, ink_bounds(&p, p.bounds()), p.bounds(), 24),
            Some(Mark::Bracket)
        ));
    }
}
