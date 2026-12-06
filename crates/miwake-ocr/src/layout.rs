//! 行の検出。書字方向の判定、横書きの行 (射影、なければ連結成分)、縦書きの列、ルビの分離、1 字の
//! 画の併合、小さな記号の枠、左右の余白の切り詰め。
//!
//! 二値の画像は 0 が前景 (文字)、255 が背景。規則と定数は旧エンジンと同じ。

use miwake_core::{Image, Rect, Result};
use miwake_ops::components::{Connectivity, connected_components};

use crate::binarize::has_multiple_text_rows;
use crate::diagnostics::{LayoutInfo, LineMethod, Orientation, OrientationInfo, RubySplit};
use crate::plane::Plane;
use crate::result::Direction;

/// 縦書きを採るページの縦横比 (高さ ÷ 幅) の下限。
const VERTICAL_ASPECT: f32 = 1.5;
/// 1 字しか入らない枠の縦横比の上限 (幅 ÷ 高さと、その逆)。
const GLYPH_FRAME_ASPECT: f32 = 2.0;
/// 1 字の画をまとめるときに、インクが枠の高さに占める割合の下限。
const GLYPH_INK_COVERAGE: f32 = 0.4;
/// 枠の高さに対してこれ以下の高さのインクは、文字ではなく句読点などの記号。
const TINY_MARK_COVERAGE: f32 = 0.20;

/// 認識する行の候補。
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Candidate {
    pub rect: Rect,
    pub direction: Direction,
    pub ruby: Vec<Rect>,
    /// A locally normalized line when the page grayscale does not separate its ink.
    pub normalized: Option<Plane>,
}

/// 行の検出の結果。
pub(crate) struct Lines {
    pub orientation: OrientationInfo,
    pub layout: LayoutInfo,
    pub candidates: Vec<Candidate>,
}

/// 二値の画像から行を検出する。`ruby_separation` なら、行の上 (縦書きでは右) の小さな成分を
/// ルビとして本文から分ける。
pub(crate) fn detect_lines(binary: &Plane, ruby_separation: bool) -> Result<Lines> {
    let (width, height) = (binary.width as u32, binary.height as u32);
    let (row_sharpness, column_sharpness, detected) = detect_orientation(binary);
    // 縦長でないページを縦書きとして読むと、行を 90° 回して壊す。1 字の画像では射影の比べ合いが
    // 当てにならないので、縦書きは縦長のページに限る
    let looks_vertical = looks_vertical(width, height);
    let used = if detected == Orientation::Vertical && !looks_vertical {
        Orientation::Horizontal
    } else {
        detected
    };
    let orientation = OrientationInfo {
        row_sharpness,
        column_sharpness,
        detected,
        looks_vertical,
        used,
    };
    let vertical = used == Orientation::Vertical;

    // 連結成分のマスク (前景が 255)。要るときだけ作る
    let mut ink: Option<Image> = None;
    let mut ink_mask = || -> Result<Image> {
        if ink.is_none() {
            ink = Some(binary.map(|v| if v == 0 { 255 } else { 0 }).to_image()?);
        }
        Ok(ink.clone().expect("the mask was just made"))
    };

    // 横書きは射影を先に使い、行が見つからないときだけ連結成分を使う (連結成分は、上下に離れた画を
    // 持つ字 (ニ、三) を別の行に分けてしまう)
    let (method, detected_rects) = if vertical {
        (LineMethod::Columns, columns(binary))
    } else {
        let lines = lines_by_projection(binary);
        if lines.is_empty() {
            (LineMethod::Components, lines_by_components(&ink_mask()?)?)
        } else {
            (LineMethod::Projection, lines)
        }
    };

    let (after_ruby, ruby) = if ruby_separation {
        let mask = if detected_rects.is_empty() {
            None
        } else {
            Some(ink_mask()?)
        };
        let mut splits = Vec::with_capacity(detected_rects.len());
        for rect in &detected_rects {
            let mask = mask.as_ref().expect("made when there are lines");
            splits.push(separate_ruby(mask, rect, vertical)?);
        }
        (splits.iter().map(|s| s.body).collect(), Some(splits))
    } else {
        (detected_rects.clone(), None)
    };

    let after_merge = merge_strokes_of_one_glyph(after_ruby.clone(), width, height, binary);
    let merged_strokes = after_merge != after_ruby;
    let after_tiny_mark = keep_frame_for_tiny_mark(after_merge.clone(), width, height);
    let tiny_mark_frame = after_tiny_mark != after_merge;
    // 横書きの経路 (Mixed を含む) は、行の左右の余白を切り詰める
    let lines = if vertical {
        after_tiny_mark.clone()
    } else {
        trim_horizontal_margins(binary, after_tiny_mark.clone())
    };
    let trimmed = after_tiny_mark
        .iter()
        .zip(&lines)
        .map(|(a, b)| a != b)
        .collect();

    let direction = if vertical {
        Direction::Vertical
    } else {
        Direction::Horizontal
    };
    // ルビは、検出した i 番目の行のものを最後の i 番目の行に付ける (旧エンジンと同じ。行をまとめた
    // ときは後の行のルビが落ちる。後で直す)
    let candidates = lines
        .iter()
        .enumerate()
        .map(|(i, &rect)| Candidate {
            rect,
            direction,
            normalized: None,
            ruby: ruby
                .as_ref()
                .and_then(|splits| splits.get(i))
                .map(|s| s.ruby.clone())
                .unwrap_or_default(),
        })
        .collect();

    Ok(Lines {
        orientation,
        layout: LayoutInfo {
            method,
            detected: detected_rects,
            ruby,
            after_ruby,
            merged_strokes,
            after_merge,
            tiny_mark_frame,
            after_tiny_mark,
            trimmed,
            lines,
        },
        candidates,
    })
}

/// ページが縦長 (高さが幅の [`VERTICAL_ASPECT`] 倍以上) か。
fn looks_vertical(width: u32, height: u32) -> bool {
    height as f32 >= width as f32 * VERTICAL_ASPECT
}

/// 射影の鋭さ (分散 ÷ 平均²)。山と谷がはっきりしているほど大きい。
fn profile_sharpness(profile: &[f64]) -> f64 {
    if profile.is_empty() {
        return 0.0;
    }
    let n = profile.len() as f64;
    let mean = profile.iter().sum::<f64>() / n;
    if mean < 1e-9 {
        return 0.0;
    }
    let variance = profile.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / n;
    variance / (mean * mean)
}

/// 行ごと・列ごとの前景の数の鋭さと、それを比べた書字方向。行の方が 1.5 倍より鋭ければ横書き、
/// 0.67 倍未満なら縦書き、その間は Mixed。
fn detect_orientation(binary: &Plane) -> (f64, f64, Orientation) {
    let (h, w) = (binary.height, binary.width);
    if h == 0 || w == 0 {
        return (0.0, 0.0, Orientation::Horizontal);
    }
    let rows: Vec<f64> = (0..h)
        .map(|y| binary.row(y).iter().filter(|&&v| v == 0).count() as f64)
        .collect();
    let mut counts = vec![0usize; w];
    for y in 0..h {
        for (count, &v) in counts.iter_mut().zip(binary.row(y)) {
            *count += usize::from(v == 0);
        }
    }
    let columns: Vec<f64> = counts.into_iter().map(|c| c as f64).collect();
    let row_sharpness = profile_sharpness(&rows);
    let column_sharpness = profile_sharpness(&columns);
    if column_sharpness < 1e-9 && row_sharpness < 1e-9 {
        return (row_sharpness, column_sharpness, Orientation::Horizontal);
    }
    let ratio = if column_sharpness < 1e-9 {
        f64::INFINITY
    } else {
        row_sharpness / column_sharpness
    };
    let orientation = if ratio > 1.5 {
        Orientation::Horizontal
    } else if ratio < 0.67 {
        Orientation::Vertical
    } else {
        Orientation::Mixed
    };
    (row_sharpness, column_sharpness, orientation)
}

/// 行ごとの射影で横書きの行を探す。前景が幅の 1% 以上ある行の連なり (高さ 2 以上) が 1 行。
/// 検出した行の高さの中央値の半分 (ページの高さの 1/50 を超えない、2 以上) より低い行は捨てる。
fn lines_by_projection(binary: &Plane) -> Vec<Rect> {
    let (h, w) = (binary.height, binary.width);
    if h == 0 || w == 0 {
        return Vec::new();
    }
    let minimum = (w as f32 * 0.01).max(1.0) as usize;
    let mut lines = Vec::new();
    let mut start = None;
    // 最後に背景の行を 1 つ足して、下端まで続く行も同じ分岐で閉じる
    for y in 0..=h {
        let ink = y < h
            && binary
                .row(y)
                .iter()
                .filter(|&&v| v == 0)
                .take(minimum)
                .count()
                >= minimum;
        if ink {
            start.get_or_insert(y);
        } else if let Some(top) = start.take() {
            let line_height = y - top;
            if line_height >= 2 {
                lines.push(Rect::new(0, top as u32, w as u32, line_height as u32));
            }
        }
    }
    if !lines.is_empty() {
        let mut heights: Vec<u32> = lines.iter().map(|r| r.height).collect();
        let middle = heights.len() / 2;
        let median = *heights.select_nth_unstable(middle).1;
        let minimum = (h / 50).max(2).min((median as usize / 2).max(2));
        lines.retain(|r| r.height as usize >= minimum);
    }
    lines
}

/// 連結成分 (8 近傍) を縦の重なりで行にまとめる。`ink` は前景が 0 でないマスク。
///
/// 外接矩形の面積がページの 1/10000 (16 以上) 未満か、半分を超える成分は捨てる。成分を上から順に、
/// 縦の重なりが低い方の高さの半分以上ある最初の行に足し、無ければ新しい行にする。
fn lines_by_components(ink: &Image) -> Result<Vec<Rect>> {
    let labels = connected_components(ink, Connectivity::Eight)?;
    let total = ink.width() as u64 * ink.height() as u64;
    let min_area = (total / 10000).max(16);
    let max_area = total / 2;
    let mut components: Vec<Rect> = labels
        .components()
        .iter()
        .map(|c| c.bounds)
        .filter(|b| (min_area..=max_area).contains(&b.area()))
        .collect();
    // 番号は最も上の画素の行の順なので、すでに上から並んでいる
    components.sort_by_key(|b| b.y);

    // (左, 上, 右, 下)。右と下は含まない
    let mut lines: Vec<(u32, u32, u32, u32)> = Vec::new();
    for c in &components {
        let (top, bottom) = (c.y, c.y + c.height);
        let (left, right) = (c.x, c.x + c.width);
        let mut merged = false;
        for line in &mut lines {
            let (_, line_top, _, line_bottom) = *line;
            let overlap_start = top.max(line_top);
            let overlap_end = bottom.min(line_bottom);
            if overlap_end > overlap_start {
                let overlap = overlap_end - overlap_start;
                let lower = (line_bottom - line_top).min(bottom - top);
                if lower > 0 && overlap * 2 >= lower {
                    line.0 = line.0.min(left);
                    line.1 = line.1.min(top);
                    line.2 = line.2.max(right);
                    line.3 = line.3.max(bottom);
                    merged = true;
                    break;
                }
            }
        }
        if !merged {
            lines.push((left, top, right, bottom));
        }
    }
    let mut rects: Vec<Rect> = lines
        .into_iter()
        .map(|(l, t, r, b)| Rect::new(l, t, r - l, b - t))
        .collect();
    rects.sort_by_key(|r| r.y);
    Ok(rects)
}

/// 列ごとの射影で縦書きの列を探す。前景が高さの 1% 以上ある列の連なり (幅がページの 1/50 以上、
/// 2 以上) が 1 列。右の列から並べる。
fn columns(binary: &Plane) -> Vec<Rect> {
    let (h, w) = (binary.height, binary.width);
    if h == 0 || w == 0 {
        return Vec::new();
    }
    let minimum = (h as f64 * 0.01).max(1.0) as usize;
    let min_width = (w / 50).max(2);
    let mut counts = vec![0usize; w];
    for y in 0..h {
        for (count, &v) in counts.iter_mut().zip(binary.row(y)) {
            *count += usize::from(v == 0);
        }
    }
    let mut spans = Vec::new();
    let mut start = None;
    for (x, &count) in counts.iter().enumerate() {
        if count >= minimum {
            start.get_or_insert(x);
        } else if let Some(left) = start.take()
            && x - left >= min_width
        {
            spans.push((left, x - left));
        }
    }
    if let Some(left) = start
        && w - left >= min_width
    {
        spans.push((left, w - left));
    }
    let mut rects: Vec<Rect> = spans
        .into_iter()
        .map(|(x, width)| Rect::new(x as u32, 0, width as u32, h as u32))
        .collect();
    rects.sort_by_key(|r| std::cmp::Reverse(r.x));
    rects
}

/// 行の中の連結成分 (8 近傍) のうち、高さが中央値の 65% 以下で、行の中心より上 (縦書きでは右) に
/// あるものをルビとし、残りの外接矩形を本文にする。`ink` は前景が 0 でないページのマスク。
///
/// 成分が無いか、すべてルビなら、本文は行の矩形のまま。ルビは成分の番号の順。
fn separate_ruby(ink: &Image, line: &Rect, vertical: bool) -> Result<RubySplit> {
    let x0 = line.x.min(ink.width());
    let y0 = line.y.min(ink.height());
    let x1 = line.x.saturating_add(line.width).min(ink.width());
    let y1 = line.y.saturating_add(line.height).min(ink.height());
    let (crop_w, crop_h) = (x1 - x0, y1 - y0);
    let unchanged = RubySplit {
        body: *line,
        ruby: Vec::new(),
    };
    if crop_w == 0 || crop_h == 0 {
        return Ok(unchanged);
    }
    let labels = connected_components(
        &ink.crop(Rect::new(x0, y0, crop_w, crop_h))?,
        Connectivity::Eight,
    )?;
    if labels.is_empty() {
        return Ok(unchanged);
    }
    let mut heights: Vec<u32> = labels
        .components()
        .iter()
        .map(|c| c.bounds.height)
        .collect();
    heights.sort_unstable();
    let median = heights[heights.len() / 2];
    let threshold = (median as f64 * 0.65) as u32;
    let (center_x, center_y) = (crop_w / 2, crop_h / 2);

    let mut ruby = Vec::new();
    // (左, 上, 右, 下)。右と下を含む
    let mut body: Option<(u32, u32, u32, u32)> = None;
    for c in labels.components() {
        let b = c.bounds;
        let (left, top) = (b.x, b.y);
        let (right, bottom) = (b.x + b.width - 1, b.y + b.height - 1);
        let small = b.height <= threshold;
        let outside = if vertical {
            (left + right) / 2 > center_x
        } else {
            (top + bottom) / 2 < center_y
        };
        if small && outside {
            ruby.push(Rect::new(left + x0, top + y0, b.width, b.height));
        } else {
            body = Some(match body {
                None => (left, top, right, bottom),
                Some((l, t, r, bt)) => (l.min(left), t.min(top), r.max(right), bt.max(bottom)),
            });
        }
    }
    let body = match body {
        Some((l, t, r, b)) => Rect::new(l + x0, t + y0, r - l + 1, b - t + 1),
        None => *line,
    };
    Ok(RubySplit { body, ruby })
}

/// 1 字の、離れた画 (う、こ、き) の行を 1 つにまとめる。
///
/// 行が 2〜4 個で、文字の行が複数あるページではなく、ページが 1 字の枠 (縦横比が 1/2〜2) で、
/// 行をまとめた高さがページの高さの 4 割以上なら、すべての行の外接矩形を 1 行にする。
fn merge_strokes_of_one_glyph(
    rects: Vec<Rect>,
    width: u32,
    height: u32,
    binary: &Plane,
) -> Vec<Rect> {
    if !(2..=4).contains(&rects.len()) || height == 0 || has_multiple_text_rows(binary, 0, false) {
        return rects;
    }
    let aspect = width as f32 / height as f32;
    if !(1.0 / GLYPH_FRAME_ASPECT..=GLYPH_FRAME_ASPECT).contains(&aspect) {
        return rects;
    }
    let top = rects.iter().map(|r| r.y).min().unwrap_or(0);
    let bottom = rects.iter().map(|r| r.y + r.height).max().unwrap_or(0);
    let left = rects.iter().map(|r| r.x).min().unwrap_or(0);
    let right = rects.iter().map(|r| r.x + r.width).max().unwrap_or(0);
    if (bottom - top) as f32 / height as f32 >= GLYPH_INK_COVERAGE {
        vec![Rect::new(left, top, right - left, bottom - top)]
    } else {
        rects
    }
}

/// 1 字の枠の中の 1 行が小さな記号 (高さが枠の 2 割以下) なら、行の高さを枠の高さにする。
///
/// 句読点のインクだけを切り出して入力の高さに引き伸ばすと、文字に見えてしまう (`.` が `a`)。
/// 枠を残すと、記号の小ささと位置が残る。
fn keep_frame_for_tiny_mark(rects: Vec<Rect>, width: u32, height: u32) -> Vec<Rect> {
    if rects.len() != 1 || height == 0 {
        return rects;
    }
    let aspect = width as f32 / height as f32;
    if !(1.0 / GLYPH_FRAME_ASPECT..=GLYPH_FRAME_ASPECT).contains(&aspect) {
        return rects;
    }
    let r = rects[0];
    if r.height as f32 / height as f32 <= TINY_MARK_COVERAGE {
        vec![Rect::new(r.x, 0, r.width, height)]
    } else {
        rects
    }
}

/// 横書きの行の左右の余白を切り詰める。射影の行はページの幅いっぱいなので、そのまま縮尺すると
/// 短い行が入力の最大の幅に押し込まれる。
///
/// インクの左右に行の高さの 1/4 (1 以上) を残し、捨てる幅が行の高さの 2 倍を超えるときだけ
/// 切り詰める。1 字の枠 (行が 1 つで、ページの幅が高さの 2 倍以下) はそのまま。
fn trim_horizontal_margins(binary: &Plane, mut rects: Vec<Rect>) -> Vec<Rect> {
    let (height, width) = (binary.height, binary.width);
    if rects.len() == 1 && width as f64 <= height as f64 * GLYPH_FRAME_ASPECT as f64 {
        return rects;
    }
    for rect in &mut rects {
        let x0 = (rect.x as usize).min(width);
        let x1 = (rect.x.saturating_add(rect.width) as usize).min(width);
        let y0 = (rect.y as usize).min(height);
        let y1 = (rect.y.saturating_add(rect.height) as usize).min(height);
        let mut left = x1;
        let mut right = x0;
        for y in y0..y1 {
            let row = &binary.row(y)[x0..x1];
            if let Some(first) = row.iter().position(|&v| v == 0) {
                left = left.min(x0 + first);
                let last = row.iter().rposition(|&v| v == 0).expect("found one");
                right = right.max(x0 + last + 1);
            }
        }
        if left < right {
            let pad = (rect.height as usize / 4).max(1);
            let left = left.saturating_sub(pad).max(x0);
            let right = right.saturating_add(pad).min(x1);
            if x1 - x0 - (right - left) > rect.height as usize * 2 {
                rect.x = left as u32;
                rect.width = (right - left) as u32;
            }
        }
    }
    rects
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::plane;

    /// 255 の地に、`ink(x, y)` が真の画素を 0 にした二値の画像。
    fn binary(w: usize, h: usize, ink: impl Fn(usize, usize) -> bool) -> Plane {
        plane(w, h, |x, y| if ink(x, y) { 0 } else { 255 })
    }

    fn mask(p: &Plane) -> Image {
        p.map(|v| if v == 0 { 255 } else { 0 }).to_image().unwrap()
    }

    fn spans(rects: &[Rect]) -> Vec<(u32, u32, u32, u32)> {
        rects
            .iter()
            .map(|r| (r.x, r.y, r.width, r.height))
            .collect()
    }

    #[test]
    fn orientation_follows_the_sharper_projection() {
        let bars = binary(200, 100, |x, y| {
            ((20..30).contains(&y) || (60..70).contains(&y)) && (10..190).contains(&x)
        });
        assert_eq!(detect_orientation(&bars).2, Orientation::Horizontal);
        let columns = binary(200, 200, |x, y| {
            (10..190).contains(&y)
                && ((20..35).contains(&x) || (80..95).contains(&x) || (140..155).contains(&x))
        });
        assert_eq!(detect_orientation(&columns).2, Orientation::Vertical);
        let blank = binary(100, 100, |_, _| false);
        assert_eq!(
            detect_orientation(&blank),
            (0.0, 0.0, Orientation::Horizontal)
        );
        assert!(looks_vertical(100, 150));
        assert!(!looks_vertical(100, 149));
    }

    #[test]
    fn the_three_one_percent_rules_differ_only_on_very_wide_pages() {
        // 行の射影は f32、列の射影は f64、文字の行が複数あるかの判定は整数で 1% を計算する
        let rows = |width: usize| (width as f32 * 0.01).max(1.0) as usize;
        let columns = |height: usize| (height as f64 * 0.01).max(1.0) as usize;
        let bands = |width: usize| (width / 100).max(1);
        for (size, minimum) in [
            (0, 1),
            (1, 1),
            (199, 1),
            (200, 2),
            (1920, 19),
            (16_777_298, 167_772),
        ] {
            assert_eq!(
                (rows(size), columns(size), bands(size)),
                (minimum, minimum, minimum),
                "{size}"
            );
        }
        // f32 は 16,777,299 を 16,777,300 に丸めてから掛けるので、1 多い
        let size = 16_777_299;
        assert_eq!(
            (rows(size), columns(size), bands(size)),
            (167_773, 167_772, 167_772)
        );
    }

    #[test]
    fn projection_finds_rows_and_drops_specks() {
        for height in [800, 1600] {
            let p = binary(1200, height, |x, y| {
                // 高さ 8 の行が 48 本
                ((8..8 + 48 * 16).contains(&y)
                    && (y - 8) % 16 < 8
                    && (12..252).contains(&x)
                    && x % 12 < 6)
                    // 1・2 画素の点は行にしない
                    || (y == height - 1 && x == 24)
                    || ((height - 4..height - 2).contains(&y) && (12..36).contains(&x))
            });
            let lines = lines_by_projection(&p);
            assert_eq!(lines.len(), 48, "height {height}");
            for (i, line) in lines.iter().enumerate() {
                assert_eq!((line.y, line.height), (8 + i as u32 * 16, 8));
            }
        }
        // 1 画素の高さの行は捨て、下端まで続く行も閉じる
        let p = binary(200, 8, |x, y| {
            (y < 2 && x == 0) || ((y == 3 || y >= 6) && x < 2)
        });
        assert_eq!(spans(&lines_by_projection(&p)), [(0, 6, 200, 2)]);
    }

    #[test]
    fn components_group_by_vertical_overlap() {
        let p = binary(400, 200, |x, y| {
            ((20..40).contains(&y) && [50..70, 80..100, 110..130].iter().any(|r| r.contains(&x)))
                || ((120..140).contains(&y) && [50..70, 80..100].iter().any(|r| r.contains(&x)))
                // 小さな点は捨てる
                || (x, y) == (10, 10)
        });
        assert_eq!(
            spans(&lines_by_components(&mask(&p)).unwrap()),
            [(50, 20, 80, 20), (50, 120, 50, 20)]
        );
        let blank = binary(100, 100, |_, _| false);
        assert!(lines_by_components(&mask(&blank)).unwrap().is_empty());
    }

    #[test]
    fn columns_are_ordered_from_the_right() {
        let p = binary(100, 100, |x, _| {
            (10..15).contains(&x) || (50..55).contains(&x)
        });
        assert_eq!(spans(&columns(&p)), [(50, 0, 5, 100), (10, 0, 5, 100)]);
        // 幅 1 の列は捨てる
        let p = binary(100, 100, |x, _| x == 99);
        assert!(columns(&p).is_empty());
    }

    #[test]
    fn small_components_above_the_body_are_ruby() {
        let p = binary(200, 50, |x, y| {
            ((5..15).contains(&y) && ((20..30).contains(&x) || (40..50).contains(&x)))
                || ((20..45).contains(&y) && ((10..40).contains(&x) || (50..80).contains(&x)))
        });
        let split = separate_ruby(&mask(&p), &Rect::new(0, 0, 200, 50), false).unwrap();
        assert_eq!(spans(&split.ruby), [(20, 5, 10, 10), (40, 5, 10, 10)]);
        assert_eq!(split.body, Rect::new(10, 20, 70, 25));
        // 縦書きでは右の小さな成分
        let p = binary(80, 200, |x, y| {
            ((10..35).contains(&y) || (50..75).contains(&y)) && (5..35).contains(&x)
                || ((15..25).contains(&y) || (55..65).contains(&y)) && (50..60).contains(&x)
        });
        let split = separate_ruby(&mask(&p), &Rect::new(0, 0, 80, 200), true).unwrap();
        assert_eq!(spans(&split.ruby), [(50, 15, 10, 10), (50, 55, 10, 10)]);
        // 同じ大きさの成分だけならルビは無い。範囲外の行はそのまま
        let p = binary(200, 50, |x, y| (15..35).contains(&y) && x % 40 < 20);
        assert!(
            separate_ruby(&mask(&p), &Rect::new(0, 0, 200, 50), false)
                .unwrap()
                .ruby
                .is_empty()
        );
        let outside = Rect::new(u32::MAX, u32::MAX, 2, 2);
        assert_eq!(
            separate_ruby(&mask(&p), &outside, false).unwrap().body,
            outside
        );
    }

    #[test]
    fn strokes_of_one_glyph_are_merged_only_in_a_glyph_frame() {
        let p = binary(40, 40, |x, y| (5..10).contains(&y) && (10..30).contains(&x));
        let rects = vec![Rect::new(0, 5, 40, 5), Rect::new(0, 15, 40, 20)];
        assert_eq!(
            merge_strokes_of_one_glyph(rects.clone(), 40, 40, &p),
            [Rect::new(0, 5, 40, 30)]
        );
        // 横長のページや、低すぎるインクはまとめない
        assert_eq!(
            merge_strokes_of_one_glyph(rects.clone(), 100, 40, &p),
            rects
        );
        let low = vec![Rect::new(0, 5, 40, 3), Rect::new(0, 10, 40, 3)];
        assert_eq!(merge_strokes_of_one_glyph(low.clone(), 40, 40, &p), low);
    }

    #[test]
    fn a_tiny_mark_keeps_the_frame_height() {
        let dot = vec![Rect::new(10, 30, 4, 4)];
        assert_eq!(
            keep_frame_for_tiny_mark(dot.clone(), 40, 40),
            [Rect::new(10, 0, 4, 40)]
        );
        assert_eq!(keep_frame_for_tiny_mark(dot.clone(), 100, 40), dot);
        let tall = vec![Rect::new(10, 5, 4, 30)];
        assert_eq!(keep_frame_for_tiny_mark(tall.clone(), 40, 40), tall);
    }

    #[test]
    fn horizontal_margins_are_trimmed_with_context() {
        let p = binary(1200, 32, |x, y| {
            (8..20).contains(&y) && (12..100).contains(&x) && x % 20 < 9
        });
        let trimmed = trim_horizontal_margins(&p, vec![Rect::new(0, 8, 1200, 12)]);
        // インク 20..89 の左右に 3 画素
        assert_eq!(trimmed, [Rect::new(17, 8, 75, 12)]);
        // 1 字の枠と、小さな記号の枠はそのまま
        let mut p = binary(80, 80, |_, _| false);
        p.data[65 * 80 + 40] = 0;
        for rect in [Rect::new(0, 60, 80, 8), Rect::new(0, 0, 80, 80)] {
            assert_eq!(trim_horizontal_margins(&p, vec![rect]), [rect]);
        }
    }

    #[test]
    fn ruby_of_the_detected_line_goes_to_the_same_index() {
        // 2 行の本文と、そのすぐ上のルビ (射影では本文と同じ行になる)
        let p = binary(400, 120, |x, y| {
            ((10..18).contains(&y) && (28..34).contains(&x))
                || ((18..40).contains(&y) && x % 40 < 25 && x < 300)
                || ((70..78).contains(&y) && (28..34).contains(&x))
                || ((78..100).contains(&y) && x % 40 < 25 && x < 300)
        });
        let lines = detect_lines(&p, true).unwrap();
        assert_eq!(lines.orientation.used, Orientation::Horizontal);
        assert_eq!(lines.layout.method, LineMethod::Projection);
        assert_eq!(
            spans(&lines.layout.detected),
            [(0, 10, 400, 30), (0, 70, 400, 30)]
        );
        let rects: Vec<Rect> = lines.candidates.iter().map(|c| c.rect).collect();
        assert_eq!(spans(&rects), [(0, 18, 300, 22), (0, 78, 300, 22)]);
        assert_eq!(lines.candidates[0].ruby, [Rect::new(28, 10, 6, 8)]);
        assert_eq!(lines.candidates[1].ruby, [Rect::new(28, 70, 6, 8)]);
        assert!(
            lines
                .candidates
                .iter()
                .all(|c| c.direction == Direction::Horizontal)
        );

        let without = detect_lines(&p, false).unwrap();
        assert!(without.layout.ruby.is_none());
        assert!(without.candidates.iter().all(|c| c.ruby.is_empty()));
        // 右の余白は行の高さの 1/4 を残して切り詰める
        assert_eq!(without.candidates[0].rect, Rect::new(0, 10, 307, 30));
    }
}
