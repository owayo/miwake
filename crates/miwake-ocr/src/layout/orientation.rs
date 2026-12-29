//! 書字方向の判定。縦横の射影に加え、列や字の間隔、ルビの配置を調べる。

use std::ops::Range;

use miwake_core::Rect;

use super::regions::{column_ink_minimum, column_runs, minimum_column_width};
use super::shapes::{SURFACE_ROW_FILL, frame_interior, is_filled_surface};
use crate::binarize::Ink;
use crate::diagnostics::{Orientation, OrientationInfo};
use crate::plane::{Plane, ink_bounds};
use crate::profile::{column_counts, extent, fold, glyph_pitches, runs, upper_median};
use crate::result::Direction;
use crate::ruby::parents;

/// 射影の鋭さだけで縦書きを採るページの縦横比 (高さ ÷ 幅) の下限。
const VERTICAL_ASPECT: f32 = 1.5;

/// 1 列を升目に区切って確かめる前に求める、1 字分の高さの行の帯の数。
const GLYPH_BAND_EVIDENCE: usize = 2;
/// 字より小さい周期で畳んだ行のインク量の鋭さが、升目の周期での鋭さのこの割合以上なら、
/// 小さい字の横書きの行が積まれていると見る。
const SMALL_PITCH_SHARPNESS: f64 = 0.6;
/// 升目の境をまたいで上下に続くインクが、列の幅をこの数で割った値を超えると、字の切れ目ではない。
const CELL_BRIDGE_DIVISOR: usize = 4;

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

/// 前景の帯の数と、帯の太さ・帯の間の空白の中央値。外側の余白は含めない。
fn band_spacing(profile: &[f64], minimum: f64) -> Option<(usize, usize, usize)> {
    let bands: Vec<_> = runs(0..profile.len(), 0, |i| profile[i] >= minimum).collect();
    let mut gaps: Vec<_> = bands.windows(2).map(|p| p[1].start - p[0].end).collect();
    let gap = upper_median(&mut gaps)?;
    let mut widths: Vec<_> = bands.iter().map(|b| b.len()).collect();
    Some((bands.len(), upper_median(&mut widths)?, gap))
}

/// 字の間隔が詰まり、列の間に広い余白がある縦組み。縦横に同じ大きさの字が並ぶことを
/// 確かめ、表の横長のセルや、横書きの段組みを列として読まないようにする。
pub(super) fn has_spaced_columns(rows: &[f64], columns: &[f64], min_bands: usize) -> bool {
    band_spacing(columns, column_ink_minimum(rows.len()) as f64).is_some_and(
        |(_, width, column_gap)| are_spaced_columns(rows, width, column_gap, min_bands),
    )
}

/// 列の帯の太さ `width` と列の間の空白 `column_gap` (どちらも中央値) と、行ごとの前景の数 `rows`
/// から、字の間隔が詰まり、列の間に広い余白があるか ([`has_spaced_columns`] の決まり)。
fn are_spaced_columns(rows: &[f64], width: usize, column_gap: usize, min_bands: usize) -> bool {
    if width < 3 || column_gap * 2 < width {
        return false;
    }
    let Some((bands, height, glyph_gap)) = band_spacing(rows, 1.0) else {
        return false;
    };
    bands >= min_bands
        && height * 2 >= width
        && width * 2 >= height
        && column_gap >= 2 * glyph_gap
        && glyph_gap * 2 <= height
}

/// 短い横書きの行が縦に積まれているか。帯の間の空きは、射影の鋭さと違って、左右の余白によらない。
///
/// 横書きでは行の間が字の間より広く、縦書きでは列の間が字の間より広いので、行の帯の間の空きが列の
/// 帯の間の空きの 2 倍以上あれば、積まれていると見る。字の間が射影でつながって列の帯が 1 本になれば、
/// 太さで見る。縦の 1 列なら字の高さと同じくらいなので、行の帯の高さの 1.5 倍以上あれば、横に 2 字以上
/// 並んでいる。
fn are_stacked_rows(rows: &[f64], columns: &[f64]) -> bool {
    let Some((_, height, row_gap)) = band_spacing(rows, 1.0) else {
        return false;
    };
    let minimum = column_ink_minimum(rows.len()) as f64;
    match band_spacing(columns, minimum) {
        Some((_, _, column_gap)) => row_gap >= 2 * column_gap,
        None => columns.iter().filter(|&&ink| ink >= minimum).count() * 2 >= height * 3,
    }
}

/// 縦長でないページで、明暗が逆の面の列を除くと、字の間隔が詰まり、列の間に広い余白がある
/// 縦組み ([`has_spaced_columns`]) になるか。
///
/// 面の列は、ページの高さのほとんどにわたってどの行にもインク (面の地) があるので、行の射影を
/// 1 本の帯にし、字の間の空きを隠す。面の列は、列ごとの射影の帯 ([`column_runs`]) のうち、インクの
/// 範囲 ([`ink_bounds`]) の高さが幅の 2 倍を超え、明暗が逆の面の帯 ([`is_filled_surface`]) である
/// もの。面の列のインクを行の射影から除き、列の帯の太さからも除く。列の間は、実際の空白の幅で
/// 測る (面の列をはさむ 2 つの空白は、面の幅を足さずに、それぞれ 1 つの間として数える)。面の列の
/// ほかに、字の列が 2 本以上あること。
fn has_spaced_columns_beside_panels(binary: &Plane, rows: &[f64], columns: &[f64]) -> bool {
    let (panels, text): (Vec<Rect>, Vec<Rect>) =
        column_runs(binary.width, binary.height, |x| columns[x] as usize)
            .into_iter()
            .map(|run| ink_bounds(binary, run))
            .partition(|&b| {
                u64::from(b.height) > 2 * u64::from(b.width)
                    && is_filled_surface(binary, b, Direction::Vertical)
            });
    if panels.is_empty() || text.len() < 2 {
        return false;
    }
    let xs_of = |p: &Rect| p.x as usize..p.right() as usize;
    let mut rows = rows.to_vec();
    for panel in &panels {
        for (y, row) in rows.iter_mut().enumerate() {
            *row -= binary.row(y)[xs_of(panel)]
                .iter()
                .filter(|&&v| v == 0)
                .count() as f64;
        }
    }
    let in_panel = |x: usize| panels.iter().any(|p| xs_of(p).contains(&x));
    // 列の帯は、面の列も帯のまま数えて、間の空白を測る。帯の太さには、面の列を入れない
    let minimum = column_ink_minimum(binary.height) as f64;
    let bands: Vec<_> = runs(0..columns.len(), 0, |x| columns[x] >= minimum).collect();
    let mut gaps: Vec<_> = bands.windows(2).map(|p| p[1].start - p[0].end).collect();
    let mut widths: Vec<_> = bands
        .iter()
        .filter(|band| !in_panel(band.start))
        .map(|band| band.len())
        .collect();
    match (upper_median(&mut widths), upper_median(&mut gaps)) {
        (Some(width), Some(column_gap)) => are_spaced_columns(&rows, width, column_gap, 3),
        _ => false,
    }
}

/// 帯のインクが、縦に長く、隙間なく塗られた長方形なら、その上下の範囲。
pub(super) fn vertical_rule(
    binary: &Plane,
    xs: Range<usize>,
    ys: Range<usize>,
    columns: &[f64],
) -> Option<Range<usize>> {
    let height = columns[xs.start] as usize;
    if height < 5 * xs.len() || !xs.clone().all(|x| columns[x] as usize == height) {
        return None;
    }
    let span = extent(ys, |y| binary.at(xs.start, y) == 0)?;
    (span.len() == height
        && span
            .clone()
            .all(|y| binary.row(y)[xs.clone()].iter().all(|&v| v == 0)))
    .then_some(span)
}

/// 列に沿う罫や枠を除いた射影で、縦組みの字の間隔を確かめる。短いセルの表を拾わないよう、
/// 残った字の行の帯は 5 本以上必要。行の検出と認識に使う画像には線を残す。
fn has_spaced_columns_beside_rules(binary: &Plane, rows: &[f64], columns: &[f64]) -> bool {
    let mut text_rows = rows.to_vec();
    let mut text_columns = columns.to_vec();
    let mut removed = false;
    let page_ink = extent(0..binary.width, |x| columns[x] > 0.0);
    // 幅 1 px の枠の上下の辺も含めて帯を作る。枠を除いた後で再び帯を分けると、内側の縦罫も見つかる。
    for xs in runs(0..binary.width, 0, |x| columns[x] > 0.0) {
        // 塗りの縦線も四辺のそろった枠も、帯の両端に長く続くインクがある。普通の字の帯はここで除く。
        let (fill, whole) = SURFACE_ROW_FILL;
        let edge = columns[xs.start].min(columns[xs.end - 1]);
        if columns[xs.clone()]
            .iter()
            .any(|&n| n * fill as f64 > edge * whole as f64)
        {
            continue;
        }
        let band = Rect::new(xs.start as u32, 0, xs.len() as u32, binary.height as u32);
        let bounds = ink_bounds(binary, band);
        // 1 字の囲みを枠にしない。複数の列を囲む外枠は、ページのインクの幅いっぱいに達する。
        let may_frame = u64::from(bounds.height) > 2 * u64::from(bounds.width)
            || page_ink.as_ref() == Some(&xs);
        let inside = may_frame.then(|| frame_interior(binary, bounds)).flatten();
        if let Some(inner) = inside {
            for y in bounds.y as usize..bounds.bottom() as usize {
                let keep = if (inner.y as usize..inner.bottom() as usize).contains(&y) {
                    inner.x as usize..inner.right() as usize
                } else {
                    xs.end..xs.end
                };
                for x in (xs.start..keep.start).chain(keep.end..xs.end) {
                    if binary.at(x, y) == 0 {
                        text_rows[y] -= 1.0;
                        text_columns[x] -= 1.0;
                    }
                }
            }
            removed = true;
        }
        let body = inside.unwrap_or(bounds);
        let ys = body.y as usize..body.bottom() as usize;
        let body_columns = body.x as usize..body.right() as usize;
        let bands: Vec<_> = runs(body_columns, 0, |x| text_columns[x] > 0.0).collect();
        for rule in bands {
            if let Some(span) = vertical_rule(binary, rule.clone(), ys.clone(), &text_columns) {
                for row in &mut text_rows[span] {
                    *row -= rule.len() as f64;
                }
                text_columns[rule].fill(0.0);
                removed = true;
            }
        }
    }
    removed && has_spaced_columns(&text_rows, &text_columns, 5)
}

/// 縦長のページに、ほぼ正方形の字が詰めて 1 列に並ぶか ([`is_glyph_column`])。
fn has_single_glyph_column(binary: &Plane, ink: Ink, rows: &[f64], columns: &[f64]) -> bool {
    let minimum = column_ink_minimum(rows.len()) as f64;
    let min_width = minimum_column_width(columns.len(), rows.len());
    let mut bands =
        runs(0..columns.len(), 0, |x| columns[x] >= minimum).filter(|band| band.len() >= min_width);
    let Some(column) = bands.next() else {
        return false;
    };
    if bands.next().is_some() {
        return false;
    }
    is_glyph_column(binary, ink, column, |y| rows[y] > 0.0)
}

/// 列 `xs` に、ほぼ正方形の字が詰めて並ぶか。`has_ink(y)` は、行 `y` に列のインクがあるか。
/// 画が離れた字もあるので、すべての帯が 1 字分の高さになる必要はない。
///
/// 字と字が触れた帯や、1 字が上下に割れた帯は 1 字分の高さにならない。行の帯で決まらないときは、
/// 1 字分の高さの帯が [`GLYPH_BAND_EVIDENCE`] 本以上あれば、列を升目に区切って ([`glyph_cells`])
/// 同じことを確かめる。
pub(super) fn is_glyph_column(
    binary: &Plane,
    ink: Ink,
    xs: Range<usize>,
    has_ink: impl Fn(usize) -> bool,
) -> bool {
    let Some(span) = extent(0..binary.height, &has_ink) else {
        return false;
    };
    let width = xs.len();
    if span.len() < 3 * width {
        return false;
    }
    let is_glyph = |height: usize| 3 * height >= 2 * width && 2 * height <= 3 * width;
    // 字の高さのものが 3 つ以上あり、インクの範囲の半分以上を覆うか。
    let cover = |heights: &[usize]| {
        let glyphs = heights.iter().filter(|&&height| is_glyph(height));
        glyphs.clone().count() >= 3 && glyphs.sum::<usize>() * 2 >= span.len()
    };
    let bands: Vec<_> = runs(span.clone(), 0, &has_ink)
        .map(|band| band.len())
        .collect();
    if cover(&bands) {
        return true;
    }
    // 縁のインクは字の画ではないので、升目には区切れない。1 字分の高さの帯が足りない列も、
    // 1 行に 1 字が並ぶ証拠が無いので、升目では確かめない。
    if ink != Ink::Strokes
        || bands.iter().filter(|&&height| is_glyph(height)).count() < GLYPH_BAND_EVIDENCE
    {
        return false;
    }
    // 間に空の升目がある並びは、字の間を空けたラベル。
    glyph_cells(binary, xs).is_some_and(|cells| !cells.contains(&0) && cover(&cells))
}

/// 列 `xs` のインクのある範囲を字の升目に区切ったときの、升目ごとのインクの高さ (インクの無い
/// 升目は 0)。字の升目に区切れなければ `None`。
///
/// 升目の周期は、行のインク量を畳んだ平均が最も鋭くなる、字 1 つ分の周期 ([`glyph_pitches`])。
/// 字より小さい周期でも [`SMALL_PITCH_SHARPNESS`] 倍以上鋭ければ、小さい字の横書きの行が積まれている。
/// 升目の境は、近くの、上下に続くインクが最も少ない行の間に置く。そこでも列の幅の
/// 1/[`CELL_BRIDGE_DIVISOR`] より多くの画素が続くなら、字の切れ目ではない (塗り面や図)。
fn glyph_cells(binary: &Plane, xs: Range<usize>) -> Option<Vec<usize>> {
    let ink_in = |y: usize| binary.row(y)[xs.clone()].iter().map(|&v| v == 0);
    let ys = extent(0..binary.height, |y| ink_in(y).any(|ink| ink))?;
    let rows: Vec<_> = ys
        .clone()
        .map(|y| ink_in(y).filter(|&ink| ink).count())
        .collect();
    // 行 y と、その上の行の両方にインクのある列の数。
    let bridges: Vec<_> = std::iter::once(0)
        .chain((ys.start + 1..ys.end).map(|y| {
            ink_in(y - 1)
                .zip(ink_in(y))
                .filter(|&(above, below)| above && below)
                .count()
        }))
        .collect();
    let width = xs.len();
    let limit = width / 2;
    let (pitch, best) = glyph_pitches(width)
        .filter_map(|pitch| Some((pitch, fold(&rows, 0..rows.len(), pitch, limit)?)))
        .max_by(|a, b| {
            let by_pitch = b.0.cmp(&a.0);
            a.1.sharpness.total_cmp(&b.1.sharpness).then(by_pitch)
        })?;
    let repeats_within_a_glyph = (3..=width * 7 / 10)
        .filter_map(|small| fold(&rows, 0..rows.len(), small, limit))
        .any(|small| small.sharpness >= SMALL_PITCH_SHARPNESS * best.sharpness);
    if repeats_within_a_glyph {
        return None;
    }
    let ink_height = |cell: Range<usize>| extent(cell, |y| rows[y] > 0).map_or(0, |ink| ink.len());
    let radius = (pitch / 9).max(1);
    let mut cells = Vec::new();
    let mut top = 0;
    // 端から radius 以内の境は置かない (端の半端な升目は、隣の升目に含める)。
    for center in (best.phase..rows.len())
        .step_by(pitch)
        .filter(|&center| center > radius && center + radius < rows.len())
    {
        let cut = (center - radius..=center + radius)
            .min_by_key(|&y| (bridges[y], rows[y], y.abs_diff(center)))
            .expect("the range around a boundary is not empty");
        if bridges[cut] * CELL_BRIDGE_DIVISOR > width {
            return None;
        }
        cells.push(ink_height(top..cut));
        top = cut;
    }
    cells.push(ink_height(top..rows.len()));
    Some(cells)
}

/// 細いルビの列が本文の列の右に付いた、縦書きの列の組。
struct AnnotatedColumns {
    /// 列のインクの範囲。右の列から並ぶ。
    bounds: Vec<Rect>,
    /// 列ごとの、ルビとして付いた本文の列の添字。本文の列は `None`。
    owners: Vec<Option<usize>>,
}

impl AnnotatedColumns {
    /// 細いルビの列が繰り返し本文の右に付くと、縦の射影には列間の広い余白が残らない。列ごとの
    /// 前景の数 `columns` から [`super::regions::columns`] と同じ決まりで探した列のうち、親が 1 つに決まる細い列
    /// ([`parents`]) をルビとし、本文の列が 2 本以上あり、どれも高さが幅の 3 倍以上で、ルビが付く
    /// ときの列の組。
    fn find(binary: &Plane, columns: &[f64]) -> Option<AnnotatedColumns> {
        // 横書きのページの多くは列が 4 本に満たないので、インクの範囲を測る前に除く
        let rects = column_runs(binary.width, binary.height, |x| columns[x] as usize);
        if rects.len() < 4 {
            return None;
        }
        // どの本文の列にもルビが付くなら、列の半分以上がルビになれる細い列 (幅が 3 以上で、最も太い
        // 列の幅の 3/5 以下。[`parents`] の条件) になる。同じ幅の帯が多数並ぶ横長の画像などを、列の
        // 数の 2 乗の組を調べる前に除く
        let widest = rects.iter().map(|r| u64::from(r.width)).max().unwrap_or(0);
        let narrow = rects
            .iter()
            .filter(|r| r.width >= 3 && u64::from(r.width) * 5 <= widest * 3)
            .count();
        if narrow * 2 < rects.len() {
            return None;
        }
        let bounds: Vec<_> = rects.into_iter().map(|r| ink_bounds(binary, r)).collect();
        let owners = parents(&bounds, |_| Direction::Vertical);
        let mut bodies = 0;
        for (i, b) in bounds.iter().enumerate() {
            if owners[i].is_some() {
                continue;
            }
            if b.height < 3 * b.width || !owners.contains(&Some(i)) {
                return None;
            }
            bodies += 1;
        }
        (bodies >= 2).then_some(AnnotatedColumns { bounds, owners })
    }

    /// 本文の列がどれも字の列で ([`is_glyph_column`])、右に付いた列の字がルビの大きさで、横書きの
    /// 表の行の値ではないか。
    ///
    /// 横書きの表も、ラベルの列の右に値の列が付いて、同じ形の列の組になる。
    ///
    /// - 2 字以上のラベルの列は、行の帯 (1 字の高さ) が列の幅より低く、字の列にならない。
    /// - 1 字のラベルの列は字の列になる。値が本文と同じ大きさの字なら、高さが列の幅の 3/4
    ///   ほどある。ルビの字は本文の半分ほどの大きさなので、ルビの列のインクの帯 (字) の過半が、
    ///   付いた本文の列の幅の 3/5 (ルビの列の幅の上限と同じ) 以下の高さであることを確かめる。
    ///   帯を 1 つずつ数えるので、仮名が触れて 1 つの帯になった語が少しあっても決まる。
    /// - 値が小さい字でも、表の値は行ごとに 1 つずつ、ラベルと同じベースラインに並ぶ。ルビの列の
    ///   帯を、間が本文の列の幅の 1/4 に満たなければまとめて塊 (読みの語、上下に割れた 1 字) に
    ///   する。高さが本文の列の幅の 3/5 以下の塊の下端の上下、本文の列の幅の 1/8 以内で、本文の
    ///   列のインクが切れるなら行の値と数え、行の値が塊の過半なら表と見る。ルビは、仮名が本文の字の
    ///   半分の送りで続く (塊が高い) か、本文の字の上端か上下の中央に寄る (塊の下端が本文の字の
    ///   途中にある)。
    ///
    /// 値を行の上下の中央にそろえた表は、字ごとに 1 字の読みを中付きにしたルビと、値を行の上端に
    /// そろえた表は、肩付きにしたルビと同じ形になり、見分けない (縦書きとして読む)。
    fn is_ruby_beside_glyph_columns(&self, binary: &Plane, ink: Ink) -> bool {
        // 列 `r` の x の範囲で、行 y にインクがあるか
        let ink_in = |r: Rect| {
            let xs = r.x as usize..r.right() as usize;
            move |y: usize| binary.row(y)[xs.clone()].contains(&0)
        };
        let with_owners = || self.bounds.iter().copied().zip(self.owners.iter().copied());
        let glyph_columns = with_owners()
            .filter(|(_, owner)| owner.is_none())
            .all(|(body, _)| {
                is_glyph_column(
                    binary,
                    ink,
                    body.x as usize..body.right() as usize,
                    ink_in(body),
                )
            });
        if !glyph_columns {
            return false;
        }
        // ルビの列の字 (インクのある行の帯) の数と、そのうち小さい字の数。塊の数と、
        // そのうち行の値の数
        let (mut glyphs, mut small) = (0, 0);
        let (mut clusters, mut row_values) = (0, 0);
        for (ruby, owner) in with_owners() {
            let Some(body) = owner.map(|i| self.bounds[i]) else {
                continue;
            };
            let width = body.width as usize;
            let ys = ruby.y as usize..ruby.bottom() as usize;
            for band in runs(ys.clone(), 0, ink_in(ruby)) {
                glyphs += 1;
                small += usize::from(band.len() * 5 <= width * 3);
            }
            let in_body = ink_in(body);
            // 本文の列のインクが、行 y の手前で切れるか (y は切れ目の下の行。ページの下端も切れ目)
            let ink_ends_at = |y: usize| in_body(y - 1) && (y == binary.height || !in_body(y));
            let reach = width / 8;
            for cluster in runs(ys, (width - 1) / 4, ink_in(ruby)) {
                clusters += 1;
                // 塊の下端の上下 `reach` 画素の中に、本文の列のインクの切れ目があるか。ラベルの下の
                // 画が離れていても、離れた画の下端で切れる
                let end = cluster.end;
                let near = (end.saturating_sub(reach).max(1)..=(end + reach).min(binary.height))
                    .any(ink_ends_at);
                row_values += usize::from(cluster.len() * 5 <= width * 3 && near);
            }
        }
        small * 2 > glyphs && row_values * 2 <= clusters
    }
}

/// 行ごと・列ごとの前景の数と、その鋭さから見た向き。採った向き (`used`) は、射影から見た向きの
/// ままにしてある。
fn projections(binary: &Plane) -> (Vec<f64>, Vec<f64>, OrientationInfo) {
    let (h, w) = (binary.height, binary.width);
    let rows: Vec<f64> = (0..h)
        .map(|y| binary.row(y).iter().filter(|&&v| v == 0).count() as f64)
        .collect();
    let columns: Vec<f64> = column_counts(binary, |v| v == 0)
        .into_iter()
        .map(|c| c as f64)
        .collect();
    let row_sharpness = profile_sharpness(&rows);
    let column_sharpness = profile_sharpness(&columns);
    let ratio = if column_sharpness < 1e-9 {
        f64::INFINITY
    } else {
        row_sharpness / column_sharpness
    };
    let detected = if ratio > 1.5 {
        Orientation::Horizontal
    } else if ratio < 0.67 {
        Orientation::Vertical
    } else {
        Orientation::Mixed
    };
    let info = OrientationInfo {
        row_sharpness,
        column_sharpness,
        detected,
        looks_vertical: looks_vertical(w as u32, h as u32),
        used: detected,
    };
    (rows, columns, info)
}

/// 射影の鋭さから見た向きと、ページの縦横比・列間隔・ルビの列も考慮して採った向き。
///
/// - 縦長のページは、射影の鋭さが縦書きか、字が詰めて 1 列に並ぶか、射影の鋭さがどちらとも言えず
///   細いルビの列が本文の右に付くなら ([`AnnotatedColumns::find`])、縦書きにする。ただし、短い横書きの
///   行が縦に積まれていれば ([`are_stacked_rows`])、射影の鋭さは使わない。左右の余白が広いだけで
///   縦書きに見えるため。
/// - 縦長でないページは、本文の字の列の右に付いた細い列が、表の値ではなくルビなら、縦書きにする
///   ([`AnnotatedColumns::is_ruby_beside_glyph_columns`])。
/// - どちらのページも、字の間隔が詰まって列の間に広い余白があれば ([`has_spaced_columns`])、
///   縦書きにする。
/// - 縦長でないページは、ページ全体のしきい値で二値化したページ (`Ink::Strokes`) なら、明暗が逆の
///   面の列を除いた射影でも、字の間隔と列の間の余白を確かめる ([`has_spaced_columns_beside_panels`])。
///   列に沿う縦罫や枠があるときは、その線を除いて字の間隔を確かめる ([`has_spaced_columns_beside_rules`])。
///   射影の鋭さとルビの列の組は、除く前の射影で確かめる。
///
/// ほかは、射影の鋭さが縦書きでも横書きにする。
pub(super) fn detect_orientation(binary: &Plane, ink: Ink) -> OrientationInfo {
    let (rows, columns, mut info) = projections(binary);
    let detected = info.detected;
    let tall = info.looks_vertical;
    let stacked = tall && detected == Orientation::Vertical && are_stacked_rows(&rows, &columns);
    // 縦長のページでは、射影の鋭さがどちらとも言えないか、当てにできないときだけ、ルビの列の組を探す
    info.used = if (tall
        && ((detected == Orientation::Vertical && !stacked)
            || has_single_glyph_column(binary, ink, &rows, &columns)))
        || has_spaced_columns(&rows, &columns, 3)
        || ((!tall || stacked || detected == Orientation::Mixed)
            && AnnotatedColumns::find(binary, &columns).is_some_and(|annotated| {
                (tall && !stacked) || annotated.is_ruby_beside_glyph_columns(binary, ink)
            }))
        || (!tall
            && ink == Ink::Strokes
            && (has_spaced_columns_beside_panels(binary, &rows, &columns)
                || has_spaced_columns_beside_rules(binary, &rows, &columns)))
    {
        Orientation::Vertical
    } else if detected == Orientation::Vertical {
        Orientation::Horizontal
    } else {
        detected
    };
    info
}

/// 行の向きが射影の外で決まるページ (学習した検出、渡した領域) の、書字方向の記録。
///
/// 射影の値は診断のために測る。採った向きは行の向きから決める。全部が横書きなら横書き、全部が
/// 縦書きなら縦書き、混じるか行が無ければ [`Orientation::Mixed`]。
pub(crate) fn orientation_of(
    binary: &Plane,
    directions: impl IntoIterator<Item = Direction>,
) -> OrientationInfo {
    let (_, _, mut info) = projections(binary);
    let (mut horizontal, mut vertical) = (false, false);
    for direction in directions {
        match direction {
            Direction::Horizontal => horizontal = true,
            Direction::Vertical => vertical = true,
        }
    }
    info.used = match (horizontal, vertical) {
        (true, false) => Orientation::Horizontal,
        (false, true) => Orientation::Vertical,
        _ => Orientation::Mixed,
    };
    info
}

#[cfg(test)]
mod tests;
