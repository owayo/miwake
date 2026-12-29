//! 色の薄い、明るい面や暗い面の上のラベル。

use std::ops::Range;

use miwake_core::{Rect, Result};
use miwake_ops::components::{Connectivity, Labels, connected_components};

use super::geometry::{is_label_sized, overlaps_half_of_smaller, page_rect};
use super::input::{label_input, native_contrast_input};
use super::planes::{BandPlanes, toward_white};
use super::rows::{PanelInk, enclosure, page_ink};
use super::{Mark, PanelLabels};
use crate::layout::Candidate;
use crate::plane::Plane;
use crate::profile::{extent, runs};

/// 面との差をそのまま入力面にする面の、地の値の上限 (これより明るい面では使わない)。
const NATIVE_BACKGROUND_MAX: u8 = 48;

/// 明るさの段ごとに、その段の画素の連結成分 (4 近傍) を面として、面ごとのラベルを 1 つのグループに
/// して足す。先に見つかったラベルと、小さい方の面積の半分以上が重なるラベルは捨てる。`marks` には、
/// グループと同じ並びで、ラベルごとの印を足す ([`neutral_labels`])。
///
/// 明るさを段に丸めると、隣り合う面の色みが近くても、面ごとに分かれる。面が入る大きさの段だけを
/// 調べる。暗い段 (4 未満) では明るい文字、明るい段では暗い文字を探す。
///
/// `inks` には、グループと同じ並びで、面のラベルにする前のインク ([`foreground`]) を足す。
pub(super) fn collect(
    planes: &BandPlanes,
    band: Rect,
    groups: &mut Vec<Vec<Candidate>>,
    marks: &mut Vec<Vec<Mark>>,
    inks: &mut Vec<Option<PanelInk>>,
) -> Result<()> {
    // 上下の段に分けたまとまりの番号。帯の中で一意にする
    let mut stacks = 0;
    for (level, count) in planes.level_counts.into_iter().enumerate() {
        if count < 128 {
            continue;
        }
        let mask = Plane::from_vec(
            planes.light.width,
            planes.light.height,
            planes
                .level
                .iter()
                .map(|&l| if usize::from(l) == level { 255 } else { 0 })
                .collect(),
        );
        let surfaces = connected_components(&mask.to_image()?, Connectivity::Four)?;
        for (index, component) in surfaces.components().iter().enumerate() {
            let panel = component.bounds;
            if panel.height < 14
                || panel.width < 24
                || panel.width < panel.height
                || component.pixels * 3 < panel.area() * 2
            {
                continue;
            }
            let (mut labels, ink) = neutral_labels(
                planes,
                level,
                &surfaces,
                index as u32 + 1,
                panel,
                band,
                &mut stacks,
            )?;
            labels.retain(|(label, _)| {
                !groups
                    .iter()
                    .flatten()
                    .any(|known| overlaps_half_of_smaller(&known.rect, &label.rect))
            });
            if !labels.is_empty() {
                let (labels, label_marks) = labels.into_iter().unzip();
                groups.push(labels);
                marks.push(label_marks);
                inks.push(Some(ink));
            }
        }
    }
    Ok(())
}

/// 明るさの段 `level` の面 `panel` (番号 `id` の成分の外接矩形) の上のラベルとその印、ラベルにする前の
/// 面のインク。面と同じ成分に囲まれた、面より値の大きいインクの行を探す。暗い段 (4 未満) では明るい
/// 字 (`planes.light`)、明るい段では暗い字 (`planes.dark`) を探す。
///
/// ボタンやダイアログには、複数の行や、アイコンで区切られた別々の数字が入る。インクのある列を
/// 大きな空きで塊に、塊を行に、行を字間より広い空きでまとまりに分けてから、ラベルにする。
///
/// 1 つのまとまりを上下の段に分けた段 ([`split_stacked`]。2 段以上がラベルになったもの) には、
/// まとまりの番号を `stacks` から順に振る ([`Mark::stack`])。行のすぐ上か下の行に、行の列で、面の
/// 成分に囲まれていないインク (面の端で切れた字、面の枠線、区切りの線) があれば、切れた印を付ける
/// ([`Mark::clipped`])。
fn neutral_labels(
    planes: &BandPlanes,
    level: usize,
    surfaces: &Labels,
    id: u32,
    panel: Rect,
    band: Rect,
    stacks: &mut usize,
) -> Result<PanelLabels> {
    let light_text = level < 4;
    let contrast = if light_text {
        &planes.light
    } else {
        &planes.dark
    };
    let left = panel.x as usize;
    let top = panel.y as usize;
    let width = panel.width as usize;
    let height = panel.height as usize;
    let (ink, bg) = foreground(contrast, surfaces, id, panel);
    // 薄いインクのほかに、強い線も要る。そうしないと、隣のべた塗りの面が大きな 1 字に見える
    let strong = toward_white(bg, 2);
    // 面の成分に囲まれていない画素を、明るさだけでインクと見るしきい値 ([`foreground`] と同じ)
    let faint = toward_white(bg, 3);
    let mut labels = Vec::new();
    for block in runs(1..width - 1, (height / 2).clamp(12, 32), |x| {
        ink.any_in_column(x, 1..height - 1)
    }) {
        for row in runs(1..height - 1, 0, |y| ink.any_in_row(y, block.clone())) {
            // 高さの足りない行からは、切り詰めてもラベルが出ない
            if row.len() < 5 {
                continue;
            }
            let groups: Vec<_> = runs(block.clone(), row.len().clamp(8, 24), |x| {
                ink.any_in_column(x, row.clone())
            })
            .collect();
            let mut rest = groups.as_slice();
            while let Some((group, tail)) = rest.split_first() {
                let dots = dot_run(&ink, &row, rest);
                if dots >= 8 {
                    rest = &rest[dots..];
                    continue;
                }
                rest = tail;
                for part in split_stacked(&ink, group.clone(), row.clone()) {
                    let first = labels.len();
                    for (columns, rows) in part {
                        let Some((columns, rows)) = trim_ink(&ink, columns, rows) else {
                            continue;
                        };
                        let xs = left + columns.start..left + columns.end;
                        let ys = top + rows.start..top + rows.end;
                        let has_strong_stroke = ys
                            .clone()
                            .any(|y| contrast.row(y)[xs.clone()].iter().any(|&v| v > strong));
                        if !has_strong_stroke
                            || !has_side_margins(surfaces, id, panel, &columns, &rows)
                        {
                            continue;
                        }
                        let rect = page_rect(
                            band,
                            Rect::new(
                                panel.x + columns.start as u32,
                                panel.y + rows.start as u32,
                                columns.len() as u32,
                                rows.len() as u32,
                            ),
                        );
                        // 行の上下の行は、面の中なら空 (インクの無い行で行を分けた)。明るい画素が
                        // あれば、面の成分の外のインクに接している
                        let crossed =
                            |y: usize| contrast.row(y)[xs.clone()].iter().any(|&v| v > faint);
                        let clipped = crossed(ys.start - 1) || crossed(ys.end);
                        let input = if prefers_native_contrast(rows.len(), columns.len(), bg) {
                            native_contrast_input(contrast, xs, ys, bg)
                        } else {
                            label_input(contrast, xs, ys, bg)?
                        };
                        labels.push((
                            Candidate::label(rect, input),
                            Mark {
                                clipped,
                                ..Mark::default()
                            },
                        ));
                    }
                    if labels.len() - first >= 2 {
                        for (_, mark) in &mut labels[first..] {
                            mark.stack = Some(*stacks);
                        }
                        *stacks += 1;
                    }
                }
            }
        }
    }
    // 面のインク (行の親子の判定に使う) は、面の地の内側 ([`enclosure`]) の画素のうち、ラベルと同じ
    // しきい値のインクか、輝度でページの二値化に見える画素 ([`page_ink`]。色のついた印など)
    let enclosed = enclosure(surfaces, id, panel);
    let seen = page_ink(
        width,
        height,
        |x, y| planes.luma.at(left + x, top + y),
        &enclosed,
        surface_mode(&planes.luma, surfaces, id, panel),
        light_text,
    );
    let panel_ink = PanelInk::new(page_rect(band, panel), |x, y| {
        enclosed(x, y) && (contrast.at(left + x, top + y) > faint || seen[y * width + x])
    });
    Ok((labels, panel_ink))
}

/// 面 `panel` (番号 `id` の成分の外接矩形) の、成分の画素の `plane` の値の最頻値 (同じ数なら高い方)。
fn surface_mode(plane: &Plane, surfaces: &Labels, id: u32, panel: Rect) -> u8 {
    let mut histogram = [0usize; 256];
    for y in panel.y..panel.bottom() as u32 {
        let row = &surfaces.row(y)[panel.x as usize..panel.right() as usize];
        for (x, _) in row.iter().enumerate().filter(|&(_, &s)| s == id) {
            histogram[usize::from(plane.at(panel.x as usize + x, y as usize))] += 1;
        }
    }
    histogram
        .iter()
        .enumerate()
        .max_by_key(|&(_, n)| n)
        .map_or(0, |(v, _)| v as u8)
}

/// 面の中 (面の左上が原点) の画素ごとの、インクかどうか。
struct InkMask {
    width: usize,
    bits: Vec<bool>,
}

impl InkMask {
    /// `(x, y)` がインクか。
    fn at(&self, x: usize, y: usize) -> bool {
        self.bits[y * self.width + x]
    }

    /// 行 `y` の列 `xs` にインクがあるか。
    fn any_in_row(&self, y: usize, xs: Range<usize>) -> bool {
        self.bits[y * self.width + xs.start..y * self.width + xs.end].contains(&true)
    }

    /// 列 `x` の行 `ys` にインクがあるか。
    fn any_in_column(&self, x: usize, mut ys: Range<usize>) -> bool {
        ys.any(|y| self.at(x, y))
    }
}

/// `groups` の先頭から同じ大きさ・間隔で続く小さい点の数。8 個以上続けば背景の模様とし、点ごとの
/// 認識用の入力面を作らない。文字を残すため、ほぼ正方形で塗りつぶしたものに限る。
fn dot_run(ink: &InkMask, row: &Range<usize>, groups: &[Range<usize>]) -> usize {
    let [first, second, ..] = groups else {
        return 0;
    };
    let filled = |cols: &Range<usize>| row.clone().all(|y| cols.clone().all(|x| ink.at(x, y)));
    if row.len() > 12 || first.len().abs_diff(row.len()) > 1 || !filled(first) {
        return 0;
    }
    let step = second.start - first.start;
    1 + groups
        .windows(2)
        .take_while(|pair| {
            pair[1].start - pair[0].start == step
                && pair[1].len() == first.len()
                && filled(&pair[1])
        })
        .count()
}

/// まとまり `group` (行 `row` の中の列の範囲) を、上下 2 段の部分とその左右に分ける。部分ごとに、
/// 列と行の範囲を返す (上下の段に分けた部分は段ごとに 1 つずつ、ほかの部分は 1 つ)。
///
/// 大きな数字の隣の 2 段の単位は、数字と同じ行の帯に入るが、段の間に横の空きを持つ。字間より広い
/// 空きで区切った部分のうち、どの行も高さ 4 以上・行の高さの 2/3 以下の 2 段以上に分かれる部分だけを
/// 段ごとに分け、途切れない数字は 1 つのまま残す。
fn split_stacked(
    ink: &InkMask,
    group: Range<usize>,
    row: Range<usize>,
) -> Vec<Vec<(Range<usize>, Range<usize>)>> {
    let mut out = Vec::new();
    let mut rest = group.start;
    for part in runs(group.clone(), (row.len() / 4).max(3), |x| {
        ink.any_in_column(x, row.clone())
    }) {
        if part.len() < row.len() || part == group {
            continue;
        }
        let stack: Vec<Range<usize>> =
            runs(row.clone(), 0, |y| ink.any_in_row(y, part.clone())).collect();
        if stack.len() < 2
            || !stack
                .iter()
                .all(|r| r.len() >= 4 && r.len() * 3 <= row.len() * 2)
        {
            continue;
        }
        if rest < part.start {
            out.push(vec![(rest..part.start, row.clone())]);
        }
        out.push(stack.into_iter().map(|r| (part.clone(), r)).collect());
        rest = part.end;
    }
    if rest < group.end {
        out.push(vec![(rest..group.end, row)]);
    }
    out
}

/// 面のインクと、面の地の明るさ。
///
/// 地は、番号 `id` の成分の画素の最頻値 (同じ数なら高い方)。インクは、行でも列でも成分の画素に
/// はさまれた位置にある、地から白までの 1/3 より明るい画素。面の上端と下端の行は見ない。
fn foreground(contrast: &Plane, surfaces: &Labels, id: u32, panel: Rect) -> (InkMask, u8) {
    let left = panel.x as usize;
    let top = panel.y as usize;
    let width = panel.width as usize;
    let height = panel.height as usize;
    let mut hist = [0usize; 256];
    // 行ごと・列ごとの、成分の画素の最初から最後までの範囲
    let mut rows = vec![width..0; height];
    let mut cols = vec![height..0; width];
    for (y, row) in rows.iter_mut().enumerate() {
        for (x, (&c, &s)) in contrast.row(top + y)[left..left + width]
            .iter()
            .zip(&surfaces.row((top + y) as u32)[left..left + width])
            .enumerate()
        {
            if s == id {
                hist[c as usize] += 1;
                row.start = row.start.min(x);
                row.end = x + 1;
                cols[x].start = cols[x].start.min(y);
                cols[x].end = y + 1;
            }
        }
    }
    let bg = hist.iter().enumerate().max_by_key(|&(_, n)| n).unwrap().0 as u8;
    // にじみで、句読点の全体が字の芯より薄くなることがある。行の範囲は、外側の薄い線も入れて決める
    let threshold = toward_white(bg, 3);
    let mut bits = vec![false; width * height];
    for y in 1..height - 1 {
        for x in rows[y].clone() {
            bits[y * width + x] =
                cols[x].contains(&y) && contrast.at(left + x, top + y) > threshold;
        }
    }
    (InkMask { width, bits }, bg)
}

/// 列 `columns`・行 `rows` の範囲を、インクのある行と列に切り詰める。インクが無いか、切り詰めた
/// 範囲がラベルの大きさに足りなければ `None`。
fn trim_ink(
    ink: &InkMask,
    columns: Range<usize>,
    rows: Range<usize>,
) -> Option<(Range<usize>, Range<usize>)> {
    let rows = extent(rows, |y| ink.any_in_row(y, columns.clone()))?;
    let columns = extent(columns, |x| ink.any_in_column(x, rows.clone()))?;
    is_label_sized(columns.len(), rows.len()).then_some((columns, rows))
}

/// ラベルの左右の 4 列に、同じ面 (番号 `id` の成分) が見える行が、ラベルの行の半分以上あるか。
fn has_side_margins(
    surfaces: &Labels,
    id: u32,
    panel: Rect,
    columns: &Range<usize>,
    rows: &Range<usize>,
) -> bool {
    let (left, top, width) = (panel.x as usize, panel.y as usize, panel.width as usize);
    let side_background = rows
        .clone()
        .filter(|&y| {
            let scan = surfaces.row((top + y) as u32);
            scan[left + columns.start.saturating_sub(4)..left + columns.start].contains(&id)
                && scan[left + columns.end..left + (columns.end + 4).min(width)].contains(&id)
        })
        .count();
    side_background * 2 >= rows.len()
}

/// 面との差をそのまま入力面にするか。高さ 14 以上の、暗い面の上の、高さの 6 倍以上の幅の行。
fn prefers_native_contrast(height: usize, width: usize, bg: u8) -> bool {
    height >= 14 && bg <= NATIVE_BACKGROUND_MAX && width >= height * 6
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{STACKED_UNIT_LABELS, Seen, plane, projected, seen_groups, stacked_unit};

    /// 帯の面 (`w` × `h`、画素は `gray(x, y)`) を、無彩色の面の検出だけに通す。`origin` は帯の
    /// 左上のページ座標、`known` はほかの検出が先に見つけたグループ。
    fn detect(
        (w, h): (usize, usize),
        origin: (u32, u32),
        known: Vec<Vec<Candidate>>,
        gray: impl Fn(usize, usize) -> u8,
    ) -> Vec<Vec<Candidate>> {
        let light = plane(w, h, gray);
        let dark = light.map(|v| 255 - v);
        let level: Vec<u8> = light
            .data
            .iter()
            .map(|&v| ((u16::from(v) + 16) / 32) as u8)
            .collect();
        let mut level_counts = [0usize; 9];
        for &step in &level {
            level_counts[step as usize] += 1;
        }
        let planes = BandPlanes {
            saturated: light.map(|_| 0),
            luma: light.clone(),
            light,
            dark,
            level,
            level_counts,
        };
        let band = Rect::new(origin.0, origin.1, w as u32, h as u32);
        let mut marks = known
            .iter()
            .map(|group| vec![Mark::default(); group.len()])
            .collect();
        let mut inks = known.iter().map(|_| None).collect();
        let mut groups = known;
        collect(&planes, band, &mut groups, &mut marks, &mut inks).unwrap();
        groups
    }

    /// 暗い面 (40) の上の、幅 28・高さ 10 の縦線の列 (値は `ink(x)`)。`other(x, y)` が `Some` の
    /// 画素は、線でなければその値。
    fn bars(
        ink: impl Fn(usize) -> u8,
        other: impl Fn(usize, usize) -> Option<u8>,
    ) -> impl Fn(usize, usize) -> u8 {
        move |x, y| {
            if (30..60).contains(&x) && (15..25).contains(&y) && (x - 30) % 6 < 4 {
                ink(x)
            } else {
                other(x, y).unwrap_or(40)
            }
        }
    }

    /// [`bars`] の面 (90 × 40、帯の左上は `(3, 5)`) から取り出すラベル。
    fn read_bars(
        ink: impl Fn(usize) -> u8,
        other: impl Fn(usize, usize) -> Option<u8>,
        known: Vec<Vec<Candidate>>,
    ) -> Vec<Vec<Seen>> {
        seen_groups(&detect((90, 40), (3, 5), known, bars(ink, other)))
    }

    /// [`bars`] の線がすべて同じ値のときのラベル。高さが 12 以下なので、上下に 1 行の余白を足して
    /// 3 倍に拡大した入力面になる。
    const BARS: Seen = ((33, 20, 28, 10), (108, 42, 0x476e_e801_1697_ab45));

    /// 暗い面 (`bg`) の上の、高さ `h`・幅 `w` の縦線の列。線の左右の端の列は中より暗く、枠の
    /// すぐ外には 1 画素の薄い縁がある。
    fn soft_bars(h: usize, bg: u8, w: usize) -> impl Fn(usize, usize) -> u8 {
        move |x, y| {
            let (left, top) = (20, 13);
            let rows = top..top + h;
            let line = (left..left + w).contains(&x) && (x - left) % 8 < 4;
            if line && rows.contains(&y) {
                if matches!((x - left) % 8, 0 | 3) {
                    170
                } else {
                    230
                }
            } else if (line && (y + 1 == top || y == top + h))
                || (rows.contains(&y) && (x + 1 == left || x == left + w))
            {
                90
            } else {
                bg
            }
        }
    }

    /// [`soft_bars`] の面 (帯の左上は `(7, 2)`) から取り出すラベル。
    fn read_soft_bars(h: usize, bg: u8, w: usize) -> Vec<Vec<Candidate>> {
        detect((w + 40, h + 26), (7, 2), Vec::new(), soft_bars(h, bg, w))
    }

    /// 線の左の 4 列を、面と同じ明るさで面とはつながっていない島にする。島は `rows` 行で、
    /// まわりを 1 画素の別の明るさ (100) が囲む。
    fn island(rows: usize) -> impl Fn(usize, usize) -> Option<u8> {
        move |x, y| {
            let ring = (25..30).contains(&x) && (14..16 + rows).contains(&y);
            let inside = (26..29).contains(&x) && (15..15 + rows).contains(&y);
            (ring && !inside).then_some(100)
        }
    }

    #[test]
    fn a_stacked_unit_is_split_beside_digits_that_span_both_rows() {
        let groups = detect((160, 48), (12, 9), Vec::new(), stacked_unit);
        assert_eq!(seen_groups(&groups), [STACKED_UNIT_LABELS.to_vec()]);
    }

    #[test]
    fn a_label_needs_the_surface_on_both_sides_of_half_its_rows() {
        let none = |_: usize, _: usize| None::<u8>;
        assert_eq!(read_bars(|_| 230, none, Vec::new()), [vec![BARS]]);
        for side in [26..30, 58..62] {
            // 線のすぐ横の 4 列が面でない行が 5 行 (10 行のちょうど半分) なら残し、6 行なら捨てる
            let blocked = |rows: usize| {
                let other = |x: usize, y: usize| {
                    (side.contains(&x) && (15..15 + rows).contains(&y)).then_some(100)
                };
                read_bars(|_| 230, other, Vec::new())
            };
            assert_eq!(blocked(5), [vec![BARS]], "{side:?}");
            assert!(blocked(6).is_empty(), "{side:?}");
            // 片側にしか面が無い
            assert!(blocked(10).is_empty(), "{side:?}");
        }
        // 4 列のうち 1 列でも面が見えれば、その行は数える
        for side in [27..30, 58..61] {
            let other =
                |x: usize, y: usize| (side.contains(&x) && (15..25).contains(&y)).then_some(100);
            assert_eq!(read_bars(|_| 230, other, Vec::new()), [vec![BARS]]);
        }
        // 同じ明るさでも、面とつながっていない島は面に数えない (島の行と、島を囲む下の 1 行)
        assert_eq!(read_bars(|_| 230, island(4), Vec::new()), [vec![BARS]]);
        assert!(read_bars(|_| 230, island(5), Vec::new()).is_empty());
    }

    #[test]
    fn a_label_needs_a_stroke_stronger_than_its_faint_ink() {
        let none = |_: usize, _: usize| None::<u8>;
        // 面 (40) から白までの半分 (147) より明るい画素が要る
        assert_eq!(read_bars(|_| 148, none, Vec::new()), [vec![BARS]]);
        assert!(read_bars(|_| 147, none, Vec::new()).is_empty());
        // インクは、面から白までの 1/3 (111) より明るい画素。最後の線が 112 なら行に入り、111 なら
        // 入らない
        let last = |value: u8| move |x: usize| if x >= 54 { value } else { 230 };
        assert_eq!(
            read_bars(last(112), none, Vec::new()),
            [vec![((33, 20, 28, 10), (108, 42, 0x3817_6e0f_2c94_91dd))]]
        );
        assert_eq!(
            read_bars(last(111), none, Vec::new()),
            [vec![((33, 20, 22, 10), (90, 42, 0x12c2_54fa_326a_dd99))]]
        );
    }

    #[test]
    fn a_label_that_half_overlaps_a_known_line_is_dropped() {
        let none = |_: usize, _: usize| None::<u8>;
        let read = |known: Rect| read_bars(|_| 230, none, vec![vec![projected(known)]]);
        let kept = |known: (u32, u32, u32, u32)| vec![vec![(known, (0, 0, 0))], vec![BARS]];
        let dropped = |known: (u32, u32, u32, u32)| vec![vec![(known, (0, 0, 0))]];
        // 同じ大きさの行と、幅 28 のうち 14 列 (ちょうど半分) が重なれば捨て、13 列なら残す
        assert_eq!(read(Rect::new(47, 20, 28, 10)), dropped((47, 20, 28, 10)));
        assert_eq!(read(Rect::new(48, 20, 28, 10)), kept((48, 20, 28, 10)));
        // 半分は、小さい方 (4 × 4) の面積で測る
        assert_eq!(read(Rect::new(59, 26, 4, 4)), dropped((59, 26, 4, 4)));
        assert_eq!(read(Rect::new(60, 26, 4, 4)), kept((60, 26, 4, 4)));
    }

    #[test]
    fn long_lines_on_a_dark_surface_keep_their_own_contrast() {
        let read = |h, bg, w| seen_groups(&read_soft_bars(h, bg, w));
        // 高さ 14 以上、面が 48 以下、幅が高さの 6 倍以上なら、面との差をそのまま反転した入力面。
        // 行の外の 1 画素と、左右に高さの 1/3、上下に 1 画素の面の色が付く
        let native = read_soft_bars(14, 48, 84);
        assert_eq!(
            seen_groups(&native),
            [vec![((27, 15, 84, 14), (96, 18, 0xd9a4_7b84_43f1_6f05))]]
        );
        let input = native[0][0].normalized.as_ref().unwrap();
        assert_eq!(input.row(0)[..12], [207; 12]);
        assert_eq!(
            input.row(1)[..12],
            [207, 207, 207, 207, 207, 207, 165, 165, 165, 165, 207, 207]
        );
        assert_eq!(
            input.row(2)[..12],
            [207, 207, 207, 207, 207, 165, 85, 25, 25, 85, 207, 207]
        );
        // 条件を 1 つずつ外すと、インクの最大を黒、面を白に伸ばした入力面になる
        let stretched = read_soft_bars(13, 48, 84);
        assert_eq!(
            seen_groups(&stretched),
            [vec![((27, 15, 84, 13), (94, 13, 0x19bc_352d_f657_447d))]]
        );
        let input = stretched[0][0].normalized.as_ref().unwrap();
        assert_eq!(
            input.row(0)[..12],
            [255, 255, 255, 255, 255, 85, 0, 0, 85, 255, 255, 255]
        );
        assert_eq!(
            read(14, 49, 84),
            [vec![((27, 15, 84, 14), (94, 14, 0x72ae_181a_17eb_3b15))]]
        );
        assert_eq!(
            read(14, 48, 83),
            [vec![((27, 15, 83, 14), (93, 14, 0x9ad7_d5dd_8473_830f))]]
        );
        // 高さ 12 以下は、上下に 1 行の余白を足して 3 倍に拡大する。13 は拡大しない
        assert_eq!(
            read(12, 48, 84),
            [vec![((27, 15, 84, 12), (276, 48, 0x92a0_414d_bbd0_ca7d))]]
        );
    }
}
