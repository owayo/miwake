//! 背景の罫線などで射影が画面やカード列を一行にまとめた場合、その領域の
//! 色面・明暗のそろった面を探し、面内の文字の列と行を分ける。
//!
//! 帯 (まとめられた行) ごとに、[`planes`] が画素を検出器の使う面に分け、色面 ([`color`])、明暗の
//! そろった面 ([`neutral`])、面が途切れた所の線と平らな面 ([`strokes`]) の順にラベルを探す。面の
//! ルビは、ページの行と同じ材料 (ラベルにする前のインクの射影の行。[`rows`]) で親子を決めて行から
//! 外し、ルビを記録するときは親の行のラベルに付ける。

mod color;
mod geometry;
mod ground;
mod input;
mod neutral;
mod planes;
mod rows;
mod strokes;

use miwake_core::{Image, Rect, Result};

use crate::Direction;
use crate::diagnostics::{Inversion, LineMethod, LineOrigin, PanelRefinement, RubySplit};
use crate::layout::{Candidate, Lines};
use crate::plane::Plane;
use crate::ruby;
use geometry::overlaps_half_of_smaller;
use planes::BandPlanes;
use rows::{PanelInk, ink_rows};

/// 射影が大きな領域を 1 行にまとめた横書きの行を、その中のラベルに分け直す。ラベルが見つからない
/// 行はそのまま残す。
///
/// ラベルのうちのルビ ([`detach_ruby`]) は行から外す。ページの行のルビを記録しているとき
/// (`lines.layout.ruby` が `Some`。[`Options::ruby_separation`](crate::Options::ruby_separation)) は、
/// その矩形を親の行のルビにして、最終の行の順の記録 ([`PanelRefinement::ruby`]) も残す。
///
/// ページを反転しなかったとき (`inversion`。`gray` は二値化したグレー) は、暗いページの地の上の明るい
/// 字の行を、明るい面の上で読み直す ([`place_ground_lines`])。小さいボタンの切り出しでは、
/// ボタンのラベルだけを取り出すか、横にある見出しと一緒に読む ([`small_button_line`])。
pub(crate) fn refine(
    image: &Image,
    gray: &Plane,
    inversion: &Inversion,
    lines: &mut Lines,
) -> Result<()> {
    let include_ruby = lines.layout.ruby.is_some();
    let mut origins: Vec<LineOrigin> = (0..lines.candidates.len()).map(LineOrigin::Kept).collect();
    let mut changed = split_bands(image, lines, &mut origins, include_ruby)?;
    let mut light_panels = Vec::new();
    if !inversion.inverted {
        changed |= place_ground_lines(
            image,
            gray,
            inversion.threshold,
            &mut lines.candidates,
            &mut origins,
            &mut light_panels,
            include_ruby,
        )?;
        if !changed
            && image.height() < 64
            && let [line] = lines.candidates.as_mut_slice()
            && line.direction == Direction::Horizontal
            && line.rect.width == image.width()
            && let Some(label) = small_button_line(gray, inversion.threshold, line.rect)?
        {
            *line = label;
            origins[0] = LineOrigin::PanelLabel(0);
            changed = true;
        }
    }
    if changed {
        let final_lines = lines.candidates.iter().map(|c| c.rect).collect();
        let ruby = include_ruby.then(|| {
            lines
                .candidates
                .iter()
                .map(|c| RubySplit {
                    body: c.rect,
                    ruby: c.ruby.clone(),
                })
                .collect()
        });
        lines.layout.panel_refinement = Some(PanelRefinement {
            method: lines.layout.method,
            before: std::mem::replace(&mut lines.layout.lines, final_lines),
            origins,
            ruby,
            light_panels,
        });
        lines.layout.method = LineMethod::ColorPanels;
    }
    Ok(())
}

/// 暗い地と一緒にページの幅いっぱいの 1 行にした小さいボタン。明るい部分を空き列で区切り、
/// 左右のどちらかの端に、四辺が明るく内側にだけ暗い字のある面が 1 つあるときに限る。
/// 上下に余白を含める前の行は、ページの上下の端には届かないこともある。
fn small_button_line(gray: &Plane, threshold: u8, line: Rect) -> Result<Option<Candidate>> {
    use crate::plane::ink_bounds;
    use crate::profile::{column_counts, runs};

    let light = gray.map(|v| if v > threshold { 0 } else { 255 });
    let bounds = ink_bounds(&light, gray.bounds());
    if bounds.x == 0
        || bounds.y == 0
        || bounds.right() == gray.width as u64
        || bounds.bottom() == gray.height as u64
        || bounds.width < bounds.height
        || !line.contains(&bounds)
    {
        return Ok(None);
    }
    let columns = column_counts(&light, |v| v == 0);
    let xs = bounds.x as usize..bounds.right() as usize;
    let height = bounds.height as usize;
    let mut panels = runs(xs.clone(), 0, |x| columns[x] > 0).filter(|r| {
        (r.start == xs.start || r.end == xs.end)
            && r.len() >= height
            && columns[r.start] == height
            && columns[r.end - 1] == height
    });
    let Some(cols) = panels.next() else {
        return Ok(None);
    };
    let panel = Rect::new(
        cols.start as u32,
        bounds.y,
        cols.len() as u32,
        bounds.height,
    );
    if panels.next().is_some()
        || (panel == bounds && (line != gray.bounds() || cols.len() < gray.width.div_ceil(2)))
    {
        return Ok(None);
    }
    // 余白の狭いボタンでは、明るさの同じ画素が面の 2/3 に届かないことがある。
    // 明るい段 (112 以上) の左上を地とし、地から黒までの 1/3 を超えて暗い画素も字に含める。
    let background = gray.at(panel.x as usize, panel.y as usize);
    if background < 112 || background <= threshold {
        return Ok(None);
    }
    let faint = background - background / 3;
    let dark = gray.map(|v| if v <= threshold || v < faint { 0 } else { 255 });
    let rect = ink_bounds(&dark, panel);
    if !geometry::is_label_sized(rect.width as usize, rect.height as usize)
        || rect.x == panel.x
        || rect.y == panel.y
        || rect.right() == panel.right()
        || rect.bottom() == panel.bottom()
    {
        return Ok(None);
    }
    // 字のない塗りつぶしや、暗い地を囲んだ明るい枠も除く。
    let Some(pixels) = single_row_ink(&dark, rect) else {
        return Ok(None);
    };
    if pixels == rect.area() || pixels > panel.area() / 2 {
        return Ok(None);
    }
    if panel != bounds {
        return heading_with_button(gray, &light, bounds, panel);
    }
    let xs = rect.x as usize..rect.right() as usize;
    let ys = rect.y as usize..rect.bottom() as usize;
    let input = input::button_input(gray, xs, ys, background)?;
    Ok(Some(Candidate::label(rect, input)))
}

/// 見出しかラベルのインクの画素数。途中に空行があれば複数行なので返さない。
fn single_row_ink(binary: &Plane, rect: Rect) -> Option<u64> {
    let xs = rect.x as usize..rect.right() as usize;
    let mut pixels = 0;
    for y in rect.y as usize..rect.bottom() as usize {
        let count = binary.row(y)[xs.clone()]
            .iter()
            .filter(|&&v| v == 0)
            .count();
        if count == 0 {
            return None;
        }
        pixels += count as u64;
    }
    Some(pixels)
}

/// ボタンの横に、ボタンと同じ段の明るい字があるか。明暗を入れ替えた画像で 1 行として
/// 読み直し、見出しもボタンも切れていないときだけ、その枠と濃淡を使う。
fn heading_with_button(
    gray: &Plane,
    light: &Plane,
    bounds: Rect,
    panel: Rect,
) -> Result<Option<Candidate>> {
    use crate::binarize::Ink;
    use crate::layout;
    use crate::plane::ink_bounds;

    let left = if panel.x == bounds.x {
        panel.right() as u32
    } else {
        bounds.x
    };
    let beside = Rect::new(left, bounds.y, bounds.width - panel.width, bounds.height);
    let heading = ink_bounds(light, beside);
    if heading.width < heading.height
        || heading.height * 2 < panel.height
        || -closeness(heading, panel) > i64::from(panel.height)
    {
        return Ok(None);
    }
    // 塗りの面と、字が詰まっていても上下の辺がつながる別のボタンは、見出しにしない。
    let Some(pixels) = single_row_ink(light, heading) else {
        return Ok(None);
    };
    let xs = heading.x as usize..heading.right() as usize;
    let edges = [heading.y as usize, heading.bottom() as usize - 1];
    if pixels * 3 >= heading.area() * 2
        || edges
            .iter()
            .all(|&y| !light.row(y)[xs.clone()].contains(&255))
    {
        return Ok(None);
    }
    let inverted = gray.map(|v| 255 - v);
    let mut lines = layout::detect_lines(light, &inverted, Ink::Strokes, false)?;
    layout::include_row_margins(light, Ink::Strokes, &mut lines);
    let [line] = lines.candidates.as_slice() else {
        return Ok(None);
    };
    let rect = line.rect;
    if line.direction != Direction::Horizontal || !rect.contains(&bounds) {
        return Ok(None);
    }
    let xs = rect.x as usize..rect.right() as usize;
    let pixels = (rect.y as usize..rect.bottom() as usize)
        .flat_map(|y| inverted.row(y)[xs.clone()].iter().copied())
        .collect();
    let input = Plane::from_vec(rect.width as usize, rect.height as usize, pixels);
    Ok(Some(Candidate::label(rect, input)))
}

/// 射影が大きな領域を 1 行にまとめた横書きの行 (高さ 64 以上、幅がページの幅の半分以上、ページの高さの
/// 1/3 以上か幅が高さの 6 倍以上) を、その中のラベルに置き換える。`origins` は行と同じ並びの由来。
/// 置き換えたら真。
fn split_bands(
    image: &Image,
    lines: &mut Lines,
    origins: &mut Vec<LineOrigin>,
    include_ruby: bool,
) -> Result<bool> {
    let merged = |c: &Candidate| {
        c.direction == Direction::Horizontal
            && c.rect.height >= 64
            && (c.rect.height >= image.height().div_ceil(3) || c.rect.width / c.rect.height >= 6)
            && c.rect.width >= image.width().div_ceil(2)
    };
    if !lines.candidates.iter().any(merged) {
        return Ok(false);
    }
    let mut refined = Vec::new();
    let mut changed = false;
    origins.clear();
    for (parent, c) in std::mem::take(&mut lines.candidates)
        .into_iter()
        .enumerate()
    {
        if merged(&c) {
            let labels = labels_in_band(image, c.rect, include_ruby)?;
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
    lines.candidates = refined;
    Ok(changed)
}

/// 反転しなかった暗いページで、明るい面の上のページの地から読んだ行 ([`ground::find`]) を、行の列に
/// 入れる。`origins` は行と同じ並びの由来、`light_panels` には、行を入れた明るい面を足す。入れたら真。
///
/// 面の中の行は、今ある行 (面に収まる行) を使う。無ければ、面と面の上の範囲にまたがる行 (面と見出しを
/// まとめた帯) を、面の中のラベル ([`labels_in_band`]) に置き換える。面の中の行を確保できない面は、
/// 何も変えない。
///
/// 範囲の中に中心がある今の行のうち、読んだ行の左右の端 (行の高さの半分まで内側) までを覆い、上下が
/// 半分以上重なる行は、同じ行を読めているので残し、読んだ行は足さない (読んだ行がルビの親なら、ルビを
/// 付けるために置き換える)。読んだ行と、小さい方の半分以上が重なる今の行 (行の切れ端) と、半分以上が
/// ルビの矩形に入る今の行は、外す。範囲の中の行は上から、面の中の行はその後に、今の順のまま並べる。
fn place_ground_lines(
    image: &Image,
    gray: &Plane,
    threshold: u8,
    candidates: &mut Vec<Candidate>,
    origins: &mut Vec<LineOrigin>,
    light_panels: &mut Vec<Rect>,
    include_ruby: bool,
) -> Result<bool> {
    let mut changed = false;
    for found in ground::find(image, gray, threshold, include_ruby)? {
        let (panel, range) = (found.panel, found.range);
        // 面と、面の上の範囲の上下に収まるか
        let spans = |r: &Rect| r.y + 2 >= range.y && r.bottom() <= panel.bottom() + 2;
        let members: Vec<usize> = (0..candidates.len())
            .filter(|&i| panel.contains(&candidates[i].rect))
            .collect();
        let bands: Vec<usize> = (0..candidates.len())
            .filter(|&i| {
                let r = candidates[i].rect;
                r.intersection(&panel).is_some() && r.intersection(&range).is_some()
            })
            .collect();
        // 小さいページでは帯が面の下端を越えて、ページ下部の余白まで広がる。読み直す範囲と面以外が
        // 地だけなら面と地の行に分けられる。面の横や下の別の画も覆う帯は、その中の字を失わないよう残す。
        if bands.iter().any(|&i| {
            let r = candidates[i].rect;
            let xs = r.x as usize..r.right() as usize;
            let mut ys = r.y as usize..r.bottom() as usize;
            ys.any(|y| {
                if (range.y as usize..panel.y as usize).contains(&y) {
                    return false;
                }
                let row = gray.row(y);
                if (panel.y as usize..panel.bottom() as usize).contains(&y) {
                    row[xs.start..xs.start.max(panel.x as usize)]
                        .iter()
                        .chain(&row[xs.end.min(panel.right() as usize)..xs.end])
                        .any(|&v| v > threshold)
                } else {
                    row[xs.clone()].iter().any(|&v| v > threshold)
                }
            })
        }) {
            continue;
        }
        let region: Vec<usize> = (0..candidates.len())
            .filter(|&i| {
                let r = candidates[i].rect;
                let (cx, cy) = (
                    u64::from(r.x) + u64::from(r.width) / 2,
                    u64::from(r.y) + u64::from(r.height) / 2,
                );
                !members.contains(&i)
                    && !bands.contains(&i)
                    && spans(&r)
                    && (u64::from(range.x)..range.right()).contains(&cx)
                    && (u64::from(range.y)..range.bottom()).contains(&cy)
            })
            .collect();
        if bands
            .iter()
            .chain(&region)
            .chain(&members)
            .any(|&i| candidates[i].direction == Direction::Vertical)
        {
            continue;
        }
        let (added, mut removed) =
            ground_line_changes(found.lines, &region, candidates, include_ruby);
        if added.is_empty() {
            continue;
        }
        // 面の中の行は、面に収まる今の行。無ければ面のラベルを読み、暗いラベルが無い面 (字の面でない
        // もの) は何も変えない。面と範囲にまたがる帯は、読んだ行と面の中の行に置き換える
        let labels = if members.is_empty() {
            let labels = labels_in_band(image, panel, include_ruby)?;
            if labels.is_empty() {
                continue;
            }
            if bands.is_empty() { Vec::new() } else { labels }
        } else {
            Vec::new()
        };
        removed.extend(&bands);
        removed.sort_unstable();
        removed.dedup();
        let parent = bands.first().map(|&i| origins[i]);
        let k = light_panels.len();
        light_panels.push(panel);
        // 範囲の中の行と面の中の行を、今の列の、そのどれかがあった最初の位置に並べ直す
        let mut region_items: Vec<(Candidate, LineOrigin)> = Vec::new();
        let mut panel_items: Vec<(Candidate, LineOrigin)> = Vec::new();
        let mut rest: Vec<(Candidate, LineOrigin)> = Vec::new();
        let mut at = None;
        for (i, (c, o)) in std::mem::take(candidates)
            .into_iter()
            .zip(std::mem::take(origins))
            .enumerate()
        {
            let placed = removed.contains(&i) || members.contains(&i) || region.contains(&i);
            if placed && at.is_none() {
                at = Some(rest.len());
            }
            if removed.contains(&i) {
                continue;
            }
            if members.contains(&i) {
                panel_items.push((c, o));
            } else if region.contains(&i) {
                region_items.push((c, o));
            } else {
                rest.push((c, o));
            }
        }
        region_items.extend(added.into_iter().map(|line| (line, LineOrigin::Ground(k))));
        region_items.sort_by_key(|(c, _)| (c.rect.y, c.rect.x));
        let label_origin = match parent {
            Some(LineOrigin::Kept(i) | LineOrigin::PanelLabel(i)) => LineOrigin::PanelLabel(i),
            _ => LineOrigin::Ground(k),
        };
        panel_items.extend(labels.into_iter().map(|label| (label, label_origin)));
        // 範囲にも面にも今の行が無ければ、読んだ行より下にある最初の行の前に入れる
        let top = region_items[0].0.rect.y;
        let at = at.unwrap_or_else(|| {
            rest.iter()
                .position(|(c, _)| c.rect.y >= top)
                .unwrap_or(rest.len())
        });
        let tail = rest.split_off(at);
        for (c, o) in rest
            .into_iter()
            .chain(region_items)
            .chain(panel_items)
            .chain(tail)
        {
            candidates.push(c);
            origins.push(o);
        }
        changed = true;
    }
    Ok(changed)
}

/// 読み直した行のうち、元の候補に加える行と、置き換える候補の添字。採用した行のルビだけを照合する。
fn ground_line_changes(
    lines: Vec<Candidate>,
    region: &[usize],
    candidates: &[Candidate],
    include_ruby: bool,
) -> (Vec<Candidate>, Vec<usize>) {
    let mut removed = Vec::new();
    let mut added = Vec::new();
    for mut line in lines {
        // 同じ行: 読んだ行の左右の端から、行の高さの半分の内側までを覆い、上下が半分以上重なる。
        // ルビの親の行は、ルビを付けるので、今の行と置き換える
        let l = line.rect;
        let slack = u64::from(l.height / 2);
        let same_line = region.iter().any(|&i| {
            let r = candidates[i].rect;
            u64::from(r.x) <= u64::from(l.x) + slack
                && r.right() + slack >= l.right()
                && vertical_overlap(&r, &l) * 2 >= u64::from(l.height)
        });
        if same_line && line.ruby.is_empty() {
            continue;
        }
        removed.extend(region.iter().copied().filter(|&i| {
            let r = candidates[i].rect;
            overlaps_half_of_smaller(&r, &line.rect)
                || line.ruby.iter().any(|ruby| {
                    r.intersection(ruby)
                        .is_some_and(|o| o.area() * 2 >= r.area())
                })
        }));
        if !include_ruby {
            line.ruby.clear();
        }
        added.push(line);
    }
    (added, removed)
}

/// 1 つの面の、ラベルとその印、ラベルにする前の面のインク。
type PanelLabels = (Vec<(Candidate, Mark)>, PanelInk);

/// ラベルの、ルビの親子の判定に使う印。グループと同じ並びで持つので、後の検出 (平らな面) がラベルを
/// 置き換えても、同じ位置の印が残る。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Mark {
    /// 1 つのまとまりを上下の段に分けたラベルの、まとまりの番号 (帯の中で一意)。
    pub(super) stack: Option<usize>,
    /// 面の端で切れた行 (行のすぐ上か下に、面の地に囲まれていないインクが続く)。面のインクは面の中しか
    /// 持たないので、行の高さが字の高さではない。
    pub(super) clipped: bool,
}

/// 帯 `band` の中のラベルを、読む順に返す。面ごとにルビを外す ([`detach_ruby`])。`include_ruby` なら、
/// 外したルビの矩形を親の行に付ける。
///
/// 検出器の順には意味がある。明暗のそろった面は、先に見つかったラベルと重なるラベルを捨てる。線は、
/// それまでに何も見つからなかったときだけ探す。平らな面は、先に見つかった行を置き換えることがある。
///
/// 面の順は、ルビを外す前のラベルで決める。面の先頭がルビのとき、ルビを外した後の本文の位置で
/// 並べると、隣の面と同じ段に入らなくなることがある。
fn labels_in_band(image: &Image, band: Rect, include_ruby: bool) -> Result<Vec<Candidate>> {
    let planes = BandPlanes::new(image, band)?;
    let mut groups = Vec::new();
    let mut marks = Vec::new();
    let mut inks = Vec::new();
    color::collect(&planes, band, &mut groups, &mut marks, &mut inks)?;
    neutral::collect(&planes, band, &mut groups, &mut marks, &mut inks)?;
    if groups.is_empty() {
        strokes::collect(&planes.light, band, &mut groups)?;
    }
    strokes::collect_flat_fields(&planes.light, band, &mut groups)?;
    // 線と平らな面の検出が足したグループ (1 行ずつ) には、印も、面のインクも無い
    marks.extend(
        groups[marks.len()..]
            .iter()
            .map(|group| vec![Mark::default(); group.len()]),
    );
    inks.resize_with(groups.len(), || None);
    let groups = reading_order(
        groups.into_iter().zip(marks).zip(inks).collect(),
        |((group, _), _)| group[0].rect,
    );
    let mut labels = Vec::new();
    for ((mut group, marks), ink) in groups {
        if let Some(ink) = &ink {
            detach_ruby(&mut group, &marks, ink, include_ruby);
        }
        labels.extend(group);
    }
    Ok(labels)
}

/// グループ (1 つの面のラベルの列) のうち、ルビのラベルを外す。`marks` はラベルごとの印、`ink` は面の
/// ラベルにする前のインク。`include_ruby` なら、外したラベルの矩形を、親の行のラベルのルビに足す
/// (グループの中の順)。
///
/// 親子は、ページの行と同じ材料と決まりで、行の単位で決める。行は面のインク ([`PanelInk`]。ページの
/// 二値化に見える色のついた印や、面の辺まで届く罫も持つ) の射影の行 ([`ink_rows`]) で、行のインクの
/// 範囲 (ラベルにならない罫線・点・アイコンも含む) を [`ruby::parents`] に渡す。ラベル
/// は、上下の重なりがいちばん大きい行に入る。子と決まった行のラベルを外し、親の行のラベルのうち、
/// 左右がいちばん重なるもの (重ならなければ、いちばん近いもの) に付ける。親の行にラベルが無ければ
/// 外さない。親は外さないので、グループは空にならない。
///
/// 面だけの事情 (ページの行には無い) で、次の行の組は親子にしない。
///
/// - 面の端で切れたラベル ([`Mark::clipped`]) が子の行にある。高さが字の高さではない。
/// - 1 つのまとまりを上下の段に分けた段 ([`Mark::stack`] が同じ) が、子の行と親の行にある。
///
/// 何段にもまたがるラベル ([`spans_rows`]。人物の絵など) は、会話の窓の行を 1 つにまとめないように、
/// 射影から除く。そのうち字の段のもの (両方の段にまたがる大きな数など) は、行の組ごとに足して確かめ
/// 直す ([`with_spanning`])。
fn detach_ruby(group: &mut Vec<Candidate>, marks: &[Mark], ink: &PanelInk, include_ruby: bool) {
    let rects: Vec<Rect> = group.iter().map(|c| c.rect).collect();
    let spanning: Vec<bool> = (0..rects.len()).map(|k| spans_rows(&rects, k)).collect();
    let pictures: Vec<Rect> = rects
        .iter()
        .zip(&spanning)
        .filter_map(|(&r, &s)| s.then_some(r))
        .collect();
    let rows = ink_rows(ink, &pictures);
    // ラベルの入る行。何段にもまたがるラベルは、どの行にも入れない
    let row_of: Vec<Option<usize>> = rects
        .iter()
        .zip(&spanning)
        .map(|(r, &s)| if s { None } else { deepest_row(r, &rows) })
        .collect();
    let members = |row: usize| -> Vec<usize> {
        (0..rects.len())
            .filter(|&i| row_of[i] == Some(row))
            .collect()
    };
    let mut owners = vec![None; rects.len()];
    for (child, parent) in ruby::parents(&rows, |_| Direction::Horizontal)
        .into_iter()
        .enumerate()
    {
        let Some(parent) = parent else {
            continue;
        };
        let (children, bodies) = (members(child), members(parent));
        let stacked = children.iter().any(|&i| {
            bodies
                .iter()
                .any(|&j| marks[i].stack.is_some() && marks[i].stack == marks[j].stack)
        });
        if bodies.is_empty()
            || stacked
            || children.iter().any(|&i| marks[i].clipped)
            || !with_spanning(rows[child], rows[parent], &pictures)
        {
            continue;
        }
        for i in children {
            owners[i] = bodies
                .iter()
                .copied()
                .max_by_key(|&j| closeness(rects[i], rects[j]));
        }
    }
    if include_ruby {
        for (&rect, owner) in rects.iter().zip(&owners) {
            if let Some(parent) = *owner {
                group[parent].ruby.push(rect);
            }
        }
    }
    *group = std::mem::take(group)
        .into_iter()
        .zip(owners)
        .filter_map(|(c, owner)| owner.is_none().then_some(c))
        .collect();
}

/// ラベル `k` (`rects` の番号) が、何段にもまたがるか (上下に離れた 2 つのラベルに、上下が重なる)。
fn spans_rows(rects: &[Rect], k: usize) -> bool {
    let target = rects[k];
    // 重なるラベルに共通の行がなくなれば、下端が最も上のものと上端が最も下のものは離れている。
    let (mut min_bottom, mut max_top) = (u64::MAX, 0);
    for (i, r) in rects.iter().enumerate() {
        if i != k && vertical_overlap(r, &target) > 0 {
            min_bottom = min_bottom.min(r.bottom());
            max_top = max_top.max(u64::from(r.y));
            if min_bottom <= max_top {
                return true;
            }
        }
    }
    false
}

/// ラベル `rect` の上下の範囲といちばん重なる行 (`rows` の番号)。重なる行が無ければ `None`。
fn deepest_row(rect: &Rect, rows: &[Rect]) -> Option<usize> {
    (0..rows.len())
        .filter(|&r| vertical_overlap(rect, &rows[r]) > 0)
        .max_by_key(|&r| vertical_overlap(rect, &rows[r]))
}

/// 何段にもまたがるラベル `spanning` のうち字の段のもの (高さが、子の行 `child` の上端から親の行
/// `parent` の下端までの 2 倍以下) を、上下が重なるか接する行に足しても、2 つの行が親子の形
/// ([`ruby::can_attach`]) で、あいだに空いた行があるか。足すものが無ければ真。
///
/// ページの行なら、両方の行にまたがる数は 2 つの行を 1 つにまとめ、片方の行にだけかかる大きな字は、
/// その行を高く広くする。面では射影から除いたので、ここで足して確かめる。2 倍より高いもの (人物の
/// 絵など) は足さない。
fn with_spanning(child: Rect, parent: Rect, spanning: &[Rect]) -> bool {
    let span = parent.bottom().saturating_sub(u64::from(child.y));
    let touches = |a: &Rect, b: &Rect| a.bottom().min(b.bottom()) >= u64::from(a.y.max(b.y));
    let (mut c, mut p) = (child, parent);
    for s in spanning.iter().filter(|s| u64::from(s.height) <= span * 2) {
        if touches(s, &child) {
            c = enclose(c, *s);
        }
        if touches(s, &parent) {
            p = enclose(p, *s);
        }
    }
    (c, p) == (child, parent)
        || (u64::from(p.y) > c.bottom() && ruby::can_attach(c, p, Direction::Horizontal))
}

/// 2 つの矩形の上下の範囲の重なり (重ならなければ 0)。
fn vertical_overlap(a: &Rect, b: &Rect) -> u64 {
    a.bottom()
        .min(b.bottom())
        .saturating_sub(u64::from(a.y.max(b.y)))
}

/// 2 つの矩形の左右の近さ。重なる幅 (重ならなければ、あいだの幅を負にした値)。
fn closeness(a: Rect, b: Rect) -> i64 {
    a.right().min(b.right()) as i64 - i64::from(a.x.max(b.x))
}

/// 2 つの矩形を囲む最小の矩形。
fn enclose(a: Rect, b: Rect) -> Rect {
    let (x, y) = (a.x.min(b.x), a.y.min(b.y));
    let (right, bottom) = (a.right().max(b.right()), a.bottom().max(b.bottom()));
    Rect::new(
        x,
        y,
        (right - u64::from(x)) as u32,
        (bottom - u64::from(y)) as u32,
    )
}

/// グループを読む順に並べる。`first` は、グループの先頭のラベルの矩形。
///
/// 見つけた順 (明るさの段の順など) は、ページを読む順と関係が無い。先頭のラベルの上端で並べ、上端が
/// 行の最初のグループの上端 + 高さの半分までのグループを同じ行として、左から読む。グループの中の順は
/// 変えないので、1 つの面の上下 2 段は離れない。
fn reading_order<T>(mut groups: Vec<T>, first: impl Fn(&T) -> Rect) -> Vec<T> {
    groups.sort_by_key(|group| first(group).y);
    let mut remaining = groups.as_mut_slice();
    while let Some(head) = remaining.first() {
        let anchor = first(head);
        let end = remaining.partition_point(|group| first(group).y <= anchor.y + anchor.height / 2);
        let (row, tail) = remaining.split_at_mut(end);
        row.sort_by_key(|group| first(group).x);
        remaining = tail;
    }
    groups
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Options;
    use crate::diagnostics::Preparation;
    use crate::testutil::{STACKED_UNIT_LABELS, plane, seen, stacked_unit, tiny_engine};
    use miwake_core::{Layout, PixelFormat, SampleType};
    use std::ops::Range;

    #[test]
    fn spanning_matches_all_pairs_of_overlapping_labels() {
        let mut seed = 0xa7c5_28d1_u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for _ in 0..500 {
            let rects: Vec<_> = (0..1 + next() % 24)
                .map(|_| Rect::new(next() % 32, next() % 32, 1 + next() % 16, 1 + next() % 16))
                .collect();
            for (k, target) in rects.iter().enumerate() {
                let crossed: Vec<_> = rects
                    .iter()
                    .enumerate()
                    .filter(|&(i, r)| i != k && vertical_overlap(r, target) > 0)
                    .map(|(_, r)| r)
                    .collect();
                let expected = crossed
                    .iter()
                    .any(|a| crossed.iter().any(|b| a.bottom() <= u64::from(b.y)));
                assert_eq!(spans_rows(&rects, k), expected, "{rects:?}, k={k}");
            }
        }
    }

    #[test]
    fn a_grid_of_dots_beside_a_bar_does_not_create_a_line_per_dot() {
        let engine = tiny_engine();
        for (w, h) in [(480, 270), (1920, 1080), (240, 135)] {
            let bar = w / 48;
            let image = Image::from_fn_u8(w, h, Layout::Gray, |x, y, _| {
                let dot = x >= bar + 8
                    && (x - bar - 8) % 17 < 7
                    && y >= 4
                    && (y - 4) % 16 < 7
                    && y + 4 < h
                    && x + 8 < w;
                if x < bar || dot { 220 } else { 30 }
            })
            .unwrap();
            let prep = engine.prepare(&image, &Options::default()).unwrap();
            assert!(
                prep.lines.len() <= 1,
                "{w} × {h}: {} lines",
                prep.lines.len()
            );
            assert!(prep.layout.panel_refinement.is_none());
        }
    }

    #[test]
    fn labels_within_a_row_of_dots_keep_their_order() {
        // 同じ大きさ・間隔で並ぶ点の途中に、同じ外接矩形の「口」と「日」がある。
        let image = Image::from_fn_u8(480, 96, Layout::Gray, |x, y, _| {
            if !(18..467).contains(&x) || !(36..43).contains(&y) {
                return 30;
            }
            let (i, dx) = ((x - 18) / 17, (x - 18) % 17);
            let ink = match i {
                12 | 13 => dx == 0 || dx == 6 || y == 36 || y == 42 || (i == 13 && y == 39),
                _ => true,
            };
            if dx < 7 && ink { 220 } else { 30 }
        })
        .unwrap();
        let labels = labels_in_band(&image, image.bounds(), false).unwrap();
        assert_eq!(
            labels.iter().map(|c| c.rect).collect::<Vec<_>>(),
            [Rect::new(222, 36, 7, 7), Rect::new(239, 36, 7, 7)]
        );
    }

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

    /// [`ruby_panel`] の面の本文の 2 行。
    const PANEL_BODIES: [Rect; 2] = [Rect::new(50, 94, 176, 16), Rect::new(50, 130, 176, 16)];
    /// [`ruby_panel`] の本文ごとのルビ。本文の 2 画素上の、高さ 8 の帯が 2 つずつ。
    const PANEL_RUBY: [[Rect; 2]; 2] = [
        [Rect::new(60, 84, 30, 8), Rect::new(130, 84, 40, 8)],
        [Rect::new(60, 120, 30, 8), Rect::new(130, 120, 40, 8)],
    ];
    /// [`ruby_panel`] の、面の上の端の近くにあり、どの本文にも重ならない注記 (下に親になる行が無い)。
    /// ルビの段には置かない (ルビの段が本文の幅の外まで延びると、ページの行と同じく、ルビにしない)。
    const PANEL_NOTE: Rect = Rect::new(240, 72, 50, 8);

    /// 地 `page` のページ (320 × 240) の面 (x 20..300・y 68..168、地 `panel`) に、字の明るさ `ink` で
    /// [`PANEL_BODIES`]・[`PANEL_RUBY`]・[`PANEL_NOTE`] を描く。面の上には、ページの地に、字の明るさ
    /// `page_ink` の 2 行 (y 12..28 と 36..52) がある。
    ///
    /// 本文とページの行の字は、16 × 16 の塊を 20 画素ごとに並べる。ルビと注記は塗りつぶした帯。
    fn ruby_panel(page: u8, page_ink: u8, panel: u8, ink: u8) -> Image {
        let inside = |r: &Rect, x: u32, y: u32| {
            (r.x..r.x + r.width).contains(&x) && (r.y..r.y + r.height).contains(&y)
        };
        let glyph = |x: u32, from: u32| x >= from && (x - from) % 20 < 16;
        Image::from_fn_u8(320, 240, Layout::Gray, |x, y, _| {
            if (20..300).contains(&x) && (68..168).contains(&y) {
                let body = PANEL_BODIES.iter().any(|r| inside(r, x, y)) && glyph(x, 50);
                let marks = PANEL_RUBY
                    .iter()
                    .flatten()
                    .chain([&PANEL_NOTE])
                    .any(|r| inside(r, x, y));
                return if body || marks { ink } else { panel };
            }
            let line = (20..176).contains(&x)
                && glyph(x, 20)
                && ((12..28).contains(&y) || (36..52).contains(&y));
            if line { page_ink } else { page }
        })
        .unwrap()
    }

    /// 明るいページの暗い面と、暗いページの明るい面の [`ruby_panel`] (面の地が、ページの二値の画像で
    /// インクになる)。
    fn ruby_panels() -> [Image; 2] {
        [ruby_panel(235, 40, 30, 240), ruby_panel(30, 220, 235, 40)]
    }

    /// [`stacked_unit`] の単位を、上の段 6 行・空き 2 行・下の段 12 行にした帯の画素。上の段は、高さと
    /// すき間だけを見ると、下の段のルビの形 (下の段の 1/2 の高さ、すき間は下の段の高さの半分以下) になる。
    fn uneven_unit(x: usize, y: usize) -> u8 {
        if (61..85).contains(&x) && (14..34).contains(&y) {
            let upper = (14..20).contains(&y) && (x - 61) % 6 < 4;
            let lower = (22..34).contains(&y) && (x - 61) % 6 < 3;
            return if upper || lower { 30 } else { 224 };
        }
        stacked_unit(x, y)
    }

    /// 灰色 (170) のページに、暗い面 (35) が左右に 2 つ。左の面の先頭はルビ (y 84・高さ 8) で、その
    /// 本文は y 94 から。右の面の本文は y 84 から (高さ 16)。字は明るい (245)。
    fn cards() -> Image {
        Image::from_fn_u8(340, 140, Layout::Gray, |x, y, _| {
            let glyph = |from: u32| (from..from + 96).contains(&x) && (x - from) % 20 < 16;
            let (left, right) = ((20..160).contains(&x), (180..320).contains(&x));
            if !(left || right) || !(60..130).contains(&y) {
                return 170;
            }
            let ink = if left {
                ((50..80).contains(&x) && (84..92).contains(&y))
                    || (glyph(40) && (94..110).contains(&y))
            } else {
                glyph(200) && (84..100).contains(&y)
            };
            if ink { 245 } else { 35 }
        })
        .unwrap()
    }

    /// 灰色 (200) のページに、高さ 80 の青い面 (x 20..300・y 20..100)。面の中に、高さ 16 の白い本文が
    /// 左揃えで 2 行 (面の上端から 8 と 28。字は 16 × 16 の塊を 20 画素ごとに 8 つ)。色面の検出は面の
    /// 上下の 1/5 (16 行) を見ないので、先頭の行は上の 8 行が走査の外になる。
    fn dialog() -> Image {
        Image::from_fn_u8(320, 120, Layout::Rgb, |x, y, c| {
            if !(20..300).contains(&x) || !(20..100).contains(&y) {
                return 200;
            }
            let text = (40..196).contains(&x)
                && (x - 40) % 20 < 16
                && ((28..44).contains(&y) || (48..64).contains(&y));
            if text { 245 } else { [26, 85, 143][c] }
        })
        .unwrap()
    }

    /// [`status_card`] の、見出しと同じ段の右の印。
    #[derive(Clone, Copy)]
    enum EdgeMark {
        /// 白い三点 (2 × 2 の点を 3 つ。x 390..402・y 65..67)。
        WhiteDots,
        /// 黄色 (255, 255, 0) の状態点 (x 392..400・y 62..70)。RGB の最小は 0 で、輝度は 226。
        YellowDot,
        /// 見出しの右から面の右辺まで届く、白い横罫 (x 74..410・y 65..67)。
        Rule,
    }

    /// 400 × 160 の青い面 (x 10..410・y 10..170) の残高のカード。白い字で、左に高さ 12 の見出し
    /// (x 34..62・y 60..72)、その 4 行下に左ぞろえの幅 116・高さ 24 の金額 (x 34..150・y 76..100)、
    /// 見出しと同じ段の右に `mark`。ページは灰色 (200)。`same_ground` なら、ページの地も青 (面の地が
    /// ページと同じ)。色面の検出は左右の 20 列を走査しないので、右の印は走査の外になる。字は縦線の列。
    fn status_card(mark: EdgeMark, same_ground: bool) -> Image {
        Image::from_fn_u8(420, 180, Layout::Rgb, |x, y, c| {
            let inside = (10..410).contains(&x) && (10..170).contains(&y);
            if !inside && !same_ground {
                return 200;
            }
            let bars = |xs: Range<u32>, ys: Range<u32>| {
                xs.contains(&x) && ys.contains(&y) && (x - xs.start) % 6 < 4
            };
            let (white, yellow) = match mark {
                EdgeMark::WhiteDots => (
                    (65..67).contains(&y)
                        && [390, 395, 400].iter().any(|&d| (d..d + 2).contains(&x)),
                    false,
                ),
                EdgeMark::YellowDot => (false, (392..400).contains(&x) && (62..70).contains(&y)),
                EdgeMark::Rule => ((74..410).contains(&x) && (65..67).contains(&y), false),
            };
            if bars(34..62, 60..72) || bars(34..150, 76..100) || white {
                245
            } else if yellow {
                [255, 255, 0][c]
            } else {
                [26, 85, 143][c]
            }
        })
        .unwrap()
    }

    /// [`unit_on_dark`] の、単位の左に置くもの (帯の中の座標)。
    enum Beside {
        /// 9 画素幅の枠 3 つ (x 20..53) の数。値は数の行の範囲。
        Number(Range<u32>),
        /// 両段にまたがる (y 14..34)、幅 2 の細い縦線 (ラベルの大きさに足りない画)。値は単位の左端から
        /// 縦線の左端までの距離。
        Bar(u32),
    }

    /// 帯 `(12, 9, 160, 48)` に描く、暗い面 (32) の上の明るい (204) 上下 2 段の単位と、その左の
    /// `beside`。単位は x `unit` から、上の段 6 行 (y 14..20)・空き 2 行・下の段 12 行 (y 22..34) の
    /// 縦線の列。`tail` なら、下の段の右に 8 画素あけて、幅 2 の薄い画 (下の段と同じ高さ) を足す
    /// (無彩色の面の検出は、ラベルの大きさに足りない画として捨て、平らな面の検出が下の段とつなぐ)。
    /// 帯の外は別の明るさ。
    fn unit_on_dark(unit: u32, tail: bool, beside: Beside) -> Image {
        Image::from_fn_u8(200, 70, Layout::Gray, |x, y, _| {
            if !(12..172).contains(&x) || !(9..57).contains(&y) {
                return 90;
            }
            let (x, y) = (x - 12, y - 9);
            let left_of_unit = match &beside {
                Beside::Number(digits) => [20, 32, 44].iter().any(|&left| {
                    (left..left + 9).contains(&x)
                        && digits.contains(&y)
                        && (x - left)
                            .min(left + 8 - x)
                            .min(y - digits.start)
                            .min(digits.end - 1 - y)
                            < 2
                }),
                Beside::Bar(distance) => {
                    (unit - distance..unit - distance + 2).contains(&x) && (14..34).contains(&y)
                }
            };
            let bars = |rows: Range<u32>, width: u32| {
                (unit..unit + 24).contains(&x) && rows.contains(&y) && (x - unit) % 6 < width
            };
            let stroke = tail && (unit + 29..unit + 31).contains(&x) && (22..34).contains(&y);
            if left_of_unit || bars(14..20, 4) || bars(22..34, 3) || stroke {
                204
            } else {
                32
            }
        })
        .unwrap()
    }

    /// 灰色 (170) のページの暗い面 (x 10..230・y 10..90、32) に、明るい (204) 字の塊 `blocks`
    /// ((x の範囲, y の範囲))。塊は、幅 4 の縦線を 6 画素ごとに並べる。
    fn dark_card(blocks: &[(Range<u32>, Range<u32>)]) -> Image {
        ruled_dark_card(blocks, &[])
    }

    /// [`dark_card`] に、塗りつぶした明るい罫 `rules` ((x の範囲, y の範囲)) を足した面。
    fn ruled_dark_card(
        blocks: &[(Range<u32>, Range<u32>)],
        rules: &[(Range<u32>, Range<u32>)],
    ) -> Image {
        Image::from_fn_u8(240, 100, Layout::Gray, |x, y, _| {
            if !(10..230).contains(&x) || !(10..90).contains(&y) {
                return 170;
            }
            let glyph = blocks
                .iter()
                .any(|(xs, ys)| xs.contains(&x) && ys.contains(&y) && (x - xs.start) % 6 < 4);
            let rule = rules
                .iter()
                .any(|(xs, ys)| xs.contains(&x) && ys.contains(&y));
            if glyph || rule { 204 } else { 32 }
        })
        .unwrap()
    }

    /// 暗い面の残高のカード ([`dark_card`])。左上に高さ 10 の小さい見出し (x 30..58・y 30..40)、
    /// 右上に行 `side` の見出し (x 170..210)、小さい見出しの 4 行下に左ぞろえの高さ 20 の金額
    /// (x 30..146・y 44..64)。
    fn balance_card(side: Range<u32>) -> Image {
        dark_card(&[(30..58, 30..40), (170..210, side), (30..146, 44..64)])
    }

    /// 暗い面の、見出しの右に横罫を引いた料金カード ([`ruled_dark_card`])。左上に高さ 10 の見出し
    /// (x 30..58・y 30..40)、その高さの中央に太さ 2 の横罫 (x 74..210・y 34..36。ラベルの高さに
    /// 足りない)、見出しの 4 行下に高さ 20 の金額 (x 30..146・y 44..64)。
    fn ruled_card() -> Image {
        ruled_dark_card(&[(30..58, 30..40), (30..146, 44..64)], &[(74..210, 34..36)])
    }

    /// 面のインクを、ラベルの矩形 `rects` の中だけにした [`PanelInk`] (面は x 0..200・y 0..60)。
    fn ink_of(rects: &[Rect]) -> PanelInk {
        PanelInk::new(Rect::new(0, 0, 200, 60), |x, y| {
            rects.iter().any(|r| {
                (r.x as usize..r.right() as usize).contains(&x)
                    && (r.y as usize..r.bottom() as usize).contains(&y)
            })
        })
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
            let labels = labels_in_band(image, band, false).unwrap();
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
        let labels = labels_in_band(&image, image.bounds(), false).unwrap();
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
        let groups = labels_in_band(&image, image.bounds(), false).unwrap();
        assert_eq!(
            groups.iter().map(|c| c.rect).collect::<Vec<_>>(),
            [Rect::new(86, 65, 56, 17), Rect::new(246, 65, 56, 17)]
        );
    }

    /// 72 × 72 のページの中央にある青いボタンに、白い画を描く。
    fn blue_button(stroke: impl Fn(u32, u32) -> bool) -> Image {
        Image::from_fn_u8(72, 72, Layout::Rgb, |x, y, c| {
            // 外接矩形は (4, 4, 65, 64)、角の半径は 6。角の外の地の色は字に近い。
            if x.abs_diff(x.clamp(10, 62)).pow(2) + y.abs_diff(y.clamp(10, 61)).pow(2) > 36 {
                236
            } else if stroke(x, y) {
                250
            } else {
                [40, 60, 120][c]
            }
        })
        .unwrap()
    }

    #[test]
    fn a_split_glyph_on_a_colored_button_keeps_all_its_strokes() {
        let engine = tiny_engine();
        // 上の部分は、下の部分のルビに見える「山」と、単独ではラベルに届かない細い横画の 2 通り。
        for top in [18, 26] {
            let image = blue_button(|x, y| {
                let upper = (21..51).contains(&x)
                    && (top..29).contains(&y)
                    && (y >= 26 || x < 24 || (34..37).contains(&x) || x >= 48);
                let lower = (17..55).contains(&x)
                    && (32..56).contains(&y)
                    && (!(35..53).contains(&y) || (23..26).contains(&x) || (46..49).contains(&x));
                upper || lower
            });
            for ruby_separation in [false, true] {
                let options = Options {
                    ruby_separation,
                    ..Options::default()
                };
                let prep = engine.prepare(&image, &options).unwrap();
                assert_eq!(prep.layout.method, LineMethod::ColorPanels);
                assert_eq!(prep.layout.lines, [Rect::new(17, top, 38, 56 - top)]);
                assert!(prep.lines[0].ruby.is_empty());
            }
        }
    }

    #[test]
    fn two_short_words_on_a_colored_button_stay_on_separate_rows() {
        // 2 字ずつ 2 行。上の字は下と同じ大きさか、ルビの大きさ。全体は 1 字の升目に収まる。
        for size in [16, 8] {
            let image = blue_button(|x, y| {
                let glyph = |left, top, side| {
                    let (dx, dy) = (x.wrapping_sub(left), y.wrapping_sub(top));
                    dx < side && dy < side && (dx.min(dy) == 0 || dx.max(dy) == side - 1)
                };
                glyph(34 - size, 34 - size, size)
                    || glyph(38, 34 - size, size)
                    || glyph(18, 38, 16)
                    || glyph(38, 38, 16)
            });
            let labels = labels_in_band(&image, image.bounds(), true).unwrap();
            assert_eq!(
                labels.iter().map(|c| c.rect).collect::<Vec<_>>(),
                [
                    Rect::new(34 - size, 34 - size, 2 * size + 4, size),
                    Rect::new(18, 38, 36, 16)
                ]
            );
        }
    }

    #[test]
    fn empty_color_surface_does_not_replace_the_projected_line() {
        let engine = tiny_engine();
        let prep = engine.prepare(&screen(false), &Options::default()).unwrap();
        assert_ne!(prep.layout.method, LineMethod::ColorPanels);
        assert!(prep.layout.panel_refinement.is_none());
        assert_eq!(prep.lines.len(), 1);
    }

    #[test]
    fn ruby_on_a_panel_is_taken_out_of_the_labels_whichever_the_ground() {
        let band = Rect::new(0, 68, 320, 100);
        for image in ruby_panels() {
            for include_ruby in [false, true] {
                let labels = labels_in_band(&image, band, include_ruby).unwrap();
                // ルビは、ルビを付けないときも行から外す。どの本文にも重ならない注記は、行のまま残す
                assert_eq!(
                    labels.iter().map(|c| c.rect).collect::<Vec<_>>(),
                    [PANEL_NOTE, PANEL_BODIES[0], PANEL_BODIES[1]]
                );
                let expected: [&[Rect]; 3] = if include_ruby {
                    [&[], &PANEL_RUBY[0], &PANEL_RUBY[1]]
                } else {
                    [&[]; 3]
                };
                assert_eq!(
                    labels.iter().map(|c| c.ruby.as_slice()).collect::<Vec<_>>(),
                    expected
                );
            }
        }
    }

    #[test]
    fn rows_split_from_one_stacked_unit_are_not_ruby_of_each_other() {
        let band = Rect::new(12, 9, 160, 48);
        let image = Image::from_fn_u8(200, 70, Layout::Gray, |x, y, _| {
            if (12..172).contains(&x) && (9..57).contains(&y) {
                uneven_unit((x - 12) as usize, (y - 9) as usize)
            } else {
                90
            }
        })
        .unwrap();
        for include_ruby in [false, true] {
            let labels = labels_in_band(&image, band, include_ruby).unwrap();
            // 数字、単位の上の段 (高さ 6) と下の段 (高さ 12)、右端の 1 字。上の段は下の段に付けない
            assert_eq!(
                labels.iter().map(|c| c.rect).collect::<Vec<_>>(),
                [
                    Rect::new(32, 23, 33, 20),
                    Rect::new(73, 23, 22, 6),
                    Rect::new(73, 31, 21, 12),
                    Rect::new(103, 23, 9, 20),
                ]
            );
            assert!(labels.iter().all(|c| c.ruby.is_empty()));
        }
    }

    #[test]
    fn a_line_cut_by_the_edge_of_the_scan_is_measured_whole() {
        let image = dialog();
        for include_ruby in [false, true] {
            let labels = labels_in_band(&image, image.bounds(), include_ruby).unwrap();
            // 先頭の行のラベルは、色面の走査の上端 (y 36) で切れて高さ 8 になる。面のインクは走査の外の
            // 上の 8 行も持つので、射影の行は字の高さ 16 で、次の行 (高さ 16) のルビにならない
            assert_eq!(
                labels.iter().map(|c| c.rect).collect::<Vec<_>>(),
                [Rect::new(40, 36, 156, 8), Rect::new(40, 48, 156, 16)]
            );
            assert!(labels.iter().all(|c| c.ruby.is_empty()));
        }
    }

    #[test]
    fn a_stacked_row_widened_by_a_flat_field_stays_in_its_stack() {
        // 単位の左の細い縦線が、両段の間の空きをつないで 1 つの行の帯にする。縦線はラベルにならないので、
        // 段の単位の判定 (両段にまたがるラベル) に当たらない。段の所属だけが、上の段を守る
        let image = unit_on_dark(65, true, Beside::Bar(14));
        for include_ruby in [false, true] {
            let labels = labels_in_band(&image, Rect::new(12, 9, 160, 48), include_ruby).unwrap();
            // 平らな面の検出が、下の段を右の薄い画まで広げた矩形に置き換える (幅 21 → 31)。置き換えた
            // 後も、上の段とは同じまとまりの段のまま
            assert_eq!(
                labels.iter().map(|c| c.rect).collect::<Vec<_>>(),
                [Rect::new(77, 23, 22, 6), Rect::new(77, 31, 31, 12)]
            );
            assert!(labels.iter().all(|c| c.ruby.is_empty()));
        }
    }

    #[test]
    fn a_small_label_with_a_menu_mark_at_the_panel_edge_is_not_ruby() {
        // 白い三点は色面の走査の外だが、面のインクには入る。黄色い状態点は RGB の最小が 0 で字の
        // しきい値に届かないが、輝度 (226) はページの二値化に見える。横罫は面の右辺まで届き、右に地が
        // 無いが、上下を地にはさまれる。どれも見出しの行を右へ広げ、金額の行と重なるのは 116 で、8 割に
        // 届かない (ページの行と同じく、ルビにしない)
        // (横罫のうち走査の中の部分は、見出しのラベルにつながる)
        for (mark, heading) in [
            (EdgeMark::WhiteDots, Rect::new(34, 60, 28, 12)),
            (EdgeMark::YellowDot, Rect::new(34, 60, 28, 12)),
            (EdgeMark::Rule, Rect::new(34, 60, 356, 12)),
        ] {
            let image = status_card(mark, false);
            for include_ruby in [false, true] {
                let labels = labels_in_band(&image, image.bounds(), include_ruby).unwrap();
                assert_eq!(
                    labels.iter().map(|c| c.rect).collect::<Vec<_>>(),
                    [heading, Rect::new(34, 76, 116, 24)]
                );
                assert!(labels.iter().all(|c| c.ruby.is_empty()));
            }
        }
    }

    #[test]
    fn a_small_label_with_a_status_dot_stays_on_a_page_of_the_same_ground() {
        // 面の地がページと同じ (青いページ) なら、ページの行の判定になる。黄色い状態点は二値の画像に
        // 見えて見出しの行に入るので、見出しはルビにならない
        let engine = tiny_engine();
        let options = Options {
            ruby_separation: true,
            ..Options::default()
        };
        let prep = engine
            .prepare(&status_card(EdgeMark::YellowDot, true), &options)
            .unwrap();
        let heading = Rect::new(34, 60, 28, 12);
        assert!(
            prep.lines
                .iter()
                .any(|line| line.rect.intersection(&heading) == Some(heading))
        );
        assert!(prep.lines.iter().all(|line| line.ruby.is_empty()));
    }

    #[test]
    fn a_small_label_with_a_rule_in_its_row_is_not_ruby() {
        let image = ruled_card();
        for include_ruby in [false, true] {
            let labels = labels_in_band(&image, image.bounds(), include_ruby).unwrap();
            // 横罫はラベルにならないが、面のインクの射影では見出しと同じ行に入る。行の幅 (x 30..210) の
            // うち金額の行と重なるのは 116 で、8 割に届かない (ページの行と同じく、ルビにしない)
            assert_eq!(
                labels.iter().map(|c| c.rect).collect::<Vec<_>>(),
                [Rect::new(30, 30, 28, 10), Rect::new(30, 44, 116, 20)]
            );
            assert!(labels.iter().all(|c| c.ruby.is_empty()));
        }
    }

    #[test]
    fn a_small_label_with_a_colored_or_edge_mark_on_a_gray_panel_is_not_ruby() {
        // 暗い灰色の面 ([`ruled_dark_card`] と同じ配置) の見出しの段に、黄色い点 (RGB の最小は 0 で字の
        // しきい値に届かないが、輝度はページの二値化に見える) か、面の左辺に付いた明るい棒 (左に地が
        // 無いが、上下を地にはさまれる)。どちらも見出しの行を広げ、金額の行と重なるのは 8 割に届かない
        let yellow_dot = |x: u32, y: u32| (200..208).contains(&x) && (31..39).contains(&y);
        let edge_bar = |x: u32, y: u32| (10..13).contains(&x) && (30..40).contains(&y);
        for (mark, color) in [
            (&yellow_dot as &dyn Fn(u32, u32) -> bool, [255, 255, 0]),
            (&edge_bar, [204, 204, 204]),
        ] {
            let image = Image::from_fn_u8(240, 100, Layout::Rgb, |x, y, c| {
                if !(10..230).contains(&x) || !(10..90).contains(&y) {
                    return 170;
                }
                let glyph = [(30..58, 30..40), (30..146, 44..64)]
                    .iter()
                    .any(|(xs, ys)| xs.contains(&x) && ys.contains(&y) && (x - xs.start) % 6 < 4);
                if mark(x, y) {
                    color[c]
                } else if glyph {
                    204
                } else {
                    32
                }
            })
            .unwrap();
            for include_ruby in [false, true] {
                let labels = labels_in_band(&image, image.bounds(), include_ruby).unwrap();
                assert_eq!(
                    labels.iter().map(|c| c.rect).collect::<Vec<_>>(),
                    [Rect::new(30, 30, 28, 10), Rect::new(30, 44, 116, 20)]
                );
                assert!(labels.iter().all(|c| c.ruby.is_empty()));
            }
        }
    }

    #[test]
    fn rows_from_one_stacked_unit_or_cut_by_the_panel_edge_are_not_ruby() {
        // 上の行 (高さ 6) は、空いた 2 行の下の行 (高さ 12) のルビの形。ほかに何も無ければ外れる
        let rects = [Rect::new(20, 10, 40, 6), Rect::new(20, 18, 40, 12)];
        let detached = |marks: [Mark; 2]| {
            let mut group: Vec<Candidate> = rects
                .iter()
                .map(|&rect| Candidate::label(rect, plane(1, 1, |_, _| 0)))
                .collect();
            detach_ruby(&mut group, &marks, &ink_of(&rects), true);
            group
                .iter()
                .map(|c| (c.rect, c.ruby.clone()))
                .collect::<Vec<_>>()
        };
        assert_eq!(detached([Mark::default(); 2]), [(rects[1], vec![rects[0]])]);
        // 1 つのまとまりを上下の段に分けた段どうしは、親子にしない
        let stacked = Mark {
            stack: Some(0),
            ..Mark::default()
        };
        assert_eq!(
            detached([stacked; 2]),
            [(rects[0], vec![]), (rects[1], vec![])]
        );
        // 面の端で切れた行は、子にしない
        let clipped = Mark {
            clipped: true,
            ..Mark::default()
        };
        assert_eq!(
            detached([clipped, Mark::default()]),
            [(rects[0], vec![]), (rects[1], vec![])]
        );
        assert_eq!(
            detached([Mark::default(), clipped]),
            [(rects[1], vec![rects[0]])]
        );
    }

    #[test]
    fn a_small_label_beside_a_body_sized_one_in_its_row_is_not_ruby() {
        let image = balance_card(24..40);
        for include_ruby in [false, true] {
            let labels = labels_in_band(&image, image.bounds(), include_ruby).unwrap();
            // 小さい見出し (高さ 10) だけなら金額 (高さ 20) のルビの形だが、同じ段に下端のそろった高さ 16 の
            // 見出しがあり、段の全体は金額の 3/5 より高い (ページの段の判定と同じく、ルビにしない)
            assert_eq!(
                labels.iter().map(|c| c.rect).collect::<Vec<_>>(),
                [
                    Rect::new(30, 30, 28, 10),
                    Rect::new(170, 24, 40, 16),
                    Rect::new(30, 44, 116, 20),
                ]
            );
            assert!(labels.iter().all(|c| c.ruby.is_empty()));
        }
    }

    #[test]
    fn a_small_label_touched_by_a_body_sized_one_is_not_ruby() {
        let image = balance_card(14..30);
        for include_ruby in [false, true] {
            let labels = labels_in_band(&image, image.bounds(), include_ruby).unwrap();
            // 右上の見出し (y 14..30) の下端は、小さい見出し (y 30..40) の上端に接する。ページの射影では
            // 空いた行で分かれない字は同じ行なので、段の全体 (y 14..40) は金額の 3/5 より高く、ルビにしない
            assert_eq!(
                labels.iter().map(|c| c.rect).collect::<Vec<_>>(),
                [
                    Rect::new(30, 30, 28, 10),
                    Rect::new(170, 14, 40, 16),
                    Rect::new(30, 44, 116, 20),
                ]
            );
            assert!(labels.iter().all(|c| c.ruby.is_empty()));
        }
    }

    #[test]
    fn ruby_beside_a_label_spanning_many_rows_still_goes_to_its_body() {
        // 左に、面の何段にもまたがる絵のようなラベル (高さ 72)。右に、本文 (高さ 16) とその上のルビ (高さ 8)
        let image = dark_card(&[(20..50, 14..86), (100..130, 30..38), (90..210, 40..56)]);
        for include_ruby in [false, true] {
            let labels = labels_in_band(&image, image.bounds(), include_ruby).unwrap();
            // 絵は本文の段に入るが、ルビの段には入れない。ルビの上端から本文の下端まで (26) の 2 倍より
            // 高いので、本文の字の段の高さとすき間にも数えない
            assert_eq!(
                labels.iter().map(|c| c.rect).collect::<Vec<_>>(),
                [Rect::new(20, 14, 28, 72), Rect::new(90, 40, 118, 16)]
            );
            let ruby: &[Rect] = if include_ruby {
                &[Rect::new(100, 30, 28, 8)]
            } else {
                &[]
            };
            assert_eq!(labels[1].ruby, ruby);
        }
    }

    #[test]
    fn a_small_label_over_a_row_with_a_much_taller_label_is_not_ruby() {
        let image = dark_card(&[(30..58, 34..40), (30..146, 44..64), (180..220, 42..88)]);
        for include_ruby in [false, true] {
            let labels = labels_in_band(&image, image.bounds(), include_ruby).unwrap();
            // 小さい見出し (高さ 6) は値 (高さ 20) の 1/5 より高く、ルビの形。値の段には高さ 46 の
            // ラベルがあり、段の全体 (y 42..88) の 1/5 より低い (ページの段と同じく、ルビにしない)
            assert_eq!(
                labels.iter().map(|c| c.rect).collect::<Vec<_>>(),
                [
                    Rect::new(30, 34, 28, 6),
                    Rect::new(30, 44, 116, 20),
                    Rect::new(180, 42, 40, 46),
                ]
            );
            assert!(labels.iter().all(|c| c.ruby.is_empty()));
        }
    }

    #[test]
    fn a_small_label_reached_by_a_label_of_the_row_below_is_not_ruby() {
        let image = dark_card(&[(30..58, 30..40), (30..146, 44..64), (180..220, 36..60)]);
        for include_ruby in [false, true] {
            let labels = labels_in_band(&image, image.bounds(), include_ruby).unwrap();
            // 右のラベル (y 36..60) は値の段にあり (値と半分以上重なる)、小さい見出しの段にも食い込む。
            // ページの射影では 1 つの行になる (段が重なる) ので、ルビにしない
            assert_eq!(
                labels.iter().map(|c| c.rect).collect::<Vec<_>>(),
                [
                    Rect::new(30, 30, 28, 10),
                    Rect::new(30, 44, 116, 20),
                    Rect::new(180, 36, 40, 24),
                ]
            );
            assert!(labels.iter().all(|c| c.ruby.is_empty()));
        }
    }

    #[test]
    fn a_small_label_touched_by_a_label_of_the_row_below_is_not_ruby() {
        let image = dark_card(&[(30..58, 30..40), (30..146, 44..64), (180..220, 40..64)]);
        for include_ruby in [false, true] {
            let labels = labels_in_band(&image, image.bounds(), include_ruby).unwrap();
            // 右のラベル (y 40..64) は値の段にあり、上端が小さい見出しの下端に接する。段のあいだに空いた
            // 行が無い (ページの射影では 1 つの行になる) ので、ルビにしない
            assert_eq!(
                labels.iter().map(|c| c.rect).collect::<Vec<_>>(),
                [
                    Rect::new(30, 30, 28, 10),
                    Rect::new(30, 44, 116, 20),
                    Rect::new(180, 40, 40, 24),
                ]
            );
            assert!(labels.iter().all(|c| c.ruby.is_empty()));
        }
    }

    #[test]
    fn a_row_of_small_labels_wider_than_the_row_below_is_not_ruby() {
        let image = dark_card(&[(30..58, 30..40), (170..210, 30..40), (30..146, 44..64)]);
        for include_ruby in [false, true] {
            let labels = labels_in_band(&image, image.bounds(), include_ruby).unwrap();
            // 左の小さい見出しは、その下の値のルビの形。見出しの段 (x 30..210) は値の段 (x 30..146) の
            // 幅に収まらない (ページの段と同じく、ルビにしない)。本文の幅の外まで延びるルビの段も同じ
            assert_eq!(
                labels.iter().map(|c| c.rect).collect::<Vec<_>>(),
                [
                    Rect::new(30, 30, 28, 10),
                    Rect::new(170, 30, 40, 10),
                    Rect::new(30, 44, 116, 20),
                ]
            );
            assert!(labels.iter().all(|c| c.ruby.is_empty()));
        }
    }

    #[test]
    fn two_small_rows_beside_a_number_that_spans_both_are_not_ruby() {
        let image = unit_on_dark(86, false, Beside::Number(14..34));
        for include_ruby in [false, true] {
            let labels = labels_in_band(&image, Rect::new(12, 9, 160, 48), include_ruby).unwrap();
            // 単位が数から 33 画素離れると、別の列の塊に入り、上下の段は別の行になる (段に分けない)。
            // 両段にまたがる数は下の段と同じ段にあり、上の段に食い込む (段が重なる) ので、親子にしない
            assert_eq!(
                labels.iter().map(|c| c.rect).collect::<Vec<_>>(),
                [
                    Rect::new(32, 23, 33, 20),
                    Rect::new(98, 23, 22, 6),
                    Rect::new(98, 31, 21, 12),
                ]
            );
            assert!(labels.iter().all(|c| c.ruby.is_empty()));
        }
    }

    #[test]
    fn panels_are_ordered_by_their_first_label_before_the_ruby_is_taken_out() {
        let image = cards();
        for include_ruby in [false, true] {
            let labels = labels_in_band(&image, image.bounds(), include_ruby).unwrap();
            // 面の順は、ルビを外す前の先頭のラベルで決める。左の面の先頭のルビ (y 84) と右の面の
            // 本文 (y 84) は同じ段なので、左から読む (ルビを外した後の本文 (y 94) で並べると、右が先)
            assert_eq!(
                labels.iter().map(|c| c.rect).collect::<Vec<_>>(),
                [Rect::new(40, 94, 96, 16), Rect::new(200, 84, 96, 16)]
            );
            let ruby: &[Rect] = if include_ruby {
                &[Rect::new(50, 84, 30, 8)]
            } else {
                &[]
            };
            assert_eq!(labels[0].ruby, ruby);
        }
    }

    #[test]
    fn ruby_on_a_panel_goes_to_its_parent_line_with_ruby_separation() {
        use crate::diagnostics::LineOrigin::{Kept, PanelLabel};
        let engine = tiny_engine();
        // ページの 2 行と、面の帯 (ページの二値の画像では、面の全体が 1 つの行になる)
        let page_lines = [Rect::new(16, 12, 164, 16), Rect::new(16, 36, 164, 16)];
        let band = Rect::new(0, 68, 320, 100);
        let before = [page_lines[0], page_lines[1], band];
        let lines = [
            page_lines[0],
            page_lines[1],
            PANEL_NOTE,
            PANEL_BODIES[0],
            PANEL_BODIES[1],
        ];
        let origins = [
            Kept(0),
            Kept(1),
            PanelLabel(2),
            PanelLabel(2),
            PanelLabel(2),
        ];
        let ruby = [
            Vec::new(),
            Vec::new(),
            Vec::new(),
            PANEL_RUBY[0].to_vec(),
            PANEL_RUBY[1].to_vec(),
        ];
        let separated = Options {
            ruby_separation: true,
            ..Options::default()
        };
        for (image, inverted) in ruby_panels().iter().zip([false, true]) {
            let plain = engine.prepare(image, &Options::default()).unwrap();
            let with_ruby = engine.prepare(image, &separated).unwrap();
            // ルビの有無で、本文の行と入力は変わらない
            for prep in [&plain, &with_ruby] {
                assert_eq!(prep.inversion.inverted, inverted);
                assert_eq!(prep.layout.method, LineMethod::ColorPanels);
                assert_eq!(prep.layout.lines, lines);
                let panels = prep.layout.panel_refinement.as_ref().unwrap();
                assert_eq!(panels.before, before);
                assert_eq!(panels.origins, origins);
            }
            for (a, b) in plain.lines.iter().zip(&with_ruby.lines) {
                assert_eq!((a.rect, &a.inputs), (b.rect, &b.inputs));
            }
            assert!(plain.lines.iter().all(|line| line.ruby.is_empty()));
            assert_eq!(
                with_ruby
                    .lines
                    .iter()
                    .map(|line| line.ruby.clone())
                    .collect::<Vec<_>>(),
                ruby
            );
            // 記録は最終の行の順。分け直す前の記録は、ページの行 (面は 1 つの帯) のまま
            let refinement = |prep: &Preparation| prep.layout.panel_refinement.clone().unwrap();
            assert!(refinement(&plain).ruby.is_none());
            let splits: Vec<_> = lines
                .iter()
                .zip(&ruby)
                .map(|(&body, ruby)| RubySplit {
                    body,
                    ruby: ruby.clone(),
                })
                .collect();
            assert_eq!(refinement(&with_ruby).ruby, Some(splits));
            let page_splits = with_ruby.layout.ruby.as_ref().unwrap();
            assert_eq!(
                page_splits.iter().map(|s| s.body).collect::<Vec<_>>(),
                [Rect::new(0, 12, 320, 16), Rect::new(0, 36, 320, 16), band]
            );
            assert!(page_splits.iter().all(|s| s.ruby.is_empty()));
            let result = engine.recognize(image, &separated).unwrap();
            assert_eq!(
                result
                    .lines
                    .iter()
                    .map(|line| line.ruby.clone())
                    .collect::<Vec<_>>(),
                ruby
            );
        }
    }

    #[test]
    fn a_single_small_light_button_keeps_only_its_dark_label() {
        let engine = tiny_engine();
        for (width, height, inner, outer) in [
            (12, 8, 2, 3),
            (24, 12, 3, 4),
            (28, 14, 5, 4),
            (32, 16, 8, 6),
        ] {
            let gap = inner + outer;
            let (w, h) = (width + 2 * gap, height + 2 * gap);
            let image = Image::from_fn_u8(w, h, Layout::Rgb, |x, y, _| {
                if !(outer..w - outer).contains(&x) || !(outer..h - outer).contains(&y) {
                    return 34;
                }
                let ink =
                    (gap..w - gap).contains(&x) && (gap..h - gap).contains(&y) && (x - gap) % 4 < 2;
                if ink { 32 } else { 240 }
            })
            .unwrap();
            let label = Rect::new(gap, gap, width - 2, height);
            for ruby_separation in [false, true] {
                let options = Options {
                    ruby_separation,
                    ..Options::default()
                };
                let prep = engine.prepare(&image, &options).unwrap();
                assert!(!prep.inversion.inverted);
                assert_eq!(prep.layout.lines, [label]);
                let panels = prep.layout.panel_refinement.as_ref().unwrap();
                assert_eq!(panels.before, [image.bounds()]);
                assert_eq!(panels.origins, [LineOrigin::PanelLabel(0)]);
                assert!(panels.light_panels.is_empty());
                assert_eq!(prep.lines[0].rect, label);
            }
        }
    }

    #[test]
    fn a_heading_beside_a_small_light_button_is_read_with_its_label() {
        let engine = tiny_engine();
        for gap in [2, 8] {
            let image = Image::from_fn_u8(76 + gap, 30, Layout::Gray, |x, y, _| {
                let bars = |left| (left..left + 20).contains(&x) && (x - left) % 4 < 2;
                if (36 + gap..60 + gap).contains(&x) && (9..21).contains(&y) {
                    let label = bars(38 + gap) && (10..20).contains(&y);
                    return if label { 32 } else { 240 };
                }
                let heading = bars(16) && (10..20).contains(&y);
                if heading { 220 } else { 34 }
            })
            .unwrap();
            let inverted = crate::gray::to_gray(&image)
                .map(|v| 255 - v)
                .to_image()
                .unwrap();
            for ruby_separation in [false, true] {
                let options = Options {
                    ruby_separation,
                    ..Options::default()
                };
                let prep = engine.prepare(&image, &options).unwrap();
                let expected = engine.prepare(&inverted, &options).unwrap();
                assert!(!prep.inversion.inverted);
                assert_eq!(expected.lines.len(), 1);
                assert!(expected.lines[0].rect.height < image.height());
                assert_eq!(prep.layout.lines, expected.layout.lines);
                assert_eq!(prep.lines[0].inputs, expected.lines[0].inputs);
                let panels = prep.layout.panel_refinement.as_ref().unwrap();
                assert_eq!(panels.before, prep.layout.detected);
                assert_eq!(panels.origins, [LineOrigin::PanelLabel(0)]);
            }
        }
    }

    #[test]
    fn side_by_side_buttons_or_multiple_rows_are_not_a_heading_with_a_label() {
        let engine = tiny_engine();
        for (other_button, two_rows) in [(Some(9), false), (Some(10), false), (None, true)] {
            let image = Image::from_fn_u8(84, 32, Layout::Gray, |x, y, _| {
                let bars = x % 4 < 2 && (10..22).contains(&y);
                if (44..68).contains(&x) && (9..23).contains(&y) {
                    let label =
                        bars && (46..66).contains(&x) && !(two_rows && (15..17).contains(&y));
                    return if label { 32 } else { 240 };
                }
                let heading = bars && (18..38).contains(&x);
                if let Some(top) = other_button
                    && (16..40).contains(&x)
                    && (top..32 - top).contains(&y)
                {
                    return if heading && (top + 1..31 - top).contains(&y) {
                        32
                    } else {
                        240
                    };
                }
                if heading { 220 } else { 34 }
            })
            .unwrap();
            let prep = engine.prepare(&image, &Options::default()).unwrap();
            assert!(!prep.inversion.inverted);
            assert_eq!(prep.layout.lines, [image.bounds()]);
            assert!(prep.layout.panel_refinement.is_none());
        }
    }

    #[test]
    fn a_small_button_cannot_absorb_other_marks_or_merge_lines() {
        let engine = tiny_engine();
        for (extra, two_lines) in [
            (Some((22, 2)), false),
            (Some((2, 20)), false),
            (Some((21, 38)), false),
            (None, true),
        ] {
            let image = Image::from_fn_u8(54, 40, Layout::Gray, |x, y, _| {
                if !(4..50).contains(&x) || !(4..36).contains(&y) {
                    return if extra == Some((x, y)) { 240 } else { 34 };
                }
                let ink = (12..42).contains(&x)
                    && x % 4 < 2
                    && (9..31).contains(&y)
                    && !(two_lines && (18..22).contains(&y));
                if ink { 32 } else { 240 }
            })
            .unwrap();
            let prep = engine.prepare(&image, &Options::default()).unwrap();
            assert!(!prep.inversion.inverted);
            assert_eq!(prep.layout.lines, [image.bounds()]);
            assert!(prep.layout.panel_refinement.is_none());
        }
    }

    #[test]
    fn a_heading_and_a_button_on_a_small_page_both_survive() {
        let image = Image::from_fn_u8(76, 54, Layout::Gray, |x, y, _| {
            let bars = x % 4 < 2;
            if (5..71).contains(&x) && (22..50).contains(&y) {
                let label = (12..60).contains(&x) && (30..42).contains(&y) && bars;
                return if label { 32 } else { 240 };
            }
            let heading = (12..60).contains(&x) && (5..15).contains(&y) && bars;
            if heading { 240 } else { 34 }
        })
        .unwrap();
        let prep = tiny_engine().prepare(&image, &Options::default()).unwrap();
        assert!(!prep.inversion.inverted);
        assert_eq!(prep.layout.lines.len(), 2);
        assert_eq!(prep.layout.lines[0].y, 5);
        assert_eq!(prep.layout.lines[1], Rect::new(12, 30, 46, 12));
        let panels = prep.layout.panel_refinement.as_ref().unwrap();
        assert_eq!(
            panels.origins,
            [LineOrigin::Ground(0), LineOrigin::PanelLabel(0)]
        );
    }

    /// 暗いページ (地 24、幅 480) の明るい面 (250。x 24..456・y 60..`60 + panel`) と、その上の、ページの
    /// 地の上の明るい字 (240) の行 `heading` ((x の範囲, y の範囲) の並び)。面の中には、暗い字 (20) の
    /// 2 つのラベル (x 48..96 と 120..216、面の高さの中央の 24 行)。ページの高さは、面の下に 24 を足す。
    /// 字は縦線の列 (幅 4、間 2)。
    fn dark_page_with_light_panel(heading: &[(Range<u32>, Range<u32>)], panel: u32) -> Image {
        Image::from_fn_u8(480, 60 + panel + 24, Layout::Gray, |x, y, _| {
            let bars = |xs: &Range<u32>, ys: &Range<u32>| {
                xs.contains(&x) && ys.contains(&y) && (x - xs.start) % 6 < 4
            };
            if (24..456).contains(&x) && (60..60 + panel).contains(&y) {
                let middle = 60 + panel / 2;
                let text = middle - 12..middle + 12;
                let ink = bars(&(48..96), &text) || bars(&(120..216), &text);
                return if ink { 20 } else { 250 };
            }
            if heading.iter().any(|(xs, ys)| bars(xs, ys)) {
                240
            } else {
                24
            }
        })
        .unwrap()
    }

    /// [`dark_page_with_light_panel`] の面の中の 2 つのラベル (面の高さ `panel`)。
    fn light_panel_labels(panel: u32) -> [Rect; 2] {
        let top = 60 + panel / 2 - 12;
        [Rect::new(48, top, 46, 24), Rect::new(120, top, 94, 24)]
    }

    #[test]
    fn a_long_heading_on_a_dark_page_above_a_large_light_panel_is_read() {
        use crate::diagnostics::BinarizeMethod;
        use crate::diagnostics::LineOrigin::Ground;
        let engine = tiny_engine();
        // 面が大きく、暗い側が 6 割に届かないページ (全体のしきい値) と、面が低く、局所のしきい値になる
        // ページ。どちらも反転されず、見出し (幅 238。平らな面のラベルの幅の制限 (高さの 8 倍) を超える)
        // は、面の中のラベルへの置き換えで消えていた
        let heading = [(24..262, 24..48)];
        for (panel, method) in [(96, BinarizeMethod::Otsu), (48, BinarizeMethod::Sauvola)] {
            let image = dark_page_with_light_panel(&heading, panel);
            for ruby_separation in [false, true] {
                let options = Options {
                    ruby_separation,
                    ..Options::default()
                };
                let prep = engine.prepare(&image, &options).unwrap();
                assert!(!prep.inversion.inverted);
                assert_eq!(prep.binarization.method, method);
                let labels = light_panel_labels(panel);
                assert_eq!(
                    prep.lines.iter().map(|line| line.rect).collect::<Vec<_>>(),
                    [Rect::new(18, 24, 250, 24), labels[0], labels[1]]
                );
                assert!(prep.lines.iter().all(|line| line.ruby.is_empty()));
                let refinement = prep.layout.panel_refinement.as_ref().unwrap();
                assert_eq!(refinement.light_panels, [Rect::new(24, 60, 432, panel)]);
                assert_eq!(refinement.origins[0], Ground(0));
            }
        }
    }

    #[test]
    fn a_band_can_extend_into_a_blank_margin_below_the_panel() {
        let panel_height = 96;
        for other_ink in [None, Some((60..68, 165..166)), Some((5..12, 90..92))] {
            let mut page_lines = vec![(24..262, 24..48)];
            let expected_split = other_ink.is_none();
            page_lines.extend(other_ink);
            let image = dark_page_with_light_panel(&page_lines, panel_height);
            let gray = crate::gray::to_gray(&image);
            let mut lines = vec![Candidate::label(image.bounds(), gray.clone())];
            let mut origins = vec![LineOrigin::Kept(0)];
            let mut panels = Vec::new();
            let changed = place_ground_lines(
                &image,
                &gray,
                136,
                &mut lines,
                &mut origins,
                &mut panels,
                false,
            )
            .unwrap();
            assert_eq!(changed, expected_split);
            let rects: Vec<_> = lines.iter().map(|c| c.rect).collect();
            if !expected_split {
                assert_eq!(rects, [image.bounds()]);
            } else {
                let labels = light_panel_labels(panel_height);
                assert_eq!(rects, [Rect::new(18, 24, 250, 24), labels[0], labels[1]]);
            }
        }
    }

    #[test]
    fn ground_headings_leave_vertical_candidates_in_place() {
        let image = dark_page_with_light_panel(&[(24..262, 24..48)], 96);
        let gray = crate::gray::to_gray(&image);
        for rect in [
            image.bounds(),
            Rect::new(20, 16, 12, 32),
            light_panel_labels(96)[0],
        ] {
            let mut column = Candidate::label(rect, gray.clone());
            column.direction = Direction::Vertical;
            let mut lines = vec![column];
            let mut origins = vec![LineOrigin::Kept(0)];
            let mut panels = Vec::new();
            assert!(
                !place_ground_lines(
                    &image,
                    &gray,
                    136,
                    &mut lines,
                    &mut origins,
                    &mut panels,
                    false
                )
                .unwrap()
            );
            assert_eq!(lines.len(), 1);
            assert_eq!(lines[0].rect, rect);
            assert_eq!(lines[0].direction, Direction::Vertical);
        }
    }

    #[test]
    fn ruby_on_the_dark_ground_above_a_light_panel_goes_to_its_line() {
        let engine = tiny_engine();
        // 見出し (y 36..56) の 4 画素上のルビ (高さ 8) を、ページの地の上で、ページの行と同じ決まりで外す
        let heading = [(24..96, 36..56), (30..90, 24..32)];
        let image = dark_page_with_light_panel(&heading, 96);
        let separated = Options {
            ruby_separation: true,
            ..Options::default()
        };
        let plain = engine.prepare(&image, &Options::default()).unwrap();
        let with_ruby = engine.prepare(&image, &separated).unwrap();
        let labels = light_panel_labels(96);
        for prep in [&plain, &with_ruby] {
            assert!(!prep.inversion.inverted);
            assert_eq!(
                prep.lines.iter().map(|line| line.rect).collect::<Vec<_>>(),
                [Rect::new(19, 36, 80, 20), labels[0], labels[1]]
            );
        }
        assert!(plain.lines.iter().all(|line| line.ruby.is_empty()));
        assert_eq!(with_ruby.lines[0].ruby, [Rect::new(30, 24, 58, 8)]);
    }

    #[test]
    fn a_light_ground_page_and_a_black_frame_do_not_read_the_ground_above_a_panel() {
        let engine = tiny_engine();
        // 明るいページの暗い面 (縁が明るい) と、黒い枠の中の白い紙 (枠の上に明るい画が無い) は、ページの
        // 地の行を読み直さない
        let light_page = Image::from_fn_u8(480, 180, Layout::Gray, |x, y, _| {
            let bars = |xs: Range<u32>, ys: Range<u32>| {
                xs.contains(&x) && ys.contains(&y) && (x - xs.start) % 6 < 4
            };
            if (24..456).contains(&x) && (60..156).contains(&y) {
                return if bars(48..96, 96..120) { 240 } else { 24 };
            }
            if bars(24..262, 24..48) { 20 } else { 250 }
        })
        .unwrap();
        let framed = Image::from_fn_u8(480, 288, Layout::Gray, |x, y, _| {
            let paper = (60..420).contains(&x) && (60..228).contains(&y);
            let text = (84..322).contains(&x) && (84..108).contains(&y) && (x - 84) % 6 < 4;
            if text {
                20
            } else if paper {
                250
            } else {
                24
            }
        })
        .unwrap();
        for image in [light_page, framed] {
            let prep = engine.prepare(&image, &Options::default()).unwrap();
            let read_ground = prep
                .layout
                .panel_refinement
                .as_ref()
                .is_some_and(|r| !r.light_panels.is_empty());
            assert!(!read_ground);
        }
    }
}
