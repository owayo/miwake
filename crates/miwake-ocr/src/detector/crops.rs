//! 小さい切り出しで、射影と連結成分が決めた行を、検出モデルの反応で確かめる。
//!
//! 画面の一部を切り出した画像には、枠の辺、隣の行の端、地の模様、字の横の絵も写る。明暗だけでは、
//! これらと字を見分けられない。検出モデルは見分けられるが、切り出しの縁に接した字を落とし、小さい字の
//! 行を途中で分け、狭い行間の 2 行を 1 つにまとめることがある。そこで、行の数と区切りは元の検出で決め、
//! 字の有無と字の範囲は検出モデルで決める。
//!
//! 縁の画素を写して四辺を [`MARGIN`] ずつ広げ、等倍で検出する。広げないと、縁に接した字の反応が弱い。

use miwake_core::{ErrorKind, Image, Layout, Rect, Result};

use super::{
    Detector, REGION_LIMIT, Region, Regions, bars, components, dimension, order, score_regions,
};
use crate::diagnostics::{DetectionInfo, LineOrigin, RubySplit};
use crate::geometry::union;
use crate::layout::{Aside, Candidate, GLYPH_FRAME_ASPECT, Lines, Shorter, Target};
use crate::plane::Plane;
use crate::{Direction, Options};

/// 切り出しの四辺に足す、縁の画素を写した余白。
const MARGIN: u32 = 24;
/// 字があるとみなす確率の下限。確率の地図から成分を取り出すときの値と同じ。
///
/// 実際の画面の切り出しで測ると、正しく読めた行の中の最大は、ほとんどが 0.95 以上、字でない行の中の
/// 最大は、どれも 0.12 以下だった。
const RESPONSE: f32 = 0.20;
/// 字が無いとみなす確率の上限。検出の枠から漏れた字 (行の端の「一」など) のまわりにも、弱い反応は残る。
/// 切り落とす側は、これより静かなときだけ切る。
const QUIET: f32 = 0.04;
/// 地に模様があるとみなす明暗の差。単色に近い余白は、残しても読みが変わらないので、切らない。
const PATTERN: u8 = 32;

/// 検出モデルが字と見た所 (切り出しの座標)。
#[derive(Clone, Copy, Debug, PartialEq)]
struct Text {
    /// 字のまわりまで広げた枠。
    frame: Rect,
    /// 広げる前の、反応の外接矩形。
    core: Rect,
}

impl Detector {
    /// 小さい切り出し `image` の行 `lines` を確かめ、字の無い行を外し、字の範囲に合わせ、見落とした行を
    /// 足す。`gray` は行を読む面。入力の倍率の指定によらず、等倍で検出する。余白を足すと検出モデルの入力か
    /// 画素の数の上限を超える画像では、何もしない。
    pub(crate) fn confirm(
        &self,
        image: &Image,
        gray: &Plane,
        options: &Options,
        lines: &mut Lines,
        record: bool,
    ) -> Result<Option<DetectionInfo>> {
        let spec = self.model.meta().detection().expect("checked when opening");
        let (page_w, page_h) = (image.width() + 2 * MARGIN, image.height() + 2 * MARGIN);
        if page_w as usize > spec.width.max || page_h as usize > spec.height.max {
            return Ok(None);
        }
        let width = dimension(page_w, 1.0, &spec.width);
        let height = dimension(page_h, 1.0, &spec.height);
        let page = match with_margin(&super::bgr_on_white(image)?) {
            Err(error) if error.kind() == ErrorKind::LimitExceeded => return Ok(None),
            page => page?,
        };
        let checked = self.respond(&page, [height, width], options, |map| {
            let (size, page) = ([width, height], [page_w, page_h]);
            let (found, texts) = read_map(map.data(), size, page, gray.bounds())?;
            let responses = Responses::new(map.data(), size, page, gray.bounds());
            reconcile(gray, &texts, &responses, lines);
            if !record {
                return Ok((None, Some(map)));
            }
            let info = recorded(&found, gray.bounds(), map.into_parts().1, size);
            Ok((Some(info), None))
        });
        match checked {
            Err(error) if error.kind() == ErrorKind::LimitExceeded => Ok(None),
            checked => checked,
        }
    }
}

/// 縁の画素を写して、四辺を [`MARGIN`] ずつ広げた BGR の画像。
fn with_margin(bgr: &Image) -> Result<Image> {
    let (w, h) = (bgr.width(), bgr.height());
    let (wide, tall) = (w + 2 * MARGIN, h + 2 * MARGIN);
    Image::from_fn_u8(wide, tall, Layout::Bgr, |x, y, c| {
        let (x, y) = (
            x.saturating_sub(MARGIN).min(w - 1),
            y.saturating_sub(MARGIN).min(h - 1),
        );
        bgr.row(y)[3 * x as usize + c]
    })
}

/// 広げた画像の矩形を、切り出し `crop` の座標に直して、中に収める。切り出しの外だけにあれば `None`。
fn within(rect: Rect, crop: Rect) -> Option<Rect> {
    let inner = Rect::new(MARGIN, MARGIN, crop.width, crop.height);
    let r = rect.intersection(&inner)?;
    Some(Rect::new(r.x - MARGIN, r.y - MARGIN, r.width, r.height))
}

/// 確率の地図の枠の全部と、そのうち、反応の外接矩形の半分以上が切り出しの中にあるもの。縁の画素を写した
/// 余白には、縁を横切る模様が伸びて、字のように見えることがある。
fn read_map(
    map: &[f32],
    size: [usize; 2],
    page: [u32; 2],
    crop: Rect,
) -> Result<(Regions, Vec<Text>)> {
    // 地図の画素 `cells` のうち、中心が切り出しの中にある数
    let inside = |cells: std::ops::Range<u64>, size: usize, page: u32, crop: u32| {
        let centre = |i: u64| (2 * i + 1) as f64 * f64::from(page) / (2 * size) as f64;
        let (start, end) = (f64::from(MARGIN), f64::from(MARGIN + crop));
        cells.filter(|&i| (start..end).contains(&centre(i))).count() as u64
    };
    let mut found = Regions::default();
    let mut texts = Vec::new();
    for cells in components::bounds(map, size[0], size[1])? {
        let part = std::iter::once(cells);
        let part = score_regions(map, size[0], size[1], page[0], page[1], part);
        if let [region] = part.strong[..] {
            let columns = inside(
                u64::from(cells.x)..cells.right(),
                size[0],
                page[0],
                crop.width,
            );
            let rows = inside(
                u64::from(cells.y)..cells.bottom(),
                size[1],
                page[1],
                crop.height,
            );
            let kept = 2 * columns * rows >= cells.area();
            if let (true, Some(frame), Some(core)) =
                (kept, within(region.rect, crop), within(region.core, crop))
            {
                texts.push(Text { frame, core });
            }
        }
        found.strong.extend(part.strong);
        found.weak.extend(part.weak);
        // 1 つずつ採点しても、数の上限はページ全体の検出と同じにする
        found.weak.truncate(REGION_LIMIT);
        if found.strong.len() == REGION_LIMIT {
            break;
        }
    }
    Ok((found, texts))
}

/// 診断の記録。確率の地図は広げた画像のもの、矩形は切り出しの座標。
fn recorded(
    found: &Regions,
    crop: Rect,
    probabilities: Vec<f32>,
    size: [usize; 2],
) -> DetectionInfo {
    let scored = |regions: &[Region]| {
        regions
            .iter()
            .filter_map(|r| Some((within(r.rect, crop)?, r.score)))
            .collect()
    };
    DetectionInfo {
        width: size[0],
        height: size[1],
        probabilities,
        regions: scored(&found.strong),
        weak: scored(&found.weak),
    }
}

/// 切り出しの画素ごとの、検出モデルの反応。確率の地図の、画素の中心にいちばん近い値を引く。
struct Responses<'a> {
    map: &'a [f32],
    stride: usize,
    /// 切り出しの列と行に当たる、地図の列と行。
    columns: Vec<usize>,
    rows: Vec<usize>,
}

impl<'a> Responses<'a> {
    fn new(map: &'a [f32], size: [usize; 2], page: [u32; 2], crop: Rect) -> Self {
        let axis = |length: u32, cells: usize, page: u32| {
            (0..length)
                .map(|i| {
                    let centre = f64::from(i + MARGIN) + 0.5;
                    ((centre * cells as f64 / f64::from(page)) as usize).min(cells - 1)
                })
                .collect()
        };
        Responses {
            map,
            stride: size[0],
            columns: axis(crop.width, size[0], page[0]),
            rows: axis(crop.height, size[1], page[1]),
        }
    }

    /// 矩形の中の最大の確率。
    fn peak(&self, area: Rect) -> f32 {
        let columns = &self.columns[area.x as usize..area.right() as usize];
        self.rows[area.y as usize..area.bottom() as usize]
            .iter()
            .flat_map(|&row| {
                columns
                    .iter()
                    .map(move |&x| self.map[row * self.stride + x])
            })
            .fold(0.0, f32::max)
    }
}

fn overlap(a: Rect, b: Rect) -> u64 {
    a.intersection(&b).map_or(0, |r| r.area())
}

/// 行 `lines` を、字と見た所 `texts` と反応 `responses` に合わせる。
fn reconcile(gray: &Plane, texts: &[Text], responses: &Responses<'_>, lines: &mut Lines) {
    let frame_of_one_glyph = lines.candidates.len() == 1 && is_glyph_frame(gray.bounds());
    // 字と見た所が 1 つでもあれば、反応の無い行は字の行ではない
    let answered = |c: &Candidate| responses.peak(c.rect) > RESPONSE;
    if !texts.is_empty() || lines.candidates.iter().any(answered) {
        lines.retain(answered);
    } else {
        // どこにも反応が無いのは、字が無いか、検出モデルの苦手な字 (単色の地の点や淡い字、1 字だけの
        // 画像、飾りの強い語)。模様のある地では、読みの確かさで決める
        lines.doubtful = !is_glyph_frame(gray.bounds()) && !is_flat(gray);
        return;
    }
    // どの行も半分以上を囲んでいない所は、見落とした行。その中の行は、同じ行の断片。行から外したルビは足さない
    let covers = |c: &Candidate, text: &Text| {
        let parts = c.ruby.iter().chain([&c.rect]);
        parts.map(|part| overlap(text.core, *part)).sum::<u64>()
    };
    let missed: Vec<Rect> = texts
        .iter()
        .filter(|text| {
            let covered: u64 = lines.candidates.iter().map(|c| covers(c, text)).sum();
            2 * covered < text.core.area() && !is_ruby(text, texts)
        })
        .map(|text| text.frame)
        .collect();
    lines.retain(|c| {
        !missed
            .iter()
            .any(|m| 2 * overlap(c.rect, *m) >= c.rect.area())
    });
    let rows = split(texts, lines);
    // 1 字の画像では、画像の全体が字の枠になる。枠の中の位置で大小を見分けるので、詰めない
    if !frame_of_one_glyph {
        for i in 0..lines.candidates.len() {
            fit(gray, texts, responses, lines, (i, false));
        }
    }
    if missed.is_empty() && rows.is_empty() {
        return;
    }
    for &row in &rows {
        let i = add(lines, row, Direction::Horizontal);
        fit(gray, texts, responses, lines, (i, true));
    }
    for &found in &missed {
        // 1 字ほどの枠の向きは、近くの行に合わせる
        let around = [&lines.layout.lines[..], &[found]].concat();
        let direction = order::directions(&around)[around.len() - 1];
        let i = add(lines, found, direction);
        if direction == Direction::Horizontal {
            set_rect(lines, i, with_end_bars(gray, found, (true, true)));
        }
    }
    // 全体を読む順に並べ直す
    let bounds = lines.layout.lines.clone();
    let directions: Vec<_> = lines.candidates.iter().map(|c| c.direction).collect();
    let order = order::reading_order(&bounds, &directions, &vec![None; bounds.len()]);
    lines.reorder(&order);
}

/// `text` が、ほかの字の並びの上 (縦書きは列の右) に付いた小さい字か。射影と連結成分の検出は、こうした行を
/// ルビとして本文から外す。外した行は、指定が無ければ記録されない。
fn is_ruby(text: &Text, texts: &[Text]) -> bool {
    texts.iter().any(|body| match order::anchor(body.core) {
        Some(Direction::Vertical) => is_small_beside(turned(text.core), turned(body.core)),
        _ => is_small_beside(text.core, body.core),
    })
}

/// 縦書きの列を、上から下への並びが左から右、右が上になるように倒した矩形。
fn turned(r: Rect) -> Rect {
    let right = r.x + r.width;
    Rect::new(r.y, u32::MAX / 2 - right, r.height, r.width)
}

/// 横書きの `body` のすぐ上に、高さが 6 割以下の `small` があるか。
fn is_small_beside(small: Rect, body: Rect) -> bool {
    let (bottom, middle) = (small.y + small.height, small.x + small.width / 2);
    5 * small.height <= 3 * body.height
        && bottom <= body.y + body.height / 4
        && body.y <= bottom + body.height / 2
        && (body.x..body.x + body.width).contains(&middle)
}

/// 横書きの 1 行の中に、上下に離れた横長の字の帯が 2 つ以上あれば、その行を外し、帯ごとの行の枠を返す。
///
/// 端の飾りや地の模様が 2 行をつなぐと、射影と連結成分では 1 行に見える。字の上下の絵 (横長でない帯) は、
/// 行を分ける理由にしない。本文の上のルビは、行に数えない。
fn split(texts: &[Text], lines: &mut Lines) -> Vec<Rect> {
    let (mut rows, mut merged) = (Vec::new(), Vec::new());
    for line in &lines.candidates {
        if line.direction != Direction::Horizontal || line.normalized.is_some() {
            continue;
        }
        let mut inside: Vec<&Text> = texts
            .iter()
            .filter(|t| 2 * overlap(t.core, line.rect) >= t.core.area() && !is_ruby(t, texts))
            .collect();
        inside.sort_by_key(|t| t.core.y);
        // 帯ごとの、反応の下端と枠
        let mut bands: Vec<(u32, Rect)> = Vec::new();
        for text in inside {
            let bottom = text.core.y + text.core.height;
            match bands.last_mut() {
                Some((end, frame)) if text.core.y < *end => {
                    *end = (*end).max(bottom);
                    *frame = union(*frame, text.frame);
                }
                _ => bands.push((bottom, text.frame)),
            }
        }
        if bands.len() > 1 && bands.iter().all(|(_, r)| 2 * r.width >= 3 * r.height) {
            merged.push(line.rect);
            rows.extend(bands.iter().map(|&(_, frame)| frame));
        }
    }
    lines.retain(|c| !merged.contains(&c.rect));
    rows
}

/// 地がほぼ単色か。明るさの近い画素 (前後 4 階調) が、画像の 9 割以上を占める。
fn is_flat(gray: &Plane) -> bool {
    let mut histogram = gray.histogram(0..gray.width, 0..gray.height).to_vec();
    histogram.extend([0; 8]);
    let ground = histogram.windows(9).map(|near| near.iter().sum::<usize>());
    ground.max().is_some_and(|n| 10 * n >= 9 * gray.data.len())
}

/// 1 字だけを切り出した画像の形か。
fn is_glyph_frame(page: Rect) -> bool {
    let (w, h) = (page.width as f32, page.height as f32);
    w <= h * GLYPH_FRAME_ASPECT && h <= w * GLYPH_FRAME_ASPECT
}

/// 横書きの行 `i` の枠を、行の中の字と見た所に合わせる。
///
/// 外側に模様があり、反応の無い側だけを、字と見た枠まで詰める。字と見た枠が行の左右の外まで続くときは、
/// そこまで延ばす。1 字ほどの大きさで、字の高さ以上に離れた端の枠は、字か絵かを読みで決める ([`Aside`])。
///
/// 検出の枠から作った行 (`found`) では、両端の外に横棒が残っているかを、いつも確かめる。
fn fit(
    gray: &Plane,
    texts: &[Text],
    responses: &Responses<'_>,
    lines: &mut Lines,
    (i, found): (usize, bool),
) {
    let line = &lines.candidates[i];
    let row = line.rect;
    if line.direction != Direction::Horizontal || line.normalized.is_some() {
        return;
    }
    let mut inside: Vec<Text> = texts
        .iter()
        .filter(|text| {
            let common = overlap(text.core, row);
            let middle = text.core.y + text.core.height / 2;
            2 * common >= text.core.area()
                || (common > 0 && (row.y..row.y + row.height).contains(&middle))
        })
        .copied()
        .collect();
    inside.sort_by_key(|text| text.core.x);
    if inside.is_empty() {
        return;
    }
    let idle = |x0: u32, y0: u32, x1: u32, y1: u32| {
        x0 < x1 && y0 < y1 && {
            let area = Rect::new(x0, y0, x1 - x0, y1 - y0);
            responses.peak(area) < QUIET && is_patterned(gray, area)
        }
    };
    let (mut left, mut right) = (row.x, row.x + row.width);
    let (mut top, mut bottom) = (row.y, row.y + row.height);
    let start = inside.iter().map(|t| t.frame.x).min().unwrap_or(left);
    let end = inside
        .iter()
        .map(|t| t.frame.x + t.frame.width)
        .max()
        .unwrap_or(right);
    if start < left || idle(left, top, start, bottom) {
        left = start;
    }
    if end > right || idle(end, top, right, bottom) {
        right = end;
    }
    let above = inside.iter().map(|t| t.frame.y).min().unwrap_or(top);
    let below = inside
        .iter()
        .map(|t| t.frame.y + t.frame.height)
        .max()
        .unwrap_or(bottom);
    if idle(left, top, right, above) {
        top = above;
    }
    if idle(left, below, right, bottom) {
        bottom = below;
    }
    let fitted = Rect::new(left, top, right - left, bottom - top);

    let apart = |end: usize, next: usize| {
        let (end, next) = (inside[end].core, inside[next].core);
        let between =
            (end.x.max(next.x)).saturating_sub((end.x + end.width).min(next.x + next.width));
        between >= end.height.min(next.height) && 2 * end.width <= 3 * end.height
    };
    // 枠が 2 つだけなら、小さい側だけを確かめる
    let n = inside.len();
    let narrower = |end: usize, next: usize| {
        n > 2 || (inside[end].core.width, end) < (inside[next].core.width, next)
    };
    let leading = n > 1 && narrower(0, 1) && apart(0, 1);
    let trailing = n > 1 && narrower(n - 1, n - 2) && apart(n - 1, n - 2);
    if leading {
        lines.asides.push(Aside {
            line: i,
            part: inside[0].frame,
            rest: (inside[1].frame.x, u32::MAX),
        });
    }
    if trailing {
        let text = inside[n - 2].frame;
        lines.asides.push(Aside {
            line: i,
            part: inside[n - 1].frame,
            rest: (0, text.x + text.width),
        });
    }
    // 検出の枠から漏れた端の横棒を切り落とした側は、棒まで戻して、読みで確かめる。離れた枠のある側は、
    // その枠を外すと決めてから戻す ([`without_aside`])
    let cut = (
        (found || left > row.x) && !leading,
        (found || right < row.x + row.width) && !trailing,
    );
    set_rect(lines, i, with_end_bars(gray, fitted, cut));
}

/// 行 `i` の枠と、延ばす前の行を替える。
fn set_rect(lines: &mut Lines, i: usize, (rect, shorter): (Rect, Option<Shorter>)) {
    lines.candidates[i].rect = rect;
    lines.candidates[i].unextended = shorter;
    lines.layout.lines[i] = rect;
}

/// 離れた枠 `aside` を行から外す。外した側の端と、横棒まで延ばしていた端は、残る字から延ばし直す。
pub(crate) fn without_aside(gray: &Plane, lines: &mut Lines, aside: &Aside) {
    let line = &lines.candidates[aside.line];
    let bars = line.unextended.as_ref().and_then(|s| s.target.bars());
    let row = line.unextended.as_ref().map_or(line.rect, |s| s.rect);
    let left = row.x.max(aside.rest.0);
    let right = (row.x + row.width).min(aside.rest.1);
    if left >= right {
        return;
    }
    let sides = (
        left > row.x || bars.is_some_and(|b| b.leading.is_some()),
        right < row.x + row.width || bars.is_some_and(|b| b.trailing.is_some()),
    );
    let rest = Rect::new(left, row.y, right - left, row.height);
    set_rect(lines, aside.line, with_end_bars(gray, rest, sides));
}

/// 行の枠 `rect` を、選んだ側 (左、右) の端の横棒 (「一」「ー」) まで延ばした枠と、延ばす前の行。棒が無ければ
/// 枠はそのまま。画面の全体を読むときと同じ探し方と確かめ方 ([`bars`]) を使う。
fn with_end_bars(gray: &Plane, rect: Rect, (left, right): (bool, bool)) -> (Rect, Option<Shorter>) {
    let stretch = (left || right)
        .then(|| bars::Ends::find(gray, rect))
        .flatten()
        .and_then(|ends| {
            let (leading, trailing) = (ends.leading.is_some(), ends.trailing.is_some());
            ends.stretch(left && leading, right && trailing)
        });
    match stretch {
        Some(stretch) => {
            let shorter = Shorter {
                rect,
                normalized: None,
                target: Target::Bars(stretch.ends),
            };
            (stretch.frame, Some(shorter))
        }
        None => (rect, None),
    }
}

/// 明暗の差が [`PATTERN`] 以上ある範囲か。
fn is_patterned(gray: &Plane, area: Rect) -> bool {
    let (mut low, mut high) = (u8::MAX, u8::MIN);
    for y in area.y as usize..area.bottom() as usize {
        for &v in &gray.row(y)[area.x as usize..area.right() as usize] {
            low = low.min(v);
            high = high.max(v);
        }
    }
    high - low >= PATTERN
}

/// 枠 `rect` の行を末尾に足し、その番号を返す。
fn add(lines: &mut Lines, rect: Rect, direction: Direction) -> usize {
    lines.candidates.push(Candidate {
        rect,
        direction,
        ruby: Vec::new(),
        normalized: None,
        unextended: None,
    });
    lines.layout.lines.push(rect);
    if let Some(panels) = &mut lines.layout.panel_refinement {
        panels.origins.push(LineOrigin::Response);
        if let Some(ruby) = &mut panels.ruby {
            ruby.push(RubySplit {
                body: rect,
                ruby: Vec::new(),
            });
        }
    }
    lines.candidates.len() - 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LineRegion;
    use crate::diagnostics::PanelRefinement;
    use crate::layout::given_lines;
    use crate::testutil::{binary_of, plane};

    /// 切り出しと、その中で検出モデルが反応した矩形 (確率 `p`) から、確かめた後の行を得る。
    fn reconciled(gray: &Plane, found: &[(Rect, f32)], before: &[Rect]) -> Lines {
        let (w, h) = (gray.width as u32, gray.height as u32);
        let page = [w + 2 * MARGIN, h + 2 * MARGIN];
        let size = page.map(|v| v as usize);
        let mut map = vec![0.0; size[0] * size[1]];
        for (r, p) in found {
            for y in r.y..r.y + r.height {
                let at = (y + MARGIN) as usize * size[0] + (r.x + MARGIN) as usize;
                map[at..at + r.width as usize].fill(*p);
            }
        }
        let region = |r: &Rect| {
            let direction = match r.height > 2 * r.width {
                true => Direction::Vertical,
                false => Direction::Horizontal,
            };
            LineRegion::new(*r).direction(direction)
        };
        let given: Vec<_> = before.iter().map(region).collect();
        let mut lines = given_lines(&binary_of(gray), &given);
        let (_, texts) = read_map(&map, size, page, gray.bounds()).unwrap();
        let responses = Responses::new(&map, size, page, gray.bounds());
        reconcile(gray, &texts, &responses, &mut lines);
        let rects: Vec<_> = lines.candidates.iter().map(|c| c.rect).collect();
        assert_eq!(rects, lines.layout.lines);
        lines
    }

    fn confirmed(gray: &Plane, found: &[(Rect, f32)], before: &[Rect]) -> (Vec<Rect>, Vec<Aside>) {
        let lines = reconciled(gray, found, before);
        (lines.layout.lines, lines.asides)
    }

    /// 縞のある地。どの範囲にも模様がある。
    fn striped(w: usize, h: usize) -> Plane {
        plane(w, h, |x, y| if (x + y) % 4 < 2 { 40 } else { 200 })
    }

    #[test]
    fn a_line_without_response_is_dropped_only_next_to_text() {
        let gray = plane(160, 40, |_, _| 120);
        let (edge, body) = (Rect::new(0, 0, 160, 3), Rect::new(0, 8, 160, 26));
        let text = (Rect::new(30, 12, 90, 18), 0.9);
        assert_eq!(confirmed(&gray, &[text], &[edge, body]).0, [body]);
        // 弱い反応しか無い行は、字の行とは言えない
        let weak = (Rect::new(10, 0, 60, 2), 0.15);
        assert_eq!(confirmed(&gray, &[text, weak], &[edge, body]).0, [body]);
        // どこにも反応が無ければ、点や淡い字を消さない
        assert_eq!(confirmed(&gray, &[], &[edge, body]).0, [edge, body]);
    }

    #[test]
    fn lines_of_a_silent_crop_are_doubted_unless_the_ground_is_flat() {
        let row = Rect::new(0, 8, 98, 15);
        let silent = reconciled(&striped(98, 25), &[], &[row]);
        assert!(silent.doubtful && silent.layout.lines == [row]);
        let text = (Rect::new(20, 8, 60, 14), 0.9);
        assert!(!reconciled(&striped(98, 25), &[text], &[row]).doubtful);
        // 単色の地の点や淡い字と、1 字だけの画像は疑わない
        let dot = plane(98, 25, |x, y| {
            if (48..51).contains(&x) && (11..14).contains(&y) {
                220
            } else {
                128
            }
        });
        let flat = reconciled(&dot, &[], &[row]);
        assert!(!flat.doubtful && flat.layout.lines == [row]);
        let glyph = striped(40, 40);
        assert!(!reconciled(&glyph, &[], &[glyph.bounds()]).doubtful);
    }

    #[test]
    fn a_missed_line_replaces_its_fragments() {
        let gray = plane(160, 60, |_, _| 120);
        let text = (Rect::new(40, 20, 80, 16), 0.9);
        let (rects, _) = confirmed(&gray, &[text], &[]);
        let [line] = rects[..] else {
            panic!("{rects:?}")
        };
        assert!(line.contains(&text.0) && line.height < 40);
        // 行の一部だけを囲んだ枠は、見つけた行に置き換わる。離れた行は残る
        let fragment = Rect::new(100, 24, 18, 10);
        assert_eq!(confirmed(&gray, &[text], &[fragment]).0, [line]);
        let other = (Rect::new(40, 46, 80, 12), 0.9);
        let below = Rect::new(0, 44, 160, 16);
        let (rects, _) = confirmed(&gray, &[text, other], &[fragment, below]);
        assert_eq!(rects, [line, below]);
    }

    #[test]
    fn only_patterned_and_silent_sides_are_cut() {
        let row = Rect::new(0, 0, 200, 40);
        let text = (Rect::new(50, 12, 100, 16), 0.9);
        let (cut, _) = confirmed(&striped(200, 40), &[text], &[row]);
        assert!(cut[0].x > 30 && cut[0].right() < 170 && cut[0].contains(&text.0));
        assert!(cut[0].y > 0 && cut[0].bottom() < 40);
        // 単色の余白は残す
        assert_eq!(
            confirmed(&plane(200, 40, |_, _| 90), &[text], &[row]).0,
            [row]
        );
        // 枠から漏れた字の弱い反応がある側は切らない
        let faint = (Rect::new(12, 18, 16, 3), 0.1);
        let (kept, _) = confirmed(&striped(200, 40), &[text, faint], &[row]);
        assert_eq!(kept[0].x, 0);
        assert!(kept[0].right() < 170);
    }

    #[test]
    fn a_bar_left_out_by_the_detector_is_restored_for_the_reading() {
        // 箱の字 5 つの行と、その右の横棒。両端には、切り落とす縦の線がある
        let draw = |bar: bool| {
            plane(260, 40, |x, y| {
                let glyph = (40..165).contains(&x) && (10..30).contains(&y) && {
                    let (dx, dy) = ((x - 40) % 25, y - 10);
                    dx < 20 && !((3..17).contains(&dx) && (3..17).contains(&dy))
                };
                let stroke = bar && (168..186).contains(&x) && (19..22).contains(&y);
                if glyph || stroke || (4..7).contains(&x) || (240..243).contains(&x) {
                    20
                } else {
                    230
                }
            })
        };
        let text = (Rect::new(42, 13, 120, 14), 0.9);
        for bar in [false, true] {
            let gray = draw(bar);
            let lines = reconciled(&gray, &[text], &[gray.bounds()]);
            let [line] = &lines.candidates[..] else {
                panic!("{:?}", lines.layout.lines)
            };
            assert!(line.rect.x > 7 && line.rect.right() < 240);
            assert_eq!(line.rect.right() >= 186, bar, "{:?}", line.rect);
            // 延ばした先が横棒の字かは、延ばす前の枠の読みと比べて決める
            let shorter = line.unextended.as_ref();
            assert_eq!(shorter.is_some(), bar);
            assert!(shorter.is_none_or(|s| s.rect.right() < 186 && s.target.bars().is_some()));
        }
    }

    #[test]
    fn a_bar_is_restored_beside_the_text_left_by_a_dropped_mark() {
        // 左の離れた印、箱の字 5 つ、その右の横棒、右端の縦の線
        let gray = plane(260, 40, |x, y| {
            let boxed = |x0: usize, count: usize| {
                (x0..x0 + 25 * count).contains(&x) && (10..30).contains(&y) && {
                    let (dx, dy) = ((x - x0) % 25, y - 10);
                    dx < 20 && !((3..17).contains(&dx) && (3..17).contains(&dy))
                }
            };
            let stroke = (193..211).contains(&x) && (19..22).contains(&y);
            if boxed(8, 1) || boxed(65, 5) || stroke || (240..243).contains(&x) {
                20
            } else {
                230
            }
        });
        let (mark, text) = (
            (Rect::new(10, 13, 14, 14), 0.9),
            (Rect::new(67, 13, 120, 14), 0.9),
        );
        let mut lines = reconciled(&gray, &[mark, text], &[gray.bounds()]);
        let [aside] = lines.asides[..] else {
            panic!("{:?}", lines.asides)
        };
        // 印のある側の端は決まっていないが、反対側の棒は戻す
        let right = |lines: &Lines| {
            let line = &lines.candidates[0];
            let shorter = line.unextended.as_ref().map(|s| s.rect);
            assert!(line.rect.right() >= 211 && line.rect.right() < 240);
            assert!(shorter.is_some_and(|s| s.right() < 211 && s.x == line.rect.x));
            line.rect
        };
        assert!(right(&lines).x < 10);
        without_aside(&gray, &mut lines, &aside);
        let rest = right(&lines);
        assert!((28..=65).contains(&rest.x) && lines.layout.lines == [rest]);
    }

    #[test]
    fn stacked_words_in_one_line_become_two_lines() {
        let gray = striped(132, 64);
        let row = gray.bounds();
        let (top, bottom) = (Rect::new(16, 10, 80, 16), Rect::new(18, 38, 80, 16));
        let (lines, _) = confirmed(&gray, &[(top, 0.9), (bottom, 0.9)], &[row]);
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains(&top) && lines[1].contains(&bottom));
        assert!(lines[0].bottom() <= 38 && lines[1].y >= 26);
        // 字の上の絵と、本文の上のルビでは分けない
        for above in [Rect::new(40, 8, 16, 16), Rect::new(30, 24, 40, 8)] {
            let found = [(above, 0.9), (bottom, 0.9)];
            let (lines, _) = confirmed(&gray, &found, &[row]);
            assert_eq!(lines.len(), 1, "{above:?}");
        }
        // ルビがあっても、本文の 2 行は分ける
        let gray = striped(208, 48);
        let (top, bottom) = (Rect::new(24, 10, 118, 12), Rect::new(24, 32, 118, 12));
        let found = [(Rect::new(56, 2, 40, 5), 0.9), (top, 0.9), (bottom, 0.9)];
        let (lines, _) = confirmed(&gray, &found, &[gray.bounds()]);
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains(&top) && lines[1].contains(&bottom));
        // 分けた行の端の離れた印も、読みで確かめる
        let mark = Rect::new(8, 6, 12, 12);
        let (top, bottom) = (Rect::new(65, 6, 110, 12), Rect::new(65, 30, 110, 12));
        let found = [(mark, 0.9), (top, 0.9), (bottom, 0.9)];
        let (lines, asides) = confirmed(&gray, &found, &[gray.bounds()]);
        assert_eq!((lines.len(), asides.len()), (2, 1));
        assert!(asides[0].line == 0 && asides[0].part.contains(&mark));
    }

    #[test]
    fn ruby_left_out_of_a_line_is_not_added_again() {
        let gray = striped(208, 48);
        let (body, ruby) = (Rect::new(21, 17, 125, 24), Rect::new(50, 10, 32, 6));
        let found = [(Rect::new(24, 20, 118, 18), 0.9), (ruby, 0.9)];
        // 元の行が本文の一部だけでも、全体でも同じ
        for before in [body, Rect::new(40, 20, 50, 18)] {
            assert_eq!(confirmed(&gray, &found, &[before]).0.len(), 1);
        }
        // 本文の下の小さい字と、本文から離れた字は、見落とした行
        for apart in [Rect::new(150, 10, 40, 6), Rect::new(50, 41, 32, 6)] {
            let found = [(Rect::new(24, 20, 118, 18), 0.9), (apart, 0.9)];
            assert_eq!(confirmed(&gray, &found, &[body]).0.len(), 2, "{apart:?}");
        }
        // 縦書きのルビは、列の右
        let gray = striped(64, 200);
        let column = Rect::new(12, 10, 24, 170);
        for (x, lines) in [(38, 1), (4, 2)] {
            let found = [
                (Rect::new(15, 14, 18, 160), 0.9),
                (Rect::new(x, 40, 6, 50), 0.9),
            ];
            let (kept, _) = confirmed(&gray, &found, &[column]);
            assert_eq!(kept.len(), lines, "{x}: {kept:?}");
        }
    }

    #[test]
    fn an_added_line_keeps_the_records_and_the_direction_of_its_page() {
        let gray = striped(48, 176);
        let (column, found) = (Rect::new(28, 21, 14, 122), Rect::new(8, 24, 11, 11));
        let given = [LineRegion::new(column).direction(Direction::Vertical)];
        let mut lines = given_lines(&binary_of(&gray), &given);
        lines.layout.panel_refinement = Some(PanelRefinement {
            method: lines.layout.method,
            before: Vec::new(),
            light_panels: Vec::new(),
            origins: vec![LineOrigin::Response],
            ruby: Some(vec![RubySplit {
                body: column,
                ruby: Vec::new(),
            }]),
        });
        let texts = [
            Text {
                frame: column,
                core: Rect::new(31, 24, 8, 116),
            },
            Text {
                frame: Rect::new(5, 21, 17, 17),
                core: found,
            },
        ];
        let (size, page) = ([96, 224], [96, 224]);
        let map = vec![0.9; size[0] * size[1]];
        let responses = Responses::new(&map, size, page, gray.bounds());
        reconcile(&gray, &texts, &responses, &mut lines);
        let directions: Vec<_> = lines.candidates.iter().map(|c| c.direction).collect();
        assert_eq!(directions, [Direction::Vertical; 2]);
        // 縦書きは、右の列から読む
        assert_eq!(lines.layout.lines, [column, texts[1].frame]);
        let panels = lines.layout.panel_refinement.unwrap();
        assert_eq!((panels.origins.len(), panels.ruby.unwrap().len()), (2, 2));
    }

    #[test]
    fn a_response_across_the_edge_counts_the_same_on_both_sides() {
        // 幅 112 と 103 の切り出し (103 は、地図の幅が 32 の倍数に丸められて等倍にならない)。左右対称に置いた
        // 反応は、どちらも 4 列のうち 2 列が切り出しの中にある
        for (crop, left) in [(112, 22), (103, 23)] {
            let size = [160, 96];
            let mut map = vec![0.0; size[0] * size[1]];
            for row in map.chunks_exact_mut(size[0]).skip(34).take(10) {
                row[left..left + 4].fill(0.9);
                row[size[0] - left - 4..size[0] - left].fill(0.9);
            }
            let crop = Rect::new(0, 0, crop, 48);
            let (found, kept) = read_map(&map, size, [crop.width + 48, 96], crop).unwrap();
            assert_eq!((found.strong.len(), kept.len()), (2, 2), "{crop:?}");
        }
    }

    #[test]
    fn the_number_of_responses_is_limited() {
        let size = [1760, 96];
        let mut map = vec![0.0; size[0] * size[1]];
        for (i, row) in map.chunks_exact_mut(size[0]).enumerate() {
            if (24..69).contains(&i) && (i - 24) % 5 < 4 {
                for x in (24..1724).step_by(5) {
                    row[x..x + 4].fill(0.9);
                }
            }
        }
        let crop = Rect::new(0, 0, 1712, 48);
        let (found, texts) = read_map(&map, size, [1760, 96], crop).unwrap();
        assert_eq!(
            (found.strong.len(), texts.len()),
            (REGION_LIMIT, REGION_LIMIT)
        );
    }

    #[test]
    fn a_crop_of_one_glyph_keeps_its_frame() {
        let gray = striped(40, 40);
        let text = (Rect::new(14, 14, 12, 12), 0.9);
        assert_eq!(
            confirmed(&gray, &[text], &[gray.bounds()]).0,
            [gray.bounds()]
        );
    }

    #[test]
    fn two_rows_found_as_one_response_keep_their_division() {
        let gray = plane(120, 60, |_, _| 120);
        let rows = [Rect::new(0, 4, 120, 26), Rect::new(0, 30, 120, 26)];
        let merged = (Rect::new(20, 8, 80, 44), 0.9);
        assert_eq!(confirmed(&gray, &[merged], &rows).0, rows);
    }

    #[test]
    fn a_pattern_that_grew_in_the_margin_is_not_text() {
        let gray = plane(120, 40, |_, _| 120);
        let size = [168, 88];
        let mut map = vec![0.0; size[0] * size[1]];
        for y in 2..30 {
            map[y * size[0] + 50..y * size[0] + 90].fill(0.9);
        }
        let (found, texts) = read_map(&map, size, [168, 88], gray.bounds()).unwrap();
        assert_eq!((found.strong.len(), texts.len()), (1, 0));
    }

    #[test]
    fn a_distant_mark_of_one_glyph_is_left_to_the_reading() {
        let gray = plane(240, 40, |_, _| 120);
        let row = gray.bounds();
        let word = (Rect::new(50, 12, 110, 16), 0.9);
        let mark = (Rect::new(200, 11, 18, 18), 0.9);
        let back = (Rect::new(8, 11, 18, 18), 0.9);
        let (rects, asides) = confirmed(&gray, &[word, mark], &[row]);
        assert_eq!(rects, [row]);
        let [aside] = asides[..] else {
            panic!("{asides:?}")
        };
        assert!(aside.part.contains(&mark.0) && !aside.part.contains(&word.0));
        assert!(aside.rest.0 == 0 && (160..200).contains(&aside.rest.1));
        // 両端に離れた印があれば、両方を確かめる
        assert_eq!(confirmed(&gray, &[back, word, mark], &[row]).1.len(), 2);
        // 字の並びに近い枠と、語の長さの枠は、行の一部として読む
        let near = (Rect::new(170, 11, 18, 18), 0.9);
        assert!(confirmed(&gray, &[word, near], &[row]).1.is_empty());
        let words = (Rect::new(180, 12, 56, 16), 0.9);
        assert!(
            confirmed(&gray, &[(Rect::new(10, 12, 110, 16), 0.9), words], &[row])
                .1
                .is_empty()
        );
    }
}
