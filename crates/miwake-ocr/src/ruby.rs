//! 本文の上または右にある独立したルビの行を、インク範囲の重なりで対応付ける。

use std::ops::Range;

use crate::geometry::union;
use crate::plane::{Plane, ink_bounds};
use crate::profile::{extent, runs};
use crate::result::Direction;
use miwake_core::Rect;

/// 学習した検出の枠 `rect` の中で、その行自身のインクが占める範囲。インクが無ければ空の矩形。
///
/// 検出の枠は行のまわりに余白を持ち、隣の行やルビのインクが端にかかる。枠の内側を一律に削ると、
/// 枠が行にぴったりのときに本文のインクまで削れ、本文の高さを小さく見積もる。ここでは、枠の中の
/// インクのある行 (縦書きは列) の連なりを帯として、枠の中心を通る帯から外へ広げる。次の帯の手前で
/// 止める。
///
/// - 枠の端にかかり、枠のすぐ外の行 (縦書きは列) にもインクがある帯 (隣の行のインク)。外のインクは
///   枠の幅 (縦書きは高さ) のどこにあってもよい。隣の字の離れた画 (濁点など) が、枠の中では
///   外の画とつながっていないことがある。
/// - ルビの側 (横書きは上、縦書きは右) にあり、そこまでの範囲に対して [`can_attach`] が成り立つ帯
///   (本文と同じ枠に入ったルビ)。本文の高さを測り切ってから比べるために、反対の側を先に広げる。
///
/// 止めた帯より外の帯も含めない。1 字の離れた画 (「き」の横画など) は、どちらにも当たらず、
/// 同じ行のインクとして残る。枠の中心にインクが無く、同じ近さの帯が 2 つあるときは、ルビの反対の側
/// (横書きは下、縦書きは左) の帯から広げる。
pub(crate) fn own_ink(plane: &Plane, rect: Rect, direction: Direction) -> Rect {
    measure(plane, rect, direction).own
}

/// 学習した検出の枠の中の、行自身のインクと、ルビの側の帯。
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Measured {
    /// その行自身のインクの範囲 ([`own_ink`])。インクが無ければ空の矩形。
    pub own: Rect,
    /// 行自身のインクをルビの側 (横書きは上、縦書きは右) へ広げるのを止めた帯の、枠の中のインクの
    /// 外接矩形。無ければ `None`。
    pub band: Option<Rect>,
}

/// 学習した検出の枠 `rect` の中の、行自身のインク ([`own_ink`]) と、ルビの側の帯。
///
/// 帯は、行自身のインクをルビの側へ広げるのを止めた帯。検出がルビに独立した枠を出さず、本文と
/// 1 つの枠にまとめたとき (小さいルビ) は、この帯にルビの字がある ([`glyphs`])。
pub(crate) fn measure(plane: &Plane, rect: Rect, direction: Direction) -> Measured {
    let Some(area) = rect.intersection(&plane.bounds()) else {
        return Measured::default();
    };
    let vertical = direction == Direction::Vertical;
    let xs = area.x as usize..area.right() as usize;
    let ys = area.y as usize..area.bottom() as usize;
    // 帯を並べる軸 (横書きは行、縦書きは列) の位置ごとの、インクの有無
    let occupied: Vec<bool> = if vertical {
        let mut columns = vec![false; xs.len()];
        for y in ys.clone() {
            for (column, &v) in columns.iter_mut().zip(&plane.row(y)[xs.clone()]) {
                *column |= v == 0;
            }
        }
        columns
    } else {
        ys.clone()
            .map(|y| plane.row(y)[xs.clone()].contains(&0))
            .collect()
    };
    let bands: Vec<_> = runs(0..occupied.len(), 0, |p| occupied[p]).collect();
    // 枠の中心 (位置の 2 倍で数える) を通る帯。通る帯が無ければ、中心に最も近い帯。同じ近さなら、
    // 本文の側 (横書きは番号の大きい帯、縦書きは番号の小さい帯)
    let center = occupied.len() - 1;
    let distance = |k: &usize| {
        let (first, last) = (2 * bands[*k].start, 2 * (bands[*k].end - 1));
        first.saturating_sub(center) + center.saturating_sub(last)
    };
    let nearest = if vertical {
        (0..bands.len()).min_by_key(distance)
    } else {
        (0..bands.len()).rev().min_by_key(distance)
    };
    let Some(main) = nearest else {
        return Measured::default();
    };
    // 枠のすぐ外の行 (縦書きは列) に、枠の幅 (縦書きは高さ) の範囲でインクがあるか
    let ink_outside = |position: Option<usize>| {
        position.is_some_and(|p| {
            if vertical {
                p < plane.width && ys.clone().any(|y| plane.at(p, y) == 0)
            } else {
                p < plane.height && plane.row(p)[xs.clone()].contains(&0)
            }
        })
    };
    let origin = if vertical { xs.start } else { ys.start };
    let leaks = |k: usize| {
        (bands[k].start == 0 && ink_outside(origin.checked_sub(1)))
            || (bands[k].end == occupied.len() && ink_outside(Some(origin + occupied.len())))
    };
    // 帯 `from` から `to` までのインクの外接矩形
    let span = |from: usize, to: usize| {
        let (start, len) = (bands[from].start, bands[to].end - bands[from].start);
        let (start, len) = (start as u32, len as u32);
        ink_bounds(
            plane,
            if vertical {
                Rect::new(area.x + start, area.y, len, area.height)
            } else {
                Rect::new(area.x, area.y + start, area.width, len)
            },
        )
    };
    let (mut low, mut high) = (main, main);
    if vertical {
        while low > 0 && !leaks(low - 1) {
            low -= 1;
        }
        while high + 1 < bands.len()
            && !leaks(high + 1)
            && !can_attach(span(high + 1, high + 1), span(low, high), direction)
        {
            high += 1;
        }
    } else {
        while high + 1 < bands.len() && !leaks(high + 1) {
            high += 1;
        }
        while low > 0
            && !leaks(low - 1)
            && !can_attach(span(low - 1, low - 1), span(low, high), direction)
        {
            low -= 1;
        }
    }
    let own = span(low, high);
    // 広げるのを止めた、ルビの側の帯
    let stopped = if vertical {
        (high + 1 < bands.len()).then_some(high + 1)
    } else {
        low.checked_sub(1)
    };
    Measured {
        own,
        band: stopped.map(|k| span(k, k)),
    }
}

/// 検出がそこを字の行と見た根拠の無い帯 (学習した検出が本文と同じ枠にまとめた帯、射影の行) の中の
/// インクを、字 (ルビ) と見るのに要る、帯の太さの下限 (画素)。これより細い帯は、インクの形で字と
/// 印を見分けられない。
pub(crate) const BAND_MIN_THICKNESS: u32 = 5;

/// 矩形 `r` の、字の並ぶ向き (横書きは横、縦書きは縦) の範囲。
pub(crate) fn along(r: Rect, direction: Direction) -> Range<u64> {
    match direction {
        Direction::Horizontal => u64::from(r.x)..r.right(),
        Direction::Vertical => u64::from(r.y)..r.bottom(),
    }
}

/// 矩形 `r` の、太さの向き (横書きは縦、縦書きは横) の範囲。
pub(crate) fn across(r: Rect, direction: Direction) -> Range<u64> {
    match direction {
        Direction::Horizontal => u64::from(r.y)..r.bottom(),
        Direction::Vertical => u64::from(r.x)..r.right(),
    }
}

/// 2 つの範囲が重なるか。
pub(crate) fn overlaps(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

/// 帯 `band` ([`Measured::band`]) のうち、行自身のインク `own` のルビの字の、インクの外接矩形。
/// ルビの字が無ければ `None`。
///
/// - 帯が枠の端にかかり、枠の外へ続いているときは、外まで測る ([`beyond`])。太さが本文の 3/5 を
///   越えたら、隣の行のインクなので、ルビにしない。
/// - 帯のインクを、字の並ぶ向きに、帯の太さより短いすき間でつないだ連なりに分ける。連なりは、帯の
///   長手の範囲の前後に帯の太さだけ広げて探す (枠の外へはみ出した字を、丸ごと 1 つにする)。ルビの
///   字は、長さが太さとほぼ同じで、字の間は詰まっている。本文の上に離れた記号 (アクセント、
///   ウムラウト、リング) は、1 つの長さが太さの 2 倍に届かず、記号どうしは太さ以上に離れる。
/// - 行に、ルビの無い本文の字があること。行自身のインクを、空いた位置で字に分け、帯のどの連なりとも
///   長手で重ならず、本文の太さの 1/3 以上ある字を調べる。ルビの側の端に届く位置の数が
///   帯の太さの 1/4 (2 以上) あること ([`bare_positions`])。1 字・2 字の漢字の行では、どの
///   字の上 (縦書きは右) の部分 (艹、宀、⺮、刂) も帯になり、ルビと形で見分けられないので、
///   ルビにしない。行の全部の字にルビがかかる行も、ルビにしない (行に残る)。
/// - 本文の長手の範囲 (横書きは左右、縦書きは上下) にかかり、`taken` が偽の連なりを、ルビの字に
///   する。`taken` には、ほかの枠の行のもの (その本文の上の画、行自身のインク、独立した枠のルビ)
///   を渡す。長さが帯の太さに満たず、インクの太さが帯の太さの 3/5 に満たない連なり (アクセント、
///   点) も、ルビの字にしない。ルビの字の間に、ルビの字でない連なりを挟むときは、ルビにしない
///   (外接矩形に、ほかの行の画が入る)。端にあれば、返すルビに入らないので、帯で切ると落ちる画に
///   なる (帯を採るかを決める側で、取り下げる)。
/// - 帯の太さが 5 画素以上 ([`BAND_MIN_THICKNESS`]) で、ルビの字に、字が 2 つ以上並んだ長さ (太さの
///   2 倍) の連なりがあること。1 字ぶんの連なり (アクセント、1 字だけのルビ) は、記号と見分け
///   られないので、それだけではルビにしない (行に残る)。
/// - ルビの字の外接矩形の太さが本文の 2/5 以上で、ほかは独立した枠のルビと同じ条件
///   ([`can_attach`]) に合うこと。独立した枠は、検出がそこを文字と見た根拠があるので、本文の 1/5
///   から付ける。帯にはその根拠が無く、本文の上に離れた小さい画 (i の点、ウムラウト、アクセント) も
///   帯になる。点の帯の太さは本文の 2/5 に満たない。小文字だけの行の上のアクセント (ê、å) は、
///   太さが本文 (小文字の高さ) の 2/5 を越えることがあるが、字が 2 つ並んだ長さの連なりにならない。
pub(crate) fn glyphs(
    plane: &Plane,
    band: Rect,
    own: Rect,
    direction: Direction,
    taken: impl Fn(Rect) -> bool,
) -> Option<Rect> {
    let piece = beyond(plane, band, own, direction)?;
    let vertical = direction == Direction::Vertical;
    let xs = piece.x as usize..piece.right() as usize;
    let ys = piece.y as usize..piece.bottom() as usize;
    let (positions, thickness) = if vertical {
        (ys.clone(), xs.len())
    } else {
        (xs.clone(), ys.len())
    };
    if thickness < BAND_MIN_THICKNESS as usize {
        return None;
    }
    // 連なりは、帯の長手の範囲の前後に、帯の太さだけ広げて探す。枠の外へはみ出した字 (帯の行のうち、
    // 枠の外の行にだけ画がある字) を、丸ごと 1 つの連なりにする
    let limit = if vertical { plane.height } else { plane.width };
    let positions =
        positions.start.saturating_sub(thickness)..(positions.end + thickness).min(limit);
    let pieces = linked_runs(plane, piece, positions, direction);
    let body = along(own, direction);
    if bare_positions(plane, &pieces, own, direction) < bare_minimum(thickness) {
        return None;
    }
    // 短くて細い連なり (アクセント、点) は、ルビの字にしない
    let slight = |r: &Rect| {
        let (span, rows) = (along(*r, direction), across(*r, direction));
        let short = span.end - span.start < thickness as u64;
        short && (rows.end - rows.start) * 5 < 3 * thickness as u64
    };
    let chosen: Vec<bool> = pieces
        .iter()
        .map(|&r| overlaps(&along(r, direction), &body) && !taken(r) && !slight(&r))
        .collect();
    let first = chosen.iter().position(|&c| c)?;
    let last = chosen.iter().rposition(|&c| c)?;
    let glyphs = &pieces[first..=last];
    let long = |r: &Rect| {
        let span = along(*r, direction);
        span.end - span.start >= 2 * thickness as u64
    };
    if chosen[first..=last].contains(&false) || !glyphs.iter().any(long) {
        return None;
    }
    let ruby = glyphs.iter().copied().reduce(union)?;
    attaches(ruby, own, direction, (2, 5)).then_some(ruby)
}

/// 帯 `band` のインクを、字の並ぶ向きに、帯の太さより短いすき間 (太さ - 1 までの空いた位置) で
/// つないだ連なりに分ける。連なりは、字の並ぶ向きの位置 `positions` の範囲で探し、連なりごとの
/// インクの外接矩形を返す。
fn linked_runs(
    plane: &Plane,
    band: Rect,
    positions: Range<usize>,
    direction: Direction,
) -> Vec<Rect> {
    let vertical = direction == Direction::Vertical;
    let xs = band.x as usize..band.right() as usize;
    let ys = band.y as usize..band.bottom() as usize;
    let thickness = if vertical { xs.len() } else { ys.len() };
    let inked = |p: usize| {
        if vertical {
            plane.row(p)[xs.clone()].contains(&0)
        } else {
            ys.clone().any(|y| plane.at(p, y) == 0)
        }
    };
    runs(positions, thickness.saturating_sub(1), inked)
        .map(|run| {
            let (start, len) = (run.start as u32, run.len() as u32);
            ink_bounds(
                plane,
                if vertical {
                    Rect::new(band.x, start, band.width, len)
                } else {
                    Rect::new(start, band.y, len, band.height)
                },
            )
        })
        .collect()
}

/// 行自身のインク `own` の、ルビの無い本文の字が、ルビの側の端まで届く位置の数。
///
/// 行自身のインクを、空いた位置 (横書きは列、縦書きは行) で字に分け、ルビの側の帯の連なり `pieces`
/// のどれとも長手で重ならない字について、ルビの側の端 (横書きは上端、縦書きは右端) にインクが
/// 本文の太さの 1/4 以内 (2 字分の行は 1/3 以内) まで届く位置を数える。「岩一」の「一」は「石」の上端近くにあるが、
/// 本文の太さの 1/3 に満たない。「へ」や「々」のように反対の端には届かない字もあるので、
/// 端に届くかはルビの側だけで調べる。
fn bare_positions(plane: &Plane, pieces: &[Rect], own: Rect, direction: Direction) -> usize {
    if own.is_empty() {
        return 0;
    }
    let body = along(own, direction);
    let depth = across(own, direction);
    let (start, end) = (depth.start as usize, depth.end as usize);
    let length = body.end - body.start;
    let height = depth.end - depth.start;
    let pair = length >= 4 && (7 * height..=9 * height).contains(&(4 * length));
    // 2 字のときは「木々」の「々」のように先端から数画素進むと幅が出る字を含める。
    let tolerance = if pair {
        (end - start).div_ceil(3)
    } else {
        ((end - start + 2) / 4).max(1)
    };
    let edge = match direction {
        Direction::Horizontal => start..start + tolerance,
        Direction::Vertical => end - tolerance..end,
    };
    let inked = |p: usize, q: usize| match direction {
        Direction::Horizontal => plane.at(p, q) == 0,
        Direction::Vertical => plane.at(q, p) == 0,
    };
    // 2 字の行では、下線を除いても中央の 2 列に左右の画の先が 1 画素ずつ残ることがある。
    // 両方の列が薄いときだけ、字を分ける境目として扱う。
    let middle = (body.start + length / 2) as usize;
    let thin = |p| (start..end).filter(|&q| inked(p, q)).take(2).count() == 1;
    let touching = pair && thin(middle) && (thin(middle - 1) || thin(middle + 1));
    runs(body.start as usize..body.end as usize, 0, |p| {
        (!touching || p != middle) && (start..end).any(|q| inked(p, q))
    })
    .filter(|letter| {
        let span = letter.start as u64..letter.end as u64;
        !pieces
            .iter()
            .any(|r| overlaps(&along(*r, direction), &span))
    })
    .filter(|letter| {
        extent(start..end, |q| letter.clone().any(|p| inked(p, q)))
            .is_some_and(|span| span.len() >= (end - start).div_ceil(3))
    })
    .flatten()
    .filter(|&p| edge.clone().any(|q| inked(p, q)))
    .count()
}

/// ルビの無い本文の字があると言うのに要る、ルビの側の端まで届く位置 ([`bare_positions`]) の数。
/// 帯の太さ `thickness` の 1/4 (2 以上)。
fn bare_minimum(thickness: usize) -> usize {
    (thickness / 4).max(2)
}

/// 行自身のインク `own` に、ルビの側の帯 `band` (インクの外接矩形) のかからない本文の字があるか。
///
/// 決まりは、検出が本文と同じ枠にまとめたルビ ([`glyphs`]) と同じ。帯を、帯の太さより短いすき間で
/// つないだ連なりに分け、どの連なりとも長手で重ならず、本文の太さの 1/3 以上ある字を調べる。
/// ルビの側の端まで届く位置 ([`bare_positions`]) が、帯の太さの 1/4 (2 以上) あること。
pub(crate) fn has_bare_glyph(plane: &Plane, band: Rect, own: Rect, direction: Direction) -> bool {
    let (Some(band), Some(own)) = (
        band.intersection(&plane.bounds()),
        own.intersection(&plane.bounds()),
    ) else {
        return false;
    };
    let positions = along(band, direction);
    let thickness = across(band, direction);
    let pieces = linked_runs(
        plane,
        band,
        positions.start as usize..positions.end as usize,
        direction,
    );
    bare_positions(plane, &pieces, own, direction)
        >= bare_minimum((thickness.end - thickness.start) as usize)
}

/// 帯のインク `piece` を、ルビの側 (横書きは上、縦書きは右) へ、インクが続くかぎり広げた矩形。
/// 字の並ぶ向きの範囲は `piece` のまま。インクは、帯のインクの並ぶ範囲 (横書きは列、縦書きは行) の
/// うち、本文 `own` の長手の範囲にかかる所だけを見る (隣の行の画が枠の外へ続いていても、たどらない)。
/// 太さが本文の 3/5 を越えたら `None` (隣の行のインクへ続いている)。
fn beyond(plane: &Plane, piece: Rect, own: Rect, direction: Direction) -> Option<Rect> {
    let seen = piece.intersection(&match direction {
        Direction::Horizontal => Rect::new(own.x, piece.y, own.width, piece.height),
        Direction::Vertical => Rect::new(piece.x, own.y, piece.width, own.height),
    })?;
    let xs = seen.x as usize..seen.right() as usize;
    let ys = seen.y as usize..seen.bottom() as usize;
    match direction {
        Direction::Horizontal => {
            let limit = u64::from(own.height) * 3 / 5;
            let mut top = ys.start;
            while top > 0 && plane.row(top - 1)[xs.clone()].contains(&0) {
                top -= 1;
                if (ys.end - top) as u64 > limit {
                    return None;
                }
            }
            let grown = (ys.start - top) as u32;
            Some(Rect::new(
                piece.x,
                top as u32,
                piece.width,
                piece.height + grown,
            ))
        }
        Direction::Vertical => {
            let limit = u64::from(own.width) * 3 / 5;
            let mut right = xs.end;
            while right < plane.width && ys.clone().any(|y| plane.at(right, y) == 0) {
                right += 1;
                if (right - xs.start) as u64 > limit {
                    return None;
                }
            }
            let grown = (right - xs.end) as u32;
            Some(Rect::new(
                piece.x,
                piece.y,
                piece.width + grown,
                piece.height,
            ))
        }
    }
}

/// `child` が、`parent` のルビの位置と大きさにあるか (太さは、親の 1/5 以上 3/5 以下)。
pub(crate) fn can_attach(child: Rect, parent: Rect, direction: Direction) -> bool {
    attaches(child, parent, direction, (1, 5))
}

/// ルビの太さの上限の、本文の太さに対する割合 (分子, 分母)。
const RUBY_MAX_THICKNESS: (u64, u64) = (3, 5);

/// 太さ `size` が、本文の太さ `body_size` に対して、ルビの太さの上限 ([`RUBY_MAX_THICKNESS`]) 以下か。
fn is_ruby_thickness(size: u32, body_size: u32) -> bool {
    let (numerator, denominator) = RUBY_MAX_THICKNESS;
    u64::from(size) * denominator <= u64::from(body_size) * numerator
}

/// [`is_ruby_thickness`] の上限を、整数の画素に切り上げて比べる (本文の太さ 12 なら、上限 7.2 を 8 に)。
/// 本文の太さが字のインクの高さのように小さいとき、上限の端数で、1 画素太いだけのルビを外さないため。
pub(crate) fn is_ruby_thickness_in_pixels(size: u32, body_size: u32) -> bool {
    let (numerator, denominator) = RUBY_MAX_THICKNESS;
    u64::from(size) * denominator <= u64::from(body_size) * numerator + (denominator - 1)
}

/// `child` が、`parent` のルビの位置と大きさにあるか。`lowest` は、子の太さの下限 (親の太さに対する
/// 分数)。
fn attaches(child: Rect, parent: Rect, direction: Direction, lowest: (u64, u64)) -> bool {
    let (start, end, pstart, pend, size, body_size, gap) = match direction {
        Direction::Horizontal => (
            u64::from(child.x),
            child.right(),
            u64::from(parent.x),
            parent.right(),
            child.height,
            parent.height,
            u64::from(parent.y).checked_sub(child.bottom()),
        ),
        Direction::Vertical => (
            u64::from(child.y),
            child.bottom(),
            u64::from(parent.y),
            parent.bottom(),
            child.width,
            parent.width,
            u64::from(child.x).checked_sub(parent.right()),
        ),
    };
    if !is_ruby_thickness(size, body_size) {
        return false;
    }
    let (size, body_size) = (u64::from(size), u64::from(body_size));
    if size < 3
        || size * lowest.1 < body_size * lowest.0
        || !gap.is_some_and(|v| v * 2 <= body_size)
    {
        return false;
    }
    let overlap = end.min(pend).saturating_sub(start.max(pstart));
    end > start && overlap * 5 >= (end - start) * 4
}

/// 親がちょうど1行に決まった注記の添字を、その本文の添字に対応付ける。
pub(crate) fn parents(
    bounds: &[Rect],
    direction: impl Fn(usize) -> Direction,
) -> Vec<Option<usize>> {
    parents_among(bounds, direction, |_, _| true)
}

/// [`parents`] の、親子になれる組を `together(子, 親)` が真の組に限るもの。`together` は、位置と
/// 大きさがルビに合う組 ([`can_attach`]) にだけ聞く。
pub(crate) fn parents_among(
    bounds: &[Rect],
    direction: impl Fn(usize) -> Direction,
    together: impl Fn(usize, usize) -> bool,
) -> Vec<Option<usize>> {
    let owners: Vec<_> = bounds
        .iter()
        .enumerate()
        .map(|(i, &child)| {
            let mut matches = bounds.iter().enumerate().filter(|&(j, &parent)| {
                i != j
                    && direction(i) == direction(j)
                    && can_attach(child, parent, direction(i))
                    && together(i, j)
            });
            let (parent, _) = matches.next()?;
            matches.next().is_none().then_some(parent)
        })
        .collect();
    owners
        .iter()
        .map(|owner| owner.filter(|&p| owners[p].is_none()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::plane;

    /// 横書きの 2 行のページ (120 × 60)。本文は y 14..30 と 42..58 (x 10..110)、ルビは本文の
    /// 2 画素上の y 4..12 と 32..40 (x 20..60)。
    fn ruby_page() -> Plane {
        plane(120, 60, |x, y| {
            let body = ((14..30).contains(&y) || (42..58).contains(&y))
                && (10..110).contains(&x)
                && x % 20 < 16;
            let ruby = ((4..12).contains(&y) || (32..40).contains(&y)) && (20..60).contains(&x);
            if body || ruby { 0 } else { 255 }
        })
    }

    #[test]
    fn the_limit_on_ruby_thickness_is_rounded_up_to_whole_pixels() {
        // 本文 12 の上限 3/5 は 7.2。切り上げた上限 8 までを、ルビの太さとする
        assert!(!is_ruby_thickness(8, 12));
        assert!(is_ruby_thickness_in_pixels(8, 12));
        assert!(!is_ruby_thickness_in_pixels(9, 12));
        // 割り切れるときは同じ
        assert!(is_ruby_thickness_in_pixels(6, 10));
        assert!(!is_ruby_thickness_in_pixels(7, 10));
        assert!(!is_ruby_thickness_in_pixels(16, 16));
    }

    #[test]
    fn the_ink_of_a_frame_stops_at_ink_that_continues_outside() {
        let page = ruby_page();
        let body = Rect::new(10, 14, 100, 16);
        let ruby = Rect::new(20, 4, 40, 8);
        // 本文の枠が、上のルビの下の 3 行と、次の行のルビの上の 3 行を含む
        let frame = Rect::new(8, 9, 104, 26);
        assert_eq!(ink_bounds(&page, frame), Rect::new(10, 9, 100, 26));
        assert_eq!(own_ink(&page, frame, Direction::Horizontal), body);
        // ルビの枠が、本文の上の 2 行を含む
        let frame = Rect::new(18, 2, 46, 14);
        assert_eq!(own_ink(&page, frame, Direction::Horizontal), ruby);
        // 枠がインクにぴったりでも、枠の中心を通る帯は外へ続いていても残す
        assert_eq!(own_ink(&page, body, Direction::Horizontal), body);
        let inside = Rect::new(10, 16, 100, 12);
        assert_eq!(own_ink(&page, inside, Direction::Horizontal), inside);
        // 測った範囲で、ルビは本文に付く。ぴったりの枠の内側を 1/8 ずつ削った範囲 (高さ 12) では、
        // ルビが本文の 3/5 より大きく見えて付かない
        assert!(can_attach(ruby, body, Direction::Horizontal));
        let inset = Rect::new(12, 16, 96, 12);
        assert!(!can_attach(ruby, inset, Direction::Horizontal));
    }

    #[test]
    fn a_ruby_band_inside_the_frame_is_not_part_of_the_body() {
        let page = ruby_page();
        // ルビと本文をまとめた枠。ルビは枠の中に収まっている
        let frame = Rect::new(8, 2, 104, 30);
        assert_eq!(ink_bounds(&page, frame), Rect::new(10, 4, 100, 26));
        assert_eq!(
            own_ink(&page, frame, Direction::Horizontal),
            Rect::new(10, 14, 100, 16)
        );
        // 2 行ぶんの帯は、本文に対してルビの条件に合わない (1 字の離れた画)。同じ行のインクに残す
        let strokes = plane(40, 40, |x, y| {
            let ink = (10..30).contains(&x) && ((8..10).contains(&y) || (12..26).contains(&y));
            if ink { 0 } else { 255 }
        });
        assert_eq!(
            own_ink(&strokes, strokes.bounds(), Direction::Horizontal),
            Rect::new(10, 8, 20, 18)
        );
        // 枠の中心にインクが無ければ、中心に最も近い帯から広げる
        let two = plane(40, 40, |x, y| {
            let ink = (10..30).contains(&x) && ((10..13).contains(&y) || (27..30).contains(&y));
            if ink { 0 } else { 255 }
        });
        assert_eq!(
            own_ink(&two, two.bounds(), Direction::Horizontal),
            Rect::new(10, 10, 20, 20)
        );
        // インクの無い枠と、画像の外の枠は空
        let blank = plane(40, 40, |_, _| 255);
        assert!(own_ink(&blank, blank.bounds(), Direction::Vertical).is_empty());
        assert!(own_ink(&page, Rect::new(120, 0, 8, 8), Direction::Horizontal).is_empty());
    }

    /// 枠 `rect` の、行自身のインクと、帯のルビの字 ([`glyphs`]。ほかの枠の無いページ)。
    fn ruby_in(page: &Plane, rect: Rect, direction: Direction) -> (Rect, Option<Rect>) {
        let measured = measure(page, rect, direction);
        let own = measured.own;
        let ruby = measured
            .band
            .and_then(|band| glyphs(page, band, own, direction, |_| false));
        (own, ruby)
    }

    #[test]
    fn a_ruby_band_in_the_frame_of_its_body_is_measured_as_ruby() {
        let page = ruby_page();
        let (body, ruby) = (Rect::new(10, 14, 100, 16), Rect::new(20, 4, 40, 8));
        // ルビと本文をまとめた枠。ルビ (高さ 8) は本文 (高さ 16) の 1/2
        let whole = Rect::new(8, 2, 104, 30);
        assert_eq!(
            measure(&page, whole, Direction::Horizontal),
            Measured {
                own: body,
                band: Some(ruby)
            }
        );
        assert_eq!(
            ruby_in(&page, whole, Direction::Horizontal),
            (body, Some(ruby))
        );
        // 枠がルビの下の 3 行だけを含む。帯は枠の中の 3 行で、ルビは、枠の外まで測る
        let cut = Rect::new(8, 9, 104, 23);
        let band = measure(&page, cut, Direction::Horizontal).band;
        assert_eq!(band, Some(Rect::new(20, 9, 40, 3)));
        assert_eq!(
            ruby_in(&page, cut, Direction::Horizontal),
            (body, Some(ruby))
        );
        // 帯のインクの並ぶ範囲 (x 20..60) の外にある、枠の外のインクは見ない
        let mut beside = page.clone();
        for y in 0..4 {
            beside.data[y * 120 + 70..y * 120 + 100].fill(0);
        }
        assert_eq!(ruby_in(&beside, cut, Direction::Horizontal).1, Some(ruby));
        // ルビの無い枠と、ルビだけの枠
        let plain = Rect::new(8, 13, 104, 18);
        assert_eq!(
            measure(&page, plain, Direction::Horizontal),
            Measured {
                own: body,
                band: None
            }
        );
        let alone = Rect::new(18, 2, 44, 11);
        assert_eq!(ruby_in(&page, alone, Direction::Horizontal), (ruby, None));
    }

    #[test]
    fn the_ruby_of_a_band_is_the_runs_over_the_text_that_are_no_one_elses() {
        // 本文 (x 10..104、y 14..30。字の幅 14、間 2) の上の帯 (y 4..12)。連なりは x 12..30、39..43、
        // 52..56 と、本文の範囲の外の x 110..130。本文の右の 3 字 (x 58..104) には、帯がかからない
        let page = plane(140, 40, |x, y| {
            let body = (10..104).contains(&x) && (x - 10) % 16 < 14 && (14..30).contains(&y);
            let runs = [12..30, 39..43, 52..56, 110..130];
            let band = (4..12).contains(&y) && runs.iter().any(|r| r.contains(&x));
            if body || band { 0 } else { 255 }
        });
        let own = Rect::new(10, 14, 94, 16);
        let band = Rect::new(12, 4, 118, 8);
        let found =
            |taken: &dyn Fn(Rect) -> bool| glyphs(&page, band, own, Direction::Horizontal, taken);
        // 本文の範囲の外の連なりは、ルビに入れない
        assert_eq!(found(&|_| false), Some(Rect::new(12, 4, 44, 8)));
        // ほかの枠の行のものと決まった、端の連なりは入れない
        assert_eq!(found(&|r| r.x == 52), Some(Rect::new(12, 4, 31, 8)));
        // ルビの字の間に、ほかの枠の行の連なりを挟むときは、ルビにしない
        assert_eq!(found(&|r| r.x == 39), None);
        // 字が 2 つ並んだ長さ (16) の連なり (x 12..30) が、ほかの枠の行のものなら、残りは 1 字ぶんずつ
        assert_eq!(found(&|r| r.x == 12), None);
        // 本文の範囲にかかる連なりが無い帯
        let away = Rect::new(110, 4, 20, 8);
        assert_eq!(
            glyphs(&page, away, own, Direction::Horizontal, |_| false),
            None
        );
    }

    /// 本文 (x 5..55、高さ `body`。字の幅 10、間 2) の `gap` 画素上に、高さ `band` の帯 (x 10..40) が
    /// ある横書きの行と、それを回した縦書きの列 (帯は本文の右)。本文は y 20 から (縦書きは
    /// x 40 - 20 - body から)。帯のかからない字 (x 41..55) がある。
    fn banded(body: usize, band: usize, gap: usize) -> [(Plane, Direction); 2] {
        let across = plane(60, 40, |x, y| {
            let glyph = (5..55).contains(&x) && (x - 5) % 12 < 10;
            let text = glyph && (20..20 + body).contains(&y);
            let above = (10..40).contains(&x) && (20 - gap - band..20 - gap).contains(&y);
            if text || above { 0 } else { 255 }
        });
        let down = plane(40, 60, |x, y| across.at(y, 39 - x));
        [(across, Direction::Horizontal), (down, Direction::Vertical)]
    }

    #[test]
    fn a_band_is_ruby_from_two_fifths_to_three_fifths_of_the_body() {
        // (行自身のインクの太さ, ルビの帯があるか)。横書きと縦書きで同じ
        let measured = |body, band, gap| {
            let [across, down] = banded(body, band, gap).map(|(page, direction)| {
                let (own, ruby) = ruby_in(&page, page.bounds(), direction);
                let thickness = match direction {
                    Direction::Horizontal => own.height,
                    Direction::Vertical => own.width,
                };
                (thickness, ruby.is_some())
            });
            assert_eq!(across, down, "{body} {band} {gap}");
            across
        };
        // 本文 15 に、帯 6 (2/5) と 9 (3/5)。帯は、行自身のインクから外れて、ルビになる
        assert_eq!(measured(15, 6, 2), (15, true));
        assert_eq!(measured(15, 9, 2), (15, true));
        // 本文の上に離れた点の帯 (本文 8 に 3、本文 15 に 5)。独立した枠のルビの条件 (1/5 以上) には
        // 合うので、行自身のインクからは外れるが、太さが 2/5 に満たないので、ルビにはしない
        assert_eq!(measured(8, 3, 2), (8, false));
        assert_eq!(measured(15, 5, 2), (15, false));
        // 太さが 5 画素に満たない帯は、本文の 2/5 以上でも、ルビにしない (字に見える大きさではない)
        assert_eq!(measured(10, 4, 2), (10, false));
        assert_eq!(measured(10, 5, 2), (10, true));
        // 太すぎる帯 (3/5 より大きい) と、本文から離れすぎた帯 (間が本文の 1/2 より大きい) は、
        // ルビの条件に合わない。行自身のインクに入る (1 字の離れた画と同じ扱い)
        assert_eq!(measured(10, 7, 2), (19, false));
        assert_eq!(measured(10, 5, 5), (10, true));
        assert_eq!(measured(10, 5, 6), (21, false));
    }

    #[test]
    fn a_band_is_ruby_only_with_a_run_two_glyphs_long() {
        // 本文 (y 14..30、高さ 16) の上の、高さ 8 の帯 (y 4..12)。帯のインクの列の範囲 (始まり, 終わり) を
        // 変える
        let ruby = |pieces: &[(usize, usize)]| {
            let across = plane(120, 40, |x, y| {
                let body = (10..110).contains(&x) && (x - 10) % 16 < 14 && (14..30).contains(&y);
                let band = (4..12).contains(&y)
                    && pieces.iter().any(|&(start, end)| (start..end).contains(&x));
                if body || band { 0 } else { 255 }
            });
            let down = plane(40, 120, |x, y| across.at(y, 39 - x));
            let found = [(across, Direction::Horizontal), (down, Direction::Vertical)].map(
                |(page, direction)| {
                    let (own, ruby) = ruby_in(&page, page.bounds(), direction);
                    // 帯は、ルビでなくても、行自身のインクには入らない
                    let thickness = match direction {
                        Direction::Horizontal => own.height,
                        Direction::Vertical => own.width,
                    };
                    assert_eq!(thickness, 16, "{pieces:?} {direction:?}");
                    ruby.is_some()
                },
            );
            assert_eq!(found[0], found[1], "{pieces:?}");
            found[0]
        };
        // 字が 2 つ並んだ長さ (太さの 2 倍の 16) の連なり
        assert!(ruby(&[(30, 46)]));
        assert!(!ruby(&[(30, 45)]));
        // 1 字ぶんの画 (アクセント、リング、1 字のルビ) は、いくつあっても、太さ以上に離れていれば
        // 別々の連なり
        assert!(!ruby(&[(30, 38)]));
        assert!(!ruby(&[(30, 38), (46, 54), (62, 70)]));
        // 太さより短いすき間は、同じ連なりに数える (字と字の間、1 字の中の画の間)
        assert!(ruby(&[(30, 38), (45, 53)]));
        assert!(ruby(&[(30, 34), (36, 40), (42, 46)]));
    }

    #[test]
    fn a_band_that_runs_into_the_next_line_is_not_ruby() {
        // 枠の上の端にかかる帯 (y 9..12) が、枠の外で上の行の本文 (y 0..12) につながっている。
        // 太さが本文の 3/5 を越えるので、ルビにしない
        let page = plane(120, 40, |x, y| {
            let above = (20..60).contains(&x) && y < 12;
            let body = (10..110).contains(&x) && (x - 10) % 16 < 14 && (14..30).contains(&y);
            if above || body { 0 } else { 255 }
        });
        assert_eq!(
            ruby_in(&page, Rect::new(8, 9, 104, 23), Direction::Horizontal),
            (Rect::new(10, 14, 100, 16), None)
        );
        // 画像の上の端で終わるルビ (y 4..12 の下の 8 行ぶんだけが画像にある) は、端までを測る
        let page = plane(120, 30, |x, y| {
            let ruby = (20..60).contains(&x) && y < 8;
            let body = (10..110).contains(&x) && (x - 10) % 16 < 14 && (10..26).contains(&y);
            if ruby || body { 0 } else { 255 }
        });
        let found = ruby_in(&page, Rect::new(8, 5, 104, 23), Direction::Horizontal);
        assert_eq!(found.1, Some(Rect::new(20, 0, 40, 8)));
        // 枠の上の端にかかる帯 (y 9..17) のうち、枠の外へ続くのは、本文の長手の範囲 (x 10..110) の外の
        // 画 (x 112..130) だけ。その画はたどらないので、帯の太さは枠の中の 8 のまま。ルビは x 20..60
        let page = plane(140, 40, |x, y| {
            let ruby = (20..60).contains(&x) && (9..17).contains(&y);
            let outside = (112..130).contains(&x) && y < 17;
            let body = (10..110).contains(&x) && (x - 10) % 16 < 14 && (19..35).contains(&y);
            if ruby || outside || body { 0 } else { 255 }
        });
        let frame = Rect::new(8, 9, 116, 28);
        let band = measure(&page, frame, Direction::Horizontal).band;
        assert_eq!(band, Some(Rect::new(20, 9, 104, 8)));
        let found = ruby_in(&page, frame, Direction::Horizontal);
        assert_eq!(
            found,
            (Rect::new(10, 19, 100, 16), Some(Rect::new(20, 9, 40, 8)))
        );
    }

    #[test]
    fn the_body_is_measured_whole_before_the_ruby_side_is_compared() {
        // 本文の帯 (y 14..24) の下に、離れた画の帯 (y 26..30) がある行と、その上のルビ (y 4..12)。
        // ルビは、本文の帯だけ (高さ 10) には大きすぎ、離れた画まで含めた高さ 16 になら付く
        let page = plane(60, 40, |x, y| {
            let body = (5..55).contains(&x) && ((14..24).contains(&y) || (26..30).contains(&y));
            let ruby = (10..40).contains(&x) && (4..12).contains(&y);
            if body || ruby { 0 } else { 255 }
        });
        let frame = Rect::new(3, 2, 54, 30);
        assert_eq!(
            own_ink(&page, frame, Direction::Horizontal),
            Rect::new(5, 14, 50, 16)
        );
    }

    #[test]
    fn a_tie_at_the_center_starts_from_the_band_on_the_body_side() {
        // 枠の中心 (y 19.5) から同じ近さに、上の帯 (y 8..16) と下の帯 (y 24..40)。上の帯は下の帯の
        // ルビの条件に合う。下の帯から広げて、上の帯を外す
        let page = plane(40, 40, |x, y| {
            let upper = (10..30).contains(&x) && (8..16).contains(&y);
            let lower = (5..35).contains(&x) && (24..40).contains(&y);
            if upper || lower { 0 } else { 255 }
        });
        assert_eq!(
            own_ink(&page, page.bounds(), Direction::Horizontal),
            Rect::new(5, 24, 30, 16)
        );
        // 縦書きは左の帯 (x 0..16) から広げて、右の帯 (x 24..32) を外す
        let page = plane(40, 40, |x, y| {
            let left = x < 16 && (5..35).contains(&y);
            let right = (24..32).contains(&x) && (10..30).contains(&y);
            if left || right { 0 } else { 255 }
        });
        assert_eq!(
            own_ink(&page, page.bounds(), Direction::Vertical),
            Rect::new(0, 5, 16, 30)
        );
    }

    #[test]
    fn the_ink_of_a_vertical_frame_leaves_out_the_ruby_on_its_right() {
        // 縦書きの 1 列 (x 10..26) と、その 2 画素右のルビ (x 28..34)。左には細い罫 (x 4..6)
        let page = plane(48, 100, |x, y| {
            let body = (10..26).contains(&x) && (8..92).contains(&y) && y % 20 < 16;
            let ruby = (28..34).contains(&x) && (12..40).contains(&y);
            let rule = (4..6).contains(&x) && (8..92).contains(&y);
            if body || ruby || rule { 0 } else { 255 }
        });
        let body = Rect::new(10, 8, 16, 84);
        // 枠の右端がルビの途中にある
        let frame = Rect::new(8, 5, 22, 90);
        assert_eq!(own_ink(&page, frame, Direction::Vertical), body);
        // ルビが枠の中に収まっている。左の罫は枠の中にあり、外へ続かないので同じ列に残る
        let frame = Rect::new(3, 5, 34, 90);
        assert_eq!(
            own_ink(&page, frame, Direction::Vertical),
            Rect::new(4, 8, 22, 84)
        );
        // ルビの枠は、左の本文の端を含んでも、ルビだけになる
        let frame = Rect::new(24, 9, 12, 34);
        assert_eq!(
            own_ink(&page, frame, Direction::Vertical),
            Rect::new(28, 12, 6, 28)
        );
        assert!(can_attach(
            Rect::new(28, 12, 6, 28),
            body,
            Direction::Vertical
        ));
    }

    #[test]
    fn annotations_need_one_nearby_parent_of_the_same_direction() {
        let child = Rect::new(40, 10, 18, 7);
        let main = Rect::new(20, 20, 90, 18);
        let next = Rect::new(38, 21, 60, 20);
        let far = Rect::new(20, 62, 90, 18);
        let note = Rect::new(130, 11, 15, 7);
        assert_eq!(
            parents(&[child, main, note, far], |_| Direction::Horizontal),
            [Some(1), None, None, None]
        );
        assert_eq!(
            parents(&[child, main, next], |_| Direction::Horizontal),
            [None; 3]
        );
        assert_eq!(
            parents(&[child, main], |i| if i == 0 {
                Direction::Vertical
            } else {
                Direction::Horizontal
            }),
            [None; 2]
        );
    }

    /// 本文の 3 字 (16 × 16。x 10・30・50 から、y 14..30) と、その上の帯 (y 4..12。インクは `over` の
    /// 列) のページ (80 × 34)。3 字目は、左から `reach` 列だけが本文の上端まで届き、残りの列は、上端が
    /// 本文の太さの 1/4 より下 (y 20)。`vertical` なら、行の上が右になるように回した縦書きの列にする。
    /// 返すのは、ページ、帯のインクの外接矩形 (`over` の最初の連なりから最後の連なりまで)、本文のインクの
    /// 外接矩形。
    fn line_under_a_band(
        over: &[(usize, usize)],
        reach: usize,
        vertical: bool,
    ) -> (Plane, Rect, Rect) {
        let ink = |x: usize, y: usize| {
            let glyph =
                |left: usize, top: usize| (left..left + 16).contains(&x) && (top..30).contains(&y);
            let third = glyph(50, 20) || ((50..50 + reach).contains(&x) && (14..30).contains(&y));
            let band =
                (4..12).contains(&y) && over.iter().any(|&(from, to)| (from..to).contains(&x));
            glyph(10, 14) || glyph(30, 14) || third || band
        };
        let (first, last) = (over[0].0 as u32, over[over.len() - 1].1 as u32);
        let (band, own) = (
            Rect::new(first, 4, last - first, 8),
            Rect::new(10, 14, 56, 16),
        );
        if vertical {
            let turned = |r: Rect| Rect::new(34 - r.y - r.height, r.x, r.height, r.width);
            let page = plane(34, 80, |x, y| if ink(y, 33 - x) { 0 } else { 255 });
            (page, turned(band), turned(own))
        } else {
            let page = plane(80, 34, |x, y| if ink(x, y) { 0 } else { 255 });
            (page, band, own)
        }
    }

    #[test]
    fn a_bar_beside_a_split_glyph_does_not_make_its_upper_part_ruby() {
        // 「岩一」のように、1 字目の下の部分 (y 14..30) の上端付近に、2 字目の横棒 (y 16..18) がある。
        // 別の字が下端に届いても、横棒は本文の高さを示さない。「へ」のような低い字を除かないよう、
        // 斜めの画の高さが本文の 1/3 (16 画素のうち 6 画素) に届いたら、帯をルビとみなす。
        for (third, expected) in [
            (30..30, false),
            (26..30, false),
            (14..19, false),
            (14..20, true),
            (14..27, true),
        ] {
            let row = plane(80, 34, |x, y| {
                let first = (6..30).contains(&x) && ((4..12).contains(&y) || (14..30).contains(&y));
                let bar = (34..50).contains(&x) && (16..18).contains(&y);
                let stroke = third.contains(&y) && (40 + y..43 + y).contains(&x);
                if first || bar || stroke { 0 } else { 255 }
            });
            let column = plane(34, 80, |x, y| row.at(y, 33 - x));
            for (page, direction) in [(row, Direction::Horizontal), (column, Direction::Vertical)] {
                let measured = measure(&page, page.bounds(), direction);
                let band = measured.band.unwrap();
                let bare = has_bare_glyph(&page, band, measured.own, direction);
                let ruby = glyphs(&page, band, measured.own, direction, |_| false);
                assert_eq!(
                    (bare, ruby),
                    (expected, expected.then_some(band)),
                    "{direction:?} {third:?}"
                );
            }
        }
    }

    #[test]
    fn a_line_has_a_bare_glyph_where_no_run_of_the_band_lies_over_a_glyph_that_reaches_the_edge() {
        for vertical in [false, true] {
            let direction = if vertical {
                Direction::Vertical
            } else {
                Direction::Horizontal
            };
            let bare = |over: &[(usize, usize)], reach: usize| {
                let (page, band, own) = line_under_a_band(over, reach, vertical);
                assert_eq!(ink_bounds(&page, band), band);
                assert_eq!(ink_bounds(&page, own), own);
                has_bare_glyph(&page, band, own, direction)
            };
            // 帯が 1 字目だけにかかる。2 字目と 3 字目には、かからない
            assert!(bare(&[(12, 24)], 16), "{vertical}");
            // 帯が、どの字にもかかる (字ごとの連なりは、帯の太さ 8 だけ離れていて、つながらない)
            assert!(!bare(&[(12, 24), (32, 44), (52, 64)], 16));
            // かからない字が 3 字目だけのとき。上端まで届く列が、帯の太さの 1/4 (2 以上) あれば、本文の字
            assert!(bare(&[(12, 44)], 16));
            assert!(bare(&[(12, 44)], 2));
            assert!(!bare(&[(12, 44)], 1));
            assert!(!bare(&[(12, 44)], 0));
            // 帯の太さより短いすき間は、同じ連なり。2 字目には、連なりの端の 2 列だけがかかる
            assert!(!bare(&[(12, 24), (31, 33)], 0));
            assert!(bare(&[(12, 24)], 0));
        }
        // インクの無い範囲と、画像の外の範囲
        let (page, band, own) = line_under_a_band(&[(12, 24)], 16, false);
        assert!(!has_bare_glyph(
            &page,
            band,
            Rect::new(70, 14, 8, 16),
            Direction::Horizontal
        ));
        assert!(!has_bare_glyph(
            &page,
            Rect::new(90, 4, 8, 8),
            own,
            Direction::Horizontal
        ));
        assert!(!has_bare_glyph(
            &page,
            band,
            Rect::default(),
            Direction::Horizontal
        ));
    }
}
