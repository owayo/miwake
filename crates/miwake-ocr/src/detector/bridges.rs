//! 横棒をはさんで切れた、横書きの行の枠をつなぐ。
//!
//! 学習した検出の確率の地図は、細い横棒の字 (「ー」「一」) の上で立ち上がらないことがある。語の中に
//! 横棒があると、語は棒の所で字ごとの成分に分かれ、成分の一部は採点で落ちる (中間の明るさの
//! ボタンの上の「サーバー」が「サ」に、「リーダー」が「リ」と「ダ」になる)。字 1 つの枠は、単独で
//! 読むと誤りやすい (「リ」を「U」と読む)。
//!
//! ここでは、行の枠の端の先に横棒があり ([`Row::scan`])、その先、語の中の字間の上限までに字が
//! 続くとき、その字と行を、1 つの枠にまとめる ([`join`])。棒は、ページのインクから見つける。棒の
//! 先の字は、検出が字と見た所であること: 採点を通った別の行の枠の中にあるか、採点で落ちた成分
//! (弱い成分。[`Region`]) がかかっていること。インクがあるだけでは、つながない (ラベルの横の印を、
//! 字として足さない)。弱い成分だけでは、行を作らない。
//!
//! まとめた枠は、検出の枠と同じに扱う (読みで確かめ直さない。まとめる前の字 1 つの枠の読みは、
//! 比べる相手にならない)。行の端に残る棒は、まとめた枠から、[`super::bars::Ends`] が延ばして、
//! 読みで確かめる。
//!
//! 検出が棒まで行の枠に入れていて、棒の先の 1 字だけが枠の外にある形 (「スター」と「ト」) は、
//! 棒で終わる行の直後の印と見分けられないので、ここではつながず、読みで確かめる候補にする
//! ([`glyphs`])。この形では、棒を含む側の枠の読みが 2 字以上あり、比べる相手になる。
use std::ops::Range;

use miwake_core::Rect;

use super::Region;
use super::bars::{self, Row, Side};
use crate::geometry::union;
use crate::plane::Plane;

/// つないだ後の枠。
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Joined {
    /// 枠。並びは、元の枠の順 (つないだ枠は、つないだ元の枠のうち、添字の最も小さいものの所)。
    pub frames: Vec<Rect>,
    /// 枠ごとの、元の枠の添字。つながなかった枠は、その枠 1 つ。つないだ枠は、つないだ元の枠
    /// (間の棒だけを囲む枠を含む) を、添字の順に並べたもの。
    pub sources: Vec<Vec<usize>>,
}

/// つなぐ相手。採点を通った枠か、弱い成分。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Node {
    Frame(usize),
    Weak(usize),
}

/// 枠の片方の端から見つけた、つなぐ相手。
#[derive(Clone, Debug, PartialEq, Eq)]
struct Link {
    /// 探し始めた枠と、その側。
    from: usize,
    side: Side,
    /// 相手。
    to: Node,
    /// 間の棒だけを囲む枠 (まとめた枠に入れて、行から外す)。
    bar_frame: Option<usize>,
    /// 弱い成分をつないだとき、まとめた枠に足す範囲 (棒の先の字から、成分の枠の端まで)。
    extent: Option<Rect>,
}

impl Link {
    /// つなぐ 2 つの端 (節と、その側)。左右の枠から見つけた同じ結合は、同じ値になる。
    fn ends(&self) -> ((Node, Side), (Node, Side)) {
        let (a, b) = (
            (Node::Frame(self.from), self.side),
            (self.to, self.side.other()),
        );
        if a <= b { (a, b) } else { (b, a) }
    }
}

/// 枠 `frames` ごとの、つなぐ相手になりうる枠か弱い成分 `weak` が、そばにあるか。
///
/// そばは、上下に重なり、左右の間が、2 つの矩形の高い方の高さの 3 倍まで (語の中の字間 2 つと棒
/// 1 本は、合わせて、行のインクの高さの 2.5 倍まで)。そばに何も無い枠は、相手を探さない (枠の
/// インクを測らない)。
pub(super) fn neighbored(frames: &[Rect], weak: &[Region]) -> Vec<bool> {
    let beside = |a: Rect, b: Rect| {
        let apart = u64::from(a.x.max(b.x)).saturating_sub(a.right().min(b.right()));
        let level = u64::from(a.y) < b.bottom() && u64::from(b.y) < a.bottom();
        level && apart <= 3 * u64::from(a.height.max(b.height))
    };
    (0..frames.len())
        .map(|i| {
            let others = (0..frames.len()).filter(|&j| j != i).map(|j| frames[j]);
            others
                .chain(weak.iter().map(|region| region.rect))
                .any(|other| beside(frames[i], other))
        })
        .collect()
}

/// 横書きの行の枠 `frames` のうち、`eligible` が真の枠を、横棒をはさんでつなぐ。`weak` は、採点で
/// 落ちた成分、`gray` は、ページのグレー。
///
/// 枠ごとに、その枠の中の明暗で分けたインク ([`Row::along`]) で、左右の端の先を見る。次のすべてが
/// 成り立つとき、その枠と相手を、1 つの枠 (外接矩形) にまとめる。
///
/// - 枠の端の先に横棒があり ([`Row::scan`])、その先、語の中の字間の上限 (行のインクの高さの 60%)
///   までに、次のインクの列が始まる ([`Row::continues`])。行のインクの端が棒 (枠の中) で、その先に
///   字が続くとき ([`Row::inner`]) も、同じに見る。
/// - 次のインクの列が、採点を通った別の枠 1 つ (`eligible` が真) の中にあるか、どの枠の中にも
///   無く、その列から続くインクの列に、弱い成分の、広げる前の矩形がかかる。
/// - 相手の字 (別の枠は、その枠の行のインク。弱い成分は、棒の先から成分の端までのインク) が、
///   この枠の行と同じ高さと位置にある ([`level`])。棒は、相手の字の帯でも、中ほどにある。
/// - まとめた枠が新しく囲む列 (行のインクの端の先から、棒の先の字の手前まで。枠の外の棒と、その
///   前後の間) に、ほかの枠が重ならない。ただし、棒 (全体が枠の外にあるもの) だけを囲む枠 1 つは、
///   まとめた枠に入れて、行から外す。弱い成分をつなぐときは、棒の先の字のインクの列にも、ほかの
///   枠が重ならない。枠の中にある棒 (枠が切った棒の、枠の中の続きを含む) と、その手前の間は、
///   もとからこの枠の中にあるので、見ない。
/// - 棒の前後の間 (枠の中にある間も) に、行を区切る縦の画 (罫線、面の境) が無い ([`Row::crossed`])。
/// - 棒の半分より多くが、どちらかの枠の中にあるとき (その行は、棒まで検出されている) は、検出が
///   この行の棒を取りこぼしている根拠が、もう 1 つあること。相手が枠なら、まとめた行のどちらかの
///   端の先に、行の端の棒 ([`Row::ends`]) がある。相手が弱い成分なら、相手の字の中か先に、行の
///   端の棒がある ([`bar_past`])。棒で終わる行の直後の印 (「メニュー」の横のアイコン) を、つながない。
///
/// 弱い成分をつないだ枠は、棒の先の字のインクの終わりに、枠の上下の余白と同じだけ足した所まで
/// (成分の広げた矩形が、それより先まであれば、そこまで)。上下は、もとの枠のまま。
///
/// 相手は、もとの枠ごとに探して、後でまとめる (枠の順によらない)。同じ結合を左右の枠から見つけた
/// ときは、1 つに数える。1 つの端に 2 つの相手が付くとき、棒だけの枠が 2 つの結合にかかるときは、
/// どちらもつながない ([`settle`])。弱い成分からは、相手を探さない。
pub(super) fn join(gray: &Plane, frames: &[Rect], eligible: &[bool], weak: &[Region]) -> Joined {
    let n = frames.len();
    let rows: Vec<Option<Row>> = frames
        .iter()
        .zip(eligible)
        .map(|(&frame, &ok)| ok.then(|| Row::along(gray, frame)).flatten())
        .collect();
    let mut links = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        let Some(row) = row else { continue };
        for side in [Side::Leading, Side::Trailing] {
            links.extend(link(Search::Join, i, side, row, frames, &rows, weak, gray));
        }
    }
    let links = settle(links);
    // 枠と弱い成分を節にして、つながるものをまとめる
    let mut parent: Vec<usize> = (0..n + weak.len()).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let index = |node: Node| match node {
        Node::Frame(i) => i,
        Node::Weak(k) => n + k,
    };
    for link in &links {
        let mut tie = |a: usize, b: usize| {
            let (a, b) = (root(&mut parent, a), root(&mut parent, b));
            parent[a.max(b)] = a.min(b);
        };
        tie(link.from, index(link.to));
        if let Some(bar) = link.bar_frame {
            tie(link.from, bar);
        }
    }
    let roots: Vec<usize> = (0..n).map(|i| root(&mut parent, i)).collect();
    let mut joined = Joined {
        frames: Vec::with_capacity(n),
        sources: Vec::with_capacity(n),
    };
    let mut placed = vec![None; n + weak.len()];
    for i in 0..n {
        match placed[roots[i]] {
            Some(at) => {
                let at: usize = at;
                joined.frames[at] = union(joined.frames[at], frames[i]);
                joined.sources[at].push(i);
            }
            None => {
                placed[roots[i]] = Some(joined.frames.len());
                joined.frames.push(frames[i]);
                joined.sources.push(vec![i]);
            }
        }
    }
    for link in &links {
        if let (Some(extent), Some(at)) = (link.extent, placed[roots[link.from]]) {
            joined.frames[at] = union(joined.frames[at], extent);
        }
    }
    joined
}

/// 候補 `links` から、重なりと食い違いを除く。
///
/// 同じ結合 (2 つの端が同じ) を左右の枠から見つけたものは、1 つにする。そのうえで、次の結合を捨てる。
///
/// - 1 つの端 (節と、その側) に 2 つ以上の結合が付くときは、その端に付く結合のどれも。
/// - 棒だけの枠として間に入れる枠が、ほかの結合の端の枠でもあるときは、その枠を間に入れる結合
///   (その枠を端にする結合は、残す)。
/// - 棒だけの枠が、2 つ以上の結合の間に入るときは、その枠を間に入れる結合のどれも。
fn settle(mut links: Vec<Link>) -> Vec<Link> {
    links.sort_by_key(|link| link.ends());
    let mut merged: Vec<Link> = Vec::with_capacity(links.len());
    for link in links {
        match merged.last_mut() {
            Some(last) if last.ends() == link.ends() => {
                last.bar_frame = last.bar_frame.or(link.bar_frame);
                last.extent = last.extent.or(link.extent);
            }
            _ => merged.push(link),
        }
    }
    let used = |end: (Node, Side)| {
        merged
            .iter()
            .filter(|link| link.ends().0 == end || link.ends().1 == end)
            .count()
    };
    let bar_clash = |link: &Link| {
        link.bar_frame.is_some_and(|bar| {
            merged.iter().any(|other| {
                other.from == bar
                    || other.to == Node::Frame(bar)
                    || (other.bar_frame == Some(bar) && other.ends() != link.ends())
            })
        })
    };
    let keep: Vec<bool> = merged
        .iter()
        .map(|link| {
            let (a, b) = link.ends();
            used(a) == 1 && used(b) == 1 && !bar_clash(link)
        })
        .collect();
    let mut keep = keep.into_iter();
    merged.retain(|_| keep.next().unwrap_or(false));
    merged
}

/// 2 つの字の並びの、インクの上端から下端までの行 `a` と `b` が、同じ行の高さと位置にあるか。
/// 高さは、小さい方が大きい方の 3/4 以上。上下の中心のずれは、小さい方の高さの 1/4 以内。
fn level(a: &Range<u32>, b: &Range<u32>) -> bool {
    leveled(a, b, (3, 4))
}

/// [`level`] の、高さの比の下限 `ratio` (分子, 分母) を選べる形。
///
/// 片仮名の高さは、字ごとに違う。ゴシック体 6 書体の 20〜32 px で、片仮名 2 字の組の高さの比
/// (低い方 / 高い方) を測ると、3/4 以上の組は 90% (書体によって 75%〜99%。「ル」と「ト」、「コ」と
/// 「ド」は届かない)、3/5 以上の組は 98.5%。上下の中心のずれは、どの組も、低い方の 1/4 に収まる。
fn leveled(a: &Range<u32>, b: &Range<u32>, ratio: (u32, u32)) -> bool {
    let (ha, hb) = (a.end - a.start, b.end - b.start);
    let (small, large) = (ha.min(hb), ha.max(hb));
    // 中心の差の 2 倍
    let offset = (a.start + a.end).abs_diff(b.start + b.end);
    ratio.1 * small >= ratio.0 * large && 2 * offset <= small
}

/// 棒の先の字 (インクの列の範囲 `glyph`。`next` は、棒に近い側の端の列) の中か先に、行の端の棒
/// ([`Row::ends_with_bar`]) があるか。字のインクの列の並びの終わりごとに、その先を見る (弱い成分が、
/// 字と、その先の棒までを囲むことがある)。
fn bar_past(row: &Row, glyph: &Range<u32>, next: u32, side: Side) -> bool {
    let mut at = next;
    loop {
        let run = row.run(at, side);
        // この並びの先の、インクの無い列
        let after = match side {
            Side::Leading => match run.start.checked_sub(1) {
                Some(after) => after,
                None => return false,
            },
            Side::Trailing => run.end,
        };
        if row.ends_with_bar(after, side) {
            return true;
        }
        // 字の中の、次のインクの列の並び
        let following = match side {
            Side::Leading => (glyph.start..after).rev().find(|&x| row.inked(x)),
            Side::Trailing => (after..glyph.end).find(|&x| row.inked(x)),
        };
        match following {
            Some(x) => at = x,
            None => return false,
        }
    }
}

/// 相手の探し方。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Search {
    /// 検出が棒を取りこぼした行を、相手とつなぐ ([`join`])。
    Join,
    /// 行のインクの端の棒 (枠の中) の隣の字 1 つを、読みで確かめる候補にする ([`glyphs`])。
    Glyph,
}

/// 枠 `i` の `side` の側の端から、相手を探す ([`join`] と [`glyphs`])。
#[allow(clippy::too_many_arguments)]
fn link(
    search: Search,
    i: usize,
    side: Side,
    row: &Row,
    frames: &[Rect],
    rows: &[Option<Row>],
    weak: &[Region],
    gray: &Plane,
) -> Option<Link> {
    let page = gray.bounds();
    let (found, next) = match search {
        // 枠の外の棒 (枠が切っていた棒を含む)。無ければ、行のインクの端の棒 (枠の中)。棒の先、
        // 字と棒の間の上限までに、次の字が始まること
        Search::Join => {
            let found = row.scan(side).or_else(|| row.inner(side))?;
            (found, row.continues(&found)?)
        }
        // 行のインクの端の棒 (枠の中) だけ。枠の外に棒がある行は、つなぐ決まりが見る。棒と字の
        // 間は、字の高さを測ってから確かめる
        Search::Glyph => {
            let found = row.inner_far(side).filter(|_| row.scan(side).is_none())?;
            (found, row.next(&found)?)
        }
    };
    let bar = row.bar(&found);
    let band = row.band();
    let height = band.end - band.start;
    let within = |r: Rect, x: u32| r.x <= x && u64::from(x) < r.right();
    let banded = |xs: Range<u32>| Rect::new(xs.start, band.start, xs.end - xs.start, height);
    // 棒の先から続くインクの列
    let run = row.run(next, side);
    let columns = row.columns();
    // 棒の先の字のインクの列と行。字は、棒の先の次のインクの列から、矩形 `extent` (相手の枠か、
    // 弱い成分の、広げる前の矩形) の端まで。端の列から続くインクの列までを、字に数える。インクは、
    // この行の明暗で見る。読みで確かめる候補は、そこから、つながるインクの全体を字に数える (行の
    // 帯の中では、字の一部しか見えないことがある。[`Row::whole`])
    let glyph_in = |extent: Rect| {
        let reach = match side {
            Side::Leading => extent.x.max(columns.start).min(run.start)..next + 1,
            Side::Trailing => {
                next..(extent.right().min(u64::from(columns.end)) as u32).max(run.end)
            }
        };
        let glyph = match side {
            Side::Leading => {
                let first = reach.clone().find(|&x| row.inked(x))?;
                row.run(first, side).start..next + 1
            }
            Side::Trailing => {
                let last = reach.clone().rev().find(|&x| row.inked(x))?;
                next..row.run(last, side).end
            }
        };
        match search {
            Search::Join => {
                let rows = row.glyph(gray, glyph.clone())?;
                Some((glyph, rows))
            }
            Search::Glyph => row.whole(gray, glyph),
        }
    };
    // 読みで確かめる候補の、相手の字。行と同じ高さと位置にあり (高さの比は、つなぐ決まりより
    // ゆるい)、棒の長さと、棒と字の間が、高い方の高さで測った上限に収まり、棒が、字の帯でも中ほどにあり、
    // 字は 1 つ (インクの幅が、行のインクの高さの 1.5 倍まで) で、図形の印と見分けられない形で
    // ないこと
    let candidate = |glyph: &Range<u32>, theirs: &Range<u32>| {
        leveled(&band, theirs, (3, 5))
            && row.fits(&found, theirs)
            && bars::centered(bar, theirs)
            && 2 * (glyph.end - glyph.start) <= 3 * height
            && !row.plain(gray, glyph.clone(), theirs.clone())
    };
    // まとめた枠が新しく囲む列 (行のインクの端の先から、棒の先の字の手前まで。枠の外の棒と、
    // その前後の間)。枠の縁が、棒の先の字の端を切っている行では、空
    let edge = row.edge(side);
    let added = match side {
        Side::Leading => (next + 1).min(edge)..edge,
        Side::Trailing => edge + 1..next.max(edge + 1),
    };
    // 棒の先の字を囲む、採点を通った枠
    let holders: Vec<usize> = (0..frames.len())
        .filter(|&j| j != i && within(frames[j], next))
        .filter(|&j| frames[j].intersection(&banded(next..next + 1)).is_some())
        .collect();
    // 棒の半分より多くが中にある枠は、その棒まで検出されている
    let holds = |r: Rect| {
        r.intersection(&bar)
            .is_some_and(|shared| 2 * shared.width > bar.width)
    };
    // 行の `side` の側の端の先に、行の端の棒 (検出が枠に入れなかった棒) があるか
    let dropped = |row: &Row, side: Side| row.scan(side).is_some_and(|bar| row.ends(&bar));
    let (to, extent, claimed) = match holders[..] {
        [j] => {
            // 相手の枠も、候補の枠であること
            let other = rows[j].as_ref()?;
            match search {
                Search::Join => {
                    let theirs = other.band();
                    if !level(&band, &theirs) || !bars::centered(bar, &theirs) {
                        return None;
                    }
                    // 棒まで検出されている行は、まとめた行のどちらかの端の先に、行の端の棒が
                    // あること
                    if (holds(row.frame()) || holds(frames[j]))
                        && !dropped(other, side)
                        && !dropped(row, side.other())
                    {
                        return None;
                    }
                }
                // 相手の字は、この行の明暗で測る (字 1 つを囲む枠の中の明暗は、輪の形の字では、
                // 地と字が逆に分かれることがある)。相手の枠は、測った字を囲む枠であること (字の
                // インクの外接矩形の、半分より多くを囲む。行の帯に端だけがかかる、別の行の枠を、
                // 字の枠にしない)
                Search::Glyph => {
                    let (glyph, theirs) = glyph_in(frames[j])?;
                    let ink = Rect::new(
                        glyph.start,
                        theirs.start,
                        glyph.end - glyph.start,
                        theirs.end - theirs.start,
                    );
                    let encloses = frames[j]
                        .intersection(&ink)
                        .is_some_and(|shared| 2 * shared.area() > ink.area());
                    if !encloses || !candidate(&glyph, &theirs) {
                        return None;
                    }
                }
            }
            (Node::Frame(j), None, added)
        }
        [] => {
            // 棒の先から続くインクの列に、広げる前の矩形がかかる、弱い成分と、その字
            let mut regions = weak.iter().enumerate().filter_map(|(k, region)| {
                region.core.intersection(&banded(run.clone()))?;
                let (glyph, theirs) = glyph_in(region.core)?;
                let fits = match search {
                    Search::Join => level(&band, &theirs) && bars::centered(bar, &theirs),
                    Search::Glyph => candidate(&glyph, &theirs),
                };
                fits.then_some((k, glyph))
            });
            let (k, glyph) = regions.next()?;
            match search {
                // 棒まで検出されている行は、相手の字の中か先に、行の端の棒があること
                Search::Join => {
                    if holds(row.frame()) && !bar_past(row, &glyph, next, side) {
                        return None;
                    }
                }
                // 相手になる成分が 2 つあるときは、決めない
                Search::Glyph => {
                    if regions.next().is_some() {
                        return None;
                    }
                }
            }
            // まとめた枠に足す範囲。字の先に、枠の上下の余白と同じだけ足す (成分の枠が、それより
            // 先まであれば、そこまで)。上下は、この枠のまま
            let region = weak[k].rect;
            let frame = row.frame();
            let extent = match side {
                Side::Leading => {
                    let left = region.x.min(glyph.start.saturating_sub(row.margin()));
                    Rect::new(left, frame.y, next + 1 - left, frame.height)
                }
                Side::Trailing => {
                    let right = region
                        .right()
                        .max(u64::from(glyph.end + row.margin()))
                        .min(page.right()) as u32;
                    Rect::new(next, frame.y, right - next, frame.height)
                }
            };
            let claimed = match side {
                Side::Leading => glyph.start..added.end,
                Side::Trailing => added.start..glyph.end,
            };
            (Node::Weak(k), Some(extent), claimed)
        }
        _ => return None,
    };
    // まとめた枠が新しく囲む列 (弱い成分をつなぐときは、相手の字のインクの列も) に重なる、ほかの
    // 枠。棒だけを囲む枠 1 つは、まとめた枠に入れる。枠の中にある棒と、その手前の間は、もとから
    // この枠の中なので、見ない
    let mut bar_frame = None;
    for (k, &other) in frames.iter().enumerate() {
        if k == i
            || to == Node::Frame(k)
            || claimed.is_empty()
            || other.intersection(&banded(claimed.clone())).is_none()
        {
            continue;
        }
        if bar_frame.is_some() || found.inside() > 0 || !row.holds_only(bar, other, None) {
            return None;
        }
        bar_frame = Some(k);
    }
    // 棒の前後の間 (枠の中にある間も) を、罫線や面の境が横切らない
    if row.crossed(row.span(&found, next)) {
        return None;
    }
    Some(Link {
        from: i,
        side,
        to,
        bar_frame,
        extent,
    })
}

/// 行の端の横棒 (枠の中) の隣の字 1 つまで延ばす候補。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Beside {
    /// 延ばす行の枠の添字。
    pub line: usize,
    /// 字が、行末の側 (右) にあるか。偽なら、行の先頭の側 (左)。
    pub trailing: bool,
    /// 字を囲む、採点を通った枠の添字。採点で落ちた成分だけがかかる字は `None`。
    pub glyph: Option<usize>,
    /// 延ばした枠 (字の枠があれば、行の枠との外接矩形。無ければ、[`join`] が弱い成分をつないだ
    /// 枠と同じ作り)。
    pub frame: Rect,
}

/// 横書きの行の枠 `frames` のうち、`eligible` が真の枠から、行のインクの端の横棒 (枠の中) の隣の
/// 字 1 つまで延ばす候補を探す。`weak` は、採点で落ちた成分、`gray` は、ページのグレー。
///
/// 検出が棒まで行の枠に入れていて、その先の 1 字だけが、別の枠か、採点で落ちた成分になっている形
/// (「スター」と「ト」)。[`join`] は、この形を、検出が棒を取りこぼした根拠がもう 1 つあるとき
/// だけつなぐ (棒で終わる行の直後の印を、字として足さないため)。ここでは、根拠が無くても候補に
/// して、延ばした枠の読みで確かめる (延ばす前の枠の読みに、仮名が 1 字増えるときだけ採る。
/// [`crate::diagnostics::Extension`])。候補にするのは、次のすべてが成り立つとき。
///
/// - 行のインクの端が、枠の中の細い横棒で ([`Row::inner_far`]。枠の縁が、隣の字の手前の端を、
///   ふつうの字間までの長さだけ切っていてもよい)、枠の外に、[`Row::scan`] が見つける棒が無い。
///   棒の先に、次のインクの列がある。
/// - 次のインクの列が、採点を通った別の枠 1 つ (`eligible` が真) の中にあるか、どの枠の中にも
///   無く、その列から続くインクの列に、弱い成分の、広げる前の矩形がかかる。弱い成分は、下の
///   条件を満たすものが、1 つだけであること。
/// - 相手の字は、この行の明暗で測る。棒の先の次のインクの列から、相手の枠 (弱い成分は、広げる
///   前の矩形) の端までのインクと、そこにつながるインクの全体 ([`Row::whole`])。相手の枠は、
///   その字のインクの外接矩形の、半分より多くを囲むこと。
/// - 相手の字が、行と同じ高さと位置にあり (高さは、小さい方が大きい方の 3/5 以上。[`leveled`])、
///   棒が、相手の字の帯でも、中ほどにある。
/// - 棒の長さと、棒と字の間が、横棒の長さの上限 (130%) と、字と棒の間の上限 (60%) に収まる。
///   上限は、行のインクと相手の字の、高い方の高さで測る ([`Row::fits`])。
/// - 相手の字は 1 つ (インクの幅が、行のインクの高さの 1.5 倍まで) で、図形の印と見分けられない
///   形 (中の空いた矩形の輪と、離れた横の画だけの形。[`Row::plain`]) でない。「□」「≡」は、
///   読みでも、片仮名の「ロ」「ミ」と見分けられない。
/// - 棒の先から字の手前までの列 (弱い成分の字は、字のインクの列も) に、ほかの枠が重ならず、
///   棒の前後の間に、行を区切る縦の画が無い ([`join`] と同じ)。
///
/// 1 つの行の両端に候補があるとき、1 つの相手に 2 つの行から候補が付くとき、相手の枠が、別の
/// 候補の行でもあるときは、どれも候補にしない (枠の順によらない)。
pub(super) fn glyphs(
    gray: &Plane,
    frames: &[Rect],
    eligible: &[bool],
    weak: &[Region],
) -> Vec<Beside> {
    let rows: Vec<Option<Row>> = frames
        .iter()
        .zip(eligible)
        .map(|(&frame, &ok)| ok.then(|| Row::along(gray, frame)).flatten())
        .collect();
    let mut links = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        let Some(row) = row else { continue };
        for side in [Side::Leading, Side::Trailing] {
            links.extend(link(Search::Glyph, i, side, row, frames, &rows, weak, gray));
        }
    }
    let lone = |link: &Link| {
        let from = links.iter().filter(|other| other.from == link.from).count();
        let to = links.iter().filter(|other| other.to == link.to).count();
        // 行が、別の候補の相手でもある。相手の枠が、別の候補の行でもある
        let chained = links
            .iter()
            .any(|other| other.to == Node::Frame(link.from) || Node::Frame(other.from) == link.to);
        from == 1 && to == 1 && !chained
    };
    links
        .iter()
        .filter(|link| lone(link))
        .filter_map(|link| {
            let (glyph, frame) = match (link.to, link.extent) {
                (Node::Frame(j), _) => (Some(j), union(frames[link.from], frames[j])),
                (Node::Weak(_), Some(extent)) => (None, union(frames[link.from], extent)),
                (Node::Weak(_), None) => return None,
            };
            Some(Beside {
                line: link.from,
                trailing: link.side == Side::Trailing,
                glyph,
                frame,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::paint;

    /// 幅 300・高さ 60 のページ。地は `ground`。
    fn page(ground: u8) -> Plane {
        Plane::from_vec(300, 60, vec![ground; 300 * 60])
    }

    /// 高さ 14 の字 (塗りつぶした正方形) を、x = `left` から描く (y = 20..34)。ふつうの字間は 4、
    /// 字と棒の間の上限は 8、棒の太さの上限は 3、長さは 6 から 18。
    fn glyph(page: &mut Plane, left: usize, ink: u8) {
        paint(page, left..left + 14, 20..34, ink);
    }

    /// 帯の中ほどの、太さ 2 の横棒 (y = 26..28)。
    fn bar(page: &mut Plane, xs: Range<usize>, ink: u8) {
        paint(page, xs, 26..28, ink);
    }

    /// x = `left` の字の、検出の枠 (字のまわりに 3 画素の余白)。
    fn frame(left: u32) -> Rect {
        Rect::new(left - 3, 17, 20, 20)
    }

    /// x = `left` の字にかかる、採点で落ちた成分 (広げる前の矩形は、字の中ほど)。
    fn weak(left: u32) -> Region {
        Region {
            rect: frame(left),
            core: Rect::new(left + 3, 23, 8, 8),
            score: 0.3,
        }
    }

    /// どの枠も候補にした [`join`]。
    fn joined(page: &Plane, frames: &[Rect], weak: &[Region]) -> Joined {
        join(page, frames, &vec![true; frames.len()], weak)
    }

    /// 字 (x = 80)・棒 (x = 97..110)・字 (x = 113) のページ。字と棒の間は 3。
    fn word(ground: u8, ink: u8) -> Plane {
        let mut page = page(ground);
        glyph(&mut page, 80, ink);
        bar(&mut page, 97..110, ink);
        glyph(&mut page, 113, ink);
        page
    }

    const SHADES: [(u8, u8); 2] = [(230, 30), (30, 230)];

    #[test]
    fn two_frames_with_a_bar_between_them_become_one_line() {
        for (ground, ink) in SHADES {
            let page = word(ground, ink);
            let frames = [frame(80), frame(113)];
            let found = joined(&page, &frames, &[]);
            assert_eq!(found.frames, [Rect::new(77, 17, 53, 20)]);
            assert_eq!(found.sources, [vec![0, 1]]);
            // 枠の順を逆にしても、同じ枠になる
            let reversed = joined(&page, &[frame(113), frame(80)], &[]);
            assert_eq!(reversed.frames, found.frames);
            // 候補でない枠 (縦書きの列、ルビ) は、どちらの側からも、つながない
            for eligible in [[true, false], [false, true], [false, false]] {
                assert_eq!(join(&page, &frames, &eligible, &[]).frames, frames);
            }
        }
    }

    #[test]
    fn a_word_is_joined_across_every_bar() {
        for (ground, ink) in SHADES {
            // 字・棒・字・棒・字・棒。行末の棒は、ここではつながない (行の端の棒として延ばす)
            let mut page = word(ground, ink);
            bar(&mut page, 130..143, ink);
            glyph(&mut page, 146, ink);
            bar(&mut page, 163..176, ink);
            let frames = [frame(146), frame(80), frame(113)];
            let found = joined(&page, &frames, &[]);
            assert_eq!(found.frames, [Rect::new(77, 17, 86, 20)]);
            assert_eq!(found.sources, [vec![0, 1, 2]]);
            // つながない枠は、元の順のまま残る
            let apart = Rect::new(200, 17, 40, 20);
            let found = joined(&page, &[apart, frame(80), frame(113), frame(146)], &[]);
            assert_eq!(found.frames, [apart, Rect::new(77, 17, 86, 20)]);
            assert_eq!(found.sources, [vec![0], vec![1, 2, 3]]);
        }
    }

    #[test]
    fn a_glyph_past_the_bar_is_taken_when_a_weak_component_lies_on_it() {
        for (ground, ink) in SHADES {
            let page = word(ground, ink);
            // 右の字に、採点で落ちた成分がかかる。枠は、字の先に、上下の余白と同じ 3 画素を足した所まで
            let found = joined(&page, &[frame(80)], &[weak(113)]);
            assert_eq!(found.frames, [Rect::new(77, 17, 53, 20)]);
            assert_eq!(found.sources, [vec![0]]);
            // 成分の枠が字より狭くても、字のインクの終わりまでを囲む。広ければ、成分の枠の端まで
            let narrow = Region {
                rect: Rect::new(113, 17, 8, 20),
                core: Rect::new(114, 23, 6, 8),
                score: 0.3,
            };
            let found = joined(&page, &[frame(80)], &[narrow]);
            assert_eq!(found.frames, [Rect::new(77, 17, 53, 20)]);
            let wide = Region {
                rect: Rect::new(108, 14, 40, 26),
                ..weak(113)
            };
            let found = joined(&page, &[frame(80)], &[wide]);
            assert_eq!(found.frames, [Rect::new(77, 17, 71, 20)]);
            // 左の字に成分がかかるときも、同じ
            let found = joined(&page, &[frame(113)], &[weak(80)]);
            assert_eq!(found.frames, [Rect::new(77, 17, 53, 20)]);
            // 棒の先にインクがあっても、成分がかからなければ、つながない
            assert_eq!(joined(&page, &[frame(80)], &[]).frames, [frame(80)]);
            let elsewhere = Region {
                core: Rect::new(116, 40, 8, 8),
                ..weak(113)
            };
            assert_eq!(
                joined(&page, &[frame(80)], &[elsewhere]).frames,
                [frame(80)]
            );
            // 成分だけでは、行を作らない
            assert!(joined(&page, &[], &[weak(80), weak(113)]).frames.is_empty());
            // 2 つの枠の間の字に成分がかかれば、3 つをまとめる
            let mut longer = word(ground, ink);
            bar(&mut longer, 130..143, ink);
            glyph(&mut longer, 146, ink);
            let found = joined(&longer, &[frame(80), frame(146)], &[weak(113)]);
            assert_eq!(found.frames, [Rect::new(77, 17, 86, 20)]);
            assert_eq!(found.sources, [vec![0, 1]]);
        }
    }

    #[test]
    fn a_frame_that_holds_only_the_bar_is_taken_into_the_line() {
        for (ground, ink) in SHADES {
            let page = word(ground, ink);
            // 棒だけを囲む枠 (x = 95..112、y = 23..31)
            let lone = Rect::new(95, 23, 17, 8);
            let found = joined(&page, &[frame(80), lone, frame(113)], &[]);
            assert_eq!(found.frames, [Rect::new(77, 17, 53, 20)]);
            assert_eq!(found.sources, [vec![0, 1, 2]]);
            // 棒のほかの画 (帯の上の点) も囲む枠が間にあれば、つながない
            let mut marked = word(ground, ink);
            paint(&mut marked, 100..104, 18..19, ink);
            let frames = [frame(80), Rect::new(95, 18, 17, 18), frame(113)];
            assert_eq!(joined(&marked, &frames, &[]).frames, frames);
            // 窓 (枠の行) からはみ出す枠は、中を確かめられないので、つながない
            let frames = [frame(80), Rect::new(95, 10, 17, 30), frame(113)];
            assert_eq!(joined(&page, &frames, &[]).frames, frames);
            // 左の行の枠 (x = 77..97) の中の別の字 (小さい「1」。x = 91..93) も囲む枠は、棒の半分より
            // 多くを囲んでいても、棒だけの枠ではない (まとめた行は、読みで確かめない)
            let mut other = Plane::from_vec(300, 60, vec![ground; 300 * 60]);
            paint(&mut other, 80..88, 20..34, ink);
            paint(&mut other, 91..93, 24..30, ink);
            bar(&mut other, 97..110, ink);
            glyph(&mut other, 113, ink);
            let frames = [
                Rect::new(77, 17, 20, 20),
                Rect::new(89, 22, 16, 10),
                frame(113),
            ];
            assert_eq!(joined(&other, &frames, &[]).frames, frames);
        }
    }

    #[test]
    fn the_gaps_and_the_bar_are_measured_like_a_bar_at_the_end_of_a_line() {
        for (ground, ink) in SHADES {
            // `draw` が、左の字 (x = 80) のページに、棒と右の字を描く。右の字は x = `right`
            let joins = |draw: &dyn Fn(&mut Plane), right: u32| {
                let mut page = page(ground);
                glyph(&mut page, 80, ink);
                draw(&mut page);
                glyph(&mut page, right as usize, ink);
                joined(&page, &[frame(80), frame(right)], &[]).frames.len() == 1
            };
            // 字と棒の間は、どちらの側も、語の中の字間の上限 (高さ 14 の 60% で、8) まで
            assert!(joins(&|p| bar(p, 102..115, ink), 123));
            assert!(!joins(&|p| bar(p, 103..116, ink), 124));
            assert!(!joins(&|p| bar(p, 102..115, ink), 124));
            // 棒の長さは 6 から 18
            assert!(joins(&|p| bar(p, 97..103, ink), 106));
            assert!(!joins(&|p| bar(p, 97..102, ink), 105));
            assert!(joins(&|p| bar(p, 97..115, ink), 118));
            assert!(!joins(&|p| bar(p, 97..116, ink), 119));
            // 棒の太さは 3 まで
            assert!(joins(&|p| paint(p, 97..110, 25..28, ink), 113));
            assert!(!joins(&|p| paint(p, 97..110, 25..29, ink), 113));
            // 棒の中心は、帯 (y = 20..34) の上下 1/4 ずつを除いた範囲
            assert!(joins(&|p| paint(p, 97..110, 23..25, ink), 113));
            assert!(!joins(&|p| paint(p, 97..110, 22..24, ink), 113));
            assert!(!joins(&|p| paint(p, 97..110, 32..34, ink), 113));
        }
    }

    #[test]
    fn marks_and_neighbors_that_are_not_a_word_broken_at_a_bar_stay_apart() {
        for (ground, ink) in SHADES {
            let stays =
                |name: &str, draw: &dyn Fn(&mut Plane), frames: &[Rect], weak: &[Region]| {
                    let mut page = page(ground);
                    glyph(&mut page, 80, ink);
                    draw(&mut page);
                    let found = joined(&page, frames, weak);
                    assert_eq!(found.frames, frames, "{name} on {ground}");
                };
            let pair = [frame(80), frame(113)];
            // 棒が無い、同じ高さの 2 つの語 (間は字間の上限)
            stays(
                "no bar",
                &|p| glyph(p, 98, ink),
                &[frame(80), frame(98)],
                &[],
            );
            // 棒の長さの上限を 1 画素超えた罫
            let rule = |p: &mut Plane| {
                bar(p, 97..116, ink);
                glyph(p, 119, ink);
            };
            stays("rule", &rule, &[frame(80), frame(119)], &[]);
            // 下線の位置の棒
            let underline = |p: &mut Plane| {
                paint(p, 97..110, 32..34, ink);
                glyph(p, 113, ink);
            };
            stays("underline", &underline, &pair, &[]);
            // 字の横の「+」 (縦の画が、棒の太さに収まらない)
            let plus = |p: &mut Plane| {
                bar(p, 97..110, ink);
                paint(p, 102..105, 21..33, ink);
                glyph(p, 113, ink);
            };
            stays("plus", &plus, &pair, &[]);
            // 字の横の「×」 (斜めの画)
            let cross = |p: &mut Plane| {
                for k in 0..12 {
                    paint(p, 98 + k..100 + k, 21 + k..22 + k, ink);
                    paint(p, 98 + k..100 + k, 32 - k..33 - k, ink);
                }
                glyph(p, 113, ink);
            };
            stays("cross", &cross, &pair, &[]);
            // 棒の先の字が、行の字より小さい (上に寄った小さい字)
            let small = |p: &mut Plane| {
                bar(p, 97..110, ink);
                paint(p, 113..121, 20..28, ink);
            };
            stays(
                "small glyph",
                &small,
                &[frame(80), Rect::new(110, 17, 14, 14)],
                &[],
            );
            let small_weak = Region {
                rect: Rect::new(110, 17, 14, 14),
                core: Rect::new(114, 21, 6, 6),
                score: 0.3,
            };
            stays("small weak glyph", &small, &[frame(80)], &[small_weak]);
            // 棒の先の字が、枠の行より上へ続く (行より高い印)
            let tall = |p: &mut Plane| {
                bar(p, 97..110, ink);
                paint(p, 113..127, 8..40, ink);
            };
            stays("tall mark", &tall, &[frame(80)], &[weak(113)]);
            // 棒の前の間を、縦の罫が通る (字とは違う明るさ)
            let ruled = |p: &mut Plane| {
                bar(p, 97..110, ink);
                glyph(p, 113, ink);
                paint(p, 95..96, 10..50, if ground > ink { 180 } else { 80 });
            };
            stays("rule across", &ruled, &pair, &[]);
            // 棒で終わる行 (棒まで枠の中) の直後の、採点を通った印の枠と、成分のかかる印
            let menu = |p: &mut Plane| {
                bar(p, 97..110, ink);
                glyph(p, 113, ink);
            };
            let line = Rect::new(77, 17, 36, 20);
            stays("mark after a bar", &menu, &[line, frame(113)], &[]);
            stays("weak mark after a bar", &menu, &[line], &[weak(113)]);
        }
    }

    #[test]
    fn a_bar_inside_a_frame_joins_only_with_another_bar_dropped_from_the_line() {
        for (ground, ink) in SHADES {
            // 字と棒を囲む枠 (x = 77..113) と、棒の先の字、その先の、行の端の棒 (x = 130..143)
            let mut page = word(ground, ink);
            bar(&mut page, 130..143, ink);
            let line = Rect::new(77, 17, 36, 20);
            // 棒の先の字の枠。その先に、枠の外の棒があるので、検出がこの行の棒を取りこぼしている
            let found = joined(&page, &[line, frame(113)], &[]);
            assert_eq!(found.frames, [Rect::new(77, 17, 53, 20)]);
            // 棒の先の字に成分がかかるときも、字の先に棒があれば、つなぐ
            let found = joined(&page, &[line], &[weak(113)]);
            assert_eq!(found.frames, [Rect::new(77, 17, 53, 20)]);
            // 棒を先頭に囲む枠 (x = 94..130) と、その左の字。右の端の先に棒がある
            let found = joined(&page, &[frame(80), Rect::new(94, 17, 36, 20)], &[]);
            assert_eq!(found.frames, [Rect::new(77, 17, 53, 20)]);
            // 行の端の棒が、枠の中まで入っていれば、取りこぼした棒は無い
            let whole = [frame(80), Rect::new(94, 17, 52, 20)];
            assert_eq!(joined(&page, &whole, &[]).frames, whole);
            // 行の端の先の、中が空の小さい四角い印 (面が横長でない) は、取りこぼした棒の根拠に
            // ならない
            let mut marked = word(ground, ink);
            paint(&mut marked, 130..136, 24..30, ink);
            paint(&mut marked, 132..134, 26..28, ground);
            let frames = [line, frame(113)];
            assert_eq!(joined(&marked, &frames, &[]).frames, frames);
            // 枠の中の棒に重なる枠 (もとから、行の枠に重なっている) は、まとめる妨げにならない。
            // その枠は、行のまま残る
            let over = Rect::new(95, 23, 12, 8);
            let found = joined(&page, &[line, over], &[weak(113)]);
            assert_eq!(found.frames, [Rect::new(77, 17, 53, 20), over]);
            // 枠の中の、字と棒の間を、縦の罫が通る行は、どちらの側からも、つながない
            let mut ruled = page.clone();
            paint(
                &mut ruled,
                95..96,
                10..50,
                if ground > ink { 180 } else { 80 },
            );
            let frames = [line, frame(113)];
            assert_eq!(joined(&ruled, &frames, &[]).frames, frames);
            assert_eq!(joined(&ruled, &[line], &[weak(113)]).frames, [line]);
        }
    }

    #[test]
    fn a_bar_cut_by_the_frame_and_frames_at_the_edge_of_the_page_are_joined() {
        for (ground, ink) in SHADES {
            // 左の枠 (x = 77..99) が、棒を 2 列切っている
            let page = word(ground, ink);
            let found = joined(&page, &[Rect::new(77, 17, 22, 20), frame(113)], &[]);
            assert_eq!(found.frames, [Rect::new(77, 17, 53, 20)]);
            // ページの左右の縁の語
            let mut edges = Plane::from_vec(50, 40, vec![ground; 50 * 40]);
            paint(&mut edges, 0..14, 20..34, ink);
            paint(&mut edges, 17..30, 26..28, ink);
            paint(&mut edges, 33..47, 20..34, ink);
            let frames = [Rect::new(0, 17, 17, 20), Rect::new(30, 17, 20, 20)];
            assert_eq!(
                joined(&edges, &frames, &[]).frames,
                [Rect::new(0, 17, 50, 20)]
            );
            let found = joined(&edges, &[frames[0]], &[weak(33)]);
            assert_eq!(found.frames, [Rect::new(0, 17, 50, 20)]);
        }
    }

    #[test]
    fn an_end_claimed_twice_is_not_joined() {
        // 左の字の右の端を、2 つの相手が取り合う結合は、どちらも捨てる
        let link = |from: usize, to: Node| Link {
            from,
            side: Side::Trailing,
            to,
            bar_frame: None,
            extent: None,
        };
        let kept = settle(vec![link(0, Node::Frame(1)), link(2, Node::Frame(3))]);
        assert_eq!(kept.len(), 2);
        // 同じ結合を、相手の側からも見つけたものは、1 つに数える
        let back = Link {
            from: 1,
            side: Side::Leading,
            to: Node::Frame(0),
            bar_frame: Some(5),
            extent: None,
        };
        let kept = settle(vec![link(0, Node::Frame(1)), back.clone()]);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].bar_frame, Some(5));
        // 1 つの成分を、2 つの枠が同じ側から取り合う
        let kept = settle(vec![link(0, Node::Weak(0)), link(2, Node::Weak(0))]);
        assert!(kept.is_empty());
        // 棒だけの枠が、ほかの結合の端でもある
        let clash = Link {
            bar_frame: Some(2),
            ..link(0, Node::Frame(1))
        };
        let kept = settle(vec![clash, link(2, Node::Frame(3))]);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].from, 2);
    }

    #[test]
    fn lines_are_level_within_a_quarter_of_the_smaller_height() {
        // 高さは 3/4 以上。中心のずれは、小さい方の高さの 1/4 まで
        assert!(level(&(20..34), &(20..34)));
        assert!(level(&(20..36), &(22..34)));
        assert!(!level(&(20..37), &(22..34)));
        assert!(level(&(20..34), &(23..37)));
        assert!(!level(&(20..34), &(24..38)));
    }
    /// x = 80 の字と、その右の棒 (x = 97..110) までを囲む枠 (棒は、枠の中)。
    const ENDS_WITH_BAR: Rect = Rect {
        x: 77,
        y: 17,
        width: 36,
        height: 20,
    };

    /// 棒 (x = 97..110) と、その右の x = 113 の字を囲む枠 (棒は、枠の中)。
    const STARTS_WITH_BAR: Rect = Rect {
        x: 94,
        y: 17,
        width: 36,
        height: 20,
    };

    /// どの枠も候補にした [`glyphs`]。
    fn beside(page: &Plane, frames: &[Rect], weak: &[Region]) -> Vec<Beside> {
        glyphs(page, frames, &vec![true; frames.len()], weak)
    }

    #[test]
    fn the_glyph_beside_a_bar_inside_the_frame_is_a_candidate_to_check_by_reading() {
        for (ground, ink) in SHADES {
            let page = word(ground, ink);
            // 行の枠が棒で終わり、その先の字が、別の枠にある。つなぐ決まりは、根拠が無いので、
            // つながない。読みで確かめる候補になり、延ばした枠は、2 つの枠の外接矩形
            let frames = [ENDS_WITH_BAR, frame(113)];
            assert_eq!(joined(&page, &frames, &[]).frames, frames);
            let whole = Rect::new(77, 17, 53, 20);
            let found = beside(&page, &frames, &[]);
            let wanted = Beside {
                line: 0,
                trailing: true,
                glyph: Some(1),
                frame: whole,
            };
            assert_eq!(found, [wanted]);
            // 枠の順を逆にしても、同じ候補
            let found = beside(&page, &[frame(113), ENDS_WITH_BAR], &[]);
            let reversed = Beside {
                line: 1,
                glyph: Some(0),
                ..wanted
            };
            assert_eq!(found, [reversed]);
            // 字に、採点で落ちた成分だけがかかるとき。字の枠は無い
            let found = beside(&page, &[ENDS_WITH_BAR], &[weak(113)]);
            let unframed = Beside {
                glyph: None,
                ..wanted
            };
            assert_eq!(found, [unframed]);
            // 行の先頭の側
            let found = beside(&page, &[STARTS_WITH_BAR, frame(80)], &[]);
            let leading = Beside {
                trailing: false,
                ..wanted
            };
            assert_eq!(found, [leading]);
            let found = beside(&page, &[STARTS_WITH_BAR], &[weak(80)]);
            let wanted = Beside {
                glyph: None,
                ..leading
            };
            assert_eq!(found, [wanted]);
        }
    }

    #[test]
    fn a_glyph_beside_a_bar_needs_a_response_of_the_detector_and_an_eligible_frame() {
        for (ground, ink) in SHADES {
            let page = word(ground, ink);
            let frames = [ENDS_WITH_BAR, frame(113)];
            // 字に、枠も成分も無い。成分が、字にかからない
            assert_eq!(beside(&page, &[ENDS_WITH_BAR], &[]), []);
            let elsewhere = Region {
                core: Rect::new(116, 40, 8, 8),
                ..weak(113)
            };
            assert_eq!(beside(&page, &[ENDS_WITH_BAR], &[elsewhere]), []);
            // 相手になる成分が 2 つあるときは、決めない
            let again = Region {
                core: Rect::new(118, 24, 6, 6),
                ..weak(113)
            };
            assert_eq!(beside(&page, &[ENDS_WITH_BAR], &[weak(113), again]), []);
            // 候補でない枠 (縦書きの列、ルビ、延ばした枠) は、行にも、字の枠にもしない
            for eligible in [[true, false], [false, true], [false, false]] {
                assert_eq!(glyphs(&page, &frames, &eligible, &[]), []);
            }
            // 棒が枠の外にある行は、つなぐ決まりが見る (ここでは、候補にしない)
            assert_eq!(beside(&page, &[frame(80), frame(113)], &[]), []);
            assert_eq!(beside(&page, &[frame(80)], &[weak(113)]), []);
            // 行のインクの端が棒でない行
            assert_eq!(
                beside(&page, &[frame(80), Rect::new(94, 17, 17, 20)], &[]),
                []
            );
        }
    }

    #[test]
    fn a_mark_shaped_glyph_or_more_than_one_glyph_is_not_a_candidate() {
        for (ground, ink) in SHADES {
            // 棒の先が、中の空いた矩形 (「□」)。別の枠でも、成分でも、候補にしない
            let mut boxed = word(ground, ink);
            paint(&mut boxed, 115..125, 22..32, ground);
            assert_eq!(beside(&boxed, &[ENDS_WITH_BAR, frame(113)], &[]), []);
            assert_eq!(beside(&boxed, &[ENDS_WITH_BAR], &[weak(113)]), []);
            // 棒の先が、離れた横の画だけの形 (「≡」)
            let mut stacked = word(ground, ink);
            paint(&mut stacked, 113..127, 22..26, ground);
            paint(&mut stacked, 113..127, 28..32, ground);
            assert_eq!(beside(&stacked, &[ENDS_WITH_BAR, frame(113)], &[]), []);
            assert_eq!(beside(&stacked, &[ENDS_WITH_BAR], &[weak(113)]), []);
            // 棒の先の字が、2 つぶんの幅 (x = 113..141)
            let mut wide = word(ground, ink);
            paint(&mut wide, 127..141, 20..34, ink);
            let frames = [ENDS_WITH_BAR, Rect::new(110, 17, 34, 20)];
            assert_eq!(beside(&wide, &frames, &[]), []);
            let over = Region {
                rect: Rect::new(110, 17, 34, 20),
                core: Rect::new(116, 23, 22, 8),
                score: 0.3,
            };
            assert_eq!(beside(&wide, &[ENDS_WITH_BAR], &[over]), []);
            // 字の高さが違う (行の字の 3/5 に満たない)
            let mut small = word(ground, ink);
            paint(&mut small, 113..127, 20..26, ground);
            assert_eq!(beside(&small, &[ENDS_WITH_BAR, frame(113)], &[]), []);
        }
    }

    #[test]
    fn candidates_that_share_a_line_or_a_glyph_are_all_left_out() {
        for (ground, ink) in SHADES {
            // 字 (x = 47)・棒 (x = 64..77)・字 (x = 80)・棒 (x = 97..110)・字 (x = 113)。中の字の
            // 枠が、両側の棒までを囲む
            let mut page = word(ground, ink);
            glyph(&mut page, 47, ink);
            bar(&mut page, 64..77, ink);
            let middle = Rect::new(61, 17, 52, 20);
            // 片側にだけ相手があれば、候補は 1 つ
            let found = beside(&page, &[middle, frame(113)], &[]);
            assert_eq!(found.len(), 1);
            assert_eq!((found[0].line, found[0].trailing), (0, true));
            let found = beside(&page, &[middle, frame(47)], &[]);
            assert_eq!((found[0].line, found[0].trailing), (0, false));
            // 両端に相手があると、どちらも候補にしない
            assert_eq!(beside(&page, &[middle, frame(47), frame(113)], &[]), []);
            assert_eq!(beside(&page, &[middle], &[weak(47), weak(113)]), []);
            // 1 つの字を、両側の行が相手にするとき (字 80 の左右に、棒で終わる枠と、棒から始まる枠)
            let left = Rect::new(44, 17, 36, 20);
            let right = Rect::new(94, 17, 36, 20);
            let lone = Rect::new(77, 17, 20, 20);
            assert_eq!(beside(&page, &[left, lone], &[]).len(), 1);
            assert_eq!(beside(&page, &[right, lone], &[]).len(), 1);
            assert_eq!(beside(&page, &[left, lone, right], &[]), []);
            assert_eq!(beside(&page, &[left, right], &[weak(80)]), []);
        }
    }
    #[test]
    fn a_mark_taller_than_the_line_is_measured_as_a_whole() {
        for (ground, ink) in SHADES {
            // 棒の先の、行の字より高い「□」(x = 113..131、y = 18..36。太さ 2)。行の帯 (y = 20..34)
            // には、左右の縦の画だけが見える。成分の矩形は、左の画にだけかかる
            let mut right = page(ground);
            glyph(&mut right, 80, ink);
            bar(&mut right, 97..110, ink);
            paint(&mut right, 113..131, 18..36, ink);
            paint(&mut right, 115..129, 20..34, ground);
            let part = Region {
                rect: Rect::new(110, 15, 24, 24),
                core: Rect::new(114, 21, 14, 12),
                score: 0.3,
            };
            assert_eq!(beside(&right, &[ENDS_WITH_BAR], &[part]), []);
            let framed = [ENDS_WITH_BAR, Rect::new(110, 15, 24, 24)];
            assert_eq!(beside(&right, &framed, &[]), []);
            // 左右を逆にした配置 (「□」は x = 76..94。成分の矩形は、右の画にだけかかる)
            let mut left = page(ground);
            glyph(&mut left, 113, ink);
            bar(&mut left, 97..110, ink);
            paint(&mut left, 76..94, 18..36, ink);
            paint(&mut left, 78..92, 20..34, ground);
            let part = Region {
                rect: Rect::new(73, 15, 24, 24),
                core: Rect::new(80, 21, 13, 12),
                score: 0.3,
            };
            assert_eq!(beside(&left, &[STARTS_WITH_BAR], &[part]), []);
            // 同じ高さの、塗りつぶした字なら、候補になる (字の全体は、x = 113..131)
            let mut solid = page(ground);
            glyph(&mut solid, 80, ink);
            bar(&mut solid, 97..110, ink);
            paint(&mut solid, 113..131, 18..36, ink);
            let part = Region {
                rect: Rect::new(110, 15, 24, 24),
                core: Rect::new(114, 21, 14, 12),
                score: 0.3,
            };
            let found = beside(&solid, &[ENDS_WITH_BAR], &[part]);
            assert_eq!(found.len(), 1);
            assert_eq!(found[0].frame, Rect::new(77, 17, 57, 20));
        }
    }

    #[test]
    fn the_frame_of_another_line_is_not_the_frame_of_the_glyph() {
        for (ground, ink) in SHADES {
            // 棒の先の字 (x = 113..127、y = 20..33) には、枠も成分も無い。下の行の字 (y = 42..56) の
            // 枠 (y = 33..59) が、行の帯に、インクの無い 1 行だけかかる
            let mut page = page(ground);
            glyph(&mut page, 80, ink);
            bar(&mut page, 97..110, ink);
            paint(&mut page, 113..127, 20..33, ink);
            paint(&mut page, 113..127, 42..56, ink);
            let below = Rect::new(110, 33, 20, 26);
            assert_eq!(beside(&page, &[ENDS_WITH_BAR, below], &[]), []);
            // 字を囲む枠なら、候補になる
            let around = Rect::new(110, 17, 20, 19);
            let found = beside(&page, &[ENDS_WITH_BAR, around], &[]);
            assert_eq!(found.len(), 1);
            assert_eq!(found[0].glyph, Some(1));
        }
    }
}
