//! 横書きの行の端の横棒。検出の枠の外に落ちた「一」「ー」を、ページのインクから見つける。
//!
//! 検出モデルは、行の先頭や行末にある細い横棒の字 (漢数字の「一」、長音符「ー」) を、行と同じ
//! 成分にしないことがある (罫や下線と同じ形に見え、確率の地図に残らない)。行の枠は、成分の外接
//! 矩形を字の高さの半分ほど広げたものなので、1 字ぶん離れた横棒には届かず、その字は読まれない
//! (「一覧」が「覧」になる)。
//!
//! ここでは、枠の左右の、行のインクの帯の中に、細い横棒が 1 本だけあるかを調べ、あれば、その棒
//! までを行の枠にする ([`find`])。画素からは、字の横棒と、同じ形の飾り (見出しの両脇の線) を
//! 見分けられない。延ばした枠の行は、延ばす前の枠と両方を読んで、延ばした先に増えた字が横棒の
//! 字かを確かめる ([`crate::Engine::recognize`])。
//!
//! インクは、枠の中のグレーから、枠ごとに決める ([`Local`])。ページと明暗が逆の面にある行でも、
//! 行の字の明るさに近い画素がインクになる。

use std::ops::Range;

use miwake_core::Rect;

use crate::frame_ink::Local;
use crate::layout::{Bar, Bars};
use crate::plane::{Plane, ink_bounds};

/// 行のインクの高さがこれより小さい行は、延ばさない (横棒の太さを、字の画と見分けられない)。
const MIN_HEIGHT: usize = 8;

/// 端の横棒まで延ばした行の枠。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Stretch {
    /// 延ばした枠 (上下は、延ばす前の枠のまま)。
    pub frame: Rect,
    /// 延ばした側と、その側の横棒を、延ばす前の枠が切っていたか (棒の一部が、延ばす前の枠の中に
    /// ある)。
    pub ends: Bars,
}

/// 行のインクの端から外へ見つけた横棒。位置は窓の座標。
struct Found {
    /// 棒のインクの、外側の端の列。
    outer: usize,
    /// 棒の、延ばす前の枠のインクの中にある長さ (枠が棒を切っていたときだけ、0 でない)。
    inside: usize,
    /// 棒のインク (枠の中の続きを含む) の、上端と下端の行。
    rows: (usize, usize),
}

/// 横書きの行の枠 `frame` の左右に、行の端の横棒があれば、その棒まで延ばした枠を返す。
///
/// 行のインク (枠の中の明暗で分けたインクの、枠の中の外接矩形) の左右を、行のインクの帯 (上端から
/// 下端までの行) の中で、列ごとに外へ見ていく。次のすべてが成り立つ側を、棒まで延ばす (左右は
/// 別々に決める。片方だけが成り立てば、その側だけを延ばす)。
///
/// - 行のインクの端から、ふつうの字間 (行のインクの高さの 30%) までに、インクの列が始まる。枠が
///   棒を切っているとき (枠の縁をまたいでインクが続く) は、間は 0。
/// - そこから続くインクの列をまとめた、帯の中のインクの上端から下端までが、細い横棒に収まる (太さが
///   高さの 1/4 以下)。縦の画や、上下に 2 本ある画 (「二」「工」) の列は、収まらない。枠が切って
///   いた棒は、枠の中の続き (足しても、この太さに収まる列) も、同じ棒に数える。
/// - 棒の長さ (枠の中の続きも足す) は、高さの 40% 以上、130% 以下 (「一」「ー」は 1 字ぶんの幅。
///   短い点や、長い罫は、当たらない)。
/// - 棒の上下の位置は、帯の中ほど (棒の上端と下端の中央が、帯の上下 1/4 ずつを除いた範囲にある)。
///   下線や、上の罫は当たらない。
/// - 棒の外側は、字間の上限より 2 画素広い幅の間、帯の中にインクが無い (ページの縁で終わっても
///   よい)。棒の先に字が続く行 (検出が行の途中で枠を切った) は、延ばさない。
/// - 延ばした枠が新しく囲む範囲 (棒と、棒の外側に足す余白と、棒と枠の間。高さは枠の高さ) が、
///   ほかの行の枠 (`taken` が真を返す矩形) に重ならない。枠が切っていた棒は、枠の中の続き (棒の
///   太さの範囲) も、ほかの行の枠に重ならない。
///
/// 延ばした枠の端は、棒の外側に、枠の上下の余白と同じだけ (1 画素以上で、上の静かな幅より小さく。
/// ページの縁までで切り詰める) 足した所。行のインクの高さが [`MIN_HEIGHT`] に満たない行と、枠の
/// 中の明暗が 1 つの明るさだけの枠は、`None`。
pub(super) fn find(gray: &Plane, frame: Rect, taken: impl Fn(Rect) -> bool) -> Option<Stretch> {
    let page = gray.bounds();
    let frame = frame.intersection(&page)?;
    // 窓は、枠の左右に、字間 (高さの 30%) と棒 (130% まで) と静かな幅 (30% と 2 画素) が入る
    // 長さを足す。行のインクの高さは、枠の高さ以下
    let reach = frame.height.saturating_mul(2).saturating_add(2);
    let left = frame.x.saturating_sub(reach);
    let right = (frame.right() + u64::from(reach)).min(page.right()) as u32;
    let window = Rect::new(left, frame.y, right - left, frame.height);
    let local = Local::new(gray, frame, window)?;
    let ink = &local.ink;
    let own = ink_bounds(ink, local.local(frame));
    let height = own.height as usize;
    if height < MIN_HEIGHT {
        return None;
    }
    let rows = own.y as usize..own.bottom() as usize;
    // 高さは `MIN_HEIGHT` 以上なので、字間は 2 画素以上、太さは 2 画素以上、長さは 4 画素以上
    let gap = height * 3 / 10;
    let quiet = gap + 2;
    // 枠の上下の余白と同じだけ、棒の外に足す (静かな幅の中に収める)
    let margin = ((frame.height as usize - height) / 2).clamp(1, quiet - 1);
    let limits = Limits {
        gap,
        quiet,
        thickness: height / 4,
        length: (height * 2).div_ceil(5)..=height + height * 3 / 10,
        band: rows.clone(),
    };
    let column = |x: usize| extent(ink, x, &rows);
    let (first, last) = (own.x as usize, own.right() as usize - 1);
    // 枠の列の範囲 (窓の座標)。枠の外で見つかる棒は、この外にある
    let inner = (frame.x - left) as usize..(frame.x - left + frame.width) as usize;
    let to_page = |xs: Range<usize>, ys: Range<usize>| {
        Rect::new(
            left + xs.start as u32,
            frame.y + ys.start as u32,
            (xs.end - xs.start) as u32,
            (ys.end - ys.start) as u32,
        )
    };
    // 延ばした枠が新しく囲む列 `added` (枠の高さ) と、枠が切っていた棒の、枠の中の続きの列 `held`
    // (棒の太さ) が、ほかの行の枠に重ならないか
    let free = |bar: &Found, added: Range<usize>, held: Range<usize>| {
        let thickness = bar.rows.0..bar.rows.1 + 1;
        !taken(to_page(added, 0..frame.height as usize))
            && (held.is_empty() || !taken(to_page(held, thickness)))
    };
    // 左は、行のインクの左端から左へ。右は、右端から右へ。延ばした枠の端は、棒の外側に余白を
    // 足した列 (窓の端までで切り詰める。窓が棒の外側で終わるのは、ページの縁だけ)
    let leading = scan((0..first).rev(), first..=last, &column, &limits).and_then(|bar| {
        let start = bar.outer.saturating_sub(margin);
        free(&bar, start..inner.start, first..first + bar.inside).then_some((start, bar))
    });
    let trailing =
        scan(last + 1..ink.width, (first..=last).rev(), &column, &limits).and_then(|bar| {
            let end = (bar.outer + 1 + margin).min(ink.width);
            free(&bar, inner.end..end, last + 1 - bar.inside..last + 1).then_some((end, bar))
        });
    if leading.is_none() && trailing.is_none() {
        return None;
    }
    let mut stretched = frame;
    if let Some((start, _)) = &leading {
        let x = left + *start as u32;
        stretched.width += stretched.x - x;
        stretched.x = x;
    }
    if let Some((end, _)) = &trailing {
        stretched.width = left + *end as u32 - stretched.x;
    }
    let end = |(_, bar): &(usize, Found)| {
        if bar.inside > 0 {
            Bar::Cut
        } else {
            Bar::Outside
        }
    };
    Some(Stretch {
        frame: stretched,
        ends: Bars {
            leading: leading.as_ref().map(end),
            trailing: trailing.as_ref().map(end),
        },
    })
}

/// 横棒と数える大きさと位置の範囲 (画素。行のインクの高さから決める)。
struct Limits {
    /// 行のインクの端から棒までの間の上限。
    gap: usize,
    /// 棒の外側に、インクが無いことを確かめる幅。
    quiet: usize,
    /// 棒の太さの上限。
    thickness: usize,
    /// 棒の長さの範囲。
    length: std::ops::RangeInclusive<usize>,
    /// 行のインクの帯 (行の範囲)。棒の中心が、この上下 1/4 ずつを除いた範囲にあること。
    band: Range<usize>,
}

/// 列 `x` の、行の範囲 `rows` の中のインクの、上端と下端の行。インクが無ければ `None`。
fn extent(ink: &Plane, x: usize, rows: &Range<usize>) -> Option<(usize, usize)> {
    let mut inked = rows.clone().filter(|&y| ink.at(x, y) == 0);
    let top = inked.next()?;
    Some((top, inked.next_back().unwrap_or(top)))
}

/// 行のインクの端から外へ並ぶ列 `outward` を見て、横棒を探す。`inward` は、行のインクの端から内へ
/// 並ぶ列 (枠が棒を切っていたときに、棒の続きをたどる)。`column` は、列のインクの上端と下端。
fn scan(
    mut outward: impl Iterator<Item = usize>,
    inward: impl Iterator<Item = usize>,
    column: &impl Fn(usize) -> Option<(usize, usize)>,
    limits: &Limits,
) -> Option<Found> {
    // 棒までの間
    let mut blank = 0;
    let (start, mut rows) = loop {
        let x = outward.next()?;
        match column(x) {
            Some(extent) => break (x, extent),
            None => blank += 1,
        }
        if blank > limits.gap {
            return None;
        }
    };
    let thin = |rows: (usize, usize)| rows.1 - rows.0 < limits.thickness;
    if !thin(rows) {
        return None;
    }
    // 棒の列
    let (mut outer, mut length) = (start, 1);
    let mut ended = false;
    for x in outward.by_ref() {
        let Some((top, bottom)) = column(x) else {
            ended = true;
            break;
        };
        rows = (rows.0.min(top), rows.1.max(bottom));
        (outer, length) = (x, length + 1);
        if !thin(rows) || length > *limits.length.end() {
            return None;
        }
    }
    // 棒の外側の静かな幅 (窓が先に終わるのは、ページの縁だけ)
    if ended {
        let clear = outward.take(limits.quiet - 1).all(|x| column(x).is_none());
        if !clear {
            return None;
        }
    }
    // 枠が棒を切っていたら、枠の中の続き (足しても、棒の太さに収まる列) も棒に数える
    let mut inside = 0;
    if blank == 0 {
        for x in inward {
            let Some((top, bottom)) = column(x) else {
                break;
            };
            let grown = (rows.0.min(top), rows.1.max(bottom));
            if !thin(grown) {
                break;
            }
            rows = grown;
            inside += 1;
            if length + inside > *limits.length.end() {
                return None;
            }
        }
    }
    // 棒の中心 (上端の行の上の縁と、下端の行の下の縁の中央) が、帯の上下 1/4 ずつを除いた範囲に
    // あるか。位置を 4 倍して比べる
    let height = limits.band.len();
    let center = 2 * (rows.0 + rows.1 + 1);
    let centered =
        4 * limits.band.start + height <= center && center + height <= 4 * limits.band.end;
    (limits.length.contains(&(length + inside)) && centered).then_some(Found {
        outer,
        inside,
        rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 幅 200・高さ 60 のページ。地は `ground`。
    fn page(ground: u8) -> Plane {
        Plane::from_vec(200, 60, vec![ground; 200 * 60])
    }

    fn fill(plane: &mut Plane, xs: Range<usize>, ys: Range<usize>, value: u8) {
        for y in ys {
            for x in xs.clone() {
                plane.data[y * plane.width + x] = value;
            }
        }
    }

    /// 高さ 14 の字 (塗りつぶした正方形) を 3 つ、x = 80 から 16 画素ごとに描く (字間は 2)。
    /// 行のインクは x = 80..126、y = 20..34。
    fn glyphs(plane: &mut Plane, ink: u8) {
        for k in 0..3 {
            fill(plane, 80 + 16 * k..94 + 16 * k, 20..34, ink);
        }
    }

    /// 字の検出の枠 (字のまわりに 3 画素の余白)。
    const FRAME: Rect = Rect {
        x: 77,
        y: 17,
        width: 52,
        height: 20,
    };

    fn stretch(plane: &Plane) -> Option<Stretch> {
        find(plane, FRAME, |_| false)
    }

    /// 延ばした側 (先頭、行末)。
    fn ends(leading: Option<Bar>, trailing: Option<Bar>) -> Bars {
        Bars { leading, trailing }
    }

    #[test]
    fn a_bar_before_or_after_the_line_is_taken_into_the_frame() {
        for (ground, ink) in [(230, 30), (30, 230)] {
            // 行の先頭の、長さ 13・太さ 2 の横棒 (字から 3 画素。帯の中ほど)
            let mut leading = page(ground);
            glyphs(&mut leading, ink);
            fill(&mut leading, 64..77, 26..28, ink);
            let found = stretch(&leading).unwrap();
            assert_eq!(found.ends, ends(Some(Bar::Outside), None));
            // 棒の左に、枠の上下の余白と同じ 3 画素を足す。右と上下は変わらない
            assert_eq!(found.frame, Rect::new(61, 17, 68, 20));
            // 行末の横棒
            let mut trailing = page(ground);
            glyphs(&mut trailing, ink);
            fill(&mut trailing, 129..142, 26..28, ink);
            let found = stretch(&trailing).unwrap();
            assert_eq!(found.ends, ends(None, Some(Bar::Outside)));
            assert_eq!(found.frame, Rect::new(77, 17, 68, 20));
            // 両方
            fill(&mut trailing, 64..77, 26..28, ink);
            let found = stretch(&trailing).unwrap();
            assert_eq!(found.ends, ends(Some(Bar::Outside), Some(Bar::Outside)));
            assert_eq!(found.frame, Rect::new(61, 17, 84, 20));
        }
        // 棒の無い行は、延ばさない
        let mut plain = page(230);
        glyphs(&mut plain, 30);
        assert_eq!(stretch(&plain), None);
    }

    #[test]
    fn a_bar_cut_by_the_frame_is_followed_into_the_frame() {
        // 枠 (x = 77 から) が、x = 70..83 の棒を切っている。字は x = 86 から (字の左端を 6 画素削る)
        let mut plane = page(230);
        glyphs(&mut plane, 30);
        fill(&mut plane, 80..86, 20..34, 230);
        fill(&mut plane, 70..83, 26..28, 30);
        let found = stretch(&plane).unwrap();
        assert_eq!(found.ends, ends(Some(Bar::Cut), None));
        assert_eq!(found.frame, Rect::new(67, 17, 62, 20));
        // 棒の、枠の中の続きだけに重なる枠があれば、棒はその枠にも入っている
        let over = |other: Rect| find(&plane, FRAME, |r| r.intersection(&other).is_some());
        assert_eq!(over(Rect::new(79, 24, 4, 6)), None);
        assert!(over(Rect::new(90, 40, 10, 10)).is_some());
        // 続きの上の、延ばす前の枠の余白だけに重なる枠 (隣の行の枠の余白) は、棒に重ならない
        assert!(over(Rect::new(79, 3, 20, 16)).is_some());
        // 行末の、枠の外の棒と合わせて延ばしても、切っていたのは先頭の側だけ
        fill(&mut plane, 129..142, 26..28, 30);
        let found = stretch(&plane).unwrap();
        assert_eq!(found.ends, ends(Some(Bar::Cut), Some(Bar::Outside)));
        assert!(found.ends.cut());
        assert_eq!(found.frame, Rect::new(67, 17, 78, 20));
    }

    #[test]
    fn a_bar_cut_at_the_end_of_the_line_is_followed_into_the_frame() {
        // 枠 (x = 129 まで) が、行末の x = 123..136 の棒を切っている。字は x = 120 まで (字の右端を
        // 6 画素削る)
        let mut plane = page(230);
        glyphs(&mut plane, 30);
        fill(&mut plane, 120..126, 20..34, 230);
        fill(&mut plane, 123..136, 26..28, 30);
        let found = stretch(&plane).unwrap();
        assert_eq!(found.ends, ends(None, Some(Bar::Cut)));
        assert_eq!(found.frame, Rect::new(77, 17, 62, 20));
        let over = |other: Rect| find(&plane, FRAME, |r| r.intersection(&other).is_some());
        // 枠の中の続き (x = 123..129) だけに重なる枠と、新しく囲む範囲 (x = 129..139) に重なる枠
        assert_eq!(over(Rect::new(123, 24, 4, 6)), None);
        assert_eq!(over(Rect::new(130, 17, 5, 3)), None);
        // 続きの上の、延ばす前の枠の余白だけに重なる枠は、棒に重ならない
        assert!(over(Rect::new(110, 3, 17, 16)).is_some());
    }

    #[test]
    fn a_thicker_stroke_inside_the_frame_is_not_part_of_the_bar() {
        // 枠の外の画 (太さ 2) が、枠の中で太さ 4 の画に続く。太さの上限は 3 なので、枠の中の画は
        // 棒に数えない
        let draw = |outside: Range<usize>| {
            let mut plane = page(230);
            glyphs(&mut plane, 30);
            fill(&mut plane, 80..86, 20..34, 230);
            fill(&mut plane, outside, 26..28, 30);
            fill(&mut plane, 77..83, 25..29, 30);
            stretch(&plane)
        };
        // 枠の外だけで棒の長さ (6 画素以上) があれば、枠の外の棒
        assert_eq!(draw(70..77).unwrap().ends, ends(Some(Bar::Outside), None));
        // 枠の外が短ければ、枠の中の画を足さないので、棒にならない
        assert_eq!(draw(73..77), None);
    }

    #[test]
    fn marks_that_are_not_a_bar_of_the_line_are_left_out() {
        let with = |draw: &dyn Fn(&mut Plane)| {
            let mut plane = page(230);
            glyphs(&mut plane, 30);
            draw(&mut plane);
            stretch(&plane)
        };
        // 字から離れた棒 (間が 5 画素。上限は 4)
        assert_eq!(with(&|p| fill(p, 62..75, 26..28, 30)), None);
        // 太い画 (太さ 5。上限は 3)
        assert_eq!(with(&|p| fill(p, 64..77, 24..29, 30)), None);
        // 短い点 (長さ 5。下限は、高さ 14 の 40% を切り上げた 6) と、長い罫 (長さ 19。上限は 18)
        assert_eq!(with(&|p| fill(p, 72..77, 26..28, 30)), None);
        assert!(with(&|p| fill(p, 71..77, 26..28, 30)).is_some());
        assert_eq!(with(&|p| fill(p, 58..77, 26..28, 30)), None);
        assert!(with(&|p| fill(p, 59..77, 26..28, 30)).is_some());
        // 下線の高さの棒と、上の罫の高さの棒
        assert_eq!(with(&|p| fill(p, 64..77, 32..34, 30)), None);
        assert_eq!(with(&|p| fill(p, 64..77, 20..22, 30)), None);
        // 棒の中心が、帯 (y = 20..34) の上下 1/4 ずつ (3.5 画素) を除いた範囲 (23.5 から 30.5) の
        // すぐ外と、すぐ内
        assert_eq!(with(&|p| fill(p, 64..77, 22..24, 30)), None);
        assert_eq!(with(&|p| fill(p, 64..77, 30..32, 30)), None);
        assert!(with(&|p| fill(p, 64..77, 23..25, 30)).is_some());
        assert!(with(&|p| fill(p, 64..77, 29..31, 30)).is_some());
        // 上下に 2 本ある画 (「二」の形)
        assert_eq!(
            with(&|p| {
                fill(p, 64..77, 22..24, 30);
                fill(p, 64..77, 30..32, 30);
            }),
            None
        );
        // 棒の先に、すぐ字が続く (行の途中で枠が切れた)
        assert_eq!(
            with(&|p| {
                fill(p, 64..77, 26..28, 30);
                fill(p, 48..62, 20..34, 30);
            }),
            None
        );
        // 棒の先の字が、静かな幅 (6 画素) より離れていれば、棒までを行にする
        let found = with(&|p| {
            fill(p, 64..77, 26..28, 30);
            fill(p, 38..57, 20..34, 30);
        });
        assert!(found.is_some_and(|s| s.ends.leading.is_some()));
    }

    #[test]
    fn a_bar_inside_another_frame_or_beside_tiny_text_is_left_out() {
        let mut plane = page(230);
        glyphs(&mut plane, 30);
        fill(&mut plane, 64..77, 26..28, 30);
        // 延ばした枠が新しく囲む範囲 (x = 61..77、枠の高さ) が、ほかの行の枠に重なる。棒の上だけに
        // 重なる枠でも、延ばさない
        for other in [Rect::new(50, 15, 20, 24), Rect::new(60, 17, 10, 3)] {
            assert_eq!(
                find(&plane, FRAME, |r| r.intersection(&other).is_some()),
                None
            );
        }
        assert!(
            find(&plane, FRAME, |r| r
                .intersection(&Rect::new(0, 0, 50, 60))
                .is_some())
            .is_some()
        );
        // 両端に棒がある行で、先頭の棒だけがほかの枠に重なれば、行末の側だけを延ばす
        fill(&mut plane, 129..142, 26..28, 30);
        let left = Rect::new(50, 15, 20, 24);
        let found = find(&plane, FRAME, |r| r.intersection(&left).is_some()).unwrap();
        assert_eq!(found.ends, ends(None, Some(Bar::Outside)));
        assert_eq!(found.frame, Rect::new(77, 17, 68, 20));
        // 棒 (x = 63..76) と枠 (x = 77 から) の間の列 (x = 76) も、新しく囲む範囲。枠の中の列
        // だけに重なる枠は、重ならない
        let mut apart = page(230);
        glyphs(&mut apart, 30);
        fill(&mut apart, 63..76, 26..28, 30);
        let over = |other: Rect| find(&apart, FRAME, |r| r.intersection(&other).is_some());
        assert_eq!(over(Rect::new(76, 0, 1, 60)), None);
        assert_eq!(
            over(Rect::new(77, 0, 2, 60)).map(|s| s.frame),
            Some(Rect::new(60, 17, 69, 20))
        );
        // インクの高さが 8 に満たない行
        let mut tiny = page(230);
        fill(&mut tiny, 80..120, 24..30, 30);
        fill(&mut tiny, 70..78, 26..28, 30);
        assert_eq!(find(&tiny, Rect::new(78, 22, 44, 10), |_| false), None);
        // 1 つの明るさだけの枠
        assert_eq!(find(&page(230), FRAME, |_| false), None);
    }

    #[test]
    fn the_window_reaches_the_last_quiet_column_of_the_longest_bar() {
        // 行のインク (十字の字が 3 つ) が枠の高さ (10) いっぱいで、左端が枠の左端にある行。字間 3、
        // 棒 13、静かな幅 5 の最後の列は、枠の左端から 21 列めにある
        let draw = |beyond: Range<usize>| {
            let mut plane = page(230);
            for k in 0..3 {
                fill(&mut plane, 104 + 12 * k..106 + 12 * k, 20..30, 30);
                fill(&mut plane, 100 + 12 * k..110 + 12 * k, 24..26, 30);
            }
            fill(&mut plane, 84..97, 24..26, 30);
            fill(&mut plane, beyond, 20..30, 30);
            find(&plane, Rect::new(100, 20, 34, 10), |_| false)
        };
        // 棒の先の 5 列めにインクがあれば、棒の先に字が続く行
        assert_eq!(draw(70..80), None);
        // 6 列めからなら、棒までを行にする
        let found = draw(69..79).unwrap();
        assert_eq!(found.ends, ends(Some(Bar::Outside), None));
        assert_eq!(found.frame, Rect::new(83, 20, 51, 10));
    }

    #[test]
    fn a_bar_at_the_edge_of_the_page_ends_the_search() {
        // 棒がページの左の縁まである (静かな幅を確かめる列が無い)
        let mut plane = page(230);
        for k in 0..3 {
            fill(&mut plane, 16 + 16 * k..30 + 16 * k, 20..34, 30);
        }
        fill(&mut plane, 0..13, 26..28, 30);
        let found = find(&plane, Rect::new(13, 17, 52, 20), |_| false).unwrap();
        assert_eq!(found.ends, ends(Some(Bar::Outside), None));
        assert_eq!(found.frame, Rect::new(0, 17, 65, 20));
    }
}
