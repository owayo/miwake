//! 本文の上または右にある独立したルビの行を、インク範囲の重なりで対応付ける。

use crate::plane::Plane;
use crate::profile::runs;
use crate::result::Direction;
use miwake_core::Rect;

/// 射影による行や列にはページ端まで余白がある。親子の照合だけに使うインクの範囲。
pub(crate) fn ink_bounds(plane: &Plane, rect: Rect) -> Rect {
    let Some(rect) = rect.intersection(&plane.bounds()) else {
        return Rect::default();
    };
    let (mut left, mut top) = (u32::MAX, u32::MAX);
    let (mut right, mut bottom) = (0, 0);
    for y in rect.y..rect.y + rect.height {
        let row = &plane.row(y as usize)[rect.x as usize..rect.right() as usize];
        if let Some(first) = row.iter().position(|&v| v == 0) {
            let last = row.iter().rposition(|&v| v == 0).unwrap();
            left = left.min(rect.x + first as u32);
            right = right.max(rect.x + last as u32 + 1);
            top = top.min(y);
            bottom = y + 1;
        }
    }
    if top == u32::MAX {
        Rect::default()
    } else {
        Rect::new(left, top, right - left, bottom - top)
    }
}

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
    let Some(area) = rect.intersection(&plane.bounds()) else {
        return Rect::default();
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
        return Rect::default();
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
    span(low, high)
}

fn can_attach(child: Rect, parent: Rect, direction: Direction) -> bool {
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
    let (size, body_size) = (u64::from(size), u64::from(body_size));
    if size < 3
        || size * 5 < body_size
        || size * 5 > body_size * 3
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
    let owners: Vec<_> = bounds
        .iter()
        .enumerate()
        .map(|(i, &child)| {
            let mut matches = bounds.iter().enumerate().filter(|&(j, &parent)| {
                i != j && direction(i) == direction(j) && can_attach(child, parent, direction(i))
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
}
