//! 本文の上または右にある独立したルビの行を、インク範囲の重なりで対応付ける。

use crate::plane::Plane;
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
