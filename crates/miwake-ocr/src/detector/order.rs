//! 長い行と近傍の配置で短い枠の向きを決め、縦の段落は右から並べる。
use crate::Direction;
use miwake_core::Rect;

fn gap(a: Rect, b: Rect) -> (u64, u64) {
    (
        u64::from(a.x.max(b.x)).saturating_sub(a.right().min(b.right())),
        u64::from(a.y.max(b.y)).saturating_sub(a.bottom().min(b.bottom())),
    )
}

/// 枠の形から決まる向き。長い辺が短い辺の 1.5 倍以上なら、その向き。ほかは `None`。
pub(super) fn anchor(r: Rect) -> Option<Direction> {
    if u64::from(r.height) * 2 >= u64::from(r.width) * 3 {
        Some(Direction::Vertical)
    } else if u64::from(r.width) * 2 >= u64::from(r.height) * 3 {
        Some(Direction::Horizontal)
    } else {
        None
    }
}

pub(super) fn directions(rects: &[Rect]) -> Vec<Direction> {
    let anchors: Vec<_> = rects.iter().map(|&r| anchor(r)).collect();
    rects
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            anchors[i].unwrap_or_else(|| {
                rects
                    .iter()
                    .zip(&anchors)
                    .filter_map(|(&other, &anchor)| {
                        let direction = anchor?;
                        let (x, y) = gap(r, other);
                        let distance = x * x + y * y;
                        let limit =
                            3 * u64::from(r.width.min(r.height).max(other.width.min(other.height)));
                        (distance <= limit * limit).then_some((distance, direction))
                    })
                    .min_by_key(|&(distance, _)| distance)
                    .map_or(Direction::Horizontal, |(_, dir)| dir)
            })
        })
        .collect()
}

fn adjacent(a: Rect, b: Rect) -> bool {
    let (x, y) = gap(a, b);
    let size = u64::from(a.width.max(b.width));
    (y == 0 && x <= 3 * size) || (x == 0 && y <= 2 * size)
}

fn bands(mut indices: &mut [usize], rects: &[Rect], vertical: bool) {
    let axes = |i: usize| {
        let r = rects[i];
        if vertical {
            (u64::from(u32::MAX) - r.center_pixel().0, r.width, r.y)
        } else {
            (r.center_pixel().1, r.height, r.x)
        }
    };
    indices.sort_by_key(|&i| axes(i).0);
    while let [first, ..] = indices {
        let (center, thickness, _) = axes(*first);
        let n = indices
            .iter()
            .take_while(|&&i| {
                let (v, s, _) = axes(i);
                (v - center) * 2 <= u64::from(s.min(thickness))
            })
            .count();
        indices[..n].sort_by_key(|&i| axes(i).2);
        indices = &mut indices[n..];
    }
}

pub(super) fn reading_order(
    rects: &[Rect],
    dirs: &[Direction],
    owners: &[Option<usize>],
) -> Vec<usize> {
    let mut taken: Vec<_> = owners.iter().map(Option::is_some).collect();
    let mut blocks = Vec::new();
    let mut bounds = Vec::new();
    for i in 0..rects.len() {
        if taken[i] {
            continue;
        }
        taken[i] = true;
        let mut members = vec![i];
        let mut area = rects[i];
        if dirs[i] == Direction::Vertical {
            let mut cursor = 0;
            while cursor < members.len() {
                let from = rects[members[cursor]];
                for (j, &r) in rects.iter().enumerate() {
                    if !taken[j] && dirs[j] == Direction::Vertical && adjacent(from, r) {
                        taken[j] = true;
                        members.push(j);
                        let (x, y) = (area.x.min(r.x), area.y.min(r.y));
                        area = Rect::new(
                            x,
                            y,
                            (area.right().max(r.right()) - u64::from(x)) as u32,
                            (area.bottom().max(r.bottom()) - u64::from(y)) as u32,
                        );
                    }
                }
                cursor += 1;
            }
            bands(&mut members, rects, true);
        }
        bounds.push(area);
        blocks.push(members);
    }
    // 段落は先頭行の高さで順序を決める。段落の中心を使うと横の下段より後になる。
    for (r, group) in bounds.iter_mut().zip(&blocks) {
        if dirs[group[0]] == Direction::Vertical {
            r.height = r.height.min(rects[group[0]].width);
        }
    }
    let mut indices: Vec<_> = (0..blocks.len()).collect();
    bands(&mut indices, &bounds, false);
    indices
        .into_iter()
        .flat_map(|i| std::mem::take(&mut blocks[i]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mixed_page_with_short_column_fragments() {
        let r = [
            Rect::new(12, 8, 80, 14),
            Rect::new(80, 49, 14, 70),
            Rect::new(51, 48, 14, 72),
            Rect::new(80, 124, 14, 14),
            Rect::new(190, 162, 80, 18),
            Rect::new(22, 160, 60, 18),
        ];
        let d = directions(&r);
        assert_eq!(d[3], Direction::Vertical);
        assert_eq!(reading_order(&r, &d, &[None; 6]), [0, 1, 3, 2, 5, 4]);
        // 向きが形で決まるのは、長い辺が短い辺の 1.5 倍以上の枠
        assert_eq!(anchor(Rect::new(0, 0, 20, 30)), Some(Direction::Vertical));
        assert_eq!(anchor(Rect::new(0, 0, 30, 20)), Some(Direction::Horizontal));
        assert_eq!(anchor(Rect::new(0, 0, 20, 29)), None);
        assert_eq!(anchor(r[3]), None);
    }
}
