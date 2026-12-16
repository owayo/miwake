//! 矩形の共通の部品。

use miwake_core::Rect;

/// 2 つの矩形を囲む最小の矩形。画像の中の、空でない矩形に使う。
pub(crate) fn union(a: Rect, b: Rect) -> Rect {
    let x = a.x.min(b.x);
    let y = a.y.min(b.y);
    let right = (a.x + a.width).max(b.x + b.width);
    let bottom = (a.y + a.height).max(b.y + b.height);
    Rect::new(x, y, right - x, bottom - y)
}

/// 矩形 `area` の縁の画素 (1 つずつ)。
pub(crate) fn border(area: Rect) -> impl Iterator<Item = (usize, usize)> {
    let (xs, ys) = (
        area.x as usize..area.right() as usize,
        area.y as usize..area.bottom() as usize,
    );
    let on_edge = move |&(x, y): &(usize, usize)| {
        x == xs.start || x + 1 == xs.end || y == ys.start || y + 1 == ys.end
    };
    let (xs, ys) = (
        area.x as usize..area.right() as usize,
        area.y as usize..area.bottom() as usize,
    );
    ys.flat_map(move |y| xs.clone().map(move |x| (x, y)))
        .filter(on_edge)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_union_encloses_both_rectangles() {
        let (a, b) = (Rect::new(10, 5, 30, 5), Rect::new(0, 15, 20, 20));
        assert_eq!(union(a, b), Rect::new(0, 5, 40, 30));
        assert_eq!(union(b, a), union(a, b));
        assert_eq!(union(a, a), a);
        // 含まれる矩形は足しても変わらない
        assert_eq!(union(a, Rect::new(12, 6, 3, 2)), a);
    }
}
