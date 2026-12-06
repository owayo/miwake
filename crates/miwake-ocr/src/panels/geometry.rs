//! ラベルの矩形の規則。

use miwake_core::Rect;

/// 帯の中の矩形 `local` を、ページの座標に移す (帯 `band` の左上の分だけ平行移動する)。
pub(super) fn page_rect(band: Rect, local: Rect) -> Rect {
    Rect::new(
        band.x + local.x,
        band.y + local.y,
        local.width,
        local.height,
    )
}

/// 2 つの矩形の重なりが、小さい方の面積の半分以上か。
pub(super) fn overlaps_half_of_smaller(a: &Rect, b: &Rect) -> bool {
    a.intersection(b)
        .is_some_and(|i| i.area() * 2 >= a.area().min(b.area()))
}

/// ラベルにする大きさか。高さ 5 以上、幅 3 以上で、幅が高さの 1/3 以上。
pub(super) fn is_label_sized(width: usize, height: usize) -> bool {
    height >= 5 && width >= 3 && width >= height / 3
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_local_rectangle_moves_by_the_origin_of_the_band() {
        assert_eq!(
            page_rect(Rect::new(12, 9, 160, 48), Rect::new(20, 14, 33, 20)),
            Rect::new(32, 23, 33, 20)
        );
        assert_eq!(
            page_rect(Rect::new(0, 0, 8, 8), Rect::new(1, 2, 3, 4)),
            Rect::new(1, 2, 3, 4)
        );
    }

    #[test]
    fn half_of_the_smaller_rectangle_counts_as_an_overlap() {
        let a = Rect::new(10, 10, 28, 10);
        // 幅 28 のうち 14 列が重なる
        assert!(overlaps_half_of_smaller(&a, &Rect::new(24, 10, 28, 10)));
        assert!(!overlaps_half_of_smaller(&a, &Rect::new(25, 10, 28, 10)));
        // 小さい方 (4 × 4 = 16) の 8 画素
        let small = Rect::new(34, 18, 4, 4);
        assert!(overlaps_half_of_smaller(&a, &small));
        assert!(overlaps_half_of_smaller(&small, &a));
        assert!(!overlaps_half_of_smaller(&a, &Rect::new(35, 18, 4, 4)));
        // 接するだけなら重ならない
        assert!(!overlaps_half_of_smaller(&a, &Rect::new(38, 10, 5, 10)));
    }

    #[test]
    fn labels_have_a_minimum_height_width_and_aspect() {
        assert!(is_label_sized(3, 5));
        assert!(!is_label_sized(3, 4));
        assert!(!is_label_sized(2, 5));
        // 幅は高さの 1/3 (切り捨て) 以上
        assert!(is_label_sized(3, 11));
        assert!(!is_label_sized(3, 12));
        assert!(is_label_sized(4, 12));
    }
}
