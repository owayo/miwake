/// 矩形。左上が原点、x は右、y は下。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl Rect {
    /// 矩形を作る。
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Rect {
        Rect {
            x,
            y,
            width,
            height,
        }
    }

    /// 右端 (含まない) の x。
    pub const fn right(&self) -> u64 {
        self.x as u64 + self.width as u64
    }

    /// 下端 (含まない) の y。
    pub const fn bottom(&self) -> u64 {
        self.y as u64 + self.height as u64
    }

    /// 面積。
    pub const fn area(&self) -> u64 {
        self.width as u64 * self.height as u64
    }

    /// 空かどうか。
    pub const fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// 中心の座標。
    pub fn center(&self) -> (f64, f64) {
        (
            self.x as f64 + self.width as f64 / 2.0,
            self.y as f64 + self.height as f64 / 2.0,
        )
    }

    /// 中心を各軸で切り捨てた整数座標。偶数幅では中央の右側、偶数高さでは下側の画素。
    pub const fn center_pixel(&self) -> (u64, u64) {
        (
            self.x as u64 + (self.width / 2) as u64,
            self.y as u64 + (self.height / 2) as u64,
        )
    }

    /// `other` がこの矩形に収まるかどうか。
    pub const fn contains(&self, other: &Rect) -> bool {
        other.x >= self.x
            && other.y >= self.y
            && other.right() <= self.right()
            && other.bottom() <= self.bottom()
    }

    /// 重なりの矩形。重ならなければ `None`。
    pub fn intersection(&self, other: &Rect) -> Option<Rect> {
        let x0 = self.x.max(other.x);
        let y0 = self.y.max(other.y);
        let x1 = self.right().min(other.right());
        let y1 = self.bottom().min(other.bottom());
        if (x0 as u64) < x1 && (y0 as u64) < y1 {
            Some(Rect::new(
                x0,
                y0,
                (x1 - x0 as u64) as u32,
                (y1 - y0 as u64) as u32,
            ))
        } else {
            None
        }
    }

    /// 重なりの面積と、和集合の面積。
    /// 和集合の面積は `u64` の上限を超えることがある。
    pub fn overlap_areas(&self, other: &Rect) -> (u64, u128) {
        let inter = self.intersection(other).map_or(0, |r| r.area());
        let union = u128::from(self.area()) + u128::from(other.area()) - u128::from(inter);
        (inter, union)
    }

    /// IoU (重なりの面積 / 和集合の面積)。
    pub fn iou(&self, other: &Rect) -> f64 {
        let (inter, union) = self.overlap_areas(other);
        if union == 0 {
            0.0
        } else {
            inter as f64 / union as f64
        }
    }
}

impl std::fmt::Display for Rect {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}x{}+{}+{}", self.width, self.height, self.x, self.y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn center_pixel_uses_image_coordinates_without_overflow() {
        let rect = Rect::new(u32::MAX, 7, 4, 3);
        assert_eq!(rect.center_pixel(), (u64::from(u32::MAX) + 2, 8));
        assert_eq!(Rect::new(6, 9, 1, 1).center_pixel(), (6, 9));
    }

    #[test]
    fn iou() {
        let a = Rect::new(0, 0, 10, 10);
        let b = Rect::new(5, 0, 10, 10);
        assert_eq!(a.overlap_areas(&b), (50, 150));
        assert!((a.iou(&b) - 1.0 / 3.0).abs() < 1e-15);
        assert_eq!(a.intersection(&Rect::new(10, 0, 5, 5)), None);
        assert_eq!(a.iou(&a), 1.0);
    }

    #[test]
    fn overlap_areas_at_maximum_size() {
        let side = u32::MAX;
        let a = Rect::new(0, 0, side, side);
        // 同じ位置なら面積の和だけが、幅の 1/4 以上ずらすと和集合の面積も u64 を超える。
        for offset in [0, side / 4, side] {
            let b = Rect::new(offset, 0, side, side);
            let inter = u64::from(side - offset) * u64::from(side);
            let union = (u128::from(side) + u128::from(offset)) * u128::from(side);
            assert_eq!(a.overlap_areas(&b), (inter, union));

            let expected = f64::from(side - offset) / (f64::from(side) + f64::from(offset));
            assert!((a.iou(&b) - expected).abs() < 1e-15);
        }
    }

    #[test]
    fn empty_rectangles_have_zero_iou() {
        let empty = Rect::default();
        assert_eq!(empty.overlap_areas(&empty), (0, 0));
        assert_eq!(empty.iou(&empty), 0.0);
        assert_eq!(empty.iou(&Rect::new(0, 0, 10, 10)), 0.0);
    }
}
