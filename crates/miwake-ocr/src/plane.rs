//! 1 チャネルの `u8` の画像 (行を詰めた並び)。前処理とレイアウトの中で使う。

use std::ops::Range;

use miwake_core::{Image, Layout, PixelFormat, Rect, Result, SampleType};

/// 1 チャネルの `u8` の画像。添字は `y * width + x`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Plane {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl Plane {
    /// 値から作る。`data` の長さは `width * height`。
    pub fn from_vec(width: usize, height: usize, data: Vec<u8>) -> Plane {
        debug_assert_eq!(data.len(), width * height);
        Plane {
            width,
            height,
            data,
        }
    }

    /// `(x, y)` の値。
    #[inline]
    pub fn at(&self, x: usize, y: usize) -> u8 {
        self.data[y * self.width + x]
    }

    /// `y` 行目。
    #[inline]
    pub fn row(&self, y: usize) -> &[u8] {
        &self.data[y * self.width..(y + 1) * self.width]
    }

    /// 画像全体の矩形 (左上が原点)。
    pub fn bounds(&self) -> Rect {
        Rect::new(0, 0, self.width as u32, self.height as u32)
    }

    /// 列 `xs`・行 `ys` の範囲の、値ごとの画素の数。
    pub fn histogram(&self, xs: Range<usize>, ys: Range<usize>) -> [usize; 256] {
        let mut histogram = [0usize; 256];
        for y in ys {
            for &v in &self.row(y)[xs.clone()] {
                histogram[v as usize] += 1;
            }
        }
        histogram
    }

    /// 画素ごとに `f` を当てた画像。
    pub fn map(&self, f: impl Fn(u8) -> u8) -> Plane {
        Plane::from_vec(
            self.width,
            self.height,
            self.data.iter().map(|&v| f(v)).collect(),
        )
    }

    /// `u8` のグレーの [`Image`] にする (画素は複製する)。
    pub fn to_image(&self) -> Result<Image> {
        Image::from_packed(
            self.width as u32,
            self.height as u32,
            PixelFormat::new(SampleType::U8, Layout::Gray),
            &self.data,
        )
    }
}

/// 値ごとの画素の数 `histogram` で、小さい方から `rank` 番目 (1 始まり) の画素の値。数を値の小さい
/// 方から足して、初めて `rank` 以上になる値。画素が `rank` 個に満たなければ `None`。
pub(crate) fn value_at_rank(histogram: &[usize; 256], rank: usize) -> Option<u8> {
    let mut count = 0;
    histogram
        .iter()
        .position(|&n| {
            count += n;
            count >= rank
        })
        .map(|value| value as u8)
}

/// 面 `plane` の矩形 `rect` の中で、インク (値が 0 の画素) を囲む最小の矩形。`rect` のうち面の
/// 中にある部分だけを見る。インクが無ければ空の矩形 (`Rect::default()`)。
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::plane;

    #[test]
    fn the_histogram_counts_only_the_given_columns_and_rows() {
        let p = plane(6, 4, |x, y| (x + 10 * y) as u8);
        assert_eq!(p.bounds(), Rect::new(0, 0, 6, 4));
        let histogram = p.histogram(1..3, 2..4);
        for (value, &count) in histogram.iter().enumerate() {
            assert_eq!(count, usize::from([21, 22, 31, 32].contains(&value)));
        }
        // 範囲が空なら、どの値も 0
        assert_eq!(p.histogram(3..3, 0..4), [0; 256]);
        assert_eq!(p.histogram(0..6, 4..4), [0; 256]);
        let all = p.histogram(0..6, 0..4);
        assert_eq!(all.iter().sum::<usize>(), 24);
    }

    #[test]
    fn ranks_start_at_one_and_take_the_first_value_that_reaches_them() {
        let mut histogram = [0usize; 256];
        histogram[10] = 2;
        histogram[20] = 1;
        histogram[255] = 3;
        let values: Vec<_> = (1..=7)
            .map(|rank| value_at_rank(&histogram, rank))
            .collect();
        assert_eq!(
            values,
            [
                Some(10),
                Some(10),
                Some(20),
                Some(255),
                Some(255),
                Some(255),
                None
            ]
        );
        // 6 画素の下側の中央値は 3 番目、下側の四分位は 2 番目 (6 / 4 の切り上げ)
        assert_eq!(value_at_rank(&histogram, 6usize.div_ceil(2)), Some(20));
        assert_eq!(value_at_rank(&histogram, 6usize.div_ceil(4)), Some(10));
        assert_eq!(value_at_rank(&[0; 256], 1), None);
    }
}
