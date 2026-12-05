//! 3 × 3 の最小・最大のフィルタ。暗い文字の画を太らせる (最小) か、細らせる (最大)。
//!
//! 窓は画像の端で切り詰める。最小と最大は順序によらないので、横と縦に分けて計算する。

use crate::plane::Plane;

/// 3 × 3 の最小 (暗い画が太る)。
pub(crate) fn thicken(src: &Plane) -> Plane {
    filter_3x3(src, u8::min)
}

/// 3 × 3 の最大 (暗い画が細る)。
pub(crate) fn thin(src: &Plane) -> Plane {
    filter_3x3(src, u8::max)
}

fn filter_3x3(src: &Plane, pick: fn(u8, u8) -> u8) -> Plane {
    let (w, h) = (src.width, src.height);
    // 横の 3 画素
    let mut across = vec![0u8; w * h];
    for y in 0..h {
        let row = src.row(y);
        let out = &mut across[y * w..(y + 1) * w];
        for x in 0..w {
            let mut v = row[x];
            if x > 0 {
                v = pick(v, row[x - 1]);
            }
            if x + 1 < w {
                v = pick(v, row[x + 1]);
            }
            out[x] = v;
        }
    }
    // 縦の 3 画素
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            let mut v = across[y * w + x];
            v = pick(v, across[y0 * w + x]);
            v = pick(v, across[y1 * w + x]);
            out[y * w + x] = v;
        }
    }
    Plane::from_vec(w, h, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 窓をそのまま走査する基準の実装。
    fn reference(src: &Plane, pick: fn(u8, u8) -> u8, init: u8) -> Plane {
        let (w, h) = (src.width, src.height);
        let mut out = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut acc = init;
                for yy in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                    for xx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                        acc = pick(acc, src.at(xx, yy));
                    }
                }
                out[y * w + x] = acc;
            }
        }
        Plane::from_vec(w, h, out)
    }

    #[test]
    fn matches_the_direct_window_on_every_size() {
        for (w, h) in [(1, 1), (1, 5), (5, 1), (2, 2), (7, 4), (13, 9)] {
            let src = Plane::from_vec(
                w,
                h,
                (0..w * h)
                    .map(|i| ((i as u32).wrapping_mul(2_654_435_761) >> 24) as u8)
                    .collect(),
            );
            assert_eq!(thicken(&src), reference(&src, u8::min, u8::MAX));
            assert_eq!(thin(&src), reference(&src, u8::max, u8::MIN));
        }
    }

    #[test]
    fn a_dark_pixel_spreads_or_disappears() {
        let mut src = Plane::from_vec(3, 3, vec![255; 9]);
        src.data[4] = 0;
        assert!(thicken(&src).data.iter().all(|&v| v == 0));
        assert!(thin(&src).data.iter().all(|&v| v == 255));
    }
}
