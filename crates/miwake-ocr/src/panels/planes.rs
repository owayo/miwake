//! 帯の画素を、検出器が使う面に分ける。

use miwake_core::{Image, Rect, Result, SampleType};
use miwake_ops::color::{depth, premultiply};

use crate::gray::gray_q8;
use crate::plane::Plane;

/// 色面の画素と見る彩度 (RGB の最大と最小の差) の下限。
const SATURATION_MIN: u8 = 48;

/// 帯の画素ごとの値。どの面も帯と同じ大きさ。
pub(super) struct BandPlanes {
    /// 彩度のある画素が 255、ほかは 0。
    pub(super) saturated: Plane,
    /// RGB の最小。明るい文字ほど大きい。
    pub(super) light: Plane,
    /// RGB の最大を 255 から引いた値。暗い文字ほど大きい。
    pub(super) dark: Plane,
    /// 輝度 (ページの二値化と同じ `gray_q8`)。色のついた印も、地との輝度の差で見える。
    pub(super) luma: Plane,
    /// 明るさを 32 刻みに丸めた段 (0〜8)。彩度のある画素は 255。
    pub(super) level: Vec<u8>,
    /// 段ごとの画素の数。彩度のある画素は数えない。
    pub(super) level_counts: [usize; 9],
}

impl BandPlanes {
    /// 画像 `image` の帯 `band` を切り出して 8 bit にし、面に分ける。アルファは、乗算済みでない
    /// 画像だけ乗算し、透明な分を白として足す。
    pub(super) fn new(image: &Image, band: Rect) -> Result<BandPlanes> {
        let view = depth(&image.crop(band)?, SampleType::U8)?;
        let view = if view.layout().has_alpha() && !view.format().premultiplied {
            premultiply(&view)?
        } else {
            view
        };
        let [r, g, b] = view.layout().rgb_indices().unwrap_or([0; 3]);
        let alpha = view.layout().alpha_index();
        let pixels = band.area() as usize;
        let mut saturated = Vec::with_capacity(pixels);
        let mut light = Vec::with_capacity(pixels);
        let mut dark = Vec::with_capacity(pixels);
        let mut luma_plane = Vec::with_capacity(pixels);
        let mut level = Vec::with_capacity(pixels);
        let mut level_counts = [0usize; 9];
        for row in view.rows() {
            for p in row.chunks_exact(view.channels()) {
                let lo = p[r].min(p[g]).min(p[b]);
                let hi = p[r].max(p[g]).max(p[b]);
                let white = alpha.map_or(0, |a| 255 - p[a]);
                let luma = gray_q8(p[r], p[g], p[b]).saturating_add(white);
                let is_saturated = hi - lo >= SATURATION_MIN;
                saturated.push(if is_saturated { 255 } else { 0 });
                light.push(lo.saturating_add(white));
                dark.push(255 - hi.saturating_add(white));
                luma_plane.push(luma);
                if is_saturated {
                    level.push(255);
                } else {
                    let step = ((u16::from(luma) + 16) / 32) as u8;
                    level.push(step);
                    level_counts[usize::from(step)] += 1;
                }
            }
        }
        let plane = |data| Plane::from_vec(band.width as usize, band.height as usize, data);
        Ok(BandPlanes {
            saturated: plane(saturated),
            light: plane(light),
            dark: plane(dark),
            luma: plane(luma_plane),
            level,
            level_counts,
        })
    }
}

/// 地の明るさ `bg` から白までの `1 / divisor` だけ白に寄せた明るさ。インクのしきい値に使う。
pub(super) fn toward_white(bg: u8, divisor: u8) -> u8 {
    bg + (255 - bg) / divisor
}

#[cfg(test)]
mod tests {
    use super::*;
    use miwake_core::Layout;

    #[test]
    fn saturated_pixels_have_no_level_and_are_not_counted() {
        // 左から、灰色 (明るさ 15, 16, 47, 48, 240)、彩度がちょうど 47 と 48 の色
        let colors: [[u8; 3]; 7] = [
            [15, 15, 15],
            [16, 16, 16],
            [47, 47, 47],
            [48, 48, 48],
            [240, 240, 240],
            [100, 147, 100],
            [100, 148, 100],
        ];
        // 帯の外 (上下の行と左右の列) は白
        let image = Image::from_fn_u8(9, 3, Layout::Rgb, |x, y, c| {
            match (y, x.checked_sub(1).and_then(|i| colors.get(i as usize))) {
                (1, Some(color)) => color[c],
                _ => 255,
            }
        })
        .unwrap();
        let planes = BandPlanes::new(&image, Rect::new(1, 1, 7, 1)).unwrap();
        assert_eq!((planes.light.width, planes.light.height), (7, 1));
        assert_eq!(planes.saturated.data, [0, 0, 0, 0, 0, 0, 255]);
        assert_eq!(planes.light.data, [15, 16, 47, 48, 240, 100, 100]);
        assert_eq!(planes.dark.data, [240, 239, 208, 207, 15, 108, 107]);
        assert_eq!(planes.luma.data, [15, 16, 47, 48, 240, 127, 128]);
        // 段は (明るさ + 16) / 32 の切り捨て
        assert_eq!(planes.level, [0, 1, 1, 2, 8, 4, 255]);
        assert_eq!(planes.level_counts, [1, 2, 1, 0, 1, 0, 0, 0, 1]);
    }

    #[test]
    fn the_ink_thresholds_divide_the_distance_to_white() {
        assert_eq!(toward_white(40, 2), 147);
        assert_eq!(toward_white(40, 3), 111);
        assert_eq!(toward_white(255, 2), 255);
        assert_eq!(toward_white(0, 3), 85);
        assert_eq!(toward_white(254, 3), 254);
    }
}
