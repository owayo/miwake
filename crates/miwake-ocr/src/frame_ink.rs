//! 枠ごとのインク。行の枠の中の明暗から、地と字を分け直す。
//!
//! ページ全体の二値の画像は、ページの地の側の極性でしか字をインクにしない (暗いページの中の
//! 明るい面にある暗い字は、面ごとインクになる)。ページと明暗が逆の面にある行は、ページの二値の
//! 画像のインクが行の枠を囲むこと ([`surrounded`]) を手がかりに見つけ、インクを、枠の中の
//! グレーから、枠ごとに決め直す ([`Local`])。学習した検出の枠 ([`crate::detector`]) と、縦書きの
//! 行の入力面 ([`crate::vertical_marks`]) が使う。

use std::ops::Range;

use miwake_core::Rect;

use crate::binarize::otsu_threshold;
use crate::geometry::border;
use crate::plane::Plane;

/// 二値の画像のインクが行を囲むか ([`surrounded`]) を確かめる、矩形の縁の帯の太さ (画素)。小さい
/// 字の外側の画 (12 px の「囲」「図」) は、字に詰めた矩形の四辺を 1 画素の線で通ることがある。
/// 行を囲む地は、画より太い帯になる。
const GROUND_BAND: usize = 2;

/// 検出の枠のまわりの窓の画素を、枠の中の明暗で分けた面。
pub(crate) struct Local {
    /// 窓 (ページの座標)。
    window: Rect,
    /// 窓の画素。0 がインク (地よりも、字の明るさに近い画素)、255 が地。
    pub(crate) ink: Plane,
    /// 窓の画素。0 が、地でない画素、255 が地。インクのほかに、インクの縁のにじみ、インクより薄い字、
    /// 地をはさんで明暗が逆の字も 0 になる。
    pub(crate) marked: Plane,
}

impl Local {
    /// 枠 `frame` の画素を Otsu のしきい値で 2 つに分け、枠の縁に多い側を地、もう一方を字として、
    /// 窓 `window` の画素を分ける。枠と窓は、ページの中にあること (窓は、枠の外へ広がっても、枠の
    /// 一部だけでもよい)。枠の画素が 1 つの明るさだけなら `None`。
    ///
    /// インクは、分けた 2 つの側の平均 (地と字の明るさ) のうち、字の明るさに近い画素。
    ///
    /// 地でない画素 (`marked`) は、インクと、地の明るさから離れた画素。地の明るさは、枠の縁の画素の
    /// うち地の側にあるものの中央値。離れの下限は、その画素の中央値からの離れの 90% 点の 2 倍
    /// (地のむらと雑音)、地と字の差の 1/16、4 階調のうち最も大きい値。ただし、地と字の差の 1/4 を
    /// 上回らない (差が 16 階調に満たない枠では、この上限が 4 階調より先に効く)。地のむらより薄い字は、
    /// 地と見分けられない。
    ///
    /// 枠は 1 行とそのまわりの余白なので、縁の画素の多くは地になる。
    pub(crate) fn new(gray: &Plane, frame: Rect, window: Rect) -> Option<Local> {
        let xs = frame.x as usize..frame.right() as usize;
        let ys = frame.y as usize..frame.bottom() as usize;
        let histogram = gray.histogram(xs, ys);
        let threshold = otsu_threshold(&histogram, frame.area() as usize);
        let mean = |values: Range<usize>| {
            let count: u64 = values.clone().map(|v| histogram[v] as u64).sum();
            let sum: u64 = values.map(|v| v as u64 * histogram[v] as u64).sum();
            (count > 0).then(|| sum as f64 / count as f64)
        };
        let split = usize::from(threshold) + 1;
        let (dark, light) = (mean(0..split)?, mean(split..256)?);
        let ring = ring(frame, |x, y| gray.at(x, y));
        let dark_border: usize = ring[..split].iter().sum();
        let dark_ground = dark_border * 2 > ring.iter().sum();
        let (paper, glyph) = if dark_ground {
            (dark, light)
        } else {
            (light, dark)
        };
        // 縁の画素のうち、地の側にあるものの、中央値と、中央値からの離れの 90% 点
        let ground = if dark_ground { 0..split } else { split..256 };
        let level = percentile(ground.clone().map(|v| (v, ring[v])), 1, 2)?;
        let mut away = [0usize; 256];
        for v in ground {
            away[v.abs_diff(level)] += ring[v];
        }
        let spread = percentile(away.iter().copied().enumerate(), 9, 10)? as f64;
        let (level, contrast) = (level as f64, (glyph - paper).abs());
        let faint = (2.0 * spread)
            .max(contrast / 16.0)
            .max(4.0)
            .min(contrast / 4.0);
        let columns = window.x as usize..window.right() as usize;
        let mut ink = Vec::with_capacity(window.area() as usize);
        let mut marked = Vec::with_capacity(window.area() as usize);
        for y in window.y as usize..window.bottom() as usize {
            for &v in &gray.row(y)[columns.clone()] {
                let v = f64::from(v);
                let inked = (v - glyph).abs() < (v - paper).abs();
                ink.push(if inked { 0 } else { 255 });
                marked.push(if inked || (v - level).abs() >= faint {
                    0
                } else {
                    255
                });
            }
        }
        let (width, height) = (window.width as usize, window.height as usize);
        Some(Local {
            window,
            ink: Plane::from_vec(width, height, ink),
            marked: Plane::from_vec(width, height, marked),
        })
    }

    /// ページの座標の矩形を、窓の座標にする。
    pub(crate) fn local(&self, r: Rect) -> Rect {
        Rect::new(r.x - self.window.x, r.y - self.window.y, r.width, r.height)
    }

    /// ページの座標の画素 `(x, y)` (窓の中) が、地でない画素 ([`Local::marked`]) か。
    pub(crate) fn marked_at(&self, x: usize, y: usize) -> bool {
        let (left, top) = (self.window.x as usize, self.window.y as usize);
        self.marked.at(x - left, y - top) == 0
    }
}

/// 矩形 `area` の縁の画素の、値 `value(x, y)` ごとの数。
fn ring(area: Rect, value: impl Fn(usize, usize) -> u8) -> [usize; 256] {
    let mut histogram = [0usize; 256];
    for (x, y) in border(area) {
        histogram[usize::from(value(x, y))] += 1;
    }
    histogram
}

/// 値と数の並び (値の小さい順) の、小さいほうから `numerator / denominator` の位置の値。数の合計が
/// 0 なら `None`。
pub(crate) fn percentile(
    counts: impl Iterator<Item = (usize, usize)> + Clone,
    numerator: usize,
    denominator: usize,
) -> Option<usize> {
    let total: usize = counts.clone().map(|(_, n)| n).sum();
    let mut seen = 0;
    let mut reached = |n: usize| {
        seen += n;
        n > 0 && seen * denominator >= total * numerator
    };
    counts
        .into_iter()
        .find(|&(_, n)| reached(n))
        .map(|(v, _)| v)
}

/// 二値の画像 `binary` のインクが、矩形 `rect` を囲むか。矩形の四辺のどれでも、外側から
/// [`GROUND_BAND`] 本の行と列のどれもが、画素の半分を超えてインクなら真。
///
/// 地は行のまわりにあるので、地をインクにした二値の画像では、行の矩形の四辺のどれもがインクに
/// なる。字のインクに詰めた矩形でも、列の脇の辺 (縦書きは左右) の多くが字のインクになることは
/// ある。四辺のどれもが字のインクで埋まる矩形 (四辺が画で埋まる字に詰めた矩形、太い罫線で
/// 囲んだセル) は、呼び出す側が、ほかの条件で見分ける。
pub(crate) fn surrounded(binary: &Plane, rect: Rect) -> bool {
    let xs = rect.x as usize..rect.right() as usize;
    let ys = rect.y as usize..rect.bottom() as usize;
    if xs.len() < 2 * GROUND_BAND || ys.len() < 2 * GROUND_BAND {
        return false;
    }
    let row = |y: usize| {
        binary.row(y)[xs.clone()]
            .iter()
            .filter(|&&v| v == 0)
            .count()
    };
    let column = |x: usize| ys.clone().filter(|&y| binary.at(x, y) == 0).count();
    let most = |inked: usize, pixels: usize| 2 * inked > pixels;
    (0..GROUND_BAND).all(|k| {
        most(row(ys.start + k), xs.len())
            && most(row(ys.end - 1 - k), xs.len())
            && most(column(xs.start + k), ys.len())
            && most(column(xs.end - 1 - k), ys.len())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::Glyph::{Full, Low};
    use crate::testutil::{binary_of, boxed, draw_column, on_page};

    #[test]
    fn pixels_away_from_the_ground_are_marked_above_its_unevenness() {
        // 地 245、字 15 の枠。地でない画素の下限は、地と字の差 (230) の 1/16
        // 幅 40 のページの x 10 から、上に 10 行の余白を置いた列
        let page = draw_column(&[Full, Full, Full, Full, Low], (40, 120), (10, 10), 245, 15);
        // 上から 4 つの升目のインクを囲む、検出の枠 (インクの外に 4 画素の余白)
        let frame = Rect::new(7, 8, 26, 85);
        let marked = |page: &Plane, value: u8| {
            let mut page = page.clone();
            page.data[105 * 40 + 20] = value;
            let local = Local::new(&page, frame, page.bounds()).unwrap();
            (local.ink.at(20, 105) == 0, local.marked.at(20, 105) == 0)
        };
        assert_eq!(marked(&page, 245), (false, false));
        assert_eq!(marked(&page, 232), (false, false));
        assert_eq!(marked(&page, 230), (false, true));
        assert_eq!(marked(&page, 131), (false, true));
        assert_eq!(marked(&page, 129), (true, true));
        // 地にむらがある枠 (1 行おきに 245 と 225) では、下限が、むら (20) の 2 倍に上がる。
        // 地の明るさは、縁の画素の中央値の 225
        let mut uneven = page.clone();
        for y in (0..uneven.height).step_by(2) {
            for x in 0..40 {
                if uneven.at(x, y) == 245 {
                    uneven.data[y * 40 + x] = 225;
                }
            }
        }
        assert_eq!(marked(&uneven, 215), (false, false));
        assert_eq!(marked(&uneven, 187), (false, false));
        assert_eq!(marked(&uneven, 185), (false, true));
    }

    #[test]
    fn ink_surrounds_a_line_only_with_a_band_on_every_side() {
        // 字のインクに詰めた列 (幅 18) の左右の辺は、ほとんどが字のインク (120 画素のうち 102) だが、
        // 上下の辺は升目の間を通る。ページの二値の画像のまま、字をインクとして面を作る
        let image = draw_column(&[Full; 6], (20, 120), (0, 0), 245, 15);
        assert!(!surrounded(&binary_of(&image), Rect::new(1, 0, 18, 120)));
        // 地をインクにした二値の画像は、まわりに地のある矩形 (列の画像の四方に 5 画素の地を足した
        // ページの全体) を囲む。字に詰めた矩形は、左右の辺のインクが足りないので、囲まない
        let page = on_page(&image, (30, 130), 245, (5, 5));
        let ground = binary_of(&page).map(|v| 255 - v);
        assert!(surrounded(&ground, page.bounds()));
        assert!(!surrounded(&ground, Rect::new(6, 5, 18, 120)));
        // 帯の 2 倍に満たない矩形は、囲まない
        assert!(!surrounded(&ground, Rect::new(0, 0, 3, 130)));
        // 字に詰めた矩形の四辺を 1 画素の線で通る画 (小さい「口」の外側の画) は、行を囲まない。
        // 2 画素の帯なら囲む
        let ring = |stroke: usize| binary_of(&boxed('口', 12, 12, stroke));
        assert!(!surrounded(&ring(1), Rect::new(0, 0, 12, 12)));
        assert!(surrounded(&ring(2), Rect::new(0, 0, 12, 12)));
    }
}
