//! 連結成分のラベル付け。二値のマスクの前景を、隣り合う画素ごとにまとめて番号を振る。
//!
//! 番号は走査の順で決まり、スレッドの数によらない。結果には画素ごとの番号と、成分ごとの外接矩形・
//! 画素の数・重心を含む。

use miwake_core::{Error, Image, Layout, Rect, Result, SampleType};

/// 隣り合うとみなす画素。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Connectivity {
    /// 上下左右の 4 画素。
    Four,
    /// 上下左右と斜めの 8 画素。
    #[default]
    Eight,
}

impl Connectivity {
    /// 名前から作る。大文字と小文字は区別しない。
    ///
    /// `4` (`four`) と `8` (`eight`)。
    pub fn parse(name: &str) -> Result<Connectivity> {
        match name.trim().to_ascii_lowercase().as_str() {
            "4" | "four" => Ok(Connectivity::Four),
            "8" | "eight" => Ok(Connectivity::Eight),
            other => Err(Error::invalid(format!(
                "unknown connectivity {other:?} (expected 4 or 8)"
            ))),
        }
    }
}

/// 1 つの連結成分。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Component {
    /// 外接矩形 (半開区間)。
    pub bounds: Rect,
    /// 画素の数。
    pub pixels: u64,
    /// 重心 `(x, y)`。画素 `(x, y)` の中心を `(x + 0.5, y + 0.5)` として、成分の画素の中心を
    /// 平均したもの ([`Rect::center`] と同じ座標)。
    pub centroid: (f64, f64),
}

/// [`connected_components`] の結果。画素ごとの番号と、成分の一覧。
///
/// 番号 0 は背景、前景は 1 から [`Labels::len`] まで。番号 `n` の成分は `components()[n - 1]`。
#[derive(Clone, Debug, PartialEq)]
pub struct Labels {
    width: u32,
    height: u32,
    labels: Vec<u32>,
    components: Vec<Component>,
}

impl Labels {
    /// 幅 (マスクと同じ)。
    pub fn width(&self) -> u32 {
        self.width
    }

    /// 高さ (マスクと同じ)。
    pub fn height(&self) -> u32 {
        self.height
    }

    /// 画素 `(x, y)` の番号。背景は 0。
    ///
    /// # Panics
    ///
    /// `(x, y)` が範囲外のとき。
    pub fn label(&self, x: u32, y: u32) -> u32 {
        assert!(
            x < self.width,
            "x {x} is out of range (width {})",
            self.width
        );
        self.row(y)[x as usize]
    }

    /// `y` 行目の番号。
    ///
    /// # Panics
    ///
    /// `y` が高さ以上のとき。
    pub fn row(&self, y: u32) -> &[u32] {
        assert!(
            y < self.height,
            "row {y} is out of range (height {})",
            self.height
        );
        let w = self.width as usize;
        &self.labels[y as usize * w..(y as usize + 1) * w]
    }

    /// 全画素の番号 (行優先、行を詰めた並び)。
    pub fn as_slice(&self) -> &[u32] {
        &self.labels
    }

    /// 成分の数 (背景を除く)。
    pub fn len(&self) -> usize {
        self.components.len()
    }

    /// 成分が 1 つも無いかどうか。
    pub fn is_empty(&self) -> bool {
        self.components.is_empty()
    }

    /// 成分の一覧。番号の順 (`components()[n - 1]` が番号 `n`)。
    pub fn components(&self) -> &[Component] {
        &self.components
    }

    /// 番号 `label` の成分。0 (背景) と範囲外は `None`。
    pub fn component(&self, label: u32) -> Option<&Component> {
        (label as usize)
            .checked_sub(1)
            .and_then(|i| self.components.get(i))
    }
}

/// 連結成分に番号を振る。
///
/// `mask` は `u8` のグレー (切り出したビューでもよい) で、0 でない画素が前景、0 が背景。
/// 隣り合う前景の画素 (`connectivity` で 4 近傍か 8 近傍か) を 1 つの成分にまとめる。値の違う前景の
/// 画素も区別しない。
///
/// 番号は、前景の画素を上の行から、同じ行では左から走査して、成分が初めて現れた順に 1, 2, ... と
/// 振る。つまり、成分の最も上の行の、最も左の画素の位置の順になる。
///
/// ほかの形式のマスクは [`Error::UnsupportedFormat`]。番号の表 (1 画素 4 バイト) を確保できない
/// ときは [`Error::LimitExceeded`]。
///
/// ```
/// use miwake_core::{Image, Layout, Rect};
/// use miwake_ops::components::{Connectivity, connected_components};
///
/// # fn main() -> miwake_core::Result<()> {
/// // 斜めにつながる 2 画素と、離れた 1 画素
/// let mask = Image::from_fn_u8(4, 2, Layout::Gray, |x, y, _| {
///     if (x, y) == (0, 0) || (x, y) == (1, 1) || (x, y) == (3, 0) { 255 } else { 0 }
/// })?;
/// let eight = connected_components(&mask, Connectivity::Eight)?;
/// assert_eq!(eight.len(), 2);
/// assert_eq!(eight.components()[0].bounds, Rect::new(0, 0, 2, 2));
/// assert_eq!(eight.label(3, 0), 2);
/// let four = connected_components(&mask, Connectivity::Four)?;
/// assert_eq!(four.len(), 3);
/// assert_eq!(four.label(1, 1), 3);
/// # Ok(())
/// # }
/// ```
pub fn connected_components(mask: &Image, connectivity: Connectivity) -> Result<Labels> {
    if mask.sample_type() != SampleType::U8 || mask.layout() != Layout::Gray {
        return Err(Error::unsupported(format!(
            "connected components need a u8 gray mask (got {} {})",
            mask.sample_type().name(),
            mask.layout().name()
        )));
    }
    let (w, h) = (mask.width() as usize, mask.height() as usize);
    let too_large = || {
        Error::LimitExceeded(format!(
            "a {w}x{h} mask has too many pixels to label with 32-bit numbers"
        ))
    };
    let n = w
        .checked_mul(h)
        .filter(|&n| n < u32::MAX as usize)
        .ok_or_else(too_large)?;
    let mut labels: Vec<u32> = Vec::new();
    labels.try_reserve_exact(n).map_err(|_| too_large())?;
    labels.resize(n, 0);

    let mut sets = provisional_labels(mask, connectivity, &mut labels);
    let (table, count) = sets.final_labels();
    let components = relabel_and_measure(&mut labels, w, &table, count);
    Ok(Labels {
        width: w as u32,
        height: h as u32,
        labels,
        components,
    })
}

/// 1 回目の走査。前景の画素に仮の番号を振って `labels` (マスクの行を詰めた並び) に書き、隣り合う
/// 番号を併合した集合を返す。
///
/// 画素は上の行から、同じ行では左から見る。併合では小さい番号を根にするので、成分の根は、その
/// 成分の最初の画素 (走査の順) で作った番号になる。
fn provisional_labels(
    mask: &Image,
    connectivity: Connectivity,
    labels: &mut [u32],
) -> DisjointSets {
    let (w, h) = (mask.width() as usize, mask.height() as usize);
    let mut sets = DisjointSets::new();
    for y in 0..h {
        let row = mask.row(y as u32);
        let (above, current) = labels.split_at_mut(y * w);
        let above = if y > 0 {
            &above[(y - 1) * w..]
        } else {
            &[][..]
        };
        let current = &mut current[..w];
        for x in 0..w {
            if row[x] == 0 {
                continue;
            }
            let mut label = 0;
            let mut join = |neighbor: u32| {
                if neighbor != 0 {
                    label = if label == 0 {
                        neighbor
                    } else {
                        sets.union(label, neighbor)
                    };
                }
            };
            if x > 0 {
                join(current[x - 1]);
            }
            if y > 0 {
                if connectivity == Connectivity::Eight && x > 0 {
                    join(above[x - 1]);
                }
                join(above[x]);
                if connectivity == Connectivity::Eight && x + 1 < w {
                    join(above[x + 1]);
                }
            }
            current[x] = if label == 0 {
                sets.make()
            } else {
                sets.find(label)
            };
        }
    }
    sets
}

/// 2 回目の走査。`labels` (幅 `w` の行を詰めた並び) の仮の番号を、表 `table` で最終の番号に
/// 付け替え、`count` 個の成分を番号の順に集計する。
fn relabel_and_measure(labels: &mut [u32], w: usize, table: &[u32], count: u32) -> Vec<Component> {
    let mut tallies = vec![Tally::EMPTY; count as usize];
    for (y, row) in labels.chunks_exact_mut(w).enumerate() {
        for (x, label) in row.iter_mut().enumerate() {
            if *label == 0 {
                continue;
            }
            *label = table[*label as usize];
            tallies[*label as usize - 1].add(x as u32, y as u32);
        }
    }
    tallies.into_iter().map(Tally::finish).collect()
}

/// 1 つの成分の整数の集計。外接矩形の端 (両端を含む)、画素の数、座標の和。
#[derive(Clone, Copy)]
struct Tally {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
    pixels: u64,
    sum_x: u128,
    sum_y: u128,
}

impl Tally {
    /// 画素を 1 つも足していない集計。
    const EMPTY: Tally = Tally {
        x0: u32::MAX,
        y0: u32::MAX,
        x1: 0,
        y1: 0,
        pixels: 0,
        sum_x: 0,
        sum_y: 0,
    };

    /// 画素 `(x, y)` を足す。
    fn add(&mut self, x: u32, y: u32) {
        self.x0 = self.x0.min(x);
        self.y0 = self.y0.min(y);
        self.x1 = self.x1.max(x);
        self.y1 = self.y1.max(y);
        self.pixels += 1;
        self.sum_x += x as u128;
        self.sum_y += y as u128;
    }

    /// 成分にする。重心は、座標の和を画素の数で割ってから、画素の中心の 0.5 を足す。
    fn finish(self) -> Component {
        Component {
            bounds: Rect::new(
                self.x0,
                self.y0,
                self.x1 - self.x0 + 1,
                self.y1 - self.y0 + 1,
            ),
            pixels: self.pixels,
            centroid: (
                self.sum_x as f64 / self.pixels as f64 + 0.5,
                self.sum_y as f64 / self.pixels as f64 + 0.5,
            ),
        }
    }
}

/// 仮の番号の併合 (union-find)。番号 0 は背景で、使わない。
struct DisjointSets {
    parent: Vec<u32>,
}

impl DisjointSets {
    fn new() -> DisjointSets {
        DisjointSets { parent: vec![0] }
    }

    /// 番号の数 (背景の 0 を含む)。
    fn len(&self) -> usize {
        self.parent.len()
    }

    /// 新しい番号を作る。番号は画素の数より少ないので、`u32` に収まる。
    fn make(&mut self) -> u32 {
        let label = self.parent.len() as u32;
        self.parent.push(label);
        label
    }

    fn find(&mut self, mut label: u32) -> u32 {
        // 経路を半分に縮めながら根をたどる
        while self.parent[label as usize] != label {
            let grand = self.parent[self.parent[label as usize] as usize];
            self.parent[label as usize] = grand;
            label = grand;
        }
        label
    }

    /// 2 つの集合を併合し、根 (小さい方の番号) を返す。
    fn union(&mut self, a: u32, b: u32) -> u32 {
        let (a, b) = (self.find(a), self.find(b));
        let (root, child) = if a <= b { (a, b) } else { (b, a) };
        self.parent[child as usize] = root;
        root
    }

    /// 仮の番号ごとの最終の番号の表と、成分の数を返す。
    ///
    /// 根の番号の小さい順 (成分の現れた順) に 1 から振る。背景の 0 は 0 のまま。
    fn final_labels(&mut self) -> (Vec<u32>, u32) {
        let roots = self.len();
        let mut table = vec![0u32; roots];
        let mut count = 0u32;
        for p in 1..roots {
            let root = self.find(p as u32) as usize;
            table[p] = if root == p {
                count += 1;
                count
            } else {
                table[root]
            };
        }
        (table, count)
    }
}

#[cfg(test)]
mod tests {
    use miwake_core::{ErrorKind, PixelFormat};

    use super::*;
    use crate::testutil::{self, hash};

    fn mask(rows: &[&str]) -> Image {
        let h = rows.len() as u32;
        let w = rows[0].len() as u32;
        Image::from_fn_u8(w, h, Layout::Gray, |x, y, _| {
            if rows[y as usize].as_bytes()[x as usize] == b'#' {
                255
            } else {
                0
            }
        })
        .unwrap()
    }

    /// 番号を表の形に戻す (背景は `.`、番号は 1 桁の数字)。
    fn picture(labels: &Labels) -> Vec<String> {
        (0..labels.height())
            .map(|y| {
                labels
                    .row(y)
                    .iter()
                    .map(|&l| {
                        if l == 0 {
                            '.'
                        } else {
                            char::from_digit(l, 36).unwrap()
                        }
                    })
                    .collect()
            })
            .collect()
    }

    /// 幅優先の塗りつぶしで番号を振る基準の実装。走査の順に未訪問の前景から塗る。
    fn reference(mask: &Image, connectivity: Connectivity) -> Vec<u32> {
        let (w, h) = (mask.width() as i64, mask.height() as i64);
        let fg = |x: i64, y: i64| {
            x >= 0 && y >= 0 && x < w && y < h && mask.row(y as u32)[x as usize] != 0
        };
        let mut out = vec![0u32; (w * h) as usize];
        let mut next = 0;
        let offsets: &[(i64, i64)] = match connectivity {
            Connectivity::Four => &[(-1, 0), (1, 0), (0, -1), (0, 1)],
            Connectivity::Eight => &[
                (-1, -1),
                (0, -1),
                (1, -1),
                (-1, 0),
                (1, 0),
                (-1, 1),
                (0, 1),
                (1, 1),
            ],
        };
        for y in 0..h {
            for x in 0..w {
                if !fg(x, y) || out[(y * w + x) as usize] != 0 {
                    continue;
                }
                next += 1;
                let mut queue = std::collections::VecDeque::from([(x, y)]);
                out[(y * w + x) as usize] = next;
                while let Some((cx, cy)) = queue.pop_front() {
                    for &(dx, dy) in offsets {
                        let (nx, ny) = (cx + dx, cy + dy);
                        if fg(nx, ny) && out[(ny * w + nx) as usize] == 0 {
                            out[(ny * w + nx) as usize] = next;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }
        }
        out
    }

    #[test]
    fn labels_follow_the_first_pixel_of_each_component() {
        let m = mask(&[
            "...#..#", //
            "#..#..#", //
            "#..####", //
            "#......", //
            "..#.#..", //
            "...#...", //
        ]);
        let eight = connected_components(&m, Connectivity::Eight).unwrap();
        // U 字の右の腕 (列 6) は列 3 と下でつながり、先に現れた列 3 の番号になる
        assert_eq!(
            picture(&eight),
            [
                "...1..1", //
                "2..1..1", //
                "2..1111", //
                "2......", //
                "..3.3..", //
                "...3...", //
            ]
        );
        assert_eq!(eight.len(), 3);
        let four = connected_components(&m, Connectivity::Four).unwrap();
        assert_eq!(
            picture(&four),
            [
                "...1..1", //
                "2..1..1", //
                "2..1111", //
                "2......", //
                "..3.4..", //
                "...5...", //
            ]
        );
        assert_eq!(four.components()[2].bounds, Rect::new(2, 4, 1, 1));
        assert_eq!(four.component(0), None);
        assert_eq!(four.component(6), None);
        assert_eq!(four.component(5).unwrap().bounds, Rect::new(3, 5, 1, 1));
    }

    #[test]
    fn components_have_bounds_pixel_counts_and_centroids() {
        let m = mask(&[
            "##..", //
            "#...", //
            "...#", //
        ]);
        let l = connected_components(&m, Connectivity::Eight).unwrap();
        assert_eq!(
            l.components(),
            [
                Component {
                    bounds: Rect::new(0, 0, 2, 2),
                    pixels: 3,
                    centroid: (1.0 / 3.0 + 0.5, 1.0 / 3.0 + 0.5),
                },
                Component {
                    bounds: Rect::new(3, 2, 1, 1),
                    pixels: 1,
                    centroid: Rect::new(3, 2, 1, 1).center(),
                },
            ]
        );
        assert_eq!(l.label(3, 2), 2);
        assert_eq!(l.as_slice().len(), 12);
        assert_eq!((l.width(), l.height()), (4, 3));
    }

    #[test]
    fn every_nonzero_value_is_foreground_and_blank_masks_have_no_components() {
        let m = Image::from_fn_u8(3, 1, Layout::Gray, |x, _, _| [1, 7, 0][x as usize]).unwrap();
        let l = connected_components(&m, Connectivity::Four).unwrap();
        assert_eq!(l.as_slice(), [1, 1, 0]);
        let blank = Image::from_fn_u8(5, 4, Layout::Gray, |_, _, _| 0).unwrap();
        let l = connected_components(&blank, Connectivity::Eight).unwrap();
        assert!(l.is_empty());
        assert!(l.as_slice().iter().all(|&v| v == 0));
        let full = Image::from_fn_u8(1, 1, Layout::Gray, |_, _, _| 255).unwrap();
        let l = connected_components(&full, Connectivity::Eight).unwrap();
        assert_eq!(l.len(), 1);
        assert_eq!(l.components()[0].centroid, (0.5, 0.5));
    }

    #[test]
    fn matches_flood_fill_on_noise_and_strided_views() {
        for seed in 0..12u32 {
            let (w, h) = (17 + seed * 7, 9 + seed * 5);
            // 前景の割合を変えて、細かい成分から大きくつながった成分まで試す
            let density = 30 + seed * 5;
            let m = Image::from_fn_u8(w, h, Layout::Gray, |x, y, _| {
                if hash(x, y, 0, seed) % 100 < density {
                    200
                } else {
                    0
                }
            })
            .unwrap();
            for connectivity in [Connectivity::Four, Connectivity::Eight] {
                let expected = reference(&m, connectivity);
                let l = connected_components(&m, connectivity).unwrap();
                assert_eq!(l.as_slice(), expected, "seed {seed} {connectivity:?}");
                let strided = connected_components(&testutil::strided(&m), connectivity).unwrap();
                assert_eq!(strided, l);
                // 画素の数と外接矩形を数え直す
                for (i, c) in l.components().iter().enumerate() {
                    let id = i as u32 + 1;
                    let mut pixels = 0;
                    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
                    for y in 0..h {
                        for x in 0..w {
                            if l.label(x, y) == id {
                                pixels += 1;
                                x0 = x0.min(x);
                                y0 = y0.min(y);
                                x1 = x1.max(x);
                                y1 = y1.max(y);
                            }
                        }
                    }
                    assert_eq!(c.pixels, pixels);
                    assert_eq!(c.bounds, Rect::new(x0, y0, x1 - x0 + 1, y1 - y0 + 1));
                }
            }
        }
    }

    /// 基準の番号 (幅 `w` の行を詰めた並び) から、番号の順に成分の外接矩形・画素の数・重心を数える。
    fn reference_components(labels: &[u32], w: u32) -> Vec<Component> {
        let count = labels.iter().copied().max().unwrap_or(0) as usize;
        // (x0, y0, x1, y1, 画素の数, x の和, y の和)
        let mut acc = vec![(u32::MAX, u32::MAX, 0, 0, 0u64, 0u128, 0u128); count];
        for (i, &label) in labels.iter().enumerate() {
            if label == 0 {
                continue;
            }
            let (x, y) = (i as u32 % w, i as u32 / w);
            let a = &mut acc[label as usize - 1];
            a.0 = a.0.min(x);
            a.1 = a.1.min(y);
            a.2 = a.2.max(x);
            a.3 = a.3.max(y);
            a.4 += 1;
            a.5 += x as u128;
            a.6 += y as u128;
        }
        acc.into_iter()
            .map(|(x0, y0, x1, y1, pixels, sum_x, sum_y)| Component {
                bounds: Rect::new(x0, y0, x1 - x0 + 1, y1 - y0 + 1),
                pixels,
                // 画素の中心の平均。座標の和を整数で取ってから割り、0.5 を足す
                centroid: (
                    sum_x as f64 / pixels as f64 + 0.5,
                    sum_y as f64 / pixels as f64 + 0.5,
                ),
            })
            .collect()
    }

    /// 番号の画像と成分の一覧 (番号の順、外接矩形、画素の数、重心のビット) が、幅優先の塗りつぶしの
    /// 答えから数えたものと一致する。前景の割合の違う乱数のマスクと、併合の多い形 (市松模様、
    /// 最後の行でつながる櫛、斜めの線) を、詰めた画像と切り出したビューで試す。
    #[test]
    fn components_match_a_flood_fill_measure() {
        let mut masks: Vec<Image> = [8u32, 35, 50, 62, 90]
            .iter()
            .enumerate()
            .map(|(i, &density)| {
                let (seed, i) = (300 + i as u32, i as u32);
                Image::from_fn_u8(61 + 13 * i, 37 + 7 * i, Layout::Gray, |x, y, _| {
                    if hash(x, y, 0, seed) % 100 < density {
                        1 + (hash(x, y, 1, seed) % 255) as u8
                    } else {
                        0
                    }
                })
                .unwrap()
            })
            .collect();
        // `on` が真の画素を前景にした `w`x`h` のマスク
        let shape = |w: u32, h: u32, on: fn(u32, u32) -> bool| {
            Image::from_fn_u8(w, h, Layout::Gray, |x, y, _| if on(x, y) { 255 } else { 0 }).unwrap()
        };
        masks.push(shape(23, 17, |x, y| (x + y) % 2 == 0));
        masks.push(shape(31, 12, |x, y| x % 2 == 0 || y == 11));
        masks.push(shape(20, 20, |x, y| {
            x + y == 19 || x + y == 25 || (x == 0 && y > 10)
        }));
        for m in &masks {
            for connectivity in [Connectivity::Four, Connectivity::Eight] {
                let want = reference(m, connectivity);
                let components = reference_components(&want, m.width());
                for src in [m.clone(), testutil::strided(m)] {
                    let l = connected_components(&src, connectivity).unwrap();
                    let what = format!("{}x{} {connectivity:?}", m.width(), m.height());
                    assert_eq!(l.as_slice(), want, "{what}");
                    assert_eq!(l.components(), components, "{what}");
                }
            }
        }
    }

    #[test]
    fn other_formats_are_rejected_and_names_parse() {
        for format in [
            PixelFormat::new(SampleType::U8, Layout::Rgb),
            PixelFormat::new(SampleType::U8, Layout::GrayA),
            PixelFormat::new(SampleType::U16, Layout::Gray),
            PixelFormat::new(SampleType::F32, Layout::Gray),
        ] {
            let img =
                Image::from_packed(2, 2, format, &vec![0; 4 * format.bytes_per_pixel()]).unwrap();
            let err = connected_components(&img, Connectivity::Eight).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::UnsupportedFormat);
        }
        assert_eq!(Connectivity::parse("4").unwrap(), Connectivity::Four);
        assert_eq!(Connectivity::parse(" Eight ").unwrap(), Connectivity::Eight);
        assert_eq!(Connectivity::default(), Connectivity::Eight);
        assert_eq!(
            Connectivity::parse("6").unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );
    }
}
