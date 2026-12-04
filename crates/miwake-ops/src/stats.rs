//! 統計。ヒストグラムと、チャネルごとの最小・最大・平均・標準偏差・中央値。
//!
//! 整数の画像は値ごとの度数を数えてから計算するので、結果はスレッドの数によらず同じになる。
//! `f32` の画像は、行の束ごとの部分和を決まった順に足し合わせる。

use std::ops::Range;

use miwake_core::{Error, Image, Result, SampleType};
use rayon::prelude::*;

use crate::pixel::{self, IntSample};

/// ビンの数の上限。
const MAX_BINS: usize = 1 << 20;

/// チャネルごとのヒストグラム。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Histogram {
    /// ビンの数。
    pub bins: usize,
    /// チャネルごと (メモリ上の順) の度数。各チャネル `bins` 個。
    pub counts: Vec<Vec<u64>>,
}

/// チャネルごとのヒストグラムを数える。
///
/// 0〜1 (正規化した値) を `bins` 等分する。値 `v` (整数は `v / max`) は
/// `floor(v × bins)` 番のビンに入り、1 は最後のビンに入る。整数の画像は整数の計算で
/// 番号を決めるので、`u8` で 256 ビンなら値がそのまま番号になる。`f32` の範囲外の値は
/// 端のビンに寄せ、NaN は数えない。`bins` は 1 以上 1048576 以下。
pub fn histogram(img: &Image, bins: usize) -> Result<Histogram> {
    if bins == 0 || bins > MAX_BINS {
        return Err(Error::invalid(format!(
            "bins must be between 1 and {MAX_BINS} (got {bins})"
        )));
    }
    let counts = match img.sample_type() {
        SampleType::U8 => rebin(value_counts::<u8>(img), 255, bins),
        SampleType::U16 => rebin(value_counts::<u16>(img), 65535, bins),
        SampleType::F32 => float_histogram(img, bins),
    };
    Ok(Histogram { bins, counts })
}

/// 1 つのチャネルの統計。
///
/// 整数の画像は 0〜1 に正規化した値 (値 / 最大値)、`f32` の画像は生の値で表す。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChannelStats {
    /// 最小値。
    pub min: f64,
    /// 最大値。
    pub max: f64,
    /// 平均。
    pub mean: f64,
    /// 母標準偏差 (n で割る)。
    pub stddev: f64,
    /// 中央値。数が偶数なら、真ん中の 2 つの値の平均 (numpy の `median` と同じ)。
    pub median: f64,
}

impl ChannelStats {
    /// 値が 1 つも無いときの統計 (すべて NaN)。
    const EMPTY: ChannelStats = ChannelStats {
        min: f64::NAN,
        max: f64::NAN,
        mean: f64::NAN,
        stddev: f64::NAN,
        median: f64::NAN,
    };
}

/// チャネルごと (メモリ上の順) の統計を計算する。
///
/// `f32` の画像では NaN を除いて数える (すべて NaN のチャネルは、すべての値が NaN)。
/// 無限大を含むと、平均と標準偏差は無限大か NaN になる。
pub fn stats(img: &Image) -> Result<Vec<ChannelStats>> {
    Ok(match img.sample_type() {
        SampleType::U8 => value_counts::<u8>(img)
            .iter()
            .map(|c| stats_from_counts(c, 255.0))
            .collect(),
        SampleType::U16 => value_counts::<u16>(img)
            .iter()
            .map(|c| stats_from_counts(c, 65535.0))
            .collect(),
        SampleType::F32 => float_stats(img),
    })
}

/// チャネルごとの、値ごとの度数 (`u8` は 256、`u16` は 65536 の項目)。
pub(crate) fn value_counts<T: IntSample>(img: &Image) -> Vec<Vec<u64>> {
    let n = img.channels();
    let size = T::MAX as usize + 1;
    let flat = fold_rows(
        img,
        || vec![0u64; n * size],
        |acc, rows| {
            for y in rows {
                let row: &[T] = pixel::cast(img.row(y));
                for p in row.chunks_exact(n) {
                    for (c, v) in p.iter().enumerate() {
                        acc[c * size + v.get() as usize] += 1;
                    }
                }
            }
        },
        add_counts,
    );
    flat.chunks_exact(size).map(<[u64]>::to_vec).collect()
}

/// 度数の列を足し合わせる。
fn add_counts(mut a: Vec<u64>, b: Vec<u64>) -> Vec<u64> {
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
    a
}

/// 行の束ごとに `step` で数え、`merge` でまとめる。大きな画像は並列。
///
/// 整数の度数のように、まとめる順によらない値に使う。
fn fold_rows<A: Send>(
    img: &Image,
    init: impl Fn() -> A + Sync + Send,
    step: impl Fn(&mut A, Range<u32>) + Sync + Send,
    merge: impl Fn(A, A) -> A + Sync + Send,
) -> A {
    let h = img.height();
    if !pixel::is_large(img.pixel_count()) {
        let mut acc = init();
        step(&mut acc, 0..h);
        return acc;
    }
    let rows = pixel::default_band_rows(img.width()) as u32;
    let bands = h.div_ceil(rows);
    miwake_core::parallel::install(|| {
        (0..bands)
            .into_par_iter()
            .fold(&init, |mut acc, b| {
                step(&mut acc, band_rows(b, rows, h));
                acc
            })
            .reduce(&init, &merge)
    })
}

/// 行の束ごとに `f` を呼び、束の順に並べて返す。大きな画像は並列。
///
/// 束の切り方は画像の大きさだけで決まるので、浮動小数点の部分和を束の順に足せば、
/// 結果はスレッドの数によらない。
fn map_bands<A: Send>(img: &Image, f: impl Fn(Range<u32>) -> A + Sync + Send) -> Vec<A> {
    let h = img.height();
    let rows = pixel::default_band_rows(img.width()) as u32;
    let bands = h.div_ceil(rows);
    let band = |b: u32| f(band_rows(b, rows, h));
    if pixel::is_large(img.pixel_count()) {
        miwake_core::parallel::install(|| (0..bands).into_par_iter().map(band).collect())
    } else {
        (0..bands).map(band).collect()
    }
}

/// `b` 番目の束の行の範囲。
fn band_rows(b: u32, rows: u32, height: u32) -> Range<u32> {
    b.saturating_mul(rows)..b.saturating_add(1).saturating_mul(rows).min(height)
}

/// 値ごとの度数を、`bins` 個のビンにまとめ直す。
fn rebin(counts: Vec<Vec<u64>>, max: u64, bins: usize) -> Vec<Vec<u64>> {
    counts
        .into_iter()
        .map(|c| {
            let mut out = vec![0u64; bins];
            for (v, &k) in c.iter().enumerate() {
                let b = ((v as u64 * bins as u64) / max).min(bins as u64 - 1) as usize;
                out[b] += k;
            }
            out
        })
        .collect()
}

fn float_histogram(img: &Image, bins: usize) -> Vec<Vec<u64>> {
    let n = img.channels();
    let scale = bins as f64;
    let flat = fold_rows(
        img,
        || vec![0u64; n * bins],
        |acc, rows| {
            for y in rows {
                let row: &[f32] = pixel::cast(img.row(y));
                for p in row.chunks_exact(n) {
                    for (c, &v) in p.iter().enumerate() {
                        if v.is_nan() {
                            continue;
                        }
                        let x = (v as f64 * scale).floor();
                        let b = if x < 0.0 {
                            0
                        } else if x >= scale {
                            bins - 1
                        } else {
                            x as usize
                        };
                        acc[c * bins + b] += 1;
                    }
                }
            }
        },
        add_counts,
    );
    flat.chunks_exact(bins).map(<[u64]>::to_vec).collect()
}

/// 値ごとの度数から統計を計算する。`max` で割って正規化する。
fn stats_from_counts(counts: &[u64], max: f64) -> ChannelStats {
    let total: u64 = counts.iter().sum();
    if total == 0 {
        return ChannelStats::EMPTY;
    }
    let lo = counts.iter().position(|&k| k > 0).unwrap_or(0);
    let hi = counts.iter().rposition(|&k| k > 0).unwrap_or(0);
    let sum: u128 = counts
        .iter()
        .enumerate()
        .map(|(v, &k)| v as u128 * k as u128)
        .sum();
    let mean = sum as f64 / total as f64;
    let variance = counts
        .iter()
        .enumerate()
        .filter(|&(_, &k)| k > 0)
        .map(|(v, &k)| {
            let d = v as f64 - mean;
            k as f64 * d * d
        })
        .sum::<f64>()
        / total as f64;
    let median = (nth_value(counts, (total - 1) / 2) + nth_value(counts, total / 2)) as f64 / 2.0;
    ChannelStats {
        min: lo as f64 / max,
        max: hi as f64 / max,
        mean: mean / max,
        stddev: variance.sqrt() / max,
        median: median / max,
    }
}

/// 小さい方から数えて `k` 番目 (0 始まり) の値。
pub(crate) fn nth_value(counts: &[u64], k: u64) -> usize {
    let mut seen = 0u64;
    for (v, &c) in counts.iter().enumerate() {
        seen += c;
        if seen > k {
            return v;
        }
    }
    counts.len().saturating_sub(1)
}

fn float_stats(img: &Image) -> Vec<ChannelStats> {
    #[derive(Clone, Copy)]
    struct Part {
        count: u64,
        min: f64,
        max: f64,
        sum: f64,
    }
    let n = img.channels();
    let empty = Part {
        count: 0,
        min: f64::INFINITY,
        max: f64::NEG_INFINITY,
        sum: 0.0,
    };
    let parts = map_bands(img, |rows| {
        let mut p = vec![empty; n];
        for y in rows {
            let row: &[f32] = pixel::cast(img.row(y));
            for px in row.chunks_exact(n) {
                for (c, &v) in px.iter().enumerate() {
                    if v.is_nan() {
                        continue;
                    }
                    let v = v as f64;
                    let q = &mut p[c];
                    q.count += 1;
                    q.min = q.min.min(v);
                    q.max = q.max.max(v);
                    q.sum += v;
                }
            }
        }
        p
    });
    let mut total = vec![empty; n];
    for p in &parts {
        for (t, q) in total.iter_mut().zip(p) {
            t.count += q.count;
            t.min = t.min.min(q.min);
            t.max = t.max.max(q.max);
            t.sum += q.sum;
        }
    }
    let means: Vec<f64> = total.iter().map(|t| t.sum / t.count as f64).collect();
    let squares = map_bands(img, |rows| {
        let mut s = vec![0.0f64; n];
        for y in rows {
            let row: &[f32] = pixel::cast(img.row(y));
            for px in row.chunks_exact(n) {
                for (c, &v) in px.iter().enumerate() {
                    if !v.is_nan() {
                        let d = v as f64 - means[c];
                        s[c] += d * d;
                    }
                }
            }
        }
        s
    });
    (0..n)
        .map(|c| {
            let t = total[c];
            if t.count == 0 {
                return ChannelStats::EMPTY;
            }
            let sq: f64 = squares.iter().map(|s| s[c]).sum();
            ChannelStats {
                min: t.min,
                max: t.max,
                mean: means[c],
                stddev: (sq / t.count as f64).sqrt(),
                median: float_median(img, c),
            }
        })
        .collect()
}

/// `f32` の画像の 1 チャネルの中央値 (NaN を除く)。
fn float_median(img: &Image, c: usize) -> f64 {
    let n = img.channels();
    let mut values: Vec<f32> = Vec::with_capacity(img.pixel_count() as usize);
    for y in 0..img.height() {
        let row: &[f32] = pixel::cast(img.row(y));
        values.extend(row.iter().skip(c).step_by(n).filter(|v| !v.is_nan()));
    }
    if values.is_empty() {
        return f64::NAN;
    }
    let len = values.len();
    let (below, &mut upper, _) = values.select_nth_unstable_by(len / 2, f32::total_cmp);
    if !len.is_multiple_of(2) {
        return upper as f64;
    }
    let lower = below
        .iter()
        .copied()
        .max_by(f32::total_cmp)
        .unwrap_or(upper);
    (lower as f64 + upper as f64) / 2.0
}

#[cfg(test)]
mod tests {
    use miwake_core::{Layout, PixelFormat};

    use super::*;
    use crate::testutil::{self, noise_u8};

    fn gray(values: &[u8]) -> Image {
        Image::from_packed(
            values.len() as u32,
            1,
            PixelFormat::new(SampleType::U8, Layout::Gray),
            values,
        )
        .unwrap()
    }

    #[test]
    fn u8_histogram_uses_values_as_bins() {
        let values: Vec<u8> = (0..=255).collect();
        let h = histogram(&gray(&values), 256).unwrap();
        assert_eq!(h.bins, 256);
        assert_eq!(h.counts, vec![vec![1u64; 256]]);
        let h = histogram(&gray(&values), 4).unwrap();
        assert_eq!(h.counts, vec![vec![64u64; 4]]);
        let h = histogram(&gray(&[0, 255, 255]), 1).unwrap();
        assert_eq!(h.counts, vec![vec![3]]);
        assert!(histogram(&gray(&[0]), 0).is_err());
        assert!(histogram(&gray(&[0]), MAX_BINS + 1).is_err());
    }

    #[test]
    fn histogram_per_channel_u16_f32() {
        let img =
            Image::from_fn_u8(3, 2, Layout::Bgra, |x, _, c| (x * 100 + c as u32) as u8).unwrap();
        let h = histogram(&testutil::strided(&img), 256).unwrap();
        assert_eq!(h.counts.len(), 4);
        assert_eq!(h.counts[2][202], 2);
        assert_eq!(h.counts[3][3], 2);
        // u16 の 256 ビンは v × 256 / 65535 の切り捨て (255 は 0 番、257 は 1 番)
        let u = testutil::from_fn_u16(4, 1, Layout::Gray, |x, _, _| {
            [0, 255, 257, 65535][x as usize]
        });
        let h = histogram(&u, 256).unwrap();
        assert_eq!(
            (h.counts[0][0], h.counts[0][1], h.counts[0][255]),
            (2, 1, 1)
        );
        let f = testutil::from_fn_f32(7, 1, Layout::Gray, |x, _, _| {
            [-0.5, 0.0, 0.49, 0.5, 1.0, 2.0, f32::NAN][x as usize]
        });
        assert_eq!(histogram(&f, 2).unwrap().counts, vec![vec![3, 3]]);
    }

    #[test]
    fn integer_stats() {
        let s = stats(&gray(&[0, 10, 20, 30])).unwrap();
        assert_eq!(s.len(), 1);
        let s = s[0];
        assert_eq!(s.min, 0.0);
        assert_eq!(s.max, 30.0 / 255.0);
        assert_eq!(s.mean, 15.0 / 255.0);
        assert!((s.stddev - 125f64.sqrt() / 255.0).abs() < 1e-15);
        assert_eq!(s.median, 15.0 / 255.0);
        assert_eq!(stats(&gray(&[5, 1, 3])).unwrap()[0].median, 3.0 / 255.0);
        let img = Image::from_fn_u8(2, 2, Layout::GrayA, |x, y, c| {
            if c == 1 { 255 } else { (x + 2 * y) as u8 }
        })
        .unwrap();
        let s = stats(&testutil::strided(&img)).unwrap();
        assert_eq!(
            s[1],
            ChannelStats {
                min: 1.0,
                max: 1.0,
                mean: 1.0,
                stddev: 0.0,
                median: 1.0
            }
        );
        assert_eq!(s[0].median, 1.5 / 255.0);
        let u = testutil::from_fn_u16(2, 1, Layout::Gray, |x, _, _| [0, 65535][x as usize]);
        let s = stats(&u).unwrap()[0];
        assert_eq!(
            (s.min, s.max, s.mean, s.stddev, s.median),
            (0.0, 1.0, 0.5, 0.5, 0.5)
        );
    }

    #[test]
    fn float_stats_skip_nan() {
        let f = testutil::from_fn_f32(4, 1, Layout::Gray, |x, _, _| {
            [f32::NAN, 1.0, 2.0, 4.0][x as usize]
        });
        let s = stats(&f).unwrap()[0];
        assert_eq!((s.min, s.max, s.median), (1.0, 4.0, 2.0));
        assert!((s.mean - 7.0 / 3.0).abs() < 1e-12);
        let var = ((1.0f64 - 7.0 / 3.0).powi(2)
            + (2.0f64 - 7.0 / 3.0).powi(2)
            + (4.0f64 - 7.0 / 3.0).powi(2))
            / 3.0;
        assert!((s.stddev - var.sqrt()).abs() < 1e-12);
        let even = testutil::from_fn_f32(4, 1, Layout::Gray, |x, _, _| {
            [3.0, -1.0, 2.0, 10.0][x as usize]
        });
        assert_eq!(stats(&even).unwrap()[0].median, 2.5);
        let nan = testutil::from_fn_f32(2, 1, Layout::Gray, |_, _, _| f32::NAN);
        assert!(stats(&nan).unwrap()[0].mean.is_nan());
    }

    #[test]
    fn large_results_do_not_depend_on_threads() {
        let img = noise_u8(1000, 1000, Layout::Rgb, 21);
        let one = testutil::with_threads(1, || (histogram(&img, 7).unwrap(), stats(&img).unwrap()));
        let eight =
            testutil::with_threads(8, || (histogram(&img, 7).unwrap(), stats(&img).unwrap()));
        assert_eq!(one, eight);
        let total: u64 = one.0.counts[1].iter().sum();
        assert_eq!(total, 1_000_000);
        let f = testutil::from_fn_f32(1000, 1000, Layout::GrayA, |x, y, c| {
            (testutil::hash(x, y, c as u32, 3) % 1000) as f32 / 999.0
        });
        let one = testutil::with_threads(1, || stats(&f).unwrap());
        let eight = testutil::with_threads(8, || stats(&f).unwrap());
        assert_eq!(one, eight);
    }
}
