//! 統計。ヒストグラムと、チャネルごとの最小・最大・平均・標準偏差・中央値。
//!
//! 整数の画像は値ごとの度数を数えてから計算するので、結果はスレッドの数によらず同じになる。
//! `f32` の画像は、行の束ごとの部分和を決まった順に足し合わせる。

use std::ops::Range;

use miwake_core::{Error, Image, Parallelism, Result, Sample, SampleType};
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
        SampleType::U8 => int_histogram::<u8>(img, bins),
        SampleType::U16 => int_histogram::<u16>(img, bins),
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
        SampleType::U8 => int_stats::<u8>(img),
        // 8,192 画素未満なら並べ替えに使う 2 本の配列を合わせても 32 KiB に収まる。
        SampleType::U16 if img.pixel_count() < 8192 => small_u16_stats(img),
        SampleType::U16 => int_stats::<u16>(img),
        SampleType::F32 => float_stats(img),
    })
}

/// 整数の画像のヒストグラム。値の種類とビンの数が同じなら、度数をそのまま返す。
fn int_histogram<T: IntSample>(img: &Image, bins: usize) -> Vec<Vec<u64>> {
    let levels = T::MAX as usize + 1;
    if bins == levels {
        return value_counts::<T>(img);
    }

    // 最大値だけは割った結果が bins になるので、最後のビンに含める。
    let bin = |v: usize| ((v as u64 * bins as u64 / T::MAX as u64) as usize).min(bins - 1);
    if T::MAX == u16::MAX as u32 && bins < levels {
        // 少数のビンにまとめるときも、行の束ごとに 65536 階調分を確保すると負担が大きい。
        if bins.is_power_of_two() {
            // 内側の境界 ceil(k × 65535 / bins) は k × (65536 / bins) に一致する。
            // 上位ビットを取れば、最大値もそのまま最後のビンに入る。
            let shift = (levels / bins).trailing_zeros();
            return count_bins::<T>(img, bins, |v| Some((v.get() >> shift) as usize));
        }
        return count_bins::<T>(img, bins, |v| Some(bin(v.get() as usize)));
    }

    // u8 の度数表は小さい。階調数よりビンが多い場合も、画素ごとの割り算を避ける。
    value_counts::<T>(img)
        .into_iter()
        .map(|counts| {
            let mut out = vec![0u64; bins];
            for (v, count) in counts.into_iter().enumerate() {
                out[bin(v)] += count;
            }
            out
        })
        .collect()
}

/// 整数の画像の統計。値ごとの度数から計算し、最大値で割って正規化する。
fn int_stats<T: IntSample>(img: &Image) -> Vec<ChannelStats> {
    value_counts::<T>(img)
        .iter()
        .map(|c| stats_from_counts(c, T::MAX as f64))
        .collect()
}

/// 小さい画像では 65,536 階調の度数表を作らず、チャネルごとに値を並べて同じ値をまとめる。
fn small_u16_stats(img: &Image) -> Vec<ChannelStats> {
    let len = img.pixel_count() as usize;
    let n = img.channels();
    let mut values = vec![0u16; len];
    let mut scratch = vec![0u16; len];
    (0..n)
        .map(|c| {
            // 取り出すときに上位・下位バイトの度数と、平均のための和も求めておく。
            let mut low = [0usize; 256];
            let mut high = [0usize; 256];
            let mut sum = 0u64;
            for (y, dst) in values.chunks_exact_mut(img.width() as usize).enumerate() {
                let src = img.row_u16(y as u32).iter().skip(c).step_by(n);
                for (out, &v) in dst.iter_mut().zip(src) {
                    *out = v;
                    low[v as u8 as usize] += 1;
                    high[(v >> 8) as usize] += 1;
                    sum += u64::from(v);
                }
            }
            let mean = sum as f64 / len as f64;
            // 下位、上位の順に 1 バイトずつ安定に並べる基数ソート。
            sort_by_byte(&values, &mut scratch, low, |v| v as u8);
            sort_by_byte(&scratch, &mut values, high, |v| (v >> 8) as u8);
            // stats_from_counts と同じ順に、値ごとに 1 回だけ加算する。
            let mut squares = 0.0;
            let mut count = 0u32;
            for (i, &v) in values.iter().enumerate() {
                count += 1;
                if values.get(i + 1) != Some(&v) {
                    let d = f64::from(v) - mean;
                    squares += f64::from(count) * d * d;
                    count = 0;
                }
            }
            let variance = squares / len as f64;
            let median = (f64::from(values[(len - 1) / 2]) + f64::from(values[len / 2])) / 2.0;
            let max = f64::from(u16::MAX);
            ChannelStats {
                min: f64::from(values[0]) / max,
                max: f64::from(values[len - 1]) / max,
                mean: mean / max,
                stddev: variance.sqrt() / max,
                median: median / max,
            }
        })
        .collect()
}

/// 度数を各バイト値の書き込み位置に変え、同じバイト値の中では元の順序を保つ。
fn sort_by_byte(src: &[u16], dst: &mut [u16], mut offsets: [usize; 256], byte: impl Fn(u16) -> u8) {
    let mut start = 0;
    for offset in &mut offsets {
        let count = *offset;
        *offset = start;
        start += count;
    }
    for &v in src {
        let i = &mut offsets[byte(v) as usize];
        dst[*i] = v;
        *i += 1;
    }
}

/// チャネルごとの、値ごとの度数 (`u8` は 256、`u16` は 65536 の項目)。
pub(crate) fn value_counts<T: IntSample>(img: &Image) -> Vec<Vec<u64>> {
    count_bins::<T>(img, T::MAX as usize + 1, |v| Some(v.get() as usize))
}

/// チャネルごとに、`bin(値)` が返した番号 (`size` 未満) の度数を数える。`None` の値は数えない。
fn count_bins<T: Sample>(
    img: &Image,
    size: usize,
    bin: impl Fn(T) -> Option<usize> + Sync + Send,
) -> Vec<Vec<u64>> {
    let n = img.channels();
    let rows = histogram_band_rows(img, size);
    // 大きな f32 の表は 1 枚だけ使い、各チャネルを別のスレッドで数える。
    // 画像を行に分けるより、表の複製を作らずに済む。
    if n > 1
        && size * n * size_of::<u64>() > 4 * 1024 * 1024
        && pixel::is_large(img.pixel_count())
        && miwake_core::parallel::thread_count_hint(Parallelism::Auto) > 1
    {
        return miwake_core::parallel::install(|| {
            (0..n)
                .into_par_iter()
                .map(|channel| {
                    let mut counts = vec![0u64; size];
                    for y in 0..img.height() {
                        let row: &[T] = pixel::cast(img.row(y));
                        for &v in row[channel..].iter().step_by(n) {
                            if let Some(b) = bin(v) {
                                counts[b] += 1;
                            }
                        }
                    }
                    counts
                })
                .collect()
        });
    }
    fold_rows(
        img,
        rows,
        || (0..n).map(|_| vec![0u64; size]).collect::<Vec<_>>(),
        |acc, rows| match acc.as_mut_slice() {
            [a] => count_band(img, rows, [a], &bin),
            [a, b] => count_band(img, rows, [a, b], &bin),
            [a, b, c] => count_band(img, rows, [a, b, c], &bin),
            [a, b, c, d] => count_band(img, rows, [a, b, c, d], &bin),
            _ => unreachable!("an image has one to four channels"),
        },
        add_counts,
    )
}

/// 行の束ごとにチャネル数を決め、画素ごとのループでは固定長の配列を使う。
fn count_band<T: Sample, const N: usize>(
    img: &Image,
    rows: Range<u32>,
    mut counts: [&mut [u64]; N],
    bin: &impl Fn(T) -> Option<usize>,
) {
    for y in rows {
        let row: &[T] = pixel::cast(img.row(y));
        for pixel in row.as_chunks::<N>().0 {
            for (channel, &v) in counts.iter_mut().zip(pixel) {
                if let Some(b) = bin(v) {
                    channel[b] += 1;
                }
            }
        }
    }
}

/// チャネルごとに度数の列を足し合わせる。
fn add_counts(mut a: Vec<Vec<u64>>, b: Vec<Vec<u64>>) -> Vec<Vec<u64>> {
    for (left, right) in a.iter_mut().zip(b) {
        for (x, y) in left.iter_mut().zip(right) {
            *x += y;
        }
    }
    a
}

/// 度数表が大きいときは行をまとめ、表の初期化と加算の回数を抑える。
fn histogram_band_rows(img: &Image, bins: usize) -> u32 {
    if !pixel::is_large(img.pixel_count()) {
        return img.height();
    }
    let rows = pixel::default_band_rows(img.width()) as u32;
    let bytes = bins * img.channels() * size_of::<u64>();
    if bytes <= 64 * 1024 {
        return rows;
    }

    // 度数表は合計 8 MiB まで (16 ビット RGBA の全階調なら 4 枚)。
    // 1 ビンあたり平均 4 画素を下回る分割も避ける。表は最低 1 枚必要。
    let tables = (8 * 1024 * 1024 / bytes)
        .min(img.pixel_count() as usize / (4 * bins))
        .min(miwake_core::parallel::thread_count_hint(Parallelism::Auto))
        .max(1);
    rows.max(img.height().div_ceil(tables as u32))
}

/// 行の束ごとに `step` で数え、`merge` でまとめる。束が複数なら並列。
///
/// 整数の度数のように、まとめる順によらない値に使う。
fn fold_rows<A: Send>(
    img: &Image,
    rows: u32,
    init: impl Fn() -> A + Sync + Send,
    step: impl Fn(&mut A, Range<u32>) + Sync + Send,
    merge: impl Fn(A, A) -> A + Sync + Send,
) -> A {
    let h = img.height();
    if rows >= h {
        let mut acc = init();
        step(&mut acc, 0..h);
        return acc;
    }
    let bands = h.div_ceil(rows);
    miwake_core::parallel::install(|| {
        (0..bands)
            .into_par_iter()
            .fold(&init, |mut acc, b| {
                step(&mut acc, band_rows(b, rows, h));
                acc
            })
            .reduce_with(merge)
            .unwrap_or_else(init)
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

/// `f32` の画像のヒストグラム。範囲外の値 (±∞ を含む) は端のビンに寄せ、NaN は数えない。
fn float_histogram(img: &Image, bins: usize) -> Vec<Vec<u64>> {
    let scale = bins as f64;
    count_bins::<f32>(img, bins, |v| {
        if v.is_nan() {
            return None;
        }
        // 番号は `floor(v × bins)`。`floor` は呼ばない (サンプルごとの関数の呼び出しになる。
        // `SampleMath::from_raw` の説明を参照)。`scale` は整数なので、端の判定は切り捨てる前の値でも
        // 同じで、間の値は整数への変換が切り捨てになる
        let x = v as f64 * scale;
        Some(if x < 0.0 {
            0
        } else if x >= scale {
            bins - 1
        } else {
            x as usize
        })
    })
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
    use proptest::prelude::*;

    use super::*;
    use crate::testutil::{self, gray_u8, noise_u8};

    #[test]
    fn u8_histogram_uses_values_as_bins() {
        let values: Vec<u8> = (0..=255).collect();
        let h = histogram(&gray_u8(values.len() as u32, 1, &values), 256).unwrap();
        assert_eq!(h.bins, 256);
        assert_eq!(h.counts, vec![vec![1u64; 256]]);
        let h = histogram(&gray_u8(values.len() as u32, 1, &values), 4).unwrap();
        assert_eq!(h.counts, vec![vec![64u64; 4]]);
        let h = histogram(&gray_u8(3, 1, &[0, 255, 255]), 1).unwrap();
        assert_eq!(h.counts, vec![vec![3]]);
        assert!(histogram(&gray_u8(1, 1, &[0]), 0).is_err());
        assert!(histogram(&gray_u8(1, 1, &[0]), MAX_BINS + 1).is_err());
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
        let u = testutil::from_fn::<u16>(4, 1, Layout::Gray, |x, _, _| {
            [0, 255, 257, 65535][x as usize]
        });
        let h = histogram(&u, 256).unwrap();
        assert_eq!(
            (h.counts[0][0], h.counts[0][1], h.counts[0][255]),
            (2, 1, 1)
        );
        let f = testutil::from_fn::<f32>(7, 1, Layout::Gray, |x, _, _| {
            [-0.5, 0.0, 0.49, 0.5, 1.0, 2.0, f32::NAN][x as usize]
        });
        assert_eq!(histogram(&f, 2).unwrap().counts, vec![vec![3, 3]]);
    }

    #[test]
    fn u16_histogram_matches_bin_boundaries_on_a_strided_view() {
        // 全階調のほか、同じ値が重なるチャネルでも、端の値や割り切れない境界を確かめる。
        let img = testutil::from_fn::<u16>(256, 256, Layout::GrayA, |x, y, c| {
            if c == 0 {
                (y * 256 + x) as u16
            } else {
                [0, 1, 255, 256, 257, 32767, 32768, 65534, 65535][(x % 9) as usize]
            }
        });
        let view = testutil::strided(&img);
        for bins in (0..=16)
            .map(|bits| 1 << bits)
            .chain([17, 257, 65535, 65537, MAX_BINS])
        {
            let h = histogram(&view, bins).unwrap();
            assert_eq!(h.bins, bins);
            for c in 0..2 {
                let mut expected = vec![0u64; bins];
                for y in 0..img.height() {
                    for &v in img.row_u16(y).iter().skip(c).step_by(2) {
                        let scaled = f64::from(v) * bins as f64 / f64::from(u16::MAX);
                        expected[(scaled.floor() as usize).min(bins - 1)] += 1;
                    }
                }
                assert_eq!(h.counts[c].len(), bins);
                for (b, count) in expected.into_iter().enumerate() {
                    assert_eq!(h.counts[c][b], count, "bins={bins}, channel={c}, bin={b}");
                }
            }
        }
    }

    /// `f32` の値のビンの番号の基準。`floor(v × bins)` を 0〜`bins - 1` に収める。NaN は数えない。
    ///
    /// 実装は `floor` を呼ばない形で書いてある ([`float_histogram`])。
    fn float_bin_reference(v: f32, bins: usize) -> Option<usize> {
        if v.is_nan() {
            return None;
        }
        let x = (v as f64 * bins as f64).floor();
        Some(if x < 0.0 {
            0
        } else if x >= bins as f64 {
            bins - 1
        } else {
            x as usize
        })
    }

    /// `values` の `f32` のヒストグラムが、値ごとに基準の番号を数えた度数と同じ。
    fn assert_float_histogram(values: &[f32], bins: usize) {
        let img = testutil::from_fn::<f32>(values.len() as u32, 1, Layout::Gray, |x, _, _| {
            values[x as usize]
        });
        let mut want = vec![0u64; bins];
        for &v in values {
            if let Some(b) = float_bin_reference(v, bins) {
                want[b] += 1;
            }
        }
        assert_eq!(
            histogram(&img, bins).unwrap().counts,
            vec![want],
            "bins = {bins}"
        );
    }

    #[test]
    fn histogram_skips_nan_only_in_its_own_channel() {
        for layout in Layout::ALL {
            let img = testutil::from_fn::<f32>(5, 3, layout, |x, y, c| {
                if x + y < c as u32 {
                    f32::NAN
                } else if x == 4 {
                    f32::INFINITY
                } else {
                    c as f32 / 4.0
                }
            });
            let h = histogram(&testutil::strided(&img), 4).unwrap();
            let expected = [[12, 0, 0, 3], [0, 11, 0, 3], [0, 0, 9, 3], [0, 0, 0, 9]];
            assert_eq!(h.counts, &expected[..layout.channels()], "{layout:?}");
        }
    }

    #[test]
    fn float_histogram_matches_the_floor_reference() {
        for bins in [1, 2, 3, 7, 10, 255, 256, 1000, 65536, MAX_BINS] {
            // 特別な値 (±0、範囲外、±∞、非正規化数、NaN)
            let mut values = vec![
                0.0,
                -0.0,
                1.0,
                1.0f32.next_down(),
                1.0f32.next_up(),
                -1.0,
                2.0,
                f32::MIN_POSITIVE,
                -f32::MIN_POSITIVE,
                f32::from_bits(1),
                -f32::from_bits(1),
                f32::MAX,
                f32::MIN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NAN,
                -f32::NAN,
            ];
            // ビンの境目 (k / bins) と、その前後の値
            let step = bins.div_ceil(1500);
            for k in (0..=bins).step_by(step).chain([bins]) {
                let edge = (k as f64 / bins as f64) as f32;
                values.extend([edge.next_down(), edge, edge.next_up()]);
            }
            assert_float_histogram(&values, bins);
        }
    }

    #[test]
    fn integer_stats() {
        let s = stats(&gray_u8(4, 1, &[0, 10, 20, 30])).unwrap();
        assert_eq!(s.len(), 1);
        let s = s[0];
        assert_eq!(s.min, 0.0);
        assert_eq!(s.max, 30.0 / 255.0);
        assert_eq!(s.mean, 15.0 / 255.0);
        assert!((s.stddev - 125f64.sqrt() / 255.0).abs() < 1e-15);
        assert_eq!(s.median, 15.0 / 255.0);
        assert_eq!(
            stats(&gray_u8(3, 1, &[5, 1, 3])).unwrap()[0].median,
            3.0 / 255.0
        );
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
        let u = testutil::from_fn::<u16>(2, 1, Layout::Gray, |x, _, _| [0, 65535][x as usize]);
        let s = stats(&u).unwrap()[0];
        assert_eq!(
            (s.min, s.max, s.mean, s.stddev, s.median),
            (0.0, 1.0, 0.5, 0.5, 0.5)
        );
    }

    #[test]
    fn u16_stats_match_all_five_values_from_counts() {
        let bits = |s: ChannelStats| [s.min, s.max, s.mean, s.stddev, s.median].map(f64::to_bits);
        for layout in [Layout::Gray, Layout::Rgb, Layout::Rgba] {
            for (w, h) in [
                (1, 1),
                (16, 16),
                (64, 64),
                (127, 43),
                (8191, 1),
                (128, 64),
                (8193, 1),
            ] {
                let img =
                    testutil::noise_with_edges(w, h, PixelFormat::new(SampleType::U16, layout), 25);
                let actual = stats(&testutil::strided(&img)).unwrap();
                assert_eq!(actual.len(), layout.channels());
                for (s, counts) in actual.into_iter().zip(value_counts::<u16>(&img)) {
                    let expected = stats_from_counts(&counts, f64::from(u16::MAX));
                    assert_eq!(bits(s), bits(expected), "{layout:?} {w}x{h}");
                }
            }
        }
    }

    #[test]
    fn float_stats_skip_nan() {
        let f = testutil::from_fn::<f32>(4, 1, Layout::Gray, |x, _, _| {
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
        let even = testutil::from_fn::<f32>(4, 1, Layout::Gray, |x, _, _| {
            [3.0, -1.0, 2.0, 10.0][x as usize]
        });
        assert_eq!(stats(&even).unwrap()[0].median, 2.5);
        let nan = testutil::from_fn::<f32>(2, 1, Layout::Gray, |_, _, _| f32::NAN);
        assert!(stats(&nan).unwrap()[0].mean.is_nan());
    }

    #[test]
    fn wide_float_histograms_count_each_channel_in_a_crop() {
        let img = testutil::from_fn::<f32>(1032, 530, Layout::Rgba, |x, y, c| {
            match (x + 5 * y + c as u32) % 97 {
                0 => f32::NAN,
                1 => f32::NEG_INFINITY,
                2 => f32::INFINITY,
                _ => testutil::hash(x, y, c as u32, 42) as f32 / u32::MAX as f32,
            }
        });
        let view = img.crop(miwake_core::Rect::new(1, 2, 1025, 513)).unwrap();
        let results = || histogram(&view, MAX_BINS).unwrap();
        let expected = testutil::with_threads(1, results);
        for threads in [2, 4] {
            testutil::with_threads(threads, || {
                assert!(results() == expected, "threads={threads}");
            });
        }
    }

    #[test]
    fn large_histograms_limit_the_number_of_partial_tables() {
        let img = testutil::from_fn::<u16>(1920, 1080, Layout::Rgba, |x, y, c| {
            testutil::hash(x, y, c as u32, 42) as u16
        });
        // 度数表の代わりに 1 を足して、初期化した表の枚数を数える。
        let tables = |bins| {
            let rows = histogram_band_rows(&img, bins);
            fold_rows(&img, rows, || 1usize, |_, _| {}, |a, b| a + b)
        };
        let results = || (histogram(&img, 65536).unwrap(), stats(&img).unwrap());
        let expected = testutil::with_threads(1, results);
        for threads in [1, 4, 16] {
            testutil::with_threads(threads, || {
                let count = tables(65536);
                assert!(count <= threads.min(4), "threads={threads}, tables={count}");
                assert_eq!(tables(MAX_BINS), 1);
                assert_eq!(
                    histogram_band_rows(&img, 256),
                    pixel::default_band_rows(img.width()) as u32
                );
                if threads > 1 {
                    assert!(results() == expected, "threads={threads}");
                }
            });
        }
        // 画素数からは 2 枚まで。最後の束は 1 行少ない。
        let view = img.crop(miwake_core::Rect::new(0, 0, 1024, 513)).unwrap();
        testutil::with_threads(16, || {
            assert_eq!(histogram_band_rows(&view, 65536), 257);
        });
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
        let f = testutil::from_fn::<f32>(1000, 1000, Layout::GrayA, |x, y, c| {
            (testutil::hash(x, y, c as u32, 3) % 1000) as f32 / 999.0
        });
        let one = testutil::with_threads(1, || stats(&f).unwrap());
        let eight = testutil::with_threads(8, || stats(&f).unwrap());
        assert_eq!(one, eight);
    }

    /// 桁 (1e-3 から 3e7) と符号の違う値。所々に、数えない NaN を混ぜる。
    fn mixed(x: u32, y: u32, c: usize) -> f32 {
        let h = testutil::hash(x, y, c as u32, 111);
        if h.is_multiple_of(53) {
            return f32::NAN;
        }
        let scale = [1e-3, 0.37, 12.5, 4096.0, 1.5e6, 3.0e7][(h % 6) as usize];
        let v = (scale * (1.0 + ((h >> 8) % 1000) as f64 / 1000.0)) as f32;
        if h & 0x80 != 0 { -v } else { v }
    }

    /// 行を詰めた順に 1 つの和へ足した、チャネル `c` の平均 (束に分けない計算)。
    fn plain_mean(img: &Image, c: usize) -> f64 {
        let (mut sum, mut count) = (0.0f64, 0u64);
        for y in 0..img.height() {
            for v in img.row_f32(y).iter().skip(c).step_by(img.channels()) {
                if !v.is_nan() {
                    sum += *v as f64;
                    count += 1;
                }
            }
        }
        sum / count as f64
    }

    /// 束の境目をまたぐ大きさの、桁と符号の違う値を混ぜた `f32` の画像で、平均と標準偏差のビットを
    /// 固定する。どちらも束の切り方と足す順で末尾のビットが変わるので、束は画像の大きさだけで決め、
    /// 束の中は行・画素・チャネルの順、束の部分和は束の順に足す。
    #[test]
    fn float_means_and_deviations_are_pinned_across_bands() {
        // チャネルごとの (平均, 標準偏差) のビット
        type Bits = [(u64, u64); 2];
        // 300x500 は直列で 3 束 (218 行ずつ)、700x400 は並列で 5 束 (93 行ずつ)、70000x4 は並列で
        // 1 行ずつの束 (65536 / 幅 が 0 になる)
        const WANT: [((u32, u32), Bits); 3] = [
            (
                (300, 500),
                [
                    (0x40E1_F756_32AD_CEC8, 0x4171_D999_F35C_8F45),
                    (0x40DC_B2F2_DE53_D46D, 0x4171_EC10_95D1_7900),
                ],
            ),
            (
                (700, 400),
                [
                    (0x40BE_A7E8_9CFC_24D7, 0x4171_D74A_7784_FDB0),
                    (0x40D2_839C_0036_524F, 0x4171_E60D_52BE_2DAD),
                ],
            ),
            (
                (70_000, 4),
                [
                    (0xC0CC_109F_2BCD_1061, 0x4171_E08B_8AF0_2050),
                    (0xC0E0_98A0_869D_D1FD, 0x4171_DED3_01E1_09A5),
                ],
            ),
        ];
        let mut order_matters = false;
        for ((w, h), want) in WANT {
            let img = testutil::from_fn::<f32>(w, h, Layout::GrayA, mixed);
            let bits = |s: Vec<ChannelStats>| -> Vec<(u64, u64)> {
                s.iter()
                    .map(|c| (c.mean.to_bits(), c.stddev.to_bits()))
                    .collect()
            };
            let one = bits(testutil::with_threads(1, || stats(&img).unwrap()));
            let eight = bits(testutil::with_threads(8, || stats(&img).unwrap()));
            assert_eq!(one, eight, "{w}x{h}");
            assert_eq!(one, want, "{w}x{h}");
            order_matters |= (0..2).any(|c| plain_mean(&img, c).to_bits() != want[c].0);
        }
        // 足す順を 1 つの和にすると、どこかで末尾のビットが変わる (この試験が順の違いを見分けられる)
        assert!(order_matters);
    }

    /// すべての形式で、端の値 (`f32` は ±∞ と NaN を含む) を混ぜた画像とその切り出したビューの
    /// ヒストグラム (ビンの数と度数、エラーの文) と統計 (5 つの値のビット) を固定する。行の束を
    /// いくつもまたぐ大きさは、1 スレッドと 8 スレッドで同じことも確かめる。
    #[test]
    fn histograms_and_stats_are_pinned_on_every_format() {
        let small = testutil::every_kind_of_image(9, 7, 101);
        // 300x400 は直列で 2 束、600x500 は並列
        let large = [
            (300, 400, SampleType::U8, Layout::Rgb),
            (600, 500, SampleType::U16, Layout::GrayA),
            (600, 500, SampleType::F32, Layout::Rgba),
        ]
        .map(|(w, h, sample, layout)| {
            testutil::noise_with_edges(w, h, PixelFormat::new(sample, layout), 102)
        });
        let histograms = |img: &Image| {
            let mut d = testutil::Digest::new();
            for bins in [1, 3, 256, 1000, 65536, 0, MAX_BINS + 1] {
                match histogram(img, bins) {
                    Ok(h) => {
                        d.count(h.bins as u64);
                        for k in h.counts.iter().flatten() {
                            d.count(*k);
                        }
                    }
                    Err(e) => d.text(&format!("{:?}: {e}", e.kind())),
                }
            }
            d.finish()
        };
        let channel_stats = |img: &Image| {
            let mut d = testutil::Digest::new();
            for s in stats(img).unwrap() {
                for v in [s.min, s.max, s.mean, s.stddev, s.median] {
                    d.float(v);
                }
            }
            d.finish()
        };
        // 1 枚の画像の結果のダイジェストを作る関数
        type Measure = dyn Fn(&Image) -> u64;
        let digest = |inputs: &[Image], f: &Measure| {
            let mut d = testutil::Digest::new();
            for img in inputs {
                let packed = f(img);
                assert_eq!(packed, f(&testutil::strided(img)));
                d.count(packed);
            }
            d.finish()
        };
        let ops: [(&str, &Measure); 2] = [("histogram", &histograms), ("stats", &channel_stats)];
        let got: Vec<(&str, u64)> = ops
            .iter()
            .map(|&(name, f)| {
                let one = testutil::with_threads(1, || digest(&large, f));
                let eight = testutil::with_threads(8, || digest(&large, f));
                assert_eq!(one, eight, "{name} differs between 1 and 8 threads");
                let mut d = testutil::Digest::new();
                d.count(digest(&small, f));
                d.count(one);
                (name, d.finish())
            })
            .collect();
        testutil::assert_digests(
            &got,
            &[
                ("histogram", 0xD835D6EF8A590BA9),
                ("stats", 0x886D19F157A14E4D),
            ],
        );
    }

    proptest! {
        #[test]
        fn float_histogram_matches_the_floor_reference_for_any_value(
            bits in any::<u32>(),
            unit in -0.25f32..1.25,
            bins in 1usize..=4096,
        ) {
            // f32 の任意のビット列と、範囲の近くの値
            assert_float_histogram(&[f32::from_bits(bits), unit], bins);
        }
    }
}
