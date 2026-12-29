//! テンプレートを画像のチャネルの並びに合わせて展開し、統計を前計算する。

use std::ops::Range;

use miwake_core::{Error, Image, Layout, Result, SampleType};

use crate::metric::Metric;
use crate::score::{MAX_C, TStats, TStatsF};
use crate::stop::Stop;
use crate::window::IntSample;

/// テンプレートの画素数の上限。整数の和と積和が `u64` に収まる範囲。
pub(crate) const MAX_TEMPLATE_PIXELS: u64 = 1 << 26;

/// 行ごとの、マスクの内側の連続区間 `[a, b)` (画素の位置)。
type RowRuns = Vec<Vec<(usize, usize)>>;
/// チャネルごとの合計 (照合するチャネルの順)。
type ChannelSums = [u64; MAX_C];

/// マスクの指定。判定に使う値が `u8`・`u16` なら 0 以外、`f32` なら 0 より大きいときに
/// その画素を照合する。`NaN` は条件を満たさない。
#[derive(Clone, Debug, Default)]
pub enum MaskMode {
    /// テンプレートのアルファで判定する。アルファが無ければマスクなし。
    #[default]
    Alpha,
    /// マスクを使わない。アルファも無視して全画素を照合する。
    Off,
    /// テンプレートと同じ大きさの画像。グレーの値か、カラーなら色のチャネルのいずれかが
    /// 条件を満たす画素を照合する。マスク画像のアルファは無視する。
    Image(Image),
}

/// 画像の並びに合わせたテンプレート。
pub(crate) struct Prepared {
    /// テンプレートの幅と高さ。
    pub w: usize,
    pub h: usize,
    /// 画像の 1 画素のチャネル数。
    pub cpp: usize,
    /// 照合するチャネル (画像の画素の中の位置、昇順)。アルファは含まない。
    pub act: Vec<usize>,
    pub sample: SampleType,
    /// マスクを使うかどうか (除く画素が 1 つ以上あるか)。
    pub masked: bool,
    /// 画素ごとのマスク (1 = 照合する)。長さ w*h。
    pub mask: Vec<u8>,
    /// 行ごとの、マスクの内側の連続区間 `[a, b)` (画素の位置)。
    pub runs: RowRuns,
    /// 要素ごとのマスク (照合する要素は 0xFF、ほかは 0)。長さ h*w*cpp。すべて照合するなら `None`。
    pub bmask: Option<Vec<u8>>,
    /// テンプレートの値。画像と同じインターリーブで、照合しない位置 (アルファ、マスクの外) は 0。長さ h*w*cpp。
    pub t8: Vec<u8>,
    pub t16: Vec<u16>,
    pub tf: Vec<f32>,
    /// 整数の画像のテンプレートの統計。`m` (照合する画素の数) だけは、`f32` の画像でも入れる
    /// ([`Prepared::m`])。
    pub ts: TStats,
    /// `f32` の画像のテンプレートの統計。
    pub tsf: TStatsF,
    /// `exact` の許容差 (整数の画像ではサンプルの単位)。
    pub tol_int: u64,
    pub tol_f: f64,
}

impl Prepared {
    /// `auto` を、テンプレートに合う指標に決める (ほかの指標はそのまま返す)。画素はマスクの内側だけを
    /// 数える。分散は ZNCC と同じく、チャネルごとの平均からのずれで見る。
    pub(crate) fn resolve_metric(&self, metric: Metric) -> Metric {
        if metric != Metric::Auto {
            return metric;
        }
        // チャネルごとの分散の平均を、サンプルの最大値を 1 とした単位で比べる
        let m = self.m() as f64;
        let c = self.c() as f64;
        let low_contrast = match self.sample {
            SampleType::F32 => self.tsf.var_sum <= m * c * (2.0_f64 / 255.0).powi(2),
            _ => self.ts.dt as f64 <= m * m * c * (2.0 * self.ts.max as f64 / 255.0).powi(2),
        };
        if self.m() <= 256 || low_contrast {
            Metric::Pixel
        } else {
            Metric::Zncc
        }
    }

    /// 照合するチャネルの数。
    pub(crate) fn c(&self) -> usize {
        self.act.len()
    }

    /// 照合する画素の数 (マスクの内側)。サンプルの型によらず `ts.m` から読む。[`Prepared::new`] は、
    /// 値と統計を求める前に、全サンプル共通の有効な画素の数を `ts.m` に初期化する (`f32` の画像では、
    /// `ts` のほかの欄は初期値のままで、使わない)。
    pub(crate) fn m(&self) -> u64 {
        self.ts.m
    }

    /// 1 行のバイト数ではなく要素数 (w * cpp)。
    pub(crate) fn row_len(&self) -> usize {
        self.w * self.cpp
    }

    /// 整数の画像で、窓の二乗和の合計 (照合する全チャネル、マスクの内側) が取りうる最大値。
    /// `有効な画素の数 × 照合するチャネルの数 × 最大値²`。窓とテンプレートの積和の最大値も同じ。
    /// 整数で数える幅 (`u32` か `u64`) は、これで決める。
    pub(crate) fn q_max(&self) -> u128 {
        let max = self.ts.max as u128;
        self.m() as u128 * self.c() as u128 * max * max
    }
}

/// 画像のチャネルの位置と、対応するテンプレートのチャネルの位置の組 (画像の位置の昇順)。
/// 組の数が照合するチャネルの数で、グレーどうしなら 1、カラーどうしなら 3 (アルファは入らない)。
fn slot_map(img: Layout, tpl: Layout) -> Result<Vec<(usize, usize)>> {
    if img.color_channels() != tpl.color_channels() {
        return Err(Error::invalid(format!(
            "template layout {} does not match image layout {}: convert both to gray, or both to color",
            tpl.name(),
            img.name()
        )));
    }
    let mut map = match (img.rgb_indices(), tpl.rgb_indices()) {
        (Some(ri), Some(rt)) => (0..3).map(|i| (ri[i], rt[i])).collect::<Vec<_>>(),
        _ => vec![(0, 0)],
    };
    map.sort_unstable();
    Ok(map)
}

fn sample_max(sample: SampleType) -> u64 {
    match sample {
        SampleType::U8 => 255,
        SampleType::U16 => 65535,
        SampleType::F32 => 1,
    }
}

/// `exact` の許容差を、整数の画像のサンプルの単位に直す。
///
/// 定義は「要素の差 d について `d / max ≤ tolerance`」なので、`(d as f64) / (max as f64) <= tolerance`
/// を満たす最大の整数 d (0〜`max`) を返す。掛けて丸めると、境界が定義からずれる (`u8` で
/// `tolerance = 0.6 / 255` なら差 1 が通ってしまう)。左辺は d について単調に増えるので、
/// 満たす d は 0 から続く。`tolerance` は 0 以上であること。
fn int_tolerance(tolerance: f64, max: u64) -> u64 {
    let within = |d: u64| d as f64 / max as f64 <= tolerance;
    if within(max) {
        return max;
    }
    // 掛けた値は答えの 1 つ前後にある。そこから条件の境目まで動かす (d = 0 はいつも満たす)
    let mut d = ((tolerance * max as f64).floor() as u64).min(max);
    while d > 0 && !within(d) {
        d -= 1;
    }
    while within(d + 1) {
        d += 1;
    }
    d
}

/// キャッシュを使う場合も、探索領域の寸法と深度を毎回確かめる。
pub(crate) fn validate_image(image: &Image, template: &Image) -> Result<()> {
    if template.width() > image.width() || template.height() > image.height() {
        return Err(Error::invalid(format!(
            "template of {}x{} is larger than the search area of {}x{}",
            template.width(),
            template.height(),
            image.width(),
            image.height()
        )));
    }
    let (w, h) = (template.width(), template.height());
    if u64::from(w) * u64::from(h) > MAX_TEMPLATE_PIXELS {
        return Err(Error::LimitExceeded(format!(
            "template of {w}x{h} pixels exceeds the limit of {MAX_TEMPLATE_PIXELS} pixels"
        )));
    }
    if template.sample_type() != image.sample_type() {
        return Err(Error::invalid(format!(
            "template sample type {} differs from image sample type {}; convert with depth() first",
            template.sample_type().name(),
            image.sample_type().name()
        )));
    }
    Ok(())
}

impl Prepared {
    /// テンプレートを準備する。テンプレートは大きい (画素数の上限は [`MAX_TEMPLATE_PIXELS`]) ことがあるので、
    /// 中断と期限は、引数を確かめた後、テンプレートをなめる処理の行ごとに確かめる。テンプレートの中身による
    /// 誤り (マスクが空、`zncc` で分散が 0) を返す前にも確かめる。
    ///
    /// 画素のマスク ([`pixel_mask`])、内側の連なりと画素の数 ([`mask_runs`])、要素のマスク
    /// ([`element_mask`])、値と統計 ([`int_values`] か [`f32_values`]) の順に求める。
    pub(crate) fn new(
        image: &Image,
        template: &Image,
        mask_mode: &MaskMode,
        metric: Metric,
        tolerance: f64,
        stop: Stop<'_>,
    ) -> Result<Prepared> {
        validate_image(image, template)?;
        let (w, h) = (template.width() as usize, template.height() as usize);
        let sample = image.sample_type();
        if tolerance.is_nan() || tolerance < 0.0 {
            return Err(Error::invalid("tolerance must be non-negative"));
        }
        let map = slot_map(image.layout(), template.layout())?;
        let act: Vec<usize> = map.iter().map(|m| m.0).collect();
        let c = act.len();
        let cpp = image.channels();

        stop.check()?;
        let mask = pixel_mask(template, mask_mode, stop)?;
        let (runs, m) = mask_runs(&mask, w, h, stop)?;
        // 中断と期限は、テンプレートの中身による誤りよりも先 (入口と同じ順)
        stop.check()?;
        if m == 0 {
            return Err(Error::invalid("the template mask excludes every pixel"));
        }
        let masked = m != (w * h) as u64;
        let bmask = if masked || c != cpp {
            Some(element_mask(&mask, w, h, cpp, &act, stop)?)
        } else {
            None
        };

        // 値と統計は、この後でサンプルの型ごとに入れる。有効な画素の数 `m` はどの型でも使うので、
        // ここで `ts.m` に入れておく ([`Prepared::m`] が読む)
        let mut prep = Prepared {
            w,
            h,
            cpp,
            act,
            sample,
            masked,
            mask,
            runs,
            bmask,
            t8: Vec::new(),
            t16: Vec::new(),
            tf: Vec::new(),
            ts: TStats::new(c, m, [0; MAX_C], [0; MAX_C], sample_max(sample)),
            tsf: TStatsF {
                c,
                m: m as f64,
                mean: [0.0; MAX_C],
                var_sum: 0.0,
                q_total: 0.0,
            },
            tol_int: 0,
            tol_f: tolerance,
        };

        match sample {
            SampleType::U8 | SampleType::U16 => {
                let (vals, s, q) = if sample == SampleType::U8 {
                    int_values::<u8>(template, &prep, &map, stop)?
                } else {
                    int_values::<u16>(template, &prep, &map, stop)?
                };
                prep.ts = TStats::new(c, m, s, q, sample_max(sample));
                prep.tol_int = int_tolerance(tolerance, sample_max(sample));
                stop.check()?;
                if metric == Metric::Zncc && prep.ts.dt == 0 {
                    return Err(zero_variance());
                }
                if sample == SampleType::U8 {
                    // 分散の検査の後で `u8` に詰め直す。ここでも行ごとに中断と期限を確かめる
                    let rl = w * cpp;
                    let mut t8 = Vec::with_capacity(vals.len());
                    for y in 0..h {
                        stop.check()?;
                        t8.extend(vals[y * rl..(y + 1) * rl].iter().map(|&v| v as u8));
                    }
                    prep.t8 = t8;
                } else {
                    prep.t16 = vals;
                }
            }
            SampleType::F32 => {
                let (vals, tsf) = f32_values(template, &prep, &map, stop)?;
                prep.tsf = tsf;
                prep.tf = vals;
                stop.check()?;
                let var_sum = prep.tsf.var_sum;
                if metric == Metric::Zncc && (var_sum.is_nan() || var_sum <= 0.0) {
                    return Err(zero_variance());
                }
            }
        }
        Ok(prep)
    }
}

/// 画素ごとのマスク (1 = 照合する)。長さ w*h。行ごとに中断と期限を確かめる。
///
/// [`MaskMode`] の判定には、テンプレートと型が違ってもマスク画像自身の型を使う。
fn pixel_mask(template: &Image, mode: &MaskMode, stop: Stop<'_>) -> Result<Vec<u8>> {
    let (w, h) = (template.width() as usize, template.height() as usize);
    let mut mask = vec![1u8; w * h];
    // 判定に使う画像と、そのチャネル
    let (src, channels) = match mode {
        MaskMode::Off => return Ok(mask),
        MaskMode::Alpha => match template.layout().alpha_index() {
            Some(ai) => (template, ai..ai + 1),
            None => return Ok(mask),
        },
        MaskMode::Image(mimg) => {
            if mimg.width() as usize != w || mimg.height() as usize != h {
                return Err(Error::invalid(format!(
                    "mask of {}x{} does not match the template of {w}x{h}",
                    mimg.width(),
                    mimg.height()
                )));
            }
            (mimg, 0..mimg.layout().color_channels())
        }
    };
    let cpp = src.channels();
    for (y, out) in mask.chunks_exact_mut(w).enumerate() {
        stop.check()?;
        let y = y as u32;
        match src.sample_type() {
            SampleType::U8 => mask_row(src.row(y), cpp, channels.clone(), out),
            SampleType::U16 => mask_row(src.row_u16(y), cpp, channels.clone(), out),
            SampleType::F32 => mask_row(src.row_f32(y), cpp, channels.clone(), out),
        }
    }
    Ok(mask)
}

/// 指定したチャネルのいずれかが正の画素を残す。
fn mask_row<T: PartialOrd + From<u8>>(
    row: &[T],
    cpp: usize,
    channels: Range<usize>,
    out: &mut [u8],
) {
    let zero = T::from(0);
    for (pixel, keep) in row.chunks_exact(cpp).zip(out) {
        *keep = u8::from(pixel[channels.clone()].iter().any(|v| *v > zero));
    }
}

/// 行ごとのマスクの内側の連なりと、内側の画素の数。行ごとに中断と期限を確かめる。
fn mask_runs(mask: &[u8], w: usize, h: usize, stop: Stop<'_>) -> Result<(RowRuns, u64)> {
    let mut runs = Vec::with_capacity(h);
    let mut m = 0u64;
    for y in 0..h {
        stop.check()?;
        let row = &mask[y * w..(y + 1) * w];
        let mut out = Vec::new();
        let mut x = 0;
        while x < w {
            if row[x] == 0 {
                x += 1;
                continue;
            }
            let a = x;
            while x < w && row[x] != 0 {
                x += 1;
            }
            out.push((a, x));
            m += (x - a) as u64;
        }
        runs.push(out);
    }
    Ok((runs, m))
}

/// 要素ごとのマスク (マスクの内側の画素の、照合するチャネル `act` は 0xFF、ほかは 0)。長さ h*w*cpp。
/// 行ごとに中断と期限を確かめる。
fn element_mask(
    mask: &[u8],
    w: usize,
    h: usize,
    cpp: usize,
    act: &[usize],
    stop: Stop<'_>,
) -> Result<Vec<u8>> {
    let mut bm = vec![0u8; h * w * cpp];
    for y in 0..h {
        stop.check()?;
        for p in y * w..(y + 1) * w {
            if mask[p] != 0 {
                for &slot in act {
                    bm[p * cpp + slot] = 0xFF;
                }
            }
        }
    }
    Ok(bm)
}

/// 整数のテンプレートの値を画像の並びに展開したもの (長さ h*w*cpp、照合しない位置は 0。`u8` も `u16` で
/// 返す) と、チャネルごとの和と二乗和 (`map` の順)。行ごとに中断と期限を確かめる。
///
/// `map` は画像とテンプレートのチャネルの位置の組 ([`slot_map`])。`prep` は寸法とマスクまで入っていること。
fn int_values<T: IntSample>(
    template: &Image,
    prep: &Prepared,
    map: &[(usize, usize)],
    stop: Stop<'_>,
) -> Result<(Vec<u16>, ChannelSums, ChannelSums)> {
    let (w, h, cpp) = (prep.w, prep.h, prep.cpp);
    let tcpp = template.channels();
    let mut s = [0u64; MAX_C];
    let mut q = [0u64; MAX_C];
    let mut vals = vec![0u16; h * w * cpp];
    for y in 0..h {
        stop.check()?;
        let row = T::row(template, y);
        for x in 0..w {
            if prep.mask[y * w + x] == 0 {
                continue;
            }
            for (k, &(islot, tslot)) in map.iter().enumerate() {
                let v = row[x * tcpp + tslot].get();
                vals[(y * w + x) * cpp + islot] = v as u16;
                s[k] += v;
                q[k] += v * v;
            }
        }
    }
    Ok((vals, s, q))
}

/// `f32` のテンプレートの値を画像の並びに展開したもの (長さ h*w*cpp、照合しない位置は 0) と、統計。
///
/// 1 回目の走査で値とチャネルごとの和を、2 回目で平均を引いた二乗和と二乗和を求める。浮動小数の和は
/// 足す順でビット列が変わるので、どちらも行 → 画素 → チャネルの順に足す。どちらの走査も、行ごとに中断と
/// 期限を確かめる。`map` と `prep` は [`int_values`] と同じ。
fn f32_values(
    template: &Image,
    prep: &Prepared,
    map: &[(usize, usize)],
    stop: Stop<'_>,
) -> Result<(Vec<f32>, TStatsF)> {
    let (w, h, cpp) = (prep.w, prep.h, prep.cpp);
    let (c, m) = (prep.c(), prep.m());
    let tcpp = template.channels();
    let mut vals = vec![0f32; h * w * cpp];
    let mut sum = [0f64; MAX_C];
    for y in 0..h {
        stop.check()?;
        let row = template.row_f32(y as u32);
        for x in 0..w {
            if prep.mask[y * w + x] == 0 {
                continue;
            }
            for (k, &(islot, tslot)) in map.iter().enumerate() {
                let v = row[x * tcpp + tslot];
                vals[(y * w + x) * cpp + islot] = v;
                sum[k] += v as f64;
            }
        }
    }
    let mut mean = [0f64; MAX_C];
    for k in 0..c {
        mean[k] = sum[k] / m as f64;
    }
    let (mut var_sum, mut q_total) = (0f64, 0f64);
    for y in 0..h {
        stop.check()?;
        for p in y * w..(y + 1) * w {
            if prep.mask[p] == 0 {
                continue;
            }
            for (k, &islot) in prep.act.iter().enumerate() {
                let v = vals[p * cpp + islot] as f64;
                var_sum += (v - mean[k]) * (v - mean[k]);
                q_total += v * v;
            }
        }
    }
    let stats = TStatsF {
        c,
        m: m as f64,
        mean,
        var_sum,
        q_total,
    };
    Ok((vals, stats))
}

fn zero_variance() -> Error {
    Error::invalid(
        "the template has zero variance, so zncc is undefined; use ssd, sad or exact for a flat template",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 許容差の整数への換算は、`d / max ≤ tolerance` を満たす最大の d。ちょうど `d / max` なら d、
    /// そのすぐ下なら d - 1、すぐ上なら d。
    #[test]
    fn int_tolerance_is_the_largest_difference_within() {
        for max in [255u64, 65535] {
            assert_eq!(int_tolerance(0.0, max), 0);
            for d in 1..=max {
                let t = d as f64 / max as f64;
                assert_eq!(int_tolerance(t, max), d, "max={max} d={d}");
                assert_eq!(int_tolerance(t.next_down(), max), d - 1, "max={max} d={d}");
                assert_eq!(int_tolerance(t.next_up(), max), d, "max={max} d={d}");
            }
            assert_eq!(int_tolerance(0.6 / max as f64, max), 0);
            assert_eq!(int_tolerance(1.5 / max as f64, max), 1);
            assert_eq!(int_tolerance(1.0, max), max);
            assert_eq!(int_tolerance(7.0, max), max);
            assert_eq!(int_tolerance(f64::INFINITY, max), max);
        }
    }
}
