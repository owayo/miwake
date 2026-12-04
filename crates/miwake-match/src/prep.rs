//! テンプレートを画像のチャネルの並びに合わせて展開し、統計を前計算する。

use miwake_core::{Error, Image, Layout, Result, SampleType};

use crate::metric::Metric;
use crate::score::{MAX_C, TStats, TStatsF};

/// テンプレートの画素数の上限。整数の和と積和が `u64` に収まる範囲。
pub(crate) const MAX_TEMPLATE_PIXELS: u64 = 1 << 26;

/// マスクの指定。
#[derive(Clone, Debug, Default)]
pub enum MaskMode {
    /// テンプレートのアルファが 0 の画素を除く。アルファが無ければマスクなし。
    #[default]
    Alpha,
    /// マスクを使わない。アルファも無視して全画素を照合する。
    Off,
    /// テンプレートと同じ大きさの画像。最初のチャネルが 0 の画素を除く。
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
    pub runs: Vec<Vec<(usize, usize)>>,
    /// 要素ごとのマスク (照合する要素は 0xFF、ほかは 0)。長さ h*w*cpp。すべて照合するなら `None`。
    pub bmask: Option<Vec<u8>>,
    /// テンプレートの値。画像と同じインターリーブで、照合しない位置 (アルファ、マスクの外) は 0。長さ h*w*cpp。
    pub t8: Vec<u8>,
    pub t16: Vec<u16>,
    pub tf: Vec<f32>,
    /// 整数の画像のテンプレートの統計。
    pub ts: TStats,
    /// `f32` の画像のテンプレートの統計。
    pub tsf: TStatsF,
    /// `exact` の許容差 (整数の画像ではサンプルの単位)。
    pub tol_int: u64,
    pub tol_f: f64,
}

impl Prepared {
    /// 照合するチャネルの数。
    pub(crate) fn c(&self) -> usize {
        self.act.len()
    }

    /// 照合する画素の数。
    pub(crate) fn m(&self) -> u64 {
        self.ts.m
    }

    /// 1 行のバイト数ではなく要素数 (w * cpp)。
    pub(crate) fn row_len(&self) -> usize {
        self.w * self.cpp
    }
}

/// 画像のチャネルの位置と、対応するテンプレートのチャネルの位置の組 (画像の位置の昇順)。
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

impl Prepared {
    pub(crate) fn new(
        image: &Image,
        template: &Image,
        mask_mode: &MaskMode,
        metric: Metric,
        tolerance: f64,
    ) -> Result<Prepared> {
        let (w, h) = (template.width() as usize, template.height() as usize);
        if template.width() > image.width() || template.height() > image.height() {
            return Err(Error::invalid(format!(
                "template of {}x{} is larger than the search area of {}x{}",
                template.width(),
                template.height(),
                image.width(),
                image.height()
            )));
        }
        if (w * h) as u64 > MAX_TEMPLATE_PIXELS {
            return Err(Error::LimitExceeded(format!(
                "template of {w}x{h} pixels exceeds the limit of {MAX_TEMPLATE_PIXELS} pixels"
            )));
        }
        let sample = image.sample_type();
        if template.sample_type() != sample {
            return Err(Error::invalid(format!(
                "template sample type {} differs from image sample type {}; convert with depth() first",
                template.sample_type().name(),
                sample.name()
            )));
        }
        if tolerance.is_nan() || tolerance < 0.0 {
            return Err(Error::invalid("tolerance must be non-negative"));
        }
        let map = slot_map(image.layout(), template.layout())?;
        let act: Vec<usize> = map.iter().map(|m| m.0).collect();
        let c = act.len();
        let cpp = image.channels();
        let tcpp = template.channels();

        // マスク
        let mut mask = vec![1u8; w * h];
        match mask_mode {
            MaskMode::Off => {}
            MaskMode::Alpha => {
                if let Some(ai) = template.layout().alpha_index() {
                    for y in 0..h {
                        for x in 0..w {
                            let on = match sample {
                                SampleType::U8 => template.row(y as u32)[x * tcpp + ai] != 0,
                                SampleType::U16 => template.row_u16(y as u32)[x * tcpp + ai] != 0,
                                SampleType::F32 => template.row_f32(y as u32)[x * tcpp + ai] > 0.0,
                            };
                            mask[y * w + x] = on as u8;
                        }
                    }
                }
            }
            MaskMode::Image(mimg) => {
                if mimg.width() as usize != w || mimg.height() as usize != h {
                    return Err(Error::invalid(format!(
                        "mask of {}x{} does not match the template of {w}x{h}",
                        mimg.width(),
                        mimg.height()
                    )));
                }
                let mc = mimg.channels();
                for y in 0..h {
                    for x in 0..w {
                        let on = match mimg.sample_type() {
                            SampleType::U8 => mimg.row(y as u32)[x * mc] != 0,
                            SampleType::U16 => mimg.row_u16(y as u32)[x * mc] != 0,
                            SampleType::F32 => mimg.row_f32(y as u32)[x * mc] > 0.0,
                        };
                        mask[y * w + x] = on as u8;
                    }
                }
            }
        }
        let m = mask.iter().filter(|&&v| v != 0).count() as u64;
        if m == 0 {
            return Err(Error::invalid("the template mask excludes every pixel"));
        }
        let masked = m != (w * h) as u64;

        let runs = (0..h)
            .map(|y| {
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
                }
                out
            })
            .collect();
        let bmask = if masked || c != cpp {
            let mut bm = vec![0u8; h * w * cpp];
            for p in 0..w * h {
                if mask[p] != 0 {
                    for &slot in &act {
                        bm[p * cpp + slot] = 0xFF;
                    }
                }
            }
            Some(bm)
        } else {
            None
        };

        let mut prep = Prepared {
            w,
            h,
            cpp,
            act: act.clone(),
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
                let mut s = [0u64; MAX_C];
                let mut q = [0u64; MAX_C];
                let mut vals = vec![0u16; h * w * cpp];
                for y in 0..h {
                    for x in 0..w {
                        if prep.mask[y * w + x] == 0 {
                            continue;
                        }
                        for (k, &(islot, tslot)) in map.iter().enumerate() {
                            let v = match sample {
                                SampleType::U8 => template.row(y as u32)[x * tcpp + tslot] as u16,
                                _ => template.row_u16(y as u32)[x * tcpp + tslot],
                            };
                            vals[(y * w + x) * cpp + islot] = v;
                            s[k] += v as u64;
                            q[k] += v as u64 * v as u64;
                        }
                    }
                }
                prep.ts = TStats::new(c, m, s, q, sample_max(sample));
                prep.tol_int = (tolerance * sample_max(sample) as f64)
                    .round()
                    .min(u64::MAX as f64) as u64;
                if sample == SampleType::U8 {
                    prep.t8 = vals.iter().map(|&v| v as u8).collect();
                } else {
                    prep.t16 = vals;
                }
                if metric == Metric::Zncc && prep.ts.dt == 0 {
                    return Err(zero_variance());
                }
            }
            SampleType::F32 => {
                let mut vals = vec![0f32; h * w * cpp];
                let mut sum = [0f64; MAX_C];
                for y in 0..h {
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
                for p in 0..w * h {
                    if prep.mask[p] == 0 {
                        continue;
                    }
                    for (k, &islot) in act.iter().enumerate() {
                        let v = vals[p * cpp + islot] as f64;
                        var_sum += (v - mean[k]) * (v - mean[k]);
                        q_total += v * v;
                    }
                }
                prep.tsf = TStatsF {
                    c,
                    m: m as f64,
                    mean,
                    var_sum,
                    q_total,
                };
                prep.tf = vals;
                if metric == Metric::Zncc && (var_sum.is_nan() || var_sum <= 0.0) {
                    return Err(zero_variance());
                }
            }
        }
        Ok(prep)
    }
}

fn zero_variance() -> Error {
    Error::invalid(
        "the template has zero variance, so zncc is undefined; use ssd, sad or exact for a flat template",
    )
}
