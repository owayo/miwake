//! 基準実装。全位置のスコアを定義どおりに計算する。高速な経路はすべて、これと同じ結果を返す。
//!
//! 速さは考えない。読みやすさと、高速な経路と計算の工夫を共有しないことを優先する。

use miwake_core::{Image, SampleType};

use crate::metric::Metric;
use crate::prep::Prepared;
use crate::score::{
    MAX_C, WStatsF, corr_score, float_score, mean_square, mean_square_float, pixel_rms_score,
    pixel_score, sad_score,
};
use crate::select::Tie;

/// 位置 (x, y) のスコア。
pub(crate) fn score_at(img: &Image, prep: &Prepared, metric: Metric, x: usize, y: usize) -> f64 {
    let metric = prep.resolve_metric(metric);
    match prep.sample {
        SampleType::U8 | SampleType::U16 => int_score_at(img, prep, metric, x, y),
        SampleType::F32 => float_score(
            metric,
            &float_stats_at(img, prep, x, y),
            &prep.tsf,
            prep.tol_f,
        ),
    }
}

fn int_value(img: &Image, sample: SampleType, x: usize, y: usize, cpp: usize, slot: usize) -> u64 {
    match sample {
        SampleType::U8 => img.row(y as u32)[x * cpp + slot] as u64,
        _ => img.row_u16(y as u32)[x * cpp + slot] as u64,
    }
}

fn tpl_value(prep: &Prepared, px: usize, slot: usize) -> u64 {
    match prep.sample {
        SampleType::U8 => prep.t8[px * prep.cpp + slot] as u64,
        _ => prep.t16[px * prep.cpp + slot] as u64,
    }
}

fn int_score_at(img: &Image, prep: &Prepared, metric: Metric, x0: usize, y0: usize) -> f64 {
    let mut p = 0u64;
    let mut s = [0u64; MAX_C];
    let mut q = 0u64;
    let mut sad = 0u64;
    let mut ssd = 0u64;
    let mut max_abs = 0u64;
    for ty in 0..prep.h {
        for tx in 0..prep.w {
            let px = ty * prep.w + tx;
            if prep.mask[px] == 0 {
                continue;
            }
            for (k, &slot) in prep.act.iter().enumerate() {
                let iv = int_value(img, prep.sample, x0 + tx, y0 + ty, prep.cpp, slot);
                let tv = tpl_value(prep, px, slot);
                p += iv * tv;
                s[k] += iv;
                q += iv * iv;
                let d = iv.abs_diff(tv);
                sad += d;
                ssd += d * d;
                max_abs = max_abs.max(d);
            }
        }
    }
    match metric {
        Metric::Pixel => pixel_score(max_abs, prep.ts.max),
        Metric::PixelRms => pixel_rms_score(max_abs, ssd, &prep.ts),
        Metric::Sad | Metric::SadNormed => sad_score(metric, sad, &prep.ts),
        Metric::Exact => {
            if max_abs <= prep.tol_int {
                1.0
            } else {
                0.0
            }
        }
        _ => corr_score(metric, p, &s, q, &prep.ts),
    }
}

/// 位置 (x, y) の、差の二乗の平均。`pixel` と `pixel_rms` でスコアが同じ位置の順を決める
/// ([`crate::select::Cand::tie`])。マスクの内側の画素の、照合するチャネルだけを数える。
pub(crate) fn mean_square_at(img: &Image, prep: &Prepared, x0: usize, y0: usize) -> Tie {
    if prep.sample == SampleType::F32 {
        return mean_square_float(float_stats_at(img, prep, x0, y0).ssd, &prep.tsf);
    }
    let mut ssd = 0u64;
    for ty in 0..prep.h {
        for tx in 0..prep.w {
            let px = ty * prep.w + tx;
            if prep.mask[px] == 0 {
                continue;
            }
            for &slot in &prep.act {
                let iv = int_value(img, prep.sample, x0 + tx, y0 + ty, prep.cpp, slot);
                let d = iv.abs_diff(tpl_value(prep, px, slot));
                ssd += d * d;
            }
        }
    }
    mean_square(ssd, &prep.ts)
}

/// `f32` の画像の 1 位置の全統計。直接計算では `ssd`・`ccorr`・`sad` 以外の指標で使う。
pub(crate) fn float_stats_at(img: &Image, prep: &Prepared, x0: usize, y0: usize) -> WStatsF {
    let c = prep.c();
    let mut mean = [0f64; MAX_C];
    for ty in 0..prep.h {
        let row = img.row_f32((y0 + ty) as u32);
        for tx in 0..prep.w {
            if prep.mask[ty * prep.w + tx] == 0 {
                continue;
            }
            for (k, &slot) in prep.act.iter().enumerate() {
                mean[k] += row[(x0 + tx) * prep.cpp + slot] as f64;
            }
        }
    }
    for v in mean.iter_mut().take(c) {
        *v /= prep.tsf.m;
    }
    let mut w = WStatsF::default();
    for ty in 0..prep.h {
        let row = img.row_f32((y0 + ty) as u32);
        for tx in 0..prep.w {
            let px = ty * prep.w + tx;
            if prep.mask[px] == 0 {
                continue;
            }
            for (k, &slot) in prep.act.iter().enumerate() {
                let iv = row[(x0 + tx) * prep.cpp + slot] as f64;
                let tv = prep.tf[px * prep.cpp + slot] as f64;
                w.p += iv * tv;
                w.a += (iv - mean[k]) * (tv - prep.tsf.mean[k]);
                w.var_sum += (iv - mean[k]) * (iv - mean[k]);
                w.q_total += iv * iv;
                w.ssd += (iv - tv) * (iv - tv);
                let d = (iv - tv).abs();
                w.sad += d;
                if d > w.max_abs || d.is_nan() {
                    w.max_abs = if d.is_nan() { f64::INFINITY } else { d };
                }
            }
        }
    }
    w
}

/// 全位置のスコア (行優先、幅は `img.width() - w + 1`)。試験の正解に使う。
#[cfg(test)]
pub(crate) fn score_map(img: &Image, prep: &Prepared, metric: Metric) -> Vec<f64> {
    let nx = img.width() as usize - prep.w + 1;
    let ny = img.height() as usize - prep.h + 1;
    let mut out = Vec::with_capacity(nx * ny);
    for y in 0..ny {
        for x in 0..nx {
            out.push(score_at(img, prep, metric, x, y));
        }
    }
    out
}
