//! 横に並ぶ `f32` の窓を同時に評価する。各レーンは 1 位置を担当し、
//! 窓の中では基準実装と同じく行、列、チャネルの順で `f64` に足す。

use std::array::from_fn;

use super::{Job, Metric, Result, Route, Tile};
use crate::score::{MAX_C, WStatsF};

pub(super) const LANES: usize = 16;
type Lanes = [f64; LANES];

/// 照合する要素と、窓の左上から画像の要素までの距離。
struct Tap {
    value: f64,
    offset: u32,
    channel: u8,
}

pub(super) struct Planes {
    data: Vec<f32>,
    width: usize,
    taps: Vec<Tap>,
}

impl Planes {
    pub(super) fn new(job: &Job, tile: Tile) -> Result<Option<Self>> {
        let p = job.prep;
        if job.route != Route::Direct || tile.tw < LANES || job.batch_width() < LANES {
            return Ok(None);
        }
        let width = tile.tw + p.w - 1;
        let height = tile.th + p.h - 1;
        let area = width * height;
        // 作業領域はスレッドあたり画像とテンプレートに各 4 MiB まで。
        // 非有限値があると、演算の実装により NaN のビット列が変わり得る。
        if area * p.c() > 1 << 20 || p.m() * p.c() as u64 > 1 << 18 || !p.tsf.q_total.is_finite() {
            return Ok(None);
        }

        // 照合するチャネルごとに、タイルの窓が読む範囲だけを連続させる。
        let mut data = Vec::with_capacity(area * p.c());
        for &slot in &p.act {
            for yy in 0..height {
                job.check()?;
                let row = job.img.row_f32((tile.ys + yy) as u32);
                for xx in tile.xs..tile.xs + width {
                    let value = row[xx * p.cpp + slot];
                    if !value.is_finite() {
                        return Ok(None);
                    }
                    data.push(value);
                }
            }
        }
        let mut taps = Vec::with_capacity(p.m() as usize * p.c());
        for (ty, runs) in p.runs.iter().enumerate() {
            job.check()?;
            for &(start, end) in runs {
                for tx in start..end {
                    for (k, &slot) in p.act.iter().enumerate() {
                        taps.push(Tap {
                            value: p.tf[(ty * p.w + tx) * p.cpp + slot] as f64,
                            offset: (k * area + ty * width + tx) as u32,
                            channel: k as u8,
                        });
                    }
                }
            }
        }
        Ok(Some(Self { data, width, taps }))
    }

    #[inline(always)]
    fn visit(&self, base: usize, mut add: impl FnMut(Lanes, f64, usize)) {
        for tap in &self.taps {
            let start = base + tap.offset as usize;
            let values = &self.data[start..start + LANES];
            add(
                from_fn(|i| values[i] as f64),
                tap.value,
                tap.channel as usize,
            );
        }
    }

    pub(super) fn stats(&self, job: &Job, x: usize, y: usize) -> [WStatsF; LANES] {
        let base = y * self.width + x;
        let mut out = [WStatsF::default(); LANES];
        job.kernels
            .vectorize(|| self.accumulate(job, base, &mut out));
        out
    }

    #[inline(always)]
    fn accumulate(&self, job: &Job, base: usize, out: &mut [WStatsF; LANES]) {
        let mut a = [0.0; LANES];
        let mut b = [0.0; LANES];
        match job.metric {
            Metric::Zncc | Metric::Ccoeff => {
                let t = &job.prep.tsf;
                let mut mean = [[0.0; LANES]; MAX_C];
                if t.c == 1 {
                    // グレーはチャネルの添字を介さず、和をレジスタに保つ。
                    self.visit(base, |v, _, _| {
                        mean[0] = from_fn(|i| mean[0][i] + v[i]);
                    });
                } else {
                    self.visit(base, |v, _, k| {
                        mean[k] = from_fn(|i| mean[k][i] + v[i]);
                    });
                }
                for m in &mut mean[..t.c] {
                    *m = from_fn(|i| m[i] / t.m);
                }
                self.visit(base, |v, tv, k| {
                    let d: Lanes = from_fn(|i| v[i] - mean[k][i]);
                    let dt = tv - t.mean[k];
                    a = from_fn(|i| a[i] + d[i] * dt);
                    if job.metric == Metric::Zncc {
                        b = from_fn(|i| b[i] + d[i] * d[i]);
                    }
                });
                for i in 0..LANES {
                    out[i].a = a[i];
                    out[i].var_sum = b[i];
                }
            }
            Metric::Ncc | Metric::Ccorr => {
                self.visit(base, |v, tv, _| {
                    a = from_fn(|i| a[i] + v[i] * tv);
                    if job.metric == Metric::Ncc {
                        b = from_fn(|i| b[i] + v[i] * v[i]);
                    }
                });
                for i in 0..LANES {
                    out[i].p = a[i];
                    out[i].q_total = b[i];
                }
            }
            Metric::Ssd | Metric::SsdNormed => {
                self.visit(base, |v, tv, _| {
                    let d: Lanes = from_fn(|i| v[i] - tv);
                    a = from_fn(|i| a[i] + d[i] * d[i]);
                    if job.metric == Metric::SsdNormed {
                        b = from_fn(|i| b[i] + v[i] * v[i]);
                    }
                });
                for i in 0..LANES {
                    out[i].ssd = a[i];
                    out[i].q_total = b[i];
                }
            }
            Metric::Sad | Metric::SadNormed => {
                self.visit(base, |v, tv, _| {
                    a = from_fn(|i| a[i] + (v[i] - tv).abs());
                });
                for i in 0..LANES {
                    out[i].sad = a[i];
                }
            }
            Metric::Pixel | Metric::PixelRms | Metric::Exact => {
                self.visit(base, |v, tv, _| {
                    let d: Lanes = from_fn(|i| (v[i] - tv).abs());
                    a = from_fn(|i| if d[i] > a[i] { d[i] } else { a[i] });
                    if job.metric != Metric::Exact {
                        b = from_fn(|i| b[i] + d[i] * d[i]);
                    }
                });
                for i in 0..LANES {
                    out[i].max_abs = a[i];
                    out[i].ssd = b[i];
                }
            }
            Metric::Auto => unreachable!("auto metric must be resolved"),
        }
    }
}
