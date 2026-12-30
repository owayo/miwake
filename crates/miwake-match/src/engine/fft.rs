//! overlap-save による u8 の積和。2 区画の画像を複素数の実部と虚部に詰める。
//! テンプレートは実数なので、共役を掛けてチャネルを足した後に逆変換すると、
//! 2 区画の積和がそれぞれ実部と虚部に出る。窓が区画からはみ出す部分は捨てる。

mod transform;

#[cfg(test)]
mod tests;

use super::{Counts, Job, MapPart, Mode, Outcome, Sink, Tile, lock, split_map};
use super::{ImageBuf, Layout, Parallelism, PixelFormat, Result, SampleType, parallel};
use crate::score::{AtomicKey, corr_score};
use crate::select::offer_best;
use crate::window::RowSums;
use std::sync::Mutex;
use transform::{Block, LANES, Transform, transpose};

/// テンプレートのスペクトルと全スレッドの複素数配列の合計。
const MAX_BYTES: usize = 96 << 20;

#[derive(Clone, Copy)]
pub(super) struct Plan {
    w: usize,
    h: usize,
    pub windows: u64,
}

impl Plan {
    /// 変換の各段にかかる時間を直接積和の要素数に換算する。
    /// 区画の大きさは固定せず、重なり、端数、テンプレートの変換も含めて最小のものを選ぶ。
    pub fn choose(job: &Job, nx: usize, ny: usize) -> Option<Self> {
        let p = job.prep;
        if !job.metric.is_correlation() || p.sample != SampleType::U8 || p.w * p.h < 128 {
            return None;
        }
        let c = p.c() as f64;
        let mut best = None;
        let mut limit = (nx * ny) as f64;
        for w in (3..=10).map(|k| 1usize << k).filter(|&n| n >= p.w) {
            for h in (3..=10).map(|k| 1usize << k).filter(|&n| n >= p.h) {
                let n = (w * h) as f64;
                let levels = (w * h).ilog2() as f64;
                // 正規化した順変換の 2 ノルム誤差と逆変換の各成分の誤差を合わせて見積もる。
                // 基数 2 の 1 段あたり 32 ε (回転係数、複素積、加減算を含む)。
                // 逆変換の各出力には周波数ごとの積の絶対値の総和が効く。Cauchy-Schwarz
                // と Parseval から、これは入力の 2 ノルムの積以下 (画像は 2 区画分)。
                let product = 255.0 * 255.0 * c * (2.0 * n * p.m() as f64).sqrt();
                let error = (3.0 * levels + 2.0) * 32.0 * f64::EPSILON * product;
                if error >= 0.25 {
                    continue;
                }
                let tiles = nx.div_ceil(w + 1 - p.w) * ny.div_ceil(h + 1 - p.h);
                let transforms = c + (c + 1.0) * tiles.div_ceil(2) as f64;
                let work = 3.0 * n * (levels + 8.0) * transforms;
                let windows = work / (p.row_len() * p.h) as f64;
                if windows < limit {
                    limit = windows;
                    best = Some(Self {
                        w,
                        h,
                        windows: windows.ceil() as u64,
                    });
                }
            }
        }
        best
    }

    fn workers(self, c: usize) -> usize {
        let plane = self.w * self.h * 16;
        (MAX_BYTES - c * plane) / (2 * plane + self.w * size_of::<Block>())
    }

    fn tiles(self, job: &Job, nx: usize, ny: usize) -> Vec<Tile> {
        let dx = self.w + 1 - job.prep.w;
        let dy = self.h + 1 - job.prep.h;
        let mut tiles = Vec::new();
        for ys in (0..ny).step_by(dy) {
            for xs in (0..nx).step_by(dx) {
                tiles.push(Tile {
                    xs,
                    ys,
                    tw: dx.min(nx - xs),
                    th: dy.min(ny - ys),
                    last_top: None,
                });
            }
        }
        tiles
    }

    pub fn run(self, job: &Job, nx: usize, ny: usize) -> Result<Outcome> {
        job.check()?;
        let fft = Fft {
            w: self.w,
            h: self.h,
            x: Transform::new(self.w),
            y: Transform::new(self.h),
        };
        let tiles = self.tiles(job, nx, ny);
        let mut templates = Vec::new();
        // 複数の組で使うときだけ全チャネルのスペクトルを共有する。
        // 1 組ならチャネルごとに上書きできる (1024×1024 の RGB で 32 MiB 節約)。
        if tiles.len() > 2 {
            let mut line = vec![Block::default(); self.w];
            for &slot in &job.prep.act {
                let mut plane = fft.plane();
                fft.forward(job, slot, None, &mut line, &mut plane)?;
                templates.push(plane);
            }
        }
        let mut map = if job.mode == Mode::Map {
            Some(ImageBuf::new(
                nx as u32,
                ny as u32,
                PixelFormat::new(SampleType::F32, Layout::Gray),
            )?)
        } else {
            None
        };
        let mut view = map.as_mut().map(ImageBuf::typed_mut::<f32>).transpose()?;
        let parts = view
            .as_mut()
            .map(|v| split_map(v.samples_mut(), nx, &tiles));
        let parts = parts
            .into_iter()
            .flatten()
            .chain(std::iter::repeat_with(|| MapPart::Off));
        let queue = Mutex::new(tiles.iter().copied().zip(parts));
        let workers = self
            .workers(job.prep.c())
            // マスク付きの窓の和は 1 区画あたり最大 8 MiB の累積和を別に使う。
            // 2 区画ずつ扱うため、同時に使う領域を 4 区画分に抑える。
            .min(if job.prep.masked { 2 } else { usize::MAX })
            .min(tiles.len().div_ceil(2))
            .min(parallel::thread_count_hint(Parallelism::Auto));
        let bar = AtomicKey::new(job.thr_key.unwrap_or(f64::NEG_INFINITY));
        let results = Mutex::new(Vec::new());
        parallel::assist(workers.saturating_sub(1), || {
            let mut work = Workspace {
                line: vec![Block::default(); self.w],
                image: fft.plane(),
                product: fft.plane(),
                sums: [RowSums::default(), RowSums::default()],
            };
            loop {
                let (first, second) = {
                    let mut queue = lock(&queue);
                    let Some(first) = queue.next() else { break };
                    (first, queue.next())
                };
                let result = fft.pair(job, &bar, &templates, &mut work, first, second);
                let failed = result.is_err();
                lock(&results).push(result);
                if failed {
                    break;
                }
            }
        });
        job.check()?;
        let mut best = None;
        let mut cands = job.mode.candidates();
        let positions = (nx * ny) as u64;
        let mut counts = Counts {
            positions,
            evaluated: positions,
            simd: Some(job.kernels.level),
            ..Counts::default()
        };
        for result in lock(&results).drain(..) {
            for out in result? {
                counts.candidates += out.counts.candidates;
                if job.mode == Mode::Best {
                    for cand in out.cands {
                        offer_best(&mut best, cand);
                    }
                } else {
                    cands.merge(out.cands, job.stop)?;
                }
            }
        }
        Ok(Outcome {
            map,
            counts,
            cands: if job.mode == Mode::Best {
                best.into_iter().collect()
            } else {
                cands.into_vec()
            },
        })
    }
}

struct Workspace {
    line: Vec<Block>,
    image: Vec<Block>,
    product: Vec<Block>,
    sums: [RowSums; 2],
}

struct Fft {
    w: usize,
    h: usize,
    x: Transform,
    y: Transform,
}

impl Fft {
    fn plane(&self) -> Vec<Block> {
        vec![Block::default(); self.w * self.h / LANES]
    }

    /// 画像の 2 区画 (末尾では 1 区画も可)、またはテンプレートを読み、右と下を 0 で埋める。
    /// 行方向の変換の直後に転置し、列方向も連続した領域で変換する。
    fn forward(
        &self,
        job: &Job,
        slot: usize,
        tiles: Option<(Tile, Option<Tile>)>,
        line: &mut [Block],
        plane: &mut [Block],
    ) -> Result<()> {
        let p = job.prep;
        let row = |t: Tile, y: usize| {
            if y >= t.th + p.h - 1 {
                return &[][..];
            }
            &job.img.row((t.ys + y) as u32)[t.xs * p.cpp..(t.xs + t.tw + p.w - 1) * p.cpp]
        };
        let height = tiles.map_or(p.h, |(a, b)| a.th.max(b.map_or(0, |t| t.th)) + p.h - 1);
        for y in (0..height).step_by(LANES) {
            job.check()?;
            line.fill(Block::default());
            for j in 0..LANES {
                let (a, b) = match tiles {
                    Some((first, second)) => {
                        (row(first, y + j), second.map_or(&[][..], |t| row(t, y + j)))
                    }
                    None if y + j < p.h => (
                        &p.t8[(y + j) * p.row_len()..(y + j + 1) * p.row_len()],
                        &[][..],
                    ),
                    None => break,
                };
                for (dst, px) in line.iter_mut().zip(a.chunks_exact(p.cpp)) {
                    dst.re[j] = f64::from(px[slot]);
                }
                for (dst, px) in line.iter_mut().zip(b.chunks_exact(p.cpp)) {
                    dst.im[j] = f64::from(px[slot]);
                }
            }
            self.x.apply::<false>(line, &job.kernels);
            for (src, dst) in line
                .as_chunks::<LANES>()
                .0
                .iter()
                .zip(plane.chunks_exact_mut(self.h))
            {
                transpose(src, dst[y..].first_chunk_mut().unwrap());
            }
        }
        for col in plane.chunks_exact_mut(self.h) {
            job.check()?;
            // 下の余白には前の区画の結果が残ることがある。0 の行の横変換は省く。
            col[height..].fill(Block::default());
            self.y.apply::<false>(col, &job.kernels);
        }
        Ok(())
    }

    fn pair(
        &self,
        job: &Job,
        bar: &AtomicKey,
        templates: &[Vec<Block>],
        work: &mut Workspace,
        first: (Tile, MapPart<'_>),
        second: Option<(Tile, MapPart<'_>)>,
    ) -> Result<Vec<super::TileOut>> {
        let p = job.prep;
        let tiles = (first.0, second.as_ref().map(|item| item.0));
        let mut single = templates.is_empty().then(|| self.plane());
        for (k, &slot) in p.act.iter().enumerate() {
            let template = if let Some(plane) = &mut single {
                self.forward(job, slot, None, &mut work.line, plane)?;
                &*plane
            } else {
                &templates[k]
            };
            self.forward(job, slot, Some(tiles), &mut work.line, &mut work.image)?;
            job.check()?;
            job.kernels.vectorize(|| {
                for ((out, a), b) in work.product.iter_mut().zip(&work.image).zip(template) {
                    for j in 0..LANES {
                        let re = a.re[j] * b.re[j] + a.im[j] * b.im[j];
                        let im = a.im[j] * b.re[j] - a.re[j] * b.im[j];
                        if k == 0 {
                            out.re[j] = re;
                            out.im[j] = im;
                        } else {
                            out.re[j] += re;
                            out.im[j] += im;
                        }
                    }
                }
            });
        }
        drop(single);
        for col in work.product.chunks_exact_mut(self.h) {
            job.check()?;
            self.y.apply::<true>(col, &job.kernels);
        }
        let mut outputs: Vec<_> = std::iter::once(first)
            .chain(second)
            .zip(&mut work.sums)
            .map(|((t, part), sums)| {
                sums.start::<u8>(job.img, p, t.xs, t.ys, t.tw);
                (t, Sink::new(job, bar, t, part), sums)
            })
            .collect();
        let scale = 1.0 / (self.w * self.h) as f64;
        let height = tiles.0.th.max(tiles.1.map_or(0, |t| t.th));
        for y in (0..height).step_by(LANES) {
            job.check()?;
            for (src, dst) in work
                .product
                .chunks_exact(self.h)
                .zip(work.line.as_chunks_mut::<LANES>().0)
            {
                transpose(src[y..].first_chunk().unwrap(), dst);
            }
            self.x.apply::<true>(&mut work.line, &job.kernels);
            for (idx, (t, sink, sums)) in outputs.iter_mut().enumerate() {
                for yy in y..(y + LANES).min(t.th) {
                    job.check()?;
                    sums.row::<u8>(job.img, p, t.ys + yy, &job.kernels);
                    for (x, v) in work.line[..t.tw].iter().enumerate() {
                        let value = if idx == 0 { v.re[yy - y] } else { v.im[yy - y] };
                        let dot = (value * scale + 0.5) as u64;
                        let (s, q) = sums.at(p.c(), x);
                        sink.put(
                            t.xs + x,
                            t.ys + yy,
                            corr_score(job.metric, dot, &s, q, &p.ts),
                        );
                    }
                }
            }
        }
        Ok(outputs
            .into_iter()
            .map(|(tile, sink, _)| sink.finish(tile, Counts::default()))
            .collect())
    }
}
