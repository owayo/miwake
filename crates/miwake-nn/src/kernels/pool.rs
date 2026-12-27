//! 2 次元のプーリング (NCHW)。埋め草の位置は窓に含めない (最大値の候補にも、平均の分母にもならない)。

use miwake_core::{Execution, Result, parallel};

use super::Kernel;
use crate::op::{Pool2d, PoolKind};

/// 和 `sum` を数 `count` で割った平均。NaN になる結果は、符号と中身を決めた quiet NaN
/// (`0x7fc00000`) にする。
///
/// NaN を含む窓や、正と負の無限大がある窓の和は NaN になる。NaN どうしを足したときに、どちらの
/// NaN の符号と中身が残るかは、命令の被演算子の並びで決まり、同じ式でも経路 (1 つずつ足すか、
/// 並べて足すか) で変わりうる。出力する NaN を 1 つに決めて、経路によらず同じビット列にする。
#[inline(always)]
fn mean(sum: f32, count: f32) -> f32 {
    let v = sum / count;
    if v.is_nan() {
        f32::from_bits(0x7fc0_0000)
    } else {
        v
    }
}

/// プーリングの 1 枚 (1 チャネル) の計算に要るもの。
struct Plane<'a> {
    kind: PoolKind,
    src: &'a [f32],
    h: usize,
    w: usize,
    p: &'a Pool2d,
    oh: usize,
    ow: usize,
}

impl Plane<'_> {
    /// 1 つの出力を定義どおりに計算する。
    #[inline(always)]
    fn point(&self, oy: usize, ox: usize) -> f32 {
        let p = self.p;
        let mut best = f32::NEG_INFINITY;
        let mut sum = 0.0f32;
        let mut count = 0u32;
        for ky in 0..p.kernel[0] {
            let iy = (oy * p.stride[0] + ky).wrapping_sub(p.pad[0]);
            if iy >= self.h {
                continue;
            }
            for kx in 0..p.kernel[1] {
                let ix = (ox * p.stride[1] + kx).wrapping_sub(p.pad[1]);
                if ix >= self.w {
                    continue;
                }
                let v = self.src[iy * self.w + ix];
                if v > best {
                    best = v;
                }
                sum += v;
                count += 1;
            }
        }
        match self.kind {
            PoolKind::Max => best,
            // 埋め草は窓より小さいので、count は 1 以上
            PoolKind::Avg => mean(sum, count as f32),
        }
    }

    fn reference(&self, dst: &mut [f32]) {
        for oy in 0..self.oh {
            for ox in 0..self.ow {
                dst[oy * self.ow + ox] = self.point(oy, ox);
            }
        }
    }

    /// 2×2、ストライド 1、右と下に 1 画素の埋め草がある最大プーリング。
    /// 内側は隣り合う 2 行から `point` と同じ順で比較し、結果だけを 1 回書く。
    #[inline(always)]
    fn max_2x2(&self, dst: &mut [f32]) {
        let w = self.w;
        debug_assert_eq!((self.oh, self.ow), (self.h, w));
        for (oy, row) in dst.chunks_exact_mut(w).enumerate() {
            if oy + 1 == self.h {
                for (ox, out) in row.iter_mut().enumerate() {
                    *out = self.point(oy, ox);
                }
                return;
            }
            let (top, bottom) = self.src[oy * w..(oy + 2) * w].split_at(w);
            for (ox, out) in row[..w - 1].iter_mut().enumerate() {
                let mut best = f32::NEG_INFINITY;
                for v in [top[ox], top[ox + 1], bottom[ox], bottom[ox + 1]] {
                    if v > best {
                        best = v;
                    }
                }
                *out = best;
            }
            row[w - 1] = self.point(oy, w - 1);
        }
    }

    /// `max_2x2` 以外は、横の内側 (窓のすべての列が入力の中にある出力) を窓の位置 `(ky, kx)` ごとに
    /// 計算する。1 つの出力が窓を見る順は `point` と同じ `(ky, kx)` の順なので、最大値の同値の扱いも
    /// 平均の足す順も変わらない。端は `point`。
    #[inline(always)]
    fn fast(&self, dst: &mut [f32]) {
        let p = self.p;
        if self.kind == PoolKind::Max
            && p.kernel == [2, 2]
            && p.stride == [1, 1]
            && p.pad == [0, 0, 1, 1]
        {
            self.max_2x2(dst);
            return;
        }
        let [kh, kw] = p.kernel;
        let [sy, sx] = p.stride;
        let (top, left) = (p.pad[0], p.pad[1]);
        // ox·sx >= left かつ ox·sx + kw - 1 - left < w となる ox の範囲 [lo, hi)
        let lo = left.div_ceil(sx).min(self.ow);
        let hi = if self.w + left >= kw {
            ((self.w + left - kw) / sx + 1).min(self.ow)
        } else {
            0
        }
        .max(lo);
        for oy in 0..self.oh {
            let row = &mut dst[oy * self.ow..(oy + 1) * self.ow];
            for (ox, v) in row.iter_mut().enumerate().take(lo) {
                *v = self.point(oy, ox);
            }
            for (ox, v) in row.iter_mut().enumerate().skip(hi) {
                *v = self.point(oy, ox);
            }
            let inner = &mut row[lo..hi];
            if inner.is_empty() {
                continue;
            }
            inner.fill(match self.kind {
                PoolKind::Max => f32::NEG_INFINITY,
                PoolKind::Avg => 0.0,
            });
            let mut rows = 0u32;
            for ky in 0..kh {
                let iy = (oy * sy + ky).wrapping_sub(top);
                if iy >= self.h {
                    continue;
                }
                rows += 1;
                let line = &self.src[iy * self.w..(iy + 1) * self.w];
                for kx in 0..kw {
                    // 内側の最初の出力が読む列。内側の出力はここから sx おきに読む
                    let first = lo * sx + kx - left;
                    let taps = &line[first..first + (inner.len() - 1) * sx + 1];
                    // 横のストライドが 1 なら、連続した列をそのまま読む (ベクトルにしやすい)
                    match (self.kind, sx) {
                        (PoolKind::Max, 1) => fold_max(inner, taps.iter()),
                        (PoolKind::Max, _) => fold_max(inner, taps.iter().step_by(sx)),
                        (PoolKind::Avg, 1) => fold_sum(inner, taps.iter()),
                        (PoolKind::Avg, _) => fold_sum(inner, taps.iter().step_by(sx)),
                    }
                }
            }
            if self.kind == PoolKind::Avg {
                // 内側の出力は、入力の中にある行の数 × 窓の幅の位置を足している
                let count = (rows * kw as u32) as f32;
                for sum in inner.iter_mut() {
                    *sum = mean(*sum, count);
                }
            }
        }
    }
}

/// それまでの最大 `best` を、`v > best` のときだけ `v` で置き換える (同じ値、-0 と +0、NaN では
/// 先のまま)。
#[inline(always)]
fn fold_max<'a>(best: &mut [f32], taps: impl Iterator<Item = &'a f32>) {
    for (b, &v) in best.iter_mut().zip(taps) {
        *b = if v > *b { v } else { *b };
    }
}

/// それまでの和 `sums` に足す。
#[inline(always)]
fn fold_sum<'a>(sums: &mut [f32], taps: impl Iterator<Item = &'a f32>) {
    for (s, &v) in sums.iter_mut().zip(taps) {
        *s += v;
    }
}

/// 最大値は、窓を `(ky, kx)` の順に見て、それまでの最大より大きい値で置き換える (同じ値なら先のまま)。
/// 平均は、同じ順に足した和を、入力の中にある位置の数で割る (NaN になる結果は [`mean`] の NaN)。
pub(crate) fn pool2d(
    kind: PoolKind,
    x: &[f32],
    x_shape: [usize; 4],
    p: &Pool2d,
    out: &mut [f32],
    out_shape: [usize; 4],
    execution: &Execution,
    kernel: Kernel,
) -> Result<()> {
    let [_, _, h, w] = x_shape;
    let [_, _, oh, ow] = out_shape;
    let size = oh * ow;
    if size == 0 {
        return Ok(());
    }
    let task = |idx: usize, dst: &mut [f32]| -> Result<()> {
        execution.check()?;
        let plane = Plane {
            kind,
            src: &x[idx * h * w..(idx + 1) * h * w],
            h,
            w,
            p,
            oh,
            ow,
        };
        match kernel {
            Kernel::Reference => plane.reference(dst),
            Kernel::Fast { avx2 } => fast_plane(&plane, dst, avx2),
        }
        Ok(())
    };
    parallel::try_for_each_chunk_mut(kernel.parallelism(execution), out, size, task)
}

fn fast_plane(plane: &Plane<'_>, dst: &mut [f32], avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: avx2 は Kernel::fast が CPU の対応を確かめたときだけ真になる。
        unsafe { fast_plane_avx2(plane, dst) };
        return;
    }
    let _ = avx2;
    plane.fast(dst);
}

/// 同じ計算を AVX2 の命令でコンパイルしたもの (行の走査が 8 要素ずつになる)。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fast_plane_avx2(plane: &Plane<'_>, dst: &mut [f32]) {
    plane.fast(dst);
}

/// 同時に足す面の数 ([`global_avg_pool2d`])。
const PLANES: usize = 8;

/// 入力に含まれる埋め草も含め、各面を行優先で足す。並列にするのは面の間だけ。
///
/// 1 つの面の和は前から順に足すので、足し算が 1 本の鎖になる。速い経路は [`PLANES`] 面の鎖を並べて
/// 進める (面ごとの足す順は変わらない)。NaN になる平均は [`mean`] の NaN。
pub(crate) fn global_avg_pool2d(
    x: &[f32],
    out: &mut [f32],
    execution: &Execution,
    kernel: Kernel,
) -> Result<()> {
    if out.is_empty() {
        return Ok(());
    }
    let size = x.len() / out.len();
    let plane_mean = |plane: &[f32]| mean(plane.iter().fold(0.0, |sum, &v| sum + v), size as f32);
    parallel::try_for_each_chunk_mut(kernel.parallelism(execution), out, PLANES, |g, dst| {
        execution.check()?;
        let planes = &x[g * PLANES * size..][..dst.len() * size];
        if kernel == Kernel::Reference || dst.len() != PLANES || size == 0 {
            for (o, plane) in dst.iter_mut().zip(planes.chunks_exact(size.max(1))) {
                *o = plane_mean(plane);
            }
            return Ok(());
        }
        let mut sums = [0.0f32; PLANES];
        let rows: [&[f32]; PLANES] = std::array::from_fn(|p| &planes[p * size..(p + 1) * size]);
        for i in 0..size {
            for (sum, row) in sums.iter_mut().zip(&rows) {
                *sum += row[i];
            }
        }
        for (o, sum) in dst.iter_mut().zip(sums) {
            *o = mean(sum, size as f32);
        }
        Ok(())
    })
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn global_mean_includes_every_right_padding_pixel() {
        for width in [2, 8, 16] {
            let mut x = vec![-1.0; 4 * width];
            for (row, pixels) in
                x.chunks_exact_mut(width)
                    .zip([[2.0, 0.0], [1.0, 3.0], [8.0, 2.0], [4.0, 2.0]])
            {
                row[..2].copy_from_slice(&pixels);
            }
            let mut out = [0.0; 2];
            global_avg_pool2d(&x, &mut out, &Execution::default(), Kernel::Reference).unwrap();
            let padding = (2 * (width - 2)) as f32;
            assert_eq!(
                out,
                [6.0, 16.0].map(|sum| (sum - padding) / (2 * width) as f32)
            );
        }
    }

    fn run(kind: PoolKind, x: &[f32], xs: [usize; 4], p: &Pool2d, os: [usize; 4]) -> Vec<f32> {
        let mut out = vec![f32::NAN; os.iter().product()];
        pool2d(
            kind,
            x,
            xs,
            p,
            &mut out,
            os,
            &Execution::default(),
            Kernel::Reference,
        )
        .unwrap();
        out
    }

    /// 速い経路 (内側を行ごとにまとめる) が、窓・ストライド・埋め草・大きさによらず、定義どおりの
    /// 計算と同じビット列を返す。同じ値、-0 と +0、NaN、無限大を混ぜる。
    #[test]
    fn fast_paths_match_the_definition_bit_for_bit() {
        use crate::kernels::testutil::{fast_kernels, lcg, same_bits};

        // (H, W, 窓 [縦, 横], ストライド, 埋め草 [上, 左, 下, 右])
        let cases = [
            (9, 41, [2, 2], [1, 1], [0, 0, 1, 1]),
            (1, 1, [2, 2], [1, 1], [0, 0, 1, 1]),
            (1, 19, [2, 2], [1, 1], [0, 0, 1, 1]),
            (7, 1, [2, 2], [1, 1], [0, 0, 1, 1]),
            (4, 17, [2, 2], [1, 1], [1, 1, 0, 0]),
            (5, 17, [2, 2], [2, 2], [0, 0, 1, 1]),
            (9, 40, [2, 2], [2, 2], [0, 0, 0, 0]),
            (7, 33, [3, 3], [1, 1], [1, 1, 1, 1]),
            (7, 35, [3, 3], [2, 2], [1, 1, 1, 1]),
            (3, 80, [3, 2], [3, 2], [0, 0, 0, 0]),
            (5, 19, [3, 5], [1, 2], [2, 4, 0, 1]),
            (4, 3, [3, 3], [1, 1], [2, 2, 2, 2]),
            (1, 1, [1, 1], [1, 1], [0, 0, 0, 0]),
            (6, 70, [2, 7], [1, 1], [1, 3, 0, 3]),
        ];
        let out_dim =
            |size: usize, a: usize, b: usize, k: usize, s: usize| (size + a + b - k) / s + 1;
        let specials = [
            0.0,
            -0.0,
            1.5,
            1.5,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -2.25,
        ];
        for (i, &(h, w, kernel, stride, pad)) in cases.iter().enumerate() {
            let planes = 3;
            let mut x = lcg(40 + i as u32, planes * h * w);
            // 2 枚目には特別な値を散らし、3 枚目は 0 の符号と同じ値だけにする
            for (j, v) in x[h * w..2 * h * w].iter_mut().enumerate() {
                if j % 3 == 0 {
                    *v = specials[(j / 3) % specials.len()];
                }
            }
            for (j, v) in x[2 * h * w..].iter_mut().enumerate() {
                *v = [0.0, -0.0, -0.0, 0.0, 1.0, 1.0][j % 6];
            }
            let p = Pool2d {
                kernel,
                stride,
                pad,
            };
            let oh = out_dim(h, pad[0], pad[2], kernel[0], stride[0]);
            let ow = out_dim(w, pad[1], pad[3], kernel[1], stride[1]);
            let (xs, os) = ([1, planes, h, w], [1, planes, oh, ow]);
            for kind in [PoolKind::Max, PoolKind::Avg] {
                let want = run(kind, &x, xs, &p, os);
                for fast in fast_kernels() {
                    for parallelism in [
                        miwake_core::Parallelism::Auto,
                        miwake_core::Parallelism::Serial,
                    ] {
                        let execution = Execution {
                            parallelism,
                            ..Execution::default()
                        };
                        let mut got = vec![f32::NAN; want.len()];
                        pool2d(kind, &x, xs, &p, &mut got, os, &execution, fast).unwrap();
                        // 平均が NaN になる窓 (NaN、無限大どうしの和) も、同じビット列
                        let same = same_bits(&got, &want);
                        assert!(same, "case {i} {kind:?} {fast:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn max_2x2_skips_nan_and_keeps_the_first_equal_value() {
        use crate::kernels::testutil::{fast_kernels, same_bits};

        // 特殊値の全組み合わせを 2×2 の窓に並べる。全て NaN なら負の無限大、
        // 最大値が 0 なら最初に出た 0 の符号が残る。右端と最終行も比較する。
        let values = [f32::NAN, f32::NEG_INFINITY, -0.0, 0.0, f32::INFINITY];
        let planes = values.len().pow(4);
        let mut x = vec![0.0; planes * 4];
        for (mut index, window) in x.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            for v in window {
                *v = values[index % values.len()];
                index /= values.len();
            }
        }
        let p = Pool2d {
            kernel: [2, 2],
            stride: [1, 1],
            pad: [0, 0, 1, 1],
        };
        let shape = [1, planes, 2, 2];
        let want = run(PoolKind::Max, &x, shape, &p, shape);
        for kernel in fast_kernels() {
            let mut got = vec![f32::NAN; x.len()];
            pool2d(
                PoolKind::Max,
                &x,
                shape,
                &p,
                &mut got,
                shape,
                &Execution::default(),
                kernel,
            )
            .unwrap();
            assert!(same_bits(&got, &want), "{kernel:?}");
        }
    }

    /// 速い経路の全体の平均 (8 面を並べて足す) が、面ごとの逐次の和と同じビット列を返す。面の数が
    /// 8 の倍数でないときの端数の面も同じ。
    #[test]
    fn global_mean_matches_the_sequential_sum_on_every_kernel() {
        use crate::kernels::testutil::{fast_kernels, lcg, same_bits};

        for (planes, size) in [(1, 7), (8, 33), (9, 64), (19, 100), (16, 1), (5, 4097)] {
            let mut x = lcg(planes as u32 * 31 + size as u32, planes * size);
            // 足す順で結果が変わる値を混ぜる
            for (j, v) in x.iter_mut().enumerate() {
                if j % 11 == 3 {
                    *v *= 1.0e7;
                }
            }
            // 2 枚目からは、面ごとに違う特別な値を置く (無限大、符号の違う無限大、中身の違う NaN)。
            // 和が NaN になる面の平均は、決まった NaN になる
            let specials = [
                [f32::INFINITY, 1.0, 2.0],
                [f32::INFINITY, f32::NEG_INFINITY, f32::NAN],
                [
                    f32::from_bits(0xffc0_0001),
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                ],
                [f32::NEG_INFINITY, f32::from_bits(0x7fc0_0002), 3.0],
            ];
            if size >= 3 {
                for (plane, values) in x
                    .chunks_exact_mut(size)
                    .skip(1)
                    .zip(specials.iter().cycle())
                {
                    for (v, special) in plane.iter_mut().step_by(size / 3).zip(values) {
                        *v = *special;
                    }
                }
            }
            let mut want = vec![f32::NAN; planes];
            global_avg_pool2d(&x, &mut want, &Execution::default(), Kernel::Reference).unwrap();
            for (o, plane) in want.iter().zip(x.chunks_exact(size)) {
                let sum = plane.iter().fold(0.0f32, |s, &v| s + v);
                if sum.is_nan() {
                    assert_eq!(o.to_bits(), 0x7fc0_0000);
                } else {
                    assert_eq!(o.to_bits(), (sum / size as f32).to_bits());
                }
            }
            for fast in fast_kernels() {
                for parallelism in [
                    miwake_core::Parallelism::Auto,
                    miwake_core::Parallelism::Serial,
                ] {
                    let execution = Execution {
                        parallelism,
                        ..Execution::default()
                    };
                    let mut got = vec![f32::NAN; planes];
                    global_avg_pool2d(&x, &mut got, &execution, fast).unwrap();
                    assert!(same_bits(&got, &want), "{planes} planes of {size} {fast:?}");
                }
            }
        }
    }

    #[test]
    fn padding_is_not_part_of_the_window() {
        let x = [-1.0f32, -2.0, -3.0, -4.0];
        let p = Pool2d {
            kernel: [2, 2],
            stride: [1, 1],
            pad: [0, 0, 1, 1],
        };
        // 下と右の埋め草は最大値にも平均にも入らない (0 で埋めたなら 0 になる位置)
        assert_eq!(
            run(PoolKind::Max, &x, [1, 1, 2, 2], &p, [1, 1, 2, 2]),
            vec![-1.0, -2.0, -3.0, -4.0]
        );
        assert_eq!(
            run(PoolKind::Avg, &x, [1, 1, 2, 2], &p, [1, 1, 2, 2]),
            vec![-2.5, -3.0, -3.5, -4.0]
        );
    }

    #[test]
    fn strided_average() {
        let x: Vec<f32> = (0..12).map(|v| v as f32).collect();
        let p = Pool2d {
            kernel: [3, 2],
            stride: [3, 2],
            pad: [0; 4],
        };
        // 3 行 4 列 → 1 行 2 列
        assert_eq!(
            run(PoolKind::Avg, &x, [1, 1, 3, 4], &p, [1, 1, 1, 2]),
            vec![
                (0. + 1. + 4. + 5. + 8. + 9.) / 6.,
                (2. + 3. + 6. + 7. + 10. + 11.) / 6.
            ]
        );
    }
}
