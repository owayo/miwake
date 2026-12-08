//! 2 次元のプーリング (NCHW)。埋め草の位置は窓に含めない (最大値の候補にも、平均の分母にもならない)。

use miwake_core::{Execution, Result, parallel};

use super::Kernel;
use crate::op::{Pool2d, PoolKind};

/// 最大値は、窓を `(ky, kx)` の順に見て、それまでの最大より大きい値で置き換える (同じ値なら先のまま)。
/// 平均は、同じ順に足した和を、入力の中にある位置の数で割る。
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
        let src = &x[idx * h * w..(idx + 1) * h * w];
        for oy in 0..oh {
            for ox in 0..ow {
                let mut best = f32::NEG_INFINITY;
                let mut sum = 0.0f32;
                let mut count = 0u32;
                for ky in 0..p.kernel[0] {
                    let iy = (oy * p.stride[0] + ky).wrapping_sub(p.pad[0]);
                    if iy >= h {
                        continue;
                    }
                    for kx in 0..p.kernel[1] {
                        let ix = (ox * p.stride[1] + kx).wrapping_sub(p.pad[1]);
                        if ix >= w {
                            continue;
                        }
                        let v = src[iy * w + ix];
                        if v > best {
                            best = v;
                        }
                        sum += v;
                        count += 1;
                    }
                }
                dst[oy * ow + ox] = match kind {
                    PoolKind::Max => best,
                    // 埋め草は窓より小さいので、count は 1 以上
                    PoolKind::Avg => sum / count as f32,
                };
            }
        }
        Ok(())
    };
    parallel::try_for_each_chunk_mut(kernel.parallelism(execution), out, size, task)
}

/// 入力に含まれる埋め草も含め、各面を行優先で足す。並列にするのは面の間だけ。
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
    parallel::try_for_each_chunk_mut(kernel.parallelism(execution), out, 1, |i, dst| {
        execution.check()?;
        let plane = &x[i * size..(i + 1) * size];
        dst[0] = plane.iter().fold(0.0, |sum, &v| sum + v) / size as f32;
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
