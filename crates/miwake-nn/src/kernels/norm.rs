//! LayerNorm と softmax。行ごとの計算は独立なので、並列にしても結果は変わらない。

use miwake_core::{Execution, Result, parallel};

use super::Kernel;

/// 行ごとの処理を、経路と `execution` に合わせて並列か直列で回す。
fn rows(
    out: &mut [f32],
    len: usize,
    execution: &Execution,
    kernel: Kernel,
    f: impl Fn(usize, &mut [f32]) + Sync,
) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    // 小さい行はまとめて 1 タスクにする
    let per_task = (4096 / len).max(1);
    parallel::try_for_each_chunk_mut(
        kernel.parallelism(execution),
        out,
        len * per_task,
        |t, chunk| {
            execution.check()?;
            for (r, row) in chunk.chunks_mut(len).enumerate() {
                f(t * per_task + r, row);
            }
            Ok(())
        },
    )
}

/// 最後の `inner` 要素ごとに正規化する。平均と分散は `f64` の Welford 法で求め、
/// `((x - mean) · inv_std) · gamma + beta` を `f64` で計算してから `f32` に丸める。
pub(crate) fn layer_norm(
    x: &[f32],
    inner: usize,
    epsilon: f32,
    gamma: &[f32],
    beta: &[f32],
    out: &mut [f32],
    execution: &Execution,
    kernel: Kernel,
) -> Result<()> {
    rows(out, inner, execution, kernel, |r, dst| {
        let src = &x[r * inner..(r + 1) * inner];
        let mut mean = 0.0f64;
        let mut m2 = 0.0f64;
        for (i, &v) in src.iter().enumerate() {
            let n = (i + 1) as f64;
            let delta = v as f64 - mean;
            mean += delta / n;
            let delta2 = v as f64 - mean;
            m2 += delta * delta2;
        }
        let variance = m2 / inner as f64;
        let inv_std = 1.0 / (variance + epsilon as f64).sqrt();
        for (i, o) in dst.iter_mut().enumerate() {
            let normalized = (src[i] as f64 - mean) * inv_std;
            *o = (normalized * gamma[i] as f64 + beta[i] as f64) as f32;
        }
    })
}

/// `axis` に沿った softmax。最大値を引いて `exp` を取り (`f32::exp`)、和の逆数を掛ける。
///
/// 形を `[outer, size, inner]` と見て、`(outer, inner)` の組ごとに `size` 個を正規化する。
pub(crate) fn softmax(
    x: &[f32],
    size: usize,
    inner: usize,
    out: &mut [f32],
    execution: &Execution,
    kernel: Kernel,
) -> Result<()> {
    rows(out, size * inner, execution, kernel, |o, dst| {
        let src = &x[o * size * inner..(o + 1) * size * inner];
        for i in 0..inner {
            let mut max = f32::NEG_INFINITY;
            for a in 0..size {
                max = max.max(src[a * inner + i]);
            }
            let mut sum = 0.0f32;
            for a in 0..size {
                let e = (src[a * inner + i] - max).exp();
                dst[a * inner + i] = e;
                sum += e;
            }
            let inv = 1.0 / sum;
            for a in 0..size {
                dst[a * inner + i] *= inv;
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use miwake_core::Parallelism;

    use super::*;

    #[test]
    fn softmax_rows_sum_to_one_on_any_axis() {
        let x: Vec<f32> = (0..24).map(|v| (v as f32 * 0.37).sin()).collect();
        // [2, 3, 4] の軸 1
        let mut out = vec![0.0; 24];
        softmax(&x, 3, 4, &mut out, &Execution::default(), Kernel::Reference).unwrap();
        for o in 0..2 {
            for i in 0..4 {
                let s: f32 = (0..3).map(|a| out[o * 12 + a * 4 + i]).sum();
                assert!((s - 1.0).abs() < 1e-6);
            }
        }
        for parallelism in [Parallelism::Auto, Parallelism::Serial] {
            let execution = Execution {
                parallelism,
                ..Execution::default()
            };
            let mut fast = vec![0.0; 24];
            softmax(
                &x,
                3,
                4,
                &mut fast,
                &execution,
                Kernel::Fast { avx2: false },
            )
            .unwrap();
            assert_eq!(out, fast);
        }
    }

    #[test]
    fn layer_norm_normalizes_each_row() {
        let x = [1.0f32, 2.0, 3.0, 4.0, 10.0, 10.0, 10.0, 14.0];
        let gamma = [1.0f32; 4];
        let beta = [0.5f32; 4];
        let mut out = [0.0f32; 8];
        layer_norm(
            &x,
            4,
            1e-5,
            &gamma,
            &beta,
            &mut out,
            &Execution::default(),
            Kernel::Reference,
        )
        .unwrap();
        for row in out.chunks(4) {
            let mean: f32 = row.iter().sum::<f32>() / 4.0;
            assert!((mean - 0.5).abs() < 1e-6);
        }
    }
}
