//! 要素ごとの演算。足し算と掛け算は numpy の規則で形を広げる。

use miwake_core::{Parallelism, parallel};

use super::{for_rows, row_offset};
use crate::op::{Binary, Unary};

impl Binary {
    /// `a + b` か `a × b`。どちらも可換なので、左右を入れ替えても結果のビット列は同じ。
    #[inline(always)]
    fn apply(self, a: f32, b: f32) -> f32 {
        match self {
            Binary::Add => a + b,
            Binary::Mul => a * b,
        }
    }
}

/// 出力の形に揃えたときの、入力の歩幅 (広げる軸は 0)。
fn broadcast_strides(shape: &[usize], out_shape: &[usize]) -> Vec<usize> {
    let off = out_shape.len() - shape.len();
    let mut strides = vec![0; out_shape.len()];
    let mut s = 1;
    for d in (0..shape.len()).rev() {
        strides[off + d] = if shape[d] == 1 { 0 } else { s };
        s *= shape[d];
    }
    strides
}

/// `out = a op b`。
pub(crate) fn binary(
    op: Binary,
    a: (&[f32], &[usize]),
    b: (&[f32], &[usize]),
    out: &mut [f32],
    out_shape: &[usize],
    parallelism: Parallelism,
) {
    let (a, a_shape) = a;
    let (b, b_shape) = b;
    let Some(&inner) = out_shape.last() else {
        // 軸のない形 (スカラ)
        out[0] = op.apply(a[0], b[0]);
        return;
    };
    let sa = broadcast_strides(a_shape, out_shape);
    let sb = broadcast_strides(b_shape, out_shape);
    let last = out_shape.len() - 1;
    let (ia, ib) = (sa[last], sb[last]);
    for_rows(out, inner, parallelism, |r, row| {
        let oa = row_offset(r, out_shape, &sa);
        let ob = row_offset(r, out_shape, &sb);
        match (ia, ib) {
            (0, 0) => row.fill(op.apply(a[oa], b[ob])),
            (_, 0) => {
                let bv = b[ob];
                for (o, &av) in row.iter_mut().zip(&a[oa..oa + inner]) {
                    *o = op.apply(av, bv);
                }
            }
            (0, _) => {
                let av = a[oa];
                for (o, &bv) in row.iter_mut().zip(&b[ob..ob + inner]) {
                    *o = op.apply(av, bv);
                }
            }
            _ => {
                for ((o, &av), &bv) in row
                    .iter_mut()
                    .zip(&a[oa..oa + inner])
                    .zip(&b[ob..ob + inner])
                {
                    *o = op.apply(av, bv);
                }
            }
        }
    });
}

/// `acc = acc op b`。`acc` は出力の形 (入力の一方の領域をそのまま使う)。
pub(crate) fn binary_assign(
    op: Binary,
    acc: &mut [f32],
    out_shape: &[usize],
    b: (&[f32], &[usize]),
    parallelism: Parallelism,
) {
    let (b, b_shape) = b;
    let Some(&inner) = out_shape.last() else {
        acc[0] = op.apply(acc[0], b[0]);
        return;
    };
    let sb = broadcast_strides(b_shape, out_shape);
    let ib = sb[out_shape.len() - 1];
    for_rows(acc, inner, parallelism, |r, row| {
        let ob = row_offset(r, out_shape, &sb);
        if ib == 0 {
            let bv = b[ob];
            for o in row.iter_mut() {
                *o = op.apply(*o, bv);
            }
        } else {
            for (o, &bv) in row.iter_mut().zip(&b[ob..ob + inner]) {
                *o = op.apply(*o, bv);
            }
        }
    });
}

/// GELU の負側では 1 + erf の桁落ちを避ける。最後に一度 f32 に丸める。
fn gelu_tail(x: f32) -> f32 {
    if x == f32::NEG_INFINITY {
        return -0.0;
    }
    let x = f64::from(x);
    (0.5 * x * libm::erfc(-x * std::f64::consts::FRAC_1_SQRT_2)) as f32
}

// Φ のテイラー係数を 1/32 刻みで用意する。各入力は最寄りの中心から 1/64 以内。
const GELU_SCALE: f64 = 32.0;
const GELU_RADIUS: usize = 6 * 32;
type GeluTable = [[f64; 6]; 2 * GELU_RADIUS + 1];
static GELU_TABLE: std::sync::LazyLock<GeluTable> = std::sync::LazyLock::new(|| {
    std::array::from_fn(|i| {
        let c = (i as f64 - GELU_RADIUS as f64) / GELU_SCALE;
        let c2 = c * c;
        let phi = libm::exp(-0.5 * c2) / libm::sqrt(2.0 * std::f64::consts::PI);
        [
            0.5 * libm::erfc(-c * std::f64::consts::FRAC_1_SQRT_2),
            phi,
            -0.5 * c * phi,
            (c2 - 1.0) * phi / 6.0,
            c * (3.0 - c2) * phi / 24.0,
            (c2 * (c2 - 6.0) + 3.0) * phi / 120.0,
        ]
    })
});

#[inline]
fn gelu(x: f32, table: &GeluTable) -> f32 {
    if !(-6.0..=6.0).contains(&x) {
        // 正側は Φ が 1 に十分近く、f32 への丸めで x に戻る。
        return if x > 6.0 { x } else { gelu_tail(x) };
    }
    let x = f64::from(x);
    let index = (x * GELU_SCALE + (GELU_RADIUS as f64 + 0.5)) as usize;
    let dx = x - (index as f64 - GELU_RADIUS as f64) / GELU_SCALE;
    let [a, b, c, d, e, f] = table[index];
    let cdf = a + dx * (b + dx * (c + dx * (d + dx * (e + dx * f))));
    (x * cdf) as f32
}

pub(crate) fn unary(op: Unary, x: &mut [f32], parallelism: Parallelism) {
    const TASK: usize = 1 << 14;
    parallel::for_each_chunk_mut(
        parallelism.when(x.len() > TASK),
        x,
        TASK,
        |_, chunk| match op {
            Unary::Relu => chunk.iter_mut().for_each(|v| *v = v.max(0.0)),
            Unary::Sigmoid => chunk
                .iter_mut()
                .for_each(|v| *v = 1.0 / (1.0 + (-*v).exp())),
            Unary::Gelu => {
                let table = &*GELU_TABLE;
                chunk.iter_mut().for_each(|v| *v = gelu(*v, table));
            }
            Unary::HardSigmoid { alpha, beta } => {
                for v in chunk {
                    *v = (alpha * *v + beta).clamp(0.0, 1.0);
                }
            }
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gelu_interpolation_is_within_one_f32_ulp_of_erfc() {
        for i in -200_000..=200_000 {
            let x = i as f32 / 16_384.0;
            let got = gelu(x, &GELU_TABLE);
            let expected = gelu_tail(x);
            assert!(
                got.to_bits().abs_diff(expected.to_bits()) <= 1,
                "{x} {got} {expected}"
            );
        }
    }

    fn naive(
        op: Binary,
        a: (&[f32], &[usize]),
        b: (&[f32], &[usize]),
        out_shape: &[usize],
    ) -> Vec<f32> {
        let total: usize = out_shape.iter().product();
        let at = |data: &[f32], shape: &[usize], idx: &[usize]| {
            let off = out_shape.len() - shape.len();
            let mut pos = 0;
            for (d, &n) in shape.iter().enumerate() {
                pos = pos * n + if n == 1 { 0 } else { idx[off + d] };
            }
            data[pos]
        };
        (0..total)
            .map(|mut flat| {
                let mut idx = vec![0; out_shape.len()];
                for d in (0..out_shape.len()).rev() {
                    idx[d] = flat % out_shape[d];
                    flat /= out_shape[d];
                }
                op.apply(at(a.0, a.1, &idx), at(b.0, b.1, &idx))
            })
            .collect()
    }

    #[test]
    fn broadcasting_matches_numpy() {
        let cases: [(&[usize], &[usize], &[usize]); 6] = [
            (&[2, 3, 4], &[2, 3, 4], &[2, 3, 4]),
            (&[2, 3, 4], &[4], &[2, 3, 4]),
            (&[1, 3, 2, 5], &[1, 3, 1, 1], &[1, 3, 2, 5]),
            (&[3, 1], &[1, 4], &[3, 4]),
            (&[4], &[2, 3, 4], &[2, 3, 4]),
            (&[2, 1, 4], &[1], &[2, 1, 4]),
        ];
        for (sa, sb, so) in cases {
            let a: Vec<f32> = (0..sa.iter().product::<usize>())
                .map(|v| v as f32 * 0.5 - 3.0)
                .collect();
            let b: Vec<f32> = (0..sb.iter().product::<usize>())
                .map(|v| v as f32 * 0.25 + 1.0)
                .collect();
            for op in [Binary::Add, Binary::Mul] {
                let want = naive(op, (&a, sa), (&b, sb), so);
                for parallelism in [Parallelism::Auto, Parallelism::Serial] {
                    let mut out = vec![f32::NAN; want.len()];
                    binary(op, (&a, sa), (&b, sb), &mut out, so, parallelism);
                    assert_eq!(out, want, "{op:?} {sa:?} {sb:?}");
                    if sa == so {
                        let mut acc = a.clone();
                        binary_assign(op, &mut acc, so, (&b, sb), parallelism);
                        assert_eq!(acc, want);
                    }
                }
            }
        }
    }

    #[test]
    fn large_inputs_give_the_same_bits_in_parallel_and_serial() {
        // 並列に分ける大きさ (1 << 14 要素) を超える
        let shape = [3, 50, 200];
        let len = 3 * 50 * 200;
        let a: Vec<f32> = (0..len).map(|v| (v as f32 * 0.37).sin() * 9.0).collect();
        let b: Vec<f32> = (0..200).map(|v| v as f32 * 0.01 - 1.0).collect();
        let run = |parallelism| {
            let mut out = vec![f32::NAN; len];
            binary(
                Binary::Add,
                (&a, &shape),
                (&b, &[200]),
                &mut out,
                &shape,
                parallelism,
            );
            unary(Unary::Sigmoid, &mut out, parallelism);
            out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        };
        assert_eq!(run(Parallelism::Auto), run(Parallelism::Serial));
    }
}
