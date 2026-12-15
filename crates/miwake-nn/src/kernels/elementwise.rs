//! 要素ごとの演算。足し算と掛け算は numpy の規則で形を広げる。

use miwake_core::{Parallelism, parallel};

use super::{Kernel, for_rows, row_offset};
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
    if b_shape == out_shape {
        // 同じ形どうしは、行に分けずに前から順に計算する (要素ごとの計算は同じ)
        const TASK: usize = 1 << 14;
        parallel::for_each_chunk_mut(parallelism.when(acc.len() > TASK), acc, TASK, |t, chunk| {
            let other = &b[t * TASK..t * TASK + chunk.len()];
            for (o, &bv) in chunk.iter_mut().zip(other) {
                *o = op.apply(*o, bv);
            }
        });
        return;
    }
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

/// GELU を列の全体に掛ける。AVX2 の経路は 8 要素ずつ、[`gelu`] と同じ演算を同じ順で行う
/// (どの経路でも同じビット列になる)。
fn gelu_slice(values: &mut [f32], kernel: Kernel) {
    let table = &*GELU_TABLE;
    #[cfg(target_arch = "x86_64")]
    if matches!(kernel, Kernel::Fast { avx2: true }) {
        // SAFETY: avx2 は Kernel::fast が CPU の対応を確かめたときだけ真になる。
        unsafe { x86::gelu(values, table) };
        return;
    }
    let _ = kernel;
    values.iter_mut().for_each(|v| *v = gelu(*v, table));
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::{GELU_RADIUS, GELU_SCALE, GeluTable};

    /// まとめて計算する要素の数 (4 要素の組が 16 個)。
    const BLOCK: usize = 64;

    /// [`BLOCK`] 要素ずつ GELU を掛ける。すべての要素が表の範囲 (-6〜6) にある区画だけをベクトルで
    /// 計算し、範囲の外の値 (NaN と無限大を含む) がある区画と端数は [`super::gelu`] に回す。
    ///
    /// 区画の中は 2 回に分けて走査する。1 回目で表の番号と中心からのずれを求めて置き、2 回目で表を
    /// 引いて多項式を計算する。1 要素の計算は、番号を決めてから多項式を終えるまで長い鎖になる。
    /// 鎖を 2 つに分けると、CPU が同時に進められる要素が増える (演算の順と丸めは変わらない)。
    ///
    /// # Safety
    ///
    /// CPU が AVX2 を持つこと。
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn gelu(values: &mut [f32], table: &GeluTable) {
        let (blocks, tail) = values.as_chunks_mut::<BLOCK>();
        let low = _mm256_set1_ps(-6.0);
        let high = _mm256_set1_ps(6.0);
        let mut slots = [0i32; BLOCK];
        let mut offsets = [0f64; BLOCK];
        for block in blocks {
            // NaN はどちらの比較も偽になるので、範囲の外として扱われる
            let mut inside = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
            for chunk in block.as_chunks::<8>().0 {
                // SAFETY: chunk は 8 要素。
                let v = unsafe { _mm256_loadu_ps(chunk.as_ptr()) };
                inside = _mm256_and_ps(
                    inside,
                    _mm256_and_ps(
                        _mm256_cmp_ps::<_CMP_GE_OQ>(v, low),
                        _mm256_cmp_ps::<_CMP_LE_OQ>(v, high),
                    ),
                );
            }
            if _mm256_movemask_ps(inside) != 0xFF {
                for x in block.iter_mut() {
                    *x = super::gelu(*x, table);
                }
                continue;
            }
            let groups = block.as_chunks_mut::<4>().0;
            for ((group, slot), offset) in groups
                .iter()
                .zip(slots.as_chunks_mut::<4>().0)
                .zip(offsets.as_chunks_mut::<4>().0)
            {
                // SAFETY: group・slot・offset はどれも 4 要素。
                unsafe {
                    let (index, dx) = locate(_mm256_cvtps_pd(_mm_loadu_ps(group.as_ptr())));
                    _mm_storeu_si128(slot.as_mut_ptr().cast(), index);
                    _mm256_storeu_pd(offset.as_mut_ptr(), dx);
                }
            }
            for ((group, slot), offset) in groups
                .iter_mut()
                .zip(slots.as_chunks::<4>().0)
                .zip(offsets.as_chunks::<4>().0)
            {
                // SAFETY: group と offset は 4 要素。
                unsafe {
                    let x = _mm256_cvtps_pd(_mm_loadu_ps(group.as_ptr()));
                    let dx = _mm256_loadu_pd(offset.as_ptr());
                    _mm_storeu_ps(group.as_mut_ptr(), evaluate(x, dx, slot, table));
                }
            }
        }
        for x in tail {
            *x = super::gelu(*x, table);
        }
    }

    /// 表の範囲にある 4 要素の、表の番号と、その中心からのずれ。演算は [`super::gelu`] と同じ順。
    #[inline]
    #[target_feature(enable = "avx2")]
    fn locate(x: __m256d) -> (__m128i, __m256d) {
        let position = _mm256_add_pd(
            _mm256_mul_pd(x, _mm256_set1_pd(GELU_SCALE)),
            _mm256_set1_pd(GELU_RADIUS as f64 + 0.5),
        );
        // 正の値の切り捨て (スカラの `as usize` と同じ)
        let index = _mm256_cvttpd_epi32(position);
        // 中心は 1/32 の整数倍。32 で割るのと 1/32 を掛けるのは、どちらも誤差なしで同じ値になる
        let center = _mm256_mul_pd(
            _mm256_sub_pd(
                _mm256_cvtepi32_pd(index),
                _mm256_set1_pd(GELU_RADIUS as f64),
            ),
            _mm256_set1_pd(1.0 / GELU_SCALE),
        );
        (index, _mm256_sub_pd(x, center))
    }

    /// 4 要素 `x` の GELU。`slots` は表の番号、`dx` は中心からのずれ ([`locate`])。多項式は
    /// [`super::gelu`] と同じ順で、積と和を別々に丸める (FMA は使わない)。
    #[inline]
    #[target_feature(enable = "avx2")]
    fn evaluate(x: __m256d, dx: __m256d, slots: &[i32; 4], table: &GeluTable) -> __m128 {
        // 範囲の中の値の番号は 0..=2·GELU_RADIUS (表の添字の検査は残す)
        let rows = slots.map(|i| &table[i as usize]);
        // SAFETY: 表の行は f64 が 6 個。先頭の 4 個と、続く 2 個を読む。
        let (r, s) = unsafe {
            (
                rows.map(|row| _mm256_loadu_pd(row.as_ptr())),
                rows.map(|row| _mm_loadu_pd(row.as_ptr().add(4))),
            )
        };
        // 行ごとの係数 [a, b, c, d]・[e, f] を、係数ごとの 4 要素に並べ替える
        let (t0, t1) = (
            _mm256_unpacklo_pd(r[0], r[1]),
            _mm256_unpackhi_pd(r[0], r[1]),
        );
        let (t2, t3) = (
            _mm256_unpacklo_pd(r[2], r[3]),
            _mm256_unpackhi_pd(r[2], r[3]),
        );
        let a = _mm256_permute2f128_pd::<0x20>(t0, t2);
        let b = _mm256_permute2f128_pd::<0x20>(t1, t3);
        let c = _mm256_permute2f128_pd::<0x31>(t0, t2);
        let d = _mm256_permute2f128_pd::<0x31>(t1, t3);
        let e = _mm256_set_m128d(_mm_unpacklo_pd(s[2], s[3]), _mm_unpacklo_pd(s[0], s[1]));
        let f = _mm256_set_m128d(_mm_unpackhi_pd(s[2], s[3]), _mm_unpackhi_pd(s[0], s[1]));
        let mut cdf = _mm256_add_pd(e, _mm256_mul_pd(dx, f));
        cdf = _mm256_add_pd(d, _mm256_mul_pd(dx, cdf));
        cdf = _mm256_add_pd(c, _mm256_mul_pd(dx, cdf));
        cdf = _mm256_add_pd(b, _mm256_mul_pd(dx, cdf));
        cdf = _mm256_add_pd(a, _mm256_mul_pd(dx, cdf));
        // f64 から f32 へは最近接偶数への丸め (スカラの `as f32` と同じ)
        _mm256_cvtpd_ps(_mm256_mul_pd(x, cdf))
    }
}

pub(crate) fn unary(op: Unary, x: &mut [f32], parallelism: Parallelism, kernel: Kernel) {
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
            Unary::Gelu => gelu_slice(chunk, kernel),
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

    /// 速い経路の GELU (AVX2 は 8 要素ずつ) が、どの値でも、束の中の位置と端数によらず、1 要素ずつの
    /// 計算と同じビット列を返す。
    #[test]
    fn gelu_gives_the_same_bits_on_every_kernel() {
        use crate::kernels::testutil::{fast_kernels, same_bits};

        // 表の範囲の中を細かく、範囲の境と外、0 の符号、非正規化数、無限大、NaN
        let mut samples: Vec<f32> = (-110_000..=110_000).map(|i| i as f32 / 16_384.0).collect();
        samples.extend([
            -6.0,
            6.0,
            (-6.0f32).next_down(),
            (-6.0f32).next_up(),
            6.0f32.next_down(),
            6.0f32.next_up(),
            -0.0,
            0.0,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::from_bits(1),
            -f32::from_bits(1),
            1e-30,
            -1e-30,
            37.5,
            -37.5,
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ]);
        // 範囲の外の値を、束 (8 要素) の中のいろいろな位置に混ぜる
        let mut mixed = samples.clone();
        for (i, v) in mixed.iter_mut().enumerate() {
            match i % 37 {
                0 => *v = 9.5,
                5 => *v = -9.5,
                11 => *v = f32::NAN,
                _ => {}
            }
        }
        let want =
            |values: &[f32]| -> Vec<f32> { values.iter().map(|&v| gelu(v, &GELU_TABLE)).collect() };
        for values in [&samples, &mixed] {
            // 端数が 0〜7 個になる長さと、束の区切りがずれる始まり
            for (start, len) in [
                (0, values.len()),
                (1, 4097),
                (3, 12),
                (5, 7),
                (2, 8),
                (7, 0),
            ] {
                let part = &values[start..start + len];
                let expected = want(part);
                for kernel in fast_kernels().chain([Kernel::Reference]) {
                    let mut got = part.to_vec();
                    gelu_slice(&mut got, kernel);
                    assert!(same_bits(&got, &expected), "{kernel:?} {start} {len}");
                    for parallelism in [Parallelism::Auto, Parallelism::Serial] {
                        let mut got = part.to_vec();
                        unary(Unary::Gelu, &mut got, parallelism, kernel);
                        assert!(same_bits(&got, &expected), "{kernel:?} {parallelism:?}");
                    }
                }
            }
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
            unary(Unary::Sigmoid, &mut out, parallelism, Kernel::Reference);
            out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        };
        assert_eq!(run(Parallelism::Auto), run(Parallelism::Serial));
    }
}
