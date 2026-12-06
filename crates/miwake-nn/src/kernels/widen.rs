//! `f16` を `f32` に広げる。有限の値と無限大は、どの経路でも同じビット列になる (NaN の表し方は
//! 経路によって違いうるが、計算に使う `f16` の定数は読み込みで有限であることを確かめてある)。

use super::Kernel;

/// IEEE 754 の半精度を単精度に広げる。すべてのビット列で正確 (丸めは起きない)。
pub(crate) fn scalar(bits: u16) -> f32 {
    let sign = (bits >> 15) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    let out = match exp {
        0 if frac == 0 => sign << 31,
        0 => {
            // 非正規化数を正規化し、仮数を動かした分を指数に入れる
            let mut e = 0i32;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            let exp32 = (127 - 15 + e + 1) as u32;
            (sign << 31) | (exp32 << 23) | ((f & 0x3ff) << 13)
        }
        0x1f => (sign << 31) | (0xff << 23) | (frac << 13),
        _ => (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13),
    };
    f32::from_bits(out)
}

/// `src` を `dst` に広げる。CPU の判定は列全体で 1 回だけ行う。
pub(crate) fn slice(src: &[half::f16], dst: &mut [f32], kernel: Kernel) {
    assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if matches!(kernel, Kernel::Fast { avx2: true }) && std::arch::is_x86_feature_detected!("f16c")
    {
        // SAFETY: F16C が使えることを確かめた。2 つの列の長さは同じ。
        unsafe { slice_f16c(src, dst) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if matches!(kernel, Kernel::Fast { .. })
        && matches!(
            miwake_core::simd::level(),
            miwake_core::simd::SimdLevel::Neon | miwake_core::simd::SimdLevel::NeonDot
        )
    {
        use half::slice::HalfFloatSliceExt;
        src.convert_to_f32_slice(dst);
        return;
    }
    let _ = kernel;
    for (v, out) in src.iter().zip(dst) {
        *out = scalar(v.to_bits());
    }
}

/// `src` を広げた新しい列。
pub(crate) fn to_vec(src: &[half::f16], kernel: Kernel) -> Vec<f32> {
    let mut out = vec![0.0; src.len()];
    slice(src, &mut out, kernel);
    out
}

/// F16C で 8 個ずつ広げる。8 個に満たない端数は `half` で 1 個ずつ広げる。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
unsafe fn slice_f16c(src: &[half::f16], dst: &mut [f32]) {
    use std::arch::x86_64::{_mm_loadu_si128, _mm256_cvtph_ps, _mm256_storeu_ps};
    let (input, tail) = src.as_chunks::<8>();
    let (output, rest) = dst.as_chunks_mut::<8>();
    for (a, b) in input.iter().zip(output) {
        // SAFETY: 配列は入力が 16 バイト、出力が 32 バイトちょうど。
        unsafe {
            let bits = _mm_loadu_si128(a.as_ptr().cast());
            _mm256_storeu_ps(b.as_mut_ptr(), _mm256_cvtph_ps(bits));
        }
    }
    for (a, b) in tail.iter().zip(rest) {
        *b = a.to_f32();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_all_bit_patterns_match_reference_arithmetic() {
        for bits in 0..=u16::MAX {
            let sign = if bits & 0x8000 == 0 { 1.0f64 } else { -1.0 };
            let exponent = i32::from((bits >> 10) & 0x1f);
            let fraction = f64::from(bits & 0x3ff);
            let expected = match exponent {
                0 => sign * fraction * 2.0f64.powi(-24),
                31 if fraction == 0.0 => sign * f64::INFINITY,
                31 => {
                    assert!(scalar(bits).is_nan());
                    continue;
                }
                _ => sign * (1.0 + fraction / 1024.0) * 2.0f64.powi(exponent - 15),
            };
            assert_eq!(
                scalar(bits).to_bits(),
                (expected as f32).to_bits(),
                "{bits:#06x}"
            );
        }
        assert_eq!(scalar(0x8000).to_bits(), (-0.0f32).to_bits());
    }
}
