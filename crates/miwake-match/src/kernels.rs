//! 厳密な評価のカーネル。窓の 1 行とテンプレートの 1 行の積和、差の絶対値の和、許容差の判定。
//!
//! テンプレートの行は、照合しない要素 (アルファ、マスクの外) が 0 になっている。積和はそのまま足せる。
//! 差の絶対値と許容差の判定は、要素ごとのマスク (照合する要素は 0xFF) で画像の側を 0 にしてから比べる。

use miwake_core::simd::{self, SimdLevel};

/// `Σ a[i] * b[i]`
pub(crate) type DotFn = fn(&[u8], &[u8]) -> u64;
/// `Σ |(a[i] & m[i]) - b[i]|`。`m` が無ければ全要素。
pub(crate) type SadFn = fn(&[u8], &[u8], Option<&[u8]>) -> u64;
/// すべての要素で `|(a[i] & m[i]) - b[i]| <= tol` かどうか。
pub(crate) type WithinFn = fn(&[u8], &[u8], Option<&[u8]>, u8) -> bool;

/// 選んだカーネルの組。探索の開始時に 1 回だけ選ぶ。
#[derive(Clone, Copy)]
pub(crate) struct Kernels {
    pub dot_u8: DotFn,
    pub sad_u8: SadFn,
    pub within_u8: WithinFn,
    pub level: SimdLevel,
}

impl Kernels {
    pub(crate) fn select() -> Kernels {
        let level = simd::level();
        #[cfg(target_arch = "x86_64")]
        if matches!(level, SimdLevel::Avx2 | SimdLevel::Avx512)
            && std::arch::is_x86_feature_detected!("avx2")
        {
            return Kernels {
                dot_u8: x86::dot_u8,
                sad_u8: x86::sad_u8,
                within_u8: x86::within_u8,
                level: SimdLevel::Avx2,
            };
        }
        Kernels::scalar()
    }

    pub(crate) fn scalar() -> Kernels {
        Kernels {
            dot_u8: dot_u8_scalar,
            sad_u8: sad_u8_scalar,
            within_u8: within_u8_scalar,
            level: SimdLevel::Scalar,
        }
    }
}

pub(crate) fn dot_u8_scalar(a: &[u8], b: &[u8]) -> u64 {
    a.iter().zip(b).map(|(&x, &y)| x as u64 * y as u64).sum()
}

pub(crate) fn sad_u8_scalar(a: &[u8], b: &[u8], m: Option<&[u8]>) -> u64 {
    match m {
        None => a.iter().zip(b).map(|(&x, &y)| x.abs_diff(y) as u64).sum(),
        Some(m) => a
            .iter()
            .zip(b)
            .zip(m)
            .map(|((&x, &y), &k)| (x & k).abs_diff(y) as u64)
            .sum(),
    }
}

pub(crate) fn within_u8_scalar(a: &[u8], b: &[u8], m: Option<&[u8]>, tol: u8) -> bool {
    match m {
        None => a.iter().zip(b).all(|(&x, &y)| x.abs_diff(y) <= tol),
        Some(m) => a
            .iter()
            .zip(b)
            .zip(m)
            .all(|((&x, &y), &k)| (x & k).abs_diff(y) <= tol),
    }
}

pub(crate) fn dot_u16(a: &[u16], b: &[u16]) -> u64 {
    a.iter().zip(b).map(|(&x, &y)| x as u64 * y as u64).sum()
}

pub(crate) fn sad_u16(a: &[u16], b: &[u16], m: Option<&[u8]>) -> u64 {
    match m {
        None => a.iter().zip(b).map(|(&x, &y)| x.abs_diff(y) as u64).sum(),
        Some(m) => a
            .iter()
            .zip(b)
            .zip(m)
            .map(|((&x, &y), &k)| if k == 0 { 0 } else { x.abs_diff(y) as u64 })
            .sum(),
    }
}

pub(crate) fn within_u16(a: &[u16], b: &[u16], m: Option<&[u8]>, tol: u64) -> bool {
    match m {
        None => a.iter().zip(b).all(|(&x, &y)| x.abs_diff(y) as u64 <= tol),
        Some(m) => a
            .iter()
            .zip(b)
            .zip(m)
            .all(|((&x, &y), &k)| k == 0 || x.abs_diff(y) as u64 <= tol),
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    // 以下の安全な入口は、`Kernels::select` が AVX2 を確かめたときだけ選ばれる。

    pub(super) fn dot_u8(a: &[u8], b: &[u8]) -> u64 {
        // SAFETY: select() が AVX2 の存在を確かめてから選ぶ。
        unsafe { dot_u8_avx2(a, b) }
    }

    pub(super) fn sad_u8(a: &[u8], b: &[u8], m: Option<&[u8]>) -> u64 {
        // SAFETY: 同上。
        unsafe { sad_u8_avx2(a, b, m) }
    }

    pub(super) fn within_u8(a: &[u8], b: &[u8], m: Option<&[u8]>, tol: u8) -> bool {
        // SAFETY: 同上。
        unsafe { within_u8_avx2(a, b, m, tol) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn hsum_epi32(v: __m256i) -> u64 {
        let mut lanes = [0i32; 8];
        // SAFETY: 32 バイトの配列への非整列の書き込み。
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, v) };
        lanes.iter().map(|&x| x as u32 as u64).sum()
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn hsum_epi64(v: __m256i) -> u64 {
        let mut lanes = [0u64; 4];
        // SAFETY: 32 バイトの配列への非整列の書き込み。
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, v) };
        lanes.iter().sum()
    }

    /// 32 要素ずつ 16bit に広げて VPMADDWD で積和を取る。
    ///
    /// 1 回の反復で各 32bit レーンに最大 4 × 255² = 260,100 を足すので、8,192 回ごとに 64bit へ畳む。
    #[target_feature(enable = "avx2")]
    unsafe fn dot_u8_avx2(a: &[u8], b: &[u8]) -> u64 {
        const FOLD: usize = 8192;
        let n = a.len().min(b.len());
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut i = 0usize;
        let mut total = 0u64;
        while n - i >= 32 {
            let iters = ((n - i) / 32).min(FOLD);
            let mut acc = _mm256_setzero_si256();
            for _ in 0..iters {
                // SAFETY: i + 32 <= n なので範囲内。
                let (va, vb) = unsafe {
                    (
                        _mm256_loadu_si256(pa.add(i) as *const __m256i),
                        _mm256_loadu_si256(pb.add(i) as *const __m256i),
                    )
                };
                let a_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(va));
                let a_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(va));
                let b_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(vb));
                let b_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(vb));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(a_lo, b_lo));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(a_hi, b_hi));
                i += 32;
            }
            total += hsum_epi32(acc);
        }
        if n - i >= 16 {
            // SAFETY: i + 16 <= n。
            let (va, vb) = unsafe {
                (
                    _mm_loadu_si128(pa.add(i) as *const __m128i),
                    _mm_loadu_si128(pb.add(i) as *const __m128i),
                )
            };
            let p = _mm256_madd_epi16(_mm256_cvtepu8_epi16(va), _mm256_cvtepu8_epi16(vb));
            total += hsum_epi32(p);
            i += 16;
        }
        if n - i >= 8 {
            // SAFETY: i + 8 <= n。8 バイトだけ読む。
            let (va, vb) = unsafe {
                (
                    _mm_loadl_epi64(pa.add(i) as *const __m128i),
                    _mm_loadl_epi64(pb.add(i) as *const __m128i),
                )
            };
            let p = _mm_madd_epi16(_mm_cvtepu8_epi16(va), _mm_cvtepu8_epi16(vb));
            let mut lanes = [0i32; 4];
            // SAFETY: 16 バイトの配列への書き込み。
            unsafe { _mm_storeu_si128(lanes.as_mut_ptr() as *mut __m128i, p) };
            total += lanes.iter().map(|&x| x as u32 as u64).sum::<u64>();
            i += 8;
        }
        total + super::dot_u8_scalar(&a[i..n], &b[i..n])
    }

    /// 32 要素ずつ VPSADBW で差の絶対値の和を取る。64bit のレーンに足すので、あふれない。
    #[target_feature(enable = "avx2")]
    unsafe fn sad_u8_avx2(a: &[u8], b: &[u8], m: Option<&[u8]>) -> u64 {
        let n = a.len().min(b.len());
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut i = 0usize;
        let mut acc = _mm256_setzero_si256();
        match m {
            None => {
                while n - i >= 32 {
                    // SAFETY: i + 32 <= n。
                    let (va, vb) = unsafe {
                        (
                            _mm256_loadu_si256(pa.add(i) as *const __m256i),
                            _mm256_loadu_si256(pb.add(i) as *const __m256i),
                        )
                    };
                    acc = _mm256_add_epi64(acc, _mm256_sad_epu8(va, vb));
                    i += 32;
                }
                hsum_epi64(acc) + super::sad_u8_scalar(&a[i..n], &b[i..n], None)
            }
            Some(m) => {
                let n = n.min(m.len());
                let pm = m.as_ptr();
                while n - i >= 32 {
                    // SAFETY: i + 32 <= n。
                    let (va, vb, vm) = unsafe {
                        (
                            _mm256_loadu_si256(pa.add(i) as *const __m256i),
                            _mm256_loadu_si256(pb.add(i) as *const __m256i),
                            _mm256_loadu_si256(pm.add(i) as *const __m256i),
                        )
                    };
                    acc = _mm256_add_epi64(acc, _mm256_sad_epu8(_mm256_and_si256(va, vm), vb));
                    i += 32;
                }
                hsum_epi64(acc) + super::sad_u8_scalar(&a[i..n], &b[i..n], Some(&m[i..n]))
            }
        }
    }

    /// 32 要素ずつ、飽和減算で差の絶対値を作り、許容差を引いて 0 でない要素があれば不一致。
    #[target_feature(enable = "avx2")]
    unsafe fn within_u8_avx2(a: &[u8], b: &[u8], m: Option<&[u8]>, tol: u8) -> bool {
        let n = a.len().min(b.len());
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let vt = _mm256_set1_epi8(tol as i8);
        let mut i = 0usize;
        while n - i >= 32 {
            // SAFETY: i + 32 <= n。
            let (mut va, vb) = unsafe {
                (
                    _mm256_loadu_si256(pa.add(i) as *const __m256i),
                    _mm256_loadu_si256(pb.add(i) as *const __m256i),
                )
            };
            if let Some(m) = m {
                // SAFETY: m は a と同じ長さ。
                let vm = unsafe { _mm256_loadu_si256(m.as_ptr().add(i) as *const __m256i) };
                va = _mm256_and_si256(va, vm);
            }
            let d = _mm256_or_si256(_mm256_subs_epu8(va, vb), _mm256_subs_epu8(vb, va));
            let over = _mm256_subs_epu8(d, vt);
            if _mm256_testz_si256(over, over) == 0 {
                return false;
            }
            i += 32;
        }
        super::within_u8_scalar(&a[i..n], &b[i..n], m.map(|m| &m[i..n]), tol)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> u8 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 33) as u8
    }

    #[test]
    fn simd_kernels_match_scalar() {
        let k = Kernels::select();
        let s = Kernels::scalar();
        let mut seed = 7u64;
        for len in [
            0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 257, 1000,
        ] {
            for pattern in 0..4 {
                let mut gen_vec = |p: u32| -> Vec<u8> {
                    (0..len)
                        .map(|_| match p {
                            0 => lcg(&mut seed),
                            1 => 255,
                            2 => lcg(&mut seed) & 1,
                            _ => {
                                if lcg(&mut seed) < 128 {
                                    0
                                } else {
                                    255
                                }
                            }
                        })
                        .collect()
                };
                let a = gen_vec(pattern);
                let b = gen_vec(pattern);
                let m: Vec<u8> = (0..len)
                    .map(|i| if i % 3 == 0 { 0 } else { 0xFF })
                    .collect();
                assert_eq!((k.dot_u8)(&a, &b), (s.dot_u8)(&a, &b), "dot len={len}");
                assert_eq!(
                    (k.sad_u8)(&a, &b, None),
                    (s.sad_u8)(&a, &b, None),
                    "sad len={len}"
                );
                assert_eq!(
                    (k.sad_u8)(&a, &b, Some(&m)),
                    (s.sad_u8)(&a, &b, Some(&m)),
                    "sad mask len={len}"
                );
                for tol in [0u8, 1, 128, 255] {
                    assert_eq!(
                        (k.within_u8)(&a, &b, None, tol),
                        (s.within_u8)(&a, &b, None, tol)
                    );
                    assert_eq!(
                        (k.within_u8)(&a, &a, Some(&m), tol),
                        (s.within_u8)(&a, &a, Some(&m), tol)
                    );
                }
            }
        }
    }

    #[test]
    fn dot_folds_before_lane_overflow() {
        // 8,192 回 (262,144 要素) を超える長さで、全 255 の積和を確かめる
        let k = Kernels::select();
        for len in [262_144usize, 262_144 + 32, 600_000] {
            let a = vec![255u8; len];
            assert_eq!((k.dot_u8)(&a, &a), 65_025 * len as u64);
        }
    }
}
