//! 8 行 (転置後は 8 列) の DCT を同時に計算する。

use std::arch::x86_64::*;

use super::{Block, EVEN, ODD, Quantizer, ZIGZAG};

#[inline]
#[target_feature(enable = "avx2")]
fn transpose(x: [__m128i; 8]) -> [__m128i; 8] {
    let mut a = x;
    for i in (0..8).step_by(2) {
        a[i] = _mm_unpacklo_epi16(x[i], x[i + 1]);
        a[i + 1] = _mm_unpackhi_epi16(x[i], x[i + 1]);
    }
    let mut b = a;
    for i in [0, 1, 4, 5] {
        b[i] = _mm_unpacklo_epi32(a[i], a[i + 2]);
        b[i + 2] = _mm_unpackhi_epi32(a[i], a[i + 2]);
    }
    let mut out = b;
    for (i, j) in [0, 2, 1, 3].into_iter().enumerate() {
        out[i * 2] = _mm_unpacklo_epi64(b[j], b[j + 4]);
        out[i * 2 + 1] = _mm_unpackhi_epi64(b[j], b[j + 4]);
    }
    out
}

/// a と b の対応する要素を隣り合わせにして、積和を 32 ビットで求める。
#[inline]
#[target_feature(enable = "avx2")]
fn dot(a: __m128i, b: __m128i, weights: [i16; 2]) -> __m256i {
    let ab = _mm256_set_m128i(_mm_unpackhi_epi16(a, b), _mm_unpacklo_epi16(a, b));
    let [lo, hi] = weights;
    let coeff = i32::from(lo as u16) | (i32::from(hi) << 16);
    _mm256_madd_epi16(ab, _mm256_set1_epi32(coeff))
}

#[inline]
#[target_feature(enable = "avx2")]
fn transform<const SHIFT: i32>(x: [__m128i; 8]) -> [__m128i; 8] {
    // 横方向の出力は絶対値が 4096 以下。積和に入るまでの和差は最大 4 項なので
    // 縦方向でも i16 に収まる。積和と丸めだけ i32 を使う。
    let sums: [_; 4] = std::array::from_fn(|i| _mm_add_epi16(x[i], x[7 - i]));
    let diff: [_; 4] = std::array::from_fn(|i| _mm_sub_epi16(x[i], x[7 - i]));
    let round = |v| {
        let v = _mm256_add_epi32(v, _mm256_set1_epi32(1 << (SHIFT - 1)));
        let v = _mm256_srai_epi32::<SHIFT>(v);
        _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v))
    };
    let mut out = x;
    for k in 0..4 {
        let pair = |a, b| {
            if k % 2 == 0 {
                _mm_add_epi16(a, b)
            } else {
                _mm_sub_epi16(a, b)
            }
        };
        out[2 * k] = round(dot(pair(sums[0], sums[3]), pair(sums[1], sums[2]), EVEN[k]));
        let [a, b, c, d] = ODD[k];
        out[2 * k + 1] = round(_mm256_add_epi32(
            dot(diff[0], diff[1], [a, b]),
            dot(diff[2], diff[3], [c, d]),
        ));
    }
    out
}

// 係数本体の並べ替えを省く。各行の 8 ビットをジグザグ順のマスクに広げる表。
static AC_BITS: [[u64; 256]; 8] = {
    let mut bits = [[0; 256]; 8];
    let mut k = 1;
    while k < 64 {
        let pos = ZIGZAG[k];
        let mut mask = 0;
        while mask < 256 {
            if mask & (1 << (pos % 8)) != 0 {
                bits[pos / 8][mask] |= 1 << k;
            }
            mask += 1;
        }
        k += 1;
    }
    bits
};

#[target_feature(enable = "avx2")]
pub(in crate::jpeg) fn block(data: &[u8], stride: usize, q: &Quantizer) -> Block {
    let mut x = [_mm_setzero_si128(); 8];
    for i in 0..8 {
        let row = data[i * stride..].first_chunk::<8>().unwrap();
        let v = _mm_cvtsi64_si128(i64::from_le_bytes(*row));
        x[i] = _mm_sub_epi16(_mm_cvtepu8_epi16(v), _mm_set1_epi16(128));
    }
    let horizontal = transform::<11>(transpose(x));
    let vertical = transform::<15>(transpose(horizontal));
    let mut values = [0i16; 64];
    let mut ac = 0;
    for row in (0..8).step_by(2) {
        let v = _mm256_set_m128i(vertical[row + 1], vertical[row]);
        let i = row * 8;
        // SAFETY: i は 0, 16, 32, 48。どの配列も 64 要素で、境界をまたがず
        // 16 要素ずつ読み書きできる。いずれもアラインメントの制約はない。
        let quantized = unsafe {
            let scale = _mm256_loadu_si256(q.scale.as_ptr().add(i).cast());
            let bias = _mm256_loadu_si256(q.bias.as_ptr().add(i).cast());
            let magnitude = _mm256_mulhi_epi16(_mm256_add_epi16(_mm256_abs_epi16(v), bias), scale);
            let result = _mm256_sign_epi16(magnitude, v);
            _mm256_storeu_si256(values.as_mut_ptr().add(i).cast(), result);
            result
        };
        // 飽和しても 0/非 0 は変わらない。
        let packed = _mm_packs_epi16(
            _mm256_castsi256_si128(quantized),
            _mm256_extracti128_si256::<1>(quantized),
        );
        let mask = !_mm_movemask_epi8(_mm_cmpeq_epi8(packed, _mm_setzero_si128())) as u16;
        ac |= AC_BITS[row][usize::from(mask as u8)] | AC_BITS[row + 1][usize::from(mask >> 8)];
    }
    Block { values, ac }
}
