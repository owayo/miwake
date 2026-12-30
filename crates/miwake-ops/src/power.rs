//! 累乗を含む式の丸め。近似値の誤差の範囲で結果が決まらないときだけ libm に戻す。

use std::f64::consts::{LN_2, LOG2_E};

use crate::pixel::SampleMath;

/// 底を作る計算と丸める計算から累乗の近似だけを分け、自動ベクトル化できるようにする。
/// 最後の短い区間でも同じ式を使う。添字は行の先頭から数える。
pub(crate) fn map<S: Copy, T>(
    src: &[S],
    dst: &mut [T],
    exponent: f64,
    base: impl Fn(usize, S) -> f64,
    finish: impl Fn(usize, S, Power) -> T,
) {
    const BLOCK: usize = 64;
    debug_assert_eq!(src.len(), dst.len());
    for (b, (s, d)) in src.chunks(BLOCK).zip(dst.chunks_mut(BLOCK)).enumerate() {
        let mut x = [0.0; BLOCK];
        let mut p = [0.0; BLOCK];
        for (i, &v) in s.iter().enumerate() {
            x[i] = base(b * BLOCK + i, v);
        }
        for i in 0..s.len() {
            p[i] = approximate(x[i], exponent);
        }
        for (i, (out, &v)) in d.iter_mut().zip(s).enumerate() {
            let power = Power {
                x: x[i],
                exponent,
                estimate: p[i],
            };
            *out = finish(b * BLOCK + i, v, power);
        }
    }
}

pub(crate) struct Power {
    x: f64,
    exponent: f64,
    estimate: f64,
}

impl Power {
    /// `post` は後続の計算と最終的な丸めを含む単調な関数。符号付きの 0 も区別する。
    #[inline]
    pub(crate) fn round<T: SampleMath>(self, post: impl Fn(f64) -> T) -> T {
        const MIN: f64 = f64::from_bits((1023 - 150) << 52);
        const MAX: f64 = f64::from_bits((1023 + 150) << 52);
        const ERROR: f64 = f64::from_bits((1023 - 38) << 52);
        if (MIN..=MAX).contains(&self.x) && self.exponent <= 4.0 && self.exponent > 0.0 {
            let lo = post(self.estimate * (1.0 - ERROR));
            let hi = post(self.estimate * (1.0 + ERROR));
            if bytemuck::bytes_of(&lo) == bytemuck::bytes_of(&hi) {
                return lo;
            }
        }
        post(libm::pow(self.x, self.exponent))
    }
}

/// x = 2^k m、0.75 ≤ m < 1.5 に分ける。範囲外の入力でもビット演算はあふれを許し、
/// 計算した値は `Power::round` で捨てる。
#[inline]
fn approximate(x: f64, exponent: f64) -> f64 {
    let bits = x.to_bits();
    let k = (bits.wrapping_sub(0.75_f64.to_bits()) as i64 >> 52) as i32;
    let m = f64::from_bits(bits.wrapping_sub((k as u64) << 52));
    // ln(m) = 2 atanh(s)。|s| ≤ 1/5 なので 10 項の後の残差は
    // 2 (1/5)^21 / (21 (1 - 1/25)) < 2.1e-16。
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let mut log = 1.0 / 19.0;
    for i in (0..9).rev() {
        log = 1.0 / (2 * i + 1) as f64 + s2 * log;
    }
    let y = (k as f64 + (2.0 * LOG2_E * s) * log) * exponent;

    // |y| ≤ 600。仮数部の最下位が 1 になる数を足して最近接整数 n に丸め、
    // その下位ビットから 2^n を作る。|t| ≤ ln(2)/2。
    const BIAS: f64 = (3_u64 << 51) as f64;
    let biased = y + BIAS;
    let scale = f64::from_bits(1.0_f64.to_bits().wrapping_add(biased.to_bits() << 52));
    let t = (y - (biased - BIAS)) * LN_2;
    // exp(t) の 13 次までの残差は exp(|t|) |t|^14 / 14! < 6e-18。
    // 最大の誤差は y を作る加算と乗算の丸め (合わせて 2^-42 未満)。
    // 多項式の丸めと libm 側の誤差も見込み、判定には相対幅 2^-38 を使う。
    let mut exp = 1.0;
    for i in (1..=13).rev() {
        exp = 1.0 + (t * (1.0 / i as f64)) * exp;
    }
    scale * exp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimate_covers_the_full_exponent_range() {
        // 仮数部の区間の両端 (0.75 と 1.5) と、その内側を各指数で試す。
        for k in -150..=150 {
            let scale = f64::from_bits(((k + 1023) as u64) << 52);
            for i in 0..=128 {
                let x = scale * (0.75 + 0.75 * i as f64 / 128.0);
                for e in [0.01, 1.0 / 2.4, 1.0 / 2.2, 2.4, 3.999, 4.0] {
                    let relative = approximate(x, e) / libm::pow(x, e) - 1.0;
                    assert!(relative.abs() < 2e-13, "{x}^{e}: {relative}");
                }
            }
        }
    }

    #[test]
    fn rounds_both_sides_of_f32_midpoints_like_libm() {
        for e in [0.1, 1.0 / 2.4, 1.0, 2.4, 4.0, 5.0] {
            for y in [0.125_f32, 0.499, 1.0, 19.0] {
                let midpoint = (y as f64 + y.next_up() as f64) * 0.5;
                let x = libm::pow(midpoint, 1.0 / e);
                let inputs: [f64; 129] =
                    std::array::from_fn(|i| f64::from_bits(x.to_bits() - 64 + i as u64));
                let mut out = [0.0_f32; 129];
                map(
                    &inputs,
                    &mut out,
                    e,
                    |_, v| v,
                    |_, _, p| p.round(|v| v as f32),
                );
                assert_eq!([out[0], out[128]], [y, y.next_up()]);
                for (v, result) in inputs.into_iter().zip(out) {
                    assert_eq!(result.to_bits(), (libm::pow(v, e) as f32).to_bits());
                }
            }
        }
    }
}
