//! golden の検証。変換時に ONNX Runtime で測った出力と、このクレートの出力を照らす。
//!
//! 入力は種から決まる乱数なので、ファイルには種と幅と、フレームごとの上位 2 クラスだけを記録する。

use crate::meta::{GoldenMap, GoldenRecord, Tolerance};
use crate::tensor::Tensor;

/// 残す食い違いの説明の数の上限 (残りは数だけ数える)。
const MAX_MESSAGES: usize = 16;

/// golden の入力。種 `seed` の線形合同法 (`state = state × 1664525 + 1013904223`、32 bit) で状態を
/// 進めてから、`(state >> 8) / 2^24 × 2 − 1` を NCHW の順に並べる。値は [-1, 1) で、`f32` で正確に表せる。
pub(crate) fn input(seed: u32, shape: &[usize]) -> Tensor {
    let count = shape.iter().product();
    let mut state = seed;
    let data = (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f64 / 16_777_216.0 * 2.0 - 1.0) as f32
        })
        .collect();
    Tensor::from_parts(shape.to_vec(), data)
}

/// golden の検証の結果 ([`crate::Model::verify_golden`])。
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct GoldenReport {
    /// 照らした記録 (幅) の数。
    pub records: usize,
    /// 照らしたフレームの数。
    pub frames: usize,
    /// 食い違ったフレーム (と形) の数。
    pub mismatches: usize,
    /// 記録した上位 2 つの値と、実測の値の差の最大。
    pub max_abs_error: f32,
    /// 食い違いの説明 (先頭のいくつか)。
    pub messages: Vec<String>,
}

impl GoldenReport {
    /// すべての記録が一致したかどうか。
    pub fn passed(&self) -> bool {
        self.mismatches == 0
    }

    fn fail(&mut self, message: String) {
        self.mismatches += 1;
        if self.messages.len() < MAX_MESSAGES {
            self.messages.push(message);
        }
    }

    pub(crate) fn check_map(&mut self, record: &GoldenMap, tolerance: Tolerance, out: &Tensor) {
        let [h, w] = record.size;
        self.records += 1;
        if out.shape() != [1, 1, h, w] {
            self.fail(format!("map {h}x{w}: unexpected shape {:?}", out.shape()));
            return;
        }
        for (index, (&value, &expected)) in out.data().iter().zip(&record.probabilities).enumerate()
        {
            self.frames += 1;
            let error = (value - expected).abs();
            self.max_abs_error = self.max_abs_error.max(error);
            if !error.is_finite() || error > tolerance.band(expected) {
                self.fail(format!(
                    "map {h}x{w} at {index}: {value} (expected {expected})"
                ));
            }
        }
    }

    /// 1 つの記録の出力 `[1, T, C]` を照らす。
    ///
    /// フレームごとに、argmax (最大値が複数あれば小さい ID) が記録の 1 位と同じで、記録した 2 つの
    /// クラスの値がそれぞれ許容幅 `abs + rel × |記録|` に収まれば一致。
    pub(crate) fn check(&mut self, record: &GoldenRecord, tolerance: Tolerance, out: &Tensor) {
        self.records += 1;
        if out.shape() != record.output_shape.as_slice() {
            self.fail(format!(
                "width {}: the output shape is {:?}, expected {:?}",
                record.width,
                out.shape(),
                record.output_shape
            ));
            return;
        }
        let classes = record.output_shape[2];
        for (t, (row, top2)) in out
            .data()
            .chunks_exact(classes)
            .zip(&record.top2)
            .enumerate()
        {
            self.frames += 1;
            let argmax = argmax(row);
            let mut ok = argmax == top2[0].0;
            for &(class, expected) in top2 {
                let got = row[class];
                let err = (got - expected).abs();
                // NaN は許容幅に収まらない
                if err.is_nan() || err > tolerance.band(expected) {
                    ok = false;
                }
                if err > self.max_abs_error || err.is_nan() {
                    self.max_abs_error = err;
                }
            }
            if !ok {
                let [(c1, v1), (c2, v2)] = *top2;
                self.fail(format!(
                    "width {} frame {t}: argmax {argmax} ({}), class {c1} = {} (expected {v1}), \
                     class {c2} = {} (expected {v2})",
                    record.width, row[argmax], row[c1], row[c2]
                ));
            }
        }
    }
}

/// 最大値の位置。同じ値が複数あれば小さい方。
pub(crate) fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in row.iter().enumerate().skip(1) {
        if v > row[best] {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_is_the_documented_sequence() {
        // docs/model-format.md に載せた最初の 4 つの値 (変換器の試験と同じ)
        let t = input(12345, &[1, 1, 1, 4]);
        let bits: Vec<u32> = t.data().iter().map(|v| v.to_bits()).collect();
        assert_eq!(bits, [0xbf75_8dc8, 0xbf77_870c, 0x3db0_c420, 0x3e8a_2448]);
        assert_eq!(t.shape(), &[1, 1, 1, 4]);

        let t = input(0, &[64]);
        let mut state = 0u32;
        for &v in t.data() {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let k = (state >> 8) as i64;
            // (k − 2^23) / 2^23 を正確に表す
            assert_eq!(v, (k - (1 << 23)) as f32 / 8_388_608.0);
        }
    }

    #[test]
    fn argmax_prefers_the_lowest_index_on_ties() {
        assert_eq!(argmax(&[0.1, 0.7, 0.7, 0.2]), 1);
        assert_eq!(argmax(&[0.5]), 0);
        assert_eq!(argmax(&[-1.0, -0.5, -2.0]), 1);
    }
}
