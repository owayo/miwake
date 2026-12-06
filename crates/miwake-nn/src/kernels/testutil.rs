//! 単体試験が共有する部品 (入力の値とビット列の比較)。

/// `[-1, 1)` の決まった値 (線形合同法)。
pub(crate) fn lcg(seed: u32, n: usize) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((s >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0
        })
        .collect()
}

/// 長さと、すべての要素のビット列が同じかどうか。
pub(crate) fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}
