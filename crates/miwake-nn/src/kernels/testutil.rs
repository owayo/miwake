//! 単体試験が共有する部品 (入力の値とビット列の比較)。

use super::Kernel;

/// 設定によらず、この CPU で比較できる高速カーネルをすべて返す。
pub(crate) fn fast_kernels() -> impl Iterator<Item = Kernel> {
    #[cfg(target_arch = "x86_64")]
    let avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;
    if !avx2 {
        eprintln!("skipping the AVX2 kernel: this CPU does not support it");
    }
    std::iter::once(Kernel::Fast { avx2: false }).chain(avx2.then_some(Kernel::Fast { avx2: true }))
}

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
