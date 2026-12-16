//! 演算のカーネル。
//!
//! 経路は 2 つある。基準の経路 ([`Kernel::Reference`]) は定義どおりのスカラの実装で、1 スレッドで動く。
//! 速い経路 ([`Kernel::Fast`]) は、行列の積を AVX2 で計算し、[`Execution`] の `parallelism` が
//! `Auto` なら並列に、`Serial` なら呼んだスレッドだけで動く。どれも各要素の演算の順序
//! (積と和をそれぞれ `f32` に丸め、決まった順に足す。FMA は使わない) が同じなので、結果のビット列は
//! 0 の符号まで同じ。
//!
//! 中断と期限は、演算の区切りで [`Execution::check`] を呼んで確かめる。並列にするのは
//! `miwake_core::parallel` の補助関数だけで、Rayon を直には使わない。

pub(crate) mod conv;
pub(crate) mod elementwise;
pub(crate) mod gemm;
pub(crate) mod layout;
pub(crate) mod norm;
pub(crate) mod pool;
#[cfg(test)]
pub(crate) mod testutil;
pub(crate) mod widen;

use miwake_core::{Execution, Parallelism, parallel};

/// カーネルの経路。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kernel {
    /// 定義どおりのスカラの実装 (1 スレッド)。
    Reference,
    /// 速い実装。`avx2` なら行列の積を AVX2 で計算する。並列にするかどうかは [`Execution`] に従う。
    Fast { avx2: bool },
}

impl Kernel {
    /// 速い経路を CPU と `miwake_core::simd::level()` から選ぶ。
    pub(crate) fn fast() -> Kernel {
        #[cfg(target_arch = "x86_64")]
        {
            use miwake_core::simd::{self, SimdLevel};
            if matches!(simd::level(), SimdLevel::Avx2 | SimdLevel::Avx512)
                && std::arch::is_x86_feature_detected!("avx2")
            {
                return Kernel::Fast { avx2: true };
            }
        }
        Kernel::Fast { avx2: false }
    }

    /// この経路で演算の内側のループに使う並列。基準の経路は `execution` によらず直列。
    pub(crate) fn parallelism(self, execution: &Execution) -> Parallelism {
        match self {
            Kernel::Reference => Parallelism::Serial,
            Kernel::Fast { .. } => execution.parallelism,
        }
    }
}

/// 行 (最後の軸) ごとの処理を回す。`parallelism` が `Auto` で大きければ並列にする。`f` は行の番号と
/// 行を受け取る。
pub(crate) fn for_rows(
    out: &mut [f32],
    inner: usize,
    parallelism: Parallelism,
    f: impl Fn(usize, &mut [f32]) + Sync,
) {
    const TASK: usize = 1 << 14;
    if inner == 0 || out.is_empty() {
        return;
    }
    let per = (TASK / inner).max(1);
    parallel::for_each_chunk_mut(
        parallelism.when(out.len() > TASK),
        out,
        per * inner,
        |t, chunk| {
            for (r, row) in chunk.chunks_mut(inner).enumerate() {
                f(t * per + r, row);
            }
        },
    );
}

/// 行優先の歩幅。
pub(crate) fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1; shape.len()];
    for d in (0..shape.len().saturating_sub(1)).rev() {
        s[d] = s[d + 1] * shape[d + 1];
    }
    s
}

/// 形 `shape` の `r` 番目の行 (最後の軸を除いた添字) の、歩幅 `strides` での位置。
pub(crate) fn row_offset(mut r: usize, shape: &[usize], strides: &[usize]) -> usize {
    let mut off = 0;
    for d in (0..shape.len().saturating_sub(1)).rev() {
        let n = shape[d];
        off += (r % n) * strides[d];
        r /= n;
    }
    off
}

/// 並列のタスクが、互いに重ならない区画へ書き込むための出力。
#[derive(Clone, Copy)]
pub(crate) struct SharedOut {
    ptr: *mut f32,
    len: usize,
}

// SAFETY: 書き込みは `slice` の約束 (区画が重ならない) の下でだけ行う。
unsafe impl Send for SharedOut {}
// SAFETY: 同上。
unsafe impl Sync for SharedOut {}

impl SharedOut {
    pub(crate) fn new(out: &mut [f32]) -> SharedOut {
        SharedOut {
            ptr: out.as_mut_ptr(),
            len: out.len(),
        }
    }

    /// `[start, start + len)` を書き込み用に借りる。
    ///
    /// # Safety
    ///
    /// 借りている間、同じ区画をほかのタスクが借りないこと。元の `&mut [f32]` は `SharedOut` を
    /// 使い終わるまで触らないこと。
    pub(crate) unsafe fn slice<'a>(&self, start: usize, len: usize) -> &'a mut [f32] {
        assert!(start <= self.len && len <= self.len - start);
        // SAFETY: 範囲は確かめた。重ならないことは呼び出し側が約束する。
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(start), len) }
    }

    /// `start` 番目の要素へのポインタ。`[start, start + span)` が出力の中にあることを確かめる。
    ///
    /// 参照を作らないので、範囲の中に、ほかのタスクが書く要素が挟まっていてもよい (行をまたぐ区画の、
    /// ほかの列)。ポインタを通して読み書きしてよいのは、[`SharedOut::slice`] と同じく、この
    /// タスクの区画の要素だけ。AVX2 の行列の積が使う。
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn ptr(&self, start: usize, span: usize) -> *mut f32 {
        assert!(start <= self.len && span <= self.len - start);
        // SAFETY: start は出力の中 (上で確かめた)。
        unsafe { self.ptr.add(start) }
    }
}
