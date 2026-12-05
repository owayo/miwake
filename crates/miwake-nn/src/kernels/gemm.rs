//! 行列の積 `C = init + A · B`。畳み込みと matmul の本体。
//!
//! C の各要素は、`init` (行ごとのバイアスか 0) から始めて、k の小さい順に `a[i][k] × b[k][j]` を 1 つずつ
//! 足す。積と和はそれぞれ `f32` に丸める (FMA は使わない)。
//!
//! 速い経路は、B を `NR` 列ずつの帯に並べ直し (足りない列は 0 で埋める)、k を `KC` ごとの区間に分けて
//! 計算する。区間の途中の和は C に書いて、次の区間で読み戻す。`f32` の値を置いて戻すだけなので、
//! 足す順序も丸めも変わらない。埋めた列の結果は捨てる。タイルの大きさ・タスクの分け方・スレッドの数・
//! 並列か直列か・命令の幅を変えても、結果のビット列は経路によらない。

use std::borrow::Cow;
use std::ops::Range;

use miwake_core::{Execution, Parallelism, Result, parallel};

use super::{Kernel, SharedOut};

/// Widen a contiguous panel with a single CPU dispatch for the whole slice.
pub(crate) fn widen(src: &[half::f16], dst: &mut [f32], kernel: Kernel) {
    assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if matches!(kernel, Kernel::Fast { avx2: true }) && std::arch::is_x86_feature_detected!("f16c")
    {
        // SAFETY: F16C is available and both slices have the same length.
        unsafe { widen_x86(src, dst) };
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
        *out = crate::format::f16_to_f32(v.to_bits());
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
unsafe fn widen_x86(src: &[half::f16], dst: &mut [f32]) {
    use std::arch::x86_64::{_mm_loadu_si128, _mm256_cvtph_ps, _mm256_storeu_ps};
    let (input, tail) = src.as_chunks::<8>();
    let (output, rest) = dst.as_chunks_mut::<8>();
    for (a, b) in input.iter().zip(output) {
        // SAFETY: the arrays contain exactly 16 input and 32 output bytes.
        unsafe {
            let bits = _mm_loadu_si128(a.as_ptr().cast());
            _mm256_storeu_ps(b.as_mut_ptr(), _mm256_cvtph_ps(bits));
        }
    }
    for (a, b) in tail.iter().zip(rest) {
        *b = a.to_f32();
    }
}

/// A dense matrix stored in logical row order.
#[derive(Clone, Copy)]
pub(crate) enum Matrix<'a> {
    Float(&'a [f32]),
    Half(&'a [half::f16]),
}

impl Matrix<'_> {
    fn len(self) -> usize {
        match self {
            Self::Float(v) => v.len(),
            Self::Half(v) => v.len(),
        }
    }

    pub(super) fn row(&self, range: Range<usize>) -> Cow<'_, [f32]> {
        match self {
            Self::Float(v) => Cow::Borrowed(&v[range]),
            Self::Half(v) => Cow::Owned(
                v[range]
                    .iter()
                    .map(|x| crate::format::f16_to_f32(x.to_bits()))
                    .collect(),
            ),
        }
    }

    /// Borrow the f32 panel or widen just the half values used by this task.
    fn panel<'a>(
        &'a self,
        stride: usize,
        rows: Range<usize>,
        pc: usize,
        kc: usize,
        scratch: &'a mut Vec<f32>,
        kernel: Kernel,
    ) -> (&'a [f32], usize) {
        match self {
            Self::Float(v) => (&v[rows.start * stride + pc..], stride),
            Self::Half(v) => {
                scratch.resize(rows.len() * kc, 0.0);
                for (row, dst) in rows.zip(scratch.chunks_exact_mut(kc)) {
                    let start = row * stride + pc;
                    widen(&v[start..start + kc], dst, kernel);
                }
                (scratch, kc)
            }
        }
    }
}

pub(crate) fn pack_half_rhs(values: &[half::f16], k: usize, n: usize, kernel: Kernel) -> Vec<f32> {
    let mut packed = vec![0.0; packed_len(k as u64, n as u64) as usize];
    for (strip, block) in packed.chunks_exact_mut(k * NR).enumerate() {
        let j = strip * NR;
        let cols = NR.min(n - j);
        for (r, dst) in block.as_chunks_mut::<NR>().0.iter_mut().enumerate() {
            widen(
                &values[r * n + j..r * n + j + cols],
                &mut dst[..cols],
                kernel,
            );
        }
    }
    packed
}

/// `C (m × n) = init + A (m × k) · B (k × n)`。A と C は行優先で、隙間なく並ぶ。
pub(crate) struct Gemm<'a> {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub a: Matrix<'a>,
    pub b: Rhs<'a>,
    /// 行ごとの初期値。`None` なら 0。
    pub bias: Option<&'a [f32]>,
    /// 結果に ReLU を掛ける。
    pub relu: bool,
}

impl Gemm<'_> {
    #[inline]
    fn init(&self, i: usize) -> f32 {
        self.bias.map_or(0.0, |b| b[i])
    }

    #[inline]
    fn finish(&self, v: f32) -> f32 {
        if self.relu { relu(v) } else { v }
    }
}

/// 右の行列 B (`k × n`)。
#[derive(Clone, Copy)]
pub(crate) enum Rhs<'a> {
    /// 行優先で隙間なく並んだ行列。
    Dense(&'a [f32]),
    Packed(&'a [f32]),
    /// 畳み込みの入力 1 枚を im2col で並べた行列。並べた行列は作らず、入力から直接読む。
    Im2col(Im2col<'a>),
}

/// 入力 `[C, H, W]` の im2col。行は `(c, ky, kx)`、列は出力の位置 `(oy, ox)` の順。入力の外 (埋め草) は 0。
#[derive(Clone, Copy)]
pub(crate) struct Im2col<'a> {
    pub x: &'a [f32],
    pub h: usize,
    pub w: usize,
    pub kh: usize,
    pub kw: usize,
    /// 縦と横のストライド。
    pub stride: [usize; 2],
    /// 上と左の埋め草。
    pub pad: [usize; 2],
    /// 出力の幅。
    pub ow: usize,
}

impl Im2col<'_> {
    /// 行 `kk` = `(c, ky, kx)` の、出力の位置 `(oy, ox)` の値。
    #[inline]
    fn value(&self, kk: usize, oy: usize, ox: usize) -> f32 {
        let (ci, ky, kx) = (
            kk / (self.kh * self.kw),
            kk / self.kw % self.kh,
            kk % self.kw,
        );
        let iy = (oy * self.stride[0] + ky).wrapping_sub(self.pad[0]);
        let ix = (ox * self.stride[1] + kx).wrapping_sub(self.pad[1]);
        if iy < self.h && ix < self.w {
            self.x[(ci * self.h + iy) * self.w + ix]
        } else {
            0.0
        }
    }

    /// `k × n` の行列を作る (基準の経路が使う)。
    fn materialize(&self, k: usize, n: usize) -> Vec<f32> {
        let mut col = vec![0.0f32; k * n];
        for (kk, row) in col.chunks_exact_mut(n).enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = self.value(kk, j / self.ow, j % self.ow);
            }
        }
        col
    }

    /// 列 `[j0, j0 + cols)` を `dst` (k 行 × `NR` 列) に並べる。
    fn pack(&self, k: usize, j0: usize, cols: usize, dst: &mut [f32]) {
        // 水平ストライド 1 の帯が画像の 1 行に収まるときは、窓の各行から連続した NR 要素を読める。
        let ox = j0 % self.ow;
        if cols == NR
            && self.stride[1] == 1
            && self.ow - ox >= NR
            && let Some(x) = ox.checked_sub(self.pad[1])
            && self.w.saturating_sub(x) >= self.kw + (NR - 1)
            && self.h != 0
        {
            let top = j0 / self.ow * self.stride[0];
            let plane_len = self.h * self.w;
            for (plane, packed) in self
                .x
                .chunks_exact(plane_len)
                .zip(dst.chunks_exact_mut(self.kh * self.kw * NR))
            {
                for (ky, taps) in packed.chunks_exact_mut(self.kw * NR).enumerate() {
                    let y = (top + ky).wrapping_sub(self.pad[0]);
                    if y >= self.h {
                        taps.fill(0.0);
                        continue;
                    }
                    let start = y * self.w + x;
                    for (kx, row) in taps.as_chunks_mut::<NR>().0.iter_mut().enumerate() {
                        row.copy_from_slice(&plane[start + kx..start + kx + NR]);
                    }
                }
            }
            return;
        }
        // 列ごとの、窓の左上の (埋め草を含めた) 入力の位置
        let mut top = [0usize; NR];
        let mut left = [0usize; NR];
        for c in 0..cols {
            let p = j0 + c;
            top[c] = p / self.ow * self.stride[0];
            left[c] = p % self.ow * self.stride[1];
        }
        let window = self.kh * self.kw;
        for (kk, row) in dst.as_chunks_mut::<NR>().0.iter_mut().take(k).enumerate() {
            let (ci, ky, kx) = (kk / window, kk / self.kw % self.kh, kk % self.kw);
            let plane = &self.x[ci * self.h * self.w..(ci + 1) * self.h * self.w];
            for c in 0..cols {
                let iy = (top[c] + ky).wrapping_sub(self.pad[0]);
                let ix = (left[c] + kx).wrapping_sub(self.pad[1]);
                row[c] = if iy < self.h && ix < self.w {
                    plane[iy * self.w + ix]
                } else {
                    0.0
                };
            }
            row[cols..].fill(0.0);
        }
    }
}

impl Rhs<'_> {
    /// 列 `[j0, j0 + cols)` (`cols <= NR`) を `dst` (k 行 × `NR` 列) に並べる。足りない列は 0。
    fn pack(&self, k: usize, n: usize, j0: usize, cols: usize, dst: &mut [f32]) {
        match self {
            Rhs::Dense(b) => {
                for (kk, row) in dst.as_chunks_mut::<NR>().0.iter_mut().take(k).enumerate() {
                    row[..cols].copy_from_slice(&b[kk * n + j0..kk * n + j0 + cols]);
                    row[cols..].fill(0.0);
                }
            }
            Rhs::Packed(_) => unreachable!("already packed"),
            Rhs::Im2col(im) => im.pack(k, j0, cols, dst),
        }
    }
}

/// ReLU。`x > 0` なら `x`、それ以外 (`-0`、NaN を含む) は `+0`。
#[inline]
pub(crate) fn relu(v: f32) -> f32 {
    if v > 0.0 { v } else { 0.0 }
}

/// 経路を選んで計算する。`parallelism` が `Serial` なら呼び出したスレッドだけで計算する (利用者が
/// 直列を選んだときと、外側で並列にしているとき)。
pub(crate) fn gemm(
    g: &Gemm<'_>,
    c: &mut [f32],
    execution: &Execution,
    kernel: Kernel,
    parallelism: Parallelism,
) -> Result<()> {
    assert!(g.a.len() == g.m * g.k && c.len() == g.m * g.n);
    assert!(g.bias.is_none_or(|b| b.len() == g.m));
    match g.b {
        Rhs::Packed(b) => assert_eq!(b.len() as u64, packed_len(g.k as u64, g.n as u64)),
        Rhs::Dense(b) => assert_eq!(b.len(), g.k * g.n),
        Rhs::Im2col(im) => {
            let channels = g.k / (im.kh * im.kw);
            assert!(channels * im.kh * im.kw == g.k && im.x.len() == channels * im.h * im.w);
            assert!(g.n == 0 || (im.ow > 0 && g.n.is_multiple_of(im.ow)));
        }
    }
    match kernel {
        Kernel::Reference => reference(g, c, execution),
        Kernel::Fast { avx2 } => {
            let isa = if avx2 { Isa::Avx2 } else { Isa::Portable };
            fast(g, c, execution, isa, parallelism)
        }
    }
}

/// 定義どおりの計算。
fn reference(g: &Gemm<'_>, c: &mut [f32], execution: &Execution) -> Result<()> {
    let col;
    let b = match g.b {
        Rhs::Packed(_) => unreachable!("reference uses the logical weights"),
        Rhs::Dense(b) => b,
        Rhs::Im2col(im) => {
            col = im.materialize(g.k, g.n);
            &col
        }
    };
    for i in 0..g.m {
        execution.check()?;
        let a_row = g.a.row(i * g.k..(i + 1) * g.k);
        for j in 0..g.n {
            let mut s = g.init(i);
            for (kk, &av) in a_row.iter().enumerate() {
                s += av * b[kk * g.n + j];
            }
            c[i * g.n + j] = g.finish(s);
        }
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Isa {
    Avx2,
    Portable,
}

/// マイクロタイルの行数。
const MR: usize = 4;
/// マイクロタイルの列数 (B の帯の幅)。
const NR: usize = 16;
/// k の区間の長さ。B の帯の 1 区間 (`KC × NR`) が L1 に収まる大きさ。
const KC: usize = 256;
/// 1 タスクの行数の上限 (`MR` の倍数)。
const MC: usize = 32;
/// 1 タスクの帯の数の上限。
const NC: usize = 16;
/// 行がこれ以下の `Dense` は、端の帯だけ並べ直す (並べ直す手間が引き合わない)。
const PACK_ROWS: usize = 16;
/// 積和の回数がこれより少なければ、並列にしない (分ける手間の方が大きい)。
pub(crate) const SMALL: usize = 1 << 15;

/// C をタスク (`mc` 行 × `nc` 帯) に分け、各タスクの中を k の区間 → 帯 → `MR` 行のタイルの順に計算する。
fn fast(
    g: &Gemm<'_>,
    c: &mut [f32],
    execution: &Execution,
    isa: Isa,
    parallelism: Parallelism,
) -> Result<()> {
    if g.m == 0 || g.n == 0 {
        return Ok(());
    }
    if g.k == 0 {
        for (i, row) in c.chunks_exact_mut(g.n).enumerate() {
            row.fill(g.finish(g.init(i)));
        }
        return Ok(());
    }
    let large = g.m.saturating_mul(g.n).saturating_mul(g.k) >= SMALL;
    let parallelism = parallelism.when(large);
    let strips = g.n.div_ceil(NR);

    // 帯 `[packed_from, strips)` を並べ直す。それより左の帯は Dense をそのまま読む
    let packed_from = match g.b {
        Rhs::Packed(_) => strips,
        Rhs::Dense(_) if g.m <= PACK_ROWS => g.n / NR,
        _ => 0,
    };
    let mut packed = vec![0.0f32; (strips - packed_from) * g.k * NR];
    let pack = |s: usize, dst: &mut [f32]| {
        let j0 = (packed_from + s) * NR;
        g.b.pack(g.k, g.n, j0, NR.min(g.n - j0), dst);
    };
    if large {
        // 大きな積は並べ直しにも時間がかかるので、その前に確かめる
        execution.check()?;
    }
    parallel::for_each_chunk_mut(parallelism, &mut packed, g.k * NR, pack);
    // 帯 s の k 行目からの区間と、行の間隔
    let strip = |s: usize, pc: usize| -> (&[f32], usize) {
        match g.b {
            Rhs::Packed(b) => (&b[(s * g.k + pc) * NR..], NR),
            Rhs::Dense(b) if s < packed_from => (&b[pc * g.n + s * NR..], g.n),
            _ => (&packed[((s - packed_from) * g.k + pc) * NR..], NR),
        }
    };

    let (mc, nc) = partition(g.m, strips, parallelism);
    let col_tasks = strips.div_ceil(nc);
    let tasks = g.m.div_ceil(mc) * col_tasks;
    let out = SharedOut::new(c);
    let task = |t: usize| -> Result<()> {
        execution.check()?;
        let (i0, s0) = (t / col_tasks * mc, t % col_tasks * nc);
        let (i1, s1) = ((i0 + mc).min(g.m), (s0 + nc).min(strips));
        let mut scratch = Vec::new();
        let mut pc = 0;
        while pc < g.k {
            let kc = KC.min(g.k - pc);
            let span = Span {
                kc,
                first: pc == 0,
                last: pc + kc == g.k,
            };
            let (panel, lda) = g.a.panel(
                g.k,
                i0..i1,
                pc,
                kc,
                &mut scratch,
                Kernel::Fast {
                    avx2: isa == Isa::Avx2,
                },
            );
            for s in s0..s1 {
                let (b, ldb) = strip(s, pc);
                let (j, cols) = (s * NR, NR.min(g.n - s * NR));
                let mut i = i0;
                while i < i1 {
                    let rows = MR.min(i1 - i);
                    let a = &panel[(i - i0) * lda..];
                    match rows {
                        4 => tile::<4>(g, out, isa, i, j, cols, span, a, lda, b, ldb),
                        3 => tile::<3>(g, out, isa, i, j, cols, span, a, lda, b, ldb),
                        2 => tile::<2>(g, out, isa, i, j, cols, span, a, lda, b, ldb),
                        _ => tile::<1>(g, out, isa, i, j, cols, span, a, lda, b, ldb),
                    }
                    i += rows;
                }
            }
            pc += kc;
        }
        Ok(())
    };
    parallel::try_for_each_index(parallelism, tasks, task)
}

/// Upper bound even if every column strip runs concurrently in a caller's thread pool.
pub(crate) fn half_panel_scratch(rows: u64, k: u64, columns: u64) -> u64 {
    rows.saturating_mul(k.min(KC as u64))
        .saturating_mul(columns.div_ceil(NR as u64))
        .max(k)
}

/// タスクの大きさ (行の数、帯の数)。並列のときは、スレッドの数の 2 倍以上のタスクになるまで小さくする。
/// 分け方は結果を変えない。
fn partition(m: usize, strips: usize, parallelism: Parallelism) -> (usize, usize) {
    let (mut mc, mut nc) = (MC, NC);
    if parallelism == Parallelism::Auto {
        let want = 2 * parallel::thread_count_hint(parallelism);
        let tasks = |mc: usize, nc: usize| m.div_ceil(mc) * strips.div_ceil(nc);
        while tasks(mc, nc) < want && nc > 4 {
            nc /= 2;
        }
        while tasks(mc, nc) < want && mc > MR {
            mc /= 2;
        }
        while tasks(mc, nc) < want && nc > 1 {
            nc /= 2;
        }
    }
    (mc, nc)
}

/// k の区間 `[pc, pc + kc)`。`first` なら初期値から、`last` なら最後に `finish` を掛けて書く。
#[derive(Clone, Copy)]
struct Span {
    kc: usize,
    first: bool,
    last: bool,
}

/// 行 `[i, i + R)` × 列 `[j, j + cols)` に、k の区間の積和を足す。`b` は帯の区間 (kc 行、行の間隔 `ldb`)。
fn tile<const R: usize>(
    g: &Gemm<'_>,
    out: SharedOut,
    isa: Isa,
    i: usize,
    j: usize,
    cols: usize,
    span: Span,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
) {
    let mut acc = [[0.0f32; NR]; R];
    for (r, row) in acc.iter_mut().enumerate() {
        if span.first {
            *row = [g.init(i + r); NR];
        } else {
            // SAFETY: 行 i + r の [j, j + cols) はこのタスクの区画の中にあり、ほかのタスクは触らない。
            let c = unsafe { out.slice((i + r) * g.n + j, cols) };
            row[..cols].copy_from_slice(c);
        }
    }
    match isa {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => x86::tile::<R>(span.kc, a, lda, b, ldb, &mut acc),
        _ => tile_portable::<R>(span.kc, a, lda, b, ldb, &mut acc),
    }
    for (r, row) in acc.iter().enumerate() {
        // SAFETY: 同上。
        let c = unsafe { out.slice((i + r) * g.n + j, cols) };
        for (o, &v) in c.iter_mut().zip(row) {
            *o = if span.last { g.finish(v) } else { v };
        }
    }
}

/// 移植性のあるタイル。コンパイラがベクトル化する。`a` は R 行 (行の間隔 `lda`)、`b` は kc 行 (間隔 `ldb`)。
#[inline(always)]
fn tile_portable<const R: usize>(
    kc: usize,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    acc: &mut [[f32; NR]; R],
) {
    for kk in 0..kc {
        let brow: &[f32; NR] = b[kk * ldb..kk * ldb + NR]
            .try_into()
            .expect("the row has NR elements");
        for (r, row) in acc.iter_mut().enumerate() {
            let av = a[r * lda + kk];
            for (o, &bv) in row.iter_mut().zip(brow) {
                *o += av * bv;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::NR;

    /// AVX2 のタイル。`Isa::Avx2` は `Kernel::fast` が AVX2 を確かめたときだけ選ばれる。
    pub(super) fn tile<const R: usize>(
        kc: usize,
        a: &[f32],
        lda: usize,
        b: &[f32],
        ldb: usize,
        acc: &mut [[f32; NR]; R],
    ) {
        assert!(kc >= 1 && R >= 1);
        assert!(a.len() >= (R - 1) * lda + kc && b.len() >= (kc - 1) * ldb + NR);
        // SAFETY: AVX2 は選択時に確かめた。読む範囲は上で確かめた。
        unsafe { tile_avx2::<R>(kc, a.as_ptr(), lda, b.as_ptr(), ldb, acc) }
    }

    /// # Safety
    ///
    /// CPU が AVX2 を持つこと。`a` から R 行 (間隔 `lda`) × kc 列、`b` から kc 行 (間隔 `ldb`) × NR 列を
    /// 読めること。
    #[target_feature(enable = "avx2")]
    unsafe fn tile_avx2<const R: usize>(
        kc: usize,
        a: *const f32,
        lda: usize,
        b: *const f32,
        ldb: usize,
        acc: &mut [[f32; NR]; R],
    ) {
        let mut v = [[_mm256_setzero_ps(); 2]; R];
        for (dst, row) in v.iter_mut().zip(acc.iter()) {
            // SAFETY: row は NR = 16 要素。
            *dst = unsafe {
                [
                    _mm256_loadu_ps(row.as_ptr()),
                    _mm256_loadu_ps(row.as_ptr().add(8)),
                ]
            };
        }
        for kk in 0..kc {
            // SAFETY: kk < kc で、b の kk 行目の NR 要素は読める。
            let (b0, b1) = unsafe {
                (
                    _mm256_loadu_ps(b.add(kk * ldb)),
                    _mm256_loadu_ps(b.add(kk * ldb + 8)),
                )
            };
            for (r, row) in v.iter_mut().enumerate() {
                // SAFETY: a は R 行 (間隔 lda) × kc 列。
                let av = _mm256_set1_ps(unsafe { *a.add(r * lda + kk) });
                row[0] = _mm256_add_ps(row[0], _mm256_mul_ps(av, b0));
                row[1] = _mm256_add_ps(row[1], _mm256_mul_ps(av, b1));
            }
        }
        for (row, src) in acc.iter_mut().zip(&v) {
            // SAFETY: row は NR = 16 要素。
            unsafe {
                _mm256_storeu_ps(row.as_mut_ptr(), src[0]);
                _mm256_storeu_ps(row.as_mut_ptr().add(8), src[1]);
            }
        }
    }
}

/// matmul。`a` は `[..., m, k]`、`b` は `[..., k, n]` (前の軸は `a` と同じ) か `[k, n]`。
pub(crate) fn matmul(
    a: &[f32],
    a_shape: &[usize],
    b: &[f32],
    b_shape: &[usize],
    out: &mut [f32],
    execution: &Execution,
    kernel: Kernel,
) -> Result<()> {
    let (ra, rb) = (a_shape.len(), b_shape.len());
    let (m, k, n) = (a_shape[ra - 2], a_shape[ra - 1], b_shape[rb - 1]);
    let batch: usize = a_shape[..ra - 2].iter().product();
    if batch == 0 || m == 0 || n == 0 {
        return Ok(());
    }
    let parallelism = kernel.parallelism(execution);
    if rb == 2 {
        // 右が共通の行列なら、前の軸を行にまとめた 1 つの積と同じ
        let g = Gemm {
            m: batch * m,
            n,
            k,
            a: Matrix::Float(a),
            b: Rhs::Dense(b),
            bias: None,
            relu: false,
        };
        return gemm(&g, out, execution, kernel, parallelism);
    }
    let item = |bi: usize, c: &mut [f32], parallelism: Parallelism| {
        let g = Gemm {
            m,
            n,
            k,
            a: Matrix::Float(&a[bi * m * k..(bi + 1) * m * k]),
            b: Rhs::Dense(&b[bi * k * n..(bi + 1) * k * n]),
            bias: None,
            relu: false,
        };
        gemm(&g, c, execution, kernel, parallelism)
    };
    if batch > 1 && m.saturating_mul(n).saturating_mul(k) < SMALL {
        // 小さい積がたくさんあるとき (注意機構の頭ごとの積) は、積ごとに並列にし、積の中は直列にする
        parallel::try_for_each_chunk_mut(parallelism, out, m * n, |bi, c| {
            item(bi, c, Parallelism::Serial)
        })
    } else {
        // 積を順に計算し、積の中で (利用者が選んだとおりに) 並列にする
        out.chunks_mut(m * n)
            .enumerate()
            .try_for_each(|(bi, c)| item(bi, c, parallelism))
    }
}

/// 積 1 つで B を並べ直す作業領域の要素数の上限 (`k × n` の列を `NR` の倍数に切り上げたもの)。
pub(crate) fn packed_len(k: u64, n: u64) -> u64 {
    let nr = NR as u64;
    k.saturating_mul(n.div_ceil(nr).saturating_mul(nr))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: u32, n: usize) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0
            })
            .collect()
    }

    fn run(g: &Gemm<'_>, kernel: Kernel, parallelism: Parallelism) -> Vec<f32> {
        let execution = Execution {
            parallelism,
            ..Execution::default()
        };
        let mut c = vec![f32::NAN; g.m * g.n];
        gemm(g, &mut c, &execution, kernel, parallelism).unwrap();
        c
    }

    fn kernels() -> Vec<Kernel> {
        let mut v = vec![Kernel::Fast { avx2: false }];
        if Kernel::fast() == (Kernel::Fast { avx2: true }) {
            v.push(Kernel::Fast { avx2: true });
        }
        v
    }

    #[test]
    fn every_path_matches_the_reference_bit_for_bit() {
        // タイルの端 (行 4 の余り、列 16 の余り)、タスクの境界、k の区間の境界 (KC = 256) をまたぐ大きさ。
        // 行が PACK_ROWS 以下なら B をそのまま読み、多ければ並べ直す
        for &(m, n, k) in &[
            (1, 1, 1),
            (3, 7, 5),
            (4, 16, 9),
            (5, 17, 33),
            (13, 25, 120),
            (16, 40, 300),
            (17, 40, 300),
            (33, 257, 7),
            (70, 300, 64),
            (37, 13, 600),
            (9, 70, 513),
        ] {
            let a = lcg(1, m * k);
            let b = lcg(2, k * n);
            let bias = lcg(3, m);
            for (bias, relu) in [(None, false), (Some(bias.as_slice()), true)] {
                let g = Gemm {
                    m,
                    n,
                    k,
                    a: Matrix::Float(&a),
                    b: Rhs::Dense(&b),
                    bias,
                    relu,
                };
                let want = run(&g, Kernel::Reference, Parallelism::Auto);
                for kernel in kernels() {
                    for parallelism in [Parallelism::Auto, Parallelism::Serial] {
                        let got = run(&g, kernel, parallelism);
                        let same = got
                            .iter()
                            .zip(&want)
                            .all(|(x, y)| x.to_bits() == y.to_bits());
                        assert!(same, "{kernel:?} {parallelism:?} differs for {m}x{n}x{k}");
                    }
                }
            }
        }
    }

    #[test]
    fn products_and_sums_are_rounded_separately_in_k_order() {
        // x·x = 1 + 2^-11 + 2^-24 は f32 では 1 + 2^-11 に丸まる。FMA なら 2^-24 が残る。
        // 列を 16 にして、AVX2 のタイルも通す
        let x = 1.0f32 + 2f32.powi(-12);
        let bias = [-(1.0f32 + 2f32.powi(-11))];
        let b = [x; 16];
        let g = Gemm {
            m: 1,
            n: 16,
            k: 1,
            a: Matrix::Float(&[x]),
            b: Rhs::Dense(&b),
            bias: Some(&bias),
            relu: false,
        };
        for kernel in kernels().into_iter().chain([Kernel::Reference]) {
            let c = run(&g, kernel, Parallelism::Auto);
            assert!(c.iter().all(|v| v.to_bits() == 0), "{kernel:?}: {c:?}");
        }
        // 1e8 + 1 - 1e8 は k の順に足すと 0 (順序を変えると 1 になりうる)。
        // k の区間の境界 (KC) をまたいでも、途中の和を置いて戻すだけなので同じ
        for k in [3, KC + 3] {
            let mut a = vec![0.0f32; k];
            a[k - 3] = 1e8;
            a[k - 2] = 1.0;
            a[k - 1] = -1e8;
            let b = vec![1.0f32; k * 16];
            let g = Gemm {
                m: 1,
                n: 16,
                k,
                a: Matrix::Float(&a),
                b: Rhs::Dense(&b),
                bias: None,
                relu: false,
            };
            for kernel in kernels().into_iter().chain([Kernel::Reference]) {
                assert_eq!(
                    run(&g, kernel, Parallelism::Auto),
                    vec![0.0; 16],
                    "{kernel:?} k={k}"
                );
            }
        }
    }

    #[test]
    fn zero_inner_dimension_yields_the_initial_values() {
        let bias = [1.0f32, -2.0];
        let g = Gemm {
            m: 2,
            n: 3,
            k: 0,
            a: Matrix::Float(&[]),
            b: Rhs::Dense(&[]),
            bias: Some(&bias),
            relu: true,
        };
        for kernel in kernels().into_iter().chain([Kernel::Reference]) {
            assert_eq!(
                run(&g, kernel, Parallelism::Auto),
                vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
            );
        }
    }

    #[test]
    fn batched_matmul_gives_the_same_bits_on_every_path() {
        // (前の軸, m, k, n, 右が共通の行列か)。小さい積がたくさん (積ごとに並列)、大きい積 (積の中で
        // 並列)、右が共通 (1 つの積にまとめる)
        for &(batch, m, k, n, shared) in &[
            (6, 5, 7, 9, false),
            (3, 40, 300, 33, false),
            (4, 9, 20, 17, true),
        ] {
            let a = lcg(4, batch * m * k);
            let b = lcg(5, if shared { k * n } else { batch * k * n });
            let a_shape = [batch, m, k];
            let b_shape = if shared {
                vec![k, n]
            } else {
                vec![batch, k, n]
            };
            let bits = |kernel: Kernel, parallelism: Parallelism| {
                let execution = Execution {
                    parallelism,
                    ..Execution::default()
                };
                let mut out = vec![f32::NAN; batch * m * n];
                matmul(&a, &a_shape, &b, &b_shape, &mut out, &execution, kernel).unwrap();
                out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            };
            let want = bits(Kernel::Reference, Parallelism::Auto);
            for kernel in kernels() {
                for parallelism in [Parallelism::Auto, Parallelism::Serial] {
                    assert_eq!(
                        bits(kernel, parallelism),
                        want,
                        "{kernel:?} {parallelism:?} {batch}x{m}x{k}x{n}"
                    );
                }
            }
        }
    }

    #[test]
    fn compact_panels_match_f32_across_remainders() {
        let (m, k, n) = (19, 259, 17);
        let halves: Vec<_> = (0..m * k)
            .map(|i| half::f16::from_bits([1, 0x8000, 0x3c00, 0xbe00, 0x0200][i % 5]))
            .collect();
        let floats: Vec<_> = halves
            .iter()
            .map(|v| crate::format::f16_to_f32(v.to_bits()))
            .collect();
        let b = lcg(17, k * n);
        let dense = Gemm {
            m,
            k,
            n,
            a: Matrix::Float(&floats),
            b: Rhs::Dense(&b),
            bias: None,
            relu: false,
        };
        let want = run(&dense, Kernel::Reference, Parallelism::Serial);
        let compact = Gemm {
            a: Matrix::Half(&halves),
            ..dense
        };
        for kernel in kernels() {
            let got = run(&compact, kernel, Parallelism::Auto);
            assert!(
                want.iter()
                    .zip(got)
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            );
        }
    }

    #[test]
    fn packed_len_rounds_columns_up_to_whole_strips() {
        assert_eq!(packed_len(3, 1), 3 * 16);
        assert_eq!(packed_len(3, 16), 3 * 16);
        assert_eq!(packed_len(3, 17), 3 * 32);
        assert_eq!(packed_len(0, 17), 0);
        assert_eq!(packed_len(u64::MAX, 2), u64::MAX);
    }
}
