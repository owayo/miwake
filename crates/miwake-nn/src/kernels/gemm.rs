//! 行列の積 `C = init + A · B`。畳み込みと matmul の本体。
//!
//! C の各要素は、`init` (行ごとのバイアスか 0) から始めて、k の小さい順に `a[i][k] × b[k][j]` を 1 つずつ
//! 足す。積と和はそれぞれ `f32` に丸める (FMA は使わない)。
//!
//! 速い経路は、B を `NR` 列ずつの帯に並べ直し (足りない列は 0 で埋める)、k を [`panel_depth`] ごとの区間に分けて
//! 計算する。区間の途中の和は C に書いて、次の区間で読み戻す。`f32` の値を置いて戻すだけなので、
//! 足す順序も丸めも変わらない。埋めた列の結果は捨てる。タイルの大きさ・タスクの分け方・スレッドの数・
//! 並列か直列か・命令の幅を変えても、結果のビット列は経路によらない。
//!
//! AVX2 の経路は、帯 1 本と重みの区画の行を 1 回の呼び出しで計算する。列が 8 以下の端の帯は、半分の
//! 幅 (8 列) で計算する。途中の和は、列が計算の幅ちょうど (16 列か 8 列) なら出力から直接読み
//! 書きし、足りない列 (端の帯) では 16 要素の領域を挟む。
//!
//! 帯を並べ直す場所は 2 通りある。行が少ない積 (と、帯の順の `f16` で持つ定数の右辺) は、タスクが
//! 全部の行を受け持ち、自分の帯だけをスレッドごとの小さい領域に並べて、すぐに掛ける。行が多い積は、
//! 行もタスクに分けるので、全部の帯を先に 1 つの領域 (呼び出し側が渡す) に並べて、タスクの間で
//! 共有する。

use std::borrow::Cow;
use std::cell::RefCell;
use std::ops::Range;

use miwake_core::{Execution, Parallelism, Result, parallel};

use super::{Kernel, SharedOut, widen};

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
                    .map(|x| widen::scalar(x.to_bits()))
                    .collect(),
            ),
        }
    }

    /// `f32` ならそのまま借り、`f16` ならこのタスクが使う区間だけを `scratch` に広げる。`scratch` は
    /// 足りなければ伸ばすだけで、縮めない (タスクの間で使い回す)。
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
                let need = rows.len() * kc;
                if scratch.len() < need {
                    scratch.resize(need, 0.0);
                }
                let scratch = &mut scratch[..need];
                if stride == kc {
                    widen::slice(&v[rows.start * stride..rows.end * stride], scratch, kernel);
                    return (scratch, kc);
                }
                for (row, dst) in rows.zip(scratch.chunks_exact_mut(kc)) {
                    let start = row * stride + pc;
                    widen::slice(&v[start..start + kc], dst, kernel);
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
            widen::slice(
                &values[r * n + j..r * n + j + cols],
                &mut dst[..cols],
                kernel,
            );
        }
    }
    packed
}

thread_local! {
    /// タスクごとの作業領域 (並べ直した帯と、`f16` から広げた重みの区画)。スレッドごとに持って、
    /// タスクの間で使い回す。大きさはタスク 1 つぶん (帯は約 128 KiB か 1 帯、重みは 1 区画)。
    /// 帯の領域は [`LOCAL_KEEP`] を超えない (1 帯がそれより大きい積は、共有の領域に並べる)。
    /// 中身は使うたびに全部書き直すので、前の中身は結果に関わらない。
    static TASK_SCRATCH: RefCell<(Vec<f32>, Vec<f32>)> =
        const { RefCell::new((Vec::new(), Vec::new())) };
}

/// 行列 `values` (`k × n`、行優先) を、`NR` 列ずつの帯の順に並べ直したもの。帯の中は行ごとに `NR`
/// 列で、足りない列は `+0`。長さは [`packed_len`]。
pub(crate) fn strips_of(values: &[half::f16], k: usize, n: usize) -> Vec<half::f16> {
    let mut strips = vec![half::f16::ZERO; packed_len(k as u64, n as u64) as usize];
    for (strip, block) in strips.chunks_exact_mut(k * NR).enumerate() {
        let j = strip * NR;
        let cols = NR.min(n - j);
        for (r, dst) in block.as_chunks_mut::<NR>().0.iter_mut().enumerate() {
            dst[..cols].copy_from_slice(&values[r * n + j..r * n + j + cols]);
        }
    }
    strips
}

/// 帯の順の行列 `strips` ([`strips_of`]) を、行優先の `f32` に広げて `dst` (`k × n`) に書く。
pub(crate) fn widen_strips(
    strips: &[half::f16],
    k: usize,
    n: usize,
    dst: &mut [f32],
    kernel: Kernel,
) {
    assert_eq!(dst.len(), k * n);
    for (strip, block) in strips.chunks_exact(k * NR).enumerate() {
        let j = strip * NR;
        let cols = NR.min(n - j);
        for (r, src) in block.as_chunks::<NR>().0.iter().enumerate() {
            widen::slice(&src[..cols], &mut dst[r * n + j..r * n + j + cols], kernel);
        }
    }
}

/// 右辺の並び方の種類 ([`shared_len`])。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RhsKind {
    /// 行優先の行列 ([`Rhs::Dense`])。行が少ない積は、端数の帯だけを並べ直し、ほかはそのまま読む。
    Dense,
    /// 畳み込みの入力 ([`Rhs::Im2col`])。どの帯も並べ直す。
    Im2col,
    /// 帯の順に並んだ `f16` ([`Rhs::HalfStrips`])。帯ごとに `f32` に広げる。
    HalfStrips,
    /// 帯の順に並んだ `f32` ([`Rhs::Packed`])。そのまま読む。
    Packed,
}

impl RhsKind {
    fn of(b: &Rhs<'_>) -> RhsKind {
        match b {
            Rhs::Packed(_) => RhsKind::Packed,
            Rhs::HalfStrips(_) => RhsKind::HalfStrips,
            Rhs::Dense(_) => RhsKind::Dense,
            Rhs::Im2col(_) => RhsKind::Im2col,
        }
    }
}

/// 並べ直す (`f16` の帯なら広げる) 帯の、最初の番号。それより左の帯は、右辺をそのまま読む。
fn arranged_from(m: usize, n: usize, kind: RhsKind) -> usize {
    match kind {
        RhsKind::Packed => n.div_ceil(NR),
        // 並べ直す手間が引き合わないので、端数の帯だけ
        RhsKind::Dense if m <= PACK_ROWS => n / NR,
        _ => 0,
    }
}

/// 行がこれ以下の積は、タスクが全部の行を受け持ち、自分の帯だけを並べ直す (帯を共有しない)。
/// これより多い行は、重みの区画 ([`MC`] 行) ごとのタスクに分け、帯を先に並べて共有する。
const LOCAL_ROWS: usize = 128;

/// `m × k × n` の積が、帯を共有するために要る領域の要素数 ([`gemm`] の `shared`)。共有しない積は 0。
/// 領域に並べるのは、並べ直す帯 ([`arranged_from`] から右) だけで、右辺をそのまま読む帯の分は
/// 入らない (帯の順の `f32` の右辺と、行が [`PACK_ROWS`] 以下で端数の帯が無い行優先の右辺は 0)。
///
/// 共有しない積は、タスクが自分の帯をスレッドごとの領域に並べる。その領域は実行の割り当ての外に
/// あるので、1 帯 (`k × NR` 要素) が [`LOCAL_KEEP`] を超える積は、行の数によらず、並べ直す帯を
/// 共有の領域 (割り当ての一部) に並べる。
pub(crate) fn shared_len(m: usize, k: usize, n: usize, kind: RhsKind) -> usize {
    if m == 0 || k == 0 || n == 0 {
        return 0;
    }
    // 並べ直す帯の数 (そのまま読める帯には、領域が要らない)
    let arranged = n.div_ceil(NR) - arranged_from(m, n, kind);
    let local = kind == RhsKind::HalfStrips || m <= LOCAL_ROWS;
    if arranged == 0 || (local && k.saturating_mul(NR) <= LOCAL_KEEP) {
        0
    } else {
        arranged * k * NR
    }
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
    /// `NR` 列ずつの帯の順に並べ直してある行列 ([`pack_half_rhs`])。
    Packed(&'a [f32]),
    /// 帯の順に並べ直してある `f16` の行列 ([`strips_of`])。タスクが自分の帯だけを `f32` に広げる。
    HalfStrips(&'a [half::f16]),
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
    fn pack(&self, j0: usize, cols: usize, dst: &mut [f32]) {
        // 帯が画像の 1 行に収まるときは、窓の各行の境界をまとめて確かめられる。
        let ox = j0 % self.ow;
        let sx = self.stride[1];
        if cols == NR
            && matches!(sx, 1 | 2)
            && self.ow - ox >= NR
            && let Some(x) = (ox * sx).checked_sub(self.pad[1])
            && self.w.saturating_sub(x) >= self.kw + (NR - 1) * sx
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
                    // 幅 3、ストライド 2 では、隣の窓と端の 1 要素が重なる。
                    // 連続する 2 * NR + 1 要素から 3 行分をまとめて取り出す。
                    if sx == 2 && self.kw == 3 {
                        let src = &plane[start..start + 2 * NR + 1];
                        let packed: &mut [f32; 3 * NR] = taps.try_into().expect("three taps");
                        for i in 0..NR {
                            packed[i] = src[2 * i];
                            packed[NR + i] = src[2 * i + 1];
                            packed[2 * NR + i] = src[2 * i + 2];
                        }
                        continue;
                    }
                    for (kx, row) in taps.as_chunks_mut::<NR>().0.iter_mut().enumerate() {
                        let src = &plane[start + kx..];
                        if sx == 1 {
                            row.copy_from_slice(&src[..NR]);
                        } else {
                            let src = &src[..2 * NR - 1];
                            *row = std::array::from_fn(|i| src[2 * i]);
                        }
                    }
                }
            }
            return;
        }
        // 帯が画像の端や行の境界をまたぐときも、窓の中の同じ位置はすべてのチャネルで
        // 同じ添字を読む。埋め草と端数の列は画像の外の添字にして、+0 を書く。
        let area = self.h * self.w;
        if area == 0 {
            dst.fill(0.0);
            return;
        }
        let window = self.kh * self.kw;
        let mut top = [0usize; NR];
        let mut left = [0usize; NR];
        for c in 0..cols {
            let p = j0 + c;
            top[c] = p / self.ow * self.stride[0];
            left[c] = p % self.ow * sx;
        }
        for tap in 0..window {
            let (ky, kx) = (tap / self.kw, tap % self.kw);
            let mut indices = [area; NR];
            for i in 0..cols {
                let iy = (top[i] + ky).wrapping_sub(self.pad[0]);
                let ix = (left[i] + kx).wrapping_sub(self.pad[1]);
                if iy < self.h && ix < self.w {
                    indices[i] = iy * self.w + ix;
                }
            }
            for (plane, channel) in self
                .x
                .chunks_exact(area)
                .zip(dst.chunks_exact_mut(window * NR))
            {
                let row = &mut channel[tap * NR..(tap + 1) * NR];
                row.copy_from_slice(&indices.map(|i| plane.get(i).copied().unwrap_or(0.0)));
            }
        }
    }
}

impl Rhs<'_> {
    /// 列 `[j0, j0 + cols)` (`cols <= NR`) を `dst` (k 行 × `NR` 列) に並べる。足りない列は 0。
    fn pack(&self, k: usize, n: usize, j0: usize, cols: usize, dst: &mut [f32]) {
        match self {
            Rhs::Dense(b) => {
                for (kk, row) in dst.as_chunks_mut::<NR>().0.iter_mut().take(k).enumerate() {
                    let src = &b[kk * n + j0..];
                    if cols == NR {
                        row.copy_from_slice(&src[..NR]);
                    } else {
                        row[..cols].copy_from_slice(&src[..cols]);
                        row[cols..].fill(0.0);
                    }
                }
            }
            Rhs::Packed(_) | Rhs::HalfStrips(_) => unreachable!("already in strip order"),
            Rhs::Im2col(im) => im.pack(j0, cols, dst),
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
///
/// `shared` は、帯を共有する積が、並べ直す帯を並べる領域 ([`shared_len`] 要素以上。中身は決まって
/// いなくてよい)。足りなければ、その場で確保する。
pub(crate) fn gemm(
    g: &Gemm<'_>,
    c: &mut [f32],
    execution: &Execution,
    kernel: Kernel,
    parallelism: Parallelism,
    shared: &mut [f32],
) -> Result<()> {
    assert!(g.a.len() == g.m * g.k && c.len() == g.m * g.n);
    assert!(g.bias.is_none_or(|b| b.len() == g.m));
    match g.b {
        Rhs::Packed(b) => assert_eq!(b.len() as u64, packed_len(g.k as u64, g.n as u64)),
        Rhs::HalfStrips(b) => assert_eq!(b.len() as u64, packed_len(g.k as u64, g.n as u64)),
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
            fast(g, c, execution, isa, parallelism, shared)
        }
    }
}

/// 定義どおりの計算。
fn reference(g: &Gemm<'_>, c: &mut [f32], execution: &Execution) -> Result<()> {
    let col;
    let b = match g.b {
        Rhs::Packed(_) | Rhs::HalfStrips(_) => unreachable!("reference uses the logical weights"),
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

/// 移植性のあるタイルの行数。AVX2 では端数の処理にも使う。
const MR: usize = 4;
/// マイクロタイルの列数 (B の帯の幅)。
const NR: usize = 16;
/// k の区間の基本の長さ。B の帯の 1 区間 (`KC × NR`) が L1 に収まる大きさ。
const KC: usize = 256;
/// 重みの区画の行数 (`MR` の倍数)。
/// 行もタスクに分ける積では、これが 1 タスクの行数の上限になる。
const MC: usize = 32;
/// 1 タスクの帯の数の上限。重みを共有するために 2 組をまとめる場合はこの 2 倍まで。
const NC: usize = 16;
/// 行がこれ以下の `Dense` は、端の帯だけ並べ直す (並べ直す手間が引き合わない)。
const PACK_ROWS: usize = 16;
/// タスクが自分の帯を並べる領域の要素数の目安 (約 128 KiB。1 帯がこれより大きければ 1 帯ずつ)。
const LOCAL_FLOATS: usize = 128 * 1024 / size_of::<f32>();
/// スレッドが持つ帯の領域の要素数の上限 (1 MiB)。1 帯がこれより大きい積 (k が 16384 を超える) は、
/// 並べ直す帯を共有の領域に並べる ([`shared_len`])。
const LOCAL_KEEP: usize = 1024 * 1024 / size_of::<f32>();
/// 積和の回数がこれより少なければ、並列にしない (分ける手間の方が大きい)。
pub(crate) const SMALL: usize = 1 << 15;

/// AVX2 では同じ重みを複数の帯で使うときに k の区間を伸ばし、途中の和の読み書きと
/// 重みの展開の呼び出しを減らす。最長でも 1 区画は 32 行 × 1024 要素 (128 KiB)。
///
/// 各タスクは一度に 1 区画だけ展開する。`col_tasks × 区間長 ≤ strips × KC` を保つので、
/// 全タスクが同時に走っても [`half_panel_scratch`] で見積もった要素数に収まる。
fn panel_depth(isa: Isa, strips: usize, col_tasks: usize) -> usize {
    if isa == Isa::Avx2 && col_tasks <= strips / 4 {
        KC * 4
    } else if isa == Isa::Avx2 && col_tasks <= strips / 2 {
        KC * 2
    } else {
        KC
    }
}

/// C をタスク (行の範囲 × `nc` 帯) に分け、各タスクの中を k の区間 → 重みの区画 (`MC` 行) → 帯 →
/// タイルの順に計算する。
fn fast(
    g: &Gemm<'_>,
    c: &mut [f32],
    execution: &Execution,
    isa: Isa,
    parallelism: Parallelism,
    shared: &mut [f32],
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
    let kernel = Kernel::Fast {
        avx2: isa == Isa::Avx2,
    };
    let large = g.m.saturating_mul(g.n).saturating_mul(g.k) >= SMALL;
    let parallelism = parallelism.when(large);
    let strips = g.n.div_ceil(NR);

    // 帯 `[packed_from, strips)` を並べ直す (`f16` の帯なら広げる)。それより左の帯はそのまま読む
    let rhs_kind = RhsKind::of(&g.b);
    let packed_from = arranged_from(g.m, g.n, rhs_kind);
    let prepare = |s: usize, dst: &mut [f32]| match g.b {
        Rhs::HalfStrips(b) => widen::slice(&b[s * g.k * NR..(s + 1) * g.k * NR], dst, kernel),
        _ => {
            let j0 = s * NR;
            g.b.pack(g.k, g.n, j0, NR.min(g.n - j0), dst);
        }
    };
    // 帯を共有するのは、行もタスクに分ける積と、1 帯が大きい積だけ ([`shared_len`])。ほかは、
    // タスクが全部の行を受け持ち、自分の帯だけを並べる (各帯を並べるのは 1 回だけ)
    let whole = packed_from < strips && shared_len(g.m, g.k, g.n, rhs_kind) == 0;
    let (mc, nc) = if whole {
        // 帯の領域の目安に収まる数まで
        let fit = (LOCAL_FLOATS / NR / g.k).max(1);
        (g.m, partition_columns(strips, NC.min(fit), parallelism))
    } else {
        let want = match parallelism {
            Parallelism::Serial => 1,
            Parallelism::Auto => 2 * parallel::thread_count_hint(parallelism),
        };
        // 深い積を 1 スレッドで処理するときは行を細かく分けると遅くなる。
        let single_half_panel = matches!((g.a, g.b), (Matrix::Half(_), Rhs::Dense(_)))
            && (2 * KC..=panel_depth(isa, strips, 2)).contains(&g.k)
            && (want > 2 || g.k == 2 * KC);
        partition(g.m, strips, want, single_half_panel)
    };
    let shared_strips = if whole { 0 } else { strips - packed_from };
    let mut fallback = Vec::new();
    let shared = if shared.len() >= shared_strips * g.k * NR {
        &mut shared[..shared_strips * g.k * NR]
    } else {
        fallback.resize(shared_strips * g.k * NR, 0.0);
        &mut fallback[..]
    };
    if large {
        // 大きな積は並べ直しにも時間がかかるので、その前に確かめる
        execution.check()?;
    }
    // 並べ直しは帯の全要素を書く (足りない列は 0)。領域の前の中身は残らない
    parallel::for_each_chunk_mut(parallelism, shared, g.k * NR, |s, dst| {
        prepare(packed_from + s, dst)
    });
    let shared: &[f32] = shared;
    let col_tasks = strips.div_ceil(nc);
    let tasks = g.m.div_ceil(mc) * col_tasks;
    let depth = panel_depth(isa, strips, col_tasks);
    let out = SharedOut::new(c);
    let task = |t: usize, local: &mut Vec<f32>, scratch: &mut Vec<f32>| -> Result<()> {
        let (i0, s0) = (t / col_tasks * mc, t % col_tasks * nc);
        let (i1, s1) = ((i0 + mc).min(g.m), (s0 + nc).min(strips));
        // このタスクが並べた帯と、その最初の帯の番号
        let (bands, first) = if whole {
            let from = s0.max(packed_from);
            let need = s1.saturating_sub(from) * g.k * NR;
            if local.len() < need {
                // 前の中身は要らない (下で全部書き直す)。古い領域を先に手放してから、要る大きさ
                // ちょうどで取り直す (取り直すあいだも、新旧の領域を同時に持たない)
                drop(std::mem::take(local));
                *local = vec![0.0; need];
            }
            let buf = &mut local[..need];
            for (s, dst) in (from..s1).zip(buf.chunks_exact_mut(g.k * NR)) {
                prepare(s, dst);
            }
            (&*buf, from)
        } else {
            (shared, packed_from)
        };
        let mut pc = 0;
        while pc < g.k {
            let kc = depth.min(g.k - pc);
            let span = Span {
                kc,
                first: pc == 0,
                last: pc + kc == g.k,
            };
            // 重みの区画ごとに、タスクの帯を一巡する
            let mut block = i0;
            while block < i1 {
                let block_end = (block + MC).min(i1);
                let (panel, lda) = g.a.panel(g.k, block..block_end, pc, kc, scratch, kernel);
                for s in s0..s1 {
                    let (b, ldb) = match g.b {
                        Rhs::Packed(b) => (&b[(s * g.k + pc) * NR..], NR),
                        Rhs::Dense(b) if s < packed_from => (&b[pc * g.n + s * NR..], g.n),
                        _ => (&bands[((s - first) * g.k + pc) * NR..], NR),
                    };
                    let (j, cols) = (s * NR, NR.min(g.n - s * NR));
                    // AVX2 は、区画の全部の行をまとめて 1 回の呼び出しで計算する
                    #[cfg(target_arch = "x86_64")]
                    if isa == Isa::Avx2 {
                        x86::strip(g, out, block..block_end, j, cols, span, panel, lda, b, ldb);
                        continue;
                    }
                    let mut i = block;
                    while i < block_end {
                        let rows = MR.min(block_end - i);
                        let a = &panel[(i - block) * lda..];
                        match rows {
                            4 => tile::<4>(g, out, i, j, cols, span, a, lda, b, ldb),
                            3 => tile::<3>(g, out, i, j, cols, span, a, lda, b, ldb),
                            2 => tile::<2>(g, out, i, j, cols, span, a, lda, b, ldb),
                            _ => tile::<1>(g, out, i, j, cols, span, a, lda, b, ldb),
                        }
                        i += rows;
                    }
                }
                block = block_end;
            }
            pc += kc;
        }
        Ok(())
    };
    parallel::try_for_each_index(parallelism, tasks, |t| {
        execution.check()?;
        // タスクの作業領域はスレッドごとのものを使い回す。タスクの中で別のタスクを始めることは
        // 無いが、借りられなければ新しい領域で計算する
        TASK_SCRATCH.with(|cell| match cell.try_borrow_mut() {
            Ok(mut both) => {
                let (bands, panel) = &mut *both;
                let done = task(t, bands, panel);
                debug_assert!(bands.len() <= LOCAL_KEEP);
                done
            }
            Err(_) => task(t, &mut Vec::new(), &mut Vec::new()),
        })
    })
}

/// Upper bound even if every column strip runs concurrently in a caller's thread pool.
pub(crate) fn half_panel_scratch(rows: u64, k: u64, columns: u64) -> u64 {
    rows.saturating_mul(k.min(KC as u64))
        .saturating_mul(columns.div_ceil(NR as u64))
        .max(k)
}

/// タスクの大きさ (行の数、帯の数)。並列のときは、スレッドの数の 2 倍以上のタスクになるまで小さくする。
/// 分け方は結果を変えない。
fn partition(m: usize, strips: usize, want: usize, single_half_panel: bool) -> (usize, usize) {
    // 列の 2 組をまとめて同じ重みを一度だけ展開する。行を半分に分けてタスク数と
    // 1 タスクの演算量を従来に近づける。2 組目が半分に満たない短い行は除く。
    if single_half_panel && m / MC >= want && (NC + NC / 2..=2 * NC).contains(&strips) {
        return (MC / 2, strips);
    }
    let (mut mc, mut nc) = (MC, NC);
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
    (mc, nc)
}

/// タスクが全部の行を受け持つ積の、1 タスクの帯の数。`nc` 以下で、並列のときは、スレッドの数の
/// 2 倍以上のタスクになるまで小さくする。分け方は結果を変えない。
fn partition_columns(strips: usize, nc: usize, parallelism: Parallelism) -> usize {
    let mut nc = nc.max(1);
    if parallelism == Parallelism::Auto {
        let want = 2 * parallel::thread_count_hint(parallelism);
        while strips.div_ceil(nc) < want && nc > 1 {
            nc = nc.div_ceil(2);
        }
    }
    nc
}

/// k の区間 `[pc, pc + kc)`。`first` なら初期値から、`last` なら最後に `finish` を掛けて書く。
#[derive(Clone, Copy)]
struct Span {
    kc: usize,
    first: bool,
    last: bool,
}

/// 行 `[i, i + R)` × 列 `[j, j + cols)` に、k の区間の積和を足す。`b` は帯の区間 (kc 行、行の間隔 `ldb`)。
///
/// AVX2 を使わない経路のタイル。途中の和を配列に写して計算し、出力に写し戻す (AVX2 の経路は
/// `x86::strip`)。
fn tile<const R: usize>(
    g: &Gemm<'_>,
    out: SharedOut,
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
            if cols == NR {
                row.copy_from_slice(c);
            } else {
                row[..cols].copy_from_slice(c);
            }
        }
    }
    tile_portable::<R>(span.kc, a, lda, b, ldb, &mut acc);
    for (r, row) in acc.iter().enumerate() {
        // SAFETY: 同上。
        let c = unsafe { out.slice((i + r) * g.n + j, cols) };
        if span.last && g.relu {
            for (o, &v) in c.iter_mut().zip(row) {
                *o = relu(v);
            }
        } else if cols == NR {
            c.copy_from_slice(row);
        } else {
            c.copy_from_slice(&row[..cols]);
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
    use std::ops::Range;

    use super::{Gemm, MR, NR, SharedOut, Span};

    /// AVX2 で、行 `rows` × 列 `[j, j + cols)` (帯 1 本) に、k の区間の積和を足す。`Isa::Avx2` は
    /// `Kernel::fast` が AVX2 を確かめたときだけ選ばれる。
    ///
    /// `a` は行 `rows` の重みの区間 (行の間隔 `lda`、kc 列)、`b` は帯の区間 (kc 行、行の間隔 `ldb`)。
    /// 6 行または 8 行ずつまとめ、途中の和をレジスタに持って k の小さい順に
    /// 足す。最初の区間は初期値から始め、ほかの区間は途中の和を出力から読む。最後の区間は、積に
    /// ReLU が付いていれば (`Gemm::relu`)、ReLU を掛けてから書く。列が 8 以下の帯 (端の帯) は、
    /// 半分の幅 (8 列) で計算する。途中の和は、列が計算の幅ちょうど (16 列か 8 列) なら出力を直接
    /// 読み書きし、足りない列では 16 要素の領域を挟む。要素ごとの積と和の順序は [`super::tile`] と
    /// 同じなので、結果のビット列も同じ。
    pub(super) fn strip(
        g: &Gemm<'_>,
        out: SharedOut,
        rows: Range<usize>,
        j: usize,
        cols: usize,
        span: Span,
        a: &[f32],
        lda: usize,
        b: &[f32],
        ldb: usize,
    ) {
        let count = rows.len();
        if count == 0 {
            return;
        }
        assert!(span.kc >= 1 && (1..=NR).contains(&cols) && j + cols <= g.n);
        assert!(a.len() >= (count - 1) * lda + span.kc && b.len() >= (span.kc - 1) * ldb + NR);
        let bias = g.bias.map(|bias| &bias[rows.clone()]);
        // 行 rows × 列 [j, j + cols) の先頭。範囲 (最後の行の最後の列まで) が出力の中にあることを
        // 確かめる。行の間に挟まる、ほかの列の要素 (ほかのタスクが書く) には触らない
        let c = out.ptr(rows.start * g.n + j, (count - 1) * g.n + cols);
        // SAFETY: AVX2 は選択時に確かめた。a と b の読む範囲、c の読み書きする範囲は上で確かめた。
        // 行 rows × 列 [j, j + cols) はこのタスクの区画の中にあり、ほかのタスクは触らない。
        unsafe {
            strip_avx2(
                count,
                span.kc,
                a.as_ptr(),
                lda,
                b.as_ptr(),
                ldb,
                c,
                g.n,
                cols,
                bias,
                span.first,
                span.last && g.relu,
            );
        }
    }

    /// # Safety
    ///
    /// CPU が AVX2 を持つこと。`a` から rows 行 (間隔 `lda`) × kc 列、`b` から kc 行 (間隔 `ldb`) ×
    /// NR 列を読めること。`c` から rows 行 (間隔 `ldc`) × cols 列を読み書きでき、その間、ほかの
    /// スレッドがその要素に触らないこと。`bias` があれば rows 要素。
    #[target_feature(enable = "avx2")]
    unsafe fn strip_avx2(
        rows: usize,
        kc: usize,
        a: *const f32,
        lda: usize,
        b: *const f32,
        ldb: usize,
        c: *mut f32,
        ldc: usize,
        cols: usize,
        bias: Option<&[f32]>,
        first: bool,
        relu: bool,
    ) {
        // 行 i から R 行を、V 本 (8 列ずつ) のベクトルで計算する
        macro_rules! rows_of {
            ($i:expr, $r:literal, $v:literal) => {{
                let init = bias.map(|bias| &bias[$i..$i + $r]);
                // SAFETY: 行 [i, i + R) は rows の中にある。ほかは呼び出し側の約束どおり。
                unsafe {
                    group::<$r, $v>(
                        kc,
                        a.add($i * lda),
                        lda,
                        b,
                        ldb,
                        c.add($i * ldc),
                        ldc,
                        cols,
                        init,
                        first,
                        relu,
                    );
                }
            }};
        }
        macro_rules! all_rows {
            ($v:literal, $rows:literal) => {{
                let mut i = 0;
                while rows - i >= $rows {
                    rows_of!(i, $rows, $v);
                    i += $rows;
                }
                while rows - i >= MR {
                    rows_of!(i, 4, $v);
                    i += MR;
                }
                match rows - i {
                    3 => rows_of!(i, 3, $v),
                    2 => rows_of!(i, 2, $v),
                    1 => rows_of!(i, 1, $v),
                    _ => {}
                }
            }};
        }
        const { assert!(MR == 4 && NR == 16) };
        // 同じ B の読み込みを複数行で使い回す。途中の和は 16 列なら 12 本、8 列なら
        // 8 本の YMM レジスタに収まり、入力と積にもレジスタを残せる。
        if cols > 8 {
            all_rows!(2, 6);
        } else {
            all_rows!(1, 8);
        }
    }

    /// R 行 × `cols` 列 (`cols <= 8 * V`) に、k の区間の積和を足す。途中の和は R × V 本のレジスタに
    /// 持つ。足りない列 (帯の埋め草か、読まない列) の結果は捨てる。
    ///
    /// 途中の和を補助の関数に配列で渡すと、レジスタに載らずにメモリを往復する。読み込みから書き
    /// 出しまでを、この関数の中に書く。
    ///
    /// # Safety
    ///
    /// [`strip_avx2`] と同じ (行は R 行)。`b` の各行からは `8 * V` 列を読む。
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn group<const R: usize, const V: usize>(
        kc: usize,
        a: *const f32,
        lda: usize,
        b: *const f32,
        ldb: usize,
        c: *mut f32,
        ldc: usize,
        cols: usize,
        bias: Option<&[f32]>,
        first: bool,
        relu: bool,
    ) {
        // 帯の幅ちょうどの列なら、出力を直接読み書きする。足りなければ、NR 要素の領域を挟む
        let whole = cols == 8 * V;
        let mut v = [[_mm256_setzero_ps(); V]; R];
        if first {
            // 初期値は、行ごとのバイアスか +0
            if let Some(bias) = bias {
                for r in 0..R {
                    let init = _mm256_set1_ps(bias[r]);
                    for x in 0..V {
                        v[r][x] = init;
                    }
                }
            }
        } else if whole {
            for r in 0..R {
                for x in 0..V {
                    // SAFETY: 行 r の 8 * V 列は読める。
                    v[r][x] = unsafe { _mm256_loadu_ps(c.add(r * ldc + 8 * x)) };
                }
            }
        } else {
            for r in 0..R {
                let mut padded = [0.0f32; NR];
                // SAFETY: 行 r の cols 列は読めて、padded (NR 要素) に収まる。
                unsafe { std::ptr::copy_nonoverlapping(c.add(r * ldc), padded.as_mut_ptr(), cols) };
                for x in 0..V {
                    // SAFETY: padded は NR = 16 要素で、8 * V 要素を読める。
                    v[r][x] = unsafe { _mm256_loadu_ps(padded.as_ptr().add(8 * x)) };
                }
            }
        }
        for kk in 0..kc {
            let mut bv = [_mm256_setzero_ps(); V];
            for x in 0..V {
                // SAFETY: kk < kc で、b の kk 行目の 8 * V 列は読める。
                bv[x] = unsafe { _mm256_loadu_ps(b.add(kk * ldb + 8 * x)) };
            }
            for r in 0..R {
                // SAFETY: a は R 行 (間隔 lda) × kc 列。
                let av = _mm256_set1_ps(unsafe { *a.add(r * lda + kk) });
                for x in 0..V {
                    v[r][x] = _mm256_add_ps(v[r][x], _mm256_mul_ps(av, bv[x]));
                }
            }
        }
        if relu {
            // `x > 0` なら `x`、それ以外 (`-0`、NaN を含む) は `+0` ([`super::relu`] と同じ)。
            // MAXPS は、どちらかが NaN のときと、両方が 0 のときに、2 つ目の被演算子を返す
            let zero = _mm256_setzero_ps();
            for r in 0..R {
                for x in 0..V {
                    v[r][x] = _mm256_max_ps(v[r][x], zero);
                }
            }
        }
        if whole {
            for r in 0..R {
                for x in 0..V {
                    // SAFETY: 行 r の 8 * V 列に書ける。
                    unsafe { _mm256_storeu_ps(c.add(r * ldc + 8 * x), v[r][x]) };
                }
            }
        } else {
            for r in 0..R {
                let mut padded = [0.0f32; NR];
                for x in 0..V {
                    // SAFETY: padded は NR = 16 要素で、8 * V 要素が収まる。
                    unsafe { _mm256_storeu_ps(padded.as_mut_ptr().add(8 * x), v[r][x]) };
                }
                // SAFETY: 行 r の cols 列に書ける。
                unsafe { std::ptr::copy_nonoverlapping(padded.as_ptr(), c.add(r * ldc), cols) };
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
    shared: &mut [f32],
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
        return gemm(&g, out, execution, kernel, parallelism, shared);
    }
    let item = |bi: usize, c: &mut [f32], parallelism: Parallelism, shared: &mut [f32]| {
        let g = Gemm {
            m,
            n,
            k,
            a: Matrix::Float(&a[bi * m * k..(bi + 1) * m * k]),
            b: Rhs::Dense(&b[bi * k * n..(bi + 1) * k * n]),
            bias: None,
            relu: false,
        };
        gemm(&g, c, execution, kernel, parallelism, shared)
    };
    if parallel_over_batch(batch, m, k, n) {
        // 積ごとに並列にし、積の中は直列にする。同時に走るので、帯を共有する領域は使わない
        parallel::try_for_each_chunk_mut(parallelism, out, m * n, |bi, c| {
            item(bi, c, Parallelism::Serial, &mut [])
        })
    } else {
        // 積を順に計算し、積の中で (利用者が選んだとおりに) 並列にする
        out.chunks_mut(m * n)
            .enumerate()
            .try_for_each(|(bi, c)| item(bi, c, parallelism, shared))
    }
}

/// まとめた積 (`batch` 個の `m × k × n`、右辺は積ごとの行優先の行列) を、積ごとに並列にするか。
///
/// 小さい積がたくさんあるとき (注意機構の頭ごとの積) は、積ごとに並列にする。ただし、帯を共有の
/// 領域に並べる積 ([`shared_len`]) は、同時に走らせると、積ごとに別の領域が要る (割り当てには 1 つ分
/// しか無い) ので、順に計算する。
fn parallel_over_batch(batch: usize, m: usize, k: usize, n: usize) -> bool {
    let small = m.saturating_mul(n).saturating_mul(k) < SMALL;
    batch > 1 && small && shared_len(m, k, n, RhsKind::Dense) == 0
}

/// 積 1 つで B を並べ直す作業領域の要素数の上限 (`k × n` の列を `NR` の倍数に切り上げたもの)。
pub(crate) fn packed_len(k: u64, n: u64) -> u64 {
    let nr = NR as u64;
    k.saturating_mul(n.div_ceil(nr).saturating_mul(nr))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::{fast_kernels, lcg, same_bits};

    fn run(g: &Gemm<'_>, kernel: Kernel, parallelism: Parallelism) -> Vec<f32> {
        let execution = Execution {
            parallelism,
            ..Execution::default()
        };
        let mut c = vec![f32::NAN; g.m * g.n];
        // 帯を共有する領域は、汚したまま渡す (結果は中身によらない)
        let mut shared = vec![f32::NAN; shared_len(g.m, g.k, g.n, RhsKind::of(&g.b))];
        gemm(g, &mut c, &execution, kernel, parallelism, &mut shared).unwrap();
        // 領域を渡さなくても (その場で確保しても) 同じ
        let mut again = vec![f32::NAN; g.m * g.n];
        gemm(g, &mut again, &execution, kernel, parallelism, &mut []).unwrap();
        assert!(
            same_bits(&c, &again),
            "the result depends on the shared buffer"
        );
        c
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
            (6, 16, 257),
            (8, 8, 255),
            (14, 31, 513),
            (32, 56, 1025),
            (33, 65, 1023),
            (13, 25, 120),
            (16, 40, 300),
            (17, 40, 300),
            (20, 151, 513),
            (33, 257, 7),
            (70, 300, 64),
            (37, 13, 600),
            (9, 70, 513),
            // 行が 128 以下ならタスクが全部の行を受け持ち、多ければ行もタスクに分けて帯を共有する
            (128, 50, 70),
            (129, 50, 70),
            (200, 33, 300),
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
                for kernel in fast_kernels() {
                    for parallelism in [Parallelism::Auto, Parallelism::Serial] {
                        let got = run(&g, kernel, parallelism);
                        assert!(
                            same_bits(&got, &want),
                            "{kernel:?} {parallelism:?} differs for {m}x{n}x{k}"
                        );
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
        for kernel in fast_kernels().chain([Kernel::Reference]) {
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
            for kernel in fast_kernels().chain([Kernel::Reference]) {
                assert_eq!(
                    run(&g, kernel, Parallelism::Auto),
                    vec![0.0; 16],
                    "{kernel:?} k={k}"
                );
            }
        }
    }

    #[test]
    fn relu_turns_minus_zero_and_nan_into_plus_zero_on_every_path() {
        // 和が -0・NaN・負・正になる列を、16 列の帯と、8 列以下の端の帯 (21 = 16 + 5) の両方に置く。
        // 行は 5 行 (4 行のまとまりと、端数の 1 行)
        let (m, n, k) = (5, 21, 2);
        let a: Vec<f32> = (0..m * k)
            .map(|i| if i % 2 == 0 { -1.0 } else { 0.5 })
            .collect();
        let mut b = vec![0.0f32; k * n];
        for j in 0..n {
            let (first, second) = match j % 4 {
                0 => (0.0, -0.0),
                1 => (f32::NAN, 1.0),
                2 => (3.0, 1.0),
                _ => (-3.0, 1.0),
            };
            b[j] = first;
            b[n + j] = second;
        }
        let bias = vec![-0.0f32; m];
        let product = |relu: bool| Gemm {
            m,
            n,
            k,
            a: Matrix::Float(&a),
            b: Rhs::Dense(&b),
            bias: Some(&bias),
            relu,
        };
        for kernel in fast_kernels().chain([Kernel::Reference]) {
            for parallelism in [Parallelism::Auto, Parallelism::Serial] {
                // ReLU を掛けなければ、-0 と NaN はそのまま出る
                let plain = run(&product(false), kernel, parallelism);
                assert_eq!(plain[0].to_bits(), (-0.0f32).to_bits(), "{kernel:?}");
                assert!(plain[1].is_nan(), "{kernel:?}");
                assert_eq!((plain[2], plain[3]), (-2.5, 3.5), "{kernel:?}");
                // ReLU は、-0・NaN・負を +0 にし、正はそのまま
                let rectified = run(&product(true), kernel, parallelism);
                for (i, v) in rectified.iter().enumerate() {
                    let want = if i % n % 4 == 3 { 3.5f32 } else { 0.0 };
                    assert_eq!(v.to_bits(), want.to_bits(), "{kernel:?} element {i}");
                }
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
        for kernel in fast_kernels().chain([Kernel::Reference]) {
            assert_eq!(
                run(&g, kernel, Parallelism::Auto),
                vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
            );
        }
    }

    #[test]
    fn batched_matmul_gives_the_same_bits_on_every_path() {
        // (前の軸, m, k, n, 右が共通の行列か)。小さい積がたくさん (積ごとに並列)、大きい積 (積の中で
        // 並列)、右が共通 (1 つの積にまとめる)、小さいが 1 帯が長い積 (帯を共有の領域に並べるので、
        // 積ごとに並列にせず、順に計算する)
        for &(batch, m, k, n, shared) in &[
            (6, 5, 7, 9, false),
            (3, 40, 300, 33, false),
            (4, 9, 20, 17, true),
            (2, 1, LOCAL_KEEP / NR + 1, 1, false),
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
                let mut shared = vec![f32::NAN; shared_len(m, k, n, RhsKind::Dense)];
                matmul(
                    &a,
                    &a_shape,
                    &b,
                    &b_shape,
                    &mut out,
                    &execution,
                    kernel,
                    &mut shared,
                )
                .unwrap();
                out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            };
            let want = bits(Kernel::Reference, Parallelism::Auto);
            for kernel in fast_kernels() {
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
    fn combined_panels_stay_within_the_expansion_budget() {
        for strips in 1..=65 {
            for tasks in 1..=strips {
                let depth = panel_depth(Isa::Avx2, strips, tasks);
                for k in [KC - 1, KC, KC + 1, 2 * KC, 4 * KC + 1] {
                    let need = MC * k.min(depth) * tasks;
                    let budget = half_panel_scratch(MC as u64, k as u64, (strips * NR - 1) as u64);
                    assert!(
                        need as u64 <= budget,
                        "{strips} strips, {tasks} tasks, k={k}"
                    );
                }
            }
        }
    }

    #[test]
    fn shared_half_panel_reuses_weights_only_when_rows_supply_enough_tasks() {
        let strips = 480_usize.div_ceil(NR);
        // 1024 × 512 × 480 の 1×1 畳み込み。列をまとめても 64 タスクを保つ。
        assert_eq!(partition(1024, strips, 8, true), (MC / 2, strips));
        // 行が少ない積は並列度を落とさず、列でも分ける。
        assert_eq!(partition(192, strips, 8, true), (MC, NC));
        assert_eq!(partition(1024, strips, 1, true), (MC / 2, strips));
        assert_eq!(partition(1024, strips, 2, true), (MC / 2, strips));
        // 重みを一度に展開できない積と、帯が多い積は今までどおり。
        assert_eq!(partition(1024, strips, 8, false), (MC, NC));
        let first = NC + NC / 2;
        assert_eq!(partition(1024, first - 1, 8, true), (MC, NC));
        assert_eq!(partition(1024, first, 8, true), (MC / 2, first));
        assert_eq!(partition(1024, 2 * NC, 8, true), (MC / 2, 2 * NC));
        assert_eq!(partition(1024, 2 * NC + 1, 8, true), (MC, NC));
    }

    #[test]
    fn compact_panels_match_f32_across_remainders() {
        for (m, k, n) in [
            (19, 259, 17),
            (33, 1025, 63),
            (35, 1024, 72),
            (8 * MC + 1, 2 * KC, (NC + NC / 2) * NR - 1),
        ] {
            let halves: Vec<_> = (0..m * k)
                .map(|i| half::f16::from_bits([1, 0x8000, 0x3c00, 0xbe00, 0x0200][i % 5]))
                .collect();
            let floats: Vec<_> = halves.iter().map(|v| widen::scalar(v.to_bits())).collect();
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
            for kernel in fast_kernels() {
                for parallelism in [Parallelism::Auto, Parallelism::Serial] {
                    let got = run(&compact, kernel, parallelism);
                    assert!(
                        same_bits(&want, &got),
                        "{kernel:?} {parallelism:?} {m}x{k}x{n}"
                    );
                }
            }
        }
    }

    /// 帯の順で持つ `f16` の右辺は、行優先に広げた右辺と同じビット列を出す。帯の端数、行の数
    /// (タスクが全部の行を受け持つ)、k の区間の境界によらない。
    #[test]
    fn strip_ordered_operands_match_the_logical_matrix() {
        for &(m, k, n) in &[
            (1, 1, 1),
            (5, 3, 16),
            (7, 9, 17),
            (40, 192, 300),
            (33, 300, 47),
            (130, 20, 100),
            (300, 7, 33),
        ] {
            let a = lcg(11, m * k);
            let halves: Vec<_> = lcg(12, k * n)
                .iter()
                .enumerate()
                .map(|(i, &v)| match i % 97 {
                    0 => half::f16::from_bits(0x8000),
                    1 => half::f16::from_bits(0x0001),
                    _ => half::f16::from_f32(v),
                })
                .collect();
            let floats: Vec<f32> = halves.iter().map(|v| widen::scalar(v.to_bits())).collect();
            let strips = strips_of(&halves, k, n);
            assert_eq!(strips.len() as u64, packed_len(k as u64, n as u64));
            // 帯から行優先に戻すと、元の値になる
            for kernel in fast_kernels().chain([Kernel::Reference]) {
                let mut back = vec![f32::NAN; k * n];
                widen_strips(&strips, k, n, &mut back, kernel);
                assert!(same_bits(&back, &floats), "{kernel:?} {k}x{n}");
            }
            let dense = Gemm {
                m,
                n,
                k,
                a: Matrix::Float(&a),
                b: Rhs::Dense(&floats),
                bias: None,
                relu: false,
            };
            let want = run(&dense, Kernel::Reference, Parallelism::Serial);
            let arranged = Gemm {
                b: Rhs::HalfStrips(&strips),
                ..dense
            };
            for kernel in fast_kernels() {
                for parallelism in [Parallelism::Auto, Parallelism::Serial] {
                    let got = run(&arranged, kernel, parallelism);
                    assert!(
                        same_bits(&got, &want),
                        "{kernel:?} {parallelism:?} {m}x{n}x{k}"
                    );
                }
            }
        }
    }

    /// 1 帯が大きい積は、帯を共有の領域に並べ、スレッドの領域を使わない (行優先の右辺でも、帯の順の
    /// `f16` の右辺でも)。小さい積は、スレッドの領域に並べて使い回す。
    #[test]
    fn a_thread_does_not_hold_the_strips_of_a_product_with_a_long_inner_dimension() {
        let kept = || TASK_SCRATCH.with(|cell| cell.borrow().0.len());
        for kernel in fast_kernels() {
            // 端の 1 帯 (k × 16 要素) が上限を超える
            let (m, k, n) = (1, LOCAL_KEEP / NR + 1, NR + 1);
            let a = lcg(21, m * k);
            let halves: Vec<_> = lcg(22, k * n)
                .iter()
                .map(|&v| half::f16::from_f32(v))
                .collect();
            let b: Vec<f32> = halves.iter().map(|v| widen::scalar(v.to_bits())).collect();
            let strips = strips_of(&halves, k, n);
            let g = Gemm {
                m,
                n,
                k,
                a: Matrix::Float(&a),
                b: Rhs::Dense(&b),
                bias: None,
                relu: false,
            };
            let arranged = Gemm {
                b: Rhs::HalfStrips(&strips),
                ..g
            };
            // 行が少ない行優先の右辺は、端数の 1 帯だけを並べる。帯の順の `f16` は、2 帯とも広げる
            assert_eq!(shared_len(m, k, n, RhsKind::Dense), k * NR);
            assert_eq!(shared_len(m, k, n, RhsKind::HalfStrips), k * 2 * NR);
            TASK_SCRATCH.with(|cell| cell.borrow_mut().0 = Vec::new());
            let want = run(&g, Kernel::Reference, Parallelism::Serial);
            assert!(same_bits(&run(&g, kernel, Parallelism::Serial), &want));
            assert!(same_bits(
                &run(&arranged, kernel, Parallelism::Serial),
                &want
            ));
            assert_eq!(kept(), 0, "{kernel:?}");
            // 端の 1 帯が小さい積の領域は残す
            let (m, k, n) = (7, 9, NR + 1);
            let (a, b) = (lcg(23, m * k), lcg(24, k * n));
            let g = Gemm {
                m,
                n,
                k,
                a: Matrix::Float(&a),
                b: Rhs::Dense(&b),
                bias: None,
                relu: false,
            };
            let want = run(&g, Kernel::Reference, Parallelism::Serial);
            assert!(same_bits(&run(&g, kernel, Parallelism::Serial), &want));
            assert_eq!(kept(), k * NR, "{kernel:?}");
        }
    }

    #[test]
    fn products_that_share_their_strips_are_not_run_in_parallel_over_the_batch() {
        // 小さい積がたくさん
        assert!(parallel_over_batch(6, 5, 7, 9));
        // 積が 1 つのときと、大きい積は、積の中で並列にする
        assert!(!parallel_over_batch(1, 5, 7, 9));
        assert!(!parallel_over_batch(3, 40, 300, 33));
        // 積和の回数は少ないが、1 帯 (k × 16 要素) がスレッドの領域の上限を超える。帯は割り当ての
        // 領域に並べるので、同時には走らせない
        assert!(parallel_over_batch(2, 1, LOCAL_KEEP / NR, 1));
        assert!(!parallel_over_batch(2, 1, LOCAL_KEEP / NR + 1, 1));
        assert!(!parallel_over_batch(2, 1, 24_576, 1));
    }

    #[test]
    fn only_products_that_split_rows_or_have_long_strips_share_their_strips() {
        // 行が 128 以下、または帯の順の右辺なら、帯を共有しない
        for kind in [RhsKind::Dense, RhsKind::Im2col] {
            assert_eq!(shared_len(128, 300, 100, kind), 0);
            assert_eq!(shared_len(129, 300, 100, kind), 300 * 112);
            assert_eq!(shared_len(129, 0, 100, kind), 0);
            assert_eq!(shared_len(129, 300, 0, kind), 0);
        }
        assert_eq!(shared_len(4096, 300, 100, RhsKind::HalfStrips), 0);
        assert_eq!(shared_len(4096, 300, 100, RhsKind::Packed), 0);
        // 1 帯がスレッドの領域の上限 (1 MiB) を超える積は、行の数によらず、並べ直す帯を共有する
        let long = LOCAL_KEEP / NR + 1;
        assert_eq!(shared_len(1, long - 1, 100, RhsKind::Im2col), 0);
        assert_eq!(shared_len(1, long, 100, RhsKind::Im2col), long * 112);
        assert_eq!(shared_len(4096, long, 100, RhsKind::HalfStrips), long * 112);
        // 行が 16 以下の行優先の右辺は、端数の帯だけを並べる (ほかの帯はそのまま読む)。端数が
        // 無ければ、領域は要らない
        assert_eq!(shared_len(16, long, 100, RhsKind::Dense), long * 16);
        assert_eq!(shared_len(16, long, 96, RhsKind::Dense), 0);
        assert_eq!(shared_len(17, long, 96, RhsKind::Dense), long * 96);
        // そのまま読める右辺は、並べる領域が要らない
        assert_eq!(shared_len(4096, long, 100, RhsKind::Packed), 0);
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
