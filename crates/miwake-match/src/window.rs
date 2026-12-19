//! 窓の和 S (チャネルごと) と二乗和 Q (照合する全チャネルの合計) を、出力の行ごとに整数で求める。
//! どちらもマスクの内側だけを数える。
//!
//! タイルの列の範囲 `[xs, xs+tw)` を決め、出力の行を上から 1 つずつ進める。
//!
//! マスクが無ければ、列の和を 1 行ずつ下へ滑らせ、それを横に滑らせる。`u8` の画像で、二乗和の合計が
//! 取りうる最大値 (有効な画素の数 × 照合するチャネルの数 × 255²) が `u32` に収まるなら ([`fits_u32`])、
//! `u32` で数える (狭い経路)。グレーなら有効な画素が 66,051 まで、RGB なら 22,017 まで。途中の値が
//! 桁あふれしても、最後の値が収まれば剰余の計算で正しい。狭い経路の列の和は和も二乗和も要素ごとに持ち、
//! 縦に滑らせるループを連続した要素の足し引きにする。横に滑らせるときは、チャネルごとの足し引きを
//! 1 つのループに並べ、依存の鎖を並行に進める。収まらなければ `u64` で数える (広い経路)。
//!
//! マスクがあれば、テンプレートの行ごとの連続区間について、画像の行の累積和の差を足す。

use miwake_core::{Image, SampleType};

use crate::kernels::Kernels;
use crate::prep::Prepared;
use crate::score::MAX_C;

/// 窓の和と二乗和を `u32` で数えられるか (狭い経路を使うか)。
///
/// `u8` の画像で、二乗和の合計が取りうる最大値 [`Prepared::q_max`] (有効な画素の数 × 照合する
/// チャネルの数 × 255²) が `u32` に収まるとき。チャネルごとの和 (有効な画素の数 × 255) は
/// それより小さいので、同じ条件で収まる。画素の数だけで決めると、複数のチャネルの合計があふれる。
pub(crate) fn fits_u32(prep: &Prepared) -> bool {
    prep.sample == SampleType::U8 && prep.q_max() <= u32::MAX as u128
}

/// 窓の和の要素 (狭い経路の `u32` か、広い経路の `u64`)。枝刈りの上界 ([`crate::bound`]) で使う。
pub(crate) trait SumElem: Copy + Send + Sync + 'static {
    /// `f64` にした値。枝刈りで使う窓の和 (`u8` の画像、窓の画素が [`crate::bound::MAX_PIXELS`] 以下)
    /// は 2^53 未満なので厳密 (`u16` の画像や大きい窓の広い経路の和は、この限りでない)。
    fn to_f64(self) -> f64;
}

impl SumElem for u32 {
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }
}

impl SumElem for u64 {
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }
}

/// 出力の 1 行の窓の和。チャネルごとの和は `s[k * tw + x]`、二乗和の合計は `q[x]`。
#[derive(Clone, Copy)]
pub(crate) enum SumsRow<'a> {
    /// 狭い経路 (`u32`)。
    Narrow { s: &'a [u32], q: &'a [u32] },
    /// 広い経路 (`u64`)。
    Wide { s: &'a [u64], q: &'a [u64] },
}

/// 整数のサンプル (`u8` か `u16`)。
pub(crate) trait IntSample: Copy + Send + Sync + 'static {
    fn row(img: &Image, y: usize) -> &[Self];
    fn get(self) -> u64;
}

impl IntSample for u8 {
    #[inline]
    fn row(img: &Image, y: usize) -> &[u8] {
        img.row(y as u32)
    }

    #[inline]
    fn get(self) -> u64 {
        self as u64
    }
}

impl IntSample for u16 {
    #[inline]
    fn row(img: &Image, y: usize) -> &[u16] {
        img.row_u16(y as u32)
    }

    #[inline]
    fn get(self) -> u64 {
        self as u64
    }
}

/// 狭い経路の列の和 (`u8` の画像、`u32`)。和も二乗和も要素ごと (画素のチャネルを並べたまま、
/// `cw * cpp` 要素) に持つ。縦に滑らせるループが連続した要素の足し引きになり、ベクトル化できる。
/// 照合しないチャネル (アルファ) の要素も数えるが、横に足すときに使わない。
#[derive(Default)]
struct NarrowCols {
    s: Vec<u32>,
    q: Vec<u32>,
}

/// 広い経路の列の和 (`u64`)。
#[derive(Default)]
struct WideCols {
    s: Vec<u64>,
    q: Vec<u64>,
}

impl NarrowCols {
    fn init(&mut self, img: &Image, prep: &Prepared, xs: usize, tw: usize, top: usize) {
        let n = (tw + prep.w - 1) * prep.cpp;
        let x0 = xs * prep.cpp;
        self.s.clear();
        self.s.resize(n, 0);
        self.q.clear();
        self.q.resize(n, 0);
        for r in top..top + prep.h {
            let row = &img.row(r as u32)[x0..x0 + n];
            for ((cs, cq), &v) in self.s.iter_mut().zip(self.q.iter_mut()).zip(row) {
                let v = v as u32;
                *cs = cs.wrapping_add(v);
                *cq = cq.wrapping_add(v * v);
            }
        }
    }

    /// 行 `top` を外し、行 `top + h` を足す。
    #[inline(always)]
    fn slide(&mut self, img: &Image, prep: &Prepared, xs: usize, top: usize) {
        let n = self.s.len();
        let x0 = xs * prep.cpp;
        let add = &img.row((top + prep.h) as u32)[x0..x0 + n];
        let sub = &img.row(top as u32)[x0..x0 + n];
        for (((cs, cq), &a), &d) in self.s.iter_mut().zip(self.q.iter_mut()).zip(add).zip(sub) {
            let (a, d) = (a as u32, d as u32);
            *cs = cs.wrapping_add(a).wrapping_sub(d);
            *cq = cq.wrapping_add(a * a).wrapping_sub(d * d);
        }
    }

    /// 列の和を横に `w` 列ずつ足す。`s[k * tw + x]` (チャネルごと) と `q[x]` (照合するチャネルの合計) に書く。
    fn horizontal<const CPP: usize, const C: usize>(
        &self,
        prep: &Prepared,
        tw: usize,
        s: &mut [u32],
        q: &mut [u32],
    ) {
        let w = prep.w;
        // slot_map は画像のチャネル順で、アルファがあるときは末尾にある。
        assert!(C <= CPP && prep.act.iter().copied().eq(0..C));
        let n = (tw + w - 1) * CPP;
        assert!(self.s.len() >= n && self.q.len() >= n);
        assert!(s.len() >= C * tw && q.len() >= tw);
        let (cs, cq) = (&self.s[..n], &self.q[..n]);
        let mut rs = [0u32; C];
        let mut rq = 0u32;
        for i in 0..w {
            for k in 0..C {
                rs[k] = rs[k].wrapping_add(cs[i * CPP + k]);
                rq = rq.wrapping_add(cq[i * CPP + k]);
            }
        }
        for k in 0..C {
            s[k * tw] = rs[k];
        }
        q[0] = rq;
        for x in 1..tw {
            let (ia, id) = ((x + w - 1) * CPP, (x - 1) * CPP);
            // SAFETY: 添字は上の assert で確かめた範囲に入る (ia + k < (tw + w - 1) * CPP = n、
            // k * tw + x < C * tw)。
            unsafe {
                let mut dq = 0u32;
                for k in 0..C {
                    rs[k] = rs[k]
                        .wrapping_add(*cs.get_unchecked(ia + k))
                        .wrapping_sub(*cs.get_unchecked(id + k));
                    *s.get_unchecked_mut(k * tw + x) = rs[k];
                    dq = dq
                        .wrapping_add(*cq.get_unchecked(ia + k))
                        .wrapping_sub(*cq.get_unchecked(id + k));
                }
                rq = rq.wrapping_add(dq);
                *q.get_unchecked_mut(x) = rq;
            }
        }
    }
}

impl WideCols {
    fn init<S: IntSample>(
        &mut self,
        img: &Image,
        prep: &Prepared,
        xs: usize,
        tw: usize,
        top: usize,
    ) {
        let cpp = prep.cpp;
        let cw = tw + prep.w - 1;
        self.s.clear();
        self.s.resize(cw * cpp, 0);
        self.q.clear();
        self.q.resize(cw, 0);
        for r in top..top + prep.h {
            self.add_row::<S>(&S::row(img, r)[xs * cpp..(xs + cw) * cpp], prep, true);
        }
    }

    fn add_row<S: IntSample>(&mut self, row: &[S], prep: &Prepared, add: bool) {
        let cpp = prep.cpp;
        for (cs, &v) in self.s.iter_mut().zip(row) {
            *cs = if add {
                cs.wrapping_add(v.get())
            } else {
                cs.wrapping_sub(v.get())
            };
        }
        for (cq, px) in self.q.iter_mut().zip(row.chunks_exact(cpp)) {
            let a: u64 = prep.act.iter().map(|&j| px[j].get() * px[j].get()).sum();
            *cq = if add {
                cq.wrapping_add(a)
            } else {
                cq.wrapping_sub(a)
            };
        }
    }

    fn slide<S: IntSample>(&mut self, img: &Image, prep: &Prepared, xs: usize, top: usize) {
        let cpp = prep.cpp;
        let cw = self.q.len();
        self.add_row::<S>(
            &S::row(img, top + prep.h)[xs * cpp..(xs + cw) * cpp],
            prep,
            true,
        );
        self.add_row::<S>(&S::row(img, top)[xs * cpp..(xs + cw) * cpp], prep, false);
    }

    fn horizontal(&self, prep: &Prepared, tw: usize, s: &mut [u64], q: &mut [u64]) {
        let (w, cpp) = (prep.w, prep.cpp);
        for (k, &slot) in prep.act.iter().enumerate() {
            let out = &mut s[k * tw..(k + 1) * tw];
            let mut r: u64 = (0..w).map(|i| self.s[i * cpp + slot]).sum();
            out[0] = r;
            for x in 1..tw {
                r = r
                    .wrapping_add(self.s[(x + w - 1) * cpp + slot])
                    .wrapping_sub(self.s[(x - 1) * cpp + slot]);
                out[x] = r;
            }
        }
        let mut r: u64 = self.q[..w].iter().sum();
        q[0] = r;
        for x in 1..tw {
            r = r
                .wrapping_add(self.q[x + w - 1])
                .wrapping_sub(self.q[x - 1]);
            q[x] = r;
        }
    }
}

/// タイルの窓の和を、出力の行を 1 つずつ進めながら求める。
#[derive(Default)]
pub(crate) struct RowSums {
    tw: usize,
    xs: usize,
    /// 次に求める出力の行。
    next: usize,
    /// 列の和が表す窓の先頭の行。
    top: usize,
    /// 狭い経路 (`u32`) か。
    narrow: bool,
    /// 狭い経路の現在の行の和 (`s32[k * tw + x]`) と二乗和 (`q32[x]`)。
    s32: Vec<u32>,
    q32: Vec<u32>,
    /// 広い経路の現在の行の和と二乗和。
    s64: Vec<u64>,
    q64: Vec<u64>,
    ncols: NarrowCols,
    wcols: WideCols,
    /// マスクありのときの、画像の行の累積和 (チャネルごと) と二乗和の累積和。
    pre_s: Vec<u64>,
    pre_q: Vec<u64>,
    acc_s: Vec<u64>,
    acc_q: Vec<u64>,
}

/// 画素の並び (`cpp`) と照合するチャネルの数 (`c`) を定数にして呼び分ける。照合するチャネルは、グレーの
/// 並びなら 1、カラーの並びなら 3 (アルファは照合しない) なので、組み合わせはこの 4 つだけ。
macro_rules! dispatch_layout {
    ($cpp:expr, $c:expr, $f:ident ( $($arg:expr),* )) => {
        match ($cpp, $c) {
            (1, 1) => $f::<1, 1>($($arg),*),
            (2, 1) => $f::<2, 1>($($arg),*),
            (3, 3) => $f::<3, 3>($($arg),*),
            (4, 3) => $f::<4, 3>($($arg),*),
            (cpp, c) => unreachable!("unsupported layout: {cpp} samples, {c} matched"),
        }
    };
}
pub(crate) use dispatch_layout;

fn narrow_horizontal<const CPP: usize, const C: usize>(r: &mut RowSums, prep: &Prepared) {
    r.ncols
        .horizontal::<CPP, C>(prep, r.tw, &mut r.s32, &mut r.q32);
}

impl RowSums {
    /// 列 `[xs, xs+tw)`、出力の行 `ys` から始める。
    pub(crate) fn start<S: IntSample>(
        &mut self,
        img: &Image,
        prep: &Prepared,
        xs: usize,
        ys: usize,
        tw: usize,
    ) {
        let c = prep.c();
        self.tw = tw;
        self.xs = xs;
        self.next = ys;
        self.top = ys;
        self.narrow = fits_u32(prep);
        if self.narrow {
            self.s32.clear();
            self.s32.resize(c * tw, 0);
            self.q32.clear();
            self.q32.resize(tw, 0);
        } else {
            self.s64.clear();
            self.s64.resize(c * tw, 0);
            self.q64.clear();
            self.q64.resize(tw, 0);
        }
        if prep.masked {
            return;
        }
        if self.narrow {
            self.ncols.init(img, prep, xs, tw, ys);
        } else {
            self.wcols.init::<S>(img, prep, xs, tw, ys);
        }
    }

    /// 出力の行 `y` の和を求める。`y` は [`RowSums::start`] の `ys` から 1 ずつ増やして渡す。
    pub(crate) fn row<S: IntSample>(
        &mut self,
        img: &Image,
        prep: &Prepared,
        y: usize,
        kernels: &Kernels,
    ) {
        debug_assert_eq!(y, self.next, "rows must be visited in order");
        self.next = y + 1;
        if prep.masked {
            self.masked_row::<S>(img, prep, y);
            return;
        }
        if self.narrow {
            while self.top < y {
                kernels.vectorize(|| self.ncols.slide(img, prep, self.xs, self.top));
                self.top += 1;
            }
            dispatch_layout!(prep.cpp, prep.c(), narrow_horizontal(self, prep));
        } else {
            while self.top < y {
                self.wcols.slide::<S>(img, prep, self.xs, self.top);
                self.top += 1;
            }
            self.wcols
                .horizontal(prep, self.tw, &mut self.s64, &mut self.q64);
        }
    }

    /// 現在の行の位置 `x` (タイルの左端からの位置) のチャネルごとの和と、二乗和の合計。
    #[inline]
    pub(crate) fn at(&self, c: usize, x: usize) -> ([u64; MAX_C], u64) {
        let mut s = [0u64; MAX_C];
        if self.narrow {
            for (k, v) in s.iter_mut().enumerate().take(c) {
                *v = self.s32[k * self.tw + x] as u64;
            }
            (s, self.q32[x] as u64)
        } else {
            for (k, v) in s.iter_mut().enumerate().take(c) {
                *v = self.s64[k * self.tw + x];
            }
            (s, self.q64[x])
        }
    }

    /// 現在の行の窓の和 (チャネルごとの和 `[k * tw + x]`、二乗和の合計 `[x]`)。
    pub(crate) fn row_sums(&self) -> SumsRow<'_> {
        if self.narrow {
            SumsRow::Narrow {
                s: &self.s32,
                q: &self.q32,
            }
        } else {
            SumsRow::Wide {
                s: &self.s64,
                q: &self.q64,
            }
        }
    }

    fn masked_row<S: IntSample>(&mut self, img: &Image, prep: &Prepared, y: usize) {
        let (w, cpp) = (prep.w, prep.cpp);
        let c = prep.c();
        let tw = self.tw;
        let cw = tw + w - 1;
        self.acc_s.clear();
        self.acc_s.resize(c * tw, 0);
        self.acc_q.clear();
        self.acc_q.resize(tw, 0);
        // 累積和の行 (先頭は 0)
        self.pre_s.clear();
        self.pre_s.resize(c * (cw + 1), 0);
        self.pre_q.clear();
        self.pre_q.resize(cw + 1, 0);
        for (ty, runs) in prep.runs.iter().enumerate() {
            if runs.is_empty() {
                continue;
            }
            let row = S::row(img, y + ty);
            for i in 0..cw {
                let px = &row[(self.xs + i) * cpp..(self.xs + i + 1) * cpp];
                let mut sq = 0u64;
                for (k, &slot) in prep.act.iter().enumerate() {
                    let v = px[slot].get();
                    let base = k * (cw + 1);
                    self.pre_s[base + i + 1] = self.pre_s[base + i] + v;
                    sq += v * v;
                }
                self.pre_q[i + 1] = self.pre_q[i] + sq;
            }
            for &(a, b) in runs {
                for k in 0..c {
                    let ps = &self.pre_s[k * (cw + 1)..(k + 1) * (cw + 1)];
                    let out = &mut self.acc_s[k * tw..(k + 1) * tw];
                    for x in 0..tw {
                        out[x] += ps[x + b] - ps[x + a];
                    }
                }
                for x in 0..tw {
                    self.acc_q[x] += self.pre_q[x + b] - self.pre_q[x + a];
                }
            }
        }
        if self.narrow {
            // fits_u32 の条件 (有効な画素の数 × 照合するチャネルの数 × 255² が u32 に収まる) で、
            // 和も二乗和の合計も u32 に収まるので、変換で値は変わらない
            debug_assert!(self.acc_q.iter().all(|&v| v <= u32::MAX as u64));
            for (d, &v) in self.s32.iter_mut().zip(&self.acc_s) {
                *d = v as u32;
            }
            for (d, &v) in self.q32.iter_mut().zip(&self.acc_q) {
                *d = v as u32;
            }
        } else {
            self.s64.copy_from_slice(&self.acc_s);
            self.q64.copy_from_slice(&self.acc_q);
        }
    }
}
