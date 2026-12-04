//! 窓の和 S (チャネルごと) と二乗和 Q (照合する全チャネルの合計) を、出力の行ごとに整数で求める。
//! どちらもマスクの内側だけを数える。
//!
//! タイルの列の範囲 `[xs, xs+tw)` を決め、出力の行を上から 1 つずつ進める。
//!
//! マスクが無ければ、列の和 (和は要素ごと、二乗和は画素ごと) を 1 行ずつ下へ滑らせ、それを横に
//! 滑らせる。`u8` で窓の画素が [`NARROW_MAX`] 以下なら二乗和まで `u32` に収まるので、`u32` で数える
//! (狭い経路)。途中の値が桁あふれしても、最後の値が収まれば剰余の計算で正しい。
//! 横に滑らせるときは、チャネルごとの足し引きを 1 つのループに並べ、依存の鎖を並行に進める。
//!
//! マスクがあれば、テンプレートの行ごとの連続区間について、画像の行の累積和の差を足す。

use miwake_core::{Image, SampleType};

use crate::prep::Prepared;
use crate::score::MAX_C;

/// `u32` で数えられる窓の画素数の上限 (`255² · m < 2^32`)。
pub(crate) const NARROW_MAX: usize = 66051;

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

/// 狭い経路の列の和 (`u8` の画像、`u32`)。
#[derive(Default)]
struct NarrowCols {
    /// 要素ごとの列の和 (画素のチャネルを並べたまま、`cw * cpp` 要素)。
    s: Vec<u32>,
    /// 画素ごとの、照合するチャネルの二乗の和の列の和 (`cw` 要素)。
    q: Vec<u32>,
}

/// 広い経路の列の和 (`u64`)。
#[derive(Default)]
struct WideCols {
    s: Vec<u64>,
    q: Vec<u64>,
}

/// 照合するチャネルなら 1、そうでなければ 0 (画素の中の位置ごと)。
fn weights<const CPP: usize>(prep: &Prepared) -> [u32; CPP] {
    let mut wt = [0u32; CPP];
    for &slot in &prep.act {
        wt[slot] = 1;
    }
    wt
}

impl NarrowCols {
    fn init<const CPP: usize>(&mut self, img: &Image, prep: &Prepared, xs: usize, tw: usize, top: usize) {
        let cw = tw + prep.w - 1;
        self.s.clear();
        self.s.resize(cw * CPP, 0);
        self.q.clear();
        self.q.resize(cw, 0);
        let wt = weights::<CPP>(prep);
        for r in top..top + prep.h {
            let row = &img.row(r as u32)[xs * CPP..(xs + cw) * CPP];
            for (cs, &v) in self.s.iter_mut().zip(row) {
                *cs = cs.wrapping_add(v as u32);
            }
            for (cq, px) in self.q.iter_mut().zip(row.chunks_exact(CPP)) {
                let mut a = 0u32;
                for j in 0..CPP {
                    a += wt[j] * (px[j] as u32 * px[j] as u32);
                }
                *cq = cq.wrapping_add(a);
            }
        }
    }

    /// 行 `top` を外し、行 `top + h` を足す。
    fn slide<const CPP: usize>(&mut self, img: &Image, prep: &Prepared, xs: usize, top: usize) {
        let cw = self.q.len();
        let wt = weights::<CPP>(prep);
        let add = &img.row((top + prep.h) as u32)[xs * CPP..(xs + cw) * CPP];
        let sub = &img.row(top as u32)[xs * CPP..(xs + cw) * CPP];
        for ((cs, &a), &d) in self.s.iter_mut().zip(add).zip(sub) {
            *cs = cs.wrapping_add(a as u32).wrapping_sub(d as u32);
        }
        for ((cq, pa), pd) in self
            .q
            .iter_mut()
            .zip(add.chunks_exact(CPP))
            .zip(sub.chunks_exact(CPP))
        {
            let (mut a, mut d) = (0u32, 0u32);
            for j in 0..CPP {
                a += wt[j] * (pa[j] as u32 * pa[j] as u32);
                d += wt[j] * (pd[j] as u32 * pd[j] as u32);
            }
            *cq = cq.wrapping_add(a).wrapping_sub(d);
        }
    }

    /// 列の和を横に `w` 列ずつ足す。`s[k * tw + x]` と `q[x]` に書く。
    fn horizontal<const CPP: usize, const C: usize>(&self, prep: &Prepared, tw: usize, s: &mut [u32], q: &mut [u32]) {
        let w = prep.w;
        let mut slots = [0usize; C];
        slots.copy_from_slice(&prep.act[..C]);
        assert!(slots.iter().all(|&j| j < CPP));
        assert!(self.s.len() >= (tw + w - 1) * CPP && self.q.len() >= tw + w - 1);
        assert!(s.len() >= C * tw && q.len() >= tw);
        let (cs, cq) = (&self.s[..], &self.q[..]);
        let mut rs = [0u32; C];
        let mut rq = 0u32;
        for i in 0..w {
            for k in 0..C {
                rs[k] = rs[k].wrapping_add(cs[i * CPP + slots[k]]);
            }
            rq = rq.wrapping_add(cq[i]);
        }
        for k in 0..C {
            s[k * tw] = rs[k];
        }
        q[0] = rq;
        for x in 1..tw {
            let (ia, id) = ((x + w - 1) * CPP, (x - 1) * CPP);
            // SAFETY: 添字は上の assert で確かめた範囲に入る (ia + j < (tw + w - 1) * CPP、
            // x + w - 1 < tw + w - 1、k * tw + x < C * tw)。
            unsafe {
                for k in 0..C {
                    let j = slots[k];
                    rs[k] = rs[k]
                        .wrapping_add(*cs.get_unchecked(ia + j))
                        .wrapping_sub(*cs.get_unchecked(id + j));
                    *s.get_unchecked_mut(k * tw + x) = rs[k];
                }
                rq = rq
                    .wrapping_add(*cq.get_unchecked(x + w - 1))
                    .wrapping_sub(*cq.get_unchecked(x - 1));
                *q.get_unchecked_mut(x) = rq;
            }
        }
    }
}

impl WideCols {
    fn init<S: IntSample>(&mut self, img: &Image, prep: &Prepared, xs: usize, tw: usize, top: usize) {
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
            *cq = if add { cq.wrapping_add(a) } else { cq.wrapping_sub(a) };
        }
    }

    fn slide<S: IntSample>(&mut self, img: &Image, prep: &Prepared, xs: usize, top: usize) {
        let cpp = prep.cpp;
        let cw = self.q.len();
        self.add_row::<S>(&S::row(img, top + prep.h)[xs * cpp..(xs + cw) * cpp], prep, true);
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
            r = r.wrapping_add(self.q[x + w - 1]).wrapping_sub(self.q[x - 1]);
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

/// 画素の並び (`cpp`) と照合するチャネルの数 (`c`) を定数にして呼び分ける。
macro_rules! dispatch_layout {
    ($cpp:expr, $c:expr, $f:ident ( $($arg:expr),* )) => {
        match ($cpp, $c) {
            (1, 1) => $f::<1, 1>($($arg),*),
            (2, 1) => $f::<2, 1>($($arg),*),
            (3, 3) => $f::<3, 3>($($arg),*),
            (4, 3) => $f::<4, 3>($($arg),*),
            (4, 4) => $f::<4, 4>($($arg),*),
            (cpp, c) => unreachable!("unsupported layout: {cpp} samples, {c} matched"),
        }
    };
}

fn narrow_init<const CPP: usize, const C: usize>(r: &mut RowSums, img: &Image, prep: &Prepared, ys: usize) {
    r.ncols.init::<CPP>(img, prep, r.xs, r.tw, ys);
}

fn narrow_row<const CPP: usize, const C: usize>(r: &mut RowSums, img: &Image, prep: &Prepared, y: usize) {
    while r.top < y {
        r.ncols.slide::<CPP>(img, prep, r.xs, r.top);
        r.top += 1;
    }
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
        self.narrow = prep.sample == SampleType::U8 && prep.w * prep.h <= NARROW_MAX;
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
            dispatch_layout!(prep.cpp, c, narrow_init(self, img, prep, ys));
        } else {
            self.wcols.init::<S>(img, prep, xs, tw, ys);
        }
    }

    /// 出力の行 `y` の和を求める。`y` は [`RowSums::start`] の `ys` から 1 ずつ増やして渡す。
    pub(crate) fn row<S: IntSample>(&mut self, img: &Image, prep: &Prepared, y: usize) {
        debug_assert_eq!(y, self.next, "rows must be visited in order");
        self.next = y + 1;
        if prep.masked {
            self.masked_row::<S>(img, prep, y);
            return;
        }
        if self.narrow {
            dispatch_layout!(prep.cpp, prep.c(), narrow_row(self, img, prep, y));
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

    /// 狭い経路の現在の行 (チャネルごとの和 `[k * tw + x]`、二乗和の合計 `[x]`)。
    pub(crate) fn narrow_row(&self) -> Option<(&[u32], &[u32])> {
        self.narrow.then_some((&self.s32[..], &self.q32[..]))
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
