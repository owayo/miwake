//! 窓の和 S と二乗和 Q (チャネルごと、マスクの内側) を、出力の行ごとに整数で求める。
//!
//! タイルの列の範囲 `[xs, xs+tw)` を決め、出力の行を上から 1 つずつ進める。
//!
//! マスクが無ければ、要素ごとの列の和 (画素のチャネルを並べたまま) を 1 行ずつ下へ滑らせ、
//! それを横に滑らせる。`u8` で窓の画素が [`NARROW_MAX`] 以下なら二乗和まで `u32` に収まるので、
//! 列の和を `u32` で数える。途中の値が桁あふれしても、最後の値が収まれば剰余の計算で正しい。
//!
//! マスクがあれば、テンプレートの行ごとの連続区間について、画像の行の累積和の差を足す。

use miwake_core::{Image, SampleType};

use crate::prep::Prepared;
use crate::score::MAX_C;

/// 列の和を `u32` で数えられる窓の画素数の上限 (`255² · m < 2^32`)。
const NARROW_MAX: usize = 66051;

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

/// 列の和の型。足し引きは桁あふれを許す (剰余の計算)。
trait Acc: Copy + Default {
    fn of(v: u64) -> Self;
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn wide(self) -> u64;
}

impl Acc for u32 {
    #[inline]
    fn of(v: u64) -> u32 {
        v as u32
    }
    #[inline]
    fn add(self, o: u32) -> u32 {
        self.wrapping_add(o)
    }
    #[inline]
    fn sub(self, o: u32) -> u32 {
        self.wrapping_sub(o)
    }
    #[inline]
    fn wide(self) -> u64 {
        self as u64
    }
}

impl Acc for u64 {
    #[inline]
    fn of(v: u64) -> u64 {
        v
    }
    #[inline]
    fn add(self, o: u64) -> u64 {
        self.wrapping_add(o)
    }
    #[inline]
    fn sub(self, o: u64) -> u64 {
        self.wrapping_sub(o)
    }
    #[inline]
    fn wide(self) -> u64 {
        self
    }
}

/// 要素ごとの列の和 (和と二乗和)。
#[derive(Default)]
struct Cols<A> {
    s: Vec<A>,
    q: Vec<A>,
}

impl<A: Acc> Cols<A> {
    /// 行 `[top, top+h)` の列の和で始める。
    fn init<S: IntSample>(&mut self, img: &Image, prep: &Prepared, xs: usize, tw: usize, top: usize) {
        let (w, h, cpp) = (prep.w, prep.h, prep.cpp);
        let n = (tw + w - 1) * cpp;
        let x0 = xs * cpp;
        self.s.clear();
        self.s.resize(n, A::default());
        self.q.clear();
        self.q.resize(n, A::default());
        for r in top..top + h {
            let row = &S::row(img, r)[x0..x0 + n];
            for ((cs, cq), &v) in self.s.iter_mut().zip(self.q.iter_mut()).zip(row) {
                let v = v.get();
                *cs = cs.add(A::of(v));
                *cq = cq.add(A::of(v * v));
            }
        }
    }

    /// 行 `top` を外し、行 `top + h` を足す。
    fn slide<S: IntSample>(&mut self, img: &Image, prep: &Prepared, xs: usize, top: usize) {
        let n = self.s.len();
        let x0 = xs * prep.cpp;
        let add = &S::row(img, top + prep.h)[x0..x0 + n];
        let sub = &S::row(img, top)[x0..x0 + n];
        for (((cs, cq), &a), &d) in self.s.iter_mut().zip(self.q.iter_mut()).zip(add).zip(sub) {
            let (a, d) = (a.get(), d.get());
            *cs = cs.add(A::of(a)).sub(A::of(d));
            *cq = cq.add(A::of(a * a)).sub(A::of(d * d));
        }
    }

    /// 列の和を横に `w` 列ずつ足して、チャネルごとの窓の和を書く。
    fn horizontal(&self, prep: &Prepared, tw: usize, s: &mut [u64], q: &mut [u64]) {
        match prep.act.len() {
            1 => self.horizontal_c::<1>(prep, tw, s, q),
            2 => self.horizontal_c::<2>(prep, tw, s, q),
            3 => self.horizontal_c::<3>(prep, tw, s, q),
            _ => self.horizontal_c::<4>(prep, tw, s, q),
        }
    }

    /// チャネルの数を固定して、チャネルごとの足し引きを 1 つのループに並べる (依存の鎖を並行に進める)。
    fn horizontal_c<const C: usize>(&self, prep: &Prepared, tw: usize, s: &mut [u64], q: &mut [u64]) {
        let (w, cpp) = (prep.w, prep.cpp);
        let mut slots = [0usize; C];
        slots.copy_from_slice(&prep.act[..C]);
        let mut rs = [A::default(); C];
        let mut rq = [A::default(); C];
        for i in 0..w {
            for k in 0..C {
                rs[k] = rs[k].add(self.s[i * cpp + slots[k]]);
                rq[k] = rq[k].add(self.q[i * cpp + slots[k]]);
            }
        }
        for k in 0..C {
            s[k * tw] = rs[k].wide();
            q[k * tw] = rq[k].wide();
        }
        for x in 1..tw {
            let (ia, id) = ((x + w - 1) * cpp, (x - 1) * cpp);
            for k in 0..C {
                rs[k] = rs[k].add(self.s[ia + slots[k]]).sub(self.s[id + slots[k]]);
                rq[k] = rq[k].add(self.q[ia + slots[k]]).sub(self.q[id + slots[k]]);
                s[k * tw + x] = rs[k].wide();
                q[k * tw + x] = rq[k].wide();
            }
        }
    }
}

/// タイルの窓の和を、出力の行を 1 つずつ進めながら求める。
#[derive(Default)]
pub(crate) struct RowSums {
    /// 現在の行の和。`s[k * tw + x]` はチャネル k、位置 `xs + x`。
    pub s: Vec<u64>,
    /// 現在の行の二乗和 (並びは `s` と同じ)。
    pub q: Vec<u64>,
    tw: usize,
    xs: usize,
    /// 次に求める出力の行。
    next: usize,
    /// 列の和が表す窓の先頭の行。
    top: usize,
    /// 列の和を `u32` で数えるか。
    narrow: bool,
    n32: Cols<u32>,
    n64: Cols<u64>,
    /// マスクありのときの、画像の行の累積和。
    pre_s: Vec<u64>,
    pre_q: Vec<u64>,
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
        self.s.clear();
        self.s.resize(c * tw, 0);
        self.q.clear();
        self.q.resize(c * tw, 0);
        if prep.masked {
            return;
        }
        self.narrow = prep.sample == SampleType::U8 && prep.w * prep.h <= NARROW_MAX;
        if self.narrow {
            self.n32.init::<S>(img, prep, xs, tw, ys);
        } else {
            self.n64.init::<S>(img, prep, xs, tw, ys);
        }
    }

    /// 出力の行 `y` の和を `s` と `q` に入れる。`y` は [`RowSums::start`] の `ys` から 1 ずつ増やして渡す。
    pub(crate) fn row<S: IntSample>(&mut self, img: &Image, prep: &Prepared, y: usize) {
        debug_assert_eq!(y, self.next, "rows must be visited in order");
        self.next = y + 1;
        if prep.masked {
            self.masked_row::<S>(img, prep, y);
            return;
        }
        while self.top < y {
            if self.narrow {
                self.n32.slide::<S>(img, prep, self.xs, self.top);
            } else {
                self.n64.slide::<S>(img, prep, self.xs, self.top);
            }
            self.top += 1;
        }
        if self.narrow {
            self.n32.horizontal(prep, self.tw, &mut self.s, &mut self.q);
        } else {
            self.n64.horizontal(prep, self.tw, &mut self.s, &mut self.q);
        }
    }

    /// 現在の行の位置 `x` (タイルの左端からの位置) のチャネルごとの和と二乗和。
    #[inline]
    pub(crate) fn at(&self, c: usize, x: usize) -> ([u64; MAX_C], [u64; MAX_C]) {
        let mut s = [0u64; MAX_C];
        let mut q = [0u64; MAX_C];
        for k in 0..c {
            s[k] = self.s[k * self.tw + x];
            q[k] = self.q[k * self.tw + x];
        }
        (s, q)
    }

    fn masked_row<S: IntSample>(&mut self, img: &Image, prep: &Prepared, y: usize) {
        let (w, cpp) = (prep.w, prep.cpp);
        let tw = self.tw;
        let cw = tw + w - 1;
        self.s.fill(0);
        self.q.fill(0);
        // 累積和の行 (先頭は 0)
        self.pre_s.clear();
        self.pre_s.resize(cw + 1, 0);
        self.pre_q.clear();
        self.pre_q.resize(cw + 1, 0);
        for (ty, runs) in prep.runs.iter().enumerate() {
            if runs.is_empty() {
                continue;
            }
            let row = S::row(img, y + ty);
            for (k, &slot) in prep.act.iter().enumerate() {
                let (ps, pq) = (&mut self.pre_s, &mut self.pre_q);
                for i in 0..cw {
                    let v = row[(self.xs + i) * cpp + slot].get();
                    ps[i + 1] = ps[i] + v;
                    pq[i + 1] = pq[i] + v * v;
                }
                let out_s = &mut self.s[k * tw..(k + 1) * tw];
                let out_q = &mut self.q[k * tw..(k + 1) * tw];
                for &(a, b) in runs {
                    for x in 0..tw {
                        out_s[x] += ps[x + b] - ps[x + a];
                        out_q[x] += pq[x + b] - pq[x + a];
                    }
                }
            }
        }
    }
}
