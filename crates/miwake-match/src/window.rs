//! 窓の和 S と二乗和 Q (チャネルごと、マスクの内側) を、タイルの全位置について整数で求める。
//!
//! マスクが無ければ、列ごとの和を下へ滑らせ、それを横に滑らせる。マスクがあれば、
//! テンプレートの行ごとの連続区間について、画像の行の累積和の差を足す。

use miwake_core::Image;

use crate::prep::Prepared;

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

/// タイルの窓の和。`s[k * n + i]` はチャネル k、位置 i (行優先、幅 `tw`) の値。
#[derive(Default)]
pub(crate) struct WindowSums {
    pub tw: usize,
    pub th: usize,
    pub s: Vec<u64>,
    pub q: Vec<u64>,
    col_s: Vec<u64>,
    col_q: Vec<u64>,
}

impl WindowSums {
    /// 位置 `i` (タイルの中の通し番号) のチャネルごとの和と二乗和。
    #[inline]
    pub(crate) fn at(
        &self,
        c: usize,
        i: usize,
    ) -> ([u64; crate::score::MAX_C], [u64; crate::score::MAX_C]) {
        let n = self.tw * self.th;
        let mut s = [0u64; crate::score::MAX_C];
        let mut q = [0u64; crate::score::MAX_C];
        for k in 0..c {
            s[k] = self.s[k * n + i];
            q[k] = self.q[k * n + i];
        }
        (s, q)
    }

    /// 出力の位置 `[xs, xs+tw) × [ys, ys+th)` の窓の和を求める。
    pub(crate) fn compute<S: IntSample>(
        &mut self,
        img: &Image,
        prep: &Prepared,
        xs: usize,
        ys: usize,
        tw: usize,
        th: usize,
    ) {
        let c = prep.c();
        self.tw = tw;
        self.th = th;
        let n = tw * th;
        self.s.clear();
        self.s.resize(c * n, 0);
        self.q.clear();
        self.q.resize(c * n, 0);
        if prep.masked {
            self.masked::<S>(img, prep, xs, ys);
        } else {
            self.unmasked::<S>(img, prep, xs, ys);
        }
    }

    fn unmasked<S: IntSample>(&mut self, img: &Image, prep: &Prepared, xs: usize, ys: usize) {
        let (w, h, cpp) = (prep.w, prep.h, prep.cpp);
        let (tw, th) = (self.tw, self.th);
        let c = prep.c();
        let n = tw * th;
        let cw = tw + w - 1;
        self.col_s.clear();
        self.col_s.resize(c * cw, 0);
        self.col_q.clear();
        self.col_q.resize(c * cw, 0);
        for ty in 0..h {
            let row = S::row(img, ys + ty);
            for (k, &slot) in prep.act.iter().enumerate() {
                let cs = &mut self.col_s[k * cw..(k + 1) * cw];
                let cq = &mut self.col_q[k * cw..(k + 1) * cw];
                for i in 0..cw {
                    let v = row[(xs + i) * cpp + slot].get();
                    cs[i] += v;
                    cq[i] += v * v;
                }
            }
        }
        for yy in 0..th {
            if yy > 0 {
                let add = S::row(img, ys + yy + h - 1);
                let sub = S::row(img, ys + yy - 1);
                for (k, &slot) in prep.act.iter().enumerate() {
                    let cs = &mut self.col_s[k * cw..(k + 1) * cw];
                    let cq = &mut self.col_q[k * cw..(k + 1) * cw];
                    for i in 0..cw {
                        let a = add[(xs + i) * cpp + slot].get();
                        let d = sub[(xs + i) * cpp + slot].get();
                        cs[i] = cs[i] + a - d;
                        cq[i] = cq[i] + a * a - d * d;
                    }
                }
            }
            for k in 0..c {
                let cs = &self.col_s[k * cw..(k + 1) * cw];
                let cq = &self.col_q[k * cw..(k + 1) * cw];
                let base = k * n + yy * tw;
                let mut s: u64 = cs[..w].iter().sum();
                let mut q: u64 = cq[..w].iter().sum();
                self.s[base] = s;
                self.q[base] = q;
                for x in 1..tw {
                    s = s + cs[x + w - 1] - cs[x - 1];
                    q = q + cq[x + w - 1] - cq[x - 1];
                    self.s[base + x] = s;
                    self.q[base + x] = q;
                }
            }
        }
    }

    fn masked<S: IntSample>(&mut self, img: &Image, prep: &Prepared, xs: usize, ys: usize) {
        let (w, h, cpp) = (prep.w, prep.h, prep.cpp);
        let (tw, th) = (self.tw, self.th);
        let n = tw * th;
        let cw = tw + w - 1;
        // 累積和の行 (先頭は 0)
        self.col_s.clear();
        self.col_s.resize(cw + 1, 0);
        self.col_q.clear();
        self.col_q.resize(cw + 1, 0);
        for yy in 0..th {
            for ty in 0..h {
                let runs = &prep.runs[ty];
                if runs.is_empty() {
                    continue;
                }
                let row = S::row(img, ys + yy + ty);
                for (k, &slot) in prep.act.iter().enumerate() {
                    let (ps, pq) = (&mut self.col_s, &mut self.col_q);
                    for i in 0..cw {
                        let v = row[(xs + i) * cpp + slot].get();
                        ps[i + 1] = ps[i] + v;
                        pq[i + 1] = pq[i] + v * v;
                    }
                    let base = k * n + yy * tw;
                    let out_s = &mut self.s[base..base + tw];
                    let out_q = &mut self.q[base..base + tw];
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
}
