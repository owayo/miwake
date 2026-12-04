//! ブロックの和による積和 P の上界と、それを使った枝刈りの判定。
//!
//! テンプレートの (マスクの内側の) 画素を、`mb × mb` のブロック (マスクに完全に含まれるもの) と、
//! 残り E に分ける。各グループの平均への射影と、そこからのずれに分けると、2 つは直交するので
//!
//! ```text
//! P ≤ Σ_g B_I(g)·B_T(g)/n_g + R_I·R_T        (ずれの内積に Cauchy–Schwarz)
//! R_I² = Q_I − Σ_g B_I(g)²/n_g                (Q_I は窓の二乗和)
//! ```
//!
//! が成り立つ。チャネルは別のグループとして扱う。E の和は `S_I − Σ_b B_I(b)` で求まる。
//!
//! ブロックの和 B は整数で、`f32` で厳密に表せる (`u8` で `255·mb² < 2^24`)。
//! 積和 `U = Σ B·B_T` と `V = Σ B²` は `f32` で累積するので、丸めの誤差を外向きに足す
//! (非負の項の和なので、誤差は計算値の相対で抑えられる)。`W = Σ B` は部分和が 2^24 未満なので厳密。
//! 最後に `f64` で上界を組み立て、余裕を掛けてから切り捨てて整数の `P_hi` にする。
//!
//! タイルの出力の行は上から 1 つずつ進める。画像の箱和の行をリングに持ち、行が 1 つ進むたびに
//! 1 行だけ足す。U・V・W は位置 [`LANES`] 個ずつをレジスタに置き、全ブロックを足してから書き出す。
//!
//! 上界のキーは [`crate::score::corr_score`] と同じ演算を `f64` の配列に並べて求める。
//! 枝刈りを使う範囲 (`u8`、窓の画素が [`MAX_PIXELS`] 以下) では途中の整数がすべて 2^53 未満なので、
//! `f64` の加減乗算は厳密で、平方根と割り算も同じ順で行う。だから結果のビット列は `corr_score` と一致し、
//! 「積和について単調」という性質がそのまま使える (試験で確かめる)。

use miwake_core::{Image, SampleType};

use crate::metric::Metric;
use crate::prep::Prepared;
use crate::score::{MAX_C, TStats};
use crate::window::RowSums;

/// 枝刈りを使えるテンプレートの画素数の上限 (`W` が `f32` で厳密である条件)。
pub(crate) const MAX_PIXELS: usize = 65536;
/// ブロックの一辺の上限 (箱和が `f32` で厳密である条件より十分小さい)。
pub(crate) const MAX_BLOCK: usize = 64;
/// tap のカーネルが一度に受け持つ位置の数。行の長さはこの倍数に切り上げて計算する。
pub(crate) const LANES: usize = 32;

/// `R_I²` の計算の打ち消しに備えて足す余裕 (`Q_I` に対する比)。
const MARGIN: f64 = 1.0 / (1u64 << 48) as f64;
/// 上界の組み立ての丸めに備えて掛ける余裕。
const UP: f64 = 1.0 + 1.0 / (1u64 << 45) as f64;

/// ブロックの分け方と、テンプレート側の前計算。
pub(crate) struct BlockPlan {
    pub mb: usize,
    /// 使うブロックの左上 (テンプレートの座標)。
    blocks: Vec<(usize, usize)>,
    /// テンプレートのブロックの和。チャネルが外側 (`bt[k * kb + b]`)。
    bt: Vec<f32>,
    inv_nb: f64,
    /// 残り E があるか。
    has_e: bool,
    inv_ne: f64,
    /// テンプレートの E の和を E の画素数で割ったもの (チャネルごと)。
    bte_ne: [f64; MAX_C],
    /// `R_T` の上限。
    rt_hi: f64,
    /// 計算した `U` と `V` に掛けて、真の値の上限と下限にする係数。
    u_scale: f64,
    v_scale: f64,
    /// ブロックの左上の最大の位置。
    span_x: usize,
    span_y: usize,
}

/// tap のカーネルへの入力。
pub(crate) struct Taps<'a> {
    /// 箱和の行のリング。
    pub ring: &'a [f32],
    /// tap ごとの読み出しの開始位置 (`ring` の添字)。チャネルが外側 (`k * kb + b`)。
    pub src: &'a [usize],
    /// tap ごとのテンプレートの値 (`src` と同じ並び)。
    pub bt: &'a [f32],
    /// 1 チャネルあたりの tap の数 (ブロックの数)。
    pub kb: usize,
    pub c: usize,
    /// 計算する位置の数 ([`LANES`] の倍数)。
    pub np: usize,
}

/// `U = Σ B·B_T` と `V = Σ B²` を `u[..np]`・`v[..np]` に、`w` があればチャネルごとの
/// `W = Σ B` を `w[k * np + x]` に書く。
pub(crate) type TapFn = fn(&Taps, &mut [f32], &mut [f32], Option<&mut [f32]>);

/// 行の上界とキーの計算への入力。
pub(crate) struct RowIn<'a> {
    pub plan: &'a BlockPlan,
    pub ts: &'a TStats,
    pub metric: Metric,
    pub c: usize,
    pub tw: usize,
    pub np: usize,
    pub u: &'a [f32],
    pub v: &'a [f32],
    pub w: Option<&'a [f32]>,
    pub s: &'a [u64],
    pub q: &'a [u64],
}

/// 行の作業領域と出力。
#[derive(Default)]
pub(crate) struct RowWork {
    /// 各位置の `P` の上界 (整数の値)。
    pub p_hi: Vec<f64>,
    /// 各位置の上界のキー。
    pub key: Vec<f64>,
    qs: Vec<f64>,
    et: Vec<f64>,
    ee: Vec<f64>,
    a: Vec<f64>,
    di: Vec<f64>,
}

/// 行の上界とキーを `RowWork` の `p_hi`・`key` に書く。
pub(crate) type KeysFn = fn(&RowIn, &mut RowWork);

/// 枝刈りの作業領域 (スレッドごと)。
#[derive(Default)]
pub(crate) struct BoundScratch {
    /// 箱和の列の和 (要素ごと、画素のチャネルを並べたまま)。
    col: Vec<u32>,
    /// 箱和の行のリング。画像の行 r のチャネル k は `((r % rows) * c + k) * pitch` から。
    ring: Vec<f32>,
    src: Vec<usize>,
    u: Vec<f32>,
    v: Vec<f32>,
    w: Vec<f32>,
    pub work: RowWork,
    xs: usize,
    ys: usize,
    tw: usize,
    np: usize,
    pitch: usize,
    rows: usize,
    /// `col` が表す箱の先頭の行。
    top: usize,
    /// 次に求める出力の行。
    next: usize,
}

impl BlockPlan {
    /// この準備で枝刈りが使えるかどうか。
    pub(crate) fn supported(prep: &Prepared) -> bool {
        prep.sample == SampleType::U8 && prep.w * prep.h <= MAX_PIXELS
    }

    /// 既定のブロックの一辺。ブロックの数が 16〜64 程度になる 2 のべき乗。
    pub(crate) fn default_block(prep: &Prepared) -> usize {
        let side = ((prep.w * prep.h) as f64).sqrt() / 4.0;
        let mut mb = 2usize;
        while mb * 2 <= 32 && (mb * 2) as f64 <= side {
            mb *= 2;
        }
        let lim = prep.w.min(prep.h).max(1);
        while mb > lim {
            mb /= 2;
        }
        mb.max(1)
    }

    pub(crate) fn new(prep: &Prepared, mb: usize) -> BlockPlan {
        assert!((1..=MAX_BLOCK).contains(&mb), "block size out of range");
        assert!(Self::supported(prep));
        let (w, h, cpp) = (prep.w, prep.h, prep.cpp);
        let c = prep.c();
        let mut blocks = Vec::new();
        // ブロックの和 (ブロックが外側、チャネルが内側)。最後にチャネルが外側の並びへ直す
        let mut bt_bc = Vec::new();
        let mut by = 0;
        while by + mb <= h {
            let mut bx = 0;
            while bx + mb <= w {
                let full = (by..by + mb).all(|y| {
                    prep.mask[y * w + bx..y * w + bx + mb]
                        .iter()
                        .all(|&v| v != 0)
                });
                if full {
                    blocks.push((bx, by));
                    for &slot in &prep.act {
                        let mut sum = 0u64;
                        for y in by..by + mb {
                            for x in bx..bx + mb {
                                sum += prep.t8[(y * w + x) * cpp + slot] as u64;
                            }
                        }
                        bt_bc.push(sum);
                    }
                }
                bx += mb;
            }
            by += mb;
        }
        let kb = blocks.len();
        let nb = (mb * mb) as u64;
        let n_e = prep.m() - kb as u64 * nb;

        // テンプレートの E の和と、R_T² = Q_T − V_T/n_b − Σ_c B_T(E)²/n_E (整数で厳密に)
        let mut wt = [0u64; MAX_C];
        let mut vt = 0u128;
        for b in 0..kb {
            for k in 0..c {
                let v = bt_bc[b * c + k];
                wt[k] += v;
                vt += (v as u128) * (v as u128);
            }
        }
        let mut bte = [0f64; MAX_C];
        let mut se2 = 0i128;
        for k in 0..c {
            let e = prep.ts.s[k] - wt[k];
            bte[k] = e as f64;
            se2 += (e as i128) * (e as i128);
        }
        let qt = prep.ts.q_total as i128;
        let (g, den) = if n_e > 0 {
            let (nb, ne) = (nb as i128, n_e as i128);
            (nb * ne * qt - ne * vt as i128 - nb * se2, nb * ne)
        } else {
            (nb as i128 * qt - vt as i128, nb as i128)
        };
        let rt_hi = (g.max(0) as f64 / den as f64).sqrt() * (1.0 + 2f64.powi(-50));

        // 1 レーンに K 項を足すときの丸めの誤差 (Higham の γ_K)。FMA でも分けた乗算と加算でも成り立つ。
        // U_真 ≤ U_計算 / (1 − γ)、V_真 ≥ V_計算 / (1 + γ)
        let k_terms = (kb * c) as f64;
        let unit = 2f64.powi(-24);
        let gamma = k_terms * unit / (1.0 - k_terms * unit);
        let safety = 1.0 + 2f64.powi(-20);
        let err_u = gamma / (1.0 - gamma) * safety;
        let err_v = gamma * safety;

        let mut bt = vec![0f32; kb * c];
        for b in 0..kb {
            for k in 0..c {
                bt[k * kb + b] = bt_bc[b * c + k] as f32;
            }
        }
        let inv_ne = if n_e > 0 { 1.0 / n_e as f64 } else { 0.0 };
        let mut bte_ne = [0f64; MAX_C];
        for k in 0..c {
            bte_ne[k] = bte[k] * inv_ne;
        }
        let span_x = blocks.iter().map(|b| b.0).max().unwrap_or(0);
        let span_y = blocks.iter().map(|b| b.1).max().unwrap_or(0);
        BlockPlan {
            mb,
            blocks,
            bt,
            inv_nb: 1.0 / nb as f64,
            has_e: n_e > 0,
            inv_ne,
            bte_ne,
            rt_hi,
            u_scale: 1.0 + err_u,
            v_scale: 1.0 - err_v,
            span_x,
            span_y,
        }
    }

    /// タイルの列 `[xs, xs+tw)`、出力の行 `ys` から始める。
    pub(crate) fn start(
        &self,
        img: &Image,
        prep: &Prepared,
        scr: &mut BoundScratch,
        xs: usize,
        ys: usize,
        tw: usize,
    ) {
        let c = prep.c();
        let np = tw.div_ceil(LANES) * LANES;
        scr.xs = xs;
        scr.ys = ys;
        scr.tw = tw;
        scr.np = np;
        // カーネルは各 tap の位置から np 個を読む。足りない分は 0 のまま
        scr.pitch = self.span_x + np;
        scr.rows = self.span_y + 1;
        scr.next = ys;
        scr.ring.clear();
        scr.ring.resize(scr.rows * c * scr.pitch, 0.0);
        if self.blocks.is_empty() {
            return;
        }
        let bw = tw + self.span_x;
        let n = (bw + self.mb - 1) * prep.cpp;
        let x0 = xs * prep.cpp;
        scr.col.clear();
        scr.col.resize(n, 0);
        for r in ys..ys + self.mb {
            let row = &img.row(r as u32)[x0..x0 + n];
            for (cv, &p) in scr.col.iter_mut().zip(row) {
                *cv += p as u32;
            }
        }
        scr.top = ys;
        self.box_row(prep, scr, ys);
        for r in ys + 1..=ys + self.span_y {
            self.slide_col(img, prep, scr);
            self.box_row(prep, scr, r);
        }
    }

    /// 箱の列の和を 1 行下へ進める。
    fn slide_col(&self, img: &Image, prep: &Prepared, scr: &mut BoundScratch) {
        let n = scr.col.len();
        let x0 = scr.xs * prep.cpp;
        let add = &img.row((scr.top + self.mb) as u32)[x0..x0 + n];
        let sub = &img.row(scr.top as u32)[x0..x0 + n];
        for ((cv, &a), &d) in scr.col.iter_mut().zip(add).zip(sub) {
            *cv = *cv + a as u32 - d as u32;
        }
        scr.top += 1;
    }

    /// 箱の列の和 (先頭の行 `r`) から、箱和の行をリングに書く。
    fn box_row(&self, prep: &Prepared, scr: &mut BoundScratch, r: usize) {
        debug_assert_eq!(scr.top, r);
        let (mb, cpp) = (self.mb, prep.cpp);
        let bw = scr.tw + self.span_x;
        let c = prep.c();
        let slot_row = (r % scr.rows) * c;
        for (k, &slot) in prep.act.iter().enumerate() {
            let base = (slot_row + k) * scr.pitch;
            let dst = &mut scr.ring[base..base + bw];
            let col = &scr.col;
            let mut s: u32 = (0..mb).map(|i| col[i * cpp + slot]).sum();
            dst[0] = s as f32;
            for (x, d) in dst.iter_mut().enumerate().skip(1) {
                s = s + col[(x + mb - 1) * cpp + slot] - col[(x - 1) * cpp + slot];
                *d = s as f32;
            }
        }
    }

    /// 出力の行 `y` の各位置の上界とキーを `scr.work` に書く。`y` は [`BlockPlan::start`] の `ys` から
    /// 1 ずつ増やして渡す。`sums` は同じ行の窓の和。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn row(
        &self,
        img: &Image,
        prep: &Prepared,
        metric: Metric,
        scr: &mut BoundScratch,
        y: usize,
        sums: &RowSums,
        taps: TapFn,
        keys: KeysFn,
    ) {
        debug_assert_eq!(y, scr.next, "rows must be visited in order");
        scr.next = y + 1;
        let c = prep.c();
        let kb = self.blocks.len();
        let np = scr.np;
        if kb > 0 && y > scr.ys {
            // リングに行 y + span_y を足す (行 y − 1 の分を上書きする)
            self.slide_col(img, prep, scr);
            self.box_row(prep, scr, y + self.span_y);
        }
        scr.u.clear();
        scr.u.resize(np, 0.0);
        scr.v.clear();
        scr.v.resize(np, 0.0);
        scr.w.clear();
        scr.w.resize(c * np, 0.0);
        if kb > 0 {
            scr.src.clear();
            for k in 0..c {
                for &(bx, by) in &self.blocks {
                    scr.src
                        .push((((y + by) % scr.rows) * c + k) * scr.pitch + bx);
                }
            }
            let t = Taps {
                ring: &scr.ring,
                src: &scr.src,
                bt: &self.bt,
                kb,
                c,
                np,
            };
            let w = if self.has_e {
                Some(&mut scr.w[..])
            } else {
                None
            };
            taps(&t, &mut scr.u, &mut scr.v, w);
        }
        let inp = RowIn {
            plan: self,
            ts: &prep.ts,
            metric,
            c,
            tw: scr.tw,
            np,
            u: &scr.u,
            v: &scr.v,
            w: if self.has_e { Some(&scr.w) } else { None },
            s: &sums.s,
            q: &sums.q,
        };
        keys(&inp, &mut scr.work);
    }
}

/// tap のカーネル (どの CPU でも動く版)。
pub(crate) fn taps_scalar(t: &Taps, u: &mut [f32], v: &mut [f32], w: Option<&mut [f32]>) {
    let ntap = t.kb * t.c;
    let np = t.np;
    match w {
        None => {
            for x0 in (0..np).step_by(LANES) {
                let mut uu = [0f32; LANES];
                let mut vv = [0f32; LANES];
                for j in 0..ntap {
                    let b = t.bt[j];
                    let row: &[f32; LANES] = t.ring[t.src[j] + x0..][..LANES].try_into().unwrap();
                    for l in 0..LANES {
                        uu[l] += row[l] * b;
                        vv[l] += row[l] * row[l];
                    }
                }
                u[x0..x0 + LANES].copy_from_slice(&uu);
                v[x0..x0 + LANES].copy_from_slice(&vv);
            }
        }
        Some(w) => {
            for x0 in (0..np).step_by(LANES) {
                let mut uu = [0f32; LANES];
                let mut vv = [0f32; LANES];
                for k in 0..t.c {
                    let mut ww = [0f32; LANES];
                    for j in k * t.kb..(k + 1) * t.kb {
                        let b = t.bt[j];
                        let row: &[f32; LANES] =
                            t.ring[t.src[j] + x0..][..LANES].try_into().unwrap();
                        for l in 0..LANES {
                            uu[l] += row[l] * b;
                            vv[l] += row[l] * row[l];
                            ww[l] += row[l];
                        }
                    }
                    w[k * np + x0..k * np + x0 + LANES].copy_from_slice(&ww);
                }
                u[x0..x0 + LANES].copy_from_slice(&uu);
                v[x0..x0 + LANES].copy_from_slice(&vv);
            }
        }
    }
}

/// 行の上界とキー (どの CPU でも動く版)。
pub(crate) fn keys_scalar(inp: &RowIn, wk: &mut RowWork) {
    keys_body(inp, wk)
}

/// 行の上界とキーの本体。演算の順は [`crate::score::corr_score`] に合わせる。
/// 乗算と加算を融合させない (Rust は浮動小数の演算を勝手に融合しない) ので、CPU の機能を変えても同じ値になる。
#[inline(always)]
fn keys_body(inp: &RowIn, wk: &mut RowWork) {
    let (tw, np, c) = (inp.tw, inp.np, inp.c);
    let p = inp.plan;
    let ts = inp.ts;
    for v in [
        &mut wk.qs,
        &mut wk.et,
        &mut wk.ee,
        &mut wk.p_hi,
        &mut wk.key,
    ] {
        v.clear();
        v.resize(tw, 0.0);
    }
    let qs = &mut wk.qs[..tw];
    // Q_I (全チャネル、厳密)
    for (k, qk) in inp.q.chunks_exact(tw).take(c).enumerate() {
        if k == 0 {
            for (d, &q) in qs.iter_mut().zip(qk) {
                *d = q as f64;
            }
        } else {
            for (d, &q) in qs.iter_mut().zip(qk) {
                *d += q as f64;
            }
        }
    }
    // E の項
    if let Some(w) = inp.w {
        let (et, ee) = (&mut wk.et[..tw], &mut wk.ee[..tw]);
        for k in 0..c {
            let sk = &inp.s[k * tw..(k + 1) * tw];
            let wkk = &w[k * np..k * np + tw];
            let f = p.bte_ne[k];
            for x in 0..tw {
                let be = sk[x] as f64 - wkk[x] as f64;
                et[x] += be * f;
                ee[x] += be * be * p.inv_ne;
            }
        }
    }
    // P の上界 (整数に切り捨て、(Q_I + Q_T)/2 で抑える)
    let qt = ts.q_total as f64;
    {
        let (u, v) = (&inp.u[..tw], &inp.v[..tw]);
        let (et, ee) = (&wk.et[..tw], &wk.ee[..tw]);
        let ph = &mut wk.p_hi[..tw];
        for x in 0..tw {
            let t = u[x] as f64 * p.u_scale * p.inv_nb + et[x];
            let ri2 = qs[x] - v[x] as f64 * p.v_scale * p.inv_nb - ee[x];
            let ri2_hi = (ri2 + qs[x] * MARGIN).max(0.0);
            let hi = ((t + ri2_hi.sqrt() * p.rt_hi) * UP).floor();
            let cap = ((qs[x] + qt) * 0.5).floor();
            ph[x] = hi.min(cap);
        }
    }
    // キー
    let ph = &wk.p_hi[..tw];
    let key = &mut wk.key[..tw];
    match inp.metric {
        Metric::Zncc | Metric::Ccoeff => {
            let mf = ts.m as f64;
            for v in [&mut wk.a, &mut wk.di] {
                v.clear();
                v.resize(tw, 0.0);
            }
            let (a, di) = (&mut wk.a[..tw], &mut wk.di[..tw]);
            for x in 0..tw {
                a[x] = mf * ph[x];
            }
            for k in 0..c {
                let sk = &inp.s[k * tw..(k + 1) * tw];
                let qk = &inp.q[k * tw..(k + 1) * tw];
                let tk = ts.s[k] as f64;
                for x in 0..tw {
                    let s = sk[x] as f64;
                    a[x] -= s * tk;
                    di[x] += mf * qk[x] as f64 - s * s;
                }
            }
            if inp.metric == Metric::Ccoeff {
                for x in 0..tw {
                    key[x] = a[x] / mf;
                }
            } else if ts.dt <= 0 {
                key.fill(0.0);
            } else {
                let dt = ts.dt as f64;
                for x in 0..tw {
                    let z = (a[x] / (di[x] * dt).sqrt()).clamp(-1.0, 1.0);
                    key[x] = if di[x] > 0.0 { z } else { 0.0 };
                }
            }
        }
        Metric::Ncc => {
            for x in 0..tw {
                let den = (qs[x] * qt).sqrt();
                let r = (ph[x] / den).clamp(0.0, 1.0);
                key[x] = if den == 0.0 { 0.0 } else { r };
            }
        }
        Metric::Ssd => {
            for x in 0..tw {
                key[x] = -((qs[x] + qt) - 2.0 * ph[x]);
            }
        }
        Metric::SsdNormed => {
            for x in 0..tw {
                let ssd = (qs[x] + qt) - 2.0 * ph[x];
                let den = (qs[x] * qt).sqrt();
                let r = ssd / den;
                key[x] = -(if den == 0.0 { 1.0 } else { r });
            }
        }
        Metric::Ccorr => key.copy_from_slice(ph),
        Metric::Sad | Metric::SadNormed | Metric::Exact => {
            unreachable!("not a correlation metric")
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86 {
    use std::arch::x86_64::*;

    use super::{LANES, RowIn, RowWork, Taps};

    // 以下の安全な入口は、`Kernels::select` が AVX2 と FMA を確かめたときだけ選ばれる。

    pub(crate) fn taps(t: &Taps, u: &mut [f32], v: &mut [f32], w: Option<&mut [f32]>) {
        // SAFETY: select() が AVX2 と FMA の存在を確かめてから選ぶ。
        unsafe { taps_avx2(t, u, v, w) }
    }

    pub(crate) fn keys(inp: &RowIn, wk: &mut RowWork) {
        // SAFETY: 同上。
        unsafe { keys_avx2(inp, wk) }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn keys_avx2(inp: &RowIn, wk: &mut RowWork) {
        super::keys_body(inp, wk)
    }

    /// 位置 32 個 (8 レーン × 4) の U・V (と W) をレジスタに置いて、全 tap を足す。
    #[target_feature(enable = "avx2,fma")]
    unsafe fn taps_avx2(t: &Taps, u: &mut [f32], v: &mut [f32], w: Option<&mut [f32]>) {
        let np = t.np;
        let ntap = t.kb * t.c;
        assert!(np.is_multiple_of(LANES) && u.len() >= np && v.len() >= np);
        let (src, bt) = (&t.src[..ntap], &t.bt[..ntap]);
        // 読み出しの範囲を先に確かめる (各 tap の位置から np 個)
        let max_src = src.iter().copied().max().unwrap_or(0);
        assert!(max_src + np <= t.ring.len());
        let ring = t.ring.as_ptr();
        match w {
            None => {
                for x0 in (0..np).step_by(LANES) {
                    let (mut u0, mut u1, mut u2, mut u3) = (
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                    );
                    let (mut v0, mut v1, mut v2, mut v3) = (u0, u1, u2, u3);
                    for (&s, &tb) in src.iter().zip(bt) {
                        let b = _mm256_set1_ps(tb);
                        // SAFETY: s + x0 + 32 ≤ max_src + np ≤ ring.len() を上で確かめた。
                        let p = unsafe { ring.add(s + x0) };
                        let (r0, r1, r2, r3) = unsafe {
                            (
                                _mm256_loadu_ps(p),
                                _mm256_loadu_ps(p.add(8)),
                                _mm256_loadu_ps(p.add(16)),
                                _mm256_loadu_ps(p.add(24)),
                            )
                        };
                        u0 = _mm256_fmadd_ps(r0, b, u0);
                        u1 = _mm256_fmadd_ps(r1, b, u1);
                        u2 = _mm256_fmadd_ps(r2, b, u2);
                        u3 = _mm256_fmadd_ps(r3, b, u3);
                        v0 = _mm256_fmadd_ps(r0, r0, v0);
                        v1 = _mm256_fmadd_ps(r1, r1, v1);
                        v2 = _mm256_fmadd_ps(r2, r2, v2);
                        v3 = _mm256_fmadd_ps(r3, r3, v3);
                    }
                    store4(&mut u[x0..x0 + LANES], u0, u1, u2, u3);
                    store4(&mut v[x0..x0 + LANES], v0, v1, v2, v3);
                }
            }
            Some(w) => {
                assert!(w.len() >= t.c * np);
                for x0 in (0..np).step_by(LANES) {
                    let (mut u0, mut u1, mut u2, mut u3) = (
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                        _mm256_setzero_ps(),
                    );
                    let (mut v0, mut v1, mut v2, mut v3) = (u0, u1, u2, u3);
                    for k in 0..t.c {
                        let (mut w0, mut w1, mut w2, mut w3) = (
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                            _mm256_setzero_ps(),
                        );
                        let ks = k * t.kb..(k + 1) * t.kb;
                        for (&s, &tb) in src[ks.clone()].iter().zip(&bt[ks]) {
                            let b = _mm256_set1_ps(tb);
                            // SAFETY: 同上。
                            let p = unsafe { ring.add(s + x0) };
                            let (r0, r1, r2, r3) = unsafe {
                                (
                                    _mm256_loadu_ps(p),
                                    _mm256_loadu_ps(p.add(8)),
                                    _mm256_loadu_ps(p.add(16)),
                                    _mm256_loadu_ps(p.add(24)),
                                )
                            };
                            u0 = _mm256_fmadd_ps(r0, b, u0);
                            u1 = _mm256_fmadd_ps(r1, b, u1);
                            u2 = _mm256_fmadd_ps(r2, b, u2);
                            u3 = _mm256_fmadd_ps(r3, b, u3);
                            v0 = _mm256_fmadd_ps(r0, r0, v0);
                            v1 = _mm256_fmadd_ps(r1, r1, v1);
                            v2 = _mm256_fmadd_ps(r2, r2, v2);
                            v3 = _mm256_fmadd_ps(r3, r3, v3);
                            w0 = _mm256_add_ps(w0, r0);
                            w1 = _mm256_add_ps(w1, r1);
                            w2 = _mm256_add_ps(w2, r2);
                            w3 = _mm256_add_ps(w3, r3);
                        }
                        store4(&mut w[k * np + x0..k * np + x0 + LANES], w0, w1, w2, w3);
                    }
                    store4(&mut u[x0..x0 + LANES], u0, u1, u2, u3);
                    store4(&mut v[x0..x0 + LANES], v0, v1, v2, v3);
                }
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn store4(dst: &mut [f32], a: __m256, b: __m256, c: __m256, d: __m256) {
        assert!(dst.len() >= LANES);
        let p = dst.as_mut_ptr();
        // SAFETY: dst は 32 要素以上ある。
        unsafe {
            _mm256_storeu_ps(p, a);
            _mm256_storeu_ps(p.add(8), b);
            _mm256_storeu_ps(p.add(16), c);
            _mm256_storeu_ps(p.add(24), d);
        }
    }
}
