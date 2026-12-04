//! ブロックの和による積和 P の上界。枝刈りの判定に使う。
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

use miwake_core::{Image, SampleType};

use crate::prep::Prepared;
use crate::score::MAX_C;
use crate::window::WindowSums;

/// 枝刈りを使えるテンプレートの画素数の上限 (`W` が `f32` で厳密である条件)。
pub(crate) const MAX_PIXELS: usize = 65536;
/// ブロックの一辺の上限 (箱和が `f32` で厳密である条件より十分小さい)。
pub(crate) const MAX_BLOCK: usize = 64;

/// ブロックの分け方と、テンプレート側の前計算。
pub(crate) struct BlockPlan {
    pub mb: usize,
    /// 使うブロックの左上 (テンプレートの座標)。
    blocks: Vec<(usize, usize)>,
    /// テンプレートのブロックの和 (`blocks.len() * c`、チャネルが内側)。
    bt: Vec<f32>,
    n_b: f64,
    /// 残り E の画素数 (0 なら E は無い)。
    n_e: f64,
    /// テンプレートの E の和 (チャネルごと)。
    bte: [f64; MAX_C],
    /// `R_T` の上限。
    rt_hi: f64,
    /// `U` と `V` の丸めの相対誤差の上限。
    err_u: f64,
    err_v: f64,
    /// ブロックの左上の最大の位置。
    span_x: usize,
    span_y: usize,
}

/// 枝刈りの作業領域 (スレッドごと)。
#[derive(Default)]
pub(crate) struct BoundScratch {
    bs: Vec<f32>,
    col: Vec<u32>,
    u: Vec<f32>,
    v: Vec<f32>,
    w: Vec<f32>,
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
        let mut bt = Vec::new();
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
                        bt.push(sum as f32);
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
                let v = bt[b * c + k] as u64;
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

        // 1 レーンに K 項を足すときの丸めの誤差 (Higham の γ_K)。
        // U_真 ≤ U_計算 / (1 − γ)、V_真 ≥ V_計算 · (1 − γ)
        let k_terms = (kb * c) as f64;
        let unit = 2f64.powi(-24);
        let gamma = k_terms * unit / (1.0 - k_terms * unit);
        let safety = 1.0 + 2f64.powi(-20);
        let err_u = gamma / (1.0 - gamma) * safety;
        let err_v = gamma * safety;

        let span_x = blocks.iter().map(|b| b.0).max().unwrap_or(0);
        let span_y = blocks.iter().map(|b| b.1).max().unwrap_or(0);
        BlockPlan {
            mb,
            blocks,
            bt,
            n_b: nb as f64,
            n_e: n_e as f64,
            bte,
            rt_hi,
            err_u,
            err_v,
            span_x,
            span_y,
        }
    }

    /// タイル (出力の位置 `[xs, xs+tw) × [ys, ys+th)`) の全位置の `P` の上界を `out` に書く。
    /// `sums` は同じタイルの窓の和。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn tile_p_hi(
        &self,
        img: &Image,
        prep: &Prepared,
        sums: &WindowSums,
        xs: usize,
        ys: usize,
        tw: usize,
        th: usize,
        scr: &mut BoundScratch,
        out: &mut Vec<u64>,
    ) {
        let c = prep.c();
        let kb = self.blocks.len();
        let (bw, bh) = (tw + self.span_x, th + self.span_y);
        let plane = bw * bh;
        let tb = std::time::Instant::now();
        if kb > 0 {
            scr.bs.clear();
            scr.bs.resize(c * plane, 0.0);
            for (k, &slot) in prep.act.iter().enumerate() {
                box_sums(
                    img,
                    slot,
                    prep.cpp,
                    self.mb,
                    xs,
                    ys,
                    bw,
                    bh,
                    &mut scr.bs[k * plane..(k + 1) * plane],
                    &mut scr.col,
                );
            }
        }
        crate::engine::PROF[3].fetch_add(tb.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        out.clear();
        out.resize(tw * th, 0);
        scr.u.resize(tw, 0.0);
        scr.v.resize(tw, 0.0);
        scr.w.resize(c * tw, 0.0);
        let has_e = self.n_e > 0.0;
        let qt = prep.ts.q_total;
        let up = 1.0 + 2f64.powi(-45);
        let margin = 2f64.powi(-48);
        for yy in 0..th {
            let u = &mut scr.u[..tw];
            let v = &mut scr.v[..tw];
            let wk = &mut scr.w[..c * tw];
            u.fill(0.0);
            v.fill(0.0);
            wk.fill(0.0);
            for (bi, &(bx, by)) in self.blocks.iter().enumerate() {
                for k in 0..c {
                    let t = self.bt[bi * c + k];
                    let base = k * plane + (yy + by) * bw + bx;
                    let row = &scr.bs[base..base + tw];
                    if has_e {
                        let wrow = &mut wk[k * tw..(k + 1) * tw];
                        for (((uu, vv), ww), &b) in
                            u.iter_mut().zip(v.iter_mut()).zip(wrow.iter_mut()).zip(row)
                        {
                            *uu += b * t;
                            *vv += b * b;
                            *ww += b;
                        }
                    } else {
                        for ((uu, vv), &b) in u.iter_mut().zip(v.iter_mut()).zip(row) {
                            *uu += b * t;
                            *vv += b * b;
                        }
                    }
                }
            }
            for x in 0..tw {
                let i = yy * tw + x;
                let (s, q) = sums.at(c, i);
                let qsum: u64 = q[..c].iter().sum();
                let qf = qsum as f64;
                let u_hi = u[x] as f64 * (1.0 + self.err_u);
                let v_lo = v[x] as f64 * (1.0 - self.err_v);
                let mut t = u_hi / self.n_b;
                let mut ri2 = qf - v_lo / self.n_b;
                if has_e {
                    for k in 0..c {
                        let be = s[k] as f64 - wk[k * tw + x] as f64;
                        t += be * self.bte[k] / self.n_e;
                        ri2 -= be * be / self.n_e;
                    }
                }
                let ri2_hi = (ri2 + qf * margin).max(0.0);
                let p_hi = (t + ri2_hi.sqrt() * self.rt_hi) * up;
                // P ≤ (Q_I + Q_T)/2 も成り立つ。ssd の計算で負にならないように抑える
                let cap = (qsum + qt) / 2;
                out[i] = if p_hi < cap as f64 { p_hi as u64 } else { cap };
            }
        }
    }
}

/// `mb × mb` の箱和の画像。`out[y * bw + x]` は画像の `(x0 + x, y0 + y)` から始まる箱の和。
#[allow(clippy::too_many_arguments)]
fn box_sums(
    img: &Image,
    slot: usize,
    cpp: usize,
    mb: usize,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    out: &mut [f32],
    col: &mut Vec<u32>,
) {
    let cw = bw + mb - 1;
    col.clear();
    col.resize(cw, 0);
    for j in 0..mb {
        let row = img.row((y0 + j) as u32);
        for (i, cv) in col.iter_mut().enumerate() {
            *cv += row[(x0 + i) * cpp + slot] as u32;
        }
    }
    for y in 0..bh {
        if y > 0 {
            let add = img.row((y0 + y + mb - 1) as u32);
            let sub = img.row((y0 + y - 1) as u32);
            for (i, cv) in col.iter_mut().enumerate() {
                *cv = *cv + add[(x0 + i) * cpp + slot] as u32 - sub[(x0 + i) * cpp + slot] as u32;
            }
        }
        let o = &mut out[y * bw..(y + 1) * bw];
        let mut s: u32 = col[..mb].iter().sum();
        o[0] = s as f32;
        for x in 1..bw {
            s = s + col[x + mb - 1] - col[x - 1];
            o[x] = s as f32;
        }
    }
}
