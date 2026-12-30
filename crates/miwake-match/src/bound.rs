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
//! 積和 `U = Σ B·B_T` は `f32` で累積するので、丸めの誤差を外向きに足す
//! (非負の項の和なので、誤差は計算値の相対で抑えられる)。
//! 最後に `f64` で上界を組み立て、余裕を掛けてから切り捨てて整数の `P_hi` にする。
//!
//! タイルの出力の行は上から 1 つずつ進める。画像の箱和の行をリングに持ち、行が 1 つ進むたびに
//! 1 行だけ足す。U は位置 [`LANES`] 個ずつをレジスタに置き、全ブロックを足してから書き出す。
//!
//! `V = Σ B²` とチャネルごとの `W = Σ B` はテンプレートに依らない。ブロックが `nbx × nby` の格子を
//! 埋めるとき (マスクが無いとき) は、箱和の行ごとに `mb` 飛びの横の和を作っておき、出力の行ごとに
//! `mb` 飛びの縦の和を取って求める。値は 2^53 未満の整数なので `f64` で厳密になる。格子を埋めない
//! ときは U と同じく全ブロックを足し、V は `f32` で累積して丸めの誤差を外向きに引き、W は部分和が
//! 2^24 未満なので厳密になる。
//!
//! 上界のキーは [`crate::score::corr_score`] と同じ演算を `f64` の配列に並べて求める。
//! 枝刈りを使う範囲 ([`BlockPlan::supported`]) では、途中の整数の絶対値がどれも c·m²·255² 以下
//! (m は窓の画素、c は照合するチャネルの数) で 2^53 に届かないので、`f64` の加減乗算は厳密で、平方根と
//! 割り算も同じ順で行う。だから結果のビット列は `corr_score` と一致し、「積和について単調」という
//! 性質がそのまま使える (試験で確かめる)。窓の和は、二乗和が `u32` に収まれば `u32` (狭い経路)、
//! 収まらなければ `u64` で数えたものを受け取る ([`crate::window::SumsRow`])。

use miwake_core::{Image, SampleType};

use crate::kernels::Kernels;
use crate::metric::Metric;
use crate::prep::Prepared;
use crate::score::{MAX_C, TStats};
use crate::window::{RowSums, SumElem, SumsRow, dispatch_layout};

/// マスクのあるテンプレートで枝刈りを使える画素数の上限 (`W` が `f32` で厳密である条件)。マスクが無ければ
/// ブロックが格子を埋め、`W` は `f64` で求めるので、この条件は要らない。
const MAX_MASKED_PIXELS: usize = 65536;
/// ブロックの一辺の上限 (箱和が `f32` で厳密である条件より十分小さい)。
pub(crate) const MAX_BLOCK: usize = 64;
/// tap のカーネルが一度に受け持つ位置の数。行の長さはこの倍数に切り上げて計算する。
const LANES: usize = 32;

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
    /// 計算した `U` と `V` に掛けて、真の値の上限と下限にする係数。V を厳密に求めるときは 1。
    u_scale: f64,
    v_scale: f64,
    /// ブロックの左上の最大の位置。
    span_x: usize,
    span_y: usize,
    /// ブロックが `(nbx, nby)` の格子を埋めるか。埋めるなら V と W を飛びの和で厳密に求める。
    grid: Option<(usize, usize)>,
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

/// `U = Σ B·B_T` を `u[..np]` に書く。`v` があれば `V = Σ B²` を `v[..np]` に、`w` があれば
/// チャネルごとの `W = Σ B` を `w[k * np + x]` に書く (`w` は `v` があるときだけ渡す)。
pub(crate) type TapFn = fn(&Taps, &mut [f32], Option<&mut [f32]>, Option<&mut [f32]>);

/// 行の上界とキーの計算への入力。
pub(crate) struct RowIn<'a> {
    pub plan: &'a BlockPlan,
    pub ts: &'a TStats,
    pub metric: Metric,
    pub c: usize,
    pub tw: usize,
    pub u: &'a [f32],
    /// `V` (`v_scale` を掛ける前の値)。
    pub v: &'a [f64],
    /// E があるときの、チャネルごとの `W` (`w[k * tw + x]`)。
    pub w: Option<&'a [f64]>,
    /// 窓のチャネルごとの和 (`s[k * tw + x]`) と、二乗和の全チャネルの合計 (`q[x]`)。
    pub sums: SumsRow<'a>,
}

/// 行の出力。
#[derive(Default)]
pub(crate) struct RowWork {
    /// 各位置の `P` の上界 (整数の値)。
    pub p_hi: Vec<f64>,
    /// 各位置の上界のキー。
    pub key: Vec<f64>,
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
    /// tap で求めた V と W (格子でないとき)。
    v32: Vec<f32>,
    w32: Vec<f32>,
    /// 出力の行の V と W (`w[k * tw + x]`)。
    v: Vec<f64>,
    w: Vec<f64>,
    /// 格子のときの、箱和の行ごとの `Σ_k B_k²` (作業用) と、その `mb` 飛びの横の和のリング
    /// (行 r は `(r % rows) * tw` から)、チャネルごとの B の `mb` 飛びの横の和のリング
    /// (行 r のチャネル k は `((r % rows) * c + k) * tw` から)。
    g: Vec<f64>,
    hv: Vec<f64>,
    hw: Vec<f64>,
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
    /// この準備で枝刈りが使えるかどうか。上界のキーの計算に出る整数が `f64` で厳密になる大きさまでで、
    /// マスクが無ければグレーは 372,181 画素、カラーは 214,879 画素、マスクがあれば
    /// [`MAX_MASKED_PIXELS`] 画素まで。
    pub(crate) fn supported(prep: &Prepared) -> bool {
        let m = prep.m() as u128;
        let largest = prep.c() as u128 * m * m * 255 * 255;
        prep.sample == SampleType::U8
            && largest < 1 << 53
            && (!prep.masked || prep.w * prep.h <= MAX_MASKED_PIXELS)
    }

    /// 既定のブロックの一辺。原則として、ブロックの数が 16〜64 程度になる 2 のべき乗。
    pub(crate) fn default_block(prep: &Prepared) -> usize {
        // 小さい窓では、両辺を割り切れる 3×3 なら、2×2 より和の数を減らし、
        // 端に余る画素の和も省ける。細長い窓では上界が緩くなるので各辺 3 個以上とする。
        if !prep.masked
            && prep.w * prep.h < 256
            && prep.w.min(prep.h) >= 9
            && prep.w.is_multiple_of(3)
            && prep.h.is_multiple_of(3)
        {
            return 3;
        }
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
        // ブロックは格子の位置から選び、行の順に並べた。全部そろっていれば格子を埋める
        let (nbx, nby) = (w / mb, h / mb);
        let grid = (kb > 0 && kb == nbx * nby).then_some((nbx, nby));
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
            // 格子なら V は厳密
            v_scale: if grid.is_some() { 1.0 } else { 1.0 - err_v },
            span_x,
            span_y,
            grid,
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
        kernels: &Kernels,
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
        // 出力の行の V と W は、ブロックが無ければ 0 のまま
        scr.v.clear();
        scr.v.resize(tw, 0.0);
        scr.w.clear();
        scr.w.resize(c * tw, 0.0);
        if self.blocks.is_empty() {
            return;
        }
        if self.grid.is_some() {
            scr.hv.clear();
            scr.hv.resize(scr.rows * tw, 0.0);
            if self.has_e {
                scr.hw.clear();
                scr.hw.resize(scr.rows * c * tw, 0.0);
            }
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
        self.add_box_row(prep, scr, ys, kernels);
        for r in ys + 1..=ys + self.span_y {
            kernels.vectorize(|| self.slide_col(img, prep, scr));
            self.add_box_row(prep, scr, r, kernels);
        }
    }

    /// 箱の列の和を 1 行下へ進める。
    #[inline(always)]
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

    /// 箱の列の和 (先頭の行 `r`) から、箱和の行をリングに書く。格子なら、V と W の横の和も作る。
    fn add_box_row(&self, prep: &Prepared, scr: &mut BoundScratch, r: usize, kernels: &Kernels) {
        debug_assert_eq!(scr.top, r);
        dispatch_layout!(prep.cpp, prep.c(), box_row_impl(self, prep, scr, r));
        if let Some((nbx, _)) = self.grid {
            kernels.vectorize(|| self.grid_row(prep.c(), nbx, scr, r));
        }
    }

    /// 格子のとき、リングの箱和の行 `r` から、`Σ_k B_k²` と (E があれば) チャネルごとの B について、
    /// `mb` 飛びに `nbx` 個を足した横の和を作る。値は 2^53 未満の整数なので厳密。
    #[inline(always)]
    fn grid_row(&self, c: usize, nbx: usize, scr: &mut BoundScratch, r: usize) {
        let (mb, tw, pitch) = (self.mb, scr.tw, scr.pitch);
        let bw = tw + self.span_x;
        let slot = r % scr.rows;
        scr.g.resize(bw, 0.0);
        // 位置ごとに全チャネルの二乗を足してから 1 回だけ書く。
        let row = &scr.ring[slot * c * pitch..(slot + 1) * c * pitch];
        let square = |v: f32| f64::from(v) * f64::from(v);
        if c == 3 {
            let (a, rest) = row.split_at(pitch);
            let (b, d) = rest.split_at(pitch);
            for (((g, &x), &y), &z) in scr.g.iter_mut().zip(a).zip(b).zip(d) {
                *g = square(x) + square(y) + square(z);
            }
        } else {
            debug_assert_eq!(c, 1);
            for (g, &x) in scr.g.iter_mut().zip(row) {
                *g = square(x);
            }
        }
        let hv = &mut scr.hv[slot * tw..(slot + 1) * tw];
        hv.copy_from_slice(&scr.g[..tw]);
        for i in 1..nbx {
            for (h, &g) in hv.iter_mut().zip(&scr.g[i * mb..i * mb + tw]) {
                *h += g;
            }
        }
        if self.has_e {
            for k in 0..c {
                let b = &scr.ring[(slot * c + k) * pitch..][..bw];
                let hw = &mut scr.hw[(slot * c + k) * tw..(slot * c + k + 1) * tw];
                for (h, &bv) in hw.iter_mut().zip(&b[..tw]) {
                    *h = bv as f64;
                }
                for i in 1..nbx {
                    for (h, &bv) in hw.iter_mut().zip(&b[i * mb..i * mb + tw]) {
                        *h += bv as f64;
                    }
                }
            }
        }
    }

    /// 格子のとき、出力の行 `y` の V と W を、横の和のリングの `mb` 飛びの `nby` 行を足して求める。
    #[inline(always)]
    fn grid_sums(&self, c: usize, nby: usize, scr: &mut BoundScratch, y: usize) {
        let (mb, tw, rows) = (self.mb, scr.tw, scr.rows);
        let v = &mut scr.v[..tw];
        v.copy_from_slice(&scr.hv[(y % rows) * tw..][..tw]);
        for j in 1..nby {
            let src = &scr.hv[((y + j * mb) % rows) * tw..][..tw];
            for (d, &h) in v.iter_mut().zip(src) {
                *d += h;
            }
        }
        if self.has_e {
            for k in 0..c {
                let w = &mut scr.w[k * tw..(k + 1) * tw];
                w.copy_from_slice(&scr.hw[((y % rows) * c + k) * tw..][..tw]);
                for j in 1..nby {
                    let src = &scr.hw[(((y + j * mb) % rows) * c + k) * tw..][..tw];
                    for (d, &h) in w.iter_mut().zip(src) {
                        *d += h;
                    }
                }
            }
        }
    }

    /// 出力の行 `y` の各位置の上界とキーを `scr.work` に書く。`y` は [`BlockPlan::start`] の `ys` から
    /// 1 ずつ増やして渡す。`sums` は同じ行の窓の和。
    pub(crate) fn row(
        &self,
        img: &Image,
        prep: &Prepared,
        metric: Metric,
        scr: &mut BoundScratch,
        y: usize,
        sums: &RowSums,
        kernels: &Kernels,
    ) {
        debug_assert_eq!(y, scr.next, "rows must be visited in order");
        scr.next = y + 1;
        let c = prep.c();
        let kb = self.blocks.len();
        let (tw, np) = (scr.tw, scr.np);
        if kb > 0 && y > scr.ys {
            // リングに行 y + span_y を足す (行 y − 1 の分を上書きする)
            kernels.vectorize(|| self.slide_col(img, prep, scr));
            self.add_box_row(prep, scr, y + self.span_y, kernels);
        }
        scr.u.resize(np, 0.0);
        if kb > 0 {
            // リングの先頭を行ごとに 1 度求める。by < rows なので折り返しは高々 1 回。
            scr.src.resize(kb * c, 0);
            let offset = y % scr.rows;
            for (i, &(bx, by)) in self.blocks.iter().enumerate() {
                let r = offset + by;
                let slot = if r >= scr.rows { r - scr.rows } else { r };
                let base = slot * c * scr.pitch + bx;
                for k in 0..c {
                    scr.src[k * kb + i] = base + k * scr.pitch;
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
            if let Some((_, nby)) = self.grid {
                (kernels.taps)(&t, &mut scr.u, None, None);
                kernels.vectorize(|| self.grid_sums(c, nby, scr, y));
            } else {
                scr.v32.clear();
                scr.v32.resize(np, 0.0);
                scr.w32.clear();
                scr.w32.resize(c * np, 0.0);
                let w = if self.has_e {
                    Some(&mut scr.w32[..])
                } else {
                    None
                };
                (kernels.taps)(&t, &mut scr.u, Some(&mut scr.v32), w);
                for (d, &v) in scr.v.iter_mut().zip(&scr.v32[..tw]) {
                    *d = v as f64;
                }
                if self.has_e {
                    for k in 0..c {
                        let src = &scr.w32[k * np..k * np + tw];
                        for (d, &w) in scr.w[k * tw..(k + 1) * tw].iter_mut().zip(src) {
                            *d = w as f64;
                        }
                    }
                }
            }
        } else {
            scr.u.fill(0.0);
        }
        let inp = RowIn {
            plan: self,
            ts: &prep.ts,
            metric,
            c,
            tw,
            u: &scr.u,
            v: &scr.v,
            w: if self.has_e { Some(&scr.w) } else { None },
            sums: sums.row_sums(),
        };
        (kernels.keys)(&inp, &mut scr.work);
    }
}

/// [`BlockPlan::add_box_row`] の本体。画素の並びと照合するチャネルの数を定数にし、チャネルごとの
/// 足し引きを 1 つのループに並べる。
fn box_row_impl<const CPP: usize, const C: usize>(
    plan: &BlockPlan,
    prep: &Prepared,
    scr: &mut BoundScratch,
    r: usize,
) {
    let mb = plan.mb;
    let bw = scr.tw + plan.span_x;
    let pitch = scr.pitch;
    // slot_map はアルファを除いた画像のチャネル順。全レイアウトでアルファは末尾にある。
    assert!(C <= CPP && prep.act.iter().copied().eq(0..C));
    assert!(bw <= pitch && scr.col.len() >= (bw + mb - 1) * CPP);
    let base = (r % scr.rows) * C * pitch;
    let col = &scr.col[..];
    let dst = &mut scr.ring[base..base + C * pitch];
    let mut acc = [0u32; C];
    for i in 0..mb {
        for k in 0..C {
            acc[k] += col[i * CPP + k];
        }
    }
    for k in 0..C {
        // 箱和は 255 × 64² 以下。符号付き整数からの変換で正確に表せる。
        dst[k * pitch] = acc[k] as i32 as f32;
    }
    for x in 1..bw {
        let (ia, id) = ((x + mb - 1) * CPP, (x - 1) * CPP);
        // SAFETY: 上の assert より ia + k < (bw + mb - 1) * CPP ≤ col.len()、
        // k * pitch + x < C * pitch = dst.len()。
        unsafe {
            for k in 0..C {
                acc[k] = acc[k] + *col.get_unchecked(ia + k) - *col.get_unchecked(id + k);
                *dst.get_unchecked_mut(k * pitch + x) = acc[k] as i32 as f32;
            }
        }
    }
}

/// tap のカーネル (どの CPU でも動く版)。
pub(crate) fn taps_scalar(t: &Taps, u: &mut [f32], v: Option<&mut [f32]>, w: Option<&mut [f32]>) {
    let ntap = t.kb * t.c;
    let np = t.np;
    let Some(v) = v else {
        assert!(w.is_none(), "W is computed together with V");
        for x0 in (0..np).step_by(LANES) {
            let mut uu = [0f32; LANES];
            for j in 0..ntap {
                let b = t.bt[j];
                let row: &[f32; LANES] = t.ring[t.src[j] + x0..][..LANES].try_into().unwrap();
                for l in 0..LANES {
                    uu[l] += row[l] * b;
                }
            }
            u[x0..x0 + LANES].copy_from_slice(&uu);
        }
        return;
    };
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
    keys_by_c(inp, wk)
}

/// 窓の和の幅 (`u32` か `u64`) と、照合するチャネルの数 (1 か 3) を定数にして [`keys_body`] を呼び分ける。
#[inline(always)]
fn keys_by_c(inp: &RowIn, wk: &mut RowWork) {
    match inp.sums {
        SumsRow::Narrow { s, q } => keys_by_c_of(inp, s, q, wk),
        SumsRow::Wide { s, q } => keys_by_c_of(inp, s, q, wk),
    }
}

#[inline(always)]
fn keys_by_c_of<T: SumElem>(inp: &RowIn, s: &[T], q: &[T], wk: &mut RowWork) {
    match inp.c {
        1 => keys_body::<1, T>(inp, s, q, wk),
        3 => keys_body::<3, T>(inp, s, q, wk),
        c => unreachable!("unsupported number of matched channels: {c}"),
    }
}

/// 1 位置の `P` の上界 (整数に切り捨て、`(Q_I + Q_T)/2` で抑える)。`et`・`ee` は E の項。
#[inline(always)]
fn p_upper(p: &BlockPlan, u: f32, v: f64, qs: f64, qt: f64, et: f64, ee: f64) -> f64 {
    let t = u as f64 * p.u_scale * p.inv_nb + et;
    let ri2 = qs - v * p.v_scale * p.inv_nb - ee;
    let ri2_hi = (ri2 + qs * MARGIN).max(0.0);
    let hi = ((t + ri2_hi.sqrt() * p.rt_hi) * UP).floor();
    let cap = ((qs + qt) * 0.5).floor();
    hi.min(cap)
}

/// 行の上界とキーの本体。演算の順は [`crate::score::corr_score`] に合わせる。
/// 乗算と加算を融合させない (Rust は浮動小数の演算を勝手に融合しない) ので、CPU の機能を変えても同じ値になる。
/// `s` と `q` は窓の和 ([`RowIn::sums`] の中身)。
#[inline(always)]
fn keys_body<const C: usize, T: SumElem>(inp: &RowIn, s: &[T], q: &[T], wk: &mut RowWork) {
    let tw = inp.tw;
    let p = inp.plan;
    let ts = inp.ts;
    wk.p_hi.resize(tw, 0.0);
    wk.key.resize(tw, 0.0);
    assert!(s.len() >= C * tw);
    let (q, u, v) = (&q[..tw], &inp.u[..tw], &inp.v[..tw]);
    let qt = ts.q_total as f64;
    // P の上界。E の和は窓の和からブロックの和を引いて求める
    let ph = &mut wk.p_hi[..tw];
    match inp.w {
        Some(w) => {
            assert!(w.len() >= C * tw);
            for x in 0..tw {
                let (mut et, mut ee) = (0.0f64, 0.0f64);
                for k in 0..C {
                    // SAFETY: 上の assert より k * tw + x < C * tw ≤ s.len()、w.len()。
                    let (sk, bk) =
                        unsafe { (*s.get_unchecked(k * tw + x), *w.get_unchecked(k * tw + x)) };
                    let be = sk.to_f64() - bk;
                    et += be * p.bte_ne[k];
                    ee += be * be * p.inv_ne;
                }
                ph[x] = p_upper(p, u[x], v[x], q[x].to_f64(), qt, et, ee);
            }
        }
        None => {
            for x in 0..tw {
                ph[x] = p_upper(p, u[x], v[x], q[x].to_f64(), qt, 0.0, 0.0);
            }
        }
    }
    // キー
    let ph = &wk.p_hi[..tw];
    let key = &mut wk.key[..tw];
    match inp.metric {
        Metric::Zncc | Metric::Ccoeff => {
            // 分子 m·P − Σ S_k·T_k と分母の窓の側 m·Q − Σ S_k² は、ここでは 2^53 未満の整数なので厳密
            let mf = ts.m as f64;
            let mut tk = [0f64; C];
            for (d, &t) in tk.iter_mut().zip(&ts.s) {
                *d = t as f64;
            }
            if inp.metric == Metric::Ccoeff {
                for x in 0..tw {
                    let mut a = mf * ph[x];
                    for k in 0..C {
                        // SAFETY: 上と同じ。
                        let sk = unsafe { *s.get_unchecked(k * tw + x) }.to_f64();
                        a -= sk * tk[k];
                    }
                    key[x] = a / mf;
                }
            } else if ts.dt <= 0 {
                key.fill(0.0);
            } else {
                let dt = ts.dt as f64;
                for x in 0..tw {
                    let mut a = mf * ph[x];
                    let mut di = mf * q[x].to_f64();
                    for k in 0..C {
                        // SAFETY: 上と同じ。
                        let sk = unsafe { *s.get_unchecked(k * tw + x) }.to_f64();
                        a -= sk * tk[k];
                        di -= sk * sk;
                    }
                    let z = (a / (di * dt).sqrt()).clamp(-1.0, 1.0);
                    key[x] = if di > 0.0 { z } else { 0.0 };
                }
            }
        }
        Metric::Ncc => {
            for x in 0..tw {
                let den = (q[x].to_f64() * qt).sqrt();
                let r = (ph[x] / den).clamp(0.0, 1.0);
                key[x] = if den == 0.0 { 0.0 } else { r };
            }
        }
        Metric::Ssd => {
            for x in 0..tw {
                key[x] = -((q[x].to_f64() + qt) - 2.0 * ph[x]);
            }
        }
        Metric::SsdNormed => {
            for x in 0..tw {
                let qs = q[x].to_f64();
                let ssd = (qs + qt) - 2.0 * ph[x];
                let den = (qs * qt).sqrt();
                let r = ssd / den;
                key[x] = -(if den == 0.0 { 1.0 } else { r });
            }
        }
        Metric::Ccorr => key.copy_from_slice(ph),
        Metric::Auto
        | Metric::Pixel
        | Metric::PixelRms
        | Metric::Sad
        | Metric::SadNormed
        | Metric::Exact => {
            unreachable!("not a correlation metric")
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86 {
    use std::arch::x86_64::*;

    use super::{LANES, RowIn, RowWork, Taps};

    // 以下の安全な入口は、`Kernels::for_level` が AVX2 と FMA を確かめたときだけ選ばれる。

    pub(crate) fn taps(t: &Taps, u: &mut [f32], v: Option<&mut [f32]>, w: Option<&mut [f32]>) {
        match v {
            // SAFETY: for_level() が AVX2 と FMA の存在を確かめてから選ぶ。
            Some(v) => unsafe { taps_avx2(t, u, v, w) },
            None => {
                assert!(w.is_none(), "W is computed together with V");
                // SAFETY: 同上。
                unsafe { taps_u_avx2(t, u) }
            }
        }
    }

    pub(crate) fn keys(inp: &RowIn, wk: &mut RowWork) {
        // SAFETY: 同上。
        unsafe { keys_avx2(inp, wk) }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn keys_avx2(inp: &RowIn, wk: &mut RowWork) {
        super::keys_by_c(inp, wk)
    }

    /// 位置 64 個 (残りは 32 個) の U をレジスタに置いて、全 tap を足す (V と W を別に求めるとき)。
    #[target_feature(enable = "avx2,fma")]
    unsafe fn taps_u_avx2(t: &Taps, u: &mut [f32]) {
        const { assert!(LANES == 32) };
        let np = t.np;
        let ntap = t.kb * t.c;
        assert!(np.is_multiple_of(LANES) && u.len() >= np);
        let (src, bt) = (&t.src[..ntap], &t.bt[..ntap]);
        let max_src = src.iter().copied().max().unwrap_or(0);
        assert!(max_src + np <= t.ring.len());
        // 2 組を同時に計算し、各位置の足し算の順序を保ったまま独立な積和を増やす。
        let mut x0 = 0;
        while x0 + 2 * LANES <= np {
            // SAFETY: s + x0 + 64 ≤ max_src + np ≤ ring.len()。AVX2 と FMA は呼び出し元で確認済み。
            let acc = unsafe { accumulate::<8>(&t.ring[x0..], src, bt) };
            store4(&mut u[x0..], acc[0], acc[1], acc[2], acc[3]);
            store4(&mut u[x0 + LANES..], acc[4], acc[5], acc[6], acc[7]);
            x0 += 2 * LANES;
        }
        if x0 < np {
            // SAFETY: 残りは 32 位置。s + x0 + 32 ≤ max_src + np ≤ ring.len()。
            let acc = unsafe { accumulate::<4>(&t.ring[x0..], src, bt) };
            store4(&mut u[x0..], acc[0], acc[1], acc[2], acc[3]);
        }
    }

    /// 各 s から 8 × V 要素を読めること。CPU が AVX2 と FMA を持つこと。
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn accumulate<const V: usize>(ring: &[f32], src: &[usize], bt: &[f32]) -> [__m256; V] {
        let mut acc = [_mm256_setzero_ps(); V];
        for (&s, &tb) in src.iter().zip(bt) {
            let b = _mm256_set1_ps(tb);
            for (i, a) in acc.iter_mut().enumerate() {
                // SAFETY: i < V なので、呼び出し元で確かめた 8 × V 要素のうちの 8 要素。
                let r = unsafe { _mm256_loadu_ps(ring.as_ptr().add(s + i * 8)) };
                *a = _mm256_fmadd_ps(r, b, *a);
            }
        }
        acc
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
