//! 厳密な評価のカーネル。窓とテンプレートの積和、差の絶対値の和、許容差の判定。
//!
//! テンプレートの行は、照合しない要素 (アルファ、マスクの外) が 0 になっている。積和はそのまま足せる。
//! 差の絶対値と許容差の判定は、要素ごとのマスク (照合する要素は 0xFF) で画像の側を 0 にしてから比べる。
//!
//! `u8` のカーネルは窓全体を 1 回の呼び出しで計算する。行ごとに呼ぶと、呼び出しとレーンの集計の
//! 手間が計算そのものより大きくなるため。

use miwake_core::simd::{self, SimdLevel};

use crate::bound;

/// 窓とテンプレート (`u8`)。
#[derive(Clone, Copy)]
pub(crate) struct Win<'a> {
    /// 画像のバッファ。窓の左上の要素から、最後の行の窓の末尾までを含む。
    pub img: &'a [u8],
    /// 画像の行の間隔 (バイト)。
    pub stride: usize,
    /// テンプレート (`rl` 要素 × `h` 行を詰めて並べたもの)。
    pub tpl: &'a [u8],
    /// 要素ごとのマスク (テンプレートと同じ並び)。すべて照合するなら `None`。
    pub mask: Option<&'a [u8]>,
    /// 1 行の要素数。
    pub rl: usize,
    pub h: usize,
}

impl<'a> Win<'a> {
    #[inline]
    fn row(&self, ty: usize) -> &'a [u8] {
        &self.img[ty * self.stride..ty * self.stride + self.rl]
    }

    #[inline]
    fn trow(&self, ty: usize) -> &'a [u8] {
        &self.tpl[ty * self.rl..(ty + 1) * self.rl]
    }

    #[inline]
    fn mrow(&self, ty: usize) -> Option<&'a [u8]> {
        self.mask.map(|m| &m[ty * self.rl..(ty + 1) * self.rl])
    }
}

/// 積和 `Σ I·T`。
pub(crate) type DotWinFn = fn(&Win) -> u64;
/// 差の絶対値の和。途中で `limit` を超えたら `None`。
pub(crate) type SadWinFn = fn(&Win, u64) -> Option<u64>;
/// すべての要素で差が `tol` 以内か。
pub(crate) type WithinWinFn = fn(&Win, u8) -> bool;

/// 選んだカーネルの組。探索の開始時に 1 回だけ選ぶ。
#[derive(Clone, Copy)]
pub(crate) struct Kernels {
    pub dot_win: DotWinFn,
    pub sad_win: SadWinFn,
    pub within_win: WithinWinFn,
    /// 枝刈りの上界の積和 ([`crate::bound`])。
    pub taps: bound::TapFn,
    /// 枝刈りの上界とキー ([`crate::bound`])。
    pub keys: bound::KeysFn,
    pub level: SimdLevel,
}

impl Kernels {
    /// 連続した要素の足し引きなど、コンパイラがベクトル化できるループを選択済みの水準で実行する。
    #[inline]
    pub(crate) fn vectorize(&self, op: impl FnOnce()) {
        #[cfg(target_arch = "x86_64")]
        if self.level == SimdLevel::Avx2 && std::arch::is_x86_feature_detected!("avx2") {
            #[target_feature(enable = "avx2")]
            fn avx2(op: impl FnOnce()) {
                op()
            }
            // SAFETY: この CPU が AVX2 に対応することを上で確かめた。
            return unsafe { avx2(op) };
        }
        op()
    }

    /// プロセスの水準 ([`simd::level`]) で選ぶ。
    pub(crate) fn select() -> Kernels {
        Kernels::for_level(simd::level())
    }

    /// 水準 `level` と CPU の機能から選ぶ。プロセスの水準は読まない。
    ///
    /// `level` が AVX2 以上で CPU が AVX2 を持てば AVX2 の版 (上界は、FMA も持てば FMA の版)、
    /// それ以外はスカラ。
    pub(crate) fn for_level(level: SimdLevel) -> Kernels {
        #[cfg(target_arch = "x86_64")]
        if matches!(level, SimdLevel::Avx2 | SimdLevel::Avx512)
            && std::arch::is_x86_feature_detected!("avx2")
        {
            let fma = std::arch::is_x86_feature_detected!("fma");
            return Kernels {
                dot_win: x86::dot_win,
                sad_win: x86::sad_win,
                within_win: x86::within_win,
                taps: if fma {
                    bound::x86::taps
                } else {
                    bound::taps_scalar
                },
                keys: if fma {
                    bound::x86::keys
                } else {
                    bound::keys_scalar
                },
                level: SimdLevel::Avx2,
            };
        }
        // x86-64 のほかでは `level` を使わない
        let _ = level;
        Kernels::scalar()
    }

    pub(crate) fn scalar() -> Kernels {
        Kernels {
            dot_win: dot_win_scalar,
            sad_win: sad_win_scalar,
            within_win: within_win_scalar,
            taps: bound::taps_scalar,
            keys: bound::keys_scalar,
            level: SimdLevel::Scalar,
        }
    }

    /// 試験でスカラの版と比べる SIMD の版。CPU が対応する最も高い水準 ([`simd::detected`]) で選び、
    /// プロセスの水準は読まない (並行して走る試験が水準を変えても、比べる相手が変わらないように)。
    ///
    /// SIMD の版が無い CPU では、`test` の SIMD の版の確認を飛ばすことを標準エラーに書いて `None` を
    /// 返す。AVX2 以上の x86-64 には SIMD の版があるので、そこでスカラが選ばれたら panic する。
    #[cfg(test)]
    pub(crate) fn simd_for_test(test: &str) -> Option<Kernels> {
        let cpu = simd::detected();
        let kernels = Kernels::for_level(cpu);
        if kernels.level != SimdLevel::Scalar {
            return Some(kernels);
        }
        assert!(
            !(cfg!(target_arch = "x86_64") && matches!(cpu, SimdLevel::Avx2 | SimdLevel::Avx512)),
            "{test}: the scalar kernels were selected on a CPU with {}",
            cpu.name()
        );
        eprintln!(
            "{test}: skipping the SIMD kernels (none for {} on this CPU)",
            cpu.name()
        );
        None
    }
}

fn dot_u8_scalar(a: &[u8], b: &[u8]) -> u64 {
    a.iter().zip(b).map(|(&x, &y)| x as u64 * y as u64).sum()
}

fn sad_u8_scalar(a: &[u8], b: &[u8], m: Option<&[u8]>) -> u64 {
    match m {
        None => a.iter().zip(b).map(|(&x, &y)| x.abs_diff(y) as u64).sum(),
        Some(m) => a
            .iter()
            .zip(b)
            .zip(m)
            .map(|((&x, &y), &k)| (x & k).abs_diff(y) as u64)
            .sum(),
    }
}

fn within_u8_scalar(a: &[u8], b: &[u8], m: Option<&[u8]>, tol: u8) -> bool {
    match m {
        None => a.iter().zip(b).all(|(&x, &y)| x.abs_diff(y) <= tol),
        Some(m) => a
            .iter()
            .zip(b)
            .zip(m)
            .all(|((&x, &y), &k)| (x & k).abs_diff(y) <= tol),
    }
}

fn dot_win_scalar(w: &Win) -> u64 {
    (0..w.h)
        .map(|ty| dot_u8_scalar(w.row(ty), w.trow(ty)))
        .sum()
}

fn sad_win_scalar(w: &Win, limit: u64) -> Option<u64> {
    let mut sad = 0u64;
    for ty in 0..w.h {
        sad += sad_u8_scalar(w.row(ty), w.trow(ty), w.mrow(ty));
        if sad > limit {
            return None;
        }
    }
    Some(sad)
}

fn within_win_scalar(w: &Win, tol: u8) -> bool {
    (0..w.h).all(|ty| within_u8_scalar(w.row(ty), w.trow(ty), w.mrow(ty), tol))
}

/// テンプレートは照合しない要素が 0。画像の同じ要素も 0 にそろえる。
#[inline(always)]
fn masked_block<const N: usize>(a: &[u8; N], mask: &[u8], start: usize) -> [u8; N] {
    let m = mask[start..]
        .first_chunk::<N>()
        .expect("mask covers the block");
    std::array::from_fn(|i| a[i] & m[i])
}

/// `N` 要素の塊の、差の絶対値の最大と、差の二乗和。`N` が固定なので、ループが SIMD になる。
/// 二乗和は `u32` に収まること (`N` は 16 以下で使う)。
#[inline(always)]
fn max_squares_block<const N: usize>(a: &[u8; N], b: &[u8; N]) -> (u8, u32) {
    let mut diff = [0u8; N];
    for i in 0..N {
        diff[i] = a[i].abs_diff(b[i]);
    }
    let largest = diff.iter().fold(0, |top, &d| top.max(d));
    let squares = diff.iter().map(|&d| u32::from(d) * u32::from(d)).sum();
    (largest, squares)
}

/// `row` の先頭の `N` 要素と `head` の、差の絶対値の和。`row` は `N` 要素以上あること。`N` が固定なので、
/// ループが SIMD になる (8 と 16 で使う)。
///
/// `pixel_rms` の探索が、窓の全体を読む前に、1 行目の先頭だけで窓を捨てられるかを確かめるのに使う。
#[inline(always)]
pub(crate) fn sad_head<const N: usize>(row: &[u8], head: &[u8; N], mask: Option<&[u8]>) -> u32 {
    let row = row
        .first_chunk::<N>()
        .expect("a row of at least N elements");
    // RGB の幅 4 など、先頭が 8 要素のときは配列へのコピーを避ける。
    if N == 8 && mask.is_none() {
        return row
            .iter()
            .zip(head)
            .map(|(&x, &y)| u32::from(x.abs_diff(y)))
            .sum();
    }
    let row = mask.map_or(*row, |m| masked_block(row, m, 0));
    let mut total = 0;
    for i in 0..N {
        total += u32::from(row[i].abs_diff(head[i]));
    }
    total
}

/// 窓の、要素の差の絶対値の最大と、差の二乗和。行を 1 つ足すたびに、そこまでの最大と
/// 二乗和を `stop` に渡し、`true` が返ったら打ち切って `None` を返す。
///
/// マスクの有無は窓を走査する前に決める。マスクなしの端数は画像を配列にコピーせず、
/// そのまま `max_squares_block` に渡す。8 要素の端数がある行でコピーの負担が大きいため。
///
/// 行ごとに、16 要素の塊、残りは 8 要素と 4 要素の塊、最後に 1 要素ずつの順で計算する。要素ごとには
/// 打ち切らない。16×16 の RGB の窓 (1 行 48 要素) を最後まで読むのに、1 要素ずつ足す形は 2.5 倍、
/// 要素ごとに打ち切る走査と二乗和の走査に分ける形は 10 倍かかった。4×4 と 8×8 は、端数を 1 要素ずつ
/// 足すと 2 倍かかった。
#[inline(always)]
fn max_squares_rows<const MASKED: bool>(
    w: &Win,
    stop: impl Fn(u8, u64) -> bool,
) -> Option<(u8, u64)> {
    debug_assert_eq!(MASKED, w.mask.is_some());
    let (mut largest, mut total) = (0u8, 0u64);
    for ty in 0..w.h {
        let mask = if MASKED { w.mrow(ty) } else { None };
        let (blocks, rest) = w.row(ty).as_chunks::<16>();
        let (target_blocks, target_rest) = w.trow(ty).as_chunks::<16>();
        // 16 要素の塊は、最大をレーンごとに持ち、行の終わりにまとめる
        let mut high = [0u8; 16];
        for (j, (a, b)) in blocks.iter().zip(target_blocks).enumerate() {
            let a = mask.map_or(*a, |m| masked_block(a, m, j * 16));
            let mut diff = [0u8; 16];
            for i in 0..16 {
                diff[i] = a[i].abs_diff(b[i]);
                high[i] = high[i].max(diff[i]);
            }
            let squares: u32 = diff.iter().map(|&d| u32::from(d) * u32::from(d)).sum();
            total += u64::from(squares);
        }
        largest = high.iter().fold(largest, |top, &v| top.max(v));
        if !rest.is_empty() {
            // 16 要素に満たない残り。二乗和は `u32` に収まる (255² × 15)
            let mut squares = 0;
            let offset = blocks.len() * 16;
            let (eights, rest) = rest.as_chunks::<8>();
            let (target_eights, target_rest) = target_rest.as_chunks::<8>();
            for (a, b) in eights.iter().zip(target_eights) {
                let (top, sum) = if let Some(m) = mask {
                    max_squares_block(&masked_block(a, m, offset), b)
                } else {
                    max_squares_block(a, b)
                };
                largest = largest.max(top);
                squares += sum;
            }
            let offset = offset + eights.len() * 8;
            let (fours, rest) = rest.as_chunks::<4>();
            let (target_fours, target_rest) = target_rest.as_chunks::<4>();
            for (a, b) in fours.iter().zip(target_fours) {
                let (top, sum) = if let Some(m) = mask {
                    max_squares_block(&masked_block(a, m, offset), b)
                } else {
                    max_squares_block(a, b)
                };
                largest = largest.max(top);
                squares += sum;
            }
            let offset = offset + fours.len() * 4;
            for (j, (&a, &b)) in rest.iter().zip(target_rest).enumerate() {
                let a = a & mask.map_or(255, |m| m[offset + j]);
                let diff = a.abs_diff(b);
                largest = largest.max(diff);
                squares += u32::from(diff) * u32::from(diff);
            }
            total += u64::from(squares);
        }
        if stop(largest, total) {
            return None;
        }
    }
    Some((largest, total))
}

/// 窓の、要素の差の絶対値の最大と、差の二乗和 (`pixel` 用)。次のどちらかになった行で
/// 打ち切って `None` を返す。
///
/// - そこまでの最大が `limit` を超えた。
/// - そこまでの最大が `limit` と同じで、そこまでの二乗和が `enough` 以上になった。最大が `limit` と同じ
///   窓は二乗和が `enough` より小さくなければ要らない、というときに使う (使わないなら `u64::MAX`)。
#[inline]
pub(crate) fn max_squares_win<const MASKED: bool>(
    w: &Win,
    limit: u8,
    enough: u64,
) -> Option<(u8, u64)> {
    max_squares_rows::<MASKED>(w, |largest, total| {
        largest > limit || (largest == limit && total >= enough)
    })
}

/// [`max_squares_win`] の `pixel_rms` 用。そこまでの最大が `diff` を超え、かつ、そこまでの二乗和が
/// `squares` を超えた行で打ち切って `None` を返す (どちらかが上限以内なら、最後まで計算する)。
#[inline]
pub(crate) fn max_squares_win_both<const MASKED: bool>(
    w: &Win,
    diff: u8,
    squares: u64,
) -> Option<(u8, u64)> {
    max_squares_rows::<MASKED>(w, |largest, total| largest > diff && total > squares)
}

pub(crate) fn dot_u16(a: &[u16], b: &[u16]) -> u64 {
    a.iter().zip(b).map(|(&x, &y)| x as u64 * y as u64).sum()
}

pub(crate) fn sad_u16(a: &[u16], b: &[u16], m: Option<&[u8]>) -> u64 {
    match m {
        None => a.iter().zip(b).map(|(&x, &y)| x.abs_diff(y) as u64).sum(),
        Some(m) => a
            .iter()
            .zip(b)
            .zip(m)
            .map(|((&x, &y), &k)| if k == 0 { 0 } else { x.abs_diff(y) as u64 })
            .sum(),
    }
}

pub(crate) fn within_u16(a: &[u16], b: &[u16], m: Option<&[u8]>, tol: u64) -> bool {
    match m {
        None => a.iter().zip(b).all(|(&x, &y)| x.abs_diff(y) as u64 <= tol),
        Some(m) => a
            .iter()
            .zip(b)
            .zip(m)
            .all(|((&x, &y), &k)| k == 0 || x.abs_diff(y) as u64 <= tol),
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::Win;

    // 以下の安全な入口は、`Kernels::for_level` が AVX2 を確かめたときだけ選ばれる。

    pub(super) fn dot_win(w: &Win) -> u64 {
        // SAFETY: for_level() が AVX2 の存在を確かめてから選ぶ。
        unsafe { dot_win_avx2(w) }
    }

    pub(super) fn sad_win(w: &Win, limit: u64) -> Option<u64> {
        // SAFETY: 同上。
        unsafe { sad_win_avx2(w, limit) }
    }

    pub(super) fn within_win(w: &Win, tol: u8) -> bool {
        // SAFETY: 同上。
        unsafe { within_win_avx2(w, tol) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn hsum_epi32(v: __m256i) -> u64 {
        let mut lanes = [0i32; 8];
        // SAFETY: 32 バイトの配列への非整列の書き込み。
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, v) };
        lanes.iter().map(|&x| x as u32 as u64).sum()
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn hsum_epi64(v: __m256i) -> u64 {
        let mut lanes = [0u64; 4];
        // SAFETY: 32 バイトの配列への非整列の書き込み。
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, v) };
        lanes.iter().sum()
    }

    /// 積和を 1 つの 32bit レーンの累積で取る。
    ///
    /// 1 回の加算で各レーンに足すのは最大 4 × 255² = 260,100 なので、8,192 回ごとに 64bit へ畳む
    /// (8,192 × 260,100 = 2,130,739,200 < 2^31)。
    #[target_feature(enable = "avx2")]
    unsafe fn dot_win_avx2(w: &Win) -> u64 {
        const FOLD: usize = 8192;
        let rl = w.rl;
        let mut total = 0u64;
        let mut acc = _mm256_setzero_si256();
        let mut adds = 0usize;
        for ty in 0..w.h {
            let (a, b) = (w.row(ty), w.trow(ty));
            let (pa, pb) = (a.as_ptr(), b.as_ptr());
            let mut i = 0usize;
            while rl - i >= 32 {
                // SAFETY: i + 32 <= rl で、a と b の長さは rl。
                let (va, vb) = unsafe {
                    (
                        _mm256_loadu_si256(pa.add(i) as *const __m256i),
                        _mm256_loadu_si256(pb.add(i) as *const __m256i),
                    )
                };
                let a_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(va));
                let a_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(va));
                let b_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(vb));
                let b_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(vb));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(a_lo, b_lo));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(a_hi, b_hi));
                adds += 1;
                if adds == FOLD {
                    total += hsum_epi32(acc);
                    acc = _mm256_setzero_si256();
                    adds = 0;
                }
                i += 32;
            }
            if rl - i >= 16 {
                // SAFETY: i + 16 <= rl。
                let (va, vb) = unsafe {
                    (
                        _mm_loadu_si128(pa.add(i) as *const __m128i),
                        _mm_loadu_si128(pb.add(i) as *const __m128i),
                    )
                };
                acc = _mm256_add_epi32(
                    acc,
                    _mm256_madd_epi16(_mm256_cvtepu8_epi16(va), _mm256_cvtepu8_epi16(vb)),
                );
                adds += 1;
                i += 16;
            }
            if rl - i >= 8 {
                // SAFETY: i + 8 <= rl。8 バイトだけ読む。
                let (va, vb) = unsafe {
                    (
                        _mm_loadl_epi64(pa.add(i) as *const __m128i),
                        _mm_loadl_epi64(pb.add(i) as *const __m128i),
                    )
                };
                let p = _mm_madd_epi16(_mm_cvtepu8_epi16(va), _mm_cvtepu8_epi16(vb));
                acc = _mm256_add_epi32(acc, _mm256_zextsi128_si256(p));
                adds += 1;
                i += 8;
            }
            if adds >= FOLD {
                total += hsum_epi32(acc);
                acc = _mm256_setzero_si256();
                adds = 0;
            }
            if i < rl {
                total += super::dot_u8_scalar(&a[i..], &b[i..]);
            }
        }
        total + hsum_epi32(acc)
    }

    /// 差の絶対値の和を VPSADBW で取る。64bit のレーンに足すので、あふれない。行ごとに打ち切りを判定する。
    #[target_feature(enable = "avx2")]
    unsafe fn sad_win_avx2(w: &Win, limit: u64) -> Option<u64> {
        let rl = w.rl;
        let mut total = 0u64;
        for ty in 0..w.h {
            let (a, b, m) = (w.row(ty), w.trow(ty), w.mrow(ty));
            let (pa, pb) = (a.as_ptr(), b.as_ptr());
            let mut acc = _mm256_setzero_si256();
            let mut i = 0usize;
            while rl - i >= 32 {
                // SAFETY: i + 32 <= rl。
                let (mut va, vb) = unsafe {
                    (
                        _mm256_loadu_si256(pa.add(i) as *const __m256i),
                        _mm256_loadu_si256(pb.add(i) as *const __m256i),
                    )
                };
                if let Some(m) = m {
                    // SAFETY: m の長さは rl。
                    let vm = unsafe { _mm256_loadu_si256(m.as_ptr().add(i) as *const __m256i) };
                    va = _mm256_and_si256(va, vm);
                }
                acc = _mm256_add_epi64(acc, _mm256_sad_epu8(va, vb));
                i += 32;
            }
            total += hsum_epi64(acc) + super::sad_u8_scalar(&a[i..], &b[i..], m.map(|m| &m[i..]));
            if total > limit {
                return None;
            }
        }
        Some(total)
    }

    /// 飽和減算で差の絶対値を作り、許容差を引いて 0 でない要素があれば不一致。
    #[target_feature(enable = "avx2")]
    unsafe fn within_win_avx2(w: &Win, tol: u8) -> bool {
        let rl = w.rl;
        let vt = _mm256_set1_epi8(tol as i8);
        for ty in 0..w.h {
            let (a, b, m) = (w.row(ty), w.trow(ty), w.mrow(ty));
            let (pa, pb) = (a.as_ptr(), b.as_ptr());
            let mut i = 0usize;
            while rl - i >= 32 {
                // SAFETY: i + 32 <= rl。
                let (mut va, vb) = unsafe {
                    (
                        _mm256_loadu_si256(pa.add(i) as *const __m256i),
                        _mm256_loadu_si256(pb.add(i) as *const __m256i),
                    )
                };
                if let Some(m) = m {
                    // SAFETY: m の長さは rl。
                    let vm = unsafe { _mm256_loadu_si256(m.as_ptr().add(i) as *const __m256i) };
                    va = _mm256_and_si256(va, vm);
                }
                let d = _mm256_or_si256(_mm256_subs_epu8(va, vb), _mm256_subs_epu8(vb, va));
                let over = _mm256_subs_epu8(d, vt);
                if _mm256_testz_si256(over, over) == 0 {
                    return false;
                }
                i += 32;
            }
            if !super::within_u8_scalar(&a[i..], &b[i..], m.map(|m| &m[i..]), tol) {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> u8 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 33) as u8
    }

    #[test]
    fn simd_kernels_match_scalar() {
        let Some(k) = Kernels::simd_for_test("simd_kernels_match_scalar") else {
            return;
        };
        let s = Kernels::scalar();
        let mut seed = 7u64;
        for rl in [
            1usize, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 40, 63, 64, 65, 100, 257,
        ] {
            for h in [1usize, 2, 5] {
                for pattern in 0..4 {
                    let stride = rl + (seed as usize % 7);
                    let mut gen_vec = |len: usize| -> Vec<u8> {
                        (0..len)
                            .map(|_| match pattern {
                                0 => lcg(&mut seed),
                                1 => 255,
                                2 => lcg(&mut seed) & 1,
                                _ => {
                                    if lcg(&mut seed) < 128 {
                                        0
                                    } else {
                                        255
                                    }
                                }
                            })
                            .collect()
                    };
                    let img = gen_vec((h - 1) * stride + rl);
                    let tpl = gen_vec(h * rl);
                    let mask: Vec<u8> = (0..h * rl)
                        .map(|i| if i % 3 == 0 { 0 } else { 0xFF })
                        .collect();
                    for m in [None, Some(&mask[..])] {
                        let w = Win {
                            img: &img,
                            stride,
                            tpl: &tpl,
                            mask: m,
                            rl,
                            h,
                        };
                        assert_eq!((k.dot_win)(&w), (s.dot_win)(&w), "dot rl={rl} h={h}");
                        for limit in [0u64, 1000, u64::MAX] {
                            assert_eq!(
                                (k.sad_win)(&w, limit),
                                (s.sad_win)(&w, limit),
                                "sad rl={rl} h={h}"
                            );
                        }
                        for tol in [0u8, 1, 128, 255] {
                            assert_eq!((k.within_win)(&w, tol), (s.within_win)(&w, tol));
                        }
                        let same = Win { tpl: &img[..], ..w };
                        if stride == rl {
                            // 窓とテンプレートが同じなら、許容差 0 で一致する (マスクの外は 0 にそろえる)
                            assert!((k.within_win)(&Win { mask: None, ..same }, 0));
                        }
                    }
                }
            }
        }
    }

    /// [`max_squares_win`] は、要素を 1 つずつ見た値と同じ最大と二乗和を返す。行の長さは、16・8・4 要素の
    /// 塊と 1 要素ずつの残りの、どの組み合わせも通す。
    ///
    /// 打ち切りは行の終わりで決まる: その行までの最大が `limit` を超えたとき、または、その行までの最大が
    /// `limit` と同じで、その行までの二乗和が `enough` 以上のとき。
    #[test]
    fn max_squares_win_matches_the_elements_one_by_one() {
        let mut seed = 11u64;
        for rl in [
            1usize, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 20, 23, 24, 31, 33, 48, 100,
        ] {
            for h in [1usize, 2, 5] {
                // 差の大きさを変える: 0 か 1 だけ、小さい差、どの値も
                for spread in [2u8, 16, 255] {
                    let stride = rl + (seed as usize % 5);
                    let mut values = |len: usize| -> Vec<u8> {
                        (0..len)
                            .map(|_| 100 + lcg(&mut seed) % spread.min(155))
                            .collect()
                    };
                    let img = values((h - 1) * stride + rl);
                    let tpl = values(h * rl);
                    let w = Win {
                        img: &img,
                        stride,
                        tpl: &tpl,
                        mask: None,
                        rl,
                        h,
                    };
                    // 行ごとの、そこまでの最大と二乗和
                    let mut rows = Vec::new();
                    let (mut largest, mut total) = (0u8, 0u64);
                    for ty in 0..h {
                        for i in 0..rl {
                            let diff = img[ty * stride + i].abs_diff(tpl[ty * rl + i]);
                            largest = largest.max(diff);
                            total += u64::from(diff) * u64::from(diff);
                        }
                        rows.push((largest, total));
                    }
                    let whole = (largest, total);
                    assert_eq!(max_squares_win::<false>(&w, 255, u64::MAX), Some(whole));
                    for limit in [
                        largest,
                        largest.saturating_sub(1),
                        largest.saturating_add(1),
                    ] {
                        for enough in [0, total, total + 1, total / 2, u64::MAX] {
                            let cut = rows
                                .iter()
                                .any(|&(top, sum)| top > limit || (top == limit && sum >= enough));
                            assert_eq!(
                                max_squares_win::<false>(&w, limit, enough),
                                (!cut).then_some(whole),
                                "rl={rl} h={h} spread={spread} limit={limit} enough={enough}"
                            );
                        }
                    }
                }
            }
        }
        // `pixel_rms` 用の打ち切り: その行までの最大が上限を超え、かつ二乗和も上限を超えたときだけ
        let (img, tpl) = (vec![10u8; 3 * 20], {
            let mut tpl = vec![10u8; 3 * 20];
            // 1 行目に差 7 が 1 つ (二乗和 49)、3 行目に差 20 が 1 つ (二乗和 449)
            (tpl[5], tpl[2 * 20 + 9]) = (17, 30);
            tpl
        });
        let w = Win {
            img: &img,
            stride: 20,
            tpl: &tpl,
            mask: None,
            rl: 20,
            h: 3,
        };
        let whole = Some((20, 449));
        // どちらかが上限以内なら、最後まで計算する (等号は上限以内)
        assert_eq!(max_squares_win_both::<false>(&w, 20, 0), whole);
        assert_eq!(max_squares_win_both::<false>(&w, 0, 449), whole);
        assert_eq!(max_squares_win_both::<false>(&w, 255, u64::MAX), whole);
        // 1 行目で両方を超える
        assert_eq!(max_squares_win_both::<false>(&w, 6, 48), None);
        // 1 行目は二乗和が上限以内 (49)、3 行目で両方を超える
        assert_eq!(max_squares_win_both::<false>(&w, 6, 49), None);
        assert_eq!(max_squares_win_both::<false>(&w, 19, 448), None);
        // 二乗和は、`u32` を超えても足せる (255² × 70,000 要素)
        let (a, b) = (vec![255u8; 70_000], vec![0u8; 70_000]);
        let w = Win {
            img: &a,
            stride: 35_000,
            tpl: &b,
            mask: None,
            rl: 35_000,
            h: 2,
        };
        assert_eq!(
            max_squares_win::<false>(&w, 255, u64::MAX),
            Some((255, 65_025 * 70_000))
        );
    }

    /// 先頭の `N` 要素だけを足す。その後ろの差は数えない。
    #[test]
    fn sad_head_adds_the_first_elements_only() {
        let mut row = [10u8; 40];
        let mut wide = [10u8; 16];
        // 先頭の 8 要素の中に差 7、16 要素の中に差 250、その後ろに差 190
        (row[3], row[15], row[16]) = (17, 255, 200);
        wide[15] = 5;
        assert_eq!(sad_head(&row, &wide, None), 7 + 250);
        assert_eq!(sad_head(&row[..16], &wide, None), 7 + 250);
        let narrow: [u8; 8] = wide[..8].try_into().unwrap();
        assert_eq!(sad_head(&row, &narrow, None), 7);
        assert_eq!(sad_head(&[10; 16], &[10; 16], None), 0);
        assert_eq!(sad_head(&[255; 16], &[0; 16], None), 16 * 255);
        assert_eq!(sad_head(&[0; 8], &[255; 8], None), 8 * 255);
    }

    #[test]
    fn dot_folds_before_lane_overflow() {
        // 8,192 回 (262,144 要素) を超える長さで、全 255 の積和を確かめる。SIMD の版が無い CPU でも、
        // スカラの版は確かめる
        let kernel_sets = [
            Kernels::simd_for_test("dot_folds_before_lane_overflow"),
            Some(Kernels::scalar()),
        ];
        for k in kernel_sets.iter().flatten() {
            for (rl, h) in [
                (262_144usize, 1usize),
                (262_176, 1),
                (300_000, 2),
                (40, 20_000),
            ] {
                let a = vec![255u8; rl * h];
                let w = Win {
                    img: &a,
                    stride: rl,
                    tpl: &a,
                    mask: None,
                    rl,
                    h,
                };
                assert_eq!(
                    (k.dot_win)(&w),
                    65_025 * (rl * h) as u64,
                    "kernels={} rl={rl} h={h}",
                    k.level.name()
                );
            }
        }
    }
}
