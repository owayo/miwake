//! スコアの計算。すべての経路 (基準実装・直接計算・枝刈り) がここの関数でスコアを出す
//! (整数の画像の `exact` だけは式が無く、各経路が一致なら 1、不一致なら 0 をそのまま返す)。
//!
//! 整数の画像では、積和 P と窓の和 S・二乗和 Q を整数で求め、ここで決まった順の演算で `f64` にする。
//! IEEE 754 の四則と平方根は正しく丸められるので、どの CPU でも同じビット列になる。

use std::sync::atomic::{AtomicU64, Ordering};

use crate::metric::Metric;
use crate::select::Tie;

/// チャネルごとの値を持つ配列の容量。実際に照合するのは最大 3 チャネル (RGB。アルファは照合しない)。
pub(crate) const MAX_C: usize = 4;

/// テンプレートの統計 (整数の画像)。
#[derive(Clone, Debug)]
pub(crate) struct TStats {
    /// 照合するチャネルの数。
    pub c: usize,
    /// 照合する画素の数 (マスクの内側)。
    pub m: u64,
    /// チャネルごとの和。
    pub s: [u64; MAX_C],
    /// 二乗和の全チャネルの合計。
    pub q_total: u64,
    /// zncc の分母のテンプレート側 `Σ_c (m Q_c - S_c²)`。
    pub dt: i128,
    /// `dt` を `f64` にしたもの (毎回の変換を省く。値は `dt as f64` と同じ)。
    dt_f: f64,
    /// zncc と ccoeff の整数の計算が `i64` に収まるか。収まれば `i64` で計算する (結果は `i128` と同じ)。
    fits64: bool,
    /// サンプルの最大値 (255 か 65535)。
    pub max: u64,
}

impl TStats {
    pub(crate) fn new(c: usize, m: u64, s: [u64; MAX_C], q: [u64; MAX_C], max: u64) -> TStats {
        let mi = m as i128;
        let mut dt = 0i128;
        let mut q_total = 0u64;
        for k in 0..c {
            dt += mi * q[k] as i128 - (s[k] as i128) * (s[k] as i128);
            q_total += q[k];
        }
        // |A| ≤ 2·c·m²·max²、D_I ≤ c·m²·max² (窓の側は任意の値を取りうるものとして見積もる)
        let bound = (2 * c as u128)
            .checked_mul(m as u128 * m as u128)
            .and_then(|v| v.checked_mul(max as u128 * max as u128));
        let fits64 = bound.is_some_and(|b| b < (1u128 << 62));
        TStats {
            c,
            m,
            s,
            q_total,
            dt,
            dt_f: dt as f64,
            fits64,
            max,
        }
    }
}

/// zncc を整数の分子 `a` と分母の 2 つの因子から出す。窓の分散が 0 なら 0。
///
/// `di` と `dt` を固定すると `a` について単調なので、`a` の上限を渡せばスコアの上限になる。
/// [`corr_score`] はこれと同じ値を返す (試験で確かめる)。
#[cfg(test)]
fn zncc_from(a: i128, di: i128, dt: i128) -> f64 {
    if di <= 0 || dt <= 0 {
        return 0.0;
    }
    zncc_parts(a as f64, di as f64, dt as f64)
}

/// zncc の浮動小数の部分。演算の順は固定 (掛け算 → 平方根 → 割り算 → クランプ)。
#[inline]
fn zncc_parts(a: f64, di: f64, dt: f64) -> f64 {
    let den = (di * dt).sqrt();
    (a / den).clamp(-1.0, 1.0)
}

/// ncc を積和と二乗和から出す (整数の画像)。分母が 0 なら 0。
///
/// 整数の画像では積和が負にならないので 0〜1。上のクランプは丸めの誤差で 1 を超えた分を切るだけ。
#[inline]
fn ncc_from(p: u64, qi: u64, qt: u64) -> f64 {
    let den = ((qi as f64) * (qt as f64)).sqrt();
    if den == 0.0 {
        return 0.0;
    }
    (p as f64 / den).clamp(0.0, 1.0)
}

/// 積和の指標のスコア (整数の画像)。`s` はチャネルごとの窓の和、`q` は全チャネルの二乗和の合計。
///
/// zncc の分母の窓の側は `m·Q − Σ_c S_c²` (チャネルごとの `m·Q_c − S_c²` の和と同じ整数)。
#[inline]
pub(crate) fn corr_score(metric: Metric, p: u64, s: &[u64; MAX_C], q: u64, t: &TStats) -> f64 {
    let c = t.c;
    match metric {
        Metric::Zncc | Metric::Ccoeff => {
            // 整数の値は i64 でも i128 でも同じで、f64 への変換も同じ値になる
            let (a, di_pos, di) = if t.fits64 {
                let m = t.m as i64;
                let mut a = m * p as i64;
                let mut di = m * q as i64;
                for k in 0..c {
                    let sk = s[k] as i64;
                    a -= sk * t.s[k] as i64;
                    di -= sk * sk;
                }
                (a as f64, di > 0, di as f64)
            } else {
                let m = t.m as i128;
                let mut a = m * p as i128;
                let mut di = m * q as i128;
                for k in 0..c {
                    let sk = s[k] as i128;
                    a -= sk * t.s[k] as i128;
                    di -= sk * sk;
                }
                (a as f64, di > 0, di as f64)
            };
            if metric == Metric::Zncc {
                if !di_pos || t.dt <= 0 {
                    0.0
                } else {
                    zncc_parts(a, di, t.dt_f)
                }
            } else {
                a / t.m as f64
            }
        }
        Metric::Ncc => ncc_from(p, q, t.q_total),
        Metric::Ssd => ssd_from(p, q, t.q_total) as f64,
        Metric::SsdNormed => ssd_normed_from(ssd_from(p, q, t.q_total), q, t.q_total),
        Metric::Ccorr => p as f64,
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

/// 差の二乗和 `Q_I - 2P + Q_T` (整数)。
#[inline]
fn ssd_from(p: u64, qi: u64, qt: u64) -> u128 {
    (qi as u128 + qt as u128) - 2 * p as u128
}

/// `ssd / sqrt(Q_I Q_T)`。分母が 0 なら 1 (OpenCV と同じ)。
#[inline]
fn ssd_normed_from(ssd: u128, qi: u64, qt: u64) -> f64 {
    let den = ((qi as f64) * (qt as f64)).sqrt();
    if den == 0.0 {
        return 1.0;
    }
    ssd as f64 / den
}

/// 差の絶対値の指標のスコア (整数の画像)。
#[inline]
pub(crate) fn sad_score(metric: Metric, sad: u64, t: &TStats) -> f64 {
    match metric {
        Metric::Sad => sad as f64,
        Metric::SadNormed => 1.0 - sad as f64 / (t.max as f64 * t.m as f64 * t.c as f64),
        _ => unreachable!("not an absolute-difference metric"),
    }
}

/// `pixel` のスコア (整数の画像) `1 - diff / max`。`diff` は窓の中の要素の差の絶対値の最大、`max` は
/// サンプルの最大値 (255 か 65535)。どちらも `f64` に直してから (この変換は厳密) 割り、1 から引く。
#[inline]
pub(crate) fn pixel_score(diff: u64, max: u64) -> f64 {
    1.0 - diff as f64 / max as f64
}

/// 差の RMS の 3 倍 (整数の画像)。`ssd` は窓の中の、照合する要素の差の二乗和。二乗和と要素の数を `f64` に
/// 直してから割り、平方根を取り、3 を掛ける (演算の順は固定)。
#[inline]
fn rms3(ssd: u64, t: &TStats) -> f64 {
    3.0 * (ssd as f64 / (t.m * t.c as u64) as f64).sqrt()
}

/// `pixel_rms` のスコアの、RMS の側 `1 - 3√(Q/n) / L` (整数の画像)。二乗和について単調に減る
/// (同じ値が続くことはある)。探索の打ち切りの上限を、この値がキーに届く最大の二乗和として決める。
#[inline]
pub(crate) fn rms_side_score(ssd: u64, t: &TStats) -> f64 {
    1.0 - rms3(ssd, t) / t.max as f64
}

/// `pixel_rms` のスコア (整数の画像) `1 - min(D, 3√(Q/n)) / L`。`diff` (D) は要素の差の絶対値の最大、
/// `ssd` (Q) は差の二乗和、n は照合する要素の数、L はサンプルの最大値。
///
/// `D²n ≤ 9Q` なら、3√(Q/n) は D 以上なので、[`pixel_score`] をそのまま返す (整数で正確に比べるので、
/// このときは `pixel` と同じビット列になる)。そうでないときも D との小さいほうを取る。3√(Q/n) を
/// `f64` で計算すると、丸めで D をわずかに上回ることがあるため (`u16` の大きなテンプレート)。こうして、
/// どの入力でも [`pixel_score`] 以上になる。
///
/// 値は、[`pixel_score`] か [`rms_side_score`] のどちらかと同じビット列で、2 つの大きいほうを超えない
/// (`x ↦ 1 - x / L` は単調なので)。大きいほうと同じとは限らない。`D²n ≤ 9Q` で [`pixel_score`] を返す
/// ときに、`f64` で計算した 3√(Q/n) が丸めで D をわずかに下回り、[`rms_side_score`] のほうが大きく
/// なることがある (D = 203、Q = 82,418、n = 18 は等号で、3√(Q/n) は 202.99999999999997 になる)。
/// 探索の打ち切り (`engine` の `RmsLimits`) が使うのは、「大きいほうを超えない」だけ。
#[inline]
pub(crate) fn pixel_rms_score(diff: u64, ssd: u64, t: &TStats) -> f64 {
    let n = u128::from(t.m * t.c as u64);
    if u128::from(diff) * u128::from(diff) * n <= 9 * u128::from(ssd) {
        return pixel_score(diff, t.max);
    }
    1.0 - (diff as f64).min(rms3(ssd, t)) / t.max as f64
}

/// [`pixel_rms_score`] の `f32` の画像の版。`max_abs` は差の絶対値の最大、`ssd` は差の二乗和
/// ([`WStatsF`])。最大値は 1。差に NaN があると `max_abs` は正の無限大、`ssd` は NaN で、`min` は
/// NaN でないほうを返すので、`pixel` と同じ負の無限大になる。
#[inline]
pub(crate) fn pixel_rms_score_float(max_abs: f64, ssd: f64, t: &TStatsF) -> f64 {
    1.0 - max_abs.min(3.0 * (ssd / (t.m * t.c as f64)).sqrt())
}

/// `pixel` と `pixel_rms` でスコアが同じ位置の順を決める値 (整数の画像): 差の二乗の平均。`ssd` は窓の中の、照合する
/// 要素 (マスクの内側の画素の、照合するチャネル) の差の二乗和で、要素の数 (画素の数 × チャネルの数) と
/// 一緒に、割らずに持つ ([`Tie`])。
///
/// 二乗和は `u64` に収まる (画素数の上限 2²⁶ × 3 チャネル × 65535² < 2⁶⁰)。
#[inline]
pub(crate) fn mean_square(ssd: u64, t: &TStats) -> Tie {
    Tie {
        sum: ssd,
        count: t.m * t.c as u64,
    }
}

/// [`mean_square`] の `f32` の画像の版。`ssd` は [`WStatsF::ssd`] で、要素の数 (`f64`) で割った値を持つ。
/// NaN (画像かテンプレートに NaN や無限大がある) は正の無限大にして、どの有限の値よりも後ろにする。
/// 値は 0 以上なので、ビット列の大小が値の大小と同じになる ([`Tie::sum`])。
#[inline]
pub(crate) fn mean_square_float(ssd: f64, t: &TStatsF) -> Tie {
    let mean = ssd / (t.m * t.c as f64);
    let mean = if mean.is_nan() { f64::INFINITY } else { mean };
    Tie {
        // 二乗和が -0.0 になることはないが、符号のビットが立っていると順が崩れるので落とす
        sum: mean.abs().to_bits(),
        count: 1,
    }
}

/// テンプレートの統計 (`f32` の画像)。
#[derive(Clone, Debug)]
pub(crate) struct TStatsF {
    pub c: usize,
    pub m: f64,
    /// チャネルごとの平均。
    pub mean: [f64; MAX_C],
    /// 平均を引いた二乗和の合計。
    pub var_sum: f64,
    /// 二乗和の合計。
    pub q_total: f64,
}

/// `f32` の画像の 1 位置の統計。平均を先に引いて桁落ちを避ける。
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct WStatsF {
    /// 積和。
    pub p: f64,
    /// 平均を引いた積和 `Σ (I - μ_I)(T - μ_T)`。
    pub a: f64,
    /// 平均を引いた二乗和。
    pub var_sum: f64,
    /// 二乗和。
    pub q_total: f64,
    /// 差の二乗和。
    pub ssd: f64,
    /// 差の絶対値の和。
    pub sad: f64,
    /// 差の絶対値の最大。
    pub max_abs: f64,
}

/// `f32` の画像のスコア。
pub(crate) fn float_score(metric: Metric, w: &WStatsF, t: &TStatsF, tolerance: f64) -> f64 {
    match metric {
        Metric::Auto => unreachable!("auto metric must be resolved"),
        Metric::Pixel => 1.0 - w.max_abs,
        Metric::PixelRms => pixel_rms_score_float(w.max_abs, w.ssd, t),
        Metric::Zncc => {
            let den = (w.var_sum * t.var_sum).sqrt();
            if den > 0.0 && w.var_sum > 0.0 {
                (w.a / den).clamp(-1.0, 1.0)
            } else {
                0.0
            }
        }
        Metric::Ncc => {
            // 負の値を持つ画像では積和が負になりうる。符号はそのまま残し、丸めの誤差で
            // 理論上の範囲 (コーシー・シュワルツの不等式で -1〜1) を超えた分だけ切る
            let den = (w.q_total * t.q_total).sqrt();
            if den > 0.0 {
                (w.p / den).clamp(-1.0, 1.0)
            } else {
                0.0
            }
        }
        Metric::Ssd => w.ssd,
        Metric::SsdNormed => {
            let den = (w.q_total * t.q_total).sqrt();
            if den > 0.0 { w.ssd / den } else { 1.0 }
        }
        Metric::Ccorr => w.p,
        Metric::Ccoeff => w.a,
        Metric::Sad => w.sad,
        Metric::SadNormed => 1.0 - w.sad / (t.m * t.c as f64),
        Metric::Exact => {
            if w.max_abs <= tolerance {
                1.0
            } else {
                0.0
            }
        }
    }
}

/// 大きいほど良い向きにそろえた値 (キー)。小さいほど良い指標は符号を反転する。NaN は最悪にする。
#[inline]
pub(crate) fn key_of(metric: Metric, score: f64) -> f64 {
    if score.is_nan() {
        f64::NEG_INFINITY
    } else if metric.higher_is_better() {
        score
    } else {
        -score
    }
}

/// キーの順序を保つ `u64` への写像。
#[inline]
fn encode(v: f64) -> u64 {
    let b = v.to_bits();
    if b >> 63 == 1 { !b } else { b | (1 << 63) }
}

#[inline]
fn decode(e: u64) -> f64 {
    if e >> 63 == 1 {
        f64::from_bits(e & !(1 << 63))
    } else {
        f64::from_bits(!e)
    }
}

/// スレッド間で共有する暫定の最良のキー。負の値も正しく比べる。
pub(crate) struct AtomicKey(AtomicU64);

impl AtomicKey {
    pub(crate) fn new(v: f64) -> AtomicKey {
        AtomicKey(AtomicU64::new(encode(v)))
    }

    #[inline]
    pub(crate) fn load(&self) -> f64 {
        decode(self.0.load(Ordering::Relaxed))
    }

    #[inline]
    pub(crate) fn fetch_max(&self, v: f64) {
        self.0.fetch_max(encode(v), Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_key_orders_negative_values() {
        let k = AtomicKey::new(f64::NEG_INFINITY);
        for v in [-3.5, -0.0, -1e-300, 2.0, -7.0, 1.5] {
            k.fetch_max(v);
        }
        assert_eq!(k.load(), 2.0);
        let k = AtomicKey::new(-5.0);
        k.fetch_max(-6.0);
        assert_eq!(k.load(), -5.0);
        k.fetch_max(-4.25);
        assert_eq!(k.load(), -4.25);
    }

    /// `f32` の画像の同点を決める値は、二乗和を要素の数で割った値の順に並ぶ。NaN は正の無限大と同じに
    /// なり、どの有限の値よりも後ろ。符号のビットは落とす (-0.0 は 0 と同じ)。
    #[test]
    fn float_ties_order_by_value_and_put_nan_last() {
        let t = TStatsF {
            c: 3,
            m: 4.0,
            mean: [0.0; MAX_C],
            var_sum: 0.0,
            q_total: 0.0,
        };
        let tie = |ssd: f64| mean_square_float(ssd, &t);
        assert_eq!(tie(0.0), Tie::ZERO);
        assert_eq!(tie(-0.0), Tie::ZERO);
        assert_eq!(tie(6.0).sum, 0.5f64.to_bits());
        assert_eq!(tie(6.0).count, 1);
        let ordered = [0.0, 1e-300, 6.0, 12.0, 1e300, f64::INFINITY];
        for pair in ordered.windows(2) {
            assert_eq!(tie(pair[0]).cmp(&tie(pair[1])), std::cmp::Ordering::Less);
        }
        assert_eq!(tie(f64::NAN), tie(f64::INFINITY));
        assert_eq!(tie(f64::NAN).sum, f64::INFINITY.to_bits());
        // 整数の画像の値は、二乗和と要素の数をそのまま持つ
        let ints = TStats::new(3, 4, [0; MAX_C], [0; MAX_C], 255);
        let exact = mean_square(18, &ints);
        assert_eq!((exact.sum, exact.count), (18, 12));
    }

    /// `pixel_rms` のスコアは `1 - min(D, 3√(Q/n)) / L`。`D²n ≤ 9Q` なら `pixel` と同じビット列で、
    /// そうでなければ RMS の側の値。どちらの枝でも `pixel` のスコア以上になる。
    #[test]
    fn pixel_rms_score_takes_the_smaller_difference() {
        let stats = |m: u64, max: u64| TStats::new(1, m, [0; MAX_C], [0; MAX_C], max);
        let gray = stats(16, 255);
        // 等号 (D²n = 9Q): 9 要素で、1 要素だけ 5 違う。`pixel` と同じ
        let nine = stats(9, 255);
        assert_eq!(
            pixel_rms_score(5, 25, &nine).to_bits(),
            pixel_score(5, 255).to_bits()
        );
        // D²n < 9Q: 16 要素がすべて 4 違う (RMS は 4 で、その 3 倍は最大の差より大きい)。`pixel` と同じ
        assert_eq!(
            pixel_rms_score(4, 256, &gray).to_bits(),
            pixel_score(4, 255).to_bits()
        );
        // D²n > 9Q: 16 要素のうち 1 要素だけ 12 違う。RMS は 3 で、有効な差は 9
        assert_eq!(
            pixel_rms_score(12, 144, &gray).to_bits(),
            (1.0f64 - 9.0 / 255.0).to_bits()
        );
        assert_eq!(
            rms_side_score(144, &gray).to_bits(),
            (1.0f64 - 9.0 / 255.0).to_bits()
        );
        // 既定のしきい値 0.95 の境: 1 要素だけ 17 違うと、3√(289/16) = 12.75 でちょうど 0.95。
        // もう 1 要素が 1 違うと、届かない
        assert_eq!(pixel_rms_score(17, 289, &gray), 0.95);
        assert!(pixel_rms_score(17, 290, &gray) < 0.95);
        assert_eq!(pixel_rms_score(0, 0, &gray), 1.0);
        // 要素が 9 個以下なら、いつも `pixel` と同じ (Q ≥ D² なので D²n ≤ 9Q)
        for n in 1..=9u64 {
            for diff in [0u64, 1, 12, 13, 255] {
                // 二乗和が最小 (1 要素だけ違う) でも、最大 (全要素が違う) でも
                for ssd in [diff * diff, diff * diff * n] {
                    assert_eq!(
                        pixel_rms_score(diff, ssd, &stats(n, 255)).to_bits(),
                        pixel_score(diff, 255).to_bits(),
                        "n={n} diff={diff} ssd={ssd}"
                    );
                }
            }
        }
        // どの組でも、`pixel` のスコア以上で、`pixel` か RMS の側のどちらかの値になる (だから、2 つの
        // 大きいほうを超えない。探索の打ち切りは、これに頼る)
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        for _ in 0..20_000 {
            let (m, max) = (1 + next(300), if next(2) == 0 { 255 } else { 65_535 });
            let t = stats(m, max);
            let diff = next(max + 1);
            // 二乗和は、D² (1 要素だけ違う) から D²m (全要素が違う) まで
            let ssd = diff * diff * (1 + next(m));
            let score = pixel_rms_score(diff, ssd, &t);
            let (pixel, rms) = (pixel_score(diff, max), rms_side_score(ssd, &t));
            assert!(score >= pixel, "m={m} diff={diff} ssd={ssd}");
            assert!(
                score == pixel || score == rms,
                "m={m} diff={diff} ssd={ssd}"
            );
        }
        // 等号 (D²n = 9Q) の丸め: 18 要素のうち 2 要素が 203 違う。`f64` で計算した 3√(Q/n) は D のすぐ下の
        // 値になり、RMS の側のスコアのほうが大きくなるが、整数で比べて `pixel` のスコアを返す
        let eighteen = stats(18, 255);
        assert_eq!(203 * 203 * 18, 9 * 82_418);
        assert!(rms3(82_418, &eighteen) < 203.0);
        assert!(rms_side_score(82_418, &eighteen) > pixel_score(203, 255));
        assert_eq!(
            pixel_rms_score(203, 82_418, &eighteen).to_bits(),
            pixel_score(203, 255).to_bits()
        );
        // 丸めの境: 整数の比較では RMS の側 (D²n > 9Q) だが、`f64` で計算した 3√(Q/n) は D のすぐ上の
        // 値になる。D との小さいほうを取るので、`pixel` と同じスコアになる (下回らない)
        let (n, diff) = ((1u64 << 25) - 1, 65_527u64);
        let ssd = (diff * diff * n - 4) / 9;
        assert!(u128::from(diff * diff) * u128::from(n) > 9 * u128::from(ssd));
        let big = stats(n, 65_535);
        assert!(rms3(ssd, &big) > diff as f64);
        assert_eq!(
            pixel_rms_score(diff, ssd, &big).to_bits(),
            pixel_score(diff, 65_535).to_bits()
        );
    }

    /// `f32` の画像の `pixel_rms`。最大値は 1 で、公称の範囲の外の値も切り詰めない。差に NaN があれば、
    /// `pixel` と同じ負の無限大。
    #[test]
    fn pixel_rms_score_float_follows_the_same_formula() {
        let t = TStatsF {
            c: 1,
            m: 16.0,
            mean: [0.0; MAX_C],
            var_sum: 0.0,
            q_total: 0.0,
        };
        // 1 要素だけ 0.5 違う: RMS は 0.125、有効な差は 0.375
        assert_eq!(pixel_rms_score_float(0.5, 0.25, &t), 1.0 - 0.375);
        // 全要素が 0.25 違う: RMS の 3 倍 (0.75) より最大の差 (0.25) が小さい
        assert_eq!(pixel_rms_score_float(0.25, 1.0, &t), 0.75);
        // 範囲の外: 1 要素だけ 8 違う (有効な差は 6)。スコアは負になる
        assert_eq!(pixel_rms_score_float(8.0, 64.0, &t), 1.0 - 6.0);
        assert_eq!(pixel_rms_score_float(0.0, 0.0, &t), 1.0);
        // 差に NaN がある窓は、最大の差が正の無限大、二乗和が NaN になる
        assert_eq!(
            pixel_rms_score_float(f64::INFINITY, f64::NAN, &t),
            f64::NEG_INFINITY
        );
        assert_eq!(
            pixel_rms_score_float(f64::INFINITY, f64::INFINITY, &t),
            f64::NEG_INFINITY
        );
    }

    #[test]
    fn zncc_is_monotone_in_numerator() {
        let (di, dt) = (12_345i128, 67_890i128);
        let mut prev = f64::NEG_INFINITY;
        for a in -30_000i128..30_000 {
            let s = zncc_from(a, di, dt);
            assert!(s >= prev);
            prev = s;
        }
    }

    /// i64 の速い経路が、i128 の定義 (`zncc_from`) と同じビット列を返す。
    #[test]
    fn fast_path_matches_i128_definition() {
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        for _ in 0..20_000 {
            let c = 1 + next(3) as usize;
            let m = 1 + next(5000);
            let max = if next(2) == 0 { 255 } else { 65_535 };
            let mut ts = [0u64; MAX_C];
            let mut tq = [0u64; MAX_C];
            let mut s = [0u64; MAX_C];
            let mut q = [0u64; MAX_C];
            for k in 0..c {
                // 和と二乗和が実際に取りうる組 (二乗和 ≥ 和² / m) を作る
                ts[k] = next(max * m + 1);
                tq[k] = ts[k] * ts[k] / m + next(max * ts[k] + 1);
                s[k] = next(max * m + 1);
                q[k] = s[k] * s[k] / m + next(max * s[k] + 1);
            }
            let t = TStats::new(c, m, ts, tq, max);
            let p = next(max * max * m * c as u64 + 1);
            let (mi, mut a, mut di) = (m as i128, 0i128, 0i128);
            a += mi * p as i128;
            for k in 0..c {
                a -= s[k] as i128 * ts[k] as i128;
                di += mi * q[k] as i128 - (s[k] as i128) * (s[k] as i128);
            }
            let want = zncc_from(a, di, t.dt);
            let qt: u64 = q.iter().sum();
            let got = corr_score(Metric::Zncc, p, &s, qt, &t);
            assert_eq!(got.to_bits(), want.to_bits(), "c={c} m={m} p={p}");
            let got = corr_score(Metric::Ccoeff, p, &s, qt, &t);
            assert_eq!(got.to_bits(), (a as f64 / m as f64).to_bits());
        }
    }
}
