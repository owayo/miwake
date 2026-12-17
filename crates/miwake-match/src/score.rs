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
        Metric::Auto | Metric::Pixel | Metric::Sad | Metric::SadNormed | Metric::Exact => {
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

/// `pixel` でスコアが同じ位置の順を決める値 (整数の画像): 差の二乗の平均。`ssd` は窓の中の、照合する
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
