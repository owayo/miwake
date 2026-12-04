//! 階調の操作。レベル補正、ガンマ、明るさとコントラスト、トーンカーブ、自動レベル、
//! コントラストの引き伸ばし、反転、2 値化、ポスタリゼーション、対応表。
//!
//! 値は 0〜1 に正規化して扱う。整数の画像は、`f64` のスカラ計算で対応表 (`u8` は 256、
//! `u16` は 65536 の項目) を作って当てるので、結果は OS・CPU・スレッド数によらずビット単位で
//! 同じになる。べき乗と三角関数は `libm` で計算し、整数に直すときは最近接 (ちょうど半分は
//! 切り上げ) に丸めて 0〜最大値に収める。`f32` の画像は値ごとに同じ式を `f64` で計算し、
//! 範囲外の値の扱いは関数ごとに書く。
//!
//! 対象のチャネルは [`Channels`] で選ぶ (既定は色のチャネルで、アルファは変えない)。
//! 乗算済みの画像は、いったん非乗算に戻してから当て、乗算済みに戻す。

use std::f64::consts::PI;

use miwake_core::{Error, Image, ImageBuf, Result, SampleType};

use crate::pixel::{self, IntSample, Sample};
use crate::{Channels, color, stats};

/// レベル補正の値 ([`levels`])。すべて 0〜1 に正規化した値。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Levels {
    /// 入力の黒点。これ以下は出力の黒点になる。
    pub black: f64,
    /// 入力の白点。これ以上は出力の白点になる。`black` より大きいこと。
    pub white: f64,
    /// ガンマ (正)。1 より大きいと中間調が明るくなる。
    pub gamma: f64,
    /// 出力の黒点。
    pub out_black: f64,
    /// 出力の白点。`out_black` より小さくてもよい (反転する)。
    pub out_white: f64,
}

impl Default for Levels {
    /// 何も変えない値 (0, 1, 1, 0, 1)。
    fn default() -> Levels {
        Levels {
            black: 0.0,
            white: 1.0,
            gamma: 1.0,
            out_black: 0.0,
            out_white: 1.0,
        }
    }
}

/// レベル補正 (ImageMagick の `-level` に出力の範囲を足したもの)。
///
/// `t = clamp((v - black) / (white - black), 0, 1)`、`v' = t^(1/gamma) × (out_white - out_black) + out_black`。
/// `white > black`、`gamma > 0` でなければエラー。`f32` の画像では、`[black, white]` の外の値は
/// 端に寄る (式の `clamp` による)。
pub fn levels(img: &Image, p: &Levels, ch: Channels) -> Result<Image> {
    let f = levels_curve(p)?;
    apply(img, ch, f)
}

/// レベル補正の式を作る。
fn levels_curve(p: &Levels) -> Result<impl Fn(f64) -> f64 + Sync + Send + Copy + use<>> {
    let Levels {
        black,
        white,
        gamma,
        out_black,
        out_white,
    } = *p;
    if ![black, white, gamma, out_black, out_white]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(Error::invalid(format!(
            "levels values must be finite (got {p:?})"
        )));
    }
    if white <= black {
        return Err(Error::invalid(format!(
            "levels white point ({white}) must be greater than the black point ({black})"
        )));
    }
    if gamma <= 0.0 {
        return Err(Error::invalid(format!(
            "levels gamma must be positive (got {gamma})"
        )));
    }
    let range = white - black;
    let exponent = 1.0 / gamma;
    Ok(move |v: f64| {
        let t = ((v - black) / range).clamp(0.0, 1.0);
        let t = if gamma == 1.0 {
            t
        } else {
            libm::pow(t, exponent)
        };
        // 両端 (t = 0, 1) でちょうど out_black、out_white になる形で補間する
        out_black * (1.0 - t) + out_white * t
    })
}

/// ガンマ補正。`v' = v^(1/g)`。`g > 0` でなければエラー。
///
/// `g > 1` で明るくなる。`f32` の負の値は符号を保って `-(-v)^(1/g)`、1 を超える値も
/// そのまま式に通す。
pub fn gamma(img: &Image, g: f64, ch: Channels) -> Result<Image> {
    if !(g.is_finite() && g > 0.0) {
        return Err(Error::invalid(format!(
            "gamma must be a finite positive number (got {g})"
        )));
    }
    let exponent = 1.0 / g;
    apply(img, ch, move |v: f64| {
        if g == 1.0 {
            v
        } else if v < 0.0 {
            -libm::pow(-v, exponent)
        } else {
            libm::pow(v, exponent)
        }
    })
}

/// 明るさとコントラスト (ImageMagick の `-brightness-contrast` と同じ式)。
///
/// 引数は -1〜1 (ImageMagick の百分率を 100 で割ったもの)。
/// `slope = tan(π × (contrast + 1) / 4)` (負なら 0、`contrast = 0` ならちょうど 1)、
/// `intercept = brightness + ((1 - brightness) / 2) × (1 - slope)`、`v' = slope × v + intercept`。
/// 範囲外の引数はエラー。`f32` の画像では結果を 0〜1 に収めない。
pub fn brightness_contrast(
    img: &Image,
    brightness: f64,
    contrast: f64,
    ch: Channels,
) -> Result<Image> {
    for (name, v) in [("brightness", brightness), ("contrast", contrast)] {
        if !(-1.0..=1.0).contains(&v) {
            return Err(Error::invalid(format!(
                "{name} must be between -1 and 1 (got {v})"
            )));
        }
    }
    let slope = if contrast == 0.0 {
        1.0
    } else {
        libm::tan(PI * (contrast + 1.0) / 4.0).max(0.0)
    };
    let intercept = brightness + ((1.0 - brightness) / 2.0) * (1.0 - slope);
    apply(img, ch, move |v: f64| slope * v + intercept)
}

/// トーンカーブ。点 `(x, y)` を通る単調な 3 次の曲線 (Fritsch–Carlson の単調 3 次補間)。
///
/// 点は x で並べ替えて使う。2 点以上が要り、x の重複や有限でない値はエラー。点が単調なら
/// 曲線も単調で、行き過ぎない。最初の点より左と最後の点より右は、端の y で平らに延ばす
/// (`f32` の範囲外の値も同じ)。2 点なら直線になる。
pub fn curves(img: &Image, points: &[(f64, f64)], ch: Channels) -> Result<Image> {
    let curve = MonotoneCubic::new(points)?;
    apply(img, ch, move |v: f64| curve.eval(v))
}

/// 単調 3 次補間 (Fritsch–Carlson)。
#[derive(Clone, Debug)]
struct MonotoneCubic {
    xs: Vec<f64>,
    ys: Vec<f64>,
    /// 各点での傾き。
    ms: Vec<f64>,
}

impl MonotoneCubic {
    fn new(points: &[(f64, f64)]) -> Result<MonotoneCubic> {
        if points.len() < 2 {
            return Err(Error::invalid(format!(
                "curves needs at least 2 points (got {})",
                points.len()
            )));
        }
        if let Some(p) = points
            .iter()
            .find(|(x, y)| !x.is_finite() || !y.is_finite())
        {
            return Err(Error::invalid(format!(
                "curve points must be finite (got {p:?})"
            )));
        }
        let mut pts = points.to_vec();
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        if let Some(w) = pts.windows(2).find(|w| w[0].0 == w[1].0) {
            return Err(Error::invalid(format!(
                "curve points have a duplicate x ({})",
                w[0].0
            )));
        }
        let xs: Vec<f64> = pts.iter().map(|p| p.0).collect();
        let ys: Vec<f64> = pts.iter().map(|p| p.1).collect();
        let n = xs.len();
        // 各区間の傾き
        let d: Vec<f64> = (0..n - 1)
            .map(|k| (ys[k + 1] - ys[k]) / (xs[k + 1] - xs[k]))
            .collect();
        // 端は片側の傾き、内側は両側の平均 (符号が変わる点と平らな点は 0)
        let mut ms = vec![0.0; n];
        ms[0] = d[0];
        ms[n - 1] = d[n - 2];
        for k in 1..n - 1 {
            ms[k] = if d[k - 1] * d[k] <= 0.0 {
                0.0
            } else {
                (d[k - 1] + d[k]) / 2.0
            };
        }
        // 行き過ぎないよう傾きを抑える
        for k in 0..n - 1 {
            if d[k] == 0.0 {
                ms[k] = 0.0;
                ms[k + 1] = 0.0;
                continue;
            }
            let a = ms[k] / d[k];
            let b = ms[k + 1] / d[k];
            let s = a * a + b * b;
            if s > 9.0 {
                let tau = 3.0 / s.sqrt();
                ms[k] = tau * a * d[k];
                ms[k + 1] = tau * b * d[k];
            }
        }
        Ok(MonotoneCubic { xs, ys, ms })
    }

    fn eval(&self, x: f64) -> f64 {
        let n = self.xs.len();
        if x.is_nan() {
            return x;
        }
        if x <= self.xs[0] {
            return self.ys[0];
        }
        if x >= self.xs[n - 1] {
            return self.ys[n - 1];
        }
        let k = self.xs.partition_point(|&v| v <= x) - 1;
        let h = self.xs[k + 1] - self.xs[k];
        let t = (x - self.xs[k]) / h;
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        h00 * self.ys[k] + h10 * h * self.ms[k] + h01 * self.ys[k + 1] + h11 * h * self.ms[k + 1]
    }
}

/// 自動レベル。対象のチャネルをまとめた最小値と最大値を 0 と 1 に引き伸ばす
/// ([`contrast_stretch`] の `black = white = 0` と同じ)。
///
/// すべての対象チャネルに同じ変換を当てるので、色の釣り合いを保つ。最小値と最大値が
/// 同じ (一様な画像) なら何もしない。`f32` の画像では有限の値だけから最小値と最大値を決める。
pub fn auto_level(img: &Image, ch: Channels) -> Result<Image> {
    contrast_stretch(img, 0.0, 0.0, ch)
}

/// コントラストの引き伸ばし (ImageMagick の `-contrast-stretch`)。
///
/// 対象のチャネルをまとめた 1 つのヒストグラムから、黒点 (下から数えた割合が `black` を
/// 超える最初の値) と白点 (上から数えた割合が `white` を超える最初の値) を決め、その間を
/// 0〜1 に引き伸ばす (外は端に寄る)。すべての対象チャネルに同じ変換を当てる。
/// 整数の画像は `round((v - 黒点) × max / (白点 - 黒点))` を整数の差から計算するので、
/// ちょうど半分も正しく切り上がる。`black` と `white` は割合 (0〜1) で、どちらも 0 以上、
/// 和が 1 未満でなければエラー。黒点と白点が一致したら何もしない。`f32` の画像では
/// 有限の値を並べた順位で決め、[`levels`] と同じ式で引き伸ばす。
pub fn contrast_stretch(img: &Image, black: f64, white: f64, ch: Channels) -> Result<Image> {
    let valid = |v: f64| v.is_finite() && v >= 0.0;
    if !(valid(black) && valid(white) && black + white < 1.0) {
        return Err(Error::invalid(format!(
            "contrast stretch fractions must be non-negative and sum to less than 1 \
             (got black {black}, white {white})"
        )));
    }
    let mask = ch.mask_for(img.layout())?;
    let straight = color::unpremultiply(img)?;
    let out = match straight.sample_type() {
        SampleType::U8 => stretch_int::<u8>(&straight, mask, black, white)?,
        SampleType::U16 => stretch_int::<u16>(&straight, mask, black, white)?,
        SampleType::F32 => stretch_f32(&straight, mask, black, white)?,
    };
    match out {
        Some(out) => restore_premultiplied(img, out),
        None => Ok(img.clone()),
    }
}

/// [`contrast_stretch`] の `black = 0.02`、`white = 0.01` (ImageMagick の `-normalize` と同じ)。
pub fn normalize(img: &Image, ch: Channels) -> Result<Image> {
    contrast_stretch(img, 0.02, 0.01, ch)
}

/// 整数の画像を引き伸ばす。黒点と白点が一致すれば `None`。
fn stretch_int<T: IntSample>(
    img: &Image,
    mask: u8,
    black: f64,
    white: f64,
) -> Result<Option<Image>> {
    let Some((lo, hi)) =
        stretch_points_int::<T>(img, mask, black, white).filter(|(lo, hi)| hi > lo)
    else {
        return Ok(None);
    };
    let max = T::MAX;
    let range = (hi - lo) as f64;
    let table: Vec<T> = (0..=max)
        .map(|v| {
            let q = if v <= lo {
                0
            } else if v >= hi {
                max
            } else {
                // 分子は整数で正確。割り算の丸めは 1 回だけなので、ちょうど半分も正しく扱える
                (((v - lo) as u64 * max as u64) as f64 / range + 0.5).floor() as u32
            };
            T::from_u32(q.min(max))
        })
        .collect();
    map_samples::<T>(img, mask, |v| table[v.get() as usize]).map(Some)
}

/// `f32` の画像を引き伸ばす。黒点と白点が一致すれば `None`。
fn stretch_f32(img: &Image, mask: u8, black: f64, white: f64) -> Result<Option<Image>> {
    let Some((lo, hi)) = stretch_points_f32(img, mask, black, white).filter(|(lo, hi)| hi > lo)
    else {
        return Ok(None);
    };
    let f = levels_curve(&Levels {
        black: lo,
        white: hi,
        ..Levels::default()
    })?;
    map_channels(img, mask, &f).map(Some)
}

/// 対象のチャネルをまとめた度数から、黒点と白点 (値) を決める。
fn stretch_points_int<T: IntSample>(
    img: &Image,
    mask: u8,
    black: f64,
    white: f64,
) -> Option<(u32, u32)> {
    let per_channel = stats::value_counts::<T>(img);
    let mut counts = vec![0u64; T::MAX as usize + 1];
    for (c, h) in per_channel.iter().enumerate() {
        if (mask >> c) & 1 == 1 {
            for (t, k) in counts.iter_mut().zip(h) {
                *t += k;
            }
        }
    }
    let total: u64 = counts.iter().sum();
    if total == 0 {
        return None;
    }
    let limit_low = black * total as f64;
    let limit_high = white * total as f64;
    let mut seen = 0u64;
    let lo = counts.iter().position(|&k| {
        seen += k;
        seen as f64 > limit_low
    })?;
    let mut seen = 0u64;
    let hi = counts.iter().rposition(|&k| {
        seen += k;
        seen as f64 > limit_high
    })?;
    Some((lo as u32, hi as u32))
}

/// 対象のチャネルの有限の値を並べた順位から、黒点と白点を決める。値が無ければ `None`。
fn stretch_points_f32(img: &Image, mask: u8, black: f64, white: f64) -> Option<(f64, f64)> {
    let n = img.channels();
    let mut values: Vec<f32> = Vec::new();
    for y in 0..img.height() {
        let row: &[f32] = pixel::cast(img.row(y));
        for p in row.chunks_exact(n) {
            for (c, &v) in p.iter().enumerate() {
                if (mask >> c) & 1 == 1 && v.is_finite() {
                    values.push(v);
                }
            }
        }
    }
    let len = values.len();
    if len == 0 {
        return None;
    }
    // 下から数えた割合が black を超える最初の値は、昇順で floor(black × len) 番目
    let k_low = ((black * len as f64).floor() as usize).min(len - 1);
    let k_high = len - 1 - ((white * len as f64).floor() as usize).min(len - 1);
    let lo = *values.select_nth_unstable_by(k_low, f32::total_cmp).1;
    let hi = *values.select_nth_unstable_by(k_high, f32::total_cmp).1;
    Some((lo as f64, hi as f64))
}

/// 反転。`v' = 1 - v` (整数は `max - v`)。`f32` の範囲外の値もそのまま式に通す。
pub fn invert(img: &Image, ch: Channels) -> Result<Image> {
    apply(img, ch, |v: f64| 1.0 - v)
}

/// 2 値化。`v > value` なら最大値 (`f32` は 1)、それ以外は 0。`value` は正規化した値で、
/// 有限でなければエラー。
pub fn threshold(img: &Image, value: f64, ch: Channels) -> Result<Image> {
    if !value.is_finite() {
        return Err(Error::invalid(format!(
            "threshold must be finite (got {value})"
        )));
    }
    apply(img, ch, move |v: f64| if v > value { 1.0 } else { 0.0 })
}

/// ポスタリゼーション。各チャネルを `levels` 段に減らす。
///
/// `q = round(v × (L - 1)) / (L - 1)` (ちょうど半分は切り上げ)。`levels` は 2 以上で
/// なければエラー。`f32` の画像では、先に値を 0〜1 に収める。
pub fn posterize(img: &Image, levels: u32, ch: Channels) -> Result<Image> {
    if levels < 2 {
        return Err(Error::invalid(format!(
            "posterize needs at least 2 levels (got {levels})"
        )));
    }
    let steps = (levels - 1) as f64;
    apply(img, ch, move |v: f64| {
        (v.clamp(0.0, 1.0) * steps + 0.5).floor() / steps
    })
}

/// 対応表を当てる。
///
/// `table` は 0〜1 を等間隔に標本化した出力の値 (正規化した値) で、長さは 2 以上。間は
/// 線形補間する。0 より小さい入力と 1 より大きい入力 (`f32` の範囲外の値) は端の値になる。
/// 有限でない値を含む表はエラー。
pub fn lut(img: &Image, table: &[f64], ch: Channels) -> Result<Image> {
    if table.len() < 2 {
        return Err(Error::invalid(format!(
            "lookup table needs at least 2 entries (got {})",
            table.len()
        )));
    }
    if let Some(v) = table.iter().find(|v| !v.is_finite()) {
        return Err(Error::invalid(format!(
            "lookup table values must be finite (got {v})"
        )));
    }
    let table = table.to_vec();
    let last = table.len() - 1;
    apply(img, ch, move |v: f64| {
        if v.is_nan() {
            return v;
        }
        let pos = v.clamp(0.0, 1.0) * last as f64;
        let i = (pos.floor() as usize).min(last - 1);
        let frac = pos - i as f64;
        table[i] + (table[i + 1] - table[i]) * frac
    })
}

/// `u8` の画像に、256 項目の対応表をそのまま引く。`u8` でない画像はエラー。
pub fn lut_u8(img: &Image, table: &[u8; 256], ch: Channels) -> Result<Image> {
    if img.sample_type() != SampleType::U8 {
        return Err(Error::unsupported(format!(
            "lut_u8 needs a u8 image (got {})",
            img.sample_type().name()
        )));
    }
    let mask = ch.mask_for(img.layout())?;
    let straight = color::unpremultiply(img)?;
    let out = map_samples::<u8>(&straight, mask, |v| table[v as usize])?;
    restore_premultiplied(img, out)
}

/// 対象のチャネルに `f` (正規化した値 → 正規化した値) を当てる。
fn apply<F: Fn(f64) -> f64 + Sync>(img: &Image, ch: Channels, f: F) -> Result<Image> {
    let mask = ch.mask_for(img.layout())?;
    let straight = color::unpremultiply(img)?;
    let out = map_channels(&straight, mask, &f)?;
    restore_premultiplied(img, out)
}

/// 入力が乗算済みだったなら、結果を乗算済みに戻す。
fn restore_premultiplied(original: &Image, out: Image) -> Result<Image> {
    if original.format().premultiplied && original.layout().has_alpha() {
        color::premultiply(&out)
    } else {
        Ok(out)
    }
}

/// マスクのチャネルに `f` を当てる。整数は対応表を作って引く。
fn map_channels<F: Fn(f64) -> f64 + Sync>(img: &Image, mask: u8, f: &F) -> Result<Image> {
    match img.sample_type() {
        SampleType::U8 => {
            let table = build_table::<u8>(f);
            map_samples::<u8>(img, mask, |v| table[v as usize])
        }
        SampleType::U16 => {
            let table = build_table::<u16>(f);
            map_samples::<u16>(img, mask, |v| table[v as usize])
        }
        SampleType::F32 => map_samples::<f32>(img, mask, |v| f(v as f64) as f32),
    }
}

/// すべての値について `f` を計算した対応表を作る。
fn build_table<T: IntSample>(f: &impl Fn(f64) -> f64) -> Vec<T> {
    (0..=T::MAX)
        .map(|v| T::from_unit(f(T::from_u32(v).unit())))
        .collect()
}

/// マスクのチャネルのサンプルを `g` で写す。ほかのチャネルはそのまま。
fn map_samples<T: Sample>(img: &Image, mask: u8, g: impl Fn(T) -> T + Sync) -> Result<Image> {
    let n = img.channels();
    let mut buf = ImageBuf::new(img.width(), img.height(), img.format())?;
    let every = mask == pixel::all_bits(img.layout());
    let selected: Vec<bool> = (0..n).map(|c| (mask >> c) & 1 == 1).collect();
    pixel::map_rows::<T, T, _>(img, &mut buf, |s, d| {
        if every {
            for (o, &v) in d.iter_mut().zip(s) {
                *o = g(v);
            }
        } else {
            for (o, p) in d.chunks_exact_mut(n).zip(s.chunks_exact(n)) {
                for c in 0..n {
                    o[c] = if selected[c] { g(p[c]) } else { p[c] };
                }
            }
        }
    });
    Ok(buf.into_image().inherit_metadata(img))
}

#[cfg(test)]
mod tests {
    use miwake_core::{Layout, PixelFormat};
    use proptest::prelude::*;

    use super::*;
    use crate::testutil::{self, bytes, noise_u8, values_f32, values_u16};

    fn ramp() -> Image {
        Image::from_fn_u8(256, 1, Layout::Gray, |x, _, _| x as u8).unwrap()
    }

    fn gray(values: &[u8]) -> Image {
        Image::from_packed(
            values.len() as u32,
            1,
            PixelFormat::new(SampleType::U8, Layout::Gray),
            values,
        )
        .unwrap()
    }

    #[test]
    fn identities() {
        let img = noise_u8(31, 17, Layout::Rgba, 3);
        let all = Channels::All;
        assert!(
            levels(&img, &Levels::default(), all)
                .unwrap()
                .same_pixels(&img)
        );
        assert!(gamma(&img, 1.0, all).unwrap().same_pixels(&img));
        assert!(
            brightness_contrast(&img, 0.0, 0.0, all)
                .unwrap()
                .same_pixels(&img)
        );
        assert!(
            curves(&img, &[(0.0, 0.0), (1.0, 1.0)], all)
                .unwrap()
                .same_pixels(&img)
        );
        assert!(
            invert(&invert(&img, all).unwrap(), all)
                .unwrap()
                .same_pixels(&img)
        );
        assert!(posterize(&img, 256, all).unwrap().same_pixels(&img));
        let table: Vec<f64> = (0..256).map(|v| v as f64 / 255.0).collect();
        assert!(lut(&img, &table, all).unwrap().same_pixels(&img));
        let id: [u8; 256] = std::array::from_fn(|i| i as u8);
        assert!(lut_u8(&img, &id, all).unwrap().same_pixels(&img));
        let u = testutil::noise_u16(13, 9, Layout::Bgr, 4);
        assert!(levels(&u, &Levels::default(), all).unwrap().same_pixels(&u));
        assert!(
            invert(&invert(&u, all).unwrap(), all)
                .unwrap()
                .same_pixels(&u)
        );
        let f = testutil::from_fn_f32(8, 8, Layout::GrayA, |x, y, c| {
            (x * 8 + y + c as u32) as f32 / 128.0
        });
        assert!(levels(&f, &Levels::default(), all).unwrap().same_pixels(&f));
        assert!(
            invert(&invert(&f, all).unwrap(), all)
                .unwrap()
                .same_pixels(&f)
        );
    }

    #[test]
    fn levels_exact_values() {
        let p = Levels {
            black: 0.2,
            white: 0.6,
            gamma: 2.0,
            out_black: 0.1,
            out_white: 0.9,
        };
        let out = bytes(&levels(&ramp(), &p, Channels::Color).unwrap());
        for v in 0..256usize {
            // 実装と同じ順に計算する
            let t = ((v as f64 / 255.0 - 0.2) / (0.6 - 0.2)).clamp(0.0, 1.0);
            let y = libm::pow(t, 1.0 / 2.0) * (0.9 - 0.1) + 0.1;
            assert_eq!(out[v], pixel::quantize(y, 255) as u8, "v = {v}");
        }
        assert_eq!(out[0], 26);
        assert_eq!(out[255], 230);
        assert!(
            levels(
                &ramp(),
                &Levels {
                    white: 0.2,
                    black: 0.2,
                    ..Levels::default()
                },
                Channels::Color
            )
            .is_err()
        );
        assert!(
            levels(
                &ramp(),
                &Levels {
                    gamma: 0.0,
                    ..Levels::default()
                },
                Channels::Color
            )
            .is_err()
        );
        assert!(
            levels(
                &ramp(),
                &Levels {
                    black: f64::NAN,
                    ..Levels::default()
                },
                Channels::Color
            )
            .is_err()
        );
        // out_white < out_black は反転になる
        let inv = levels(
            &ramp(),
            &Levels {
                out_black: 1.0,
                out_white: 0.0,
                ..Levels::default()
            },
            Channels::Color,
        )
        .unwrap();
        assert!(inv.same_pixels(&invert(&ramp(), Channels::Color).unwrap()));
    }

    #[test]
    fn gamma_and_brightness_contrast() {
        let g = bytes(&gamma(&gray(&[0, 64, 128, 255]), 2.0, Channels::Color).unwrap());
        assert_eq!(g, [0, 128, 181, 255]);
        assert!(gamma(&ramp(), 0.0, Channels::Color).is_err());
        assert!(gamma(&ramp(), f64::INFINITY, Channels::Color).is_err());
        let f = testutil::from_fn_f32(2, 1, Layout::Gray, |x, _, _| [-0.25, 4.0][x as usize]);
        assert_eq!(
            values_f32(&gamma(&f, 2.0, Channels::Color).unwrap()),
            [-0.5, 2.0]
        );
        // 明るさだけなら値を足すのと同じ
        let b =
            bytes(&brightness_contrast(&gray(&[0, 100, 250]), 0.2, 0.0, Channels::Color).unwrap());
        assert_eq!(b, [51, 151, 255]);
        // コントラストを上げると 0.5 を中心に傾きが tan(3π/8) になる
        let slope = libm::tan(PI * (0.5 + 1.0) / 4.0);
        let intercept = 0.0 + ((1.0 - 0.0) / 2.0) * (1.0 - slope);
        let c = bytes(
            &brightness_contrast(&gray(&[0, 100, 128, 200, 255]), 0.0, 0.5, Channels::Color)
                .unwrap(),
        );
        let want: Vec<u8> = [0.0f64, 100.0, 128.0, 200.0, 255.0]
            .iter()
            .map(|v| pixel::quantize(slope * (v / 255.0) + intercept, 255) as u8)
            .collect();
        assert_eq!(c, want);
        assert_eq!(c[0], 0);
        assert_eq!(c[4], 255);
        // コントラスト -1 は灰色一色
        let flat = bytes(&brightness_contrast(&ramp(), 0.0, -1.0, Channels::Color).unwrap());
        assert!(flat.iter().all(|&v| v == 128));
        assert!(brightness_contrast(&ramp(), 1.5, 0.0, Channels::Color).is_err());
        assert!(brightness_contrast(&ramp(), 0.0, f64::NAN, Channels::Color).is_err());
    }

    #[test]
    fn curves_pass_through_points_and_stay_monotone() {
        let pts = [(1.0, 1.0), (0.0, 0.0), (0.25, 0.5), (0.5, 0.6)];
        let out = bytes(&curves(&ramp(), &pts, Channels::Color).unwrap());
        assert_eq!(out[0], 0);
        assert_eq!(out[255], 255);
        // x = 0.25 は 63.75 なので、64 番の値は 0.5 の近く
        assert!((out[64] as i32 - 128).abs() <= 1, "{}", out[64]);
        assert!(out.windows(2).all(|w| w[0] <= w[1]));
        // 範囲の外は端の値で平らに延ばす
        let inner = bytes(&curves(&ramp(), &[(0.25, 0.2), (0.75, 0.9)], Channels::Color).unwrap());
        assert!(inner[..64].iter().all(|&v| v == 51));
        assert!(inner[192..].iter().all(|&v| v == 230));
        // 2 点なら直線
        let line = bytes(&curves(&ramp(), &[(0.0, 1.0), (1.0, 0.0)], Channels::Color).unwrap());
        assert_eq!(line, bytes(&invert(&ramp(), Channels::Color).unwrap()));
        assert!(curves(&ramp(), &[(0.5, 0.5)], Channels::Color).is_err());
        assert!(curves(&ramp(), &[(0.5, 0.5), (0.5, 0.7)], Channels::Color).is_err());
        assert!(
            curves(
                &ramp(),
                &[(0.0, 0.0), (1.0, f64::INFINITY)],
                Channels::Color
            )
            .is_err()
        );
        // 平らな区間は平らのまま (行き過ぎない)
        let c = MonotoneCubic::new(&[(0.0, 0.0), (0.4, 0.5), (0.6, 0.5), (1.0, 1.0)]).unwrap();
        for i in 0..=100 {
            let x = 0.4 + 0.2 * i as f64 / 100.0;
            assert!((c.eval(x) - 0.5).abs() < 1e-12);
        }
    }

    #[test]
    fn stretch_uses_one_histogram_for_all_channels() {
        // R は 50〜100、G は 100〜150。まとめた最小 50 と最大 150 を 0 と 255 にする
        let img = Image::from_fn_u8(51, 1, Layout::Rgb, |x, _, c| match c {
            0 => 50 + x as u8,
            1 => 100 + x as u8,
            _ => 100,
        })
        .unwrap();
        let out = auto_level(&img, Channels::Color).unwrap();
        let px = bytes(&out);
        assert_eq!(&px[..3], &[0, 128, 128]);
        assert_eq!(&px[150..153], &[128, 255, 128]);
        // 一様な画像は変えない
        let flat = gray(&[7; 10]);
        assert!(
            auto_level(&flat, Channels::Color)
                .unwrap()
                .same_pixels(&flat)
        );
        assert!(
            normalize(&flat, Channels::Color)
                .unwrap()
                .same_pixels(&flat)
        );
        // 割合で端を切る: 100 画素の 0〜99 で black 0.1 なら 10、white 0.2 なら 79
        let values: Vec<u8> = (0..100).collect();
        let img = gray(&values);
        let out = bytes(&contrast_stretch(&img, 0.1, 0.2, Channels::Color).unwrap());
        assert_eq!(out[10], 0);
        assert_eq!(out[79], 255);
        assert_eq!(out[5], 0);
        assert_eq!(out[90], 255);
        assert_eq!(out[30], ((20.0 * 255.0) / 69.0f64 + 0.5).floor() as u8);
        // ちょうど半分は切り上げる: 黒点 50、白点 150 で 60 は 25.5 → 26
        let tie = bytes(&auto_level(&gray(&[50, 60, 150]), Channels::Color).unwrap());
        assert_eq!(tie, [0, 26, 255]);
        assert!(contrast_stretch(&img, 0.5, 0.5, Channels::Color).is_err());
        assert!(contrast_stretch(&img, -0.1, 0.0, Channels::Color).is_err());
        // f32 も順位で同じ点を選ぶ
        let f = testutil::from_fn_f32(100, 1, Layout::Gray, |x, _, _| x as f32 / 99.0);
        let out = values_f32(&contrast_stretch(&f, 0.1, 0.2, Channels::Color).unwrap());
        assert_eq!(out[10], 0.0);
        assert_eq!(out[79], 1.0);
        let f = testutil::from_fn_f32(3, 1, Layout::Gray, |x, _, _| {
            [0.2, f32::INFINITY, 0.6][x as usize]
        });
        let out = values_f32(&auto_level(&f, Channels::Color).unwrap());
        assert_eq!(out, [0.0, 1.0, 1.0]);
    }

    #[test]
    fn threshold_posterize_lut() {
        let t = bytes(&threshold(&gray(&[0, 127, 128, 255]), 0.5, Channels::Color).unwrap());
        assert_eq!(t, [0, 0, 255, 255]);
        assert!(threshold(&ramp(), f64::NAN, Channels::Color).is_err());
        let p = bytes(
            &posterize(
                &gray(&[0, 42, 43, 127, 128, 212, 213, 255]),
                4,
                Channels::Color,
            )
            .unwrap(),
        );
        assert_eq!(p, [0, 0, 85, 85, 170, 170, 255, 255]);
        assert!(posterize(&ramp(), 1, Channels::Color).is_err());
        let l = bytes(&lut(&gray(&[0, 64, 128, 255]), &[1.0, 0.0, 1.0], Channels::Color).unwrap());
        assert_eq!(l, [255, 127, 1, 255]);
        assert!(lut(&ramp(), &[0.5], Channels::Color).is_err());
        assert!(lut(&ramp(), &[0.5, f64::NAN], Channels::Color).is_err());
        let f = testutil::from_fn_f32(3, 1, Layout::Gray, |x, _, _| [-1.0, 0.25, 2.0][x as usize]);
        assert_eq!(
            values_f32(&lut(&f, &[0.0, 0.5], Channels::Color).unwrap()),
            [0.0, 0.125, 0.5]
        );
        let mut table = [0u8; 256];
        table[7] = 99;
        assert_eq!(
            bytes(&lut_u8(&gray(&[7, 8]), &table, Channels::Color).unwrap()),
            [99, 0]
        );
        let u = testutil::noise_u16(2, 2, Layout::Gray, 1);
        assert!(matches!(
            lut_u8(&u, &table, Channels::Color),
            Err(Error::UnsupportedFormat(_))
        ));
    }

    #[test]
    fn channels_select_what_changes() {
        let img = Image::from_fn_u8(2, 1, Layout::Bgra, |x, _, c| (x * 10 + c as u32 * 50) as u8)
            .unwrap();
        let src = bytes(&img);
        let r = bytes(&invert(&img, Channels::parse("r").unwrap()).unwrap());
        for (i, (&a, &b)) in src.iter().zip(&r).enumerate() {
            // BGR の赤はメモリで 2 番
            assert_eq!(b, if i % 4 == 2 { 255 - a } else { a });
        }
        let color = bytes(&invert(&img, Channels::Color).unwrap());
        assert_eq!(color[3], src[3]);
        assert_eq!(color[0], 255 - src[0]);
        let alpha = bytes(&invert(&img, Channels::Alpha).unwrap());
        assert_eq!(&alpha[..3], &src[..3]);
        assert_eq!(alpha[3], 255 - src[3]);
        assert!(invert(&gray(&[1]), Channels::Alpha).is_err());
        assert!(invert(&gray(&[1]), Channels::parse("r").unwrap()).is_err());
        assert!(invert(&gray(&[1]), Channels::Mask(0b10)).is_err());
        let view = testutil::strided(&img);
        assert!(
            invert(&view, Channels::All)
                .unwrap()
                .same_pixels(&invert(&img, Channels::All).unwrap())
        );
    }

    #[test]
    fn premultiplied_images_are_processed_straight() {
        let straight = Image::from_fn_u8(3, 1, Layout::GrayA, |x, _, c| {
            [[200, 128], [50, 255], [90, 0]][x as usize][c]
        })
        .unwrap();
        let pm = color::premultiply(&straight).unwrap();
        let out = invert(&pm, Channels::Color).unwrap();
        assert!(out.format().premultiplied);
        let back = color::unpremultiply(&out).unwrap();
        // 非乗算 (200 は乗算で 100 になり、戻すと 199) で反転してから乗算し直す。アルファ 0 の色は 0
        assert_eq!(bytes(&back), [56, 128, 205, 255, 0, 0]);
        // 何も変えない操作は乗算済みのまま変わらない
        let same = levels(&pm, &Levels::default(), Channels::All).unwrap();
        assert!(same.same_pixels(&pm));
    }

    #[test]
    fn u16_and_f32_values() {
        let u = testutil::from_fn_u16(3, 1, Layout::Gray, |x, _, _| [0, 32768, 65535][x as usize]);
        assert_eq!(
            values_u16(&invert(&u, Channels::Color).unwrap()),
            [65535, 32767, 0]
        );
        assert_eq!(
            values_u16(&threshold(&u, 0.5, Channels::Color).unwrap()),
            [0, 65535, 65535]
        );
        let g = values_u16(&gamma(&u, 2.0, Channels::Color).unwrap());
        assert_eq!(
            g[1],
            pixel::quantize(libm::pow(32768.0 / 65535.0, 0.5), 65535) as u16
        );
        let f = testutil::from_fn_f32(3, 1, Layout::Gray, |x, _, _| [0.0, 0.5, 1.5][x as usize]);
        assert_eq!(
            values_f32(&invert(&f, Channels::Color).unwrap()),
            [1.0, 0.5, -0.5]
        );
        assert_eq!(
            values_f32(&brightness_contrast(&f, 0.5, 0.0, Channels::Color).unwrap()),
            [0.5, 1.0, 2.0]
        );
        assert_eq!(
            values_f32(&posterize(&f, 3, Channels::Color).unwrap()),
            [0.0, 0.5, 1.0]
        );
    }

    #[test]
    fn large_results_do_not_depend_on_threads() {
        let img = noise_u8(1000, 1000, Layout::Rgba, 9);
        testutil::assert_thread_invariant(|| {
            curves(&img, &[(0.0, 0.1), (0.3, 0.5), (1.0, 0.9)], Channels::Color).unwrap()
        });
        testutil::assert_thread_invariant(|| normalize(&img, Channels::All).unwrap());
        let u = testutil::noise_u16(1000, 1000, Layout::Gray, 10);
        testutil::assert_thread_invariant(|| gamma(&u, 2.2, Channels::Color).unwrap());
    }

    proptest! {
        #[test]
        fn tone_tables_are_monotone(
            black in 0.0f64..0.5,
            span in 0.01f64..0.5,
            g in 0.1f64..5.0,
            ys in proptest::collection::vec(0.0f64..1.0, 2..6),
        ) {
            let ramp16 = testutil::from_fn_u16(65535, 1, Layout::Gray, |x, _, _| x as u16);
            let p = Levels { black, white: black + span, gamma: g, out_black: 0.0, out_white: 1.0 };
            let out = values_u16(&levels(&ramp16, &p, Channels::Color).unwrap());
            prop_assert!(out.windows(2).all(|w| w[0] <= w[1]));
            let out = bytes(&gamma(&ramp(), g, Channels::Color).unwrap());
            prop_assert!(out.windows(2).all(|w| w[0] <= w[1]));
            // 単調に増える点なら、曲線も対応表も単調
            let mut sorted = ys.clone();
            sorted.sort_by(f64::total_cmp);
            let pts: Vec<(f64, f64)> = sorted
                .iter()
                .enumerate()
                .map(|(i, &y)| (i as f64 / (sorted.len() - 1) as f64, y))
                .collect();
            let out = bytes(&curves(&ramp(), &pts, Channels::Color).unwrap());
            prop_assert!(out.windows(2).all(|w| w[0] <= w[1]));
            let out = bytes(&lut(&ramp(), &sorted, Channels::Color).unwrap());
            prop_assert!(out.windows(2).all(|w| w[0] <= w[1]));
        }
    }
}
