//! 階調の操作。レベル補正、ガンマ、明るさとコントラスト、トーンカーブ、自動レベル、
//! コントラストの引き伸ばし、反転、2 値化、ポスタリゼーション、対応表。
//!
//! 値は 0〜1 に正規化して扱う。整数の画像では `f64` で対応表 (`u8` は 256 項目、`u16` は
//! 65,536 項目) を作る。自動レベル、引き伸ばし、ガンマ補正などで対象の `u16` サンプルが
//! 65,536 個未満なら、表と同じ式を各サンプルに直接当てる。
//! 整数の反転と 2 値化では、対応表を使わずにビット反転と比較で求める。
//! いずれの結果も OS・CPU・スレッド数によらずビット単位で
//! 同じになる。べき乗などは `libm` と同じ丸め結果にし、整数に直すときは最近接 (ちょうど半分は
//! 切り上げ) に丸めて 0〜最大値に収める。`f32` の画像は値ごとに同じ式を `f64` で計算し、
//! 範囲外の値の扱いは関数ごとに書く。
//!
//! 対象のチャネルは [`Channels`] で選ぶ (既定は色のチャネルで、アルファは変えない)。
//! 乗算済みの画像は、いったん非乗算に戻してから当て、乗算済みに戻す。

use miwake_core::{Error, Image, ImageBuf, Result, SampleType};

use crate::pixel::{self, IntSample, SampleMath};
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
/// `t = clamp((v - black) / (white - black), 0, 1)`、`s = t^(1/gamma)`、
/// `v' = out_black × (1 - s) + out_white × s`。`s` が 0 と 1 の端では、ちょうど `out_black` と
/// `out_white` になる。`white > black`、`gamma > 0` でなければエラー。`f32` の画像では、
/// `[black, white]` の外の値は端に寄る (式の `clamp` による)。
pub fn levels(img: &Image, p: &Levels, ch: Channels) -> Result<Image> {
    let f = levels_curve(p)?;
    if img.sample_type() == SampleType::F32 && p.gamma != 1.0 && p.gamma >= 0.25 {
        let range = p.white - p.black;
        return apply_power(
            img,
            ch,
            1.0 / p.gamma,
            |v| ((v - p.black) / range).clamp(0.0, 1.0),
            |_, s| lerp(p.out_black, p.out_white, s),
        );
    }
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
        let s = if gamma == 1.0 {
            t
        } else {
            libm::pow(t, exponent)
        };
        lerp(out_black, out_white, s)
    })
}

/// `a` から `b` への線形補間 (`t` は 0〜1)。
///
/// 両端 (`t = 0`、`t = 1`) でちょうど `a`、`b` になり、`t` について単調で、`a` と `b` の
/// 間から出ない (C++ の `std::lerp` と同じ作り)。`a` と `b` は有限であること。
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    if (a <= 0.0 && b >= 0.0) || (a >= 0.0 && b <= 0.0) {
        // 2 つの積は t について同じ向きに動くので、和も単調。端では片方が 0 になる
        return t * b + (1.0 - t) * a;
    }
    if t == 1.0 {
        return b;
    }
    let x = a + t * (b - a);
    // 丸めで b を越えないようにする
    if b > a { x.min(b) } else { x.max(b) }
}

/// ガンマ補正。`v' = v^(1/g)`。`g > 0` でなければエラー。
///
/// `g > 1` で明るくなる。`f32` の負の値は符号を保って `-(-v)^(1/g)`、1 を超える値も
/// そのまま式に通す。
pub fn gamma(img: &Image, g: f64, ch: Channels) -> Result<Image> {
    let f = gamma_curve(g)?;
    if img.sample_type() == SampleType::F32 && g != 1.0 && g >= 0.25 {
        return apply_power(
            img,
            ch,
            1.0 / g,
            |v| if v < 0.0 { -v } else { v },
            |v, s| if v < 0.0 { -s } else { s },
        );
    }
    apply(img, ch, f)
}

/// f32 では階調ごとの表を作れないので、累乗とその後の処理をまとめて丸める。
fn apply_power(
    img: &Image,
    ch: Channels,
    exponent: f64,
    base: impl Fn(f64) -> f64 + Sync,
    post: impl Fn(f64, f64) -> f64 + Sync,
) -> Result<Image> {
    on_straight(img, ch, |straight, mask| {
        let n = straight.channels();
        let every = mask == pixel::all_bits(straight.layout());
        let mut buf = ImageBuf::new_like(straight);
        pixel::map_rows::<f32, f32, _>(straight, &mut buf, |s, d| {
            crate::power::map(
                s,
                d,
                exponent,
                |_, v| base(v as f64),
                |i, v, power| {
                    if every || mask & (1 << (i % n)) != 0 {
                        power.round(|p| post(v as f64, p) as f32)
                    } else {
                        v
                    }
                },
            )
        });
        Ok(Some(buf.into_image().inherit_metadata(straight)))
    })
}

fn gamma_curve(g: f64) -> Result<impl Fn(f64) -> f64> {
    if !(g.is_finite() && g > 0.0) {
        return Err(Error::invalid(format!(
            "gamma must be a finite positive number (got {g})"
        )));
    }
    let exponent = 1.0 / g;
    Ok(move |v: f64| {
        if g == 1.0 {
            v
        } else if v < 0.0 {
            -libm::pow(-v, exponent)
        } else {
            libm::pow(v, exponent)
        }
    })
}

/// 明るさとコントラスト (ImageMagick 7.1.2-36 の `BrightnessContrastImage`、つまり
/// `-brightness-contrast` と同じ式)。
///
/// 引数は -1〜1 (ImageMagick の百分率を 100 で割ったもの)。傾きは、コントラストが負なら
/// `slope = 1 + contrast` (-1 で 0)、0 以上なら `slope = 1 / (1 - contrast)`。`1 - contrast` が
/// 1e-14 (百分率では ImageMagick の `MagickEpsilon` の 1e-12) より小さければ、ImageMagick の
/// `MagickSafeReciprocal` と同じく `slope = 1e14` にする (コントラスト 1 はこれ)。ImageMagick は
/// `intercept = (brightness - 0.5) × slope + 0.5` として `v' = slope × v + intercept` を当てる。
/// ここでは同じ式を、傾きが大きくても桁が落ちない `v' = slope × (v - (0.5 - brightness)) + 0.5` の順に
/// 計算する。明るさにも傾きが掛かるので、`v = 0.5 - brightness` はどのコントラストでも 0.5 になり、
/// コントラスト -1 では明るさによらず一様に 0.5 になる。`contrast = 0` なら `v' = v + brightness`
/// (明るさを足すだけ。既定の `(0, 0)` は何も変えない)。
///
/// 引数は渡された `f64` の値のまま使い、上の順に `f64` で計算する。整数の画像は `v = k / 最大値` とし、
/// `floor(v' × 最大値 + 0.5)` を 0〜最大値に収める (最近接で、ちょうど半分は切り上げ。ImageMagick の
/// HDRI でない版の `ClampToQuantum` と同じ丸め方)。`f32` の画像では収めない (HDRI 版と同じ)。
/// 10 進の手計算でちょうど半分になる値は、`f64` の引数と計算の誤差で 1 小さくなることがある
/// (`u8` の 15 を明るさ 0・コントラスト -0.6 で変えると、手計算は 82.5 で 83 になるが、`f64` の -0.6 は
/// -3/5 よりわずかに大きいので 82 になる。ImageMagick の Q16 版は内部の丸めで 83 を返す)。
/// 範囲外の引数はエラー。
pub fn brightness_contrast(
    img: &Image,
    brightness: f64,
    contrast: f64,
    ch: Channels,
) -> Result<Image> {
    apply(img, ch, brightness_contrast_curve(brightness, contrast)?)
}

fn brightness_contrast_curve(brightness: f64, contrast: f64) -> Result<impl Fn(f64) -> f64> {
    for (name, v) in [("brightness", brightness), ("contrast", contrast)] {
        if !(-1.0..=1.0).contains(&v) {
            return Err(Error::invalid(format!(
                "{name} must be between -1 and 1 (got {v})"
            )));
        }
    }
    let slope = brightness_contrast_slope(contrast);
    let pivot = 0.5 - brightness;
    Ok(move |v: f64| {
        if contrast == 0.0 {
            v + brightness
        } else {
            slope * (v - pivot) + 0.5
        }
    })
}

/// [`brightness_contrast`] の傾き (ImageMagick の `BrightnessContrastImage` の `slope` と同じ)。
fn brightness_contrast_slope(contrast: f64) -> f64 {
    if contrast < 0.0 {
        1.0 + contrast
    } else if 1.0 - contrast < 1e-14 {
        // 100 × MagickSafeReciprocal(100 - 100 × contrast)。差が MagickEpsilon 未満なら逆数を 1e12 とする
        1e14
    } else {
        1.0 / (1.0 - contrast)
    }
}

/// トーンカーブ。点 `(x, y)` を通る単調な 3 次の曲線 (Fritsch–Carlson の単調 3 次補間)。
///
/// 点は x で並べ替えて使う。2 点以上が要り、x の重複や有限でない値、隣り合う点の傾きが
/// 有限にならない組 (x が近すぎる、離れすぎている) はエラー。各区間の曲線は両端の点の y の
/// 間から出ないので、点が単調なら曲線も単調で、行き過ぎない。両端の傾きが区間の傾きと同じ
/// 区間は直線 (2 点なら全体が直線) で、点の上ではちょうど点の y になる。最初の点より左と
/// 最後の点より右は、端の y で平らに延ばす (`f32` の範囲外の値も同じ)。
pub fn curves(img: &Image, points: &[(f64, f64)], ch: Channels) -> Result<Image> {
    apply(img, ch, cubic_curve(points)?)
}

fn cubic_curve(points: &[(f64, f64)]) -> Result<impl Fn(f64) -> f64> {
    let curve = MonotoneCubic::new(points)?;
    Ok(move |v| curve.eval(v))
}

/// 単調 3 次補間 (Fritsch–Carlson)。
///
/// 区間ごとに、両端の点での傾きを区間の傾き (y の差 / x の差) で割った値 `(α, β)` を持つ。
/// どちらも 0 以上で、半径 3 の円に収めてあるので、曲線は区間の両端の y の間から出ない。
/// 比で持つので、傾きがどれほど急でも途中の値があふれない。
#[derive(Clone, Debug)]
struct MonotoneCubic {
    xs: Vec<f64>,
    ys: Vec<f64>,
    /// 区間ごとの `(α, β)`。
    shape: Vec<(f64, f64)>,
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
        // 区間の傾き。x の差か傾きが有限でなければ、曲線を作れない
        let mut d = Vec::with_capacity(n - 1);
        for k in 0..n - 1 {
            let h = xs[k + 1] - xs[k];
            let slope = (ys[k + 1] - ys[k]) / h;
            if !(h.is_finite() && slope.is_finite()) {
                return Err(Error::invalid(format!(
                    "curve points {:?} and {:?} are too close together or too far apart",
                    pts[k],
                    pts[k + 1]
                )));
            }
            d.push(slope);
        }
        // 点での傾き: 端は片側の区間の傾き (比は 1)、内側は両側の区間の傾きの平均で、
        // 向きが変わる点と平らな点は 0。比は傾きの差が極端だと +∞ にあふれうる
        let same_way = |a: f64, b: f64| a != 0.0 && b != 0.0 && (a > 0.0) == (b > 0.0);
        let mut shape: Vec<(f64, f64)> = (0..n - 1)
            .map(|k| {
                if d[k] == 0.0 {
                    return (0.0, 0.0);
                }
                let alpha = if k == 0 {
                    1.0
                } else if same_way(d[k - 1], d[k]) {
                    (d[k - 1] / d[k] + 1.0) / 2.0
                } else {
                    0.0
                };
                let beta = if k == n - 2 {
                    1.0
                } else if same_way(d[k], d[k + 1]) {
                    (1.0 + d[k + 1] / d[k]) / 2.0
                } else {
                    0.0
                };
                (alpha, beta)
            })
            .collect();
        // 行き過ぎないよう、(α, β) を半径 3 の円に寄せる。点の傾きは隣の区間と共有なので、
        // 縮めた傾きは隣の区間の比にも同じ割合で効かせる (傾きを書き換えていく元の手順と同じ)
        for k in 0..n - 1 {
            // あふれた比は、2 乗の和があふれない大きな有限の値として扱う
            let alpha = shape[k].0.min(f64::MAX / 2.0);
            let beta = shape[k].1.min(f64::MAX / 2.0);
            let r = libm::hypot(alpha, beta);
            if r > 3.0 {
                let tau = 3.0 / r;
                shape[k] = (alpha * tau, beta * tau);
                if k > 0 {
                    shape[k - 1].1 *= tau;
                }
                if k + 1 < n - 1 {
                    shape[k + 1].0 *= tau;
                }
            }
        }
        Ok(MonotoneCubic { xs, ys, shape })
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
        let t = (x - self.xs[k]) / (self.xs[k + 1] - self.xs[k]);
        let (alpha, beta) = self.shape[k];
        let s = if alpha == 1.0 && beta == 1.0 {
            // 両端の傾きが区間の傾きと同じなら直線
            t
        } else {
            // エルミート補間を、区間の y の差に対する割合 (0〜1) で表したもの
            let t2 = t * t;
            let t3 = t2 * t;
            let h01 = 3.0 * t2 - 2.0 * t3;
            let h10 = t3 - 2.0 * t2 + t;
            let h11 = t3 - t2;
            (h01 + alpha * h10 + beta * h11).clamp(0.0, 1.0)
        };
        lerp(self.ys[k], self.ys[k + 1], s)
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
/// 対象のチャネルの値をまとめて、黒点 (下から数えた割合が `black` を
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
    on_straight(img, ch, |straight, mask| match straight.sample_type() {
        SampleType::U8 => Ok(stretch_int::<u8>(straight, mask, black, white)),
        SampleType::U16 => Ok(stretch_int::<u16>(straight, mask, black, white)),
        SampleType::F32 => stretch_f32(straight, mask, black, white),
    })
}

/// [`contrast_stretch`] の `black = 0.02`、`white = 0.01` (ImageMagick の `-normalize` と同じ)。
pub fn normalize(img: &Image, ch: Channels) -> Result<Image> {
    contrast_stretch(img, 0.02, 0.01, ch)
}

/// 整数の画像を引き伸ばす。黒点と白点が一致すれば `None`。
fn stretch_int<T: IntSample + Ord>(img: &Image, mask: u8, black: f64, white: f64) -> Option<Image> {
    let (lo, hi) = stretch_points_int::<T>(img, mask, black, white).filter(|(lo, hi)| hi > lo)?;
    let range = (hi - lo) as f64;
    // 差と積は f64 で正確に表せる整数。割り算の後に from_raw で丸め、範囲外は端に寄せる。
    let stretch = |v: u32| T::from_raw((v as f64 - lo as f64) * T::MAX as f64 / range);
    if small_u16::<T>(img, mask) {
        return Some(map_samples::<T>(img, mask, |v| stretch(v.get())));
    }
    let table: Vec<T> = (0..=T::MAX).map(stretch).collect();
    Some(map_samples::<T>(img, mask, |v| table[v.get() as usize]))
}

/// 対象のサンプルが 16 ビットの全階調より少ないか。選択しないアルファなどは数えない。
fn small_u16<T: IntSample>(img: &Image, mask: u8) -> bool {
    T::MAX == u16::MAX as u32 && img.pixel_count() * u64::from(mask.count_ones()) < 65_536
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
    Ok(Some(map_channels(img, mask, &f)))
}

/// 黒点と白点を決めるため、切り出した画像でも各行の対象チャネルだけをたどる。
fn for_each_stretch_sample<T: SampleMath>(img: &Image, mask: u8, mut visit: impl FnMut(T)) {
    let n = img.channels();
    let every = mask == pixel::all_bits(img.layout());
    for y in 0..img.height() {
        let row: &[T] = pixel::cast(img.row(y));
        if every {
            for &v in row {
                visit(v);
            }
        } else {
            for p in row.chunks_exact(n) {
                for (c, &v) in p.iter().enumerate() {
                    if (mask >> c) & 1 == 1 {
                        visit(v);
                    }
                }
            }
        }
    }
}

/// 整数の黒点と白点。両端を切らないときは、度数表を作らずに最小値と最大値を求める。
fn stretch_points_int<T: IntSample + Ord>(
    img: &Image,
    mask: u8,
    black: f64,
    white: f64,
) -> Option<(u32, u32)> {
    if black == 0.0 && white == 0.0 {
        let (mut lo, mut hi) = (T::MAX, 0);
        for_each_stretch_sample(img, mask, |v: T| {
            let v = v.get();
            lo = lo.min(v);
            hi = hi.max(v);
        });
        return (lo <= hi).then_some((lo, hi));
    }
    if small_u16::<T>(img, mask) {
        // 対象だけを集め、度数の累計が指定の割合を超える最初の値を順位で選ぶ。
        let len = img.pixel_count() as usize * mask.count_ones() as usize;
        let mut values = Vec::with_capacity(len);
        for_each_stretch_sample(img, mask, |v: T| values.push(v));
        let (lo, hi) = stretch_ranks(&mut values, black, white, T::cmp)?;
        return Some((lo.get(), hi.get()));
    }
    // 最初の対象チャネルの度数表に足し込む。グレーなら表をそのまま使える。
    let mut selected = stats::value_counts::<T>(img)
        .into_iter()
        .enumerate()
        .filter_map(|(c, counts)| ((mask >> c) & 1 == 1).then_some(counts));
    let mut counts = selected.next()?;
    for h in selected {
        for (t, k) in counts.iter_mut().zip(h) {
            *t += k;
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
    if black == 0.0 && white == 0.0 {
        // 順位で選ぶ場合と同じく、-0.0 を +0.0 より小さい値として扱う。
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for_each_stretch_sample(img, mask, |v: f32| {
            if v.is_finite() {
                if v.total_cmp(&lo).is_lt() {
                    lo = v;
                }
                if v.total_cmp(&hi).is_gt() {
                    hi = v;
                }
            }
        });
        return lo.is_finite().then_some((lo as f64, hi as f64));
    }
    let mut values = Vec::new();
    for_each_stretch_sample(img, mask, |v: f32| {
        if v.is_finite() {
            values.push(v);
        }
    });
    let (lo, hi) = stretch_ranks(&mut values, black, white, f32::total_cmp)?;
    Some((lo as f64, hi as f64))
}

fn stretch_ranks<T: Copy>(
    values: &mut [T],
    black: f64,
    white: f64,
    cmp: impl Fn(&T, &T) -> std::cmp::Ordering + Copy,
) -> Option<(T, T)> {
    let len = values.len();
    if len == 0 {
        return None;
    }
    // 下から数えた割合が black を超える最初の値は、昇順で floor(black × len) 番目
    let k_low = ((black * len as f64).floor() as usize).min(len - 1);
    let k_high = len - 1 - ((white * len as f64).floor() as usize).min(len - 1);
    let lo = *values.select_nth_unstable_by(k_low, cmp).1;
    let hi = *values.select_nth_unstable_by(k_high, cmp).1;
    Some((lo, hi))
}

/// 反転。`v' = 1 - v` (整数は `max - v`)。`f32` の範囲外の値もそのまま式に通す。
pub fn invert(img: &Image, ch: Channels) -> Result<Image> {
    on_straight(img, ch, |img, mask| {
        Ok(Some(match img.sample_type() {
            SampleType::U8 => map_integer::<u8>(img, mask, |v| !v),
            SampleType::U16 => map_integer::<u16>(img, mask, |v| !v),
            SampleType::F32 => map_samples::<f32>(img, mask, |v| invert_value(v as f64) as f32),
        }))
    })
}

fn invert_value(v: f64) -> f64 {
    1.0 - v
}

/// 2 値化。`v > value` なら最大値 (`f32` は 1)、それ以外は 0。`value` は正規化した値で、
/// 有限でなければエラー。
pub fn threshold(img: &Image, value: f64, ch: Channels) -> Result<Image> {
    let curve = threshold_curve(value)?;
    on_straight(img, ch, |img, mask| {
        Ok(Some(match img.sample_type() {
            SampleType::U8 => threshold_integer::<u8>(img, mask, value),
            SampleType::U16 => threshold_integer::<u16>(img, mask, value),
            SampleType::F32 => map_samples::<f32>(img, mask, |v| curve(v as f64) as f32),
        }))
    })
}

/// 最大値になる最初の階調を探す。境界での丸めを対応表とそろえるため、
/// `value × max` から逆算せず、各候補を同じ式で正規化して比べる。
fn threshold_integer<T: IntSample + PartialOrd>(img: &Image, mask: u8, value: f64) -> Image {
    let (mut lo, mut hi) = (0, T::MAX + 1);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if T::from_u32(mid).unit() > value {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let zero = T::from_u32(0);
    if lo > T::MAX {
        return map_integer(img, mask, |_| zero);
    }
    let cut = T::from_u32(lo);
    map_integer(img, mask, |v| T::from_u32(u32::from(v >= cut) * T::MAX))
}

/// 反転と 2 値化は表を引かず、連続する整数の列に直接演算する。
/// 一部のチャネルだけを変える場合は選択用のビット列を 1 行分作り、各行で使い回す。
fn map_integer<T: IntSample>(img: &Image, mask: u8, op: impl Fn(T) -> T + Sync) -> Image {
    let mut buf = ImageBuf::new_like(img);
    if mask == pixel::all_bits(img.layout()) {
        pixel::map_rows::<T, T, _>(img, &mut buf, |s, d| {
            for (o, &v) in d.iter_mut().zip(s) {
                *o = op(v);
            }
        });
    } else {
        let pattern: Vec<T> = (0..img.channels())
            .map(|c| T::from_u32(if mask & (1 << c) != 0 { T::MAX } else { 0 }))
            .collect();
        let row = pattern.repeat(img.width() as usize);
        pixel::map_rows::<T, T, _>(img, &mut buf, |s, d| {
            for ((o, &v), &m) in d.iter_mut().zip(s).zip(&row) {
                *o = T::from_u32((op(v).get() & m.get()) | (v.get() & !m.get()));
            }
        });
    }
    buf.into_image().inherit_metadata(img)
}

fn threshold_curve(value: f64) -> Result<impl Fn(f64) -> f64> {
    if !value.is_finite() {
        return Err(Error::invalid(format!(
            "threshold must be finite (got {value})"
        )));
    }
    Ok(move |v| if v > value { 1.0 } else { 0.0 })
}

/// ポスタリゼーション。各チャネルを `levels` 段に減らす。
///
/// `q = round(v × (L - 1)) / (L - 1)` (ちょうど半分は切り上げ)。`levels` は 2 以上で
/// なければエラー。`f32` の画像では、先に値を 0〜1 に収める。
pub fn posterize(img: &Image, levels: u32, ch: Channels) -> Result<Image> {
    apply(img, ch, posterize_curve(levels)?)
}

fn posterize_curve(levels: u32) -> Result<impl Fn(f64) -> f64> {
    if levels < 2 {
        return Err(Error::invalid(format!(
            "posterize needs at least 2 levels (got {levels})"
        )));
    }
    /// 2^52。これ以上の大きさの `f64` は、隣どうしの間隔が 1 以上になる。
    const TWO52: f64 = (1u64 << 52) as f64;
    let steps = (levels - 1) as f64;
    Ok(move |v: f64| {
        let x = v.clamp(0.0, 1.0) * steps + 0.5;
        // `floor(x)` を、`floor` を呼ばずに計算する (`f32` の画像ではサンプルごとの関数の呼び出しに
        // なる。`SampleMath::from_raw` の説明を参照)。NaN でなければ 0.5 <= x < 2^32。2^52 を足した
        // 和は `f64` の間隔が 1 の範囲に入って最近接の整数に丸まるので、引き戻した `r` は `x` に
        // 最も近い整数。`r` が `x` より大きいときだけ 1 を引く。NaN はそのまま通る
        let r = (x + TWO52) - TWO52;
        let q = if r > x { r - 1.0 } else { r };
        q / steps
    })
}

/// 対応表を当てる。
///
/// `table` は 0〜1 を等間隔に標本化した出力の値 (正規化した値) で、長さは 2 以上。間は
/// 線形補間し、標本の位置 (0 と 1 を含む) ではちょうど表の値になる。0 より小さい入力と
/// 1 より大きい入力 (`f32` の範囲外の値) は端の値になる。有限でない値を含む表はエラー。
pub fn lut(img: &Image, table: &[f64], ch: Channels) -> Result<Image> {
    apply(img, ch, lut_curve(table)?)
}

fn lut_curve(table: &[f64]) -> Result<impl Fn(f64) -> f64> {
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
    let last = table.len() - 1;
    Ok(move |v: f64| {
        if v.is_nan() {
            return v;
        }
        let pos = v.clamp(0.0, 1.0) * last as f64;
        // `pos` は 0 以上なので、整数への変換が切り捨てになる (`floor` は呼ばない)
        let i = (pos as usize).min(last - 1);
        lerp(table[i], table[i + 1], pos - i as f64)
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
    on_straight(img, ch, |straight, mask| {
        Ok(Some(map_samples::<u8>(straight, mask, |v| {
            table[v as usize]
        })))
    })
}

/// Pipeline で対応表を合成できる、入力の統計に依存しない操作。
#[doc(hidden)]
#[non_exhaustive]
pub enum PointOp<'a> {
    Levels(&'a Levels),
    Gamma(f64),
    BrightnessContrast(f64, f64),
    Curves(&'a [(f64, f64)]),
    Invert,
    Threshold(f64),
    Posterize(u32),
    Lut(&'a [f64]),
}

impl PointOp<'_> {
    /// 即時の操作と同じ引数の検査と丸めを行う。
    pub fn table_u8(self) -> Result<[u8; 256]> {
        Ok(match self {
            Self::Levels(p) => table_u8(levels_curve(p)?),
            Self::Gamma(g) => table_u8(gamma_curve(g)?),
            Self::BrightnessContrast(b, c) => table_u8(brightness_contrast_curve(b, c)?),
            Self::Curves(points) => table_u8(cubic_curve(points)?),
            Self::Invert => table_u8(invert_value),
            Self::Threshold(value) => table_u8(threshold_curve(value)?),
            Self::Posterize(levels) => table_u8(posterize_curve(levels)?),
            Self::Lut(table) => table_u8(lut_curve(table)?),
        })
    }
}

/// 対象のチャネルに `f` (正規化した値 → 正規化した値) を当てる。
fn apply<F: Fn(f64) -> f64 + Sync>(img: &Image, ch: Channels, f: F) -> Result<Image> {
    on_straight(img, ch, |straight, mask| {
        Ok(Some(map_channels(straight, mask, &f)))
    })
}

/// 対象のチャネルのマスクを決め、非乗算に戻した画像とマスクで `f` を呼ぶ。入力が乗算済みなら、
/// 結果を乗算済みに戻す。`f` が `None` を返したら (何も変えないとき)、入力をそのまま (複製で) 返す。
fn on_straight(
    img: &Image,
    ch: Channels,
    f: impl FnOnce(&Image, u8) -> Result<Option<Image>>,
) -> Result<Image> {
    let mask = ch.mask_for(img.layout())?;
    let straight = color::unpremultiply(img)?;
    match f(&straight, mask)? {
        Some(out) => restore_premultiplied(img, out),
        None => Ok(img.clone()),
    }
}

/// 入力が乗算済みだったなら、結果を乗算済みに戻す。
fn restore_premultiplied(original: &Image, out: Image) -> Result<Image> {
    if original.format().premultiplied && original.layout().has_alpha() {
        color::premultiply(&out)
    } else {
        Ok(out)
    }
}

/// マスクのチャネルに `f` を当てる。
fn map_channels<F: Fn(f64) -> f64 + Sync>(img: &Image, mask: u8, f: &F) -> Image {
    match img.sample_type() {
        SampleType::U8 => {
            let table = table_u8(f);
            map_samples::<u8>(img, mask, |v| table[v as usize])
        }
        SampleType::U16 => {
            // 対象が全階調より少なければ、直接計算すると f の呼び出しが減り、128 KiB の表も要らない。
            if small_u16::<u16>(img, mask) {
                return map_samples::<u16>(img, mask, |v| u16::from_unit(f(v.unit())));
            }
            let table = build_table::<u16>(f);
            map_samples::<u16>(img, mask, |v| table[v as usize])
        }
        SampleType::F32 => map_samples::<f32>(img, mask, |v| f(v as f64) as f32),
    }
}

/// 全 256 階調の出力を整数に丸めて対応表を作る。
fn table_u8(f: impl Fn(f64) -> f64) -> [u8; 256] {
    std::array::from_fn(|v| u8::from_unit(f((v as u8).unit())))
}

/// すべての値について `f` を計算した対応表を作る。
fn build_table<T: IntSample>(f: &impl Fn(f64) -> f64) -> Vec<T> {
    (0..=T::MAX)
        .map(|v| T::from_unit(f(T::from_u32(v).unit())))
        .collect()
}

/// マスクのチャネルのサンプルを `g` で写す。ほかのチャネルはそのまま。
fn map_samples<T: SampleMath>(img: &Image, mask: u8, g: impl Fn(T) -> T + Sync) -> Image {
    let n = img.channels();
    let mut buf = ImageBuf::new_like(img);
    let every = mask == pixel::all_bits(img.layout());
    let selected: Vec<bool> = (0..n).map(|c| (mask >> c) & 1 == 1).collect();
    pixel::map_rows::<T, T, _>(img, &mut buf, |s, d| match selected.as_slice() {
        _ if every => {
            for (o, &v) in d.iter_mut().zip(s) {
                *o = g(v);
            }
        }
        // RGBA・BGRA と GrayA で色だけを変えるときは、画素内でマスクを判定しない。
        [true, true, true, false] => {
            for (&[x, y, z, a], o) in s.as_chunks::<4>().0.iter().zip(d.as_chunks_mut::<4>().0) {
                *o = [g(x), g(y), g(z), a];
            }
        }
        [true, false] => {
            for (&[y, a], o) in s.as_chunks::<2>().0.iter().zip(d.as_chunks_mut::<2>().0) {
                *o = [g(y), a];
            }
        }
        _ => {
            for (o, p) in d.chunks_exact_mut(n).zip(s.chunks_exact(n)) {
                for c in 0..n {
                    o[c] = if selected[c] { g(p[c]) } else { p[c] };
                }
            }
        }
    });
    buf.into_image().inherit_metadata(img)
}

#[cfg(test)]
mod tests {
    use miwake_core::{Layout, PixelFormat};
    use proptest::prelude::*;

    use super::*;
    use crate::NamedChannels;
    use crate::testutil::{self, bytes, gray_u8, noise_u8};

    fn ramp() -> Image {
        Image::from_fn_u8(256, 1, Layout::Gray, |x, _, _| x as u8).unwrap()
    }

    #[test]
    fn power_curves_match_scalar_libm_bits() {
        let edges = [
            0.0_f32,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::MIN_POSITIVE,
            0.25_f32.next_down(),
            0.25,
            0.25_f32.next_up(),
            1.0,
            -1.0,
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        for layout in [Layout::Gray, Layout::Rgb, Layout::Rgba] {
            let img = testutil::strided(&testutil::from_fn(137, 7, layout, |x, y, c| {
                if y == 0 {
                    edges[(x as usize + c) % edges.len()]
                } else {
                    (x as f32 - 19.0 + c as f32) / (24.0 * y as f32)
                }
            }));
            for g in [f64::from_bits(1), 0.1, 0.25, 0.8, 1.0, 2.2, 8.0, f64::MAX] {
                for ch in [Channels::Color, Channels::All] {
                    let expected = apply(&img, ch, gamma_curve(g).unwrap()).unwrap();
                    assert!(
                        gamma(&img, g, ch).unwrap().same_pixels(&expected),
                        "{layout:?} {g}"
                    );
                    for (out_black, out_white) in [(0.0, 1.0), (1.2, 0.01), (-1.0, 1.0)] {
                        let p = Levels {
                            black: -0.25,
                            white: 0.75,
                            gamma: g,
                            out_black,
                            out_white,
                        };
                        let expected = apply(&img, ch, levels_curve(&p).unwrap()).unwrap();
                        assert!(
                            levels(&img, &p, ch).unwrap().same_pixels(&expected),
                            "{layout:?} {p:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn integer_invert_and_threshold_match_normalized_comparisons() {
        fn check<T: IntSample>() {
            let middle = T::from_u32(T::MAX / 2).unit();
            for layout in Layout::ALL {
                let img = testutil::from_fn::<T>(17, 3, layout, |x, y, c| {
                    let offset = (x + y + c as u32) as usize % 7;
                    let mid = T::MAX / 2;
                    T::from_u32([0, 1, mid - 1, mid, mid + 1, T::MAX - 1, T::MAX][offset])
                });
                let img = testutil::strided(&img);
                for bits in 1..=pixel::all_bits(layout) {
                    let ch = Channels::Mask(bits);
                    let expected = apply(&img, ch, invert_value).unwrap();
                    assert!(invert(&img, ch).unwrap().same_pixels(&expected));
                    for value in [
                        -1.0,
                        0.0,
                        middle.next_down(),
                        middle,
                        middle.next_up(),
                        1.0_f64.next_down(),
                        1.0,
                        1.5,
                    ] {
                        let expected = apply(&img, ch, threshold_curve(value).unwrap()).unwrap();
                        assert!(
                            threshold(&img, value, ch).unwrap().same_pixels(&expected),
                            "{layout:?}, {bits:b}, {value}"
                        );
                    }
                }
            }
        }
        check::<u8>();
        check::<u16>();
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
        let f = testutil::from_fn::<f32>(8, 8, Layout::GrayA, |x, y, c| {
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
            let y = lerp(0.1, 0.9, libm::pow(t, 1.0 / 2.0));
            assert_eq!(out[v], u8::from_unit(y), "v = {v}");
        }
        assert_eq!(out[0], 26);
        assert_eq!(out[255], 230);
        // 出力の端はちょうど指定した値になる (0.5 / 255 は 0.5 段で、切り上げて 1)
        let edge = Levels {
            out_black: 254.5 / 255.0,
            out_white: 0.5 / 255.0,
            ..Levels::default()
        };
        let out = bytes(&levels(&gray_u8(2, 1, &[0, 255]), &edge, Channels::Color).unwrap());
        assert_eq!(
            out,
            [u8::from_unit(254.5 / 255.0), u8::from_unit(0.5 / 255.0)]
        );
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
        let g = bytes(&gamma(&gray_u8(4, 1, &[0, 64, 128, 255]), 2.0, Channels::Color).unwrap());
        assert_eq!(g, [0, 128, 181, 255]);
        assert!(gamma(&ramp(), 0.0, Channels::Color).is_err());
        assert!(gamma(&ramp(), f64::INFINITY, Channels::Color).is_err());
        let f = testutil::from_fn::<f32>(2, 1, Layout::Gray, |x, _, _| [-0.25, 4.0][x as usize]);
        assert_eq!(
            testutil::values::<f32>(&gamma(&f, 2.0, Channels::Color).unwrap()),
            [-0.5, 2.0]
        );
        // 明るさだけなら値を足すのと同じ
        let b = bytes(
            &brightness_contrast(&gray_u8(3, 1, &[0, 100, 250]), 0.2, 0.0, Channels::Color)
                .unwrap(),
        );
        assert_eq!(b, [51, 151, 255]);
        assert!(brightness_contrast(&ramp(), 1.5, 0.0, Channels::Color).is_err());
        assert!(brightness_contrast(&ramp(), 0.0, -1.5, Channels::Color).is_err());
        assert!(brightness_contrast(&ramp(), 0.0, f64::NAN, Channels::Color).is_err());
    }

    /// ImageMagick 7.1.2-36 の `BrightnessContrastImage` の式から手で求めた値と一致する。
    ///
    /// 百分率の `B`・`C` に対し `slope = 100 / (100 - C)` (C ≥ 0) または `C / 100 + 1` (C < 0)、
    /// `intercept = (B / 100 - 0.5) × slope + 0.5`、`v' = slope × v + intercept`。整数は
    /// `round(v' × 255)` を 0〜255 に収める。式の値は、ちょうど半分にならない組を選んである
    /// (丸めの境目と、10 進ではちょうど半分になる組は、途中で別に確かめる)。
    #[test]
    fn brightness_contrast_follows_imagemagick() {
        let values = [0u8, 50, 100, 127, 128, 150, 200, 255];
        let run = |b: f64, c: f64| {
            bytes(
                &brightness_contrast(
                    &gray_u8(values.len() as u32, 1, &values),
                    b,
                    c,
                    Channels::Color,
                )
                .unwrap(),
            )
        };
        // C = 60: slope 2.5、intercept -0.75。v' × 255 = 2.5 × v - 191.25
        assert_eq!(run(0.0, 0.6), [0, 0, 59, 126, 129, 184, 255, 255]);
        // C = 60、B = -20: intercept -1.25。v' × 255 = 2.5 × v - 318.75
        assert_eq!(run(-0.2, 0.6), [0, 0, 0, 0, 1, 56, 181, 255]);
        // C = 50、B = 25: slope 2、intercept 0。v' × 255 = 2 × v (明るさも傾き倍で効く)
        assert_eq!(run(0.25, 0.5), [0, 100, 200, 254, 255, 255, 255, 255]);
        // C = -50: slope 0.5、intercept 0.25。v' × 255 = 0.5 × v + 63.75
        assert_eq!(run(0.0, -0.5), [64, 89, 114, 127, 128, 139, 164, 191]);
        // C = -50、B = 20: intercept 0.35。v' × 255 = 0.5 × v + 89.25
        assert_eq!(run(0.2, -0.5), [89, 114, 139, 153, 153, 164, 189, 217]);
        // C = -50、B = -100: intercept -0.25。v' × 255 = 0.5 × v - 63.75
        assert_eq!(run(-1.0, -0.5), [0, 0, 0, 0, 0, 11, 36, 64]);
        // 端の値。C = -100 は傾き 0 で、明るさによらず 0.5 (127.5 を切り上げて 128)
        for b in [-1.0, -0.3, 0.0, 0.7, 1.0] {
            assert!(run(b, -1.0).iter().all(|&v| v == 128), "{b}");
        }
        // C = 100 は傾き 1e14 (MagickSafeReciprocal(0) = 1e12 の 100 倍)。0.5 - B を境に 0 と 255 に分かれる
        assert_eq!(run(0.0, 1.0), [0, 0, 0, 0, 255, 255, 255, 255]);
        assert_eq!(run(-0.2, 1.0), [0, 0, 0, 0, 0, 0, 255, 255]);
        assert!(run(-1.0, 1.0).iter().all(|&v| v == 0));
        assert!(run(1.0, 0.6).iter().all(|&v| v == 255));
        // B = ±100 で C = 0 は、1 を足すか引くだけ
        assert!(run(1.0, 0.0).iter().all(|&v| v == 255));
        assert!(run(-1.0, 0.0).iter().all(|&v| v == 0));
        // 1 - contrast が 1e-14 より小さいときも傾きは 1e14 (それ以上は大きくならない)。
        // 1e-14 以上なら 1 / (1 - contrast) のまま (2^-46 ≈ 1.4e-14 で 2^46 ≈ 7.0e13)
        assert_eq!(brightness_contrast_slope(1.0), 1e14);
        assert_eq!(brightness_contrast_slope(1.0 - 2f64.powi(-50)), 1e14);
        assert_eq!(brightness_contrast_slope(1.0 - 2f64.powi(-47)), 1e14);
        assert_eq!(
            brightness_contrast_slope(1.0 - 2f64.powi(-46)),
            2f64.powi(46)
        );
        assert_eq!(brightness_contrast_slope(0.5), 2.0);
        assert_eq!(brightness_contrast_slope(-0.25), 0.75);
        assert_eq!(brightness_contrast_slope(-1.0), 0.0);

        // 丸めの境目。C = 0 では v' = v + B なので、0 に 0.5 を足すと 127.5 で切り上げて 128、
        // そのすぐ下の f64 なら 127
        let zero = gray_u8(1, 1, &[0]);
        let edge = |b: f64| bytes(&brightness_contrast(&zero, b, 0.0, Channels::Color).unwrap())[0];
        assert_eq!(edge(0.5f64.next_down()), 127);
        assert_eq!(edge(0.5), 128);
        assert_eq!(edge(0.5f64.next_up()), 128);
        // 10 進ではちょうど半分 (0.4 × (15 - 127.5) + 127.5 = 82.5) でも、f64 の -0.6 は -3/5 より
        // わずかに大きく、厳密に計算しても 82.5 の下なので 82
        assert_eq!(
            bytes(&brightness_contrast(&gray_u8(1, 1, &[15]), 0.0, -0.6, Channels::Color).unwrap()),
            [82]
        );

        // u16: C = 60 で v' × 65535 = 2.5 × v - 49151.25
        let u = testutil::from_fn::<u16>(3, 1, Layout::Gray, |x, _, _| {
            [20000, 32768, 40000][x as usize]
        });
        assert_eq!(
            testutil::values::<u16>(&brightness_contrast(&u, 0.0, 0.6, Channels::Color).unwrap()),
            [849, 32769, 50849]
        );
        // C = -100 は u16 でも明るさによらず 0.5 (32767.5 を切り上げて 32768)
        for b in [-1.0, 0.0, 0.4] {
            assert!(
                testutil::values::<u16>(
                    &brightness_contrast(&u, b, -1.0, Channels::Color).unwrap()
                )
                .iter()
                .all(|&v| v == 32768),
                "{b}"
            );
        }

        // f32 は収めない。値は 2 進で割り切れる組なので、式の値がそのまま出る
        let f = testutil::from_fn::<f32>(5, 1, Layout::Gray, |x, _, _| {
            [-0.5, 0.0, 0.25, 0.5, 1.5][x as usize]
        });
        // C = 50、B = 25: v' = 2 × v
        assert_eq!(
            testutil::values::<f32>(&brightness_contrast(&f, 0.25, 0.5, Channels::Color).unwrap()),
            [-1.0, 0.0, 0.5, 1.0, 3.0]
        );
        // C = -50、B = -25: v' = 0.5 × v + 0.125
        assert_eq!(
            testutil::values::<f32>(
                &brightness_contrast(&f, -0.25, -0.5, Channels::Color).unwrap()
            ),
            [-0.125, 0.125, 0.25, 0.375, 0.875]
        );
        // C = 100 でも、境 (0.5 - B) の値は桁落ちせずに 0.5 になる
        assert_eq!(
            testutil::values::<f32>(&brightness_contrast(&f, 0.0, 1.0, Channels::Color).unwrap())
                [3],
            0.5
        );
        assert_eq!(
            testutil::values::<f32>(&brightness_contrast(&f, 0.25, 1.0, Channels::Color).unwrap())
                [2],
            0.5
        );
    }

    /// ImageMagick の並べ方 (百分率から `slope` と `intercept` を作り、`slope × v + intercept`) で
    /// 計算した値と、`u8` と `u16` の全値で一致する (式の取り違えを見る試験。丸める前の値がちょうど
    /// 半分のごく近くにあって、計算の順の違いで丸めが分かれうるものは除き、丸めの境目は
    /// `brightness_contrast_follows_imagemagick` の決まった値で確かめる)。
    #[test]
    fn brightness_contrast_matches_the_imagemagick_order() {
        let ramp16 = testutil::from_fn::<u16>(65536, 1, Layout::Gray, |x, _, _| x as u16);
        for b in [-1.0, -0.6, -0.15, 0.0, 0.05, 0.3, 0.8, 1.0] {
            for c in [-1.0, -0.7, -0.2, 0.0, 0.1, 0.45, 0.6, 0.9] {
                let (bp, cp) = (100.0 * b, 100.0 * c);
                let slope = if cp < 0.0 {
                    0.01 * cp + 1.0
                } else {
                    100.0 / (100.0 - cp)
                };
                let intercept = (0.01 * bp - 0.5) * slope + 0.5;
                let u8s: Vec<u32> =
                    bytes(&brightness_contrast(&ramp(), b, c, Channels::Color).unwrap())
                        .iter()
                        .map(|&v| v as u32)
                        .collect();
                let u16s: Vec<u32> = testutil::values::<u16>(
                    &brightness_contrast(&ramp16, b, c, Channels::Color).unwrap(),
                )
                .iter()
                .map(|&v| v as u32)
                .collect();
                for (max, got) in [(255u32, u8s), (65535, u16s)] {
                    for (q, &g) in got.iter().enumerate() {
                        let y = (slope * (q as f64 / max as f64) + intercept) * max as f64;
                        if (y - y.floor() - 0.5).abs() < 1e-6 {
                            continue;
                        }
                        let want = (y + 0.5).floor().clamp(0.0, max as f64) as u32;
                        assert_eq!(g, want, "b={b} c={c} max={max} q={q}");
                    }
                }
            }
        }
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
            assert_eq!(c.eval(x), 0.5);
        }
    }

    #[test]
    fn curves_are_exact_on_lines_and_robust_to_extreme_points() {
        // 直線の区間は 3 次式を通さずに補間する: 17 × 0.5 = 8.5 段で、切り上げて 9
        let half = bytes(
            &curves(
                &gray_u8(1, 1, &[17]),
                &[(0.0, 0.0), (1.0, 0.5)],
                Channels::Color,
            )
            .unwrap(),
        );
        assert_eq!(half, [9]);
        // 一直線に並ぶ 3 点も直線
        let pts = [(0.0, 0.0), (0.5, 0.25), (1.0, 0.5)];
        let mid = MonotoneCubic::new(&pts).unwrap();
        assert!(mid.shape.iter().all(|&s| s == (1.0, 1.0)));
        // 点の上ではちょうど点の y になる
        let c = MonotoneCubic::new(&[(0.0, 0.1), (0.3, 0.7), (0.55, 0.75), (1.0, 0.2)]).unwrap();
        for (x, y) in [(0.0, 0.1), (0.3, 0.7), (0.55, 0.75), (1.0, 0.2)] {
            assert_eq!(c.eval(x), y);
        }
        // x が近すぎて傾きが有限にならない点はエラー
        assert!(curves(&ramp(), &[(0.0, 0.0), (1e-310, 1.0)], Channels::Color).is_err());
        assert!(
            curves(
                &ramp(),
                &[(-f64::MAX, 0.0), (f64::MAX, 1.0)],
                Channels::Color
            )
            .is_err()
        );
        // 傾きの比が f64 であふれるほど極端でも、値は有限で、単調で、端の y の間に収まる
        let c = MonotoneCubic::new(&[(0.0, 0.0), (1e-300, 1.0), (1.0, 1.0 + 1e-15)]).unwrap();
        let ys: Vec<f64> = (0..=1000).map(|i| c.eval(i as f64 / 1000.0)).collect();
        assert!(
            ys.iter()
                .all(|y| y.is_finite() && (0.0..=1.0 + 1e-15).contains(y))
        );
        assert!(ys.windows(2).all(|w| w[0] <= w[1]));
        let c = MonotoneCubic::new(&[(0.0, 0.0), (1.0, 1e-300), (2.0, 1e10)]).unwrap();
        assert!(c.shape.iter().all(|&(a, b)| a.is_finite() && b.is_finite()));
        let ys: Vec<f64> = (0..=1000).map(|i| c.eval(i as f64 / 500.0)).collect();
        assert!(ys.iter().all(|y| y.is_finite() && (0.0..=1e10).contains(y)));
        assert!(ys.windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn lerp_is_exact_monotone_and_bounded() {
        for (a, b) in [
            (0.1, 0.9),
            (0.9, 0.1),
            (-0.3, 0.7),
            (0.7, -0.3),
            (0.0, 1.0),
            (2.5, 2.5),
        ] {
            assert_eq!(lerp(a, b, 0.0), a);
            assert_eq!(lerp(a, b, 1.0), b);
            let ys: Vec<f64> = (0..=1000).map(|i| lerp(a, b, i as f64 / 1000.0)).collect();
            let (lo, hi) = (a.min(b), a.max(b));
            assert!(ys.iter().all(|y| (lo..=hi).contains(y)));
            if a <= b {
                assert!(ys.windows(2).all(|w| w[0] <= w[1]));
            } else {
                assert!(ys.windows(2).all(|w| w[0] >= w[1]));
            }
        }
    }

    #[test]
    fn u16_stretch_matches_a_repeated_image_across_the_table_boundary() {
        // 同じ画素を 2 回並べても両端の順位で選ぶ値は変わらない。2 枚分なら必ず表を使う。
        for (layout, ch, w, h) in [
            (Layout::Gray, Channels::Color, 255, 257), // 65,535
            (Layout::Gray, Channels::Color, 256, 256), // 65,536
            (Layout::Gray, Channels::Color, 65_537, 1),
            (Layout::Rgb, Channels::Color, 85, 257),
            (Layout::Rgb, Channels::Color, 86, 257),
            (Layout::Rgba, Channels::Color, 85, 257),
            (Layout::Rgba, Channels::All, 128, 128),
            (Layout::Rgba, Channels::Mask(0b0101), 127, 258),
            (Layout::Rgba, Channels::Alpha, 255, 257),
        ] {
            let doubled = testutil::from_fn::<u16>(w, h * 2, layout, |x, y, c| {
                // 同じ値が重なり、両端を切らなくても引き伸ばしが起きる範囲にする。
                (testutil::hash(x, y % h, c as u32, 15) % 20_001 + 1_000) as u16
            });
            let rect = miwake_core::Rect::new(0, 0, w, h);
            let src = testutil::strided(&doubled.crop(rect).unwrap());
            let run = |img: &Image| {
                [
                    auto_level(img, ch).unwrap(),
                    contrast_stretch(img, 0.125, 0.0, ch).unwrap(),
                    normalize(img, ch).unwrap(),
                ]
            };
            for (out, full) in run(&src).iter().zip(run(&doubled)) {
                assert!(
                    out.same_pixels(&full.crop(rect).unwrap()),
                    "{layout:?} {ch:?} {w}x{h}"
                );
            }
        }
    }

    #[test]
    fn auto_level_matches_untrimmed_ranks_on_cropped_channels() {
        let format = |sample| PixelFormat::new(sample, Layout::Bgra);
        for sample in [SampleType::U8, SampleType::U16, SampleType::F32] {
            let img = testutil::noise(7, 5, format(sample), 17);
            for src in [
                testutil::strided(&img),
                testutil::strided(&color::premultiply(&img).unwrap()),
            ] {
                for ch in [Channels::Mask(0b0101), Channels::Alpha, Channels::All] {
                    // 最大でも 140 サンプルなので、0.1% では両端とも 1 個も切り捨てない。
                    let ranked = contrast_stretch(&src, 0.001, 0.001, ch).unwrap();
                    let out = auto_level(&src, ch).unwrap();
                    assert!(out.same_pixels(&ranked), "{sample:?} {ch:?}");
                    assert_eq!(out.format(), src.format());
                }
            }
        }
    }

    #[test]
    fn auto_level_uses_only_finite_values_in_total_order() {
        // 選択しないチャネルには有限値を置く。対象が非有限値だけか ±0 だけなら何も変えない。
        for zeros in [[0.0, -0.0], [-0.0, 0.0]] {
            let img = testutil::from_fn::<f32>(3, 2, Layout::Rgb, |x, y, c| match c {
                0 => [f32::NAN, f32::NEG_INFINITY, f32::INFINITY][x as usize],
                1 => zeros[y as usize],
                _ => x as f32,
            });
            let view = testutil::strided(&img);
            assert_eq!(stretch_points_f32(&view, 1, 0.0, 0.0), None);
            let (lo, hi) = stretch_points_f32(&view, 3, 0.0, 0.0).unwrap();
            assert_eq!(lo.to_bits(), (-0.0f64).to_bits());
            assert_eq!(hi.to_bits(), 0.0f64.to_bits());
            for mask in [1, 3] {
                assert!(
                    auto_level(&view, Channels::Mask(mask))
                        .unwrap()
                        .same_pixels(&view)
                );
            }
        }
    }

    #[test]
    fn stretch_still_trims_a_single_tail() {
        let u = gray_u8(4, 1, &[10, 20, 30, 40]);
        let f = testutil::from_fn::<f32>(4, 1, Layout::Gray, |x, _, _| 10.0 * (x + 1) as f32);
        for (black, white, lo, hi) in [(0.25, 0.0, 20, 40), (0.0, 0.25, 10, 30)] {
            assert_eq!(
                stretch_points_int::<u8>(&u, 1, black, white),
                Some((lo, hi))
            );
            assert_eq!(
                stretch_points_f32(&f, 1, black, white),
                Some((lo as f64, hi as f64))
            );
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
        let flat = gray_u8(10, 1, &[7; 10]);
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
        let img = gray_u8(values.len() as u32, 1, &values);
        let out = bytes(&contrast_stretch(&img, 0.1, 0.2, Channels::Color).unwrap());
        assert_eq!(out[10], 0);
        assert_eq!(out[79], 255);
        assert_eq!(out[5], 0);
        assert_eq!(out[90], 255);
        assert_eq!(out[30], ((20.0 * 255.0) / 69.0f64 + 0.5).floor() as u8);
        // ちょうど半分は切り上げる: 黒点 50、白点 150 で 60 は 25.5 → 26
        let tie = bytes(&auto_level(&gray_u8(3, 1, &[50, 60, 150]), Channels::Color).unwrap());
        assert_eq!(tie, [0, 26, 255]);
        assert!(contrast_stretch(&img, 0.5, 0.5, Channels::Color).is_err());
        assert!(contrast_stretch(&img, -0.1, 0.0, Channels::Color).is_err());
        // f32 も順位で同じ点を選ぶ
        let f = testutil::from_fn::<f32>(100, 1, Layout::Gray, |x, _, _| x as f32 / 99.0);
        let out =
            testutil::values::<f32>(&contrast_stretch(&f, 0.1, 0.2, Channels::Color).unwrap());
        assert_eq!(out[10], 0.0);
        assert_eq!(out[79], 1.0);
        let f = testutil::from_fn::<f32>(3, 1, Layout::Gray, |x, _, _| {
            [0.2, f32::INFINITY, 0.6][x as usize]
        });
        let out = testutil::values::<f32>(&auto_level(&f, Channels::Color).unwrap());
        assert_eq!(out, [0.0, 1.0, 1.0]);
    }

    #[test]
    fn threshold_posterize_lut() {
        let t =
            bytes(&threshold(&gray_u8(4, 1, &[0, 127, 128, 255]), 0.5, Channels::Color).unwrap());
        assert_eq!(t, [0, 0, 255, 255]);
        assert!(threshold(&ramp(), f64::NAN, Channels::Color).is_err());
        let p = bytes(
            &posterize(
                &gray_u8(8, 1, &[0, 42, 43, 127, 128, 212, 213, 255]),
                4,
                Channels::Color,
            )
            .unwrap(),
        );
        assert_eq!(p, [0, 0, 85, 85, 170, 170, 255, 255]);
        assert!(posterize(&ramp(), 1, Channels::Color).is_err());
        let l = bytes(
            &lut(
                &gray_u8(4, 1, &[0, 64, 128, 255]),
                &[1.0, 0.0, 1.0],
                Channels::Color,
            )
            .unwrap(),
        );
        assert_eq!(l, [255, 127, 1, 255]);
        // 端ではちょうど表の値になる (0.5 / 255 は 0.5 段で、切り上げて 1)
        let l = bytes(&lut(&gray_u8(1, 1, &[255]), &[1.0, 0.5 / 255.0], Channels::Color).unwrap());
        assert_eq!(l, [u8::from_unit(0.5 / 255.0)]);
        assert_eq!(l, [1]);
        // 256 項目の表は、u8 の値ごとにちょうど表の値を引く
        let table: Vec<f64> = (0..256)
            .map(|i| testutil::hash(i, 0, 0, 5) as f64 / u32::MAX as f64)
            .collect();
        let l = bytes(&lut(&ramp(), &table, Channels::Color).unwrap());
        let want: Vec<u8> = table.iter().map(|&v| u8::from_unit(v)).collect();
        assert_eq!(l, want);
        assert!(lut(&ramp(), &[0.5], Channels::Color).is_err());
        assert!(lut(&ramp(), &[0.5, f64::NAN], Channels::Color).is_err());
        let f =
            testutil::from_fn::<f32>(3, 1, Layout::Gray, |x, _, _| [-1.0, 0.25, 2.0][x as usize]);
        assert_eq!(
            testutil::values::<f32>(&lut(&f, &[0.0, 0.5], Channels::Color).unwrap()),
            [0.0, 0.125, 0.5]
        );
        let mut table = [0u8; 256];
        table[7] = 99;
        assert_eq!(
            bytes(&lut_u8(&gray_u8(2, 1, &[7, 8]), &table, Channels::Color).unwrap()),
            [99, 0]
        );
        let u = testutil::noise_u16(2, 2, Layout::Gray, 1);
        assert!(matches!(
            lut_u8(&u, &table, Channels::Color),
            Err(Error::UnsupportedFormat(_))
        ));
    }

    /// `posterize` の基準の式。実装は `floor` を呼ばない形で書いてある。
    fn posterize_reference(v: f32, levels: u32) -> f32 {
        let steps = (levels - 1) as f64;
        (((v as f64).clamp(0.0, 1.0) * steps + 0.5).floor() / steps) as f32
    }

    /// `lut` の基準の式。実装は `floor` を呼ばない形で書いてある。
    fn lut_reference(v: f32, table: &[f64]) -> f32 {
        if v.is_nan() {
            return v;
        }
        let last = table.len() - 1;
        let pos = (v as f64).clamp(0.0, 1.0) * last as f64;
        let i = (pos.floor() as usize).min(last - 1);
        lerp(table[i], table[i + 1], pos - i as f64) as f32
    }

    /// `f32` の値の列を 1 行の画像にして `op` を当てた結果が、値ごとの `reference` と同じビット列。
    /// NaN は、NaN のままであることだけを確かめる (符号とペイロードは言語が決めていない)。
    fn assert_f32_matches(
        values: &[f32],
        what: &str,
        op: impl Fn(&Image) -> Image,
        reference: impl Fn(f32) -> f32,
    ) {
        let img = testutil::from_fn::<f32>(values.len() as u32, 1, Layout::Gray, |x, _, _| {
            values[x as usize]
        });
        let got = testutil::values::<f32>(&op(&img));
        for (&v, &g) in values.iter().zip(&got) {
            let want = reference(v);
            assert!(
                g.to_bits() == want.to_bits() || (g.is_nan() && want.is_nan()),
                "{what}: {v:?} ({:#010x}) gave {g:?}, expected {want:?}",
                v.to_bits()
            );
        }
    }

    /// 特別な値 (±0、端、範囲外、±∞、非正規化数、符号とペイロードの違う NaN)。
    fn special_f32() -> Vec<f32> {
        vec![
            0.0,
            -0.0,
            0.5,
            1.0,
            1.0f32.next_down(),
            1.0f32.next_up(),
            -1.0,
            2.0,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -f32::NAN,
            f32::from_bits(0x7F80_0001),
            f32::from_bits(0xFFC1_2345),
        ]
    }

    /// `value` と、その前後の `f32`。
    fn around(value: f64) -> [f32; 3] {
        let v = value as f32;
        [v.next_down(), v, v.next_up()]
    }

    /// 0〜`n` から、両端を含めて多くても `limit` 個ほどを等間隔に選ぶ。
    fn spread(n: u64, limit: u64) -> impl Iterator<Item = u64> {
        let step = n.div_ceil(limit).max(1);
        (0..=n).step_by(step as usize).chain([n])
    }

    #[test]
    fn f32_posterize_matches_the_floor_reference() {
        for levels in [2, 3, 4, 5, 7, 16, 256, 257, 65536, u32::MAX] {
            let steps = (levels - 1) as u64;
            let mut values = special_f32();
            // 段の境目 ((k + 0.5) / steps) と、段の値 (k / steps) の前後
            for k in spread(steps, 1500) {
                values.extend(around((k as f64 + 0.5) / steps as f64));
                values.extend(around(k as f64 / steps as f64));
            }
            assert_f32_matches(
                &values,
                &format!("posterize {levels}"),
                |img| posterize(img, levels, Channels::Color).unwrap(),
                |v| posterize_reference(v, levels),
            );
        }
        // 境目のちょうど上は切り上げ、すぐ下は切り捨て (3 段なら 0.25 と 0.75)
        let f = testutil::from_fn::<f32>(4, 1, Layout::Gray, |x, _, _| {
            [0.25f32.next_down(), 0.25, 0.75f32.next_down(), 0.75][x as usize]
        });
        assert_eq!(
            testutil::values::<f32>(&posterize(&f, 3, Channels::Color).unwrap()),
            [0.0, 0.5, 0.5, 1.0]
        );
    }

    #[test]
    fn f32_lut_matches_the_floor_reference() {
        for len in [2usize, 3, 5, 256, 1001] {
            let table: Vec<f64> = (0..len as u32)
                .map(|i| testutil::hash(i, len as u32, 0, 9) as f64 / u32::MAX as f64)
                .collect();
            let last = (len - 1) as u64;
            let mut values = special_f32();
            // 表の標本の位置 (k / last) の前後
            for k in spread(last, 1500) {
                values.extend(around(k as f64 / last as f64));
            }
            assert_f32_matches(
                &values,
                &format!("lut with {len} entries"),
                |img| lut(img, &table, Channels::Color).unwrap(),
                |v| lut_reference(v, &table),
            );
        }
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
        assert!(invert(&gray_u8(1, 1, &[1]), Channels::Alpha).is_err());
        assert!(invert(&gray_u8(1, 1, &[1]), Channels::parse("r").unwrap()).is_err());
        assert!(invert(&gray_u8(1, 1, &[1]), Channels::Mask(0b10)).is_err());
        let view = testutil::strided(&img);
        assert!(
            invert(&view, Channels::All)
                .unwrap()
                .same_pixels(&invert(&img, Channels::All).unwrap())
        );
    }

    #[test]
    fn invert_every_mask_matches_inverting_separate_planes() {
        for img in testutil::every_kind_of_image(19, 3, 55) {
            let img = testutil::strided(&img);
            let straight = color::unpremultiply(&img).unwrap();
            for mask in 1..=pixel::all_bits(img.layout()) {
                let mut planes = color::split(&straight);
                for (c, plane) in planes.iter_mut().enumerate() {
                    if mask & (1 << c) != 0 {
                        *plane = invert(plane, Channels::All).unwrap();
                    }
                }
                let merged = color::merge(&planes, img.layout()).unwrap();
                let want = restore_premultiplied(&img, merged).unwrap();
                let got = invert(&img, Channels::Mask(mask)).unwrap();
                assert!(
                    got.same_pixels(&want),
                    "{:?}, mask={mask:#06b}",
                    img.format()
                );
            }
        }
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
    fn u16_curve_evaluation_count_depends_on_selected_samples() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let img = testutil::noise_u16(128, 129, Layout::Bgra, 3);
        let pixels = 128 * 129;
        for (ch, expected) in [
            (Channels::Alpha, pixels),
            (Channels::Color, pixels * 3),
            (Channels::All, 65_536),
        ] {
            let calls = AtomicUsize::new(0);
            let out = apply(&img, ch, |v| {
                calls.fetch_add(1, Ordering::Relaxed);
                v
            })
            .unwrap();
            assert!(out.same_pixels(&img));
            assert_eq!(calls.load(Ordering::Relaxed), expected, "{ch:?}");
        }
    }

    #[test]
    fn u16_gamma_on_small_crops_matches_the_table_for_every_value() {
        // 各チャネルに全 65,536 階調が 1 回ずつ現れる。画像全体では表を引き、
        // 32×32 の切り抜きでは同じ入力を値ごとに計算する。
        let img = testutil::from_fn::<u16>(256, 256, Layout::Bgra, |x, y, c| {
            (y * 256 + x + c as u32 * 17_357) as u16
        });
        for g in [f64::from_bits(1), 0.45, 2.2, f64::MAX] {
            for ch in [Channels::Color, Channels::Alpha, Channels::All] {
                let full = gamma(&img, g, ch).unwrap();
                for y in (0..256).step_by(32) {
                    for x in (0..256).step_by(32) {
                        let rect = miwake_core::Rect::new(x, y, 32, 32);
                        let tile = gamma(&img.crop(rect).unwrap(), g, ch).unwrap();
                        assert!(
                            tile.same_pixels(&full.crop(rect).unwrap()),
                            "gamma={g}, {ch:?}, {rect:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn u16_and_f32_values() {
        let u =
            testutil::from_fn::<u16>(3, 1, Layout::Gray, |x, _, _| [0, 32768, 65535][x as usize]);
        assert_eq!(
            testutil::values::<u16>(&invert(&u, Channels::Color).unwrap()),
            [65535, 32767, 0]
        );
        assert_eq!(
            testutil::values::<u16>(&threshold(&u, 0.5, Channels::Color).unwrap()),
            [0, 65535, 65535]
        );
        let g = testutil::values::<u16>(&gamma(&u, 2.0, Channels::Color).unwrap());
        assert_eq!(g[1], u16::from_unit(libm::pow(32768.0 / 65535.0, 0.5)));
        let f = testutil::from_fn::<f32>(3, 1, Layout::Gray, |x, _, _| [0.0, 0.5, 1.5][x as usize]);
        assert_eq!(
            testutil::values::<f32>(&invert(&f, Channels::Color).unwrap()),
            [1.0, 0.5, -0.5]
        );
        assert_eq!(
            testutil::values::<f32>(&brightness_contrast(&f, 0.5, 0.0, Channels::Color).unwrap()),
            [0.5, 1.0, 2.0]
        );
        assert_eq!(
            testutil::values::<f32>(&posterize(&f, 3, Channels::Color).unwrap()),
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

    /// 操作を、チャネルの指定 1 つについて引数ごとに当てた結果の列を作る関数。
    type ChannelOp<'a> = dyn Fn(&Image, Channels) -> Vec<Result<Image>> + 'a;

    /// 画像 `inputs` のそれぞれに、チャネルの指定 `channels` ごとに `op` を当てた結果のダイジェスト
    /// ([`testutil::digest_results`])。
    fn digest_per_channel(inputs: &[Image], channels: &[Channels], op: &ChannelOp<'_>) -> u64 {
        testutil::digest_results(inputs, |img| {
            channels.iter().flat_map(|&ch| op(img, ch)).collect()
        })
    }

    /// どの画素も同じ値の画像。色は 0.8、アルファは 0.4 で、乗算済みの印を付けると色がアルファを
    /// 超える (引き伸ばさないときに、入力をそのまま返すことが結果に出る)。
    fn uniform(format: PixelFormat) -> Image {
        let alpha = format.layout.alpha_index();
        let v = |c: usize| if Some(c) == alpha { 0.4 } else { 0.8 };
        let layout = format.layout;
        match format.sample {
            SampleType::U8 => {
                Image::from_fn_u8(5, 3, layout, |_, _, c| u8::from_unit(v(c))).unwrap()
            }
            SampleType::U16 => {
                testutil::from_fn::<u16>(5, 3, layout, |_, _, c| u16::from_unit(v(c)))
            }
            SampleType::F32 => testutil::from_fn::<f32>(5, 3, layout, |_, _, c| v(c) as f32),
        }
    }

    /// すべての形式と乗算済みの印の有無で、端の値を混ぜた画像と一様な画像、その切り出したビューに
    /// 当てた結果 (画素、形式、ICC、エラーの種別と文) を、チャネルの指定 (エラーになる組を含む) と
    /// 引数 (エラーになるものを含む) の組ごとに固定する。行の束をいくつもまたぐ大きさは、色の
    /// チャネルについて、1 スレッドと 8 スレッドで同じことも確かめる。
    #[test]
    fn results_are_pinned_on_every_format() {
        let mut small = testutil::every_kind_of_image(9, 7, 91);
        for format in testutil::all_formats() {
            small.push(uniform(format));
            small.push(uniform(format).with_premultiplied(true));
        }
        // 300x400 は直列で 2 束、600x500 は並列
        let large = [
            (300, 400, SampleType::U8, Layout::Rgba, true),
            (600, 500, SampleType::U16, Layout::Gray, false),
            (600, 500, SampleType::F32, Layout::Bgra, true),
        ]
        .map(|(w, h, sample, layout, premultiplied)| {
            testutil::noise_with_edges(w, h, PixelFormat::new(sample, layout), 92)
                .with_premultiplied(premultiplied)
        });
        let channels = [
            Channels::Color,
            Channels::All,
            Channels::Alpha,
            Channels::Named(NamedChannels::R | NamedChannels::B),
            Channels::Named(NamedChannels::Y),
            Channels::Mask(0b10),
        ];
        let levels_params = [
            Levels {
                black: 0.1,
                white: 0.8,
                gamma: 1.7,
                out_black: 0.05,
                out_white: 0.9,
            },
            Levels {
                out_black: 1.0,
                out_white: 0.0,
                ..Levels::default()
            },
            Levels {
                black: 0.2,
                white: 0.2,
                ..Levels::default()
            },
        ];
        let curve_points: [&[(f64, f64)]; 3] = [
            &[(0.0, 0.1), (0.3, 0.5), (1.0, 0.9)],
            &[(0.0, 1.0), (1.0, 0.0)],
            &[(0.5, 0.5)],
        ];
        let tables: [&[f64]; 3] = [&[1.0, 0.0, 1.0], &[0.2, 0.9, 0.4, 0.7, 0.1], &[0.5]];
        let table_u8: [u8; 256] = std::array::from_fn(|i| testutil::hash(i as u32, 0, 0, 93) as u8);
        let ops: [(&str, &ChannelOp<'_>); 12] = [
            ("levels", &|img, ch| {
                levels_params.iter().map(|p| levels(img, p, ch)).collect()
            }),
            ("gamma", &|img, ch| {
                [2.2, 1.0, 0.45, 0.0].map(|g| gamma(img, g, ch)).into()
            }),
            ("brightness_contrast", &|img, ch| {
                [
                    (0.1, 0.3),
                    (-0.2, -0.5),
                    (0.25, 0.0),
                    (0.0, 1.0),
                    (1.5, 0.0),
                ]
                .map(|(b, c)| brightness_contrast(img, b, c, ch))
                .into()
            }),
            ("curves", &|img, ch| {
                curve_points.map(|pts| curves(img, pts, ch)).into()
            }),
            ("auto_level", &|img, ch| vec![auto_level(img, ch)]),
            ("contrast_stretch", &|img, ch| {
                [(0.1, 0.2), (0.6, 0.5)]
                    .map(|(b, w)| contrast_stretch(img, b, w, ch))
                    .into()
            }),
            ("normalize", &|img, ch| vec![normalize(img, ch)]),
            ("invert", &|img, ch| vec![invert(img, ch)]),
            ("threshold", &|img, ch| {
                [0.5, f64::NAN].map(|v| threshold(img, v, ch)).into()
            }),
            ("posterize", &|img, ch| {
                [4, 2, 1].map(|l| posterize(img, l, ch)).into()
            }),
            ("lut", &|img, ch| tables.map(|t| lut(img, t, ch)).into()),
            ("lut_u8", &|img, ch| vec![lut_u8(img, &table_u8, ch)]),
        ];
        let got: Vec<(&str, u64)> = ops
            .iter()
            .map(|&(name, op)| {
                let color = [Channels::Color];
                let one = testutil::with_threads(1, || digest_per_channel(&large, &color, op));
                let eight = testutil::with_threads(8, || digest_per_channel(&large, &color, op));
                assert_eq!(one, eight, "{name} differs between 1 and 8 threads");
                let mut d = testutil::Digest::new();
                d.count(digest_per_channel(&small, &channels, op));
                d.count(one);
                (name, d.finish())
            })
            .collect();
        testutil::assert_digests(
            &got,
            &[
                ("levels", 0xE9A649FCD34B5841),
                ("gamma", 0x55F2AAA4EFF77F6D),
                ("brightness_contrast", 0xE8C4F0430BC16828),
                ("curves", 0xBB717D407C4D8001),
                ("auto_level", 0x0B2AAAC723BBE452),
                ("contrast_stretch", 0xC535DC976C7F06B8),
                ("normalize", 0xF4C9636249166560),
                ("invert", 0x8675B043BF44332E),
                ("threshold", 0xA8C1A294E0D00A2F),
                ("posterize", 0xDD65387742A52DA4),
                ("lut", 0x768D55378C987C6F),
                ("lut_u8", 0xA5FB972A490BF5C3),
            ],
        );
    }

    proptest! {
        #[test]
        fn tone_tables_are_monotone(
            black in 0.0f64..0.5,
            span in 0.01f64..0.5,
            g in 0.1f64..5.0,
            ys in proptest::collection::vec(0.0f64..1.0, 2..6),
        ) {
            let ramp16 = testutil::from_fn::<u16>(65535, 1, Layout::Gray, |x, _, _| x as u16);
            let p = Levels { black, white: black + span, gamma: g, out_black: 0.0, out_white: 1.0 };
            let out = testutil::values::<u16>(&levels(&ramp16, &p, Channels::Color).unwrap());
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

        #[test]
        fn f32_posterize_and_lut_match_the_floor_reference_for_any_value(
            bits in any::<u32>(),
            unit in -0.25f32..1.25,
            levels in 2u32..,
            table in proptest::collection::vec(0.0f64..1.0, 2..40),
        ) {
            // f32 の任意のビット列と、範囲の近くの値
            let values = [f32::from_bits(bits), unit];
            assert_f32_matches(
                &values,
                "posterize",
                |img| posterize(img, levels, Channels::Color).unwrap(),
                |v| posterize_reference(v, levels),
            );
            assert_f32_matches(
                &values,
                "lut",
                |img| lut(img, &table, Channels::Color).unwrap(),
                |v| lut_reference(v, &table),
            );
        }
    }
}
