//! 操作が共通に使う下回り。サンプルの型ごとの読み書き、丸め、色の解釈、行の束ごとの並列化。

use std::sync::OnceLock;

use miwake_core::{Error, Image, ImageBuf, Layout, Parallelism, Result, Sample, SampleType};

/// この画素数以上の画像は、行の束ごとに並列に処理する。
pub(crate) const PARALLEL_MIN_PIXELS: u64 = 250_000;

/// 画素数 `pixels` の処理を並列にするかどうか。
pub(crate) fn is_large(pixels: u64) -> bool {
    pixels >= PARALLEL_MIN_PIXELS
}

/// 既定の束の行数。1 つの束がおよそ 64K 画素になるようにする。
pub(crate) fn default_band_rows(width: u32) -> usize {
    (65_536 / (width.max(1) as usize)).max(1)
}

/// 出力の行を `rows` 行ずつ束ねて、`f(束の最初の行, 束のバイト列)` を呼ぶ。
///
/// `parallel` なら miwake のスレッドプールの中で並列に呼ぶ (束が 1 つなら呼んだスレッドで呼ぶ)。
/// `f` は、各行の結果が束の切り方によらない作りにすること (そうすれば結果はスレッドの数で
/// 変わらない)。
pub(crate) fn for_each_band<F>(buf: &mut ImageBuf, rows: usize, parallel: bool, f: F)
where
    F: Fn(u32, &mut [u8]) + Send + Sync,
{
    // 高さで抑えてから掛ける (ストライド × 高さはバッファの大きさなので、あふれない)
    let rows = rows.clamp(1, (buf.height() as usize).max(1));
    let chunk = buf.stride() * rows;
    miwake_core::parallel::for_each_chunk_mut(
        Parallelism::Auto.when(parallel),
        buf.data_mut(),
        chunk,
        |i, band| f((i * rows) as u32, band),
    );
}

/// 出力の各行で `f(行番号, 行のバイト列)` を呼ぶ。
///
/// 行を [`default_band_rows`] 行ずつ束ね、出力が大きければ束ごとに並列に処理する。
pub(crate) fn for_each_row(buf: &mut ImageBuf, f: impl Fn(u32, &mut [u8]) + Sync + Send) {
    let parallel = is_large(buf.width() as u64 * buf.height() as u64);
    let rows = default_band_rows(buf.width());
    let stride = buf.stride();
    for_each_band(buf, rows, parallel, |y0, band| {
        for (i, out) in band.chunks_exact_mut(stride).enumerate() {
            f(y0 + i as u32, out);
        }
    });
}

/// 入力の各行を、同じ大きさの出力の各行に写す。`f(入力の行, 出力の行)`。
pub(crate) fn map_rows<S, D, F>(img: &Image, buf: &mut ImageBuf, f: F)
where
    S: Sample,
    D: Sample,
    F: Fn(&[S], &mut [D]) + Send + Sync,
{
    for_each_row(buf, |y, out| f(cast(img.row(y)), cast_mut(out)));
}

/// 1 画素のバイト数 `$bpp` ごとに、`$n` をそのバイト数の定数にして `$body` を展開する。
///
/// 1、2、3、4、6、8、12 のどれでもなければ 16 とする (どの形式の 1 画素も、このどれかの大きさ)。
macro_rules! by_pixel_bytes {
    ($bpp:expr, $n:ident => $body:expr) => {
        match $bpp {
            1 => {
                const $n: usize = 1;
                $body
            }
            2 => {
                const $n: usize = 2;
                $body
            }
            3 => {
                const $n: usize = 3;
                $body
            }
            4 => {
                const $n: usize = 4;
                $body
            }
            6 => {
                const $n: usize = 6;
                $body
            }
            8 => {
                const $n: usize = 8;
                $body
            }
            12 => {
                const $n: usize = 12;
                $body
            }
            _ => {
                const $n: usize = 16;
                $body
            }
        }
    };
}
pub(crate) use by_pixel_bytes;

/// バイト列をサンプルの列として読む。行の先頭はサンプルの大きさにそろっている。
pub(crate) fn cast<T: bytemuck::Pod>(bytes: &[u8]) -> &[T] {
    bytemuck::cast_slice(bytes)
}

/// バイト列をサンプルの列として書く。
pub(crate) fn cast_mut<T: bytemuck::Pod>(bytes: &mut [u8]) -> &mut [T] {
    bytemuck::cast_slice_mut(bytes)
}

/// サンプルの型ごとの、加工に要る計算 (正規化、丸め、アルファ、sRGB)。
///
/// サンプルの型そのもの (`u8`/`u16`/`f32`) は [`miwake_core::Sample`] が表す。
pub(crate) trait SampleMath: Sample {
    /// 正規化した値を返す (整数は最大値で割る。`f32` はそのまま)。
    fn unit(self) -> f64;
    /// 正規化した値から作る。整数は最大値を掛けて [`from_raw`](Self::from_raw) と同じに丸め、
    /// `f32` はそのまま (範囲外も残す)。
    fn from_unit(v: f64) -> Self;
    /// 生の値を返す (整数は値そのもの、`f32` は値)。
    fn raw(self) -> f64;
    /// 生の値から作る。整数は最近接 (ちょうど半分は切り上げ) に丸めて 0〜最大値に収め
    /// (NaN は 0)、`f32` はそのまま。
    ///
    /// 整数の丸めは `floor(v + 0.5)` を 0〜最大値に収めた値で、実装は `(v + 0.5) as 型` と書く。
    /// 整数への `as` は、0 の方向へ切り捨て、範囲の外を端の値にし、NaN を 0 にする。`v + 0.5` が
    /// 0 以上なら切り捨ては `floor` と同じで、負ならどちらも 0 なので、どの `v` でも同じ値になる。
    ///
    /// `floor` は呼ばない。x86_64 の既定 (SSE4.1 なし) では C ランタイムの関数の呼び出しになり、
    /// サンプルごとに呼ぶと遅く、時間も実行ファイルの中の配置と読み込まれるアドレスで変わる
    /// (<https://github.com/owayo/miwake/issues/29>)。
    fn from_raw(v: f64) -> Self;
    /// アルファとして透明かどうか (整数は 0、`f32` は 0 以下か NaN)。
    fn is_clear(self) -> bool;
    /// 非乗算の色 `s` (正規化した値) にアルファ `a` を掛けた、乗算済みの値。整数は丸めて
    /// 0〜`a` に収め、`f32` はそのまま。
    fn premultiplied(s: f64, a: Self) -> Self;
    /// sRGB で符号化した値として読み、リニアにする (整数は表を引く)。
    fn to_linear(self) -> f64;
}

/// `u8` の値ごとの、sRGB からリニアにした値。
fn linear_table_u8() -> &'static [f32] {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE.get_or_init(|| {
        (0..=255u32)
            .map(|v| srgb_to_linear(v as f64 / 255.0) as f32)
            .collect()
    })
}

/// `u16` の値ごとの、sRGB からリニアにした値。
fn linear_table_u16() -> &'static [f32] {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE.get_or_init(|| {
        (0..=65535u32)
            .map(|v| srgb_to_linear(v as f64 / 65535.0) as f32)
            .collect()
    })
}

/// 整数のサンプルの型 (`u8`/`u16`)。
pub(crate) trait IntSample: SampleMath {
    /// 最大値。
    const MAX: u32;
    /// 値。
    fn get(self) -> u32;
    /// 値から作る。`v` は `MAX` 以下であること。
    fn from_u32(v: u32) -> Self;
}

impl SampleMath for u8 {
    #[inline]
    fn unit(self) -> f64 {
        self as f64 / 255.0
    }
    #[inline]
    fn from_unit(v: f64) -> u8 {
        u8::from_raw(v * 255.0)
    }
    #[inline]
    fn raw(self) -> f64 {
        self as f64
    }
    #[inline]
    fn from_raw(v: f64) -> u8 {
        (v + 0.5) as u8
    }
    #[inline]
    fn is_clear(self) -> bool {
        self == 0
    }
    #[inline]
    fn premultiplied(s: f64, a: u8) -> u8 {
        u8::from_raw(s.clamp(0.0, 1.0) * a as f64)
    }
    #[inline]
    fn to_linear(self) -> f64 {
        linear_table_u8()[self as usize] as f64
    }
}

impl IntSample for u8 {
    const MAX: u32 = 255;
    #[inline]
    fn get(self) -> u32 {
        self as u32
    }
    #[inline]
    fn from_u32(v: u32) -> u8 {
        v as u8
    }
}

impl SampleMath for u16 {
    #[inline]
    fn unit(self) -> f64 {
        self as f64 / 65535.0
    }
    #[inline]
    fn from_unit(v: f64) -> u16 {
        u16::from_raw(v * 65535.0)
    }
    #[inline]
    fn raw(self) -> f64 {
        self as f64
    }
    #[inline]
    fn from_raw(v: f64) -> u16 {
        (v + 0.5) as u16
    }
    #[inline]
    fn is_clear(self) -> bool {
        self == 0
    }
    #[inline]
    fn premultiplied(s: f64, a: u16) -> u16 {
        u16::from_raw(s.clamp(0.0, 1.0) * a as f64)
    }
    #[inline]
    fn to_linear(self) -> f64 {
        linear_table_u16()[self as usize] as f64
    }
}

impl IntSample for u16 {
    const MAX: u32 = 65535;
    #[inline]
    fn get(self) -> u32 {
        self as u32
    }
    #[inline]
    fn from_u32(v: u32) -> u16 {
        v as u16
    }
}

impl SampleMath for f32 {
    #[inline]
    fn unit(self) -> f64 {
        self as f64
    }
    #[inline]
    fn from_unit(v: f64) -> f32 {
        v as f32
    }
    #[inline]
    fn raw(self) -> f64 {
        self as f64
    }
    #[inline]
    fn from_raw(v: f64) -> f32 {
        v as f32
    }
    #[inline]
    fn is_clear(self) -> bool {
        // 負のアルファも透明とみなす
        self.is_nan() || self <= 0.0
    }
    #[inline]
    fn premultiplied(s: f64, a: f32) -> f32 {
        (s * a as f64) as f32
    }
    #[inline]
    fn to_linear(self) -> f64 {
        srgb_to_linear(self as f64)
    }
}

/// 正規化した色を、並びのチャネル数に広げる (`pad` の `fill`、`draw_rect` の `color` の規則)。
///
/// 長さ 1 なら色のチャネルすべてに同じ値を置き、アルファは 1 にする。長さがチャネル数なら
/// そのまま (メモリ上の順) 使う。それ以外の長さと、有限でない値はエラー。
pub(crate) fn expand_color(values: &[f64], layout: Layout, what: &str) -> Result<Vec<f64>> {
    if let Some(v) = values.iter().find(|v| !v.is_finite()) {
        return Err(Error::invalid(format!(
            "{what} values must be finite (got {v})"
        )));
    }
    let n = layout.channels();
    match values.len() {
        1 => {
            let mut out = vec![values[0]; n];
            if let Some(a) = layout.alpha_index() {
                out[a] = 1.0;
            }
            Ok(out)
        }
        len if len == n => Ok(values.to_vec()),
        len => Err(Error::invalid(format!(
            "{what} has {len} values; expected 1 or {n} for a {} image",
            layout.name()
        ))),
    }
}

/// 正規化した値を 1 画素のバイト列にする。整数は丸めて収め、`f32` はそのまま。
pub(crate) fn encode_pixel(values: &[f64], sample: SampleType) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * sample.size());
    for &v in values {
        match sample {
            SampleType::U8 => out.push(u8::from_unit(v)),
            SampleType::U16 => out.extend_from_slice(&u16::from_unit(v).to_ne_bytes()),
            SampleType::F32 => out.extend_from_slice(&f32::from_unit(v).to_ne_bytes()),
        }
    }
    out
}

/// 1 画素のバイト列を、正規化した値の列にする。
pub(crate) fn decode_pixel(bytes: &[u8], sample: SampleType) -> Vec<f64> {
    match sample {
        SampleType::U8 => bytes.iter().map(|&v| v.unit()).collect(),
        SampleType::U16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| u16::from_ne_bytes(b).unit())
            .collect(),
        SampleType::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_ne_bytes(b).unit())
            .collect(),
    }
}

/// `c × a / max` を最近接に丸める (`max` は奇数なので、ちょうど半分は起きない)。
#[inline]
pub(crate) fn premultiply_int(c: u32, a: u32, max: u32) -> u32 {
    // max = 2^bits - 1。t = q × max + r とすると t >> bits は r < q なら q-1、
    // それ以外は q。1 を足して補正すると上位 bits ビットがちょうど商 q になる。
    // 最大でも 65535² + 32767 + 1 + 65535 < 2^32。
    let bits = max.count_ones();
    let t = c * a + max / 2;
    (t + 1 + (t >> bits)) >> bits
}

/// `c × max / a` を最近接 (ちょうど半分は切り上げ) に丸めて `max` に収める。`a = 0` なら 0。
#[inline]
pub(crate) fn unpremultiply_int(c: u32, a: u32, max: u32) -> u32 {
    // 先に色を a に収めると商は最大でも max。a = 0 のときも分子が 0 になり、
    // 分母を 1 にして全画素を同じ式で扱える。
    let numerator = c.min(a) * max + a / 2;
    let divisor = a.max(1);
    // 分子は u8 で 2^16 未満、u16 で 2^32 未満なので、それぞれ f32、f64 で正確に表せる。
    // 商の丸め誤差は分子 × 相対誤差 / a < 1/a。整数でない商と次の整数との間隔は
    // 1/a 以上なので、切り捨てで整数除算と同じ値になる。
    if max == 255 {
        // 2^23 を足すと f32 の間隔は 1 になり、最近接の整数が仮数部に入る。
        // 切り上がった場合だけ 1 を引く。範囲を確認する整数キャストが要らない。
        const TWO23: f32 = (1 << 23) as f32;
        let q = numerator as f32 / divisor as f32;
        let rounded = q + TWO23;
        let nearest = rounded.to_bits() - TWO23.to_bits();
        nearest - u32::from(rounded - TWO23 > q)
    } else {
        (numerator as f64 / divisor as f64) as u16 as u32
    }
}

/// sRGB で符号化した値 (0〜1) をリニアにする。範囲外もそのまま式に通す。
pub(crate) fn srgb_to_linear(v: f64) -> f64 {
    if v <= 0.040_45 {
        v / 12.92
    } else {
        libm::pow((v + 0.055) / 1.055, 2.4)
    }
}

/// リニアの値を sRGB で符号化した値にする。範囲外もそのまま式に通す。
pub(crate) fn linear_to_srgb(v: f64) -> f64 {
    if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * libm::pow(v, 1.0 / 2.4) - 0.055
    }
}

/// 並び `layout` のアルファのビット (無ければ 0)。
pub(crate) fn alpha_bit(layout: Layout) -> u8 {
    layout.alpha_index().map_or(0, |i| 1 << i)
}

/// 並び `layout` のすべてのチャネルのビット。
pub(crate) fn all_bits(layout: Layout) -> u8 {
    ((1u16 << layout.channels()) - 1) as u8
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn from_unit_rounds_half_up_and_clamps() {
        assert_eq!(u8::from_unit(0.5 / 255.0), 1);
        assert_eq!(u8::from_unit(0.499 / 255.0), 0);
        assert_eq!(u8::from_unit(-0.1), 0);
        assert_eq!(u8::from_unit(1.5), 255);
        assert_eq!(u8::from_unit(f64::NAN), 0);
        assert_eq!(u16::from_unit(f64::INFINITY), 65535);
        for v in 0..=255u8 {
            assert_eq!(u8::from_unit(v as f64 / 255.0), v);
        }
        for v in 0..=65535u16 {
            assert_eq!(u16::from_unit(v as f64 / 65535.0), v);
        }
    }

    /// 丸めの基準。`floor(v + 0.5)` を 0〜`max` に収める。NaN は 0。
    ///
    /// 実装は `floor` を呼ばない式で書いてある ([`SampleMath::from_raw`])。
    fn round_reference(v: f64, max: u32) -> u32 {
        let x = (v + 0.5).floor();
        if x >= max as f64 {
            max
        } else if x >= 0.0 {
            x as u32
        } else {
            0
        }
    }

    /// `v` を生の値として丸めた結果と、正規化した値として丸めた結果が、`u8` と `u16` の
    /// どちらでも基準と同じなら `None`。違えば、その内容。
    fn rounding_mismatch(v: f64) -> Option<String> {
        let got = [
            u8::from_raw(v) as u32,
            u16::from_raw(v) as u32,
            u8::from_unit(v) as u32,
            u16::from_unit(v) as u32,
        ];
        let want = [
            round_reference(v, 255),
            round_reference(v, 65535),
            round_reference(v * 255.0, 255),
            round_reference(v * 65535.0, 65535),
        ];
        (got != want).then(|| format!("{v:?} ({:#018x}): {got:?}, expected {want:?}", v.to_bits()))
    }

    #[test]
    fn rounding_matches_the_floor_reference() {
        let check = |v: f64| assert_eq!(rounding_mismatch(v), None);
        for v in [
            0.0,
            f64::NAN,
            f64::INFINITY,
            f64::MAX,
            f64::MIN_POSITIVE,
            // 最小の非正規化数
            f64::from_bits(1),
            // u32 と u64 の端
            4294967295.0,
            4294967296.0,
            18446744073709551616.0,
        ] {
            check(v);
            check(-v);
        }
        // 足すと 1.0 に丸まる (0.5 のすぐ下)
        assert_eq!(u8::from_raw(0.5f64.next_down()), 1);
        // 丸めの境目 (整数と、整数 + 0.5) と、その前後の値。正規化した値は、最大値で割った
        // 値とその前後 (掛け算の丸めも通る)
        for k in -2..=65538 {
            for half in [0.0, 0.5] {
                let raw = k as f64 + half;
                for v in [raw, raw / 255.0, raw / 65535.0] {
                    check(v.next_down());
                    check(v);
                    check(v.next_up());
                }
            }
        }
    }

    proptest! {
        #[test]
        fn rounding_matches_the_floor_reference_for_any_value(
            bits in any::<u64>(),
            single in any::<u32>(),
            raw in -4.0..70000.0f64,
            unit in -0.5..1.5f64,
        ) {
            // f64 のすべてのビット列、f32 から広げた値 (f32 から整数への変換が通る)、範囲の近くの値
            for v in [f64::from_bits(bits), f32::from_bits(single) as f64, raw, unit] {
                prop_assert_eq!(rounding_mismatch(v), None);
            }
        }
    }

    #[test]
    fn alpha_scaling_matches_integer_division() {
        fn check(c: u32, a: u32, max: u32) {
            let (color, alpha, limit) = (c as u64, a as u64, max as u64);
            let premul = (color * alpha + limit / 2) / limit;
            let straight = (color * limit + alpha / 2)
                .checked_div(alpha)
                .unwrap_or(0)
                .min(limit);
            assert_eq!(premultiply_int(c, a, max) as u64, premul, "{c}, {a}, {max}");
            assert_eq!(
                unpremultiply_int(c, a, max) as u64,
                straight,
                "{c}, {a}, {max}"
            );
        }
        for a in 0..=255 {
            for c in 0..=255 {
                check(c, a, 255);
            }
        }
        // u16 は全アルファについて両端、半分、飽和の境界とその前後を調べる。
        for a in 0..=65535u32 {
            for c in [
                0,
                1,
                a / 2,
                a.saturating_sub(1),
                a,
                (a + 1).min(65535),
                65534,
                65535,
            ] {
                check(c, a, 65535);
            }
        }
    }

    #[test]
    fn premultiply_round_trip_is_exact_for_opaque() {
        for c in 0..=255 {
            assert_eq!(premultiply_int(c, 255, 255), c);
            assert_eq!(unpremultiply_int(c, 255, 255), c);
        }
        assert_eq!(premultiply_int(255, 128, 255), 128);
        assert_eq!(premultiply_int(100, 3, 255), 1);
        assert_eq!(unpremultiply_int(1, 3, 255), 85);
        assert_eq!(unpremultiply_int(7, 0, 255), 0);
        assert_eq!(unpremultiply_int(200, 100, 255), 255);
        assert_eq!(premultiply_int(65535, 65535, 65535), 65535);
    }

    #[test]
    fn expand_color_rules() {
        assert_eq!(
            expand_color(&[0.5], Layout::Rgba, "fill").unwrap(),
            vec![0.5, 0.5, 0.5, 1.0]
        );
        assert_eq!(
            expand_color(&[0.5], Layout::Gray, "fill").unwrap(),
            vec![0.5]
        );
        assert_eq!(
            expand_color(&[0.1, 0.2], Layout::GrayA, "fill").unwrap(),
            vec![0.1, 0.2]
        );
        assert!(expand_color(&[0.1, 0.2], Layout::Rgb, "fill").is_err());
        assert!(expand_color(&[], Layout::Rgb, "fill").is_err());
        assert!(expand_color(&[f64::NAN], Layout::Rgb, "fill").is_err());
    }

    #[test]
    fn srgb_round_trip() {
        for i in 0..=100 {
            let v = i as f64 / 100.0;
            assert!((linear_to_srgb(srgb_to_linear(v)) - v).abs() < 1e-12);
        }
    }
}
