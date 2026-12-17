use miwake_core::{Error, Result};

/// 照合の指標。
///
/// 別名の 6 つ (`ccoeff_normed`、`ccorr_normed`、`sqdiff`、`sqdiff_normed`、`ccorr`、`ccoeff`) は
/// OpenCV の `TM_*` と同じ定義。複数チャネルでは全チャネルの和で 1 つのスコアを出す。
///
/// # 値の範囲
///
/// 各指標の説明にある範囲は、サンプルが公称の範囲 (`u8` は 0〜255、`u16` は 0〜65535、`f32` は 0〜1)
/// にあるときのもの。整数の画像はいつもこの範囲にある。`f32` の画像は負の値や 1 を超える値も持てて、
/// そのときも有限の値なら定義の式どおりに計算し、スコアを公称の範囲に切り詰めない。範囲が広がるのは次の 3 つ。
///
/// - `ncc`: 積和が負になりうるので、符号つきの -1〜1 になる (負の相関を 0 にしない)。
/// - `ccorr`: 負になりうる。
/// - `sad_normed`: 差の絶対値が 1 を超えうるので、0 より小さくなりうる (1 を超えることはない)。
///
/// ほかの指標の範囲は入力によらない。`zncc` は -1〜1、`ssd`・`ssd_normed`・`sad` は 0 以上、
/// `ccoeff` は符号つき、`exact` は 0 か 1。正規化しない指標 (`ssd`、`ccorr`、`ccoeff`、`sad`) の
/// 値の大きさは、画素の数とサンプルの大きさで決まる。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Metric {
    /// 小さいテンプレートと単色は画素差、それ以外は ZNCC。
    #[default]
    Auto,
    /// 最大のチャネル差を公称最大値で割り、1 から引いた類似度。
    ///
    /// スコアは最大の差だけで決まるので、同じスコアの位置が並びやすい。スコアが同じ位置は、差の二乗の
    /// 平均 (照合する全要素の差の二乗和を、要素の数で割った値) が小さいほうを先にする。それも同じなら
    /// 位置の順 (上、次に左)。しきい値と比べるのはスコアだけ。
    Pixel,
    /// 平均を引いた正規化相互相関 (OpenCV の `TM_CCOEFF_NORMED`)。-1〜1、大きいほど良い。
    /// 窓の分散が 0 なら 0。テンプレートの分散が 0 なら定義できないのでエラー。
    Zncc,
    /// 正規化相互相関 (`TM_CCORR_NORMED`)。0〜1 (`f32` の画像に負の値があれば -1〜1)、大きいほど良い。
    /// 窓かテンプレートの二乗和が 0 なら 0。
    Ncc,
    /// 差の二乗和 (`TM_SQDIFF`)。0 以上、小さいほど良い。
    Ssd,
    /// 正規化した差の二乗和 (`TM_SQDIFF_NORMED`)。`SSD / √(窓の二乗和 × テンプレートの二乗和)`。
    /// 0 以上 (上限はない)、小さいほど良い。分母が 0 なら 1。
    SsdNormed,
    /// 相互相関 (`TM_CCORR`)。積和そのもの。0 以上 (`f32` の画像に負の値があれば負にもなる)、大きいほど良い。
    Ccorr,
    /// 平均を引いた相互相関 (`TM_CCOEFF`)。符号つき、大きいほど良い。
    Ccoeff,
    /// 差の絶対値の和。0 以上、小さいほど良い。
    Sad,
    /// `1 - SAD / (最大値 × 要素数)`。最大値は `u8` が 255、`u16` が 65535、`f32` が 1。
    /// 0〜1 (`f32` の画像に 0〜1 の外の値があれば 0 より小さくもなる)、大きいほど良い。
    SadNormed,
    /// すべての要素で差が許容差以内なら一致 (スコア 1)、そうでなければ 0。許容差は
    /// [`MatchOptions::tolerance`](crate::MatchOptions::tolerance) で、要素の差 d が
    /// `d / 最大値 ≤ tolerance` なら許容差以内 (最大値は [`Metric::SadNormed`] と同じ)。
    Exact,
}

impl Metric {
    /// すべての指標。
    pub const ALL: [Metric; 11] = [
        Metric::Auto,
        Metric::Pixel,
        Metric::Zncc,
        Metric::Ncc,
        Metric::Ssd,
        Metric::SsdNormed,
        Metric::Ccorr,
        Metric::Ccoeff,
        Metric::Sad,
        Metric::SadNormed,
        Metric::Exact,
    ];

    /// 名前。
    pub const fn name(self) -> &'static str {
        match self {
            Metric::Auto => "auto",
            Metric::Pixel => "pixel",
            Metric::Zncc => "zncc",
            Metric::Ncc => "ncc",
            Metric::Ssd => "ssd",
            Metric::SsdNormed => "ssd_normed",
            Metric::Ccorr => "ccorr",
            Metric::Ccoeff => "ccoeff",
            Metric::Sad => "sad",
            Metric::SadNormed => "sad_normed",
            Metric::Exact => "exact",
        }
    }

    /// 名前か OpenCV の別名から作る (`TM_` の接頭辞と大文字小文字は無視する)。
    pub fn parse(name: &str) -> Result<Metric> {
        let lower = name.trim().to_ascii_lowercase();
        let key = lower.strip_prefix("tm_").unwrap_or(&lower);
        match key {
            "auto" => Ok(Metric::Auto),
            "pixel" => Ok(Metric::Pixel),
            "zncc" | "ccoeff_normed" => Ok(Metric::Zncc),
            "ncc" | "ccorr_normed" => Ok(Metric::Ncc),
            "ssd" | "sqdiff" => Ok(Metric::Ssd),
            "ssd_normed" | "sqdiff_normed" => Ok(Metric::SsdNormed),
            "ccorr" => Ok(Metric::Ccorr),
            "ccoeff" => Ok(Metric::Ccoeff),
            "sad" => Ok(Metric::Sad),
            "sad_normed" => Ok(Metric::SadNormed),
            "exact" => Ok(Metric::Exact),
            _ => Err(Error::invalid(format!(
                "unknown metric {name:?} (expected one of auto, pixel, zncc, ncc, ssd, ssd_normed, ccorr, ccoeff, sad, sad_normed, exact)"
            ))),
        }
    }

    /// 大きいほど良い指標かどうか。
    pub const fn higher_is_better(self) -> bool {
        !matches!(self, Metric::Ssd | Metric::SsdNormed | Metric::Sad)
    }

    /// 既定のしきい値。`None` の指標は、しきい値の指定が必須。
    /// `auto` は、テンプレートを見て指標を決めてから、その指標の既定値を使う (ここでは `None` を返す)。
    pub const fn default_threshold(self) -> Option<f64> {
        match self {
            Metric::Zncc | Metric::Ncc | Metric::SadNormed => Some(0.8),
            Metric::Pixel => Some(0.95),
            Metric::Exact => Some(1.0),
            _ => None,
        }
    }

    /// 積和 (相互相関) から求まる指標かどうか。
    pub(crate) const fn is_correlation(self) -> bool {
        matches!(
            self,
            Metric::Zncc
                | Metric::Ncc
                | Metric::Ssd
                | Metric::SsdNormed
                | Metric::Ccorr
                | Metric::Ccoeff
        )
    }
}

/// しきい値の指定。
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum Threshold {
    /// 指標の既定値を使う。既定値の無い指標ではエラー。
    #[default]
    Default,
    /// この値。大きいほど良い指標では「以上」、小さいほど良い指標では「以下」が検出になる。
    Value(f64),
    /// しきい値なし。`find` は最良の 1 件を返す。
    Off,
}

impl Threshold {
    /// 指標に応じて解決する。`None` はしきい値なし。
    pub(crate) fn resolve(self, metric: Metric) -> Result<Option<f64>> {
        match self {
            Threshold::Value(v) if v.is_nan() => Err(Error::invalid("threshold must not be NaN")),
            Threshold::Value(v) => Ok(Some(v)),
            Threshold::Off => Ok(None),
            Threshold::Default => match metric.default_threshold() {
                Some(v) => Ok(Some(v)),
                None => Err(Error::invalid(format!(
                    "metric {} has no default threshold; pass a threshold, or turn it off to get the best match",
                    metric.name()
                ))),
            },
        }
    }
}
