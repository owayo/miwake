use miwake_core::{Error, Result};

/// 照合の指標。
///
/// 別名の 6 つ (`ccoeff_normed`、`ccorr_normed`、`sqdiff`、`sqdiff_normed`、`ccorr`、`ccoeff`) は
/// OpenCV の `TM_*` と同じ定義。複数チャネルでは全チャネルの和で 1 つのスコアを出す。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Metric {
    /// 平均を引いた正規化相互相関 (OpenCV の `TM_CCOEFF_NORMED`)。-1〜1、大きいほど良い。
    #[default]
    Zncc,
    /// 正規化相互相関 (`TM_CCORR_NORMED`)。0〜1、大きいほど良い。
    Ncc,
    /// 差の二乗和 (`TM_SQDIFF`)。小さいほど良い。
    Ssd,
    /// 正規化した差の二乗和 (`TM_SQDIFF_NORMED`)。小さいほど良い。
    SsdNormed,
    /// 相互相関 (`TM_CCORR`)。大きいほど良い。
    Ccorr,
    /// 平均を引いた相互相関 (`TM_CCOEFF`)。大きいほど良い。
    Ccoeff,
    /// 差の絶対値の和。小さいほど良い。
    Sad,
    /// `1 - SAD / (最大値 × 要素数)`。0〜1、大きいほど良い。
    SadNormed,
    /// すべての要素で差が許容差以内なら一致 (スコア 1)。
    Exact,
}

impl Metric {
    /// すべての指標。
    pub const ALL: [Metric; 9] = [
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
                "unknown metric {name:?} (expected one of zncc, ncc, ssd, ssd_normed, ccorr, ccoeff, sad, sad_normed, exact)"
            ))),
        }
    }

    /// 大きいほど良い指標かどうか。
    pub const fn higher_is_better(self) -> bool {
        !matches!(self, Metric::Ssd | Metric::SsdNormed | Metric::Sad)
    }

    /// 既定のしきい値。`None` の指標は、しきい値の指定が必須。
    pub const fn default_threshold(self) -> Option<f64> {
        match self {
            Metric::Zncc | Metric::Ncc | Metric::SadNormed => Some(0.8),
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
