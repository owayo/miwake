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
/// そのときも有限の値なら定義の式どおりに計算し、スコアを公称の範囲に切り詰めない。範囲が広がるのは次の 5 つ。
///
/// - `pixel`: 公称の範囲では 0〜1。差の絶対値が 1 を超えうるので、0 より小さくなりうる (1 を超える
///   ことはない)。
/// - `pixel_rms`: `pixel` と同じ (公称の範囲では 0〜1。0 より小さくなりうるが、1 を超えることはない)。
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
    /// 最大のチャネル差と、差の二乗平均平方根 (RMS) の 3 倍の、小さいほうを公称最大値で割り、1 から
    /// 引いた類似度。少数の要素に差が集中していても、窓全体の二乗誤差が小さければ高いスコアになる。
    ///
    /// D を最大のチャネル差、Q を差の二乗和、n を照合する要素の数 (マスクの内側の画素の数 × 照合する
    /// チャネルの数)、L を公称最大値とすると、スコアは `1 - min(D, 3√(Q/n)) / L`。[`Metric::Pixel`] の
    /// スコア `1 - D / L` より低くなることはない。整数の画像では、`D²n ≤ 9Q` (整数で正確に比べる) なら
    /// `Pixel` と同じビット列になる。照合する要素が 9 個以下なら、いつもそうなる (`Q ≥ D²` なので)。
    ///
    /// しきい値 t を通るのは、全要素の差が許容差 `(1 - t)L` 以内の位置 (`Pixel` と同じ) と、RMS が
    /// 許容差の 1/3 以内の位置。後者の二乗誤差は、全要素が許容差だけ違うときの 1/9 以下で、許容差を
    /// 超える要素は全体の 1/9 より少ない。許容差を少し超える要素が輪郭などに少数あるだけの位置
    /// (描き直しでアンチエイリアスの縁がわずかに動いた、など) を一致とみなすための指標。差の大きい
    /// 要素がまとまっている位置 (図柄や数字が違う) は、二乗誤差が大きくなるので通らない。
    ///
    /// スコアが同じ位置の順は `Pixel` と同じ (差の二乗の平均が小さいほうが先、次に位置の順)。
    PixelRms,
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
    pub const ALL: [Metric; 12] = [
        Metric::Auto,
        Metric::Pixel,
        Metric::PixelRms,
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
            Metric::PixelRms => "pixel_rms",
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
            "pixel_rms" => Ok(Metric::PixelRms),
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
                "unknown metric {name:?} (expected one of auto, pixel, pixel_rms, zncc, ncc, ssd, ssd_normed, ccorr, ccoeff, sad, sad_normed, exact)"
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
            Metric::Pixel | Metric::PixelRms => Some(0.95),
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
    /// しきい値なし。`find` は最良の 1 件を返す。`find_all` はすべての位置を候補にし、
    /// 重なりの除去と `limit` だけで絞る。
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
