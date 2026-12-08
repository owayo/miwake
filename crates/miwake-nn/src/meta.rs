//! モデルのメタデータ (公開する型)。どれも読み込み時に検証済みで、変更はできない。

/// モデルの種類。meta の `kind`。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ModelKind {
    /// 行画像の文字認識 (CTC)。`"ocr.recognition.ctc"`。[`ModelMeta::recognition`] が必ずある。
    OcrRecognitionCtc,
    /// DB 行検出。入力の各画素に文字領域の確率を返す。
    OcrDetectionDb,
}

impl ModelKind {
    /// meta での名前。
    pub const fn name(self) -> &'static str {
        match self {
            ModelKind::OcrDetectionDb => "ocr.detection.db",
            ModelKind::OcrRecognitionCtc => "ocr.recognition.ctc",
        }
    }

    pub(crate) fn parse(name: &str) -> Option<ModelKind> {
        match name {
            "ocr.detection.db" => Some(ModelKind::OcrDetectionDb),
            "ocr.recognition.ctc" => Some(ModelKind::OcrRecognitionCtc),
            _ => None,
        }
    }
}

/// テンソルの次元 (と slice の端)。0 以上の定数か、記号の一次式 `floor((S × mul + add) / div)`。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dim {
    /// 定数。
    Const(i64),
    /// 記号 `symbol` (記号の表の番号) の一次式。`mul >= 0`、`div >= 1`、割り算は floor。
    Expr {
        symbol: usize,
        mul: i64,
        add: i64,
        div: i64,
    },
}

impl Dim {
    /// 記号の値を入れて評価する。記号が無いか、途中であふれたら `None`。
    pub fn eval(&self, symbols: &[i64]) -> Option<i64> {
        match *self {
            Dim::Const(c) => Some(c),
            Dim::Expr {
                symbol,
                mul,
                add,
                div,
            } => {
                if div <= 0 {
                    return None;
                }
                symbols
                    .get(symbol)?
                    .checked_mul(mul)?
                    .checked_add(add)
                    .map(|v| v.div_euclid(div))
            }
        }
    }

    /// 記号そのもの (`mul = 1`、`add = 0`、`div = 1`) なら、その番号。
    pub fn as_symbol(&self) -> Option<usize> {
        match *self {
            Dim::Expr {
                symbol,
                mul: 1,
                add: 0,
                div: 1,
            } => Some(symbol),
            _ => None,
        }
    }
}

/// 入力の大きさを表す記号 (例: 幅 `W`)。実行時の入力で値が決まる。
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Symbol {
    pub name: String,
    /// 最小値 (1 以上)。
    pub min: usize,
    /// 最大値。
    pub max: usize,
    /// この数の倍数だけを受ける。
    pub multiple_of: usize,
}

impl Symbol {
    /// `value` を受けるかどうか。
    pub fn accepts(&self, value: usize) -> bool {
        (self.min..=self.max).contains(&value) && value.is_multiple_of(self.multiple_of)
    }

    /// 受ける値を小さい順に返す。
    pub fn values(&self) -> impl Iterator<Item = usize> + '_ {
        (self.min..=self.max).filter(|v| v.is_multiple_of(self.multiple_of))
    }
}

/// グラフの入力か出力の宣言。
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ValueSpec {
    pub name: String,
    pub dims: Vec<Dim>,
}

/// 文字認識の仕様 (kind が [`ModelKind::OcrRecognitionCtc`] のとき)。
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct RecognitionSpec {
    /// 入力の作り方。
    pub input: InputSpec,
    /// 出力の意味。
    pub output: OutputSpec,
    /// クラス ID から文字列への表。
    pub classes: ClassTable,
}

/// 入力の作り方。行画像を、高さ `height`・幅 `width` の NCHW の `f32` (N = 1) にする。
///
/// 手順は 色の変換 → 縮尺 → 正規化 → 右の埋め草。式の細部 (丸め、演算の順) は `docs/model-format.md`。
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct InputSpec {
    /// チャネル数 (3)。
    pub channels: usize,
    /// 高さ (48)。
    pub height: usize,
    /// 幅の最小値。
    pub min_width: usize,
    /// 幅の最大値 (2048)。
    pub max_width: usize,
    /// 幅はこの数の倍数 (8)。
    pub width_multiple: usize,
    /// 色の変換。
    pub color: ColorConversion,
    /// 縮尺の規則。
    pub resize: Resize,
    /// 正規化。
    pub normalize: Normalize,
    /// 本体より右の埋め草の値 (正規化の後の値)。
    pub pad_value: f32,
}

impl InputSpec {
    /// 幅 `width` の入力の形 `[1, channels, height, width]`。
    pub fn shape(&self, width: usize) -> [usize; 4] {
        [1, self.channels, self.height, width]
    }

    /// 幅 `width` を受けるかどうか。
    pub fn accepts_width(&self, width: usize) -> bool {
        (self.min_width..=self.max_width).contains(&width)
            && width.is_multiple_of(self.width_multiple)
    }

    /// 高さ `crop_height`・幅 `crop_width` の行画像を、縦横比を保って高さ [`InputSpec::height`] に
    /// 縮尺したときの内容の幅。どちらかが 0 なら `None`。
    ///
    /// `round(crop_width × (height / crop_height))` を `1..=max_width` に収める。比と積は `f32` で
    /// 計算し、丸めは 0 から遠い方へ (`f32::round`)。たとえば高さ 48 のモデルで、高さ 32・幅 100 の
    /// 行画像は幅 150 になる。
    pub fn content_width(&self, crop_width: usize, crop_height: usize) -> Option<usize> {
        if crop_width == 0 || crop_height == 0 {
            return None;
        }
        let scale = self.height as f32 / crop_height as f32;
        let width = (crop_width as f32 * scale).round().max(1.0) as usize;
        Some(width.min(self.max_width))
    }

    /// 内容の幅 `content_width` から入力の幅を決める。`1..=max_width` に収めてから
    /// [`InputSpec::width_multiple`] の倍数に切り上げ、[`InputSpec::min_width`] 以上にする。
    /// 結果はいつも [`InputSpec::accepts_width`] を満たす。内容より右は
    /// [`InputSpec::pad_value`] で埋める。
    pub fn input_width(&self, content_width: usize) -> usize {
        let content = content_width.clamp(1, self.max_width);
        (content.div_ceil(self.width_multiple) * self.width_multiple).max(self.min_width)
    }
}

/// 色の変換。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ColorConversion {
    /// `"gray_bt601_q8"`。8 bit の RGB (アルファは無視) から `gray = (77·R + 150·G + 29·B) >> 8`
    /// (整数、切り捨て) を作り、同じ値をすべてのチャネルに入れる。グレーの入力はそのまま使う
    /// (係数の和が 256 なので、R = G = B なら値が変わらない)。
    GrayBt601Q8,
}

/// 縮尺の規則。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Resize {
    /// `"bilinear_asymmetric"`。縦横比を保って高さを合わせ、幅は四捨五入 (0 から遠い方) で
    /// `1..=max_width` に収める。標本の位置は `dst × src / dst` (半画素のずれなし)、端は複製、
    /// 計算はすべて `f32`。
    BilinearAsymmetric,
}

/// 正規化 `v = p × scale + offset` (`f32`、積と和を別々に丸める)。`p` は補間した 0〜255 の値で、
/// 整数に丸めない。
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Normalize {
    pub scale: f32,
    pub offset: f32,
}

impl Normalize {
    /// 1 画素を正規化する。
    pub fn apply(&self, p: f32) -> f32 {
        p * self.scale + self.offset
    }
}

/// 出力 `[N, T, C]` (N = 1、T はフレーム、C はクラス) の値の意味。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum OutputValues {
    /// Softmax の後の確率。
    Probabilities,
    /// Softmax の前の値。
    Logits,
    /// 確率の自然対数。
    LogProbabilities,
}

impl OutputValues {
    /// meta での名前。
    pub const fn name(self) -> &'static str {
        match self {
            OutputValues::Probabilities => "probabilities",
            OutputValues::Logits => "logits",
            OutputValues::LogProbabilities => "log_probabilities",
        }
    }
}

/// 出力の意味。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct OutputSpec {
    pub values: OutputValues,
    /// CTC の blank のクラス ID。
    pub blank: usize,
}

/// クラス ID から文字列への表。長さは出力の最後の軸 (C) と同じ。
///
/// 1 つのクラスが 2 文字以上のこともある (国旗の絵文字など)。表は変換器が確定させたもので、読み込み時に
/// 追加・重複の除去・並べ替えはしない。同じ文字列が複数の ID にあることもあるので、CTC の連続の畳み込みは
/// 文字列ではなく ID で判定すること。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClassTable {
    pub(crate) labels: Vec<Option<String>>,
    pub(crate) blank: usize,
}

impl ClassTable {
    /// クラスの数 (blank を含む)。
    pub fn len(&self) -> usize {
        self.labels.len()
    }

    /// 空かどうか (読み込んだ表は空にならない)。
    pub fn is_empty(&self) -> bool {
        self.labels.is_empty()
    }

    /// blank の ID。
    pub fn blank(&self) -> usize {
        self.blank
    }

    /// ID の文字列。blank と範囲外は `None`。
    pub fn label(&self, id: usize) -> Option<&str> {
        self.labels.get(id).and_then(|l| l.as_deref())
    }

    /// ID の順に、文字列 (blank は `None`) を返す。
    pub fn iter(&self) -> impl Iterator<Item = Option<&str>> + '_ {
        self.labels.iter().map(|l| l.as_deref())
    }
}

/// 元のファイル (上流での場所と SHA-256)。
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SourceFile {
    /// 上流のリポジトリの中の場所 (ローカルのパスではない)。
    pub path: String,
    /// 小文字の 16 進。
    pub sha256: String,
}

/// 変換器。
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ConverterInfo {
    pub name: String,
    pub version: String,
    /// 変換時のオプション (JSON のオブジェクトの文字列)。
    pub options: String,
}

/// 出自。
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Provenance {
    /// 上流の公開 ID (例: `huggingface:org/name`)。手元で作ったモデルは `None`。
    pub repository: Option<String>,
    /// 上流の revision。
    pub revision: Option<String>,
    /// 元の重み。
    pub model: SourceFile,
    /// 元の文字表 (文字認識のとき)。
    pub charset: Option<SourceFile>,
    /// ライセンスの SPDX 識別子。
    pub license: String,
    pub converter: ConverterInfo,
}

/// golden の許容誤差。`|実測 − 記録| <= abs + rel × |記録|` なら一致とみなす。
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Tolerance {
    pub abs: f32,
    pub rel: f32,
}

impl Tolerance {
    /// 記録した値 `expected` に対する許容幅。
    pub fn band(&self, expected: f32) -> f32 {
        self.abs + self.rel * expected.abs()
    }
}

/// 1 つの幅での記録。
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct GoldenRecord {
    /// 入力の乱数の種。
    pub seed: u32,
    /// 入力の幅。
    pub width: usize,
    /// 出力の形。
    pub output_shape: Vec<usize>,
    /// フレームごとの上位 2 クラス `[(ID, 値), (ID, 値)]`。1 位が argmax (同点は小さい ID)。
    pub top2: Vec<[(usize, f32); 2]>,
}

/// DB の確率マップ。入力は高さ・幅・種から再現する。
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct GoldenMap {
    pub seed: u32,
    pub size: [usize; 2],
    pub probabilities: Vec<f32>,
}

/// DB の BGR 入力と同じ解像度の確率マップに対応する寸法。
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct DetectionSpec {
    pub height: Symbol,
    pub width: Symbol,
}

/// golden (変換時に ONNX Runtime で測った出力)。
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct GoldenSpec {
    pub tolerance: Tolerance,
    pub records: Vec<GoldenRecord>,
    pub maps: Vec<GoldenMap>,
}

/// モデルのメタデータ。
#[derive(Clone, Debug)]
pub struct ModelMeta {
    pub(crate) version: (u32, u32),
    pub(crate) kind: ModelKind,
    pub(crate) symbols: Vec<Symbol>,
    pub(crate) input: ValueSpec,
    pub(crate) output: ValueSpec,
    pub(crate) recognition: Option<RecognitionSpec>,
    pub(crate) detection: Option<DetectionSpec>,
    pub(crate) provenance: Provenance,
    pub(crate) golden: GoldenSpec,
    pub(crate) nodes: usize,
    pub(crate) parameters: usize,
}

impl ModelMeta {
    /// ファイルの形式の版 `(major, minor)`。
    pub fn format_version(&self) -> (u32, u32) {
        self.version
    }

    /// モデルの種類。
    pub fn kind(&self) -> ModelKind {
        self.kind
    }

    /// 入力の大きさを表す記号。
    pub fn symbols(&self) -> &[Symbol] {
        &self.symbols
    }

    /// グラフの入力。
    pub fn input(&self) -> &ValueSpec {
        &self.input
    }

    /// グラフの出力。
    pub fn output(&self) -> &ValueSpec {
        &self.output
    }

    /// 文字認識の仕様。kind が [`ModelKind::OcrRecognitionCtc`] なら必ず `Some`。
    pub fn recognition(&self) -> Option<&RecognitionSpec> {
        self.recognition.as_ref()
    }

    /// DB 行検出モデルの入力寸法。
    pub fn detection(&self) -> Option<&DetectionSpec> {
        self.detection.as_ref()
    }

    /// 出自。
    pub fn provenance(&self) -> &Provenance {
        &self.provenance
    }

    /// golden。
    pub fn golden(&self) -> &GoldenSpec {
        &self.golden
    }

    /// 演算のノードの数。
    pub fn node_count(&self) -> usize {
        self.nodes
    }

    /// 重みの要素の数。
    pub fn parameter_count(&self) -> usize {
        self.parameters
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(min_width: usize) -> InputSpec {
        InputSpec {
            channels: 3,
            height: 48,
            min_width,
            max_width: 2048,
            width_multiple: 8,
            color: ColorConversion::GrayBt601Q8,
            resize: Resize::BilinearAsymmetric,
            normalize: Normalize {
                scale: 1.0 / 127.5,
                offset: -1.0,
            },
            pad_value: -1.0,
        }
    }

    #[test]
    fn content_width_keeps_the_aspect_ratio_within_the_limits() {
        let s = spec(8);
        assert_eq!(s.content_width(100, 32), Some(150));
        // 0.5 は 0 から遠い方へ丸める (48 / 96 × 3 = 1.5 → 2)
        assert_eq!(s.content_width(3, 96), Some(2));
        // 細すぎても 1、長すぎても max_width
        assert_eq!(s.content_width(1, 1000), Some(1));
        assert_eq!(s.content_width(100_000, 48), Some(2048));
        assert_eq!(s.content_width(usize::MAX, 1), Some(2048));
        assert_eq!(s.content_width(0, 48), None);
        assert_eq!(s.content_width(10, 0), None);
    }

    #[test]
    fn input_width_is_always_accepted() {
        for min_width in [8, 32] {
            let s = spec(min_width);
            for content in [0, 1, 7, 8, 9, 31, 150, 2047, 2048, 5000] {
                let w = s.input_width(content);
                assert!(s.accepts_width(w), "{content} -> {w}");
                assert!(w >= content.clamp(1, 2048), "{content} -> {w}");
                assert!(w < content.clamp(1, 2048) + 8 || w == min_width);
            }
        }
        assert_eq!(spec(8).input_width(150), 152);
        assert_eq!(spec(32).input_width(9), 32);
    }
}
