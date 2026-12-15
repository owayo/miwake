//! `.mwk` 形式のニューラルネットのモデルを読み込み、CPU で推論する (純 Rust)。
//!
//! いま扱うのは行画像の文字認識 (CTC) のモデル ([`ModelKind::OcrRecognitionCtc`])。ファイルの形式は
//! `docs/model-format.md`、ONNX からの変換と検証は `tools/model-convert` にある。
//!
//! # 使い方
//!
//! ```no_run
//! use miwake_nn::{Model, RunOptions, Tensor};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let model = Model::open("miwake-ocr-ja.mwk")?;
//! let rec = model.meta().recognition().ok_or("not a recognition model")?;
//!
//! // 行画像を前処理した値 (rec.input の手順で作る)。ここでは幅 320 の埋め草だけの入力
//! let width = 320;
//! assert!(rec.input.accepts_width(width));
//! let shape = rec.input.shape(width);
//! let input = Tensor::new(shape.to_vec(), vec![rec.input.pad_value; shape.iter().product()])?;
//!
//! // 出力は [1, T, C] (フレーム × クラス)
//! let output = model.run(&input, &RunOptions::default())?;
//!
//! // CTC の貪欲な復号: フレームごとの argmax (同じ値なら小さい ID) を ID で畳み、blank を除く
//! let classes = &rec.classes;
//! let mut text = String::new();
//! let mut prev = None;
//! for frame in output.data().chunks_exact(classes.len()) {
//!     let id = (1..frame.len()).fold(0, |best, i| if frame[i] > frame[best] { i } else { best });
//!     if prev != Some(id) && id != classes.blank() {
//!         text.push_str(classes.label(id).unwrap_or_default());
//!     }
//!     prev = Some(id);
//! }
//! # Ok(())
//! # }
//! ```
//!
//! # 数値
//!
//! 重みは `f16` か `f32` で保存する。`f16` の重みは `f32` に広げてから使う (誤差は出ない)。
//! 4096 要素以上の定数は `f16` のまま持ち、読む演算が動くときに広げる。計算はすべて `f32` で、積和は
//! 決まった順に積と和を別々に丸める (FMA は使わない)。そのため [`Path::Auto`] (AVX2 などの速い
//! カーネル) と [`Path::Reference`] (1 スレッドのスカラ) の結果はビット列まで同じで、並列か直列か
//! ([`Parallelism`](miwake_core::Parallelism)) にも、スレッドの数にもよらない。
//! `exp` は標準ライブラリの `f32::exp` (プラットフォームの数学ライブラリ) なので、OS や CPU が違うと
//! 最後の桁が変わりうる。
//!
//! # 中断・期限・並列
//!
//! [`RunOptions::execution`] ([`Execution`](miwake_core::Execution)) で、中断の合図、期限、並列を
//! 渡す。中断と期限は、ノードの境目と大きな演算の途中の区切り、成功を返す直前に確かめる。期限は時刻
//! なので、1 つの `Execution` を複数の実行 (文字の検出と、行ごとの認識など) に渡すと、最初の実行で
//! 使った時間を引いた残りが次の実行の持ち時間になる。`parallelism` が `Serial` なら、呼んだスレッド
//! だけで計算し、miwake のスレッドプールにも、呼び出し側の Rayon のプールにも入らない。
//!
//! # エラー
//!
//! 壊れたファイルは [`miwake_core::Error::Decode`]、知らない版・機能・演算・キーは
//! [`miwake_core::Error::UnsupportedFormat`]、上限を超える大きさは
//! [`miwake_core::Error::LimitExceeded`]、宣言に合わない入力は
//! [`miwake_core::Error::InvalidArgument`]。中断は `Cancelled`、期限切れは `TimeLimit`。
//! どんな入力でもパニックはしない。

mod exec;
mod format;
mod golden;
mod graph;
mod kernels;
mod meta;
mod model;
mod op;
mod plan;
mod schema;
mod tensor;
#[cfg(test)]
mod testutil;
mod workspace;

pub use exec::NodeTiming;
pub use format::{FORMAT_MAJOR, FORMAT_MINOR};
pub use golden::GoldenReport;
pub use meta::{
    ClassTable, ColorConversion, ConverterInfo, DetectionSpec, Dim, GoldenMap, GoldenRecord,
    GoldenSpec, InputSpec, ModelKind, ModelMeta, Normalize, OutputSpec, OutputValues, Provenance,
    RecognitionSpec, Resize, SourceFile, Symbol, Tolerance, ValueSpec,
};
pub use model::{Model, Path, RunOptions};
pub use tensor::Tensor;
pub use workspace::Workspace;
