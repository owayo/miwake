//! miwake の文字認識 (OCR)。画像から文字の行を見つけ、行ごとに `.mwk` の文字認識のモデル (CTC) で
//! 読む。
//!
//! 手順は、グレー化 → 暗い背景の反転 → 二値化 → 書字方向の判定と行の検出 (横書きの行、縦書きの列、
//! ルビ) → 行のモデルの入力 → モデルの実行 → CTC の復号 (貪欲な復号、フレームを通した集計、ビーム
//! 探索) → 単語の間の空白・小書きの仮名・補正の辞書。行の入力の作り方 (高さ、幅の範囲と倍数、色の
//! 変換、縮尺、正規化、埋め草) はモデルの [`InputSpec`](miwake_nn::InputSpec) に従う。
//!
//! ```no_run
//! use miwake_ocr::{Engine, Options};
//!
//! # fn main() -> miwake_core::Result<()> {
//! # let image: miwake_core::Image = unimplemented!();
//! let engine = Engine::open("miwake-ocr-ja.mwk")?;
//! let result = engine.recognize(&image, &Options::default())?;
//! for line in &result.lines {
//!     println!("{} {:?} {:.3}", line.text, line.bbox, line.confidence);
//! }
//! # Ok(())
//! # }
//! ```
//!
//! # 互換
//!
//! アルファのある入力は白い背景に合成して読む。横書きの射影が背景と一緒に大きな領域を一行に
//! まとめた場合は、色面上の明るいラベルを個別に検出して読む。旧エンジンからは次の振る舞いも
//! 引き継いでいる。
//!
//! - 2 文字以上のクラス (国旗など) は先頭の 1 文字だけを出す。
//! - 確率の出力に、フレームを通した集計とビーム探索で Softmax をもう一度かける。ビーム探索の結果を
//!   採ったときの確信度は、貪欲な復号の値。
//! - ルビを分けた後に行をまとめると、まとめた後の行にはルビが付かないことがある。
//! - 単語の間の空白の復元は、正規化した入力の値と右の埋め草を読む。
//!
//! # 決定性
//!
//! 同じモデル・画像・設定なら、スレッドの数と並列の指定によらず、結果 (確信度のビット列を含む) は
//! 同じ。行の検出の順、ルビの順、復号の同点の扱いは決まっている。
//!
//! # 診断
//!
//! [`Engine::prepare`] と [`Engine::trace_line`] は、前処理・レイアウト・行の入力・復号の途中の値を
//! [`diagnostics`] の型で返す。学習の入力の取り出しと、認識の調査に使う。

#![warn(missing_docs)]

mod binarize;
mod classes;
mod decode;
pub mod diagnostics;
mod dictionary;
mod engine;
mod gray;
mod input;
mod kana;
mod layout;
mod model_path;
mod morph;
mod options;
mod panels;
mod plane;
mod profile;
mod result;
mod spacing;
mod width;

pub use dictionary::Dictionary;
pub use engine::Engine;
pub use options::{Charset, Mode, Options};
pub use result::{Direction, OcrResult, TextLine};

#[cfg(test)]
mod testutil;
