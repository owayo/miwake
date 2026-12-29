//! miwake の文字認識 (OCR)。画像から文字の行を見つけ、行ごとに `.mwk` の文字認識のモデル (CTC) で
//! 読む。
//!
//! 手順は、グレー化 → 暗い背景の反転 → 二値化 → 書字方向の判定と行の検出 (横書きの行、縦書きの列、
//! ルビ) → 大きな領域を 1 行にまとめた行の再分割 → 行のモデルの入力 → モデルの実行 → CTC の復号
//! (貪欲な復号、フレームを通した集計、ビーム探索) → 単語の間の空白・小書きの仮名・補正の辞書 →
//! 文字の幅の統一。行の入力の作り方 (高さ、幅の範囲と倍数、色の変換、縮尺、正規化、埋め草) は
//! モデルの [`InputSpec`](miwake_nn::InputSpec) に従う。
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
//! # 行の検出
//!
//! ページの行は、学習した検出 (DB の検出モデル) か、古典的な検出 (射影と連結成分) で見つける。
//! [`Engine::open_dir`] と [`Engine::load_default`] は、モデルのディレクトリの既定の組
//! ([`DEFAULT_SET_FILE`]: 認識モデル・検出モデル・検出の倍率) に従う。組の設定が無いディレクトリと、
//! 認識モデルを 1 つ指定する [`Engine::open`] は、古典的な検出で読む。選び方は [`EngineOptions`] で
//! 変えられる。検出モデルを付けたエンジンでも、短い辺が 64 px 以下、または長い辺が 96 px 以下の
//! 画像は古典的な検出で読む。画像ごとに使った方式は [`OcrResult::detection`] に入る。
//!
//! 検出した行の矩形は、字のまわりに余白を含むことがある。学習した検出の矩形は、検出が広げたもの。
//! 古典的な検出の横書きの行は、矩形の高さが 8 px 以上で、インクの外接矩形の幅が高さの 1.5 倍を
//! 超えるとき、矩形の上下に、インクの無い走査線を同じ数ずつ含める。片側の上限は、含める前の矩形の
//! 高さの 1/8 を切り上げた数。字が 1 つの行とみなす行 (インクの外接矩形の幅が高さの 1.5 倍まで)、
//! 上下のどちらかにインクの無い走査線が無い行 (画像の上端か下端に付いた行、すぐ上か下にインクが
//! ある行)、ページと明暗が逆の面の帯、自前の入力面を持つ行 (色面から取り出したラベルなど) は、
//! 広げない。余白の無い矩形は、字が並ぶ行の小さい字を、形の近い字に読み違えやすい。
//!
//! 本文の行の上 (縦書きは列の右) にある、本文の 1/5〜3/5 の太さの小さい行は、親の行が 1 つに
//! 決まれば、ルビとして本文から外す ([`Options::ruby_separation`] を付けると、その矩形を親の行に
//! 返す)。古典的な検出では、これに条件が付く。古典的な検出の行は、インクのある走査線の連なり
//! なので、上下に分かれる字だけの行 (1 字だけの画像の「岩」、2 字の語の「草花」) では、字の上の
//! 部分が、ルビと同じ位置と大きさの小さい行になる。そこで、小さい行をルビにするのは、次のどれかの
//! ときだけにする。親の行に、その行のかからない字がある。親の行が、2 つの行を合わせた太さの 4 倍
//! 以上に長い。小さい行のインクが字の形をしている (太さが 5 px 以上の行に、
//! 字の形の塊が 2 つ以上並ぶか、塊が 1 つで、2 つの行を合わせた太さが、長さの 4/3 倍以上)。ほかは、
//! 小さい行を親の行に入れる (親の行の矩形を、小さい行まで広げる)。短い行の全部の字にかかるルビも、
//! インクが字の形に見えないとき (字が触れ合うほど小さい、2 字以上の本文の上の 1 字だけ) は、
//! 分けずに行に入れ、ルビの矩形は返さない。
//!
//! # 領域を渡して読む
//!
//! 行の位置を呼ぶ側が知っているとき (字幕の領域、UI のラベル、ほかの検出の結果) は、
//! [`Engine::recognize_lines`] に領域 ([`LineRegion`]: 矩形と書字方向) を渡す。行の検出をせずに、
//! 1 つの領域を 1 行として読む。結果の行は領域と同じ順に 1 つずつで、何も読めなかった領域の行は
//! 文字列が空になる。[`Engine::recognize_line`] は、画像の全体を 1 行として読む。
//!
//! 行の入力の作り方と読み方は、ページを読むときと同じ。矩形はそのまま切り出し、ルビは分けず、
//! 小書きの仮名の補正はしない。横書きの領域に、余白は足さない。字が 2 つ以上並ぶ行は、字の上下に、
//! 行の高さの 1/8 ほどの地を含む矩形を渡すと、字のインクぎりぎりの矩形より確かに読める。
//!
//! ```no_run
//! use miwake_core::Rect;
//! use miwake_ocr::{Direction, Engine, LineRegion, Options};
//!
//! # fn main() -> miwake_core::Result<()> {
//! # let image: miwake_core::Image = unimplemented!();
//! let engine = Engine::load_default()?;
//! let regions = [
//!     LineRegion::new(Rect::new(40, 600, 1200, 48)),
//!     LineRegion::new(Rect::new(1180, 80, 40, 400)).direction(Direction::Vertical),
//! ];
//! let result = engine.recognize_lines(&image, &regions, &Options::default())?;
//! assert_eq!(result.lines.len(), regions.len());
//! # Ok(())
//! # }
//! ```
//!
//! # 互換
//!
//! アルファのある入力は白い背景に合成して読む。
//!
//! 横書きの射影が背景と一緒に大きな領域を一行にまとめた場合は、その領域の中のラベルを個別に
//! 検出して読む (行の再分割)。ラベルは、色面の上の明るい文字、明るさのそろった明るい面や暗い面の
//! 上の文字、面の模様や階調で面が途切れた所の明るい文字から探す。ラベルが見つからない領域は、
//! まとめた行のまま読む。
//!
//! 認識した文字列は、最後に文字の幅をそろえる (全角の英数字と記号は半角に、半角のカタカナは
//! 全角に)。補正の辞書はその前に当てるので、辞書の誤読の側は、幅をそろえる前の認識した文字列に
//! 当たる。辞書で置き換えた後の文字列も、幅をそろえる。
//!
//! 旧エンジンからは次の振る舞いも引き継いでいる。
//!
//! - 2 文字以上のクラス (国旗など) は先頭の 1 文字だけを出す。
//! - 確率の出力に、ビーム探索で Softmax をもう一度かける。ビーム探索の結果を採ったときの確信度は、
//!   貪欲な復号の値。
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
//! [`diagnostics`] の型で返す。学習の入力の取り出しと、認識の調査に使う。渡した領域の入力は
//! [`Engine::prepare_lines`] で取り出す (同じ領域をほかの推論の実装に読ませて、比べられる)。

#![warn(missing_docs)]

mod binarize;
mod classes;
mod decode;
mod detector;
pub mod diagnostics;
mod dictionary;
mod engine;
mod frame_ink;
mod geometry;
mod gray;
mod input;
#[cfg(feature = "model-install")]
mod install;
mod kana;
mod layout;
mod long_line;
mod low_glyph;
mod model_path;
mod morph;
mod options;
mod panels;
mod plane;
mod profile;
mod result;
mod ruby;
mod spacing;
mod vertical_marks;
mod width;
mod workspaces;

pub use dictionary::Dictionary;
pub use engine::{DetectorChoice, Engine, EngineOptions};
#[cfg(feature = "model-install")]
pub use install::install_models;
pub use model_path::{
    DEFAULT_DETECTOR_FILE, DEFAULT_MODEL_FILE, DEFAULT_SET_FILE, default_model_dir,
};
pub use options::{Charset, Mode, Options};
pub use result::{Detection, Direction, LineRegion, OcrResult, TextLine};

#[cfg(test)]
mod testutil;
