//! miwake の画像の加工と計測。幾何 (余白、切り詰め、反転、回転)、拡大縮小、画素の形式、階調、描画と、
//! 統計、連結成分のラベル付け、矩形の中の色の取得。
//!
//! どの操作も入力の [`Image`](miwake_core::Image) を変えない。画像を返す操作は、新しい画像を返す。
//! 入力は切り出したビュー (行のストライドが行の大きさより大きい画像) でもよい。
//!
//! 整数の画像 (`u8`/`u16`) の結果は、OS・CPU・スレッド数によらずビット単位で同じになる。
//! そのために、階調の操作は `f64` のスカラ計算で対応表を作って当て、べき乗や三角関数は
//! `libm` で計算し、正規化した値を整数に直すときは最近接 (ちょうど半分は切り上げ) に丸める。
//! 大きな画像 (25 万画素以上) は、行の束ごとに miwake のスレッドプールで並列に処理する。
//! 各行の結果は束の切り方によらないので、並列にしても結果は変わらない。
//!
//! 引数の誤りは [`Error::InvalidArgument`](miwake_core::Error::InvalidArgument)、
//! 対応していないサンプルの型は [`Error::UnsupportedFormat`](miwake_core::Error::UnsupportedFormat)
//! で返す。

#![warn(missing_docs)]

mod channels;
pub mod color;
pub mod components;
pub mod draw;
pub mod geometry;
mod pixel;
mod power;
pub mod resize;
pub mod sample_color;
pub mod stats;
pub mod tone;

pub use channels::{Channels, NamedChannels};

#[cfg(test)]
mod testutil;
