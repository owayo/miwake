//! miwake: 純 Rust の画像処理 (OpenCV と ImageMagick にある操作) とテンプレートマッチング。
//!
//! 画像は [`Image`] (miwake-core の型そのもの) で、操作は [`ImageExt`] のメソッドとして
//! 呼ぶ。`use miwake::prelude::*;` でメソッドが使えるようになる。どのメソッドも実装の
//! クレート (miwake-ops、miwake-codec、miwake-match) の関数をそのまま呼ぶので、結果は
//! それらの関数と同じになる。
//!
//! 同じ操作の列は [`Pipeline`] にまとめて何度でも当てられ、JSON (版 1) で保存できる。
//!
//! ```no_run
//! # #[cfg(all(feature = "codec", feature = "json"))]
//! # fn main() -> miwake::Result<()> {
//! use miwake::prelude::*;
//! use miwake::{Levels, ResizeOptions};
//!
//! let img = miwake::open("photo.jpg")?;
//! let levels = Levels { black: 0.1, white: 0.9, ..Levels::default() };
//! let out = img
//!     .crop(Rect::new(0, 0, 640, 480))?
//!     .gray()?
//!     .levels(&levels)?
//!     .resize(&ResizeOptions::width(320)?)?;
//! out.save("out.png")?;
//!
//! // 同じ処理を Pipeline にして、JSON で保存する
//! let recipe = Pipeline::new()
//!     .crop(Rect::new(0, 0, 640, 480))
//!     .gray()
//!     .levels(&levels)
//!     .resize(&ResizeOptions::width(320)?);
//! let json = recipe.to_json()?;
//! assert!(Pipeline::from_json(&json)?.run(&img)?.same_pixels(&out));
//! # Ok(())
//! # }
//! # #[cfg(not(all(feature = "codec", feature = "json")))]
//! # fn main() {}
//! ```
//!
//! # メソッドの名前
//!
//! 操作の名前と引数は、`cargo xtask codegen` が操作の宣言 (`xtask/src/ops/`) から生成する。
//! `name(必須の引数)` は省略できる引数を既定値にした形、`name_with(すべての引数)` はすべてを
//! 指定する形で、省略できる引数がある操作にだけある (`gray()` と `gray_with(weights)`)。
//! 一覧は `docs/reference/operations.md` にある。
//!
//! # feature
//!
//! - `codec` (既定): ファイルの読み書き ([`open`]、[`decode`]、`save`、`encode`)。
//! - `match` (既定): テンプレートマッチング (`find`、`find_all`、`score_map`)。
//! - `ocr`: 文字認識のエンジン (`miwake::ocr::Engine`)。
//! - `model-install`: OCR とモデルのインストール (`miwake::ocr::install_models`)。
//! - `json` (既定): Pipeline の JSON ([`Pipeline::from_json`]、[`Pipeline::to_json`])。

#[cfg(test)]
#[path = "generated/args_check.rs"]
mod args_check;
mod image_ext;
#[cfg(feature = "codec")]
mod io;
pub mod pipeline;
pub mod prelude;

pub use image_ext::ImageExt;
pub use pipeline::{Op, Pipeline};

pub use miwake_core::{
    Cancel, ColorSpace, Error, ErrorKind, Image, ImageBuf, Layout, PixelFormat, Rect, Result,
    SampleType, limits,
};

// 操作の設定の型。持ち主は実装のクレートで、ここでは名前を出すだけ。
pub use miwake_ops::color::{GrayWeights, merge};
pub use miwake_ops::geometry::{PadMode, vertical_join};
pub use miwake_ops::resize::{Filter, Fit, ResizeOptions, TargetSize};
pub use miwake_ops::stats::{ChannelStats, Histogram};
pub use miwake_ops::tone::Levels;
pub use miwake_ops::{Channels, NamedChannels};

#[cfg(feature = "codec")]
pub use io::{OpenOptions, apply_orientation, decode, decode_with, open, open_with};
#[cfg(feature = "codec")]
pub use miwake_codec::{EncodeOptions, FileFormat, ImageInfo, probe, probe_file};

#[cfg(feature = "match")]
pub use miwake_match::{
    MaskMode, Match, MatchOptions, MatchReport, Matcher, MatcherReport, Metric, Template, Threshold,
};

/// 実装のクレート。facade のメソッドに無い関数 (`lut_u8` など) を使うときに。
pub use miwake_ops as ops;

/// 文字認識のエンジン、設定、認識結果。
#[cfg(feature = "ocr")]
pub use miwake_ocr as ocr;

/// ファイルの読み書きのクレート。
#[cfg(feature = "codec")]
pub use miwake_codec as codec;

/// テンプレートマッチングのクレート。
#[cfg(feature = "match")]
pub use miwake_match as matching;
