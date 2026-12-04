//! miwake の土台。画像の型、画素の形式、エラー、バッファ、SIMD の水準、並列実行を持つ。
//!
//! ほかのクレート (加工・読み書き・探索) は、すべてこのクレートの [`Image`] をやり取りする。

mod buffer;
mod cancel;
mod error;
mod format;
mod image;
pub mod limits;
pub mod parallel;
mod rect;
pub mod simd;

pub use buffer::{AlignedBytes, ForeignBuffer};
pub use cancel::Cancel;
pub use error::{Error, ErrorKind, Result};
pub use format::{ColorSpace, Layout, PixelFormat, SampleType};
pub use image::{Image, ImageBuf};
pub use rect::Rect;
