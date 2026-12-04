//! miwake の土台。画像の型、画素の形式、エラー、バッファ、SIMD の水準、並列実行、
//! 呼び出しごとの実行の制御 (中断、期限、並列) を持つ。
//!
//! ほかのクレート (加工・読み書き・探索・推論) は、すべてこのクレートの [`Image`] をやり取りし、
//! 中断・期限・並列の指定は [`Execution`] で受け取る。

mod buffer;
mod cancel;
mod error;
mod execution;
mod format;
mod image;
pub mod limits;
pub mod parallel;
mod rect;
mod sample;
pub mod simd;
mod typed;

pub use buffer::{AlignedBytes, ForeignBuffer};
pub use cancel::Cancel;
pub use error::{Error, ErrorKind, Result};
pub use execution::{Execution, Parallelism};
pub use format::{ColorSpace, Layout, PixelFormat, SampleType};
pub use image::{Image, ImageBuf};
pub use rect::Rect;
pub use sample::Sample;
pub use typed::{TypedRows, TypedRowsMut};
