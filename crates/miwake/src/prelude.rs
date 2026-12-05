//! よく使う名前。`use miwake::prelude::*;` で、画像の操作のメソッド ([`ImageExt`]) が
//! 使えるようになる。
//!
//! `Result` などの一般的な名前は、標準の名前を隠さないよう入れない。

pub use crate::{Channels, Image, ImageExt, Layout, Pipeline, Rect, SampleType};
