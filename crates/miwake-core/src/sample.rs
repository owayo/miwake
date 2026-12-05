//! サンプルの型を Rust の型で表す。行を型付きの列として読み書きするのに使う。

use crate::SampleType;

mod sealed {
    pub trait Sealed {}
    impl Sealed for u8 {}
    impl Sealed for u16 {}
    impl Sealed for f32 {}
}

/// 画像のサンプルになる型。`u8`、`u16`、`f32` だけが実装する (ほかの型には実装できない)。
///
/// [`Image::row_as`](crate::Image::row_as) や [`Image::typed`](crate::Image::typed) で、行を
/// この型の列として読む。`u16` と `f32` の値は、実行環境のバイト順で並ぶ。
pub trait Sample: bytemuck::Pod + Send + Sync + sealed::Sealed {
    /// 対応するサンプルの型。
    const TYPE: SampleType;
}

impl Sample for u8 {
    const TYPE: SampleType = SampleType::U8;
}

impl Sample for u16 {
    const TYPE: SampleType = SampleType::U16;
}

impl Sample for f32 {
    const TYPE: SampleType = SampleType::F32;
}
