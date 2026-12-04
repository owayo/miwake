//! 行を、サンプルの型の列として読み書きするビュー。
//!
//! サンプルの型は、ビューを作るときに 1 回だけ確かめる ([`Image::typed`]、
//! [`ImageBuf::typed_mut`])。行の要素数は、どちらも `幅 × チャネル数`。

use std::marker::PhantomData;
use std::num::NonZeroUsize;

use crate::{Error, Image, ImageBuf, Result, Sample, SampleType};

/// サンプルの型が `T` であることを確かめる。
pub(crate) fn check_sample<T: Sample>(actual: SampleType) -> Result<()> {
    if actual == T::TYPE {
        Ok(())
    } else {
        Err(Error::invalid(format!(
            "image samples are {}, not {}",
            actual.name(),
            T::TYPE.name()
        )))
    }
}

/// 行の番号が高さの中にあることを確かめる。
pub(crate) fn check_row(y: u32, height: u32) -> Result<()> {
    if y < height {
        Ok(())
    } else {
        Err(Error::invalid(format!(
            "row {y} is out of range (height {height})"
        )))
    }
}

/// 画像の行を、サンプルの型 `T` の列として読むビュー ([`Image::typed`] が返す)。
///
/// 切り出した画像や外のバッファの画像でも、各行はその画像の画素だけを返す (ストライドの
/// 余りは含まない)。
pub struct TypedRows<'a, T: Sample> {
    img: &'a Image,
    _sample: PhantomData<T>,
}

impl<T: Sample> Clone for TypedRows<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: Sample> Copy for TypedRows<'_, T> {}

impl<'a, T: Sample> TypedRows<'a, T> {
    pub(crate) fn new(img: &'a Image) -> Self {
        TypedRows {
            img,
            _sample: PhantomData,
        }
    }

    /// 幅。
    pub fn width(&self) -> u32 {
        self.img.width()
    }

    /// 高さ。
    pub fn height(&self) -> u32 {
        self.img.height()
    }

    /// 1 行の要素の数 (幅 × チャネル数)。
    pub fn row_len(&self) -> usize {
        self.img.width() as usize * self.img.channels()
    }

    /// `y` 行目。
    ///
    /// # Panics
    ///
    /// `y` が高さ以上のとき。
    pub fn row(&self, y: u32) -> &'a [T] {
        bytemuck::cast_slice(self.img.row(y))
    }

    /// 全行を上から順に返す。
    pub fn rows(&self) -> impl ExactSizeIterator<Item = &'a [T]> + 'a {
        let view = *self;
        (0..view.height()).map(move |y| view.row(y))
    }
}

/// 書き込める画像の行を、サンプルの型 `T` の列として扱うビュー ([`ImageBuf::typed_mut`] が返す)。
///
/// [`ImageBuf`] の行は詰めて並ぶので、全行を 1 つの列 ([`samples_mut`](Self::samples_mut)) や、
/// 重ならない行の束 ([`bands_mut`](Self::bands_mut)) としても渡せる。
pub struct TypedRowsMut<'a, T: Sample> {
    buf: &'a mut ImageBuf,
    _sample: PhantomData<T>,
}

impl<'a, T: Sample> TypedRowsMut<'a, T> {
    pub(crate) fn new(buf: &'a mut ImageBuf) -> Self {
        TypedRowsMut {
            buf,
            _sample: PhantomData,
        }
    }

    /// 幅。
    pub fn width(&self) -> u32 {
        self.buf.width()
    }

    /// 高さ。
    pub fn height(&self) -> u32 {
        self.buf.height()
    }

    /// 1 行の要素の数 (幅 × チャネル数)。
    pub fn row_len(&self) -> usize {
        self.buf.width() as usize * self.buf.format().channels()
    }

    /// `y` 行目。
    ///
    /// # Panics
    ///
    /// `y` が高さ以上のとき。
    pub fn row(&self, y: u32) -> &[T] {
        bytemuck::cast_slice(self.buf.row(y))
    }

    /// `y` 行目 (書き込み用)。
    ///
    /// # Panics
    ///
    /// `y` が高さ以上のとき。
    pub fn row_mut(&mut self, y: u32) -> &mut [T] {
        bytemuck::cast_slice_mut(self.buf.row_mut(y))
    }

    /// 全行の要素を、上の行から詰めて並べた列。
    pub fn samples_mut(&mut self) -> &mut [T] {
        bytemuck::cast_slice_mut(self.buf.data_mut())
    }

    /// 行を `rows` 行ずつ束ね、上から順に `(束の最初の行, 束の要素)` を返す。
    ///
    /// 最後の束は短いことがある。束どうしは重ならないので、別々のスレッドで書いてよい。
    pub fn bands_mut(
        &mut self,
        rows: NonZeroUsize,
    ) -> impl ExactSizeIterator<Item = (u32, &mut [T])> + '_ {
        // 高さで抑えてから掛ける (行の要素数 × 高さはバッファの大きさなので、あふれない)
        let rows = rows.get().min(self.buf.height() as usize);
        let chunk = self.row_len() * rows;
        self.samples_mut()
            .chunks_mut(chunk)
            .enumerate()
            .map(move |(i, band)| ((i * rows) as u32, band))
    }
}
