//! 1 チャネルの `u8` の画像 (行を詰めた並び)。前処理とレイアウトの中で使う。

use miwake_core::{Image, Layout, PixelFormat, Result, SampleType};

/// 1 チャネルの `u8` の画像。添字は `y * width + x`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Plane {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl Plane {
    /// 値から作る。`data` の長さは `width * height`。
    pub fn from_vec(width: usize, height: usize, data: Vec<u8>) -> Plane {
        debug_assert_eq!(data.len(), width * height);
        Plane {
            width,
            height,
            data,
        }
    }

    /// `(x, y)` の値。
    #[inline]
    pub fn at(&self, x: usize, y: usize) -> u8 {
        self.data[y * self.width + x]
    }

    /// `y` 行目。
    #[inline]
    pub fn row(&self, y: usize) -> &[u8] {
        &self.data[y * self.width..(y + 1) * self.width]
    }

    /// 画素ごとに `f` を当てた画像。
    pub fn map(&self, f: impl Fn(u8) -> u8) -> Plane {
        Plane::from_vec(
            self.width,
            self.height,
            self.data.iter().map(|&v| f(v)).collect(),
        )
    }

    /// `u8` のグレーの [`Image`] にする (画素は複製する)。
    pub fn to_image(&self) -> Result<Image> {
        Image::from_packed(
            self.width as u32,
            self.height as u32,
            PixelFormat::new(SampleType::U8, Layout::Gray),
            &self.data,
        )
    }
}
