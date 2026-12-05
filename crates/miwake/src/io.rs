//! ファイルとバイト列からの読み込み (feature `codec`)。
//!
//! miwake-codec は EXIF の向きを読むだけで画素には当てないので、ここで 1 回だけ当てる。

use std::path::Path;

use miwake_codec::{DecodeOptions, Decoded};
use miwake_core::{Image, Result};
use miwake_ops::color::{self, GrayWeights};
use miwake_ops::geometry;

/// 読み込みの設定 ([`open_with`]、[`decode_with`])。
///
/// 既定は、色のまま読み、EXIF の向きを画素に反映し、画素数の上限は全体の上限だけ。項目を
/// 足せるよう、構造体の式では作れない。[`OpenOptions::default`] からフィールドへの代入か
/// `with_*` で変える。
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct OpenOptions {
    /// グレーで読む。JPEG は輝度だけを復号し、ほかの形式は読んでから BT.601 でグレーにする。
    /// アルファは残す。既定は `false`。
    pub gray: bool,
    /// EXIF の向き (Orientation) を画素に反映する。既定は `true`。
    pub orient: bool,
    /// 画素数の上限。全体の上限 ([`miwake_core::limits::max_pixels`]) に加えて確かめるので、
    /// 全体の上限より緩めることはできない。`None` (既定) なら全体の上限だけ。
    pub limit_pixels: Option<u64>,
}

impl Default for OpenOptions {
    fn default() -> OpenOptions {
        OpenOptions {
            gray: false,
            orient: true,
            limit_pixels: None,
        }
    }
}

impl OpenOptions {
    /// グレーで読むかどうかを変えたもの。
    pub fn with_gray(self, gray: bool) -> OpenOptions {
        OpenOptions { gray, ..self }
    }

    /// EXIF の向きを反映するかどうかを変えたもの。
    pub fn with_orient(self, orient: bool) -> OpenOptions {
        OpenOptions { orient, ..self }
    }

    /// 画素数の上限を変えたもの。
    pub fn with_limit_pixels(self, limit_pixels: Option<u64>) -> OpenOptions {
        OpenOptions {
            limit_pixels,
            ..self
        }
    }
}

/// 画像ファイルを読む。形式はファイル名ではなく中身で判定し、EXIF の向きを画素に反映する。
pub fn open(path: impl AsRef<Path>) -> Result<Image> {
    open_with(path, &OpenOptions::default())
}

/// 設定を指定して画像ファイルを読む。
pub fn open_with(path: impl AsRef<Path>, options: &OpenOptions) -> Result<Image> {
    finish(
        miwake_codec::read_file(path, &decode_options(options))?,
        options,
    )
}

/// ファイルの中身 (バイト列) から画像を読む。形式は中身で判定し、EXIF の向きを画素に反映する。
pub fn decode(bytes: &[u8]) -> Result<Image> {
    decode_with(bytes, &OpenOptions::default())
}

/// 設定を指定して、ファイルの中身から画像を読む。
pub fn decode_with(bytes: &[u8], options: &OpenOptions) -> Result<Image> {
    finish(
        miwake_codec::decode(bytes, &decode_options(options))?,
        options,
    )
}

/// EXIF の向き `orientation` (1〜8) を画素に反映した画像を返す。
///
/// 1 と範囲外の値は何もしない。2 は左右の反転、3 は 180 度、4 は上下の反転、5 は転置
/// (左上と右下を結ぶ線での折り返し)、6 は時計回りに 90 度、7 は反転置 (右上と左下を結ぶ線
/// での折り返し)、8 は反時計回りに 90 度。
pub fn apply_orientation(img: &Image, orientation: u8) -> Image {
    match orientation {
        2 => geometry::flip_horizontal(img),
        3 => geometry::rotate90(img, 2),
        4 => geometry::flip_vertical(img),
        5 => geometry::flip_horizontal(&geometry::rotate90(img, 1)),
        6 => geometry::rotate90(img, 1),
        7 => geometry::flip_vertical(&geometry::rotate90(img, 1)),
        8 => geometry::rotate90(img, -1),
        _ => img.clone(),
    }
}

fn decode_options(options: &OpenOptions) -> DecodeOptions {
    DecodeOptions {
        gray: options.gray,
        limit_pixels: options.limit_pixels,
    }
}

/// 復号した画像に、グレー化 (JPEG 以外) と向きを当てる。
fn finish(decoded: Decoded, options: &OpenOptions) -> Result<Image> {
    let mut img = decoded.image;
    if options.gray {
        // miwake-codec がグレーで読むのは JPEG だけ。グレーの画像はそのまま返る
        img = color::gray(&img, GrayWeights::Bt601)?;
    }
    if options.orient {
        img = apply_orientation(&img, decoded.orientation);
    }
    Ok(img)
}
