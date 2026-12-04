use std::sync::Arc;

use crate::buffer::{AlignedBytes, ForeignBuffer};
use crate::format::{ColorSpace, Layout, PixelFormat, SampleType};
use crate::{Error, Rect, Result, limits};

enum Storage {
    Owned(AlignedBytes),
    Foreign(Box<dyn ForeignBuffer>),
}

impl Storage {
    fn bytes(&self) -> &[u8] {
        match self {
            Storage::Owned(b) => b.as_slice(),
            Storage::Foreign(f) => f.bytes(),
        }
    }
}

/// 不変の画像。インターリーブ、行優先、行ストライドつき。
///
/// 複製 (`clone`) は参照カウントを増やすだけで、画素はコピーしない。
/// [`Image::crop`] は元のバッファを共有するビューを返す。
#[derive(Clone)]
pub struct Image {
    storage: Arc<Storage>,
    offset: usize,
    width: u32,
    height: u32,
    stride: usize,
    format: PixelFormat,
    /// 読み込んだファイルの ICC プロファイル。保存時に書き戻す。
    icc: Option<Arc<[u8]>>,
}

impl std::fmt::Debug for Image {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Image")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("format", &self.format)
            .field("stride", &self.stride)
            .field("offset", &self.offset)
            .finish()
    }
}

fn row_bytes_of(width: u32, format: &PixelFormat) -> Result<usize> {
    (width as usize)
        .checked_mul(format.bytes_per_pixel())
        .ok_or_else(|| Error::LimitExceeded(format!("row of {width} pixels is too large")))
}

fn check_layout_in(
    len: usize,
    ptr: *const u8,
    width: u32,
    height: u32,
    format: &PixelFormat,
    offset: usize,
    stride: usize,
) -> Result<()> {
    limits::check_dimensions(width, height)?;
    let row_bytes = row_bytes_of(width, format)?;
    let size = format.sample.size();
    if stride < row_bytes {
        return Err(Error::invalid(format!(
            "stride {stride} is smaller than the row size {row_bytes}"
        )));
    }
    if !stride.is_multiple_of(size) {
        return Err(Error::invalid(format!(
            "stride {stride} is not a multiple of the sample size {size}"
        )));
    }
    let need = (height as usize - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(row_bytes))
        .and_then(|v| v.checked_add(offset))
        .ok_or_else(|| Error::LimitExceeded("image buffer is too large".into()))?;
    if need > len {
        return Err(Error::invalid(format!(
            "buffer of {len} bytes is too small for a {width}x{height} {} {} image (needs {need})",
            format.sample.name(),
            format.layout.name()
        )));
    }
    if !(ptr as usize).wrapping_add(offset).is_multiple_of(size) {
        return Err(Error::invalid(format!(
            "buffer is not aligned to {size} bytes for {} samples",
            format.sample.name()
        )));
    }
    Ok(())
}

impl Image {
    /// 幅。
    pub fn width(&self) -> u32 {
        self.width
    }

    /// 高さ。
    pub fn height(&self) -> u32 {
        self.height
    }

    /// 画素の形式。
    pub fn format(&self) -> PixelFormat {
        self.format
    }

    /// チャネルの並び。
    pub fn layout(&self) -> Layout {
        self.format.layout
    }

    /// サンプルの型。
    pub fn sample_type(&self) -> SampleType {
        self.format.sample
    }

    /// 1 画素のチャネル数。
    pub fn channels(&self) -> usize {
        self.format.channels()
    }

    /// 1 画素のバイト数。
    pub fn bytes_per_pixel(&self) -> usize {
        self.format.bytes_per_pixel()
    }

    /// 行と行の間のバイト数。
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// 1 行の画素のバイト数 (幅 × 1 画素のバイト数)。
    pub fn row_bytes(&self) -> usize {
        self.width as usize * self.bytes_per_pixel()
    }

    /// 画像全体の矩形。
    pub fn bounds(&self) -> Rect {
        Rect::new(0, 0, self.width, self.height)
    }

    /// 画素数。
    pub fn pixel_count(&self) -> u64 {
        self.width as u64 * self.height as u64
    }

    /// `y` 行目の画素のバイト列。
    ///
    /// # Panics
    ///
    /// `y` が高さ以上のとき。
    pub fn row(&self, y: u32) -> &[u8] {
        assert!(
            y < self.height,
            "row {y} is out of range (height {})",
            self.height
        );
        let start = self.offset + y as usize * self.stride;
        &self.storage.bytes()[start..start + self.row_bytes()]
    }

    /// `y` 行目を `u16` の列として返す。
    ///
    /// # Panics
    ///
    /// サンプルの型が `u16` でないとき、`y` が範囲外のとき。
    pub fn row_u16(&self, y: u32) -> &[u16] {
        assert_eq!(self.format.sample, SampleType::U16, "image is not u16");
        bytemuck::cast_slice(self.row(y))
    }

    /// `y` 行目を `f32` の列として返す。
    ///
    /// # Panics
    ///
    /// サンプルの型が `f32` でないとき、`y` が範囲外のとき。
    pub fn row_f32(&self, y: u32) -> &[f32] {
        assert_eq!(self.format.sample, SampleType::F32, "image is not f32");
        bytemuck::cast_slice(self.row(y))
    }

    /// 全行を上から順に返す。
    pub fn rows(&self) -> impl ExactSizeIterator<Item = &[u8]> + '_ {
        (0..self.height).map(move |y| self.row(y))
    }

    /// 行が詰めて並んでいる (ストライド = 行のバイト数) かどうか。
    pub fn is_packed(&self) -> bool {
        self.stride == self.row_bytes() || self.height == 1
    }

    /// 行が詰めて並んでいれば、全画素のバイト列を返す。
    pub fn packed_bytes(&self) -> Option<&[u8]> {
        if self.is_packed() {
            let len = self.height as usize * self.row_bytes();
            Some(&self.storage.bytes()[self.offset..self.offset + len])
        } else {
            None
        }
    }

    /// 全画素を、行を詰めたバイト列にコピーして返す。
    pub fn to_packed_vec(&self) -> Vec<u8> {
        if let Some(b) = self.packed_bytes() {
            return b.to_vec();
        }
        let mut out = Vec::with_capacity(self.height as usize * self.row_bytes());
        for row in self.rows() {
            out.extend_from_slice(row);
        }
        out
    }

    /// 下にあるバッファ全体と、(0, 0) の位置、ストライド。
    ///
    /// 行をまたいで読むカーネルのためのもの。`(0, 0)` より前と、最後の行の
    /// `row_bytes()` より後ろは、この画像の画素ではない。
    pub fn raw(&self) -> (&[u8], usize, usize) {
        (self.storage.bytes(), self.offset, self.stride)
    }

    /// 切り出す。コピーせず、元のバッファを共有する。
    pub fn crop(&self, rect: Rect) -> Result<Image> {
        if rect.is_empty() {
            return Err(Error::invalid(format!("crop rectangle {rect} is empty")));
        }
        if !self.bounds().contains(&rect) {
            return Err(Error::invalid(format!(
                "crop rectangle {rect} is outside the {}x{} image",
                self.width, self.height
            )));
        }
        Ok(Image {
            storage: Arc::clone(&self.storage),
            offset: self.offset
                + rect.y as usize * self.stride
                + rect.x as usize * self.bytes_per_pixel(),
            width: rect.width,
            height: rect.height,
            stride: self.stride,
            format: self.format,
            icc: self.icc.clone(),
        })
    }

    /// 画素を、詰めて並べた新しいバッファにコピーする。
    ///
    /// 小さな切り出しが大きな元画像を抱え続けないようにするときに使う。
    pub fn copy(&self) -> Image {
        let mut buf = ImageBuf::new(self.width, self.height, self.format)
            .expect("dimensions were already validated");
        for y in 0..self.height {
            buf.row_mut(y).copy_from_slice(self.row(y));
        }
        buf.into_image().inherit_metadata(self)
    }

    /// ICC プロファイル (読み込んだファイルに埋め込まれていたもの)。
    pub fn icc_profile(&self) -> Option<&[u8]> {
        self.icc.as_deref()
    }

    /// ICC プロファイルを差し替えた画像を返す (画素は変えない)。
    pub fn with_icc_profile(&self, icc: Option<Arc<[u8]>>) -> Image {
        let mut img = self.clone();
        img.icc = icc;
        img
    }

    /// `from` の ICC プロファイルと色空間の印を引き継いだ画像を返す (画素は変えない)。
    ///
    /// 色の意味を変えない操作 (幾何、階調など) は、出力にこれを使う。
    pub fn inherit_metadata(mut self, from: &Image) -> Image {
        self.icc = from.icc.clone();
        self.format.color_space = from.format.color_space;
        self
    }

    /// 大きさ、サンプルの型、チャネルの並び、画素がすべて同じかどうか。
    pub fn same_pixels(&self, other: &Image) -> bool {
        self.width == other.width
            && self.height == other.height
            && self.format.sample == other.format.sample
            && self.format.layout == other.format.layout
            && (0..self.height).all(|y| self.row(y) == other.row(y))
    }

    /// アルファの乗算の有無の印だけを差し替える (画素は変えない)。
    pub fn with_premultiplied(&self, premultiplied: bool) -> Image {
        let mut img = self.clone();
        img.format.premultiplied = premultiplied;
        img
    }

    /// 色空間の印だけを差し替える (画素は変えない)。
    pub fn with_color_space(&self, color_space: ColorSpace) -> Image {
        let mut img = self.clone();
        img.format.color_space = color_space;
        img
    }

    /// チャネル数が同じ別の並びとして読み直す (画素は変えない)。
    ///
    /// たとえば、RGB として渡されたが実は BGR だった配列を直すときに使う。
    pub fn relabel(&self, layout: Layout) -> Result<Image> {
        if layout.channels() != self.layout().channels() {
            return Err(Error::invalid(format!(
                "cannot relabel {} as {}: channel counts differ",
                self.layout().name(),
                layout.name()
            )));
        }
        let mut img = self.clone();
        img.format.layout = layout;
        Ok(img)
    }

    /// 行を詰めたバイト列をコピーして作る。
    pub fn from_packed(
        width: u32,
        height: u32,
        format: PixelFormat,
        bytes: &[u8],
    ) -> Result<Image> {
        let stride = row_bytes_of(width, &format)?;
        Image::from_strided(width, height, format, stride, bytes)
    }

    /// ストライドつきのバイト列をコピーして作る。結果は行を詰めて並べる。
    pub fn from_strided(
        width: u32,
        height: u32,
        format: PixelFormat,
        stride: usize,
        bytes: &[u8],
    ) -> Result<Image> {
        // 位置合わせはコピー先で保証するので、ここでは長さだけを確かめる
        check_layout_in(
            bytes.len(),
            std::ptr::null(),
            width,
            height,
            &format,
            0,
            stride,
        )?;
        let mut buf = ImageBuf::new(width, height, format)?;
        let row_bytes = buf.row_bytes();
        for y in 0..height {
            let start = y as usize * stride;
            buf.row_mut(y)
                .copy_from_slice(&bytes[start..start + row_bytes]);
        }
        Ok(buf.into_image())
    }

    /// 外のバッファをコピーせずに包む。
    ///
    /// `buffer` は、この画像とその複製・切り出しがすべて解放されるまで生き続け、
    /// 中身は書き換えられない前提で使われる ([`ForeignBuffer`] の約束)。
    pub fn from_foreign(
        width: u32,
        height: u32,
        format: PixelFormat,
        offset: usize,
        stride: usize,
        buffer: Box<dyn ForeignBuffer>,
    ) -> Result<Image> {
        let bytes = buffer.bytes();
        check_layout_in(
            bytes.len(),
            bytes.as_ptr(),
            width,
            height,
            &format,
            offset,
            stride,
        )?;
        Ok(Image {
            storage: Arc::new(Storage::Foreign(buffer)),
            offset,
            width,
            height,
            stride,
            format,
            icc: None,
        })
    }

    /// 画素ごとの関数から `u8` の画像を作る。主に試験用。
    pub fn from_fn_u8(
        width: u32,
        height: u32,
        layout: Layout,
        f: impl Fn(u32, u32, usize) -> u8,
    ) -> Result<Image> {
        let mut buf = ImageBuf::new(width, height, PixelFormat::new(SampleType::U8, layout))?;
        let c = layout.channels();
        for y in 0..height {
            let row = buf.row_mut(y);
            for x in 0..width {
                for ch in 0..c {
                    row[x as usize * c + ch] = f(x, y, ch);
                }
            }
        }
        Ok(buf.into_image())
    }
}

/// 書き込める画像。操作の出力を作るのに使い、[`ImageBuf::into_image`] で [`Image`] にする。
///
/// 行は詰めて並び、先頭は 64 バイト境界にそろう。
pub struct ImageBuf {
    bytes: AlignedBytes,
    width: u32,
    height: u32,
    stride: usize,
    format: PixelFormat,
}

impl std::fmt::Debug for ImageBuf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImageBuf")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("format", &self.format)
            .finish()
    }
}

impl ImageBuf {
    /// 0 で埋めた画像を作る。
    pub fn new(width: u32, height: u32, format: PixelFormat) -> Result<ImageBuf> {
        limits::check_dimensions(width, height)?;
        let stride = row_bytes_of(width, &format)?;
        let len = stride
            .checked_mul(height as usize)
            .filter(|&v| v <= isize::MAX as usize / 2)
            .ok_or_else(|| Error::LimitExceeded("image buffer is too large".into()))?;
        Ok(ImageBuf {
            bytes: AlignedBytes::zeroed(len),
            width,
            height,
            stride,
            format,
        })
    }

    /// 幅。
    pub fn width(&self) -> u32 {
        self.width
    }

    /// 高さ。
    pub fn height(&self) -> u32 {
        self.height
    }

    /// 画素の形式。
    pub fn format(&self) -> PixelFormat {
        self.format
    }

    /// 行と行の間のバイト数 (= 行のバイト数)。
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// 1 行の画素のバイト数。
    pub fn row_bytes(&self) -> usize {
        self.stride
    }

    /// `y` 行目。
    pub fn row(&self, y: u32) -> &[u8] {
        assert!(
            y < self.height,
            "row {y} is out of range (height {})",
            self.height
        );
        let start = y as usize * self.stride;
        &self.bytes.as_slice()[start..start + self.stride]
    }

    /// `y` 行目 (書き込み用)。
    pub fn row_mut(&mut self, y: u32) -> &mut [u8] {
        assert!(
            y < self.height,
            "row {y} is out of range (height {})",
            self.height
        );
        let start = y as usize * self.stride;
        let stride = self.stride;
        &mut self.bytes.as_mut_slice()[start..start + stride]
    }

    /// `y` 行目を `u16` の列として返す。
    pub fn row_u16(&self, y: u32) -> &[u16] {
        assert_eq!(self.format.sample, SampleType::U16, "image is not u16");
        bytemuck::cast_slice(self.row(y))
    }

    /// `y` 行目を `u16` の列として返す (書き込み用)。
    pub fn row_u16_mut(&mut self, y: u32) -> &mut [u16] {
        assert_eq!(self.format.sample, SampleType::U16, "image is not u16");
        bytemuck::cast_slice_mut(self.row_mut(y))
    }

    /// `y` 行目を `f32` の列として返す。
    pub fn row_f32(&self, y: u32) -> &[f32] {
        assert_eq!(self.format.sample, SampleType::F32, "image is not f32");
        bytemuck::cast_slice(self.row(y))
    }

    /// `y` 行目を `f32` の列として返す (書き込み用)。
    pub fn row_f32_mut(&mut self, y: u32) -> &mut [f32] {
        assert_eq!(self.format.sample, SampleType::F32, "image is not f32");
        bytemuck::cast_slice_mut(self.row_mut(y))
    }

    /// 全画素のバイト列。
    pub fn data(&self) -> &[u8] {
        self.bytes.as_slice()
    }

    /// 全画素のバイト列 (書き込み用)。
    pub fn data_mut(&mut self) -> &mut [u8] {
        self.bytes.as_mut_slice()
    }

    /// 行ごとの書き込み用のスライス。rayon の `par_chunks_mut` と同じ切り方。
    pub fn rows_mut(&mut self) -> std::slice::ChunksExactMut<'_, u8> {
        let stride = self.stride;
        self.bytes.as_mut_slice().chunks_exact_mut(stride)
    }

    /// 不変の [`Image`] にする。
    pub fn into_image(self) -> Image {
        Image {
            storage: Arc::new(Storage::Owned(self.bytes)),
            offset: 0,
            width: self.width,
            height: self.height,
            stride: self.stride,
            format: self.format,
            icc: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rgb(w: u32, h: u32) -> Image {
        Image::from_fn_u8(w, h, Layout::Rgb, |x, y, c| {
            (x * 7 + y * 13 + c as u32 * 3) as u8
        })
        .unwrap()
    }

    #[test]
    fn crop_shares_and_copy_packs() {
        let img = rgb(10, 8);
        let c = img.crop(Rect::new(3, 2, 4, 5)).unwrap();
        assert_eq!((c.width(), c.height()), (4, 5));
        assert_eq!(c.stride(), img.stride());
        assert!(!c.is_packed());
        assert_eq!(c.row(0), &img.row(2)[9..21]);
        let p = c.copy();
        assert!(p.is_packed());
        assert!(p.same_pixels(&c));
        assert_eq!(p.to_packed_vec(), c.to_packed_vec());
        assert!(img.crop(Rect::new(8, 0, 3, 1)).is_err());
        assert!(img.crop(Rect::new(0, 0, 0, 1)).is_err());
    }

    #[test]
    fn foreign_buffer_validation() {
        struct V(Vec<u8>);
        impl ForeignBuffer for V {
            fn bytes(&self) -> &[u8] {
                &self.0
            }
        }
        let fmt = PixelFormat::new(SampleType::U8, Layout::Gray);
        let img = Image::from_foreign(3, 2, fmt, 1, 4, Box::new(V(vec![9, 1, 2, 3, 0, 4, 5, 6])))
            .unwrap();
        assert_eq!(img.row(1), &[4, 5, 6]);
        assert!(Image::from_foreign(3, 2, fmt, 2, 4, Box::new(V(vec![0; 8]))).is_err());
        assert!(Image::from_foreign(3, 2, fmt, 0, 2, Box::new(V(vec![0; 8]))).is_err());
    }

    #[test]
    fn typed_rows() {
        let mut b = ImageBuf::new(3, 2, PixelFormat::new(SampleType::U16, Layout::Gray)).unwrap();
        b.row_u16_mut(1).copy_from_slice(&[1, 2, 65535]);
        let img = b.into_image();
        assert_eq!(img.row_u16(1), &[1, 2, 65535]);
        assert_eq!(img.row_u16(0), &[0, 0, 0]);
    }
}
