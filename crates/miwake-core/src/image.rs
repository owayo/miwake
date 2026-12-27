use std::sync::Arc;

use crate::buffer::{AlignedBytes, ForeignBuffer};
use crate::format::{ColorSpace, Layout, PixelFormat, SampleType};
use crate::typed::{TypedRows, TypedRowsMut, check_row, check_sample};
use crate::{Error, Rect, Result, Sample, limits};

/// 1 枚の画像の画素のバイト数の上限 (行を詰めて並べたとき)。
///
/// すべての [`Image`] はこれに収まるので、同じ大きさの [`ImageBuf`] は必ず確保できる
/// ([`ImageBuf::new_like`] などが失敗しない根拠)。
const MAX_BUFFER_BYTES: usize = isize::MAX as usize / 2;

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

/// 行を詰めて並べたときのバイト数。[`MAX_BUFFER_BYTES`] を超えればエラー。
fn packed_len(width: u32, height: u32, format: &PixelFormat) -> Result<usize> {
    row_bytes_of(width, format)?
        .checked_mul(height as usize)
        .filter(|&v| v <= MAX_BUFFER_BYTES)
        .ok_or_else(|| {
            Error::LimitExceeded(format!(
                "a {width}x{height} {} {} image needs too large a buffer",
                format.sample.name(),
                format.layout.name()
            ))
        })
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
    // 所有のバッファに写せる大きさであること (複製などが失敗しないように)
    packed_len(width, height, format)?;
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

    /// `y` 行目を、サンプルの型 `T` の列として返す (要素の数は `幅 × チャネル数`)。
    ///
    /// サンプルの型が `T` でないとき、`y` が高さ以上のときはエラー。多くの行を読むときは
    /// [`Image::typed`] で型の確認を 1 回にまとめられる。
    pub fn row_as<T: Sample>(&self, y: u32) -> Result<&[T]> {
        let view = self.typed::<T>()?;
        check_row(y, self.height)?;
        Ok(view.row(y))
    }

    /// サンプルの型が `T` であることを確かめて、行を型付きで読むビューを返す。
    /// 型が違えばエラー。
    pub fn typed<T: Sample>(&self) -> Result<TypedRows<'_, T>> {
        check_sample::<T>(self.format.sample)?;
        Ok(TypedRows::new(self))
    }

    /// `y` 行目を `u16` の列として返す ([`Image::row_as`] の `u16` 版)。
    ///
    /// # Panics
    ///
    /// サンプルの型が `u16` でないとき、`y` が範囲外のとき。
    pub fn row_u16(&self, y: u32) -> &[u16] {
        self.row_as(y).unwrap_or_else(|e| panic!("{e}"))
    }

    /// `y` 行目を `f32` の列として返す ([`Image::row_as`] の `f32` 版)。
    ///
    /// # Panics
    ///
    /// サンプルの型が `f32` でないとき、`y` が範囲外のとき。
    pub fn row_f32(&self, y: u32) -> &[f32] {
        self.row_as(y).unwrap_or_else(|e| panic!("{e}"))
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
    /// 小さな切り出しが大きな元画像を抱え続けないようにするときに使う。画素数の上限
    /// ([`limits::set_max_pixels`]) を後から下げても失敗しない。
    pub fn copy(&self) -> Image {
        let (src, offset, stride) = self.raw();
        let row = self.row_bytes();
        let bytes = AlignedBytes::copy_rows(&src[offset..], stride, row, self.height as usize);
        Image {
            storage: Arc::new(Storage::Owned(bytes)),
            offset: 0,
            width: self.width,
            height: self.height,
            stride: row,
            format: self.format,
            icc: self.icc.clone(),
        }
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

    /// アルファの乗算の有無の印だけを差し替える。アルファの無い画像では常に false。
    pub fn with_premultiplied(&self, premultiplied: bool) -> Image {
        let mut img = self.clone();
        img.format = img.format.with_premultiplied(premultiplied);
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
        img.format = img.format.with_layout(layout);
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
        let format = format.with_premultiplied(format.premultiplied);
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
    ///
    /// 大きさを外から受け取る入口 (デコード、利用者が指定する出力の大きさなど) のためのもので、
    /// 画素数の上限 ([`limits::max_pixels`]) を確かめる。すでにある画像から大きさが決まる出力は、
    /// [`ImageBuf::new_like`] などを使う。
    pub fn new(width: u32, height: u32, format: PixelFormat) -> Result<ImageBuf> {
        limits::check_dimensions(width, height)?;
        ImageBuf::alloc(width, height, format)
    }

    /// 画素数の上限を確かめずに確保する。バイト数が上限を超えればエラー。
    fn alloc(width: u32, height: u32, format: PixelFormat) -> Result<ImageBuf> {
        let format = format.with_premultiplied(format.premultiplied);
        let len = packed_len(width, height, &format)?;
        let stride = row_bytes_of(width, &format)?;
        Ok(ImageBuf {
            bytes: AlignedBytes::zeroed(len),
            width,
            height,
            stride,
            format,
        })
    }

    /// 画像 `like` と同じ大きさと形式の、0 で埋めた画像を作る。
    ///
    /// 大きさはすでに受け入れた画像のものなので、画素数の上限は確かめない (上限を後から下げても
    /// 失敗しない)。上限は、外から新しく受け取る大きさにだけ効く。
    pub fn new_like(like: &Image) -> ImageBuf {
        ImageBuf::alloc(like.width, like.height, like.format)
            .expect("every image fits in an owned buffer")
    }

    /// 画像 `like` の幅と高さを入れ替えた大きさで、同じ形式の画像を作る (90 度の回転や転置の出力)。
    /// [`ImageBuf::new_like`] と同じく、失敗しない。
    pub fn new_like_transposed(like: &Image) -> ImageBuf {
        ImageBuf::alloc(like.height, like.width, like.format)
            .expect("every image fits in an owned buffer")
    }

    /// 画像 `like` と同じ大きさの、1 チャネル (`Gray`) の画像を作る (チャネルの取り出しの出力)。
    /// サンプルの型と色空間の印は `like` と同じ。[`ImageBuf::new_like`] と同じく、失敗しない。
    pub fn new_like_plane(like: &Image) -> ImageBuf {
        let mut format = PixelFormat::new(like.sample_type(), Layout::Gray);
        format.color_space = like.format.color_space;
        ImageBuf::alloc(like.width, like.height, format)
            .expect("a single plane is no larger than the image")
    }

    /// 画像 `like` と同じ大きさで、形式が `format` の画像を作る (並びやサンプルの型の変換の出力)。
    ///
    /// 画素数の上限は確かめない。1 画素のバイト数が増える形式で、バイト数が確保できる大きさを
    /// 超えるときだけエラー。
    pub fn new_like_format(like: &Image, format: PixelFormat) -> Result<ImageBuf> {
        ImageBuf::alloc(like.width, like.height, format)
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

    /// `y` 行目を、サンプルの型 `T` の列として返す。型が違うとき、`y` が高さ以上のときはエラー。
    pub fn row_as<T: Sample>(&self, y: u32) -> Result<&[T]> {
        check_sample::<T>(self.format.sample)?;
        check_row(y, self.height)?;
        Ok(bytemuck::cast_slice(self.row(y)))
    }

    /// `y` 行目を、サンプルの型 `T` の列として返す (書き込み用)。型が違うとき、`y` が高さ以上の
    /// ときはエラー。
    pub fn row_as_mut<T: Sample>(&mut self, y: u32) -> Result<&mut [T]> {
        check_sample::<T>(self.format.sample)?;
        check_row(y, self.height)?;
        Ok(bytemuck::cast_slice_mut(self.row_mut(y)))
    }

    /// サンプルの型が `T` であることを確かめて、行を型付きで読み書きするビューを返す。
    /// 型が違えばエラー。
    pub fn typed_mut<T: Sample>(&mut self) -> Result<TypedRowsMut<'_, T>> {
        check_sample::<T>(self.format.sample)?;
        Ok(TypedRowsMut::new(self))
    }

    /// `y` 行目を `u16` の列として返す ([`ImageBuf::row_as`] の `u16` 版)。
    ///
    /// # Panics
    ///
    /// サンプルの型が `u16` でないとき、`y` が範囲外のとき。
    pub fn row_u16(&self, y: u32) -> &[u16] {
        self.row_as(y).unwrap_or_else(|e| panic!("{e}"))
    }

    /// `y` 行目を `u16` の列として返す (書き込み用)。
    ///
    /// # Panics
    ///
    /// サンプルの型が `u16` でないとき、`y` が範囲外のとき。
    pub fn row_u16_mut(&mut self, y: u32) -> &mut [u16] {
        self.row_as_mut(y).unwrap_or_else(|e| panic!("{e}"))
    }

    /// `y` 行目を `f32` の列として返す ([`ImageBuf::row_as`] の `f32` 版)。
    ///
    /// # Panics
    ///
    /// サンプルの型が `f32` でないとき、`y` が範囲外のとき。
    pub fn row_f32(&self, y: u32) -> &[f32] {
        self.row_as(y).unwrap_or_else(|e| panic!("{e}"))
    }

    /// `y` 行目を `f32` の列として返す (書き込み用)。
    ///
    /// # Panics
    ///
    /// サンプルの型が `f32` でないとき、`y` が範囲外のとき。
    pub fn row_f32_mut(&mut self, y: u32) -> &mut [f32] {
        self.row_as_mut(y).unwrap_or_else(|e| panic!("{e}"))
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
    fn copy_packs_foreign_crops_and_preserves_metadata() {
        struct External(AlignedBytes);
        impl ForeignBuffer for External {
            fn bytes(&self) -> &[u8] {
                self.0.as_slice()
            }
        }
        for sample in [SampleType::U8, SampleType::U16, SampleType::F32] {
            for layout in Layout::ALL {
                let mut fmt = PixelFormat::new(sample, layout).with_premultiplied(true);
                fmt.color_space = ColorSpace::Linear;
                let row = 7 * fmt.bytes_per_pixel();
                let stride = row + 8;
                let mut bytes = AlignedBytes::zeroed(4 + 3 * stride + row);
                for (i, b) in bytes.as_mut_slice().iter_mut().enumerate() {
                    *b = i as u8;
                }
                let src = Image::from_foreign(7, 4, fmt, 4, stride, Box::new(External(bytes)))
                    .unwrap()
                    .with_icc_profile(Some(Arc::from([1, 2, 3])));
                let crop = src.crop(Rect::new(1, 1, 6, 3)).unwrap();
                for input in [&src, &crop] {
                    let copy = input.copy();
                    assert_eq!(copy.format(), fmt);
                    assert_eq!(copy.icc_profile(), src.icc_profile());
                    assert_eq!(copy.stride(), input.row_bytes());
                    assert_eq!(copy.raw().1, 0);
                    assert_ne!(copy.raw().0.as_ptr(), input.raw().0.as_ptr());
                    assert!(copy.same_pixels(input));
                    assert_eq!(copy.raw().0, input.to_packed_vec());
                }
            }
        }
    }

    #[test]
    fn copying_packed_pixels_keeps_new_like_zeroed() {
        let src = rgb(257, 128);
        let copy = src.copy();
        assert!(copy.same_pixels(&src));
        assert_ne!(copy.raw().0.as_ptr(), src.raw().0.as_ptr());
        drop(copy);
        assert!(ImageBuf::new_like(&src).data().iter().all(|&v| v == 0));
    }

    #[test]
    fn foreign_buffer_validation() {
        struct V(Vec<u8>);
        impl ForeignBuffer for V {
            fn bytes(&self) -> &[u8] {
                &self.0
            }
        }
        let fmt = PixelFormat {
            premultiplied: true,
            ..PixelFormat::new(SampleType::U8, Layout::Gray)
        };
        assert!(!fmt.with_layout(Layout::GrayA).premultiplied);
        assert!(!ImageBuf::new(3, 2, fmt).unwrap().format().premultiplied);
        let img = Image::from_foreign(3, 2, fmt, 1, 4, Box::new(V(vec![9, 1, 2, 3, 0, 4, 5, 6])))
            .unwrap();
        assert_eq!(img.row(1), &[4, 5, 6]);
        assert!(!img.format().premultiplied);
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
        assert_eq!(img.row_as::<u16>(1).unwrap(), &[1, 2, 65535]);
        // 型の違いと範囲外はエラー
        let e = img.row_as::<f32>(0).unwrap_err();
        assert_eq!(e.kind(), crate::ErrorKind::InvalidArgument);
        assert!(e.to_string().contains("u16, not f32"), "{e}");
        assert!(img.row_as::<u16>(2).is_err());
        assert!(img.typed::<u8>().is_err());
        let view = img.typed::<u16>().unwrap();
        assert_eq!(view.row_len(), 3);
        assert_eq!(
            view.rows().collect::<Vec<_>>(),
            [&[0u16, 0, 0][..], &[1, 2, 65535][..]]
        );
    }

    #[test]
    fn typed_rows_follow_crops() {
        let mut b = ImageBuf::new(4, 3, PixelFormat::new(SampleType::F32, Layout::GrayA)).unwrap();
        {
            let mut t = b.typed_mut::<f32>().unwrap();
            assert_eq!(t.row_len(), 8);
            for (i, v) in t.samples_mut().iter_mut().enumerate() {
                *v = i as f32;
            }
            t.row_mut(2)[0] = -1.0;
        }
        assert!(b.typed_mut::<u16>().is_err());
        assert_eq!(b.row_as::<f32>(1).unwrap()[0], 8.0);
        let img = b.into_image();
        let c = img.crop(Rect::new(1, 1, 2, 2)).unwrap();
        let rows: Vec<&[f32]> = c.typed::<f32>().unwrap().rows().collect();
        assert_eq!(
            rows,
            [&[10.0, 11.0, 12.0, 13.0][..], &[18.0, 19.0, 20.0, 21.0][..]]
        );
        assert_eq!(c.row_as::<f32>(1).unwrap(), &[18.0, 19.0, 20.0, 21.0]);
    }

    #[test]
    fn bands_do_not_overlap_and_cover_all_rows() {
        let mut b = ImageBuf::new(3, 7, PixelFormat::new(SampleType::U16, Layout::Rgb)).unwrap();
        let mut t = b.typed_mut::<u16>().unwrap();
        let rows = std::num::NonZeroUsize::new(3).unwrap();
        let bands: Vec<(u32, usize)> = t.bands_mut(rows).map(|(y, s)| (y, s.len())).collect();
        assert_eq!(bands, [(0, 27), (3, 27), (6, 9)]);
        for (y0, band) in t.bands_mut(rows) {
            for (i, row) in band.as_chunks_mut::<9>().0.iter_mut().enumerate() {
                row.fill(y0 as u16 + i as u16);
            }
        }
        let big = std::num::NonZeroUsize::new(usize::MAX).unwrap();
        assert_eq!(t.bands_mut(big).len(), 1);
        let img = b.into_image();
        for y in 0..7 {
            assert_eq!(img.row_u16(y), &[y as u16; 9]);
        }
    }

    #[test]
    fn like_buffers_keep_the_shape_of_the_image() {
        let mut fmt = PixelFormat::new(SampleType::U16, Layout::Bgra);
        fmt.color_space = ColorSpace::Linear;
        fmt.premultiplied = true;
        let img = ImageBuf::new(5, 3, fmt).unwrap().into_image();
        let same = ImageBuf::new_like(&img);
        assert_eq!((same.width(), same.height(), same.format()), (5, 3, fmt));
        let t = ImageBuf::new_like_transposed(&img);
        assert_eq!((t.width(), t.height(), t.stride()), (3, 5, 3 * 8));
        let p = ImageBuf::new_like_plane(&img);
        assert_eq!((p.width(), p.height()), (5, 3));
        assert_eq!(p.format().layout, Layout::Gray);
        assert_eq!(p.format().sample, SampleType::U16);
        assert_eq!(p.format().color_space, ColorSpace::Linear);
        assert!(!p.format().premultiplied);
        let f = ImageBuf::new_like_format(&img, PixelFormat::new(SampleType::F32, Layout::Rgb));
        assert_eq!(f.unwrap().row_bytes(), 5 * 12);
    }
}
