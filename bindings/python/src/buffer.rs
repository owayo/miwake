//! 外部のバッファ (buffer protocol) の取り込み。
//!
//! 取り込み方は 2 つある。
//!
//! - 長く持つ `Image` に取り込む ([`import`]、`Image.from_buffer`)。中身が変わらず、アドレスも
//!   動かないと保証できるもの (`bytes`、`bytes` の上の読み取り専用の `memoryview`、
//!   `miwake.Image`) だけをコピーなしで包み、ほかは既定でコピーする。`copy=False` は
//!   「コピーしない」で、共有の安全を保証できない入力や、並びを詰め直す必要のある入力では、
//!   黙って共有せずにエラーにする。
//! - 1 回の呼び出しでも、書き換え可能な画素・符号化済みバイトは計算前にコピーする。
//!   Rust が GIL を離して読むのは、不変の外部バッファかコピーした領域だけ。
//!
//! バッファの並びの読み方は次元の数で分かれる。形が (H, W) か (H, W, C) の配列は、形と間隔から
//! 並びを読む (`array_source`)。1 次元のバイト列は、引数の layout・width・height・stride・
//! sample_type から並びを決める (`raw_source`)。要素は `uint8` / `uint16` / `float32` (このマシンの
//! バイト順)。そのまま使える並びは画素とチャネルが詰まって並ぶもの (行の間隔は自由) で、負の間隔や
//! 転置した配列は、コピーして受け取る。

use std::ffi::CStr;
use std::ops::Deref;

use miwake::{Image, ImageBuf, Layout, PixelFormat, SampleType};
use pyo3::buffer::PyUntypedBuffer;
use pyo3::prelude::*;
use pyo3::sync::critical_section::with_critical_section;
use pyo3::types::{PyBytes, PyMemoryView};

use crate::convert::basic::{type_checked, type_name};
use crate::errors;
use crate::image::PyImage;

/// Python の Py_buffer を持ち続け、その範囲を miwake の画像のバッファとして見せる。
///
/// Py_buffer を持っている間は、エクスポートした側は大きさを変えず、アドレスも動かさない
/// (buffer protocol の約束)。共有する前に、元のオブジェクトが不変であることも確かめる。
struct Held {
    buf: PyUntypedBuffer,
    /// `buf` の先頭から、最後の行の終わりまでのバイト数。
    len: usize,
}

impl miwake_core::ForeignBuffer for Held {
    fn bytes(&self) -> &[u8] {
        held_bytes(&self.buf, self.len)
    }
}

/// Py_buffer の先頭から `len` バイト。
fn held_bytes(buf: &PyUntypedBuffer, len: usize) -> &[u8] {
    if len == 0 {
        return &[];
    }
    // SAFETY: `buf` は Py_buffer を持っているので、`buf_ptr()` から `len` バイト
    // (呼ぶ側で、バッファの中に収まることを確かめた範囲) は、`buf` が生きている間は確保された
    // ままで動かない。
    unsafe { std::slice::from_raw_parts(buf.buf_ptr().cast::<u8>(), len) }
}

/// 符号化済み画像などの入力。計算中は必ず不変の領域を指す。
pub(crate) enum Bytes {
    Shared(PyUntypedBuffer),
    Owned(Vec<u8>),
}

impl Bytes {
    pub(crate) fn borrow(v: &Bound<'_, PyAny>, name: &str) -> PyResult<Bytes> {
        let buf = type_checked(PyUntypedBuffer::get(v), v, name, "a bytes-like object")?;
        if !buf.is_c_contiguous() {
            return Err(errors::invalid(
                v.py(),
                format!("{name} must be a contiguous buffer"),
            ));
        }
        if immutable(v) {
            return Ok(Bytes::Shared(buf));
        }
        let mut bytes = vec![0; buf.len_bytes()];
        if !bytes.is_empty() {
            with_critical_section(&copy_owner(v)?, || {
                // SAFETY: the export pins a C-contiguous range of exactly this length.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        buf.buf_ptr().cast::<u8>(),
                        bytes.as_mut_ptr(),
                        bytes.len(),
                    );
                }
            });
        }
        Ok(Bytes::Owned(bytes))
    }
}

impl Deref for Bytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Bytes::Shared(buf) => held_bytes(buf, buf.len_bytes()),
            Bytes::Owned(bytes) => bytes,
        }
    }
}

/// A memoryview can alias a bytearray. Lock the exporter during the copy on free-threaded Python.
fn copy_owner<'py>(data: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(view) = data.cast::<PyMemoryView>() {
        return view.getattr("obj");
    }
    Ok(data.clone())
}

/// 取り込みの指定 (`Image.from_buffer` の引数)。
#[derive(Default)]
pub(crate) struct Spec {
    pub layout: Option<Layout>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    /// 行の間隔 (バイト)。1 次元のバイト列のときだけ。
    pub stride: Option<usize>,
    pub sample_type: Option<SampleType>,
}

impl Spec {
    /// 行を詰めて並べた 1 次元のバイト列の指定。
    pub(crate) fn packed(layout: Layout, width: u32, height: u32, sample_type: SampleType) -> Spec {
        Spec {
            layout: Some(layout),
            width: Some(width),
            height: Some(height),
            stride: None,
            sample_type: Some(sample_type),
        }
    }

    /// 1 次元のバイト列だけが取る寸法 (width、height、stride) のどれかが指定されているか。
    fn has_geometry(&self) -> bool {
        self.width.is_some() || self.height.is_some() || self.stride.is_some()
    }
}

/// コピーの指定 (NumPy 2 の `copy` と同じ意味)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CopyMode {
    /// 共有が安全なときだけ共有し、ほかはコピーする (`None`)。
    IfNeeded,
    /// 常にコピーする (`True`)。
    Always,
    /// コピーしない。できなければエラー (`False`)。
    Never,
}

/// バッファの中の画像の並び。
///
/// 形と間隔の指す範囲は、すべてバッファの中にある。1 次元のバイト列は `raw_source` が最後の行の
/// 終わりまでの長さを確かめ、2・3 次元の配列はエクスポートした側が形と間隔の範囲を約束する。
/// [`Source::copy`] と [`Source::wrap`] は、これを根拠に生のポインタで読む。
struct Source {
    buf: PyUntypedBuffer,
    width: u32,
    height: u32,
    format: PixelFormat,
    /// 行、画素、チャネルの間隔 (バイト)。
    strides: [isize; 3],
}

impl Source {
    fn sample_size(&self) -> usize {
        self.format.sample.size()
    }

    fn row_bytes(&self) -> usize {
        self.width as usize * self.format.bytes_per_pixel()
    }

    /// 行の実効の間隔 (1 行なら行のバイト数)。
    fn row_stride(&self) -> isize {
        if self.height == 1 {
            self.row_bytes() as isize
        } else {
            self.strides[0]
        }
    }

    /// コピーせずに miwake の画像として見られるか (画素とチャネルが詰まって並び、行の間隔が
    /// 正で、先頭がサンプルの大きさにそろっている)。
    fn shareable(&self) -> bool {
        let size = self.sample_size() as isize;
        let channels = self.format.channels() as isize;
        let channels_ok = channels == 1 || self.strides[2] == size;
        let pixels_ok = self.width == 1 || self.strides[1] == channels * size;
        let stride = self.row_stride();
        let rows_ok = stride >= self.row_bytes() as isize && stride % size == 0;
        let aligned = (self.buf.buf_ptr() as usize).is_multiple_of(self.sample_size());
        channels_ok && pixels_ok && rows_ok && aligned
    }

    /// 入力が不変 (`shared_ok`) で並びもそのまま使えるなら包み、ほかはコピーする。
    fn share_or_copy(self, data: &Bound<'_, PyAny>, shared_ok: bool) -> PyResult<Image> {
        if shared_ok && self.shareable() {
            self.wrap(data.py())
        } else {
            self.copy(data)
        }
    }

    /// 包んだ画像 (コピーなし)。[`Source::shareable`] であること。
    fn wrap(self, py: Python<'_>) -> PyResult<Image> {
        let stride = self.row_stride() as usize;
        let len = (self.height as usize - 1) * stride + self.row_bytes();
        let (width, height, format) = (self.width, self.height, self.format);
        let held = Held { buf: self.buf, len };
        Image::from_foreign(width, height, format, 0, stride, Box::new(held))
            .map_err(|e| errors::to_py(py, e))
    }

    /// 詰めて並べた新しい画像にコピーする。
    fn copy(self, data: &Bound<'_, PyAny>) -> PyResult<Image> {
        let py = data.py();
        let mut out = ImageBuf::new(self.width, self.height, self.format)
            .map_err(|e| errors::to_py(py, e))?;
        let base = self.buf.buf_ptr().cast::<u8>();
        let size = self.sample_size();
        let channels = self.format.channels();
        let strides = self.strides;
        let (width, height) = (self.width as usize, self.height as usize);
        let packed_pixels = strides[2] == size as isize && strides[1] == (channels * size) as isize;
        with_critical_section(&copy_owner(data)?, || {
            for y in 0..height {
                let row = out.row_mut(y as u32);
                // SAFETY: 位置はバッファの形と間隔から求めたもので、[`Source`] の範囲 (1 次元は
                // `raw_source` が長さを確かめた範囲、2・3 次元はエクスポートした側が有効と約束する
                // 範囲) に入る。Py_buffer を持っている間は動かない。
                unsafe {
                    let row_start = base.offset(y as isize * strides[0]);
                    if packed_pixels {
                        std::ptr::copy_nonoverlapping(row_start, row.as_mut_ptr(), row.len());
                        continue;
                    }
                    for x in 0..width {
                        let px = row_start.offset(x as isize * strides[1]);
                        for c in 0..channels {
                            let src = px.offset(c as isize * strides[2]);
                            let dst = row.as_mut_ptr().add((x * channels + c) * size);
                            std::ptr::copy_nonoverlapping(src, dst, size);
                        }
                    }
                }
            }
        });
        drop(self.buf);
        Ok(out.into_image())
    }
}

/// 要素の型 (struct モジュールの書式と要素の大きさから)。このマシンのバイト順のものだけ。
fn element(format: &CStr, item_size: usize) -> Option<SampleType> {
    let (order, code) = match format.to_bytes() {
        [c] => (b'@', *c),
        [o @ (b'@' | b'=' | b'<' | b'>' | b'!'), c] => (*o, *c),
        _ => return None,
    };
    let native = match order {
        b'@' | b'=' => true,
        b'<' => cfg!(target_endian = "little"),
        b'>' | b'!' => cfg!(target_endian = "big"),
        _ => false,
    };
    match (code, item_size) {
        (b'B' | b'c', 1) => Some(SampleType::U8),
        (b'H', 2) if native => Some(SampleType::U16),
        (b'f', 4) if native => Some(SampleType::F32),
        _ => None,
    }
}

/// 書き出すときの要素の書式 ([`element`] が読む書式の 1 つ)。
pub(crate) fn element_format(sample: SampleType) -> &'static CStr {
    match sample {
        SampleType::U8 => c"B",
        SampleType::U16 => c"H",
        SampleType::F32 => c"f",
    }
}

/// チャネル数から決める並び。
fn default_layout(channels: usize) -> Option<Layout> {
    match channels {
        1 => Some(Layout::Gray),
        2 => Some(Layout::GrayA),
        3 => Some(Layout::Rgb),
        4 => Some(Layout::Rgba),
        _ => None,
    }
}

/// 大きさを u32 にする。
fn dimension(py: Python<'_>, n: usize, what: &str) -> PyResult<u32> {
    if n == 0 {
        return Err(errors::invalid(
            py,
            format!("the buffer has no pixels ({what} is 0)"),
        ));
    }
    u32::try_from(n).map_err(|_| {
        errors::new_err(
            py,
            miwake::ErrorKind::LimitExceeded,
            format!("the buffer is too large ({what} is {n})"),
        )
    })
}

/// 指定された sample_type が、入力の持つ型と違うときのエラー。`of` は入力の型の呼び方
/// (`buffer's element type` か `image's sample type`)。
fn sample_type_mismatch(py: Python<'_>, given: SampleType, actual: SampleType, of: &str) -> PyErr {
    errors::invalid(
        py,
        format!(
            "sample_type {} does not match the {of} {}",
            given.name(),
            actual.name()
        ),
    )
}

/// バッファを取り、suboffsets と要素の型を確かめて、次元の数で並びの読み方を分ける。
fn inspect(data: &Bound<'_, PyAny>, name: &str, spec: &Spec) -> PyResult<Source> {
    let py = data.py();
    // バッファを渡せない型だけを型の誤りにする (解放した memoryview などは、その誤りのまま)
    let buf = type_checked(
        PyUntypedBuffer::get(data),
        data,
        name,
        "a buffer (bytes, bytearray, memoryview, numpy.ndarray, ...)",
    )?;
    if buf.suboffsets().is_some() {
        return Err(errors::unsupported(
            py,
            "buffers with suboffsets (indirect arrays) are not supported",
        ));
    }
    let element = element(buf.format(), buf.item_size()).ok_or_else(|| {
        errors::unsupported(
            py,
            format!(
                "unsupported element format {:?} of {} bytes (expected uint8 'B', uint16 'H' or \
                 float32 'f' in the native byte order)",
                buf.format().to_string_lossy(),
                buf.item_size()
            ),
        )
    })?;
    match buf.dimensions() {
        1 => raw_source(py, buf, element, spec),
        2 | 3 => array_source(py, buf, element, spec),
        n => Err(errors::invalid(
            py,
            format!("a buffer must have 1, 2 or 3 dimensions (got {n})"),
        )),
    }
}

/// 1 次元のバイト列の並びを、引数の layout・width・height・stride・sample_type から決める。
///
/// 引数、連続か、sample_type、stride、幅と高さ、長さの順に確かめる。最後の行の終わりまでが
/// バッファに収まることもここで確かめる (コピーはこの範囲を生のポインタで読む)。
fn raw_source(
    py: Python<'_>,
    buf: PyUntypedBuffer,
    element: SampleType,
    spec: &Spec,
) -> PyResult<Source> {
    let (Some(layout), Some(width), Some(height)) = (spec.layout, spec.width, spec.height) else {
        return Err(errors::invalid(
            py,
            "a 1-D buffer needs layout, width and height",
        ));
    };
    if buf.strides()[0] != buf.item_size() as isize {
        return Err(errors::invalid(py, "a 1-D buffer must be contiguous"));
    }
    // u8 のバイト列は、指定の型の値が並んだものとして読む
    let sample = match (element, spec.sample_type) {
        (SampleType::U8, Some(s)) => s,
        (e, Some(s)) if s != e => {
            return Err(sample_type_mismatch(py, s, e, "buffer's element type"));
        }
        (e, _) => e,
    };
    let format = PixelFormat::new(sample, layout);
    let size = sample.size();
    let row_bytes = width as usize * format.bytes_per_pixel();
    // 指定された stride は 1 行でも確かめる (保持する行の間隔は Source::row_stride)
    let stride = spec.stride.unwrap_or(row_bytes);
    if stride < row_bytes || !stride.is_multiple_of(size) {
        return Err(errors::invalid(
            py,
            format!(
                "stride {stride} must be at least the row size {row_bytes} and a multiple of the \
                 sample size {size}"
            ),
        ));
    }
    if width == 0 || height == 0 {
        return Err(errors::invalid(py, "width and height must be positive"));
    }
    let need = (height as usize - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(row_bytes));
    let len = buf.len_bytes();
    if need.is_none_or(|need| need > len) {
        return Err(errors::invalid(
            py,
            format!(
                "a buffer of {len} bytes is too small for a {width}x{height} {} {} image",
                sample.name(),
                layout.name()
            ),
        ));
    }
    Ok(Source {
        buf,
        width,
        height,
        format,
        strides: [
            stride as isize,
            format.bytes_per_pixel() as isize,
            size as isize,
        ],
    })
}

/// (H, W) か (H, W, C) の配列の並びを、形と間隔から読む。間隔は負でもよい (コピーで受け取る)。
///
/// 引数、sample_type、チャネル数と layout、高さ、幅の順に確かめる。
fn array_source(
    py: Python<'_>,
    buf: PyUntypedBuffer,
    element: SampleType,
    spec: &Spec,
) -> PyResult<Source> {
    if spec.has_geometry() {
        return Err(errors::invalid(
            py,
            "width, height and stride are only for 1-D buffers; the shape of the buffer gives \
             them",
        ));
    }
    if let Some(s) = spec.sample_type
        && s != element
    {
        return Err(sample_type_mismatch(
            py,
            s,
            element,
            "buffer's element type",
        ));
    }
    let shape = buf.shape();
    let strides = buf.strides();
    let channels = if shape.len() == 3 { shape[2] } else { 1 };
    let layout = match spec.layout {
        Some(l) if l.channels() != channels => {
            return Err(errors::invalid(
                py,
                format!(
                    "layout {} needs {} channels, but the buffer has {channels}",
                    l.name(),
                    l.channels()
                ),
            ));
        }
        Some(l) => l,
        None => default_layout(channels).ok_or_else(|| {
            errors::invalid(
                py,
                format!("the last axis must have 1 to 4 channels (got {channels})"),
            )
        })?,
    };
    let height = dimension(py, shape[0], "the height")?;
    let width = dimension(py, shape[1], "the width")?;
    let channel_stride = if shape.len() == 3 {
        strides[2]
    } else {
        buf.item_size() as isize
    };
    let strides = [strides[0], strides[1], channel_stride];
    Ok(Source {
        buf,
        width,
        height,
        format: PixelFormat::new(element, layout),
        strides,
    })
}

/// 中身が変わらず、アドレスも動かないと保証できる型か (`bytes` そのものと `miwake.Image`)。
fn is_immutable_type(o: &Bound<'_, PyAny>) -> bool {
    o.is_exact_instance_of::<PyBytes>() || o.is_instance_of::<PyImage>()
}

/// 中身が変わらず、アドレスも動かないと保証できる入力か。
fn immutable(data: &Bound<'_, PyAny>) -> bool {
    if is_immutable_type(data) {
        return true;
    }
    let Ok(view) = data.cast::<PyMemoryView>() else {
        return false;
    };
    let readonly = view
        .getattr("readonly")
        .and_then(|r| r.extract::<bool>())
        .unwrap_or(false);
    let base_ok = view
        .getattr("obj")
        .map(|o| is_immutable_type(&o))
        .unwrap_or(false);
    readonly && base_ok
}

/// 長く持つ画像に取り込む (`Image.from_buffer`)。
pub(crate) fn import(data: &Bound<'_, PyAny>, spec: &Spec, copy: CopyMode) -> PyResult<Image> {
    let py = data.py();
    if let Ok(img) = data.cast::<PyImage>() {
        return from_image(py, img.get().image(), spec, copy);
    }
    let shared_ok = immutable(data);
    let source = inspect(data, "data", spec)?;
    match copy {
        CopyMode::Always => source.copy(data),
        CopyMode::IfNeeded => source.share_or_copy(data, shared_ok),
        CopyMode::Never if !shared_ok => Err(errors::invalid(
            py,
            format!(
                "copy=False cannot share a {}: its contents may change after the call (only \
                 bytes, read-only memoryviews of bytes and miwake.Image are shared); omit copy to \
                 copy it",
                type_name(data)
            ),
        )),
        CopyMode::Never if !source.shareable() => Err(errors::invalid(
            py,
            "copy=False cannot share this buffer: its strides or alignment need a copy",
        )),
        CopyMode::Never => source.wrap(py),
    }
}

/// `miwake.Image` からの取り込み (画素は共有する)。
fn from_image(py: Python<'_>, img: &Image, spec: &Spec, copy: CopyMode) -> PyResult<Image> {
    if spec.has_geometry() {
        return Err(errors::invalid(
            py,
            "width, height and stride are only for 1-D buffers",
        ));
    }
    if let Some(s) = spec.sample_type
        && s != img.sample_type()
    {
        return Err(sample_type_mismatch(
            py,
            s,
            img.sample_type(),
            "image's sample type",
        ));
    }
    let out = match spec.layout {
        Some(l) if l != img.layout() => img.relabel(l).map_err(|e| errors::to_py(py, e))?,
        _ => img.clone(),
    };
    Ok(if copy == CopyMode::Always {
        out.copy()
    } else {
        out
    })
}

/// 計算用の画像。不変で並びも使える入力を共有し、それ以外は計算前にコピーする。
pub(crate) fn borrow(
    data: &Bound<'_, PyAny>,
    name: &str,
    layout: Option<Layout>,
) -> PyResult<Image> {
    let py = data.py();
    if let Ok(img) = data.cast::<PyImage>() {
        let img = img.get().image();
        return match layout {
            Some(l) if l != img.layout() => Err(errors::invalid(
                py,
                format!(
                    "layout is for buffers; {name} is a miwake.Image of layout {} (use relabel() \
                     to read it as {})",
                    img.layout().name(),
                    l.name()
                ),
            )),
            _ => Ok(img.clone()),
        };
    }
    let spec = Spec {
        layout,
        ..Spec::default()
    };
    let source = inspect(data, name, &spec)?;
    let shared_ok = immutable(data);
    source.share_or_copy(data, shared_ok)
}
