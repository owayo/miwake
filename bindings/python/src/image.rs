//! `miwake.Image`: 不変の画像。
//!
//! 操作のメソッド (`crop`、`resize`、`find` など) は `generated/ops.rs` に生成する。ここには
//! 作り方 (`from_buffer`、Pillow との行き来)、属性、buffer protocol での書き出し、pickle を
//! 手で書く。doc コメントは Python の docstring になるので英語で書き、型スタブの docstring と
//! 同じにする。

use std::ffi::{c_int, c_void};
use std::sync::Arc;

use miwake::{ColorSpace, Image, ImageBuf, Layout, PixelFormat, SampleType};
use pyo3::exceptions::{PyBufferError, PyImportError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBytes, PyString, PyTuple};

use crate::buffer::{self, CopyMode, Spec};
use crate::ops::enums;
use crate::{convert, errors};

/// An immutable image. Pixels are interleaved, row by row.
///
/// Make one with miwake.open, miwake.decode, Image.from_buffer or Image.from_pil. Every
/// operation returns a new image; copies share pixels, and crop returns a view without
/// copying. numpy.asarray(img) gives a read-only array without copying.
#[pyclass(module = "miwake", name = "Image", frozen, weakref)]
pub(crate) struct PyImage {
    image: Image,
}

impl PyImage {
    pub(crate) fn new(image: Image) -> PyImage {
        PyImage { image }
    }

    pub(crate) fn image(&self) -> &Image {
        &self.image
    }
}

/// 色空間の名前。
const COLOR_SPACES: [(ColorSpace, &str); 3] = [
    (ColorSpace::Srgb, "srgb"),
    (ColorSpace::Linear, "linear"),
    (ColorSpace::Unknown, "unknown"),
];

fn color_space_name(cs: ColorSpace) -> &'static str {
    COLOR_SPACES
        .iter()
        .find(|(c, _)| *c == cs)
        .map(|(_, n)| *n)
        .expect("every color space has a name")
}

fn color_space(v: &Bound<'_, PyAny>, name: &str) -> PyResult<ColorSpace> {
    let s = convert::choice(v, name)?;
    COLOR_SPACES
        .iter()
        .find(|(_, n)| *n == s)
        .map(|(c, _)| *c)
        .ok_or_else(|| {
            let names: Vec<&str> = COLOR_SPACES.iter().map(|(_, n)| *n).collect();
            convert::unknown_choice(v.py(), name, &s, &names)
        })
}

/// buffer protocol の要素の書式。
fn element_format(sample: SampleType) -> &'static std::ffi::CStr {
    match sample {
        SampleType::U8 => c"B",
        SampleType::U16 => c"H",
        SampleType::F32 => c"f",
    }
}

/// 行を詰めたバイト列にする (Python の bytes)。
fn packed_bytes<'py>(py: Python<'py>, img: &Image) -> PyResult<Bound<'py, PyBytes>> {
    let row = img.row_bytes();
    let len = row * img.height() as usize;
    PyBytes::new_with(py, len, |out| {
        for (y, chunk) in out.chunks_exact_mut(row.max(1)).enumerate() {
            chunk.copy_from_slice(img.row(y as u32));
        }
        Ok(())
    })
}

/// u16 のバイト列のバイト順を入れ替えた画像を作る。
fn swapped_u16(py: Python<'_>, data: &[u8], width: u32, height: u32) -> PyResult<Image> {
    let mut out = ImageBuf::new(
        width,
        height,
        PixelFormat::new(SampleType::U16, Layout::Gray),
    )
    .map_err(|e| errors::to_py(py, e))?;
    let row = width as usize * 2;
    if data.len() < row * height as usize {
        return Err(errors::invalid(py, "the Pillow image has too few bytes"));
    }
    for y in 0..height {
        let src = &data[y as usize * row..(y as usize + 1) * row];
        let dst = out.row_mut(y);
        let (dst, _) = dst.as_chunks_mut::<2>();
        let (src, _) = src.as_chunks::<2>();
        for (d, s) in dst.iter_mut().zip(src) {
            *d = [s[1], s[0]];
        }
    }
    Ok(out.into_image())
}

/// `Image.from_pil` の、Pillow のモードの読み方。
struct PilMode {
    layout: Layout,
    sample: SampleType,
    premultiplied: bool,
    /// u16 のバイト列がビッグエンディアンか。
    big_endian: bool,
}

/// Pillow のモードから読み方を決める。そのまま読めないモードは `Err` で、中身は先に変換する先の
/// モード (`None` は対応していないモード)。
fn pil_mode(mode: &str, has_transparency: bool) -> Result<PilMode, Option<&'static str>> {
    let mode_of = |layout, sample, premultiplied, big_endian| PilMode {
        layout,
        sample,
        premultiplied,
        big_endian,
    };
    let native_big = cfg!(target_endian = "big");
    Ok(match mode {
        "L" => mode_of(Layout::Gray, SampleType::U8, false, false),
        "LA" => mode_of(Layout::GrayA, SampleType::U8, false, false),
        "La" => mode_of(Layout::GrayA, SampleType::U8, true, false),
        "RGB" => mode_of(Layout::Rgb, SampleType::U8, false, false),
        "RGBA" => mode_of(Layout::Rgba, SampleType::U8, false, false),
        "RGBa" => mode_of(Layout::Rgba, SampleType::U8, true, false),
        "I;16" | "I;16L" => mode_of(Layout::Gray, SampleType::U16, false, false),
        "I;16B" => mode_of(Layout::Gray, SampleType::U16, false, true),
        "I;16N" => mode_of(Layout::Gray, SampleType::U16, false, native_big),
        "F" => mode_of(Layout::Gray, SampleType::F32, false, native_big),
        // 情報を落とさずに広げられるモードは、先に変換する
        "1" => return Err(Some("L")),
        "P" if has_transparency => return Err(Some("RGBA")),
        "P" => return Err(Some("RGB")),
        "PA" => return Err(Some("RGBA")),
        "RGBX" => return Err(Some("RGB")),
        _ => return Err(None),
    })
}

#[pymethods]
impl PyImage {
    /// Make an image from a buffer: bytes, bytearray, memoryview, numpy.ndarray and other
    /// objects with the buffer protocol.
    ///
    /// Arrays of shape (H, W) or (H, W, C) with uint8, uint16 or float32 elements in the
    /// native byte order are read as they are; layout defaults to gray, graya, rgb or rgba by
    /// the number of channels. A 1-D buffer of raw pixels needs layout, width and height, and
    /// takes stride (bytes from one row to the next) and sample_type.
    ///
    /// Only inputs that can never change are shared without a copy: bytes, read-only
    /// memoryviews of bytes, and miwake.Image. Other inputs (bytearray, writable memoryviews,
    /// numpy arrays) are copied. copy=True always copies; copy=False never copies and raises
    /// InvalidArgumentError when sharing would not be safe or the strides need a copy.
    #[staticmethod]
    #[pyo3(
        signature = (data, *, layout = None, width = None, height = None, stride = None, sample_type = None, copy = None),
        text_signature = "(data, *, layout=None, width=None, height=None, stride=None, sample_type=None, copy=None)"
    )]
    fn from_buffer(
        data: &Bound<'_, PyAny>,
        layout: Option<&Bound<'_, PyAny>>,
        width: Option<&Bound<'_, PyAny>>,
        height: Option<&Bound<'_, PyAny>>,
        stride: Option<&Bound<'_, PyAny>>,
        sample_type: Option<&Bound<'_, PyAny>>,
        copy: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyImage> {
        let spec = Spec {
            layout: layout.map(|v| enums::layout(v, "layout")).transpose()?,
            width: width.map(|v| convert::u32(v, "width")).transpose()?,
            height: height.map(|v| convert::u32(v, "height")).transpose()?,
            stride: stride.map(|v| convert::usize(v, "stride")).transpose()?,
            sample_type: sample_type
                .map(|v| enums::sample_type(v, "sample_type"))
                .transpose()?,
        };
        let copy = match copy {
            None => CopyMode::IfNeeded,
            Some(v) if convert::boolean(v, "copy")? => CopyMode::Always,
            Some(_) => CopyMode::Never,
        };
        Ok(PyImage::new(buffer::import(data, &spec, copy)?))
    }

    /// Make an image from a Pillow image without changing the pixels.
    ///
    /// Modes L, LA, RGB and RGBA are read as u8 (La and RGBa as premultiplied alpha), I;16 as
    /// gray u16 and F as gray f32. Modes 1, P, PA and RGBX are first expanded to L, RGB or
    /// RGBA. Other modes (CMYK, YCbCr, I, ...) raise UnsupportedFormatError; convert them
    /// first. The ICC profile is kept.
    #[staticmethod]
    #[pyo3(text_signature = "(im)")]
    fn from_pil(im: &Bound<'_, PyAny>) -> PyResult<PyImage> {
        let py = im.py();
        let mut im = im.clone();
        let mut mode: String = im.getattr("mode")?.extract()?;
        let info = im.getattr("info")?;
        let has_transparency = info.contains("transparency")?;
        let spec = match pil_mode(&mode, has_transparency) {
            Ok(spec) => spec,
            Err(Some(target)) => {
                im = im.call_method1("convert", (target,))?;
                mode = target.to_string();
                pil_mode(&mode, false).map_err(|_| {
                    errors::new_err(
                        py,
                        miwake::ErrorKind::Internal,
                        format!("cannot read the converted Pillow mode {mode}"),
                    )
                })?
            }
            Err(None) => {
                return Err(errors::unsupported(
                    py,
                    format!(
                        "Pillow mode {mode:?} is not supported; convert it first (for example \
                         im.convert(\"RGB\"))"
                    ),
                ));
            }
        };
        let (width, height): (u32, u32) = im.getattr("size")?.extract()?;
        let data = im.call_method0("tobytes")?;
        let native_big = cfg!(target_endian = "big");
        let mut img = if spec.sample == SampleType::U16 && spec.big_endian != native_big {
            let bytes = data.cast::<PyBytes>()?;
            swapped_u16(py, bytes.as_bytes(), width, height)?
        } else {
            let buffer_spec = Spec {
                layout: Some(spec.layout),
                width: Some(width),
                height: Some(height),
                stride: None,
                sample_type: Some(spec.sample),
            };
            buffer::import(&data, &buffer_spec, CopyMode::IfNeeded)?
        };
        if spec.premultiplied {
            img = img.with_premultiplied(true);
        }
        if let Ok(icc) = info.get_item("icc_profile")
            && let Ok(icc) = icc.cast::<PyBytes>()
            && !icc.as_bytes().is_empty()
        {
            img = img.with_icc_profile(Some(Arc::from(icc.as_bytes())));
        }
        Ok(PyImage::new(img))
    }

    /// Make a Pillow image (a copy of the pixels). Needs Pillow.
    ///
    /// u8 images become L, LA, RGB or RGBA (La and RGBa when premultiplied); BGR and BGRA are
    /// reordered to RGB and RGBA. Gray u16 becomes I;16 and gray f32 becomes F. Pillow has no
    /// mode for color u16 or f32 images; convert them with depth(type="u8") first. The ICC
    /// profile is kept.
    #[pyo3(text_signature = "($self)")]
    fn to_pil<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        static PIL: PyOnceLock<Py<PyModule>> = PyOnceLock::new();
        let pil = PIL
            .get_or_try_init(py, || -> PyResult<_> {
                Ok(py
                    .import("PIL.Image")
                    .map_err(|e| {
                        let err = PyImportError::new_err(
                            "Image.to_pil needs Pillow (pip install pillow)",
                        );
                        err.set_cause(py, Some(e));
                        err
                    })?
                    .unbind())
            })?
            .bind(py);
        let img = &self.image;
        let premultiplied = img.format().premultiplied;
        let (converted, mode) = match (img.sample_type(), img.layout()) {
            (SampleType::U8, Layout::Gray) => (None, "L"),
            (SampleType::U8, Layout::GrayA) => (None, if premultiplied { "La" } else { "LA" }),
            (SampleType::U8, Layout::Rgb) => (None, "RGB"),
            (SampleType::U8, Layout::Rgba) => (None, if premultiplied { "RGBa" } else { "RGBA" }),
            (SampleType::U8, Layout::Bgr) => (Some(Layout::Rgb), "RGB"),
            (SampleType::U8, Layout::Bgra) => (
                Some(Layout::Rgba),
                if premultiplied { "RGBa" } else { "RGBA" },
            ),
            (SampleType::U16, Layout::Gray) => (None, "I;16"),
            (SampleType::F32, Layout::Gray) => (None, "F"),
            (sample, layout) => {
                return Err(errors::unsupported(
                    py,
                    format!(
                        "Pillow has no mode for {} {} images; convert with depth(type=\"u8\") \
                         first",
                        layout.name(),
                        sample.name()
                    ),
                ));
            }
        };
        let img = match converted {
            Some(layout) => {
                let src = img.clone();
                crate::run::compute(py, move || miwake::ops::color::to_layout(&src, layout))?
            }
            None => img.clone(),
        };
        let data = if img.sample_type() == SampleType::U16 && cfg!(target_endian = "big") {
            // I;16 はリトルエンディアン
            let mut v = img.to_packed_vec();
            for pair in v.as_chunks_mut::<2>().0 {
                pair.swap(0, 1);
            }
            PyBytes::new(py, &v)
        } else {
            packed_bytes(py, &img)?
        };
        let out = pil.call_method1("frombytes", (mode, (img.width(), img.height()), data))?;
        if let Some(icc) = img.icc_profile() {
            out.getattr("info")?
                .set_item("icc_profile", PyBytes::new(py, icc))?;
        }
        Ok(out)
    }

    /// Width in pixels.
    #[getter]
    fn width(&self) -> u32 {
        self.image.width()
    }

    /// Height in pixels.
    #[getter]
    fn height(&self) -> u32 {
        self.image.height()
    }

    /// Shape of the array view: (height, width) for gray, (height, width, channels) otherwise.
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let img = &self.image;
        let (h, w) = (img.height() as usize, img.width() as usize);
        if img.layout() == Layout::Gray {
            PyTuple::new(py, [h, w])
        } else {
            PyTuple::new(py, [h, w, img.channels()])
        }
    }

    /// Channel layout: "gray", "graya", "rgb", "rgba", "bgr" or "bgra".
    #[getter]
    fn layout(&self) -> &'static str {
        self.image.layout().name()
    }

    /// Sample type: "u8", "u16" or "f32".
    #[getter]
    fn sample_type(&self) -> &'static str {
        self.image.sample_type().name()
    }

    /// Number of channels, alpha included.
    #[getter]
    fn channels(&self) -> usize {
        self.image.channels()
    }

    /// Color space label: "srgb", "linear" or "unknown". It does not change the pixels.
    #[getter]
    fn color_space(&self) -> &'static str {
        color_space_name(self.image.format().color_space)
    }

    /// Whether the color is premultiplied by alpha.
    #[getter]
    fn premultiplied(&self) -> bool {
        self.image.format().premultiplied
    }

    /// ICC profile read from the file, or None. save and encode embed it.
    #[getter]
    fn icc_profile<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        self.image.icc_profile().map(|b| PyBytes::new(py, b))
    }

    /// The pixels as bytes, rows packed without padding (native byte order for u16 and f32).
    #[pyo3(text_signature = "($self)")]
    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        packed_bytes(py, &self.image)
    }

    /// Whether the size, sample type, layout and pixels are all the same as other's.
    #[pyo3(text_signature = "($self, other)")]
    fn same_pixels(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let other = convert::image(other, "other")?;
        let me = &self.image;
        crate::run::compute(py, || Ok(me.same_pixels(&other)))
    }

    /// The same pixels read as another layout with the same number of channels, for example
    /// to fix an array that was BGR but passed as RGB.
    #[pyo3(text_signature = "($self, layout)")]
    fn relabel(&self, py: Python<'_>, layout: &Bound<'_, PyAny>) -> PyResult<PyImage> {
        let layout = enums::layout(layout, "layout")?;
        self.image
            .relabel(layout)
            .map(PyImage::new)
            .map_err(|e| errors::to_py(py, e))
    }

    /// The same pixels with another color space label ("srgb", "linear" or "unknown").
    #[pyo3(text_signature = "($self, color_space)")]
    fn with_color_space(&self, color_space: &Bound<'_, PyAny>) -> PyResult<PyImage> {
        let cs = self::color_space(color_space, "color_space")?;
        Ok(PyImage::new(self.image.with_color_space(cs)))
    }

    /// The same pixels marked as premultiplied by alpha or not. Use premultiply and
    /// unpremultiply to convert the pixels.
    #[pyo3(text_signature = "($self, premultiplied)")]
    fn with_premultiplied(&self, premultiplied: &Bound<'_, PyAny>) -> PyResult<PyImage> {
        let p = convert::boolean(premultiplied, "premultiplied")?;
        Ok(PyImage::new(self.image.with_premultiplied(p)))
    }

    /// The same pixels with another ICC profile (bytes), or without one (None).
    #[pyo3(text_signature = "($self, icc_profile)")]
    fn with_icc_profile(&self, icc_profile: &Bound<'_, PyAny>) -> PyResult<PyImage> {
        let icc = if icc_profile.is_none() {
            None
        } else {
            let bytes = convert::bytes(icc_profile, "icc_profile")?;
            Some(Arc::<[u8]>::from(&*bytes))
        };
        Ok(PyImage::new(self.image.with_icc_profile(icc)))
    }

    fn __repr__(&self) -> String {
        let img = &self.image;
        let mut s = format!(
            "<miwake.Image {}x{} {} {}",
            img.width(),
            img.height(),
            img.layout().name(),
            img.sample_type().name()
        );
        if img.format().premultiplied {
            s.push_str(" premultiplied");
        }
        if img.format().color_space != ColorSpace::Srgb {
            s.push(' ');
            s.push_str(color_space_name(img.format().color_space));
        }
        s.push('>');
        s
    }

    fn __copy__(slf: Bound<'_, Self>) -> Bound<'_, Self> {
        slf
    }

    fn __deepcopy__<'py>(slf: Bound<'py, Self>, _memo: &Bound<'py, PyAny>) -> Bound<'py, Self> {
        slf
    }

    fn __reduce__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyTuple>)> {
        let img = &self.image;
        let factory = py.import("miwake._miwake")?.getattr("_image_from_state")?;
        let icc = match img.icc_profile() {
            Some(b) => PyBytes::new(py, b).into_any(),
            None => py.None().into_bound(py),
        };
        let args = PyTuple::new(
            py,
            [
                img.width().into_pyobject(py)?.into_any(),
                img.height().into_pyobject(py)?.into_any(),
                PyString::new(py, img.layout().name()).into_any(),
                PyString::new(py, img.sample_type().name()).into_any(),
                PyString::new(py, color_space_name(img.format().color_space)).into_any(),
                img.format()
                    .premultiplied
                    .into_pyobject(py)?
                    .to_owned()
                    .into_any(),
                icc,
                packed_bytes(py, img)?.into_any(),
            ],
        )?;
        Ok((factory, args))
    }

    /// 読み取り専用で書き出す。形は gray なら (H, W)、ほかは (H, W, C)。書き込みの要求は
    /// BufferError。行に余白のあるビュー (crop の結果) は、間隔を渡せる要求にだけ応える。
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        if view.is_null() {
            return Err(PyBufferError::new_err("view is null"));
        }
        let has = |flag: c_int| flags & flag == flag;
        if has(ffi::PyBUF_WRITABLE) {
            return Err(PyBufferError::new_err(
                "miwake.Image is read-only; copy it to write (for example numpy.array(img))",
            ));
        }
        let img = slf.get().image();
        let size = img.sample_type().size() as isize;
        let (h, w, c) = (
            img.height() as isize,
            img.width() as isize,
            img.channels() as isize,
        );
        let (bytes, offset, stride) = img.raw();
        let packed = img.is_packed();
        if !packed
            && (!has(ffi::PyBUF_STRIDES)
                || has(ffi::PyBUF_C_CONTIGUOUS)
                || has(ffi::PyBUF_ANY_CONTIGUOUS))
        {
            return Err(PyBufferError::new_err(
                "this image is a view with padded rows and is not contiguous; use img.copy()",
            ));
        }
        if has(ffi::PyBUF_F_CONTIGUOUS)
            && !(packed && [h, w, c].iter().filter(|&&d| d > 1).count() <= 1)
        {
            return Err(PyBufferError::new_err(
                "miwake.Image is stored in C order, not Fortran order",
            ));
        }
        let gray = img.layout() == Layout::Gray;
        let dims: Box<[isize; 6]> = if gray {
            Box::new([h, w, 0, stride as isize, size, 0])
        } else {
            Box::new([h, w, c, stride as isize, c * size, size])
        };
        let format = if has(ffi::PyBUF_FORMAT) {
            element_format(img.sample_type()).as_ptr().cast_mut()
        } else {
            std::ptr::null_mut()
        };
        // SAFETY: `view` は呼ぶ側が渡す有効な Py_buffer。`buf` は `slf` が持つ画像の画素で、
        // `obj` に入れた `slf` の参照が解放されるまで動かない。`shape` と `strides` は
        // `internal` に置いた箱を指し、`__releasebuffer__` で解放する。
        unsafe {
            (*view).buf = bytes.as_ptr().add(offset).cast::<c_void>().cast_mut();
            (*view).len = h * w * c * size;
            (*view).readonly = 1;
            (*view).itemsize = size;
            (*view).format = format;
            (*view).suboffsets = std::ptr::null_mut();
            if has(ffi::PyBUF_ND) {
                let dims = Box::into_raw(dims);
                (*view).ndim = if gray { 2 } else { 3 };
                (*view).shape = (*dims).as_mut_ptr();
                (*view).strides = if has(ffi::PyBUF_STRIDES) {
                    (*dims).as_mut_ptr().add(3)
                } else {
                    std::ptr::null_mut()
                };
                (*view).internal = dims.cast::<c_void>();
            } else {
                (*view).ndim = 1;
                (*view).shape = std::ptr::null_mut();
                (*view).strides = std::ptr::null_mut();
                (*view).internal = std::ptr::null_mut();
            }
            (*view).obj = slf.into_any().into_ptr();
        }
        Ok(())
    }

    unsafe fn __releasebuffer__(&self, view: *mut ffi::Py_buffer) {
        // SAFETY: `internal` は `__getbuffer__` が `Box::into_raw` で作ったもの (か null)。
        unsafe {
            let dims = (*view).internal.cast::<[isize; 6]>();
            if !dims.is_null() {
                drop(Box::from_raw(dims));
                (*view).internal = std::ptr::null_mut();
            }
        }
    }
}

/// pickle の復元 (`Image.__reduce__` が返す)。
#[pyfunction]
#[pyo3(name = "_image_from_state")]
pub(crate) fn image_from_state(
    width: &Bound<'_, PyAny>,
    height: &Bound<'_, PyAny>,
    layout: &Bound<'_, PyAny>,
    sample_type: &Bound<'_, PyAny>,
    color_space: &Bound<'_, PyAny>,
    premultiplied: &Bound<'_, PyAny>,
    icc_profile: &Bound<'_, PyAny>,
    data: &Bound<'_, PyAny>,
) -> PyResult<PyImage> {
    let spec = Spec {
        layout: Some(enums::layout(layout, "layout")?),
        width: Some(convert::u32(width, "width")?),
        height: Some(convert::u32(height, "height")?),
        stride: None,
        sample_type: Some(enums::sample_type(sample_type, "sample_type")?),
    };
    let img = buffer::import(data, &spec, CopyMode::IfNeeded)?
        .with_color_space(self::color_space(color_space, "color_space")?)
        .with_premultiplied(convert::boolean(premultiplied, "premultiplied")?);
    let img = if icc_profile.is_none() {
        img
    } else {
        let bytes = convert::bytes(icc_profile, "icc_profile")?;
        img.with_icc_profile(Some(Arc::<[u8]>::from(&*bytes)))
    };
    Ok(PyImage::new(img))
}
