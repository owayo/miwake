//! `miwake.Image`: 不変の画像。
//!
//! 操作のメソッド (`crop`、`resize`、`find` など) は `generated/ops.rs` に生成する。ここには
//! 作り方 (`from_buffer`、Pillow との行き来)、属性、buffer protocol での書き出し、pickle を
//! 手で書く。doc コメントは Python の docstring になるので英語で書き、型スタブの docstring と
//! 同じにする。

use std::ffi::{c_int, c_void};
use std::sync::Arc;

use miwake::{ColorSpace, Image, ImageBuf, Layout, PixelFormat, SampleType};
use pyo3::exceptions::{PyAttributeError, PyBufferError, PyImportError, PyTypeError};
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

/// ICC プロファイルの引数: バイト列 (buffer protocol) か None。
fn icc_arg(v: &Bound<'_, PyAny>) -> PyResult<Option<Arc<[u8]>>> {
    if v.is_none() {
        return Ok(None);
    }
    let bytes = convert::bytes(v, "icc_profile")?;
    Ok(Some(Arc::<[u8]>::from(&*bytes)))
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

/// Pillow の mode のうち、そのまま読み書きできるもの: mode、並び、サンプルの型、乗算済みか。
/// I;16 はリトルエンディアン、F はこのマシンのバイト順。
const PIL_MODES: [(&str, Layout, SampleType, bool); 8] = [
    ("L", Layout::Gray, SampleType::U8, false),
    ("LA", Layout::GrayA, SampleType::U8, false),
    ("La", Layout::GrayA, SampleType::U8, true),
    ("RGB", Layout::Rgb, SampleType::U8, false),
    ("RGBA", Layout::Rgba, SampleType::U8, false),
    ("RGBa", Layout::Rgba, SampleType::U8, true),
    ("I;16", Layout::Gray, SampleType::U16, false),
    ("F", Layout::Gray, SampleType::F32, false),
];

/// `Image.from_pil` の、Pillow の mode の読み方。
struct PilMode {
    layout: Layout,
    sample: SampleType,
    premultiplied: bool,
    /// u16 のバイト列がビッグエンディアンか (u16 のときだけ使う)。
    big_endian: bool,
}

impl PilMode {
    /// 乗算済みでない u8 の並び。
    const fn u8(layout: Layout) -> PilMode {
        PilMode {
            layout,
            sample: SampleType::U8,
            premultiplied: false,
            big_endian: false,
        }
    }

    /// u16 のグレー。
    const fn u16_gray(big_endian: bool) -> PilMode {
        PilMode {
            layout: Layout::Gray,
            sample: SampleType::U16,
            premultiplied: false,
            big_endian,
        }
    }
}

/// `Image.from_pil` が Pillow の mode をどう読むか。
enum PilInput {
    /// そのまま読む。
    Direct(PilMode),
    /// Pillow で先に変換してから読む (変換先の mode と、その読み方)。
    Convert(&'static str, PilMode),
    /// 読めない mode。
    Unsupported,
}

/// RGBA 画像を量子化した P 画像では、info に transparency がなくてもパレットがアルファを持つ。
fn pil_palette_has_alpha(im: &Bound<'_, PyAny>) -> PyResult<bool> {
    let palette = im.getattr("palette")?;
    Ok(!palette.is_none() && palette.getattr("mode")?.eq("RGBA")?)
}

/// Pillow の mode と透過情報から読み方を決める。
fn pil_input(mode: &str, has_transparency: bool) -> PilInput {
    match mode {
        "I;16L" => PilInput::Direct(PilMode::u16_gray(false)),
        "I;16B" => PilInput::Direct(PilMode::u16_gray(true)),
        "I;16N" => PilInput::Direct(PilMode::u16_gray(cfg!(target_endian = "big"))),
        // 情報を落とさずに広げられる mode は、先に変換する
        "1" | "L" if has_transparency => PilInput::Convert("LA", PilMode::u8(Layout::GrayA)),
        "1" => PilInput::Convert("L", PilMode::u8(Layout::Gray)),
        "P" | "RGB" if has_transparency => PilInput::Convert("RGBA", PilMode::u8(Layout::Rgba)),
        "P" | "RGBX" => PilInput::Convert("RGB", PilMode::u8(Layout::Rgb)),
        "PA" => PilInput::Convert("RGBA", PilMode::u8(Layout::Rgba)),
        _ => match PIL_MODES.iter().find(|(m, ..)| *m == mode) {
            Some(&(_, layout, sample, premultiplied)) => PilInput::Direct(PilMode {
                layout,
                sample,
                premultiplied,
                big_endian: false,
            }),
            None => PilInput::Unsupported,
        },
    }
}

/// `Image.to_pil` が書き出す Pillow の mode と、先に直す並び (BGR と BGRA は RGB と RGBA に
/// 並べ替える)。Pillow に mode の無い形式は `None`。
fn pil_output(format: PixelFormat) -> Option<(&'static str, Option<Layout>)> {
    let (layout, reorder) = match format.layout {
        Layout::Bgr => (Layout::Rgb, Some(Layout::Rgb)),
        Layout::Bgra => (Layout::Rgba, Some(Layout::Rgba)),
        layout => (layout, None),
    };
    // アルファの無い並びは、乗算済みの印があっても同じ mode にする
    let premultiplied = format.premultiplied && layout.has_alpha();
    PIL_MODES
        .iter()
        .find(|&&(_, l, s, p)| l == layout && s == format.sample && p == premultiplied)
        .map(|&(mode, ..)| (mode, reorder))
}

/// `PIL.Image` のモジュール。最初に使うときに import し、以後は同じものを使う。
fn pil_module(py: Python<'_>) -> PyResult<&Bound<'_, PyModule>> {
    static PIL: PyOnceLock<Py<PyModule>> = PyOnceLock::new();
    let pil = PIL.get_or_try_init(py, || -> PyResult<_> {
        Ok(py
            .import("PIL.Image")
            .map_err(|e| {
                let err = PyImportError::new_err("Image.to_pil needs Pillow (pip install pillow)");
                err.set_cause(py, Some(e));
                err
            })?
            .unbind())
    })?;
    Ok(pil.bind(py))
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
    /// gray u16 and F as gray f32. A transparent color in modes 1, L, P or RGB expands
    /// to an alpha channel. Modes 1, P, PA and RGBX are expanded to L, LA, RGB or RGBA.
    /// Other modes (CMYK, YCbCr, I, ...) raise UnsupportedFormatError. Convert them first.
    /// The ICC profile is kept.
    #[staticmethod]
    #[pyo3(text_signature = "(im)")]
    fn from_pil(im: &Bound<'_, PyAny>) -> PyResult<PyImage> {
        let py = im.py();
        let mode: String = match im.getattr("mode") {
            Ok(mode) => mode.extract()?,
            // Python のプロパティ内で起きた AttributeError にはトレースバックがある。
            Err(e) if e.is_instance_of::<PyAttributeError>(py) && e.traceback(py).is_none() => {
                return Err(convert::type_error("im", "a PIL.Image.Image", im));
            }
            Err(e) => return Err(e),
        };
        let info = im.getattr("info")?;
        let has_transparency =
            info.contains("transparency")? || (mode == "P" && pil_palette_has_alpha(im)?);
        let (im, spec) = match pil_input(&mode, has_transparency) {
            PilInput::Direct(spec) => (im.clone(), spec),
            PilInput::Convert(target, spec) => (im.call_method1("convert", (target,))?, spec),
            PilInput::Unsupported => {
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
            let buffer_spec = Spec::packed(spec.layout, width, height, spec.sample);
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
    fn to_pil<'py>(slf: Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        let pil = pil_module(py)?;
        let img = slf.get().image();
        let Some((mode, reorder)) = pil_output(img.format()) else {
            return Err(errors::unsupported(
                py,
                format!(
                    "Pillow has no mode for {} {} images; convert with depth(type=\"u8\") first",
                    img.layout().name(),
                    img.sample_type().name()
                ),
            ));
        };
        let source = match reorder {
            Some(layout) => {
                let src = img.clone();
                let reordered =
                    crate::run::compute(py, move || miwake::ops::color::to_layout(&src, layout))?;
                Bound::new(py, PyImage::new(reordered))?
            }
            None => slf,
        };
        let img = source.get().image();
        let size = (img.width(), img.height());
        let from_bytes =
            |data: &Bound<'py, PyAny>| pil.call_method1("frombytes", (mode, size, data));
        let out = if img.sample_type() == SampleType::U16 && cfg!(target_endian = "big") {
            // I;16 はリトルエンディアン
            let mut v = img.to_packed_vec();
            for pair in v.as_chunks_mut::<2>().0 {
                pair.swap(0, 1);
            }
            from_bytes(PyBytes::new(py, &v).as_any())?
        } else if img.is_packed() {
            // frombytes が画素をコピーするので、連続した画像はバッファを直接渡す。
            match from_bytes(source.as_any()) {
                Err(e) if e.is_instance_of::<PyTypeError>(py) => {
                    // 古い Pillow は bytes しか受け付けない。
                    drop(e);
                    from_bytes(packed_bytes(py, img)?.as_any())?
                }
                result => result?,
            }
        } else {
            from_bytes(packed_bytes(py, img)?.as_any())?
        };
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
        let icc = icc_arg(icc_profile)?;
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
            buffer::element_format(img.sample_type())
                .as_ptr()
                .cast_mut()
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
    let spec = Spec::packed(
        enums::layout(layout, "layout")?,
        convert::u32(width, "width")?,
        convert::u32(height, "height")?,
        enums::sample_type(sample_type, "sample_type")?,
    );
    let img = buffer::import(data, &spec, CopyMode::IfNeeded)?
        .with_color_space(self::color_space(color_space, "color_space")?)
        .with_premultiplied(convert::boolean(premultiplied, "premultiplied")?);
    // None なら取り込んだ画像のプロファイルをそのまま残す
    let img = match icc_arg(icc_profile)? {
        Some(icc) => img.with_icc_profile(Some(icc)),
        None => img,
    };
    Ok(PyImage::new(img))
}
