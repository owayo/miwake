// `cargo xtask codegen` が生成した。手で書き換えない。
// 元は xtask/src/ops/ の操作の宣言と、xtask/src/codegen/python.rs。

//! 操作のメソッドと関数。引数の変換、宣言の式による Rust の引数の組み立て、GIL を
//! 離した計算、戻り値の変換を行う。

use pyo3::prelude::*;

use crate::convert::{self, Kw};
use crate::{errors, run};

/// 列挙の名前の変換。
pub(crate) mod enums {
    use pyo3::prelude::*;

    use crate::convert;

    /// `layout` の値を読む (公開名だけを受ける)。
    pub(crate) fn layout(v: &Bound<'_, PyAny>, name: &str) -> PyResult<miwake_core::Layout> {
        let s = convert::choice(v, name)?;
        match &*s {
            "gray" => Ok(miwake_core::Layout::Gray),
            "graya" => Ok(miwake_core::Layout::GrayA),
            "rgb" => Ok(miwake_core::Layout::Rgb),
            "rgba" => Ok(miwake_core::Layout::Rgba),
            "bgr" => Ok(miwake_core::Layout::Bgr),
            "bgra" => Ok(miwake_core::Layout::Bgra),
            other => Err(convert::unknown_choice(
                v.py(),
                name,
                other,
                &["gray", "graya", "rgb", "rgba", "bgr", "bgra"],
            )),
        }
    }

    /// `sample_type` の値を読む (公開名だけを受ける)。
    pub(crate) fn sample_type(
        v: &Bound<'_, PyAny>,
        name: &str,
    ) -> PyResult<miwake_core::SampleType> {
        let s = convert::choice(v, name)?;
        match &*s {
            "u8" => Ok(miwake_core::SampleType::U8),
            "u16" => Ok(miwake_core::SampleType::U16),
            "f32" => Ok(miwake_core::SampleType::F32),
            other => Err(convert::unknown_choice(
                v.py(),
                name,
                other,
                &["u8", "u16", "f32"],
            )),
        }
    }

    /// `gray_weights` の値を読む (公開名だけを受ける)。
    pub(crate) fn gray_weights(
        v: &Bound<'_, PyAny>,
        name: &str,
    ) -> PyResult<miwake::ops::color::GrayWeights> {
        let s = convert::choice(v, name)?;
        match &*s {
            "bt601" => Ok(miwake::ops::color::GrayWeights::Bt601),
            "bt709" => Ok(miwake::ops::color::GrayWeights::Bt709),
            "average" => Ok(miwake::ops::color::GrayWeights::Average),
            other => Err(convert::unknown_choice(
                v.py(),
                name,
                other,
                &["bt601", "bt709", "average"],
            )),
        }
    }

    /// `pad_mode` の値を読む (公開名だけを受ける)。
    pub(crate) fn pad_mode(
        v: &Bound<'_, PyAny>,
        name: &str,
    ) -> PyResult<miwake::ops::geometry::PadMode> {
        let s = convert::choice(v, name)?;
        match &*s {
            "constant" => Ok(miwake::ops::geometry::PadMode::Constant),
            "edge" => Ok(miwake::ops::geometry::PadMode::Edge),
            "reflect" => Ok(miwake::ops::geometry::PadMode::Reflect),
            other => Err(convert::unknown_choice(
                v.py(),
                name,
                other,
                &["constant", "edge", "reflect"],
            )),
        }
    }

    /// `fit` の値を読む (公開名だけを受ける)。
    pub(crate) fn fit(v: &Bound<'_, PyAny>, name: &str) -> PyResult<miwake::ops::resize::Fit> {
        let s = convert::choice(v, name)?;
        match &*s {
            "stretch" => Ok(miwake::ops::resize::Fit::Stretch),
            "contain" => Ok(miwake::ops::resize::Fit::Contain),
            "cover" => Ok(miwake::ops::resize::Fit::Cover),
            other => Err(convert::unknown_choice(
                v.py(),
                name,
                other,
                &["stretch", "contain", "cover"],
            )),
        }
    }

    /// `filter` の値を読む (公開名だけを受ける)。
    pub(crate) fn filter(
        v: &Bound<'_, PyAny>,
        name: &str,
    ) -> PyResult<miwake::ops::resize::Filter> {
        let s = convert::choice(v, name)?;
        match &*s {
            "nearest" => Ok(miwake::ops::resize::Filter::Nearest),
            "box" => Ok(miwake::ops::resize::Filter::Box),
            "bilinear" => Ok(miwake::ops::resize::Filter::Bilinear),
            "bicubic" => Ok(miwake::ops::resize::Filter::Bicubic),
            "mitchell" => Ok(miwake::ops::resize::Filter::Mitchell),
            "lanczos3" => Ok(miwake::ops::resize::Filter::Lanczos3),
            other => Err(convert::unknown_choice(
                v.py(),
                name,
                other,
                &[
                    "nearest", "box", "bilinear", "bicubic", "mitchell", "lanczos3",
                ],
            )),
        }
    }

    /// `metric` の値を読む (別名も受ける)。
    pub(crate) fn metric(v: &Bound<'_, PyAny>, name: &str) -> PyResult<miwake::matching::Metric> {
        let s = convert::choice(v, name)?;
        miwake::matching::Metric::parse(&s).map_err(|_| {
            convert::unknown_choice(
                v.py(),
                name,
                &s,
                &[
                    "auto",
                    "pixel",
                    "pixel_rms",
                    "zncc",
                    "ncc",
                    "ssd",
                    "ssd_normed",
                    "ccorr",
                    "ccoeff",
                    "sad",
                    "sad_normed",
                    "exact",
                ],
            )
        })
    }

    /// `file_format` の値を読む (公開名だけを受ける)。
    pub(crate) fn file_format(
        v: &Bound<'_, PyAny>,
        name: &str,
    ) -> PyResult<miwake::codec::FileFormat> {
        let s = convert::choice(v, name)?;
        match &*s {
            "png" => Ok(miwake::codec::FileFormat::Png),
            "jpeg" => Ok(miwake::codec::FileFormat::Jpeg),
            "webp" => Ok(miwake::codec::FileFormat::WebP),
            "bmp" => Ok(miwake::codec::FileFormat::Bmp),
            other => Err(convert::unknown_choice(
                v.py(),
                name,
                other,
                &["png", "jpeg", "webp", "bmp"],
            )),
        }
    }
}

/// 宣言の式 (`Build::Expr`) で Rust の引数を作る。
mod build {
    /// `open` の `options`。
    pub(super) fn open_options(
        gray: bool,
        orient: bool,
        limit_pixels: Option<u64>,
    ) -> miwake_core::Result<miwake::OpenOptions> {
        Ok(miwake::OpenOptions::default()
            .with_gray(gray)
            .with_orient(orient)
            .with_limit_pixels(limit_pixels))
    }

    /// `decode` の `options`。
    pub(super) fn decode_options(
        gray: bool,
        orient: bool,
        limit_pixels: Option<u64>,
    ) -> miwake_core::Result<miwake::OpenOptions> {
        Ok(miwake::OpenOptions::default()
            .with_gray(gray)
            .with_orient(orient)
            .with_limit_pixels(limit_pixels))
    }

    /// `save` の `options`。
    pub(super) fn save_options(
        quality: Option<u8>,
        compression: Option<u8>,
    ) -> miwake_core::Result<miwake::codec::EncodeOptions> {
        Ok(miwake::codec::EncodeOptions {
            quality,
            compression,
        })
    }

    /// `encode` の `options`。
    pub(super) fn encode_options(
        quality: Option<u8>,
        compression: Option<u8>,
    ) -> miwake_core::Result<miwake::codec::EncodeOptions> {
        Ok(miwake::codec::EncodeOptions {
            quality,
            compression,
        })
    }

    /// `crop` の `rect`。
    pub(super) fn crop_rect(
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> miwake_core::Result<miwake_core::Rect> {
        Ok(miwake_core::Rect::new(x, y, width, height))
    }

    /// `resize` の `options`。
    pub(super) fn resize_options(
        width: Option<u32>,
        height: Option<u32>,
        fit: miwake::ops::resize::Fit,
        filter: miwake::ops::resize::Filter,
        linear: bool,
    ) -> miwake_core::Result<miwake::ops::resize::ResizeOptions> {
        Ok(
            miwake::ops::resize::ResizeOptions::new(miwake::ops::resize::TargetSize::from_sides(
                width, height,
            )?)
            .with_fit(fit)
            .with_filter(filter)
            .with_linear(linear),
        )
    }

    /// `color_at` の `size`。
    pub(super) fn color_at_size(width: i32, height: i32) -> miwake_core::Result<(i32, i32)> {
        Ok((width, height))
    }

    /// `color_name_at` の `size`。
    pub(super) fn color_name_at_size(width: i32, height: i32) -> miwake_core::Result<(i32, i32)> {
        Ok((width, height))
    }

    /// `color_run_length` の `start`。
    pub(super) fn color_run_length_start(x: i32, y: i32) -> miwake_core::Result<(i32, i32)> {
        Ok((x, y))
    }

    /// `levels` の `levels`。
    pub(super) fn levels_levels(
        black: f64,
        white: f64,
        gamma: f64,
        out_black: f64,
        out_white: f64,
    ) -> miwake_core::Result<miwake::ops::tone::Levels> {
        Ok(miwake::ops::tone::Levels {
            black,
            white,
            gamma,
            out_black,
            out_white,
        })
    }

    /// `find` の `options`。
    pub(super) fn find_options(
        metric: miwake::matching::Metric,
        threshold: miwake::matching::Threshold,
        tolerance: f64,
        roi: Option<miwake_core::Rect>,
        mask: miwake::matching::MaskMode,
        deadline: Option<std::time::Duration>,
    ) -> miwake_core::Result<miwake::matching::MatchOptions> {
        Ok(miwake::matching::MatchOptions {
            metric,
            threshold,
            tolerance,
            roi,
            mask,
            deadline,
            ..miwake::matching::MatchOptions::default()
        })
    }

    /// `find_all` の `options`。
    pub(super) fn find_all_options(
        metric: miwake::matching::Metric,
        threshold: miwake::matching::Threshold,
        tolerance: f64,
        roi: Option<miwake_core::Rect>,
        mask: miwake::matching::MaskMode,
        max_overlap: f64,
        limit: Option<usize>,
        deadline: Option<std::time::Duration>,
    ) -> miwake_core::Result<miwake::matching::MatchOptions> {
        Ok(miwake::matching::MatchOptions {
            metric,
            threshold,
            tolerance,
            roi,
            mask,
            max_overlap,
            limit,
            deadline,
            ..miwake::matching::MatchOptions::default()
        })
    }

    /// `score_map` の `options`。
    pub(super) fn score_map_options(
        metric: miwake::matching::Metric,
        tolerance: f64,
        roi: Option<miwake_core::Rect>,
        mask: miwake::matching::MaskMode,
        deadline: Option<std::time::Duration>,
    ) -> miwake_core::Result<miwake::matching::MatchOptions> {
        Ok(miwake::matching::MatchOptions {
            metric,
            tolerance,
            roi,
            mask,
            deadline,
            ..miwake::matching::MatchOptions::default()
        })
    }
}

#[pymethods]
impl crate::image::PyImage {
    /// Write the image to a file, embedding its ICC profile.
    ///
    /// Args:
    ///     path: File to write.
    ///     format: File format. One of "png", "jpeg", "webp" or "bmp". Omitted or
    ///         None: decided by the file extension.
    ///     quality: JPEG quality. Below 90, color is stored at half the resolution in
    ///         each direction (4:2:0). Ignored by the other formats. Range: 1 to 100.
    ///         Omitted or None: 90.
    ///     compression: PNG compression level. Level 0 stores pixels uncompressed, 1–2
    ///         favor speed, and 3–9 use zlib-rs. Compared with miniz_oxide, photos
    ///         usually encode faster. For large areas of solid color, 3–6 can produce
    ///         larger files and 9 can take longer to produce a smaller file. Other
    ///         formats ignore this setting. Range: 0 to 9. Omitted or None: the
    ///         encoder's default (about 6).
    ///     sync_new_file: Wait for disk sync on new files. With false, skip it where
    ///         hard links work. A power loss can leave an incomplete file and delayed
    ///         disk space errors may go undetected. Replacements always wait. Defaults
    ///         to True.
    #[pyo3(signature = (path, *, format = Kw::omitted(), quality = Kw::omitted(), compression = Kw::omitted(), sync_new_file = Kw::omitted()), text_signature = "($self, path, *, format=None, quality=None, compression=None, sync_new_file=True)")]
    fn save<'py>(
        &self,
        py: Python<'py>,
        path: &Bound<'py, PyAny>,
        format: Kw<'py>,
        quality: Kw<'py>,
        compression: Kw<'py>,
        sync_new_file: Kw<'py>,
    ) -> PyResult<()> {
        let path = convert::path(path, "path")?;
        let format = convert::optional(format, "format", enums::file_format)?;
        let quality = convert::optional(quality, "quality", convert::integer::<u8>(1, 100))?;
        let compression =
            convert::optional(compression, "compression", convert::integer::<u8>(0, 9))?;
        let sync_new_file =
            convert::or_default(sync_new_file, "sync_new_file", || true, convert::boolean)?;
        let options =
            build::save_options(quality, compression).map_err(|e| errors::to_py(py, e))?;
        let receiver = self.image();
        run::compute(py, || {
            miwake::codec::write_file_with_sync(receiver, &path, format, &options, sync_new_file)
        })
    }

    /// Encode the image into the bytes of a file of the given format, embedding its
    /// ICC profile.
    ///
    /// Args:
    ///     format: File format. One of "png", "jpeg", "webp" or "bmp".
    ///     quality: JPEG quality. Below 90, color is stored at half the resolution in
    ///         each direction (4:2:0). Ignored by the other formats. Range: 1 to 100.
    ///         Omitted or None: 90.
    ///     compression: PNG compression level. Level 0 stores pixels uncompressed, 1–2
    ///         favor speed, and 3–9 use zlib-rs. Compared with miniz_oxide, photos
    ///         usually encode faster. For large areas of solid color, 3–6 can produce
    ///         larger files and 9 can take longer to produce a smaller file. Other
    ///         formats ignore this setting. Range: 0 to 9. Omitted or None: the
    ///         encoder's default (about 6).
    ///
    /// Returns:
    ///     Contents of the file.
    #[pyo3(signature = (format, *, quality = Kw::omitted(), compression = Kw::omitted()), text_signature = "($self, format, *, quality=None, compression=None)")]
    fn encode<'py>(
        &self,
        py: Python<'py>,
        format: &Bound<'py, PyAny>,
        quality: Kw<'py>,
        compression: Kw<'py>,
    ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let format = enums::file_format(format, "format")?;
        let quality = convert::optional(quality, "quality", convert::integer::<u8>(1, 100))?;
        let compression =
            convert::optional(compression, "compression", convert::integer::<u8>(0, 9))?;
        let options =
            build::encode_options(quality, compression).map_err(|e| errors::to_py(py, e))?;
        let receiver = self.image();
        let result = run::compute(py, || miwake::codec::encode(receiver, format, &options))?;
        Ok(pyo3::types::PyBytes::new(py, &result))
    }

    /// Crop a rectangle.
    ///
    /// The result is a view that shares the source buffer; no pixels are copied. An
    /// empty rectangle or one that reaches outside the image is an error.
    ///
    /// Args:
    ///     x: Left edge. Unit: pixels.
    ///     y: Top edge. Unit: pixels.
    ///     width: Width. Unit: pixels.
    ///     height: Height. Unit: pixels.
    ///
    /// Returns:
    ///     The new image.
    #[pyo3(signature = (x, y, width, height), text_signature = "($self, x, y, width, height)")]
    fn crop<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        y: &Bound<'py, PyAny>,
        width: &Bound<'py, PyAny>,
        height: &Bound<'py, PyAny>,
    ) -> PyResult<crate::image::PyImage> {
        let x = convert::u32(x, "x")?;
        let y = convert::u32(y, "y")?;
        let width = convert::u32(width, "width")?;
        let height = convert::u32(height, "height")?;
        let rect = build::crop_rect(x, y, width, height).map_err(|e| errors::to_py(py, e))?;
        let receiver = self.image();
        let result = run::compute(py, || receiver.crop(rect))?;
        Ok(crate::image::PyImage::new(result))
    }

    /// Copy the pixels into a new packed buffer, so that a small crop does not keep a
    /// large source image alive.
    ///
    /// Returns:
    ///     The new image.
    #[pyo3(signature = (), text_signature = "($self)")]
    fn copy<'py>(&self, py: Python<'py>) -> PyResult<crate::image::PyImage> {
        let receiver = self.image();
        let result = run::compute(py, || Ok(receiver.copy()))?;
        Ok(crate::image::PyImage::new(result))
    }

    /// Add borders.
    ///
    /// `mode` chooses how to fill them: a constant color, the edge pixels, or a
    /// reflection. Without any border the input is returned as is.
    ///
    /// Args:
    ///     left: Pixels to add on the left. Defaults to 0.
    ///     top: Pixels to add at the top. Defaults to 0.
    ///     right: Pixels to add on the right. Defaults to 0.
    ///     bottom: Pixels to add at the bottom. Defaults to 0.
    ///     mode: How to fill the border. One of "constant", "edge" or "reflect".
    ///         Defaults to "constant".
    ///     fill: Border color for `constant`; the default is opaque black. One value
    ///         sets every color channel and makes alpha opaque; otherwise give one
    ///         value per channel in memory order (B, G, R for BGR). Ignored by the
    ///         other modes. Unit: normalized (0 to 1). Defaults to [0.0].
    ///
    /// Returns:
    ///     The new image.
    #[pyo3(signature = (*, left = Kw::omitted(), top = Kw::omitted(), right = Kw::omitted(), bottom = Kw::omitted(), mode = Kw::omitted(), fill = Kw::omitted()), text_signature = "($self, *, left=0, top=0, right=0, bottom=0, mode='constant', fill=[0.0])")]
    fn pad<'py>(
        &self,
        py: Python<'py>,
        left: Kw<'py>,
        top: Kw<'py>,
        right: Kw<'py>,
        bottom: Kw<'py>,
        mode: Kw<'py>,
        fill: Kw<'py>,
    ) -> PyResult<crate::image::PyImage> {
        let left = convert::or_default(left, "left", || 0, convert::u32)?;
        let top = convert::or_default(top, "top", || 0, convert::u32)?;
        let right = convert::or_default(right, "right", || 0, convert::u32)?;
        let bottom = convert::or_default(bottom, "bottom", || 0, convert::u32)?;
        let mode = convert::or_default(
            mode,
            "mode",
            || miwake::ops::geometry::PadMode::Constant,
            enums::pad_mode,
        )?;
        let fill = convert::or_default(fill, "fill", || vec![0.0], convert::f64_list)?;
        let receiver = self.image();
        let result = run::compute(py, || {
            miwake::ops::geometry::pad(receiver, left, top, right, bottom, mode, &fill)
        })?;
        Ok(crate::image::PyImage::new(result))
    }

    /// Cut away a uniform border.
    ///
    /// Pixels that differ from the background color by at most `fuzz` on every channel
    /// (alpha included) count as background. Returns the cropped view and its
    /// rectangle in the input; when everything is background, the top-left 1x1 pixel.
    ///
    /// Args:
    ///     fuzz: Largest difference from the background that still counts as
    ///         background. Unit: normalized (0 to 1). Range: at least 0. Defaults to
    ///         0.0.
    ///     background: Background color; same rules as `fill` of `pad`. Unit:
    ///         normalized (0 to 1). Omitted or None: the color of the top-left pixel.
    ///
    /// Returns:
    ///     The cropped view and its rectangle in the input.
    #[pyo3(signature = (*, fuzz = Kw::omitted(), background = Kw::omitted()), text_signature = "($self, *, fuzz=0.0, background=None)")]
    fn trim<'py>(
        &self,
        py: Python<'py>,
        fuzz: Kw<'py>,
        background: Kw<'py>,
    ) -> PyResult<(crate::image::PyImage, crate::types::PyRect)> {
        let fuzz = convert::or_default(fuzz, "fuzz", || 0.0, convert::f64)?;
        let background = convert::optional(background, "background", convert::f64_list)?;
        let receiver = self.image();
        let result = run::compute(py, || {
            miwake::ops::geometry::trim(receiver, fuzz, background.as_deref())
        })?;
        Ok((
            crate::image::PyImage::new(result.0),
            crate::types::PyRect::new(result.1),
        ))
    }

    /// Flip upside down.
    ///
    /// Returns:
    ///     The new image.
    #[pyo3(signature = (), text_signature = "($self)")]
    fn flip_vertical<'py>(&self, py: Python<'py>) -> PyResult<crate::image::PyImage> {
        let receiver = self.image();
        let result = run::compute(py, || Ok(miwake::ops::geometry::flip_vertical(receiver)))?;
        Ok(crate::image::PyImage::new(result))
    }

    /// Flip left to right.
    ///
    /// Returns:
    ///     The new image.
    #[pyo3(signature = (), text_signature = "($self)")]
    fn flip_horizontal<'py>(&self, py: Python<'py>) -> PyResult<crate::image::PyImage> {
        let receiver = self.image();
        let result = run::compute(py, || Ok(miwake::ops::geometry::flip_horizontal(receiver)))?;
        Ok(crate::image::PyImage::new(result))
    }

    /// Rotate by a multiple of 90 degrees.
    ///
    /// Positive turns are clockwise, negative ones counterclockwise; only the
    /// remainder of 4 matters.
    ///
    /// Args:
    ///     turns: Number of quarter turns clockwise. Defaults to 1.
    ///
    /// Returns:
    ///     The new image.
    #[pyo3(signature = (*, turns = Kw::omitted()), text_signature = "($self, *, turns=1)")]
    fn rotate90<'py>(&self, py: Python<'py>, turns: Kw<'py>) -> PyResult<crate::image::PyImage> {
        let turns = convert::or_default(turns, "turns", || 1, convert::i32)?;
        let receiver = self.image();
        let result = run::compute(py, || Ok(miwake::ops::geometry::rotate90(receiver, turns)))?;
        Ok(crate::image::PyImage::new(result))
    }

    /// Scale up or down.
    ///
    /// With only `width` or only `height`, the other side keeps the aspect ratio; with
    /// both, `fit` decides. At least one of them is required, and 0 is an error.
    /// Images with straight alpha are resampled with color weighted by alpha.
    ///
    /// Args:
    ///     width: Output width. Unit: pixels. Range: at least 1. Omitted or None:
    ///         decided from `height`, keeping the aspect ratio.
    ///     height: Output height. Unit: pixels. Range: at least 1. Omitted or None:
    ///         decided from `width`, keeping the aspect ratio.
    ///     fit: How to fit when both width and height are given. One of "stretch",
    ///         "contain" or "cover". Defaults to "stretch".
    ///     filter: Resampling filter. One of "nearest", "box", "bilinear", "bicubic",
    ///         "mitchell" or "lanczos3". Defaults to "lanczos3".
    ///     linear: Convert sRGB values to linear light before resampling and back
    ///         afterwards. Defaults to False.
    ///
    /// Returns:
    ///     The new image.
    #[pyo3(signature = (*, width = Kw::omitted(), height = Kw::omitted(), fit = Kw::omitted(), filter = Kw::omitted(), linear = Kw::omitted()), text_signature = "($self, *, width=None, height=None, fit='stretch', filter='lanczos3', linear=False)")]
    fn resize<'py>(
        &self,
        py: Python<'py>,
        width: Kw<'py>,
        height: Kw<'py>,
        fit: Kw<'py>,
        filter: Kw<'py>,
        linear: Kw<'py>,
    ) -> PyResult<crate::image::PyImage> {
        let width = convert::optional(width, "width", convert::integer::<u32>(1, 4294967295))?;
        let height = convert::optional(height, "height", convert::integer::<u32>(1, 4294967295))?;
        let fit =
            convert::or_default(fit, "fit", || miwake::ops::resize::Fit::Stretch, enums::fit)?;
        let filter = convert::or_default(
            filter,
            "filter",
            || miwake::ops::resize::Filter::Lanczos3,
            enums::filter,
        )?;
        let linear = convert::or_default(linear, "linear", || false, convert::boolean)?;
        let options = build::resize_options(width, height, fit, filter, linear)
            .map_err(|e| errors::to_py(py, e))?;
        let receiver = self.image();
        let result = run::compute(py, || miwake::ops::resize::resize(receiver, &options))?;
        Ok(crate::image::PyImage::new(result))
    }

    /// Convert to gray.
    ///
    /// Alpha is kept (the result is GrayA); a gray input is returned as is.
    ///
    /// Args:
    ///     weights: Weights of R, G and B. One of "bt601", "bt709" or "average".
    ///         Defaults to "bt601".
    ///
    /// Returns:
    ///     The new image.
    #[pyo3(signature = (*, weights = Kw::omitted()), text_signature = "($self, *, weights='bt601')")]
    fn gray<'py>(&self, py: Python<'py>, weights: Kw<'py>) -> PyResult<crate::image::PyImage> {
        let weights = convert::or_default(
            weights,
            "weights",
            || miwake::ops::color::GrayWeights::Bt601,
            enums::gray_weights,
        )?;
        let receiver = self.image();
        let result = run::compute(py, || miwake::ops::color::gray(receiver, weights))?;
        Ok(crate::image::PyImage::new(result))
    }

    /// Convert the channel layout: swap RGB and BGR, add alpha (opaque) or drop it,
    /// and convert between gray (BT.601) and color.
    ///
    /// The same layout is returned as is.
    ///
    /// Args:
    ///     layout: Target layout. One of "gray", "graya", "rgb", "rgba", "bgr" or
    ///         "bgra".
    ///
    /// Returns:
    ///     The new image.
    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn to<'py>(
        &self,
        py: Python<'py>,
        layout: &Bound<'py, PyAny>,
    ) -> PyResult<crate::image::PyImage> {
        let layout = enums::layout(layout, "layout")?;
        let receiver = self.image();
        let result = run::compute(py, || miwake::ops::color::to_layout(receiver, layout))?;
        Ok(crate::image::PyImage::new(result))
    }

    /// Multiply color by alpha (premultiplied alpha).
    ///
    /// Images without alpha and images that are already premultiplied are returned as
    /// is.
    ///
    /// Returns:
    ///     The new image.
    #[pyo3(signature = (), text_signature = "($self)")]
    fn premultiply<'py>(&self, py: Python<'py>) -> PyResult<crate::image::PyImage> {
        let receiver = self.image();
        let result = run::compute(py, || miwake::ops::color::premultiply(receiver))?;
        Ok(crate::image::PyImage::new(result))
    }

    /// Divide premultiplied color by alpha (straight alpha); color becomes 0 where
    /// alpha is 0.
    ///
    /// Images without alpha and images that are not premultiplied are returned as is.
    ///
    /// Returns:
    ///     The new image.
    #[pyo3(signature = (), text_signature = "($self)")]
    fn unpremultiply<'py>(&self, py: Python<'py>) -> PyResult<crate::image::PyImage> {
        let receiver = self.image();
        let result = run::compute(py, || miwake::ops::color::unpremultiply(receiver))?;
        Ok(crate::image::PyImage::new(result))
    }

    /// Convert the sample type.
    ///
    /// u8 to u16 is v × 257, u16 to u8 is round(v / 257), integers to f32 divide by
    /// the maximum, and f32 to integers clamp to 0–1 and round half up.
    ///
    /// Args:
    ///     type: Target sample type. One of "u8", "u16" or "f32".
    ///
    /// Returns:
    ///     The new image.
    #[pyo3(signature = (r#type), text_signature = "($self, type)")]
    fn depth<'py>(
        &self,
        py: Python<'py>,
        r#type: &Bound<'py, PyAny>,
    ) -> PyResult<crate::image::PyImage> {
        let r#type = enums::sample_type(r#type, "type")?;
        let receiver = self.image();
        let result = run::compute(py, || miwake::ops::color::depth(receiver, r#type))?;
        Ok(crate::image::PyImage::new(result))
    }

    /// Extract one channel as a gray image.
    ///
    /// The index is in memory order (0 is blue for BGR).
    ///
    /// Args:
    ///     i: Channel index in memory order.
    ///
    /// Returns:
    ///     The new image.
    #[pyo3(signature = (i), text_signature = "($self, i)")]
    fn channel<'py>(
        &self,
        py: Python<'py>,
        i: &Bound<'py, PyAny>,
    ) -> PyResult<crate::image::PyImage> {
        let i = convert::usize(i, "i")?;
        let receiver = self.image();
        let result = run::compute(py, || miwake::ops::color::channel(receiver, i))?;
        Ok(crate::image::PyImage::new(result))
    }

    /// Split into one gray image per channel, in memory order.
    ///
    /// Returns:
    ///     One gray image per channel.
    #[pyo3(signature = (), text_signature = "($self)")]
    fn split<'py>(&self, py: Python<'py>) -> PyResult<Vec<crate::image::PyImage>> {
        let receiver = self.image();
        let result = run::compute(py, || Ok(miwake::ops::color::split(receiver)))?;
        Ok(result.into_iter().map(crate::image::PyImage::new).collect())
    }

    /// Sample the mean RGB color of a point or rectangle.
    ///
    /// Clip to the image, convert to straight 8-bit RGB and round the mean down per
    /// channel. Alpha is excluded from the average.
    ///
    /// Args:
    ///     x: Left edge.
    ///     y: Top edge.
    ///     width: Width in pixels. Defaults to 1.
    ///     height: Height in pixels. Defaults to 1.
    ///     levels: Levels per RGB channel, from 2 to 256. Round each averaged channel
    ///         to the nearest equally spaced level. Range: 2 to 256. Defaults to 256.
    ///
    /// Returns:
    ///     Uppercase #RRGGBB, or an empty string if there are no pixels in the
    ///         intersection.
    #[pyo3(signature = (x, y, *, width = Kw::omitted(), height = Kw::omitted(), levels = Kw::omitted()), text_signature = "($self, x, y, *, width=1, height=1, levels=256)")]
    fn color_at<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        y: &Bound<'py, PyAny>,
        width: Kw<'py>,
        height: Kw<'py>,
        levels: Kw<'py>,
    ) -> PyResult<String> {
        let x = convert::i32(x, "x")?;
        let y = convert::i32(y, "y")?;
        let width = convert::or_default(width, "width", || 1, convert::i32)?;
        let height = convert::or_default(height, "height", || 1, convert::i32)?;
        let levels =
            convert::or_default(levels, "levels", || 256, convert::integer::<u32>(2, 256))?;
        let size = build::color_at_size(width, height).map_err(|e| errors::to_py(py, e))?;
        let receiver = self.image();
        let result = run::compute(py, || {
            miwake::ops::sample_color::color_at(receiver, x, y, size, levels)
        })?;
        Ok(result)
    }

    /// Name the mean RGB color sampled by color_at.
    ///
    /// Choose the nearest palette entry by Euclidean RGB distance. The first entry
    /// wins a tie.
    ///
    /// Args:
    ///     x: Left edge.
    ///     y: Top edge.
    ///     width: Width in pixels. Defaults to 1.
    ///     height: Height in pixels. Defaults to 1.
    ///     levels: Levels per RGB channel, from 2 to 256. Round each averaged channel
    ///         to the nearest equally spaced level. Range: 2 to 256. Defaults to 256.
    ///     palette: Ordered color names and their RGB triples (0 to 255). Omitted or
    ///         None: the built-in 19 colors.
    ///     quiet: Return an empty string if sampling fails. Defaults to False.
    ///
    /// Returns:
    ///     Color name, or an empty string for an empty region.
    #[pyo3(signature = (x, y, *, width = Kw::omitted(), height = Kw::omitted(), levels = Kw::omitted(), palette = Kw::omitted(), quiet = Kw::omitted()), text_signature = "($self, x, y, *, width=1, height=1, levels=256, palette=None, quiet=False)")]
    fn color_name_at<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        y: &Bound<'py, PyAny>,
        width: Kw<'py>,
        height: Kw<'py>,
        levels: Kw<'py>,
        palette: Kw<'py>,
        quiet: Kw<'py>,
    ) -> PyResult<String> {
        let x = convert::i32(x, "x")?;
        let y = convert::i32(y, "y")?;
        let width = convert::or_default(width, "width", || 1, convert::i32)?;
        let height = convert::or_default(height, "height", || 1, convert::i32)?;
        let levels =
            convert::or_default(levels, "levels", || 256, convert::integer::<u32>(2, 256))?;
        let palette = convert::optional(palette, "palette", convert::palette)?;
        let quiet = convert::or_default(quiet, "quiet", || false, convert::boolean)?;
        let size = build::color_name_at_size(width, height).map_err(|e| errors::to_py(py, e))?;
        let receiver = self.image();
        let result = run::compute(py, || {
            miwake::ops::sample_color::color_name_at(
                receiver,
                x,
                y,
                size,
                levels,
                palette.as_deref(),
                quiet,
            )
        })?;
        Ok(result)
    }

    /// Count pixels whose R, G and B values all lie within the inclusive bounds.
    ///
    /// Use straight 8-bit RGB as in color_at and ignore alpha. Each lower bound must
    /// be at most its upper bound.
    ///
    /// Args:
    ///     rect: (x, y, width, height) in signed 32-bit pixels. Clip to the image.
    ///         Python also accepts a Rect.
    ///     lower: Minimum (R, G, B), each from 0 to 255.
    ///     upper: Maximum (R, G, B), each from 0 to 255.
    ///
    /// Returns:
    ///     Number of matching pixels, zero for an empty intersection.
    #[pyo3(signature = (rect, lower, upper), text_signature = "($self, rect, lower, upper)")]
    fn count_color<'py>(
        &self,
        py: Python<'py>,
        rect: &Bound<'py, PyAny>,
        lower: &Bound<'py, PyAny>,
        upper: &Bound<'py, PyAny>,
    ) -> PyResult<u64> {
        let rect = convert::sample_rect(rect, "rect")?;
        let lower = convert::rgb8(lower, "lower")?;
        let upper = convert::rgb8(upper, "upper")?;
        let receiver = self.image();
        let result = run::compute(py, || {
            miwake::ops::sample_color::count_color(receiver, rect, lower, upper)
        })?;
        Ok(result)
    }

    /// Count consecutive pixels of a given color from left to right.
    ///
    /// Stop at the first mismatch or after length pixels. Use invert to count until
    /// the first match. Pixels outside the image have the empty color name.
    ///
    /// Args:
    ///     x: Left edge.
    ///     y: Top edge.
    ///     length: Maximum number of pixels to scan.
    ///     color: Color name to compare.
    ///     invert: Count consecutive pixels with a different color. Defaults to False.
    ///     levels: Levels per RGB channel, from 2 to 256. Round each averaged channel
    ///         to the nearest equally spaced level. Range: 2 to 256. Defaults to 256.
    ///     palette: Ordered color names and their RGB triples (0 to 255). Omitted or
    ///         None: the built-in 19 colors.
    ///
    /// Returns:
    ///     Number of consecutive pixels, from zero to length.
    #[pyo3(signature = (x, y, length, color, *, invert = Kw::omitted(), levels = Kw::omitted(), palette = Kw::omitted()), text_signature = "($self, x, y, length, color, *, invert=False, levels=256, palette=None)")]
    fn color_run_length<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        y: &Bound<'py, PyAny>,
        length: &Bound<'py, PyAny>,
        color: &Bound<'py, PyAny>,
        invert: Kw<'py>,
        levels: Kw<'py>,
        palette: Kw<'py>,
    ) -> PyResult<u32> {
        let x = convert::i32(x, "x")?;
        let y = convert::i32(y, "y")?;
        let length = convert::u32(length, "length")?;
        let color = convert::color_name(color, "color")?;
        let invert = convert::or_default(invert, "invert", || false, convert::boolean)?;
        let levels =
            convert::or_default(levels, "levels", || 256, convert::integer::<u32>(2, 256))?;
        let palette = convert::optional(palette, "palette", convert::palette)?;
        let start = build::color_run_length_start(x, y).map_err(|e| errors::to_py(py, e))?;
        let receiver = self.image();
        let result = run::compute(py, || {
            miwake::ops::sample_color::color_run_length(
                receiver,
                start,
                length,
                &color,
                invert,
                levels,
                palette.as_deref(),
            )
        })?;
        Ok(result)
    }

    /// Levels (ImageMagick's -level with an output range).
    ///
    /// With t = clamp((v - black) / (white - black), 0, 1) and s = t^(1/gamma), the
    /// result is out_black × (1 - s) + out_white × s. `white` must be greater than
    /// `black` and `gamma` must be positive.
    ///
    /// Args:
    ///     black: Input black point; values at or below it become `out_black`. Unit:
    ///         normalized (0 to 1). Defaults to 0.0.
    ///     white: Input white point; values at or above it become `out_white`. Unit:
    ///         normalized (0 to 1). Defaults to 1.0.
    ///     gamma: Gamma; above 1 brightens the midtones. Range: greater than 0.
    ///         Defaults to 1.0.
    ///     out_black: Output black point. Unit: normalized (0 to 1). Defaults to 0.0.
    ///     out_white: Output white point. It may be below `out_black` (the result is
    ///         inverted). Unit: normalized (0 to 1). Defaults to 1.0.
    ///     channels: Channels to change: "color" (the color channels; alpha is left as
    ///         is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
    ///         for both RGB and BGR), or a bit mask of channel indices in memory
    ///         order. Defaults to "color".
    ///
    /// Returns:
    ///     The new image.
    #[pyo3(signature = (*, black = Kw::omitted(), white = Kw::omitted(), gamma = Kw::omitted(), out_black = Kw::omitted(), out_white = Kw::omitted(), channels = Kw::omitted()), text_signature = "($self, *, black=0.0, white=1.0, gamma=1.0, out_black=0.0, out_white=1.0, channels='color')")]
    fn levels<'py>(
        &self,
        py: Python<'py>,
        black: Kw<'py>,
        white: Kw<'py>,
        gamma: Kw<'py>,
        out_black: Kw<'py>,
        out_white: Kw<'py>,
        channels: Kw<'py>,
    ) -> PyResult<crate::image::PyImage> {
        let black = convert::or_default(black, "black", || 0.0, convert::f64)?;
        let white = convert::or_default(white, "white", || 1.0, convert::f64)?;
        let gamma = convert::or_default(gamma, "gamma", || 1.0, convert::f64)?;
        let out_black = convert::or_default(out_black, "out_black", || 0.0, convert::f64)?;
        let out_white = convert::or_default(out_white, "out_white", || 1.0, convert::f64)?;
        let channels = convert::or_default(
            channels,
            "channels",
            || miwake::ops::Channels::Color,
            convert::channels,
        )?;
        let levels = build::levels_levels(black, white, gamma, out_black, out_white)
            .map_err(|e| errors::to_py(py, e))?;
        let receiver = self.image();
        let result = run::compute(py, || {
            miwake::ops::tone::levels(receiver, &levels, channels)
        })?;
        Ok(crate::image::PyImage::new(result))
    }

    /// Gamma correction, v' = v^(1/g).
    ///
    /// Setting `g` above 1 brightens the midtones. For f32 images, this formula also
    /// applies to inputs above 1 without clamping. Negative inputs keep their sign
    /// with v' = -(-v)^(1/g).
    ///
    /// Args:
    ///     g: Gamma. Range: greater than 0.
    ///     channels: Channels to change: "color" (the color channels; alpha is left as
    ///         is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
    ///         for both RGB and BGR), or a bit mask of channel indices in memory
    ///         order. Defaults to "color".
    ///
    /// Returns:
    ///     The new image.
    #[pyo3(signature = (g, *, channels = Kw::omitted()), text_signature = "($self, g, *, channels='color')")]
    fn gamma<'py>(
        &self,
        py: Python<'py>,
        g: &Bound<'py, PyAny>,
        channels: Kw<'py>,
    ) -> PyResult<crate::image::PyImage> {
        let g = convert::f64(g, "g")?;
        let channels = convert::or_default(
            channels,
            "channels",
            || miwake::ops::Channels::Color,
            convert::channels,
        )?;
        let receiver = self.image();
        let result = run::compute(py, || miwake::ops::tone::gamma(receiver, g, channels))?;
        Ok(crate::image::PyImage::new(result))
    }

    /// Brightness and contrast with the formula of ImageMagick 7.1.2-36's
    /// -brightness-contrast (BrightnessContrastImage; the arguments are its
    /// percentages divided by 100).
    ///
    /// The slope is 1 + contrast for a negative contrast and 1 / (1 - contrast)
    /// otherwise (1e14 at 1), and v' = slope × (v - 0.5 + brightness) + 0.5, so the
    /// slope also scales the brightness. With contrast 0, brightness is simply added.
    /// Integer images are rounded to the nearest value (halves up) and clamped to
    /// their range; f32 images are not clamped.
    ///
    /// Args:
    ///     brightness: Brightness. Range: -1 to 1. Defaults to 0.0.
    ///     contrast: Contrast. Range: -1 to 1. Defaults to 0.0.
    ///     channels: Channels to change: "color" (the color channels; alpha is left as
    ///         is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
    ///         for both RGB and BGR), or a bit mask of channel indices in memory
    ///         order. Defaults to "color".
    ///
    /// Returns:
    ///     The new image.
    #[pyo3(signature = (*, brightness = Kw::omitted(), contrast = Kw::omitted(), channels = Kw::omitted()), text_signature = "($self, *, brightness=0.0, contrast=0.0, channels='color')")]
    fn brightness_contrast<'py>(
        &self,
        py: Python<'py>,
        brightness: Kw<'py>,
        contrast: Kw<'py>,
        channels: Kw<'py>,
    ) -> PyResult<crate::image::PyImage> {
        let brightness = convert::or_default(brightness, "brightness", || 0.0, convert::f64)?;
        let contrast = convert::or_default(contrast, "contrast", || 0.0, convert::f64)?;
        let channels = convert::or_default(
            channels,
            "channels",
            || miwake::ops::Channels::Color,
            convert::channels,
        )?;
        let receiver = self.image();
        let result = run::compute(py, || {
            miwake::ops::tone::brightness_contrast(receiver, brightness, contrast, channels)
        })?;
        Ok(crate::image::PyImage::new(result))
    }

    /// Tone curve through the given points (monotone cubic interpolation,
    /// Fritsch-Carlson).
    ///
    /// Points are sorted by x; at least 2 are needed and x must not repeat. Left of
    /// the first point and right of the last, the curve stays flat.
    ///
    /// Args:
    ///     points: Control points (x, y). Unit: normalized (0 to 1).
    ///     channels: Channels to change: "color" (the color channels; alpha is left as
    ///         is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
    ///         for both RGB and BGR), or a bit mask of channel indices in memory
    ///         order. Defaults to "color".
    ///
    /// Returns:
    ///     The new image.
    #[pyo3(signature = (points, *, channels = Kw::omitted()), text_signature = "($self, points, *, channels='color')")]
    fn curves<'py>(
        &self,
        py: Python<'py>,
        points: &Bound<'py, PyAny>,
        channels: Kw<'py>,
    ) -> PyResult<crate::image::PyImage> {
        let points = convert::points(points, "points")?;
        let channels = convert::or_default(
            channels,
            "channels",
            || miwake::ops::Channels::Color,
            convert::channels,
        )?;
        let receiver = self.image();
        let result = run::compute(py, || {
            miwake::ops::tone::curves(receiver, &points, channels)
        })?;
        Ok(crate::image::PyImage::new(result))
    }

    /// Stretch the minimum and maximum of the chosen channels (taken together) to 0
    /// and 1, keeping the balance between channels.
    ///
    /// A uniform image is returned as is.
    ///
    /// Args:
    ///     channels: Channels to change: "color" (the color channels; alpha is left as
    ///         is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
    ///         for both RGB and BGR), or a bit mask of channel indices in memory
    ///         order. Defaults to "color".
    ///
    /// Returns:
    ///     The new image.
    #[pyo3(signature = (*, channels = Kw::omitted()), text_signature = "($self, *, channels='color')")]
    fn auto_level<'py>(
        &self,
        py: Python<'py>,
        channels: Kw<'py>,
    ) -> PyResult<crate::image::PyImage> {
        let channels = convert::or_default(
            channels,
            "channels",
            || miwake::ops::Channels::Color,
            convert::channels,
        )?;
        let receiver = self.image();
        let result = run::compute(py, || miwake::ops::tone::auto_level(receiver, channels))?;
        Ok(crate::image::PyImage::new(result))
    }

    /// Stretch contrast like ImageMagick's -contrast-stretch: the given fractions of
    /// the darkest and the brightest pixels are saturated, and the rest is stretched
    /// to 0 to 1.
    ///
    /// `black` + `white` must be below 1.
    ///
    /// Args:
    ///     black: Fraction of pixels saturated to black. Range: at least 0. Defaults
    ///         to 0.0.
    ///     white: Fraction of pixels saturated to white. Range: at least 0. Defaults
    ///         to 0.0.
    ///     channels: Channels to change: "color" (the color channels; alpha is left as
    ///         is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
    ///         for both RGB and BGR), or a bit mask of channel indices in memory
    ///         order. Defaults to "color".
    ///
    /// Returns:
    ///     The new image.
    #[pyo3(signature = (*, black = Kw::omitted(), white = Kw::omitted(), channels = Kw::omitted()), text_signature = "($self, *, black=0.0, white=0.0, channels='color')")]
    fn contrast_stretch<'py>(
        &self,
        py: Python<'py>,
        black: Kw<'py>,
        white: Kw<'py>,
        channels: Kw<'py>,
    ) -> PyResult<crate::image::PyImage> {
        let black = convert::or_default(black, "black", || 0.0, convert::f64)?;
        let white = convert::or_default(white, "white", || 0.0, convert::f64)?;
        let channels = convert::or_default(
            channels,
            "channels",
            || miwake::ops::Channels::Color,
            convert::channels,
        )?;
        let receiver = self.image();
        let result = run::compute(py, || {
            miwake::ops::tone::contrast_stretch(receiver, black, white, channels)
        })?;
        Ok(crate::image::PyImage::new(result))
    }

    /// `contrast_stretch` with black = 0.02 and white = 0.01, as ImageMagick's
    /// -normalize.
    ///
    /// These fractions are part of pipeline version 1.
    ///
    /// Args:
    ///     channels: Channels to change: "color" (the color channels; alpha is left as
    ///         is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
    ///         for both RGB and BGR), or a bit mask of channel indices in memory
    ///         order. Defaults to "color".
    ///
    /// Returns:
    ///     The new image.
    #[pyo3(signature = (*, channels = Kw::omitted()), text_signature = "($self, *, channels='color')")]
    fn normalize<'py>(
        &self,
        py: Python<'py>,
        channels: Kw<'py>,
    ) -> PyResult<crate::image::PyImage> {
        let channels = convert::or_default(
            channels,
            "channels",
            || miwake::ops::Channels::Color,
            convert::channels,
        )?;
        let receiver = self.image();
        let result = run::compute(py, || miwake::ops::tone::normalize(receiver, channels))?;
        Ok(crate::image::PyImage::new(result))
    }

    /// Invert, v' = 1 - v (maximum - v for integer samples).
    ///
    /// Args:
    ///     channels: Channels to change: "color" (the color channels; alpha is left as
    ///         is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
    ///         for both RGB and BGR), or a bit mask of channel indices in memory
    ///         order. Defaults to "color".
    ///
    /// Returns:
    ///     The new image.
    #[pyo3(signature = (*, channels = Kw::omitted()), text_signature = "($self, *, channels='color')")]
    fn invert<'py>(&self, py: Python<'py>, channels: Kw<'py>) -> PyResult<crate::image::PyImage> {
        let channels = convert::or_default(
            channels,
            "channels",
            || miwake::ops::Channels::Color,
            convert::channels,
        )?;
        let receiver = self.image();
        let result = run::compute(py, || miwake::ops::tone::invert(receiver, channels))?;
        Ok(crate::image::PyImage::new(result))
    }

    /// Binarize: values above `value` become the maximum (1 for f32), the others 0.
    ///
    /// Args:
    ///     value: Threshold. Unit: normalized (0 to 1).
    ///     channels: Channels to change: "color" (the color channels; alpha is left as
    ///         is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
    ///         for both RGB and BGR), or a bit mask of channel indices in memory
    ///         order. Defaults to "color".
    ///
    /// Returns:
    ///     The new image.
    #[pyo3(signature = (value, *, channels = Kw::omitted()), text_signature = "($self, value, *, channels='color')")]
    fn threshold<'py>(
        &self,
        py: Python<'py>,
        value: &Bound<'py, PyAny>,
        channels: Kw<'py>,
    ) -> PyResult<crate::image::PyImage> {
        let value = convert::f64(value, "value")?;
        let channels = convert::or_default(
            channels,
            "channels",
            || miwake::ops::Channels::Color,
            convert::channels,
        )?;
        let receiver = self.image();
        let result = run::compute(py, || {
            miwake::ops::tone::threshold(receiver, value, channels)
        })?;
        Ok(crate::image::PyImage::new(result))
    }

    /// Reduce each channel to `levels` steps.
    ///
    /// With L = `levels`, the result is round(v × (L - 1)) / (L - 1). For f32 images,
    /// clamp v to the range 0 to 1 first.
    ///
    /// Args:
    ///     levels: Number of steps. Range: at least 2.
    ///     channels: Channels to change: "color" (the color channels; alpha is left as
    ///         is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
    ///         for both RGB and BGR), or a bit mask of channel indices in memory
    ///         order. Defaults to "color".
    ///
    /// Returns:
    ///     The new image.
    #[pyo3(signature = (levels, *, channels = Kw::omitted()), text_signature = "($self, levels, *, channels='color')")]
    fn posterize<'py>(
        &self,
        py: Python<'py>,
        levels: &Bound<'py, PyAny>,
        channels: Kw<'py>,
    ) -> PyResult<crate::image::PyImage> {
        let levels = convert::integer::<u32>(2, 4294967295)(levels, "levels")?;
        let channels = convert::or_default(
            channels,
            "channels",
            || miwake::ops::Channels::Color,
            convert::channels,
        )?;
        let receiver = self.image();
        let result = run::compute(py, || {
            miwake::ops::tone::posterize(receiver, levels, channels)
        })?;
        Ok(crate::image::PyImage::new(result))
    }

    /// Apply a lookup table sampled evenly over 0 to 1 (at least 2 entries, linear
    /// interpolation in between).
    ///
    /// Inputs below 0 or above 1 take the end values. One table is shared by all
    /// chosen channels.
    ///
    /// Args:
    ///     table: Output values. Unit: normalized (0 to 1).
    ///     channels: Channels to change: "color" (the color channels; alpha is left as
    ///         is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
    ///         for both RGB and BGR), or a bit mask of channel indices in memory
    ///         order. Defaults to "color".
    ///
    /// Returns:
    ///     The new image.
    #[pyo3(signature = (table, *, channels = Kw::omitted()), text_signature = "($self, table, *, channels='color')")]
    fn lut<'py>(
        &self,
        py: Python<'py>,
        table: &Bound<'py, PyAny>,
        channels: Kw<'py>,
    ) -> PyResult<crate::image::PyImage> {
        let table = convert::f64_list(table, "table")?;
        let channels = convert::or_default(
            channels,
            "channels",
            || miwake::ops::Channels::Color,
            convert::channels,
        )?;
        let receiver = self.image();
        let result = run::compute(py, || miwake::ops::tone::lut(receiver, &table, channels))?;
        Ok(crate::image::PyImage::new(result))
    }

    /// Draw the outline of a rectangle, `thickness` pixels wide inside the rectangle
    /// (a thickness of half the width or height or more fills it).
    ///
    /// Parts outside the image are cut off; pixels are replaced, not blended.
    ///
    /// Args:
    ///     rect: Rectangle to draw. An empty one is an error. A Rect or an (x, y,
    ///         width, height) tuple.
    ///     color: Color, with the rules of `fill` of `pad`. Values are written as they
    ///         are, so give premultiplied values to a premultiplied image. Unit:
    ///         normalized (0 to 1).
    ///     thickness: Line width. Unit: pixels. Range: at least 1. Defaults to 1.
    ///
    /// Returns:
    ///     The new image.
    #[pyo3(signature = (rect, color, *, thickness = Kw::omitted()), text_signature = "($self, rect, color, *, thickness=1)")]
    fn draw_rect<'py>(
        &self,
        py: Python<'py>,
        rect: &Bound<'py, PyAny>,
        color: &Bound<'py, PyAny>,
        thickness: Kw<'py>,
    ) -> PyResult<crate::image::PyImage> {
        let rect = convert::rect(rect, "rect")?;
        let color = convert::f64_list(color, "color")?;
        let thickness = convert::or_default(
            thickness,
            "thickness",
            || 1,
            convert::integer::<u32>(1, 4294967295),
        )?;
        let receiver = self.image();
        let result = run::compute(py, || {
            miwake::ops::draw::draw_rect(receiver, rect, &color, thickness)
        })?;
        Ok(crate::image::PyImage::new(result))
    }

    /// Draw a circle with its outline inside the radius.
    ///
    /// Replace pixels at distances greater than radius minus thickness and at most
    /// radius from the center. A thickness of at least the radius fills the disk. Clip
    /// at the image edges without moving the center.
    ///
    /// Args:
    ///     center: Nonnegative pixel coordinates (x, y), such as a match's
    ///         center_pixel.
    ///     radius: Outer radius. Unit: pixels. Range: at least 1.
    ///     color: Color, with the rules of `fill` of `pad`. Values are written as they
    ///         are, so give premultiplied values to a premultiplied image. Unit:
    ///         normalized (0 to 1).
    ///     thickness: Line width. Unit: pixels. Range: at least 1. Defaults to 1.
    ///
    /// Returns:
    ///     The new image.
    #[pyo3(signature = (center, radius, color, *, thickness = Kw::omitted()), text_signature = "($self, center, radius, color, *, thickness=1)")]
    fn draw_circle<'py>(
        &self,
        py: Python<'py>,
        center: &Bound<'py, PyAny>,
        radius: &Bound<'py, PyAny>,
        color: &Bound<'py, PyAny>,
        thickness: Kw<'py>,
    ) -> PyResult<crate::image::PyImage> {
        let center = convert::pixel_point(center, "center")?;
        let radius = convert::integer::<u32>(1, 4294967295)(radius, "radius")?;
        let color = convert::f64_list(color, "color")?;
        let thickness = convert::or_default(
            thickness,
            "thickness",
            || 1,
            convert::integer::<u32>(1, 4294967295),
        )?;
        let receiver = self.image();
        let result = run::compute(py, || {
            miwake::ops::draw::draw_circle(receiver, center, radius, &color, thickness)
        })?;
        Ok(crate::image::PyImage::new(result))
    }

    /// Count a histogram per channel.
    ///
    /// 0 to 1 (normalized) is split into `bins` equal bins; with u8 and 256 bins, the
    /// value is the bin index. NaN is not counted.
    ///
    /// Args:
    ///     bins: Number of bins. Range: 1 to 1048576. Defaults to 256.
    ///
    /// Returns:
    ///     Counts per channel in memory order.
    #[pyo3(signature = (*, bins = Kw::omitted()), text_signature = "($self, *, bins=256)")]
    fn histogram<'py>(
        &self,
        py: Python<'py>,
        bins: Kw<'py>,
    ) -> PyResult<crate::types::PyHistogram> {
        let bins =
            convert::or_default(bins, "bins", || 256, convert::integer::<usize>(1, 1048576))?;
        let receiver = self.image();
        let result = run::compute(py, || miwake::ops::stats::histogram(receiver, bins))?;
        Ok(crate::types::PyHistogram::new(result))
    }

    /// Minimum, maximum, mean, standard deviation and median per channel.
    ///
    /// Integer images are normalized to 0 to 1; f32 images use the raw values and skip
    /// NaN.
    ///
    /// Returns:
    ///     Statistics per channel in memory order.
    #[pyo3(signature = (), text_signature = "($self)")]
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Vec<crate::types::PyChannelStats>> {
        let receiver = self.image();
        let result = run::compute(py, || miwake::ops::stats::stats(receiver))?;
        Ok(result
            .into_iter()
            .map(crate::types::PyChannelStats::new)
            .collect())
    }

    /// Find the best match of a template.
    ///
    /// Returns None when no position reaches the threshold; with no threshold (None),
    /// the best position is always returned.
    ///
    /// Args:
    ///     template: Template to look for. It must not be larger than the image (or
    ///         `roi`).
    ///     metric: Metric. One of "auto", "pixel", "pixel_rms", "zncc", "ncc", "ssd",
    ///         "ssd_normed", "ccorr", "ccoeff", "sad", "sad_normed" or "exact". OpenCV
    ///         names such as "TM_CCOEFF_NORMED" are accepted too. Defaults to "auto".
    ///     threshold: Score a match must reach (at least for higher-is-better metrics,
    ///         at most for lower-is-better ones). Omitted: the default of the metric:
    ///         0.8 for zncc, ncc and sad_normed, 0.95 for pixel and pixel_rms, 1 for
    ///         exact; auto uses the selected metric; the other metrics need a value.
    ///         None: no threshold: the best position is a match whatever its score.
    ///     tolerance: Allowed difference per sample for `exact`, as a fraction of the
    ///         maximum (255 for u8, 65535 for u16, 1 for f32): a sample matches when
    ///         difference / maximum ≤ tolerance (tolerance × maximum is not rounded).
    ///         Unit: normalized (0 to 1). Range: at least 0. Defaults to 0.0.
    ///     roi: Area to search. Results are in the coordinates of the whole image. A
    ///         Rect or an (x, y, width, height) tuple. Omitted or None: the whole
    ///         image.
    ///     mask: With "alpha", use positive template alpha (all pixels if absent).
    ///         With "off", use all pixels. A mask image must match the template size.
    ///         Use a pixel if any color or gray channel is positive. Ignore the mask's
    ///         alpha. NaN and negative f32 values do not count. Defaults to "alpha".
    ///     deadline: Time limit, counted from the call. When it passes, the search
    ///         stops at whatever stage it is in with a TimeLimit error and returns no
    ///         partial result. A cancel request comes first. A number of seconds or a
    ///         datetime.timedelta. Range: at least 0. Omitted or None: no time limit.
    ///
    /// Returns:
    ///     The best match, if any.
    #[pyo3(signature = (template, *, metric = Kw::omitted(), threshold = Kw::omitted(), tolerance = Kw::omitted(), roi = Kw::omitted(), mask = Kw::omitted(), deadline = Kw::omitted()), text_signature = "($self, template, *, metric='auto', threshold=..., tolerance=0.0, roi=None, mask='alpha', deadline=None)")]
    fn find<'py>(
        &self,
        py: Python<'py>,
        template: &Bound<'py, PyAny>,
        metric: Kw<'py>,
        threshold: Kw<'py>,
        tolerance: Kw<'py>,
        roi: Kw<'py>,
        mask: Kw<'py>,
        deadline: Kw<'py>,
    ) -> PyResult<Option<crate::types::PyMatch>> {
        let template = convert::image(template, "template")?;
        let metric = convert::or_default(
            metric,
            "metric",
            || miwake::matching::Metric::Auto,
            enums::metric,
        )?;
        let threshold = match convert::tri_state(threshold, "threshold", convert::f64)? {
            None => miwake::matching::Threshold::Default,
            Some(None) => miwake::matching::Threshold::Off,
            Some(Some(given)) => miwake::matching::Threshold::Value(given),
        };
        let tolerance = convert::or_default(tolerance, "tolerance", || 0.0, convert::f64)?;
        let roi = convert::optional(roi, "roi", convert::rect)?;
        let mask = convert::or_default(
            mask,
            "mask",
            || miwake::matching::MaskMode::Alpha,
            convert::mask,
        )?;
        let deadline = convert::optional(deadline, "deadline", convert::seconds)?;
        let mut options = build::find_options(metric, threshold, tolerance, roi, mask, deadline)
            .map_err(|e| errors::to_py(py, e))?;
        let receiver = self.image();
        let result = run::search(
            py,
            run::Call::start(),
            run::Search::Best,
            receiver,
            options.roi,
            [&template],
            |call| {
                call.limit(&mut options);
                miwake::matching::find(receiver, &template, &options)
            },
        )?;
        Ok(result.map(crate::types::PyMatch::single))
    }

    /// Find every match that reaches the threshold, remove overlaps with non-maximum
    /// suppression, and return them best first.
    ///
    /// Args:
    ///     template: Template to look for. It must not be larger than the image (or
    ///         `roi`).
    ///     metric: Metric. One of "auto", "pixel", "pixel_rms", "zncc", "ncc", "ssd",
    ///         "ssd_normed", "ccorr", "ccoeff", "sad", "sad_normed" or "exact". OpenCV
    ///         names such as "TM_CCOEFF_NORMED" are accepted too. Defaults to "auto".
    ///     threshold: Score a match must reach (at least for higher-is-better metrics,
    ///         at most for lower-is-better ones). Omitted: the default of the metric:
    ///         0.8 for zncc, ncc and sad_normed, 0.95 for pixel and pixel_rms, 1 for
    ///         exact; auto uses the selected metric; the other metrics need a value.
    ///         None: every position is a candidate regardless of score. Only overlap
    ///         suppression and `limit` restrict the results.
    ///     tolerance: Allowed difference per sample for `exact`, as a fraction of the
    ///         maximum (255 for u8, 65535 for u16, 1 for f32): a sample matches when
    ///         difference / maximum ≤ tolerance (tolerance × maximum is not rounded).
    ///         Unit: normalized (0 to 1). Range: at least 0. Defaults to 0.0.
    ///     roi: Area to search. Results are in the coordinates of the whole image. A
    ///         Rect or an (x, y, width, height) tuple. Omitted or None: the whole
    ///         image.
    ///     mask: With "alpha", use positive template alpha (all pixels if absent).
    ///         With "off", use all pixels. A mask image must match the template size.
    ///         Use a pixel if any color or gray channel is positive. Ignore the mask's
    ///         alpha. NaN and negative f32 values do not count. Defaults to "alpha".
    ///     max_overlap: Largest overlap kept by non-maximum suppression; 1 or more
    ///         keeps every match. Unit: IoU. Range: at least 0. Defaults to 0.3.
    ///     limit: Most matches to return, best first. Omitted or None: no limit.
    ///     deadline: Time limit, counted from the call. When it passes, the search
    ///         stops at whatever stage it is in with a TimeLimit error and returns no
    ///         partial result. A cancel request comes first. A number of seconds or a
    ///         datetime.timedelta. Range: at least 0. Omitted or None: no time limit.
    ///
    /// Returns:
    ///     Matches, best first.
    #[pyo3(signature = (template, *, metric = Kw::omitted(), threshold = Kw::omitted(), tolerance = Kw::omitted(), roi = Kw::omitted(), mask = Kw::omitted(), max_overlap = Kw::omitted(), limit = Kw::omitted(), deadline = Kw::omitted()), text_signature = "($self, template, *, metric='auto', threshold=..., tolerance=0.0, roi=None, mask='alpha', max_overlap=0.3, limit=None, deadline=None)")]
    fn find_all<'py>(
        &self,
        py: Python<'py>,
        template: &Bound<'py, PyAny>,
        metric: Kw<'py>,
        threshold: Kw<'py>,
        tolerance: Kw<'py>,
        roi: Kw<'py>,
        mask: Kw<'py>,
        max_overlap: Kw<'py>,
        limit: Kw<'py>,
        deadline: Kw<'py>,
    ) -> PyResult<Vec<crate::types::PyMatch>> {
        let template = convert::image(template, "template")?;
        let metric = convert::or_default(
            metric,
            "metric",
            || miwake::matching::Metric::Auto,
            enums::metric,
        )?;
        let threshold = match convert::tri_state(threshold, "threshold", convert::f64)? {
            None => miwake::matching::Threshold::Default,
            Some(None) => miwake::matching::Threshold::Off,
            Some(Some(given)) => miwake::matching::Threshold::Value(given),
        };
        let tolerance = convert::or_default(tolerance, "tolerance", || 0.0, convert::f64)?;
        let roi = convert::optional(roi, "roi", convert::rect)?;
        let mask = convert::or_default(
            mask,
            "mask",
            || miwake::matching::MaskMode::Alpha,
            convert::mask,
        )?;
        let max_overlap = convert::or_default(max_overlap, "max_overlap", || 0.3, convert::f64)?;
        let limit = convert::optional(limit, "limit", convert::usize)?;
        let deadline = convert::optional(deadline, "deadline", convert::seconds)?;
        let mut options = build::find_all_options(
            metric,
            threshold,
            tolerance,
            roi,
            mask,
            max_overlap,
            limit,
            deadline,
        )
        .map_err(|e| errors::to_py(py, e))?;
        let receiver = self.image();
        let result = run::search(
            py,
            run::Call::start(),
            run::Search::All,
            receiver,
            options.roi,
            [&template],
            |call| {
                call.limit(&mut options);
                miwake::matching::find_all(receiver, &template, &options)
            },
        )?;
        Ok(result
            .into_iter()
            .map(crate::types::PyMatch::single)
            .collect())
    }

    /// Score of every position as a (W - w + 1) × (H - h + 1) gray f32 image (of the
    /// `roi` when given).
    ///
    /// Args:
    ///     template: Template to look for. It must not be larger than the image (or
    ///         `roi`).
    ///     metric: Metric. One of "auto", "pixel", "pixel_rms", "zncc", "ncc", "ssd",
    ///         "ssd_normed", "ccorr", "ccoeff", "sad", "sad_normed" or "exact". OpenCV
    ///         names such as "TM_CCOEFF_NORMED" are accepted too. Defaults to "auto".
    ///     tolerance: Allowed difference per sample for `exact`, as a fraction of the
    ///         maximum (255 for u8, 65535 for u16, 1 for f32): a sample matches when
    ///         difference / maximum ≤ tolerance (tolerance × maximum is not rounded).
    ///         Unit: normalized (0 to 1). Range: at least 0. Defaults to 0.0.
    ///     roi: Area to search. Results are in the coordinates of the whole image. A
    ///         Rect or an (x, y, width, height) tuple. Omitted or None: the whole
    ///         image.
    ///     mask: With "alpha", use positive template alpha (all pixels if absent).
    ///         With "off", use all pixels. A mask image must match the template size.
    ///         Use a pixel if any color or gray channel is positive. Ignore the mask's
    ///         alpha. NaN and negative f32 values do not count. Defaults to "alpha".
    ///     deadline: Time limit, counted from the call. When it passes, the search
    ///         stops at whatever stage it is in with a TimeLimit error and returns no
    ///         partial result. A cancel request comes first. A number of seconds or a
    ///         datetime.timedelta. Range: at least 0. Omitted or None: no time limit.
    ///
    /// Returns:
    ///     The new image.
    #[pyo3(signature = (template, *, metric = Kw::omitted(), tolerance = Kw::omitted(), roi = Kw::omitted(), mask = Kw::omitted(), deadline = Kw::omitted()), text_signature = "($self, template, *, metric='auto', tolerance=0.0, roi=None, mask='alpha', deadline=None)")]
    fn score_map<'py>(
        &self,
        py: Python<'py>,
        template: &Bound<'py, PyAny>,
        metric: Kw<'py>,
        tolerance: Kw<'py>,
        roi: Kw<'py>,
        mask: Kw<'py>,
        deadline: Kw<'py>,
    ) -> PyResult<crate::image::PyImage> {
        let template = convert::image(template, "template")?;
        let metric = convert::or_default(
            metric,
            "metric",
            || miwake::matching::Metric::Auto,
            enums::metric,
        )?;
        let tolerance = convert::or_default(tolerance, "tolerance", || 0.0, convert::f64)?;
        let roi = convert::optional(roi, "roi", convert::rect)?;
        let mask = convert::or_default(
            mask,
            "mask",
            || miwake::matching::MaskMode::Alpha,
            convert::mask,
        )?;
        let deadline = convert::optional(deadline, "deadline", convert::seconds)?;
        let mut options = build::score_map_options(metric, tolerance, roi, mask, deadline)
            .map_err(|e| errors::to_py(py, e))?;
        let receiver = self.image();
        let result = run::cancellable(py, run::Call::start(), |call| {
            call.limit(&mut options);
            miwake::matching::score_map(receiver, &template, &options)
        })?;
        Ok(crate::image::PyImage::new(result))
    }
}

#[pymethods]
impl crate::pipeline::PyPipeline {
    /// Crop a rectangle.
    ///
    /// The result is a view that shares the source buffer; no pixels are copied. An
    /// empty rectangle or one that reaches outside the image is an error.
    ///
    /// Args:
    ///     x: Left edge. Unit: pixels.
    ///     y: Top edge. Unit: pixels.
    ///     width: Width. Unit: pixels.
    ///     height: Height. Unit: pixels.
    ///
    /// Returns:
    ///     A new Pipeline with the operation appended.
    #[pyo3(signature = (x, y, width, height), text_signature = "($self, x, y, width, height)")]
    fn crop<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        y: &Bound<'py, PyAny>,
        width: &Bound<'py, PyAny>,
        height: &Bound<'py, PyAny>,
    ) -> PyResult<crate::pipeline::PyPipeline> {
        let x = convert::u32(x, "x")?;
        let y = convert::u32(y, "y")?;
        let width = convert::u32(width, "width")?;
        let height = convert::u32(height, "height")?;
        let rect = build::crop_rect(x, y, width, height).map_err(|e| errors::to_py(py, e))?;
        Ok(self.then(miwake::Op::Crop { rect }))
    }

    /// Add borders.
    ///
    /// `mode` chooses how to fill them: a constant color, the edge pixels, or a
    /// reflection. Without any border the input is returned as is.
    ///
    /// Args:
    ///     left: Pixels to add on the left. Defaults to 0.
    ///     top: Pixels to add at the top. Defaults to 0.
    ///     right: Pixels to add on the right. Defaults to 0.
    ///     bottom: Pixels to add at the bottom. Defaults to 0.
    ///     mode: How to fill the border. One of "constant", "edge" or "reflect".
    ///         Defaults to "constant".
    ///     fill: Border color for `constant`; the default is opaque black. One value
    ///         sets every color channel and makes alpha opaque; otherwise give one
    ///         value per channel in memory order (B, G, R for BGR). Ignored by the
    ///         other modes. Unit: normalized (0 to 1). Defaults to [0.0].
    ///
    /// Returns:
    ///     A new Pipeline with the operation appended.
    #[pyo3(signature = (*, left = Kw::omitted(), top = Kw::omitted(), right = Kw::omitted(), bottom = Kw::omitted(), mode = Kw::omitted(), fill = Kw::omitted()), text_signature = "($self, *, left=0, top=0, right=0, bottom=0, mode='constant', fill=[0.0])")]
    fn pad<'py>(
        &self,
        left: Kw<'py>,
        top: Kw<'py>,
        right: Kw<'py>,
        bottom: Kw<'py>,
        mode: Kw<'py>,
        fill: Kw<'py>,
    ) -> PyResult<crate::pipeline::PyPipeline> {
        let left = convert::or_default(left, "left", || 0, convert::u32)?;
        let top = convert::or_default(top, "top", || 0, convert::u32)?;
        let right = convert::or_default(right, "right", || 0, convert::u32)?;
        let bottom = convert::or_default(bottom, "bottom", || 0, convert::u32)?;
        let mode = convert::or_default(
            mode,
            "mode",
            || miwake::ops::geometry::PadMode::Constant,
            enums::pad_mode,
        )?;
        let fill = convert::or_default(fill, "fill", || vec![0.0], convert::f64_list)?;
        Ok(self.then(miwake::Op::Pad {
            left,
            top,
            right,
            bottom,
            mode,
            fill,
        }))
    }

    /// Flip upside down.
    ///
    /// Returns:
    ///     A new Pipeline with the operation appended.
    #[pyo3(signature = (), text_signature = "($self)")]
    fn flip_vertical(&self) -> PyResult<crate::pipeline::PyPipeline> {
        Ok(self.then(miwake::Op::FlipVertical))
    }

    /// Flip left to right.
    ///
    /// Returns:
    ///     A new Pipeline with the operation appended.
    #[pyo3(signature = (), text_signature = "($self)")]
    fn flip_horizontal(&self) -> PyResult<crate::pipeline::PyPipeline> {
        Ok(self.then(miwake::Op::FlipHorizontal))
    }

    /// Rotate by a multiple of 90 degrees.
    ///
    /// Positive turns are clockwise, negative ones counterclockwise; only the
    /// remainder of 4 matters.
    ///
    /// Args:
    ///     turns: Number of quarter turns clockwise. Defaults to 1.
    ///
    /// Returns:
    ///     A new Pipeline with the operation appended.
    #[pyo3(signature = (*, turns = Kw::omitted()), text_signature = "($self, *, turns=1)")]
    fn rotate90<'py>(&self, turns: Kw<'py>) -> PyResult<crate::pipeline::PyPipeline> {
        let turns = convert::or_default(turns, "turns", || 1, convert::i32)?;
        Ok(self.then(miwake::Op::Rotate90 { turns }))
    }

    /// Scale up or down.
    ///
    /// With only `width` or only `height`, the other side keeps the aspect ratio; with
    /// both, `fit` decides. At least one of them is required, and 0 is an error.
    /// Images with straight alpha are resampled with color weighted by alpha.
    ///
    /// Args:
    ///     width: Output width. Unit: pixels. Range: at least 1. Omitted or None:
    ///         decided from `height`, keeping the aspect ratio.
    ///     height: Output height. Unit: pixels. Range: at least 1. Omitted or None:
    ///         decided from `width`, keeping the aspect ratio.
    ///     fit: How to fit when both width and height are given. One of "stretch",
    ///         "contain" or "cover". Defaults to "stretch".
    ///     filter: Resampling filter. One of "nearest", "box", "bilinear", "bicubic",
    ///         "mitchell" or "lanczos3". Defaults to "lanczos3".
    ///     linear: Convert sRGB values to linear light before resampling and back
    ///         afterwards. Defaults to False.
    ///
    /// Returns:
    ///     A new Pipeline with the operation appended.
    #[pyo3(signature = (*, width = Kw::omitted(), height = Kw::omitted(), fit = Kw::omitted(), filter = Kw::omitted(), linear = Kw::omitted()), text_signature = "($self, *, width=None, height=None, fit='stretch', filter='lanczos3', linear=False)")]
    fn resize<'py>(
        &self,
        py: Python<'py>,
        width: Kw<'py>,
        height: Kw<'py>,
        fit: Kw<'py>,
        filter: Kw<'py>,
        linear: Kw<'py>,
    ) -> PyResult<crate::pipeline::PyPipeline> {
        let width = convert::optional(width, "width", convert::integer::<u32>(1, 4294967295))?;
        let height = convert::optional(height, "height", convert::integer::<u32>(1, 4294967295))?;
        let fit =
            convert::or_default(fit, "fit", || miwake::ops::resize::Fit::Stretch, enums::fit)?;
        let filter = convert::or_default(
            filter,
            "filter",
            || miwake::ops::resize::Filter::Lanczos3,
            enums::filter,
        )?;
        let linear = convert::or_default(linear, "linear", || false, convert::boolean)?;
        let options = build::resize_options(width, height, fit, filter, linear)
            .map_err(|e| errors::to_py(py, e))?;
        Ok(self.then(miwake::Op::Resize { options }))
    }

    /// Convert to gray.
    ///
    /// Alpha is kept (the result is GrayA); a gray input is returned as is.
    ///
    /// Args:
    ///     weights: Weights of R, G and B. One of "bt601", "bt709" or "average".
    ///         Defaults to "bt601".
    ///
    /// Returns:
    ///     A new Pipeline with the operation appended.
    #[pyo3(signature = (*, weights = Kw::omitted()), text_signature = "($self, *, weights='bt601')")]
    fn gray<'py>(&self, weights: Kw<'py>) -> PyResult<crate::pipeline::PyPipeline> {
        let weights = convert::or_default(
            weights,
            "weights",
            || miwake::ops::color::GrayWeights::Bt601,
            enums::gray_weights,
        )?;
        Ok(self.then(miwake::Op::Gray { weights }))
    }

    /// Convert the channel layout: swap RGB and BGR, add alpha (opaque) or drop it,
    /// and convert between gray (BT.601) and color.
    ///
    /// The same layout is returned as is.
    ///
    /// Args:
    ///     layout: Target layout. One of "gray", "graya", "rgb", "rgba", "bgr" or
    ///         "bgra".
    ///
    /// Returns:
    ///     A new Pipeline with the operation appended.
    #[pyo3(signature = (layout), text_signature = "($self, layout)")]
    fn to<'py>(&self, layout: &Bound<'py, PyAny>) -> PyResult<crate::pipeline::PyPipeline> {
        let layout = enums::layout(layout, "layout")?;
        Ok(self.then(miwake::Op::To { layout }))
    }

    /// Multiply color by alpha (premultiplied alpha).
    ///
    /// Images without alpha and images that are already premultiplied are returned as
    /// is.
    ///
    /// Returns:
    ///     A new Pipeline with the operation appended.
    #[pyo3(signature = (), text_signature = "($self)")]
    fn premultiply(&self) -> PyResult<crate::pipeline::PyPipeline> {
        Ok(self.then(miwake::Op::Premultiply))
    }

    /// Divide premultiplied color by alpha (straight alpha); color becomes 0 where
    /// alpha is 0.
    ///
    /// Images without alpha and images that are not premultiplied are returned as is.
    ///
    /// Returns:
    ///     A new Pipeline with the operation appended.
    #[pyo3(signature = (), text_signature = "($self)")]
    fn unpremultiply(&self) -> PyResult<crate::pipeline::PyPipeline> {
        Ok(self.then(miwake::Op::Unpremultiply))
    }

    /// Convert the sample type.
    ///
    /// u8 to u16 is v × 257, u16 to u8 is round(v / 257), integers to f32 divide by
    /// the maximum, and f32 to integers clamp to 0–1 and round half up.
    ///
    /// Args:
    ///     type: Target sample type. One of "u8", "u16" or "f32".
    ///
    /// Returns:
    ///     A new Pipeline with the operation appended.
    #[pyo3(signature = (r#type), text_signature = "($self, type)")]
    fn depth<'py>(&self, r#type: &Bound<'py, PyAny>) -> PyResult<crate::pipeline::PyPipeline> {
        let r#type = enums::sample_type(r#type, "type")?;
        Ok(self.then(miwake::Op::Depth { sample: r#type }))
    }

    /// Extract one channel as a gray image.
    ///
    /// The index is in memory order (0 is blue for BGR).
    ///
    /// Args:
    ///     i: Channel index in memory order.
    ///
    /// Returns:
    ///     A new Pipeline with the operation appended.
    #[pyo3(signature = (i), text_signature = "($self, i)")]
    fn channel<'py>(&self, i: &Bound<'py, PyAny>) -> PyResult<crate::pipeline::PyPipeline> {
        let i = convert::usize(i, "i")?;
        Ok(self.then(miwake::Op::Channel { index: i }))
    }

    /// Levels (ImageMagick's -level with an output range).
    ///
    /// With t = clamp((v - black) / (white - black), 0, 1) and s = t^(1/gamma), the
    /// result is out_black × (1 - s) + out_white × s. `white` must be greater than
    /// `black` and `gamma` must be positive.
    ///
    /// Args:
    ///     black: Input black point; values at or below it become `out_black`. Unit:
    ///         normalized (0 to 1). Defaults to 0.0.
    ///     white: Input white point; values at or above it become `out_white`. Unit:
    ///         normalized (0 to 1). Defaults to 1.0.
    ///     gamma: Gamma; above 1 brightens the midtones. Range: greater than 0.
    ///         Defaults to 1.0.
    ///     out_black: Output black point. Unit: normalized (0 to 1). Defaults to 0.0.
    ///     out_white: Output white point. It may be below `out_black` (the result is
    ///         inverted). Unit: normalized (0 to 1). Defaults to 1.0.
    ///     channels: Channels to change: "color" (the color channels; alpha is left as
    ///         is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
    ///         for both RGB and BGR), or a bit mask of channel indices in memory
    ///         order. Defaults to "color".
    ///
    /// Returns:
    ///     A new Pipeline with the operation appended.
    #[pyo3(signature = (*, black = Kw::omitted(), white = Kw::omitted(), gamma = Kw::omitted(), out_black = Kw::omitted(), out_white = Kw::omitted(), channels = Kw::omitted()), text_signature = "($self, *, black=0.0, white=1.0, gamma=1.0, out_black=0.0, out_white=1.0, channels='color')")]
    fn levels<'py>(
        &self,
        py: Python<'py>,
        black: Kw<'py>,
        white: Kw<'py>,
        gamma: Kw<'py>,
        out_black: Kw<'py>,
        out_white: Kw<'py>,
        channels: Kw<'py>,
    ) -> PyResult<crate::pipeline::PyPipeline> {
        let black = convert::or_default(black, "black", || 0.0, convert::f64)?;
        let white = convert::or_default(white, "white", || 1.0, convert::f64)?;
        let gamma = convert::or_default(gamma, "gamma", || 1.0, convert::f64)?;
        let out_black = convert::or_default(out_black, "out_black", || 0.0, convert::f64)?;
        let out_white = convert::or_default(out_white, "out_white", || 1.0, convert::f64)?;
        let channels = convert::or_default(
            channels,
            "channels",
            || miwake::ops::Channels::Color,
            convert::channels,
        )?;
        let levels = build::levels_levels(black, white, gamma, out_black, out_white)
            .map_err(|e| errors::to_py(py, e))?;
        Ok(self.then(miwake::Op::Levels { levels, channels }))
    }

    /// Gamma correction, v' = v^(1/g).
    ///
    /// Setting `g` above 1 brightens the midtones. For f32 images, this formula also
    /// applies to inputs above 1 without clamping. Negative inputs keep their sign
    /// with v' = -(-v)^(1/g).
    ///
    /// Args:
    ///     g: Gamma. Range: greater than 0.
    ///     channels: Channels to change: "color" (the color channels; alpha is left as
    ///         is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
    ///         for both RGB and BGR), or a bit mask of channel indices in memory
    ///         order. Defaults to "color".
    ///
    /// Returns:
    ///     A new Pipeline with the operation appended.
    #[pyo3(signature = (g, *, channels = Kw::omitted()), text_signature = "($self, g, *, channels='color')")]
    fn gamma<'py>(
        &self,
        g: &Bound<'py, PyAny>,
        channels: Kw<'py>,
    ) -> PyResult<crate::pipeline::PyPipeline> {
        let g = convert::f64(g, "g")?;
        let channels = convert::or_default(
            channels,
            "channels",
            || miwake::ops::Channels::Color,
            convert::channels,
        )?;
        Ok(self.then(miwake::Op::Gamma { g, channels }))
    }

    /// Brightness and contrast with the formula of ImageMagick 7.1.2-36's
    /// -brightness-contrast (BrightnessContrastImage; the arguments are its
    /// percentages divided by 100).
    ///
    /// The slope is 1 + contrast for a negative contrast and 1 / (1 - contrast)
    /// otherwise (1e14 at 1), and v' = slope × (v - 0.5 + brightness) + 0.5, so the
    /// slope also scales the brightness. With contrast 0, brightness is simply added.
    /// Integer images are rounded to the nearest value (halves up) and clamped to
    /// their range; f32 images are not clamped.
    ///
    /// Args:
    ///     brightness: Brightness. Range: -1 to 1. Defaults to 0.0.
    ///     contrast: Contrast. Range: -1 to 1. Defaults to 0.0.
    ///     channels: Channels to change: "color" (the color channels; alpha is left as
    ///         is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
    ///         for both RGB and BGR), or a bit mask of channel indices in memory
    ///         order. Defaults to "color".
    ///
    /// Returns:
    ///     A new Pipeline with the operation appended.
    #[pyo3(signature = (*, brightness = Kw::omitted(), contrast = Kw::omitted(), channels = Kw::omitted()), text_signature = "($self, *, brightness=0.0, contrast=0.0, channels='color')")]
    fn brightness_contrast<'py>(
        &self,
        brightness: Kw<'py>,
        contrast: Kw<'py>,
        channels: Kw<'py>,
    ) -> PyResult<crate::pipeline::PyPipeline> {
        let brightness = convert::or_default(brightness, "brightness", || 0.0, convert::f64)?;
        let contrast = convert::or_default(contrast, "contrast", || 0.0, convert::f64)?;
        let channels = convert::or_default(
            channels,
            "channels",
            || miwake::ops::Channels::Color,
            convert::channels,
        )?;
        Ok(self.then(miwake::Op::BrightnessContrast {
            brightness,
            contrast,
            channels,
        }))
    }

    /// Tone curve through the given points (monotone cubic interpolation,
    /// Fritsch-Carlson).
    ///
    /// Points are sorted by x; at least 2 are needed and x must not repeat. Left of
    /// the first point and right of the last, the curve stays flat.
    ///
    /// Args:
    ///     points: Control points (x, y). Unit: normalized (0 to 1).
    ///     channels: Channels to change: "color" (the color channels; alpha is left as
    ///         is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
    ///         for both RGB and BGR), or a bit mask of channel indices in memory
    ///         order. Defaults to "color".
    ///
    /// Returns:
    ///     A new Pipeline with the operation appended.
    #[pyo3(signature = (points, *, channels = Kw::omitted()), text_signature = "($self, points, *, channels='color')")]
    fn curves<'py>(
        &self,
        points: &Bound<'py, PyAny>,
        channels: Kw<'py>,
    ) -> PyResult<crate::pipeline::PyPipeline> {
        let points = convert::points(points, "points")?;
        let channels = convert::or_default(
            channels,
            "channels",
            || miwake::ops::Channels::Color,
            convert::channels,
        )?;
        Ok(self.then(miwake::Op::Curves { points, channels }))
    }

    /// Stretch the minimum and maximum of the chosen channels (taken together) to 0
    /// and 1, keeping the balance between channels.
    ///
    /// A uniform image is returned as is.
    ///
    /// Args:
    ///     channels: Channels to change: "color" (the color channels; alpha is left as
    ///         is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
    ///         for both RGB and BGR), or a bit mask of channel indices in memory
    ///         order. Defaults to "color".
    ///
    /// Returns:
    ///     A new Pipeline with the operation appended.
    #[pyo3(signature = (*, channels = Kw::omitted()), text_signature = "($self, *, channels='color')")]
    fn auto_level<'py>(&self, channels: Kw<'py>) -> PyResult<crate::pipeline::PyPipeline> {
        let channels = convert::or_default(
            channels,
            "channels",
            || miwake::ops::Channels::Color,
            convert::channels,
        )?;
        Ok(self.then(miwake::Op::AutoLevel { channels }))
    }

    /// Stretch contrast like ImageMagick's -contrast-stretch: the given fractions of
    /// the darkest and the brightest pixels are saturated, and the rest is stretched
    /// to 0 to 1.
    ///
    /// `black` + `white` must be below 1.
    ///
    /// Args:
    ///     black: Fraction of pixels saturated to black. Range: at least 0. Defaults
    ///         to 0.0.
    ///     white: Fraction of pixels saturated to white. Range: at least 0. Defaults
    ///         to 0.0.
    ///     channels: Channels to change: "color" (the color channels; alpha is left as
    ///         is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
    ///         for both RGB and BGR), or a bit mask of channel indices in memory
    ///         order. Defaults to "color".
    ///
    /// Returns:
    ///     A new Pipeline with the operation appended.
    #[pyo3(signature = (*, black = Kw::omitted(), white = Kw::omitted(), channels = Kw::omitted()), text_signature = "($self, *, black=0.0, white=0.0, channels='color')")]
    fn contrast_stretch<'py>(
        &self,
        black: Kw<'py>,
        white: Kw<'py>,
        channels: Kw<'py>,
    ) -> PyResult<crate::pipeline::PyPipeline> {
        let black = convert::or_default(black, "black", || 0.0, convert::f64)?;
        let white = convert::or_default(white, "white", || 0.0, convert::f64)?;
        let channels = convert::or_default(
            channels,
            "channels",
            || miwake::ops::Channels::Color,
            convert::channels,
        )?;
        Ok(self.then(miwake::Op::ContrastStretch {
            black,
            white,
            channels,
        }))
    }

    /// `contrast_stretch` with black = 0.02 and white = 0.01, as ImageMagick's
    /// -normalize.
    ///
    /// These fractions are part of pipeline version 1.
    ///
    /// Args:
    ///     channels: Channels to change: "color" (the color channels; alpha is left as
    ///         is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
    ///         for both RGB and BGR), or a bit mask of channel indices in memory
    ///         order. Defaults to "color".
    ///
    /// Returns:
    ///     A new Pipeline with the operation appended.
    #[pyo3(signature = (*, channels = Kw::omitted()), text_signature = "($self, *, channels='color')")]
    fn normalize<'py>(&self, channels: Kw<'py>) -> PyResult<crate::pipeline::PyPipeline> {
        let channels = convert::or_default(
            channels,
            "channels",
            || miwake::ops::Channels::Color,
            convert::channels,
        )?;
        Ok(self.then(miwake::Op::Normalize { channels }))
    }

    /// Invert, v' = 1 - v (maximum - v for integer samples).
    ///
    /// Args:
    ///     channels: Channels to change: "color" (the color channels; alpha is left as
    ///         is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
    ///         for both RGB and BGR), or a bit mask of channel indices in memory
    ///         order. Defaults to "color".
    ///
    /// Returns:
    ///     A new Pipeline with the operation appended.
    #[pyo3(signature = (*, channels = Kw::omitted()), text_signature = "($self, *, channels='color')")]
    fn invert<'py>(&self, channels: Kw<'py>) -> PyResult<crate::pipeline::PyPipeline> {
        let channels = convert::or_default(
            channels,
            "channels",
            || miwake::ops::Channels::Color,
            convert::channels,
        )?;
        Ok(self.then(miwake::Op::Invert { channels }))
    }

    /// Binarize: values above `value` become the maximum (1 for f32), the others 0.
    ///
    /// Args:
    ///     value: Threshold. Unit: normalized (0 to 1).
    ///     channels: Channels to change: "color" (the color channels; alpha is left as
    ///         is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
    ///         for both RGB and BGR), or a bit mask of channel indices in memory
    ///         order. Defaults to "color".
    ///
    /// Returns:
    ///     A new Pipeline with the operation appended.
    #[pyo3(signature = (value, *, channels = Kw::omitted()), text_signature = "($self, value, *, channels='color')")]
    fn threshold<'py>(
        &self,
        value: &Bound<'py, PyAny>,
        channels: Kw<'py>,
    ) -> PyResult<crate::pipeline::PyPipeline> {
        let value = convert::f64(value, "value")?;
        let channels = convert::or_default(
            channels,
            "channels",
            || miwake::ops::Channels::Color,
            convert::channels,
        )?;
        Ok(self.then(miwake::Op::Threshold { value, channels }))
    }

    /// Reduce each channel to `levels` steps.
    ///
    /// With L = `levels`, the result is round(v × (L - 1)) / (L - 1). For f32 images,
    /// clamp v to the range 0 to 1 first.
    ///
    /// Args:
    ///     levels: Number of steps. Range: at least 2.
    ///     channels: Channels to change: "color" (the color channels; alpha is left as
    ///         is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
    ///         for both RGB and BGR), or a bit mask of channel indices in memory
    ///         order. Defaults to "color".
    ///
    /// Returns:
    ///     A new Pipeline with the operation appended.
    #[pyo3(signature = (levels, *, channels = Kw::omitted()), text_signature = "($self, levels, *, channels='color')")]
    fn posterize<'py>(
        &self,
        levels: &Bound<'py, PyAny>,
        channels: Kw<'py>,
    ) -> PyResult<crate::pipeline::PyPipeline> {
        let levels = convert::integer::<u32>(2, 4294967295)(levels, "levels")?;
        let channels = convert::or_default(
            channels,
            "channels",
            || miwake::ops::Channels::Color,
            convert::channels,
        )?;
        Ok(self.then(miwake::Op::Posterize { levels, channels }))
    }

    /// Apply a lookup table sampled evenly over 0 to 1 (at least 2 entries, linear
    /// interpolation in between).
    ///
    /// Inputs below 0 or above 1 take the end values. One table is shared by all
    /// chosen channels.
    ///
    /// Args:
    ///     table: Output values. Unit: normalized (0 to 1).
    ///     channels: Channels to change: "color" (the color channels; alpha is left as
    ///         is), "all", "alpha", "gray", letters from r, g, b, a and y ("r" is red
    ///         for both RGB and BGR), or a bit mask of channel indices in memory
    ///         order. Defaults to "color".
    ///
    /// Returns:
    ///     A new Pipeline with the operation appended.
    #[pyo3(signature = (table, *, channels = Kw::omitted()), text_signature = "($self, table, *, channels='color')")]
    fn lut<'py>(
        &self,
        table: &Bound<'py, PyAny>,
        channels: Kw<'py>,
    ) -> PyResult<crate::pipeline::PyPipeline> {
        let table = convert::f64_list(table, "table")?;
        let channels = convert::or_default(
            channels,
            "channels",
            || miwake::ops::Channels::Color,
            convert::channels,
        )?;
        Ok(self.then(miwake::Op::Lut { table, channels }))
    }

    /// Draw the outline of a rectangle, `thickness` pixels wide inside the rectangle
    /// (a thickness of half the width or height or more fills it).
    ///
    /// Parts outside the image are cut off; pixels are replaced, not blended.
    ///
    /// Args:
    ///     rect: Rectangle to draw. An empty one is an error. A Rect or an (x, y,
    ///         width, height) tuple.
    ///     color: Color, with the rules of `fill` of `pad`. Values are written as they
    ///         are, so give premultiplied values to a premultiplied image. Unit:
    ///         normalized (0 to 1).
    ///     thickness: Line width. Unit: pixels. Range: at least 1. Defaults to 1.
    ///
    /// Returns:
    ///     A new Pipeline with the operation appended.
    #[pyo3(signature = (rect, color, *, thickness = Kw::omitted()), text_signature = "($self, rect, color, *, thickness=1)")]
    fn draw_rect<'py>(
        &self,
        rect: &Bound<'py, PyAny>,
        color: &Bound<'py, PyAny>,
        thickness: Kw<'py>,
    ) -> PyResult<crate::pipeline::PyPipeline> {
        let rect = convert::rect(rect, "rect")?;
        let color = convert::f64_list(color, "color")?;
        let thickness = convert::or_default(
            thickness,
            "thickness",
            || 1,
            convert::integer::<u32>(1, 4294967295),
        )?;
        Ok(self.then(miwake::Op::DrawRect {
            rect,
            color,
            thickness,
        }))
    }

    /// Draw a circle with its outline inside the radius.
    ///
    /// Replace pixels at distances greater than radius minus thickness and at most
    /// radius from the center. A thickness of at least the radius fills the disk. Clip
    /// at the image edges without moving the center.
    ///
    /// Args:
    ///     center: Nonnegative pixel coordinates (x, y), such as a match's
    ///         center_pixel.
    ///     radius: Outer radius. Unit: pixels. Range: at least 1.
    ///     color: Color, with the rules of `fill` of `pad`. Values are written as they
    ///         are, so give premultiplied values to a premultiplied image. Unit:
    ///         normalized (0 to 1).
    ///     thickness: Line width. Unit: pixels. Range: at least 1. Defaults to 1.
    ///
    /// Returns:
    ///     A new Pipeline with the operation appended.
    #[pyo3(signature = (center, radius, color, *, thickness = Kw::omitted()), text_signature = "($self, center, radius, color, *, thickness=1)")]
    fn draw_circle<'py>(
        &self,
        center: &Bound<'py, PyAny>,
        radius: &Bound<'py, PyAny>,
        color: &Bound<'py, PyAny>,
        thickness: Kw<'py>,
    ) -> PyResult<crate::pipeline::PyPipeline> {
        let center = convert::pixel_point(center, "center")?;
        let radius = convert::integer::<u32>(1, 4294967295)(radius, "radius")?;
        let color = convert::f64_list(color, "color")?;
        let thickness = convert::or_default(
            thickness,
            "thickness",
            || 1,
            convert::integer::<u32>(1, 4294967295),
        )?;
        Ok(self.then(miwake::Op::DrawCircle {
            center,
            radius,
            color,
            thickness,
        }))
    }
}

#[pymethods]
impl crate::matching::PyTemplate {
    #[new]
    #[pyo3(signature = (image, *, name = None, mask = Kw::omitted()), text_signature = "(image, *, name=None, mask='alpha')")]
    fn py_new<'py>(
        image: &Bound<'py, PyAny>,
        name: Option<&Bound<'py, PyAny>>,
        mask: Kw<'py>,
    ) -> PyResult<Self> {
        let mask = convert::or_default(
            mask,
            "mask",
            || miwake::matching::MaskMode::Alpha,
            convert::mask,
        )?;
        Self::create(image, name, mask)
    }
}

#[pymethods]
impl crate::matching::PyMatcher {
    #[new]
    #[pyo3(signature = (templates, *, metric = Kw::omitted(), tolerance = Kw::omitted()), text_signature = "(templates, *, metric='auto', tolerance=0.0)")]
    fn py_new<'py>(
        templates: &Bound<'py, PyAny>,
        metric: Kw<'py>,
        tolerance: Kw<'py>,
    ) -> PyResult<Self> {
        let metric = convert::or_default(
            metric,
            "metric",
            || miwake::matching::Metric::Auto,
            enums::metric,
        )?;
        let tolerance = convert::or_default(tolerance, "tolerance", || 0.0, convert::f64)?;
        Self::create(templates, metric, tolerance)
    }

    /// Find the best match among the templates.
    ///
    /// Among equal scores, the smaller mean squared difference wins for the pixel and
    /// pixel_rms metrics, then the topmost position, then the leftmost, then the lower
    /// template index. Matches of other metrics count as a mean squared difference of
    /// 0: when metric="auto" picks pixel for one template and zncc for another, a zncc
    /// match comes before a pixel match of the same score unless that match is exact.
    /// Returns None when no position reaches the threshold; with threshold=None, the
    /// best position is always returned.
    ///
    /// Args:
    ///     image: Image to search: a miwake.Image, or a buffer such as a numpy array
    ///         of shape (H, W) or (H, W, C) with uint8, uint16 or float32 elements.
    ///         Mutable buffers are copied before the search.
    ///     threshold: Score a match must reach (at least for higher-is-better metrics,
    ///         at most for lower-is-better ones). Omitted: the default of the metric:
    ///         0.8 for zncc, ncc and sad_normed, 0.95 for pixel and pixel_rms, 1 for
    ///         exact; auto uses the selected metric; the other metrics need a value.
    ///         None: no threshold: the best position is a match whatever its score.
    ///     roi: Area to search. Results are in the coordinates of the whole image. A
    ///         Rect or an (x, y, width, height) tuple. Omitted or None: the whole
    ///         image.
    ///     deadline: Time limit, counted from the call. When it passes, the search
    ///         stops at whatever stage it is in with a TimeLimit error and returns no
    ///         partial result. A cancel request comes first. A number of seconds or a
    ///         datetime.timedelta. Range: at least 0. Omitted or None: no time limit.
    ///     layout: Channel layout of a buffer image. Omitted or None: gray, graya, rgb
    ///         or rgba by the number of channels; give "bgr" or "bgra" for OpenCV
    ///         arrays. A miwake.Image keeps its own layout.
    ///
    /// Returns:
    ///     The best match, if any.
    #[pyo3(signature = (image, *, threshold = Kw::omitted(), roi = Kw::omitted(), deadline = Kw::omitted(), layout = None), text_signature = "($self, image, *, threshold=..., roi=None, deadline=None, layout=None)")]
    fn find<'py>(
        &self,
        py: Python<'py>,
        image: &Bound<'py, PyAny>,
        threshold: Kw<'py>,
        roi: Kw<'py>,
        deadline: Kw<'py>,
        layout: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Option<crate::types::PyMatch>> {
        let metric = self.metric();
        let threshold = match convert::tri_state(threshold, "threshold", convert::f64)? {
            None => miwake::matching::Threshold::Default,
            Some(None) => miwake::matching::Threshold::Off,
            Some(Some(given)) => miwake::matching::Threshold::Value(given),
        };
        let tolerance = self.tolerance();
        let roi = convert::optional(roi, "roi", convert::rect)?;
        let mask = miwake::matching::MaskMode::Alpha;
        let deadline = convert::optional(deadline, "deadline", convert::seconds)?;
        let options = build::find_options(metric, threshold, tolerance, roi, mask, deadline)
            .map_err(|e| errors::to_py(py, e))?;
        self.search_best(py, image, layout, options)
    }

    /// Find every match of every template that reaches the threshold, remove overlaps
    /// across the templates with non-maximum suppression, and return them best first.
    ///
    /// Args:
    ///     image: Image to search: a miwake.Image, or a buffer such as a numpy array
    ///         of shape (H, W) or (H, W, C) with uint8, uint16 or float32 elements.
    ///         Mutable buffers are copied before the search.
    ///     threshold: Score a match must reach (at least for higher-is-better metrics,
    ///         at most for lower-is-better ones). Omitted: the default of the metric:
    ///         0.8 for zncc, ncc and sad_normed, 0.95 for pixel and pixel_rms, 1 for
    ///         exact; auto uses the selected metric; the other metrics need a value.
    ///         None: every position is a candidate regardless of score. Only overlap
    ///         suppression and `limit` restrict the results.
    ///     roi: Area to search. Results are in the coordinates of the whole image. A
    ///         Rect or an (x, y, width, height) tuple. Omitted or None: the whole
    ///         image.
    ///     max_overlap: Largest overlap kept by non-maximum suppression; 1 or more
    ///         keeps every match. Unit: IoU. Range: at least 0. Defaults to 0.3.
    ///     limit: Most matches to return, best first. Omitted or None: no limit.
    ///     deadline: Time limit, counted from the call. When it passes, the search
    ///         stops at whatever stage it is in with a TimeLimit error and returns no
    ///         partial result. A cancel request comes first. A number of seconds or a
    ///         datetime.timedelta. Range: at least 0. Omitted or None: no time limit.
    ///     layout: Channel layout of a buffer image. Omitted or None: gray, graya, rgb
    ///         or rgba by the number of channels; give "bgr" or "bgra" for OpenCV
    ///         arrays. A miwake.Image keeps its own layout.
    ///
    /// Returns:
    ///     Matches, best first.
    #[pyo3(signature = (image, *, threshold = Kw::omitted(), roi = Kw::omitted(), max_overlap = Kw::omitted(), limit = Kw::omitted(), deadline = Kw::omitted(), layout = None), text_signature = "($self, image, *, threshold=..., roi=None, max_overlap=0.3, limit=None, deadline=None, layout=None)")]
    fn find_all<'py>(
        &self,
        py: Python<'py>,
        image: &Bound<'py, PyAny>,
        threshold: Kw<'py>,
        roi: Kw<'py>,
        max_overlap: Kw<'py>,
        limit: Kw<'py>,
        deadline: Kw<'py>,
        layout: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Vec<crate::types::PyMatch>> {
        let metric = self.metric();
        let threshold = match convert::tri_state(threshold, "threshold", convert::f64)? {
            None => miwake::matching::Threshold::Default,
            Some(None) => miwake::matching::Threshold::Off,
            Some(Some(given)) => miwake::matching::Threshold::Value(given),
        };
        let tolerance = self.tolerance();
        let roi = convert::optional(roi, "roi", convert::rect)?;
        let mask = miwake::matching::MaskMode::Alpha;
        let max_overlap = convert::or_default(max_overlap, "max_overlap", || 0.3, convert::f64)?;
        let limit = convert::optional(limit, "limit", convert::usize)?;
        let deadline = convert::optional(deadline, "deadline", convert::seconds)?;
        let options = build::find_all_options(
            metric,
            threshold,
            tolerance,
            roi,
            mask,
            max_overlap,
            limit,
            deadline,
        )
        .map_err(|e| errors::to_py(py, e))?;
        self.search_all(py, image, layout, options)
    }
}

/// Read an image file.
///
/// The format is decided by the contents, not the file name.
///
/// Args:
///     path: File to read.
///     gray: Read as gray (BT.601; alpha is kept). JPEG decodes only the luma.
///         Defaults to False.
///     orient: Apply the EXIF orientation to the pixels. Defaults to True.
///     limit_pixels: Largest number of pixels; larger images are an error before
///         decoding. It cannot loosen the global limit. Omitted or None: only the
///         global limit (MIWAKE_LIMIT_PIXELS, 2^28 by default).
///
/// Returns:
///     The new image.
#[pyfunction]
#[pyo3(signature = (path, *, gray = Kw::omitted(), orient = Kw::omitted(), limit_pixels = Kw::omitted()), text_signature = "(path, *, gray=False, orient=True, limit_pixels=None)")]
fn open<'py>(
    py: Python<'py>,
    path: &Bound<'py, PyAny>,
    gray: Kw<'py>,
    orient: Kw<'py>,
    limit_pixels: Kw<'py>,
) -> PyResult<crate::image::PyImage> {
    let path = convert::path(path, "path")?;
    let gray = convert::or_default(gray, "gray", || false, convert::boolean)?;
    let orient = convert::or_default(orient, "orient", || true, convert::boolean)?;
    let limit_pixels = convert::optional(limit_pixels, "limit_pixels", convert::u64)?;
    let options =
        build::open_options(gray, orient, limit_pixels).map_err(|e| errors::to_py(py, e))?;
    let result = run::compute(py, || miwake::open_with(&path, &options))?;
    Ok(crate::image::PyImage::new(result))
}

/// Read an image from the bytes of a file.
///
/// The format is decided by the contents.
///
/// Args:
///     bytes: Contents of an image file.
///     gray: Read as gray (BT.601; alpha is kept). JPEG decodes only the luma.
///         Defaults to False.
///     orient: Apply the EXIF orientation to the pixels. Defaults to True.
///     limit_pixels: Largest number of pixels; larger images are an error before
///         decoding. It cannot loosen the global limit. Omitted or None: only the
///         global limit (MIWAKE_LIMIT_PIXELS, 2^28 by default).
///
/// Returns:
///     The new image.
#[pyfunction]
#[pyo3(signature = (bytes, *, gray = Kw::omitted(), orient = Kw::omitted(), limit_pixels = Kw::omitted()), text_signature = "(bytes, *, gray=False, orient=True, limit_pixels=None)")]
fn decode<'py>(
    py: Python<'py>,
    bytes: &Bound<'py, PyAny>,
    gray: Kw<'py>,
    orient: Kw<'py>,
    limit_pixels: Kw<'py>,
) -> PyResult<crate::image::PyImage> {
    let bytes = convert::bytes(bytes, "bytes")?;
    let gray = convert::or_default(gray, "gray", || false, convert::boolean)?;
    let orient = convert::or_default(orient, "orient", || true, convert::boolean)?;
    let limit_pixels = convert::optional(limit_pixels, "limit_pixels", convert::u64)?;
    let options =
        build::decode_options(gray, orient, limit_pixels).map_err(|e| errors::to_py(py, e))?;
    let result = run::compute(py, || miwake::decode_with(&bytes, &options))?;
    Ok(crate::image::PyImage::new(result))
}

/// Stack images from top to bottom, aligned to the left.
///
/// Return an 8-bit RGB image as wide as the widest input, padding shorter rows
/// with black.
///
/// Args:
///     images: One or more images in display order.
///
/// Returns:
///     The new image.
#[pyfunction]
#[pyo3(signature = (images), text_signature = "(images)")]
fn vertical_join<'py>(
    py: Python<'py>,
    images: &Bound<'py, PyAny>,
) -> PyResult<crate::image::PyImage> {
    let images = convert::image_list(images, "images")?;
    let result = run::compute(py, || miwake::ops::geometry::vertical_join(&images))?;
    Ok(crate::image::PyImage::new(result))
}

/// Build one image from gray planes, one per channel in memory order (the inverse
/// of `split`).
///
/// The result has straight alpha.
///
/// Args:
///     planes: Gray images of the same size and sample type, as many as the
///         channels of `layout`.
///     layout: Layout of the result. One of "gray", "graya", "rgb", "rgba", "bgr"
///         or "bgra".
///
/// Returns:
///     The new image.
#[pyfunction]
#[pyo3(signature = (planes, layout), text_signature = "(planes, layout)")]
fn merge<'py>(
    py: Python<'py>,
    planes: &Bound<'py, PyAny>,
    layout: &Bound<'py, PyAny>,
) -> PyResult<crate::image::PyImage> {
    let planes = convert::image_list(planes, "planes")?;
    let layout = enums::layout(layout, "layout")?;
    let result = run::compute(py, || miwake::ops::color::merge(&planes, layout))?;
    Ok(crate::image::PyImage::new(result))
}

/// モジュールの関数を登録する。
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(open, m)?)?;
    m.add_function(wrap_pyfunction!(decode, m)?)?;
    m.add_function(wrap_pyfunction!(vertical_join, m)?)?;
    m.add_function(wrap_pyfunction!(merge, m)?)?;
    let image = m.py().get_type::<crate::image::PyImage>();
    image.setattr("get_pixel_color", image.getattr("color_at")?)?;
    image.setattr("get_pixel_color_label", image.getattr("color_name_at")?)?;
    Ok(())
}
