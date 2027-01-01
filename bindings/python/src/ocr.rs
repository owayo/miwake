//! Python bindings for the recognition engine and its immutable results.
//!
//! 引数は、ほかのクラスと同じく `convert` の変換で読む (型の誤りは TypeError、範囲の外の値は
//! InvalidArgumentError)。

use std::path::PathBuf;

use crate::convert::{self, Kw};
use crate::types::PyRect;
use crate::{errors, run};
use miwake::ocr::{
    Charset, Detection, DetectorChoice, Direction, Engine, EngineOptions, LineRegion, Mode,
    OcrResult, Options, TextLine,
};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyString, PyTuple};

/// Python の `-m miwake models install` から、CLI と同じ配置処理を呼ぶ。
#[pyfunction(name = "_install_models")]
pub(crate) fn install_models(py: Python<'_>, model_dir: Option<PathBuf>) -> PyResult<String> {
    run::compute(py, move || {
        miwake::ocr::install_models(model_dir.as_deref())
    })
    .map(|path| path.display().to_string())
}

/// 書字方向の名前 (`"horizontal"` か `"vertical"`)。
fn direction(py: Python<'_>, v: &Bound<'_, PyAny>, name: &str) -> PyResult<Direction> {
    Direction::parse(&convert::choice(v, name)?).map_err(|e| errors::to_py(py, e))
}

/// 読み方の設定。既定値はシグネチャ (text_signature と型スタブ) に書いたもの。領域を渡す読み方は
/// ルビを分けないので、`ruby_separation` を受けない (`None`)。
fn read_options<'py>(
    py: Python<'py>,
    mode: Kw<'py>,
    charset: Kw<'py>,
    ruby_separation: Option<Kw<'py>>,
    beam_width: Kw<'py>,
    beam_threshold: Kw<'py>,
    allowed_chars: Kw<'py>,
) -> PyResult<Options> {
    let mode = convert::or_default(
        mode,
        "mode",
        || Mode::Auto,
        |v, name| Mode::parse(&convert::choice(v, name)?).map_err(|e| errors::to_py(py, e)),
    )?;
    let charset = convert::or_default(charset, "charset", Charset::default, |v, name| {
        Charset::parse(&convert::choice(v, name)?).map_err(|e| errors::to_py(py, e))
    })?;
    let ruby_separation = match ruby_separation {
        Some(kw) => convert::or_default(kw, "ruby_separation", || false, convert::boolean)?,
        None => false,
    };
    let beam_width = convert::or_default(beam_width, "beam_width", || 5, convert::usize)?;
    let beam_threshold =
        convert::or_default(beam_threshold, "beam_threshold", || 0.5, convert::f32)?;
    let allowed_chars = convert::optional(allowed_chars, "allowed_chars", convert::string)?;
    Ok(Options {
        mode,
        charset,
        ruby_separation,
        beam_width,
        beam_threshold,
        allowed_chars,
        ..Options::default()
    })
}

/// A reusable OCR engine.
///
/// Pass a recognition model file as model or a directory as model_dir. With neither, use
/// MIWAKE_MODEL_DIR or the user data directory. A directory selects its default set of
/// recognition model, line detector and scale. Without a set, it selects miwake-ocr-ja.mwk
/// with classic line detection (projection and connected components).
///
/// detector chooses the line detector: None follows the set (classic detection with a model
/// path), False is classic detection, True is the detector model installed in the model
/// directory (or next to the model), and a path is that detector model. detector_scale scales
/// the input of the detector. It defaults to the scale of the set, or 1 for a detector given
/// here, and is an error without a detector. A default of 1 becomes 1.5 for images about the
/// size of part of a screen; the OCR guide gives the exact condition.
///
/// Images whose short side is 64 px or less, or whose long side is 96 px or less, always use
/// classic detection. The detector model, if any, then checks where the text is.
///
/// Use the default mode="auto" to read each line once. The deprecated mode="accurate" votes
/// across three readings. This can increase both running time and recognition errors.
///
/// beam_width (0 to 100, default 5) and beam_threshold (0 to 1, default 0.5) are deprecated.
/// Beam search runs only below this confidence threshold. A width of 0 or 1, charset="jis"
/// or allowed_chars disables it. Increasing either value costs time and rarely changes the
/// text with the current models.
///
/// Set trim_line_margins=True to reduce wide, uniform top and bottom margins of horizontal
/// lines passed to recognize_line or recognize_lines. The reported boxes stay unchanged.
#[pyclass(module = "miwake", name = "OcrEngine", frozen)]
pub(crate) struct PyOcrEngine(Engine);

#[pymethods]
impl PyOcrEngine {
    #[new]
    #[pyo3(
        signature = (model=None, *, model_dir=None, detector=None, detector_scale=None, trim_line_margins=Kw::omitted()),
        text_signature = "(model=None, *, model_dir=None, detector=None, detector_scale=None, trim_line_margins=False)"
    )]
    fn new(
        py: Python<'_>,
        model: Option<&Bound<'_, PyAny>>,
        model_dir: Option<&Bound<'_, PyAny>>,
        detector: Option<&Bound<'_, PyAny>>,
        detector_scale: Option<&Bound<'_, PyAny>>,
        trim_line_margins: Kw<'_>,
    ) -> PyResult<Self> {
        let model = model.map(|m| convert::path(m, "model")).transpose()?;
        let model_dir = model_dir
            .map(|d| convert::path(d, "model_dir"))
            .transpose()?;
        let trim = convert::or_default(
            trim_line_margins,
            "trim_line_margins",
            || false,
            convert::boolean,
        )?;
        let choice = match detector {
            None => DetectorChoice::Default,
            Some(v) => match v.cast::<PyBool>() {
                Ok(installed) if installed.is_true() => DetectorChoice::Installed,
                Ok(_) => DetectorChoice::Classic,
                Err(_) => DetectorChoice::File(convert::type_checked(
                    v.extract::<PathBuf>(),
                    v,
                    "detector",
                    "a bool, a str or os.PathLike",
                )?),
            },
        };
        let mut options = EngineOptions::new().detector(choice);
        if let Some(scale) = detector_scale {
            options = options.detector_scale(convert::f64(scale, "detector_scale")?);
        }
        run::compute(py, move || {
            let engine = match (model, model_dir) {
                (Some(_), Some(_)) => {
                    return Err(miwake::Error::invalid(
                        "model and model_dir are mutually exclusive",
                    ));
                }
                (Some(path), None) if path.is_dir() => {
                    return Err(miwake::Error::invalid(format!(
                        "model must be a file. Use model_dir for the directory {}",
                        path.display()
                    )));
                }
                (Some(path), None) => Engine::open_with(path, &options),
                (None, Some(dir)) => Engine::open_dir_with(dir, &options),
                (None, None) => Engine::load_default_with(&options),
            }?;
            Ok(if trim {
                engine.with_trimmed_line_margins()
            } else {
                engine
            })
        })
        .map(Self)
    }

    /// File of the recognition model.
    #[getter]
    fn model_path(&self) -> Option<String> {
        self.0.model_path().map(|p| p.display().to_string())
    }

    /// File of the line detector model, or None when the engine uses classic line detection.
    #[getter]
    fn detector_path(&self) -> Option<String> {
        self.0.detector().map(|(p, _)| p.display().to_string())
    }

    /// Requested input scale of the line detector, or None without a detector model.
    #[getter]
    fn detector_scale(&self) -> Option<f64> {
        self.0.detector().map(|(_, scale)| scale)
    }

    /// Read text lines from an image in reading order.
    ///
    /// With roi, detect lines only in the intersection with the image. An empty intersection
    /// raises InvalidArgumentError. Page dimensions and line and ruby boxes refer to the input
    /// image. Set allowed_chars to restrict the decoder to the characters of a counter or label.
    /// Include separators (comma, period, colon or slash) to keep them. With digits only,
    /// "2/2" becomes "22". Other unlisted characters may be read as similar listed ones.
    #[pyo3(
        signature = (image, *, roi = Kw::omitted(), mode = Kw::omitted(), charset = Kw::omitted(), ruby_separation = Kw::omitted(), beam_width = Kw::omitted(), beam_threshold = Kw::omitted(), allowed_chars = Kw::omitted()),
        text_signature = "($self, image, *, roi=None, mode='auto', charset='ja', ruby_separation=False, beam_width=5, beam_threshold=0.5, allowed_chars=None)"
    )]
    fn recognize<'py>(
        &self,
        py: Python<'py>,
        image: &Bound<'py, PyAny>,
        roi: Kw<'py>,
        mode: Kw<'py>,
        charset: Kw<'py>,
        ruby_separation: Kw<'py>,
        beam_width: Kw<'py>,
        beam_threshold: Kw<'py>,
        allowed_chars: Kw<'py>,
    ) -> PyResult<PyOcrResult> {
        let image = convert::image(image, "image")?;
        let roi = convert::optional(roi, "roi", convert::rect)?;
        let mut options = read_options(
            py,
            mode,
            charset,
            Some(ruby_separation),
            beam_width,
            beam_threshold,
            allowed_chars,
        )?;
        run::cancellable(py, run::Call::start(), |call| {
            options.execution.cancel = Some(call.cancel);
            match roi {
                Some(area) => self.0.recognize_in(&image, area, &options),
                None => self.0.recognize(&image, &options),
            }
        })
        .map(PyOcrResult)
    }

    /// Read the given regions as one line each, without detecting lines.
    ///
    /// regions is a sequence of LineRegion. The result has one line for each region, in the
    /// same order. A region where nothing is read gives a line with an empty text. Use it when
    /// the positions are known: a subtitle area, the labels of a UI, the output of another
    /// detector.
    ///
    /// A region is cropped as given and read like a detected line. Ruby is not separated, and
    /// a single kana is not turned into its small form by its position. An empty rectangle, or
    /// one that leaves the image, raises InvalidArgumentError.
    #[pyo3(
        signature = (image, regions, *, mode = Kw::omitted(), charset = Kw::omitted(), beam_width = Kw::omitted(), beam_threshold = Kw::omitted(), allowed_chars = Kw::omitted()),
        text_signature = "($self, image, regions, *, mode='auto', charset='ja', beam_width=5, beam_threshold=0.5, allowed_chars=None)"
    )]
    fn recognize_lines<'py>(
        &self,
        py: Python<'py>,
        image: &Bound<'py, PyAny>,
        regions: &Bound<'py, PyAny>,
        mode: Kw<'py>,
        charset: Kw<'py>,
        beam_width: Kw<'py>,
        beam_threshold: Kw<'py>,
        allowed_chars: Kw<'py>,
    ) -> PyResult<PyOcrResult> {
        let image = convert::image(image, "image")?;
        let regions: Vec<LineRegion> =
            convert::items(regions, "regions", "a sequence of miwake.LineRegion")?
                .iter()
                .enumerate()
                .map(|(i, item)| match item.cast::<PyLineRegion>() {
                    Ok(region) => Ok(region.get().0),
                    Err(_) => Err(convert::type_error(
                        &format!("regions[{i}]"),
                        "a miwake.LineRegion",
                        item,
                    )),
                })
                .collect::<PyResult<_>>()?;
        let mut options = read_options(
            py,
            mode,
            charset,
            None,
            beam_width,
            beam_threshold,
            allowed_chars,
        )?;
        run::cancellable(py, run::Call::start(), |call| {
            options.execution.cancel = Some(call.cancel);
            self.0.recognize_lines(&image, &regions, &options)
        })
        .map(PyOcrResult)
    }

    /// Read the whole image as one line, without detecting lines.
    ///
    /// Use it for an image that was cropped to one line: recognize detects lines again inside
    /// the crop. The rectangle of the line is the whole image, and its text is empty when
    /// nothing is read. direction is "horizontal" or "vertical".
    #[pyo3(
        signature = (image, *, direction = Kw::omitted(), mode = Kw::omitted(), charset = Kw::omitted(), beam_width = Kw::omitted(), beam_threshold = Kw::omitted(), allowed_chars = Kw::omitted()),
        text_signature = "($self, image, *, direction='horizontal', mode='auto', charset='ja', beam_width=5, beam_threshold=0.5, allowed_chars=None)"
    )]
    fn recognize_line<'py>(
        &self,
        py: Python<'py>,
        image: &Bound<'py, PyAny>,
        direction: Kw<'py>,
        mode: Kw<'py>,
        charset: Kw<'py>,
        beam_width: Kw<'py>,
        beam_threshold: Kw<'py>,
        allowed_chars: Kw<'py>,
    ) -> PyResult<PyTextLine> {
        let image = convert::image(image, "image")?;
        let direction = convert::or_default(
            direction,
            "direction",
            || Direction::Horizontal,
            |v, name| self::direction(py, v, name),
        )?;
        let mut options = read_options(
            py,
            mode,
            charset,
            None,
            beam_width,
            beam_threshold,
            allowed_chars,
        )?;
        run::cancellable(py, run::Call::start(), |call| {
            options.execution.cancel = Some(call.cancel);
            self.0.recognize_line(&image, direction, &options)
        })
        .map(PyTextLine)
    }
}

/// A region of an image to read as one line: a rectangle and a writing direction.
///
/// rect is a Rect or an (x, y, width, height) tuple, in pixels of the image passed to
/// OcrEngine.recognize_lines. direction is "horizontal" or "vertical".
#[pyclass(module = "miwake", name = "LineRegion", frozen, eq, hash)]
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct PyLineRegion(LineRegion);

#[pymethods]
impl PyLineRegion {
    #[new]
    #[pyo3(
        signature = (rect, *, direction = Kw::omitted()),
        text_signature = "(rect, *, direction='horizontal')"
    )]
    fn py_new<'py>(
        py: Python<'py>,
        rect: &Bound<'py, PyAny>,
        direction: Kw<'py>,
    ) -> PyResult<Self> {
        let rect = convert::rect(rect, "rect")?;
        let direction = convert::or_default(
            direction,
            "direction",
            || Direction::Horizontal,
            |v, name| self::direction(py, v, name),
        )?;
        Ok(Self(LineRegion::new(rect).direction(direction)))
    }

    /// Rectangle of the line in image coordinates.
    #[getter]
    fn rect(&self) -> PyRect {
        PyRect::new(self.0.rect)
    }

    /// Writing direction of the line.
    #[getter]
    fn direction(&self) -> &'static str {
        self.0.direction.name()
    }

    fn __repr__(&self) -> String {
        let r = self.0.rect;
        format!(
            "LineRegion(Rect(x={}, y={}, width={}, height={}), direction='{}')",
            r.x,
            r.y,
            r.width,
            r.height,
            self.0.direction.name()
        )
    }

    /// 引数とキーワード引数 (pickle と copy が、同じ領域を作り直すのに使う)。
    fn __getnewargs_ex__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyTuple>, Bound<'py, PyDict>)> {
        let keywords = PyDict::new(py);
        keywords.set_item("direction", self.0.direction.name())?;
        Ok((PyTuple::new(py, [self.rect()])?, keywords))
    }
}

/// Text recognized in one image.
#[pyclass(module = "miwake", name = "OcrResult", frozen, eq)]
#[derive(PartialEq)]
pub(crate) struct PyOcrResult(OcrResult);

#[pymethods]
impl PyOcrResult {
    /// Width of the input image.
    #[getter]
    fn width(&self) -> u32 {
        self.0.width
    }

    /// Height of the input image.
    #[getter]
    fn height(&self) -> u32 {
        self.0.height
    }

    /// How the lines of this image were found: "learned" with the detector model, "classic" by
    /// projection and connected components (also for small images of an engine with a detector
    /// model), or "given" when the regions were given to recognize_lines.
    #[getter]
    fn detection(&self) -> &'static str {
        self.0.detection.name()
    }

    /// Requested detector scale for this image, or None for classic or given lines.
    #[getter]
    fn detector_scale(&self) -> Option<f64> {
        match self.0.detection {
            Detection::Learned { scale } => Some(scale),
            _ => None,
        }
    }

    /// Scale after enlarging a small image or ROI, or fitting a large one to the detector limits, before rounding each dimension. None for classic or given lines.
    #[getter]
    fn effective_detector_scale(&self) -> Option<f64> {
        self.0.effective_detector_scale
    }

    /// Recognized lines in reading order. With recognize_lines, one line for each region in
    /// the order of the regions.
    #[getter]
    fn lines(&self) -> Vec<PyTextLine> {
        self.0.lines.iter().cloned().map(PyTextLine).collect()
    }

    /// Line texts joined by a newline.
    #[getter]
    fn full_text(&self) -> String {
        self.0.full_text()
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "OcrResult(width={}, height={}, detection='{}', detector_scale={}, effective_detector_scale={}, lines={})",
            self.width(),
            self.height(),
            self.detection(),
            self.detector_scale().into_pyobject(py)?.repr()?,
            self.effective_detector_scale().into_pyobject(py)?.repr()?,
            self.lines().into_pyobject(py)?.repr()?,
        ))
    }

    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyTuple>)> {
        let page = slf.get();
        let args = (
            page.width(),
            page.height(),
            page.detection(),
            page.detector_scale(),
            page.effective_detector_scale(),
            page.lines(),
        );
        Ok((
            slf.get_type().getattr("_from_state")?,
            args.into_pyobject(slf.py())?,
        ))
    }

    /// Restore a pickled recognition result.
    #[staticmethod]
    #[pyo3(signature = (width, height, detection, detector_scale, effective_detector_scale, lines))]
    fn _from_state(
        py: Python<'_>,
        width: &Bound<'_, PyAny>,
        height: &Bound<'_, PyAny>,
        detection: &Bound<'_, PyAny>,
        detector_scale: Option<&Bound<'_, PyAny>>,
        effective_detector_scale: Option<&Bound<'_, PyAny>>,
        lines: Vec<Bound<'_, PyTextLine>>,
    ) -> PyResult<Self> {
        let width = convert::u32(width, "width")?;
        let height = convert::u32(height, "height")?;
        let detection = convert::choice(detection, "detection")?;
        let scale = detector_scale
            .map(|s| convert::f64(s, "detector_scale"))
            .transpose()?;
        let effective = effective_detector_scale
            .map(|s| convert::f64(s, "effective_detector_scale"))
            .transpose()?;
        let detection = match (detection.as_ref(), scale, effective) {
            ("classic", None, None) => Detection::Classic,
            ("given", None, None) => Detection::Given,
            ("learned", Some(scale), Some(actual))
                if scale.is_finite() && scale > 0.0 && actual.is_finite() && actual > 0.0 =>
            {
                Detection::Learned { scale }
            }
            _ => {
                return Err(errors::invalid(
                    py,
                    "inconsistent detection, detector_scale or effective_detector_scale",
                ));
            }
        };
        let lines = lines.iter().map(|line| line.get().0.clone()).collect();
        Ok(Self(OcrResult::new(
            width, height, detection, effective, lines,
        )))
    }
}

/// One recognized line and its position in the image.
#[pyclass(module = "miwake", name = "TextLine", frozen, eq)]
#[derive(PartialEq)]
pub(crate) struct PyTextLine(TextLine);

#[pymethods]
impl PyTextLine {
    /// Recognized text.
    #[getter]
    fn text(&self) -> &str {
        &self.0.text
    }

    /// Bounding rectangle in input image coordinates.
    #[getter]
    fn bbox(&self) -> PyRect {
        PyRect::new(self.0.bbox)
    }

    /// Writing direction of this line.
    #[getter]
    fn direction(&self) -> &'static str {
        self.0.direction.name()
    }

    /// Recognition confidence before dictionary correction.
    #[getter]
    fn confidence(&self) -> f32 {
        self.0.confidence
    }

    /// Bounding rectangles of ruby annotations.
    #[getter]
    fn ruby(&self) -> Vec<PyRect> {
        self.0.ruby.iter().copied().map(PyRect::new).collect()
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "TextLine(text={}, bbox={}, direction='{}', confidence={}, ruby={})",
            PyString::new(py, self.text()).repr()?,
            self.bbox().into_pyobject(py)?.repr()?,
            self.direction(),
            self.confidence().into_pyobject(py)?.repr()?,
            self.ruby().into_pyobject(py)?.repr()?,
        ))
    }

    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyTuple>)> {
        let line = slf.get();
        let args = (
            line.text(),
            line.bbox(),
            line.direction(),
            line.confidence(),
            line.ruby(),
        );
        Ok((
            slf.get_type().getattr("_from_state")?,
            args.into_pyobject(slf.py())?,
        ))
    }

    /// Restore a pickled text line.
    #[staticmethod]
    fn _from_state(
        py: Python<'_>,
        text: &Bound<'_, PyAny>,
        bbox: &PyRect,
        direction: &Bound<'_, PyAny>,
        confidence: &Bound<'_, PyAny>,
        ruby: Vec<Bound<'_, PyRect>>,
    ) -> PyResult<Self> {
        let text = convert::string(text, "text")?;
        let direction = self::direction(py, direction, "direction")?;
        let confidence = convert::f32(confidence, "confidence")?;
        if !(0.0..=1.0).contains(&confidence) {
            return Err(errors::invalid(py, "confidence must be between 0 and 1"));
        }
        let ruby = ruby.iter().map(|r| r.get().rect()).collect();
        Ok(Self(TextLine::new(
            text,
            bbox.rect(),
            direction,
            confidence,
            ruby,
        )))
    }
}
