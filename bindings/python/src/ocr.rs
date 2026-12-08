//! Python bindings for the recognition engine and its immutable results.
//!
//! 引数は、ほかのクラスと同じく `convert` の変換で読む (型の誤りは TypeError、範囲の外の値は
//! InvalidArgumentError)。

use crate::convert::{self, Kw};
use crate::types::PyRect;
use crate::{errors, run};
use miwake::ocr::{Charset, Direction, Engine, Mode, OcrResult, Options, TextLine};
use pyo3::prelude::*;

/// A reusable OCR engine. With no model path, load the default recognition model.
#[pyclass(module = "miwake", name = "OcrEngine", frozen)]
pub(crate) struct PyOcrEngine(Engine);

#[pymethods]
impl PyOcrEngine {
    #[new]
    #[pyo3(signature = (model=None, *, detector=None, detector_scale=1.0))]
    fn new(
        py: Python<'_>,
        model: Option<&Bound<'_, PyAny>>,
        detector: Option<&Bound<'_, PyAny>>,
        detector_scale: f64,
    ) -> PyResult<Self> {
        let model = model.map(|m| convert::path(m, "model")).transpose()?;
        let detector = detector.map(|p| convert::path(p, "detector")).transpose()?;
        run::compute(py, move || {
            let engine = match model {
                Some(path) => Engine::open(path)?,
                None => Engine::load_default()?,
            };
            match detector {
                Some(path) => engine.with_detector(path, detector_scale),
                None if detector_scale == 1.0 => Ok(engine),
                None => Err(miwake_core::Error::invalid(
                    "detector_scale requires a detector",
                )),
            }
        })
        .map(Self)
    }

    /// Read text lines from an image in reading order.
    ///
    /// Set allowed_chars to restrict the decoder to the characters of a counter or label.
    #[pyo3(
        signature = (image, *, mode = Kw::omitted(), charset = Kw::omitted(), ruby_separation = Kw::omitted(), beam_width = Kw::omitted(), beam_threshold = Kw::omitted(), allowed_chars = Kw::omitted()),
        text_signature = "($self, image, *, mode='auto', charset='full', ruby_separation=False, beam_width=5, beam_threshold=0.5, allowed_chars=None)"
    )]
    fn recognize<'py>(
        &self,
        py: Python<'py>,
        image: &Bound<'py, PyAny>,
        mode: Kw<'py>,
        charset: Kw<'py>,
        ruby_separation: Kw<'py>,
        beam_width: Kw<'py>,
        beam_threshold: Kw<'py>,
        allowed_chars: Kw<'py>,
    ) -> PyResult<PyOcrResult> {
        let image = convert::image(image, "image")?;
        // 既定値はシグネチャ (text_signature と型スタブ) に書いたもの
        let mode = convert::or_default(
            mode,
            "mode",
            || Mode::Auto,
            |v, name| Mode::parse(&convert::choice(v, name)?).map_err(|e| errors::to_py(py, e)),
        )?;
        let charset = convert::or_default(
            charset,
            "charset",
            || Charset::Full,
            |v, name| Charset::parse(&convert::choice(v, name)?).map_err(|e| errors::to_py(py, e)),
        )?;
        let ruby_separation = convert::or_default(
            ruby_separation,
            "ruby_separation",
            || false,
            convert::boolean,
        )?;
        let beam_width = convert::or_default(beam_width, "beam_width", || 5, convert::usize)?;
        let beam_threshold =
            convert::or_default(beam_threshold, "beam_threshold", || 0.5, convert::f32)?;
        let allowed_chars = convert::optional(allowed_chars, "allowed_chars", convert::string)?;
        let mut options = Options {
            mode,
            charset,
            ruby_separation,
            beam_width,
            beam_threshold,
            allowed_chars,
            ..Options::default()
        };
        run::cancellable(py, |cancel| {
            options.execution.cancel = Some(cancel);
            self.0.recognize(&image, &options)
        })
        .map(PyOcrResult)
    }
}

/// Text recognized in one image.
#[pyclass(module = "miwake", name = "OcrResult", frozen)]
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

    /// Recognized lines in reading order.
    #[getter]
    fn lines(&self) -> Vec<PyTextLine> {
        self.0.lines.iter().cloned().map(PyTextLine).collect()
    }

    /// Line texts joined by a newline.
    #[getter]
    fn full_text(&self) -> String {
        self.0.full_text()
    }
}

/// One recognized line and its position in the image.
#[pyclass(module = "miwake", name = "TextLine", frozen)]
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
        match self.0.direction {
            Direction::Horizontal => "horizontal",
            Direction::Vertical => "vertical",
        }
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
}
