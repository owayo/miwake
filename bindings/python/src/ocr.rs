//! Python bindings for the recognition engine and its immutable results.

use crate::image::PyImage;
use crate::types::PyRect;
use crate::{errors, run};
use miwake::Cancel;
use miwake::ocr::{Charset, Direction, Engine, Mode, OcrResult, Options, TextLine};
use pyo3::prelude::*;
use std::path::PathBuf;

/// A reusable OCR engine. With no model path, load the default recognition model.
#[pyclass(module = "miwake", name = "OcrEngine", frozen)]
pub(crate) struct PyOcrEngine(Engine);

#[pymethods]
impl PyOcrEngine {
    #[new]
    #[pyo3(signature = (model=None))]
    fn new(py: Python<'_>, model: Option<PathBuf>) -> PyResult<Self> {
        run::compute(py, move || match model {
            Some(path) => Engine::open(path),
            None => Engine::load_default(),
        })
        .map(Self)
    }

    /// Read text lines from an image in reading order.
    ///
    /// Set allowed_chars to restrict the decoder to the characters of a counter or label.
    #[pyo3(signature = (image, *, mode="auto", charset="full", ruby_separation=false, beam_width=5, beam_threshold=0.5, allowed_chars=None))]
    fn recognize(
        &self,
        py: Python<'_>,
        image: &PyImage,
        mode: &str,
        charset: &str,
        ruby_separation: bool,
        beam_width: usize,
        beam_threshold: f32,
        allowed_chars: Option<String>,
    ) -> PyResult<PyOcrResult> {
        let cancel = Cancel::new();
        let mut options = Options {
            mode: Mode::parse(mode).map_err(|e| errors::to_py(py, e))?,
            charset: Charset::parse(charset).map_err(|e| errors::to_py(py, e))?,
            ruby_separation,
            beam_width,
            beam_threshold,
            allowed_chars,
            ..Options::default()
        };
        options.execution.cancel = Some(cancel.clone());
        run::cancellable(py, &cancel, || self.0.recognize(image.image(), &options)).map(PyOcrResult)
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
