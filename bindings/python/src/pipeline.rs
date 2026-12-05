//! `miwake.Pipeline`: 画像を 1 枚受け取り 1 枚返す操作の列。
//!
//! 操作を足すメソッド (`crop`、`gray`、`resize` など) は `generated/ops.rs` に生成する。ここには
//! 実行、JSON との変換、比較、pickle を手で書く。doc コメントは Python の docstring になるので
//! 英語で書き、型スタブの docstring と同じにする。

use miwake::{Op, Pipeline};
use pyo3::prelude::*;
use pyo3::types::PyString;

use crate::convert::{self, Kw};
use crate::image::PyImage;
use crate::{errors, run};

/// A list of operations that take one image and return one, saved as JSON (version 1).
///
/// Pipeline() is empty. Each operation method returns a new Pipeline with the operation
/// appended, with the same parameters as the Image method of the same name:
/// Pipeline().gray().resize(width=320). Adding an operation checks the names, the types and
/// what making the operation checks (the size of resize); the other values are checked when
/// the pipeline runs. from_json checks the same things at the same times.
#[pyclass(module = "miwake", name = "Pipeline", frozen, eq)]
#[derive(PartialEq)]
pub(crate) struct PyPipeline {
    pipeline: Pipeline,
}

impl PyPipeline {
    /// 生成した操作のメソッドが呼ぶ。操作を足した新しい Pipeline。
    pub(crate) fn then(&self, op: Op) -> PyPipeline {
        PyPipeline {
            pipeline: self.pipeline.clone().then(op),
        }
    }
}

#[pymethods]
impl PyPipeline {
    #[new]
    #[pyo3(text_signature = "()")]
    fn py_new() -> PyPipeline {
        PyPipeline {
            pipeline: Pipeline::new(),
        }
    }

    /// JSON Schema (draft 2020-12) of the pipeline JSON, version 1.
    #[classattr]
    #[pyo3(name = "JSON_SCHEMA_V1")]
    fn json_schema_v1() -> &'static str {
        miwake::pipeline::JSON_SCHEMA_V1
    }

    /// Read a pipeline from JSON (version 1). Omitted values take the defaults fixed for
    /// version 1. Another version raises UnsupportedFormatError; unknown operations and keys
    /// raise InvalidArgumentError.
    #[staticmethod]
    #[pyo3(text_signature = "(text)")]
    fn from_json(py: Python<'_>, text: &Bound<'_, PyAny>) -> PyResult<PyPipeline> {
        let text = match text.cast::<PyString>() {
            Ok(s) => s.to_str()?.to_string(),
            Err(_) => return Err(convert::type_error("text", "a str", text)),
        };
        run::compute(py, move || Pipeline::from_json(&text)).map(|pipeline| PyPipeline { pipeline })
    }

    /// The pipeline as JSON (version 1), defaults included and None left out. pretty indents
    /// it. NaN and infinities raise InvalidArgumentError, as JSON cannot hold them.
    #[pyo3(signature = (*, pretty = Kw::omitted()), text_signature = "($self, *, pretty=False)")]
    fn to_json(&self, py: Python<'_>, pretty: Kw<'_>) -> PyResult<String> {
        let pretty = convert::or_default(pretty, "pretty", || false, convert::boolean)?;
        let result = if pretty {
            self.pipeline.to_json_pretty()
        } else {
            self.pipeline.to_json()
        };
        result.map_err(|e| errors::to_py(py, e))
    }

    /// Run the operations on image in order and return the result. Errors keep their kind
    /// and name the operation, as in "ops[2].resize: ...".
    #[pyo3(text_signature = "($self, image)")]
    fn run(&self, py: Python<'_>, image: &Bound<'_, PyAny>) -> PyResult<PyImage> {
        let image = convert::image(image, "image")?;
        let pipeline = &self.pipeline;
        run::compute(py, || pipeline.run(&image)).map(PyImage::new)
    }

    /// Names of the operations, in order.
    #[getter]
    fn ops(&self) -> Vec<&'static str> {
        self.pipeline.ops().iter().map(Op::name).collect()
    }

    fn __len__(&self) -> usize {
        self.pipeline.len()
    }

    fn __repr__(&self) -> String {
        let names: Vec<&str> = self.pipeline.ops().iter().map(Op::name).collect();
        format!("<miwake.Pipeline [{}]>", names.join(", "))
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, (String,))> {
        let py = slf.py();
        let json = slf
            .get()
            .pipeline
            .to_json()
            .map_err(|e| errors::to_py(py, e))?;
        Ok((slf.get_type().getattr("from_json")?, (json,)))
    }
}
