//! miwake のクラス (`Rect`、`Image`) とバイト列を受ける変換。

use miwake::{Image, MaskMode, Rect};
use pyo3::prelude::*;
use pyo3::types::PyString;

use super::basic::{items, type_error, u32};
use crate::buffer::Bytes;
use crate::errors;
use crate::image::PyImage;
use crate::types::PyRect;

/// 矩形: `miwake.Rect` か、`(x, y, width, height)` の列。
pub(crate) fn rect(v: &Bound<'_, PyAny>, name: &str) -> PyResult<Rect> {
    if let Ok(r) = v.cast::<PyRect>() {
        return Ok(r.get().rect());
    }
    let expected = "a miwake.Rect or an (x, y, width, height) tuple";
    let parts = items(v, name, expected)?;
    if parts.len() != 4 {
        return Err(errors::invalid(
            v.py(),
            format!(
                "{name} must have 4 values (x, y, width, height), got {}",
                parts.len()
            ),
        ));
    }
    Ok(Rect::new(
        u32(&parts[0], &format!("{name}.x"))?,
        u32(&parts[1], &format!("{name}.y"))?,
        u32(&parts[2], &format!("{name}.width"))?,
        u32(&parts[3], &format!("{name}.height"))?,
    ))
}

/// 画像 (`miwake.Image`)。
pub(crate) fn image(v: &Bound<'_, PyAny>, name: &str) -> PyResult<Image> {
    match v.cast::<PyImage>() {
        Ok(img) => Ok(img.get().image().clone()),
        Err(_) => Err(type_error(
            name,
            "a miwake.Image (wrap arrays with miwake.Image.from_buffer)",
            v,
        )),
    }
}

/// 画像の列。
pub(crate) fn image_list(v: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<Image>> {
    items(v, name, "a sequence of miwake.Image")?
        .iter()
        .enumerate()
        .map(|(i, x)| image(x, &format!("{name}[{i}]")))
        .collect()
}

/// テンプレートのマスク: `"alpha"`、`"off"`、またはテンプレートと同じ大きさの画像。
pub(crate) fn mask(v: &Bound<'_, PyAny>, name: &str) -> PyResult<MaskMode> {
    if let Ok(s) = v.cast::<PyString>() {
        return match s.to_str()? {
            "alpha" => Ok(MaskMode::Alpha),
            "off" => Ok(MaskMode::Off),
            other => Err(errors::invalid(
                v.py(),
                format!("{name} must be \"alpha\", \"off\" or a miwake.Image (got {other:?})"),
            )),
        };
    }
    match v.cast::<PyImage>() {
        Ok(img) => Ok(MaskMode::Image(img.get().image().clone())),
        Err(_) => Err(type_error(name, "\"alpha\", \"off\" or a miwake.Image", v)),
    }
}

/// バイト列 (buffer protocol)。呼び出しの間だけ借りる。
pub(crate) fn bytes(v: &Bound<'_, PyAny>, name: &str) -> PyResult<Bytes> {
    Bytes::borrow(v, name)
}
