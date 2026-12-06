//! miwake のクラスを知らない値の変換: 省略できる引数、型の誤り、数、真偽値、列、チャネル、秒、色、
//! パス、列挙の名前。

use std::path::PathBuf;
use std::time::Duration;

use miwake::Channels;
use pyo3::exceptions::{PyOverflowError, PyTypeError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyByteArray, PyBytes, PyDict, PyString};

use crate::errors;

/// キーワード引数。省略 (`None`) と、渡された値 (Python の None を含む) を分ける。
///
/// PyO3 の `Option<T>` は省略と None を区別しないので、省略できる引数はこの型で受け、
/// シグネチャの既定値を [`Kw::omitted`] にする。
pub(crate) struct Kw<'py>(Option<Bound<'py, PyAny>>);

impl<'py> Kw<'py> {
    /// 省略した引数。
    pub(crate) fn omitted() -> Kw<'py> {
        Kw(None)
    }
}

impl<'py> FromPyObject<'_, 'py> for Kw<'py> {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        Ok(Kw(Some(obj.to_owned())))
    }
}

/// 既定値のある引数。省略なら `default`、None は TypeError。
pub(crate) fn or_default<'py, T>(
    kw: Kw<'py>,
    name: &str,
    default: impl FnOnce() -> T,
    conv: impl FnOnce(&Bound<'py, PyAny>, &str) -> PyResult<T>,
) -> PyResult<T> {
    match kw.0 {
        None => Ok(default()),
        Some(v) if v.is_none() => Err(PyTypeError::new_err(format!(
            "{name} must not be None (omit it to use the default)"
        ))),
        Some(v) => conv(&v, name),
    }
}

/// 省略と None が同じ意味の引数。
pub(crate) fn optional<'py, T>(
    kw: Kw<'py>,
    name: &str,
    conv: impl FnOnce(&Bound<'py, PyAny>, &str) -> PyResult<T>,
) -> PyResult<Option<T>> {
    match kw.0 {
        None => Ok(None),
        Some(v) if v.is_none() => Ok(None),
        Some(v) => conv(&v, name).map(Some),
    }
}

/// 省略、None、値がそれぞれ別の意味を持つ引数。省略は `None`、None は `Some(None)`、
/// 値は `Some(Some(v))`。
pub(crate) fn tri_state<'py, T>(
    kw: Kw<'py>,
    name: &str,
    conv: impl FnOnce(&Bound<'py, PyAny>, &str) -> PyResult<T>,
) -> PyResult<Option<Option<T>>> {
    match kw.0 {
        None => Ok(None),
        Some(v) if v.is_none() => Ok(Some(None)),
        Some(v) => conv(&v, name).map(|x| Some(Some(x))),
    }
}

/// 型の名前 (`str`、`numpy.ndarray` など)。
pub(crate) fn type_name(v: &Bound<'_, PyAny>) -> String {
    let ty = v.get_type();
    match ty.fully_qualified_name() {
        Ok(n) => n.to_string(),
        Err(_) => "?".to_string(),
    }
}

/// `{name} must be {expected}, not {型}` の TypeError。
pub(crate) fn type_error(name: &str, expected: &str, v: &Bound<'_, PyAny>) -> PyErr {
    PyTypeError::new_err(format!("{name} must be {expected}, not {}", type_name(v)))
}

/// 整数。範囲は呼ぶ側で確かめる。
fn int(v: &Bound<'_, PyAny>, name: &str) -> PyResult<i128> {
    if v.is_instance_of::<PyBool>() {
        return Err(type_error(name, "an int", v));
    }
    match v.extract::<i128>() {
        Ok(n) => Ok(n),
        Err(e) if e.is_instance_of::<PyOverflowError>(v.py()) => {
            Err(errors::invalid(v.py(), format!("{name} is out of range")))
        }
        Err(_) => Err(type_error(name, "an int", v)),
    }
}

/// 範囲のある整数。
fn int_in<T: TryFrom<i128> + std::fmt::Display>(
    v: &Bound<'_, PyAny>,
    name: &str,
    min: T,
    max: T,
) -> PyResult<T> {
    let n = int(v, name)?;
    T::try_from(n).map_err(|_| {
        errors::invalid(
            v.py(),
            format!("{name} must be between {min} and {max} (got {n})"),
        )
    })
}

pub(crate) fn u8(v: &Bound<'_, PyAny>, name: &str) -> PyResult<u8> {
    int_in(v, name, u8::MIN, u8::MAX)
}

pub(crate) fn u32(v: &Bound<'_, PyAny>, name: &str) -> PyResult<u32> {
    int_in(v, name, u32::MIN, u32::MAX)
}

pub(crate) fn u64(v: &Bound<'_, PyAny>, name: &str) -> PyResult<u64> {
    int_in(v, name, u64::MIN, u64::MAX)
}

pub(crate) fn usize(v: &Bound<'_, PyAny>, name: &str) -> PyResult<usize> {
    int_in(v, name, usize::MIN, usize::MAX)
}

pub(crate) fn i32(v: &Bound<'_, PyAny>, name: &str) -> PyResult<i32> {
    int_in(v, name, i32::MIN, i32::MAX)
}

/// 真偽値 (bool と numpy.bool_)。
pub(crate) fn boolean(v: &Bound<'_, PyAny>, name: &str) -> PyResult<bool> {
    v.extract::<bool>()
        .map_err(|_| type_error(name, "a bool", v))
}

/// 数。
pub(crate) fn f64(v: &Bound<'_, PyAny>, name: &str) -> PyResult<f64> {
    if v.is_instance_of::<PyBool>() || v.is_instance_of::<PyString>() {
        return Err(type_error(name, "a number", v));
    }
    match v.extract::<f64>() {
        Ok(x) => Ok(x),
        Err(e) if e.is_instance_of::<PyOverflowError>(v.py()) => {
            Err(errors::invalid(v.py(), format!("{name} is out of range")))
        }
        Err(_) => Err(type_error(name, "a number", v)),
    }
}

/// 列の要素。文字列とバイト列は列として受けない。
pub(super) fn items<'py>(
    v: &Bound<'py, PyAny>,
    name: &str,
    expected: &str,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    if v.is_instance_of::<PyString>()
        || v.is_instance_of::<PyBytes>()
        || v.is_instance_of::<PyByteArray>()
    {
        return Err(type_error(name, expected, v));
    }
    let iter = v.try_iter().map_err(|_| type_error(name, expected, v))?;
    iter.collect()
}

/// 数の列。
pub(crate) fn f64_list(v: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    items(v, name, "a sequence of numbers")?
        .iter()
        .enumerate()
        .map(|(i, x)| f64(x, &format!("{name}[{i}]")))
        .collect()
}

/// `(x, y)` の列。
pub(crate) fn points(v: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<(f64, f64)>> {
    items(v, name, "a sequence of (x, y) pairs")?
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let item = format!("{name}[{i}]");
            let xy = items(p, &item, "an (x, y) pair")?;
            if xy.len() != 2 {
                return Err(errors::invalid(
                    v.py(),
                    format!("{item} must be an (x, y) pair (got {} values)", xy.len()),
                ));
            }
            Ok((
                f64(&xy[0], &format!("{item}[0]"))?,
                f64(&xy[1], &format!("{item}[1]"))?,
            ))
        })
        .collect()
}

/// 操作を当てるチャネル: 名前の文字列 (Pipeline の JSON と同じ [`Channels::parse_exact`] の形) か、
/// チャネルのビットマスク (0〜255)。
pub(crate) fn channels(v: &Bound<'_, PyAny>, name: &str) -> PyResult<Channels> {
    if let Ok(s) = v.cast::<PyString>() {
        let s = s.to_str()?;
        return Channels::parse_exact(s).ok_or_else(|| {
            errors::invalid(
                v.py(),
                format!(
                    "{name} must be \"color\", \"all\", \"alpha\", \"gray\", letters from r, g, b, \
                     a and y, or a bit mask from 0 to 255 (got {s:?})"
                ),
            )
        });
    }
    if v.is_instance_of::<PyBool>() || v.extract::<i128>().is_err() {
        return Err(type_error(name, "a str or an int", v));
    }
    Ok(Channels::Mask(u8(v, name)?))
}

/// 秒: 0 以上の数か `datetime.timedelta`。
pub(crate) fn seconds(v: &Bound<'_, PyAny>, name: &str) -> PyResult<Duration> {
    static TIMEDELTA: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let py = v.py();
    let timedelta = TIMEDELTA.get_or_try_init(py, || -> PyResult<_> {
        Ok(py.import("datetime")?.getattr("timedelta")?.unbind())
    })?;
    let secs = if v.is_instance(timedelta.bind(py))? {
        v.call_method0("total_seconds")?.extract::<f64>()?
    } else if v.is_instance_of::<PyBool>() || v.is_instance_of::<PyString>() {
        return Err(type_error(
            name,
            "a number of seconds or a datetime.timedelta",
            v,
        ));
    } else {
        v.extract::<f64>()
            .map_err(|_| type_error(name, "a number of seconds or a datetime.timedelta", v))?
    };
    if secs.is_nan() || secs < 0.0 {
        return Err(errors::invalid(
            py,
            format!("{name} must be 0 seconds or more (got {secs})"),
        ));
    }
    Duration::try_from_secs_f64(secs)
        .map_err(|_| errors::invalid(py, format!("{name} is too long ({secs} seconds)")))
}

pub(crate) fn color_name(v: &Bound<'_, PyAny>, name: &str) -> PyResult<String> {
    v.extract().map_err(|_| type_error(name, "a color name", v))
}

/// Python の辞書の挿入順を、同距離の色を判定する順序として保つ。
pub(crate) fn palette(v: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<(String, [u8; 3])>> {
    let colors = v
        .cast::<PyDict>()
        .map_err(|_| type_error(name, "a dict of RGB colors", v))?;
    colors
        .iter()
        .map(|(key, value)| {
            let label = color_name(&key, "palette key")?;
            let components = items(&value, name, "an RGB triple")?;
            let [r, g, b] = components.as_slice() else {
                return Err(errors::invalid(
                    v.py(),
                    format!("{name}[{label:?}] must have 3 channels"),
                ));
            };
            Ok((label, [u8(r, name)?, u8(g, name)?, u8(b, name)?]))
        })
        .collect()
}

/// ファイルのパス: str か os.PathLike。
pub(crate) fn path(v: &Bound<'_, PyAny>, name: &str) -> PyResult<PathBuf> {
    v.extract::<PathBuf>()
        .map_err(|_| type_error(name, "a str or os.PathLike", v))
}

/// 列挙の名前の文字列。
pub(crate) fn choice<'a>(
    v: &'a Bound<'_, PyAny>,
    name: &str,
) -> PyResult<std::borrow::Cow<'a, str>> {
    match v.cast::<PyString>() {
        Ok(s) => Ok(s.to_cow()?),
        Err(_) => Err(type_error(name, "a str", v)),
    }
}

/// 未知の名前の InvalidArgumentError。
pub(crate) fn unknown_choice(py: Python<'_>, name: &str, got: &str, choices: &[&str]) -> PyErr {
    let list: Vec<String> = choices.iter().map(|c| format!("{c:?}")).collect();
    errors::invalid(
        py,
        format!("{name} must be one of {} (got {got:?})", list.join(", ")),
    )
}
