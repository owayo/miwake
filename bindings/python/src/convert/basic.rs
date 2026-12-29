//! miwake のクラスを知らない値の変換: 省略できる引数、型の誤り、数、真偽値、列、チャネル、秒、色、
//! パス、列挙の名前。

use std::fmt;
use std::path::PathBuf;
use std::time::Duration;

use miwake::Channels;
use pyo3::exceptions::{PyOverflowError, PyTypeError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyByteArray, PyBytes, PyDict, PyInt, PyString};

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

/// 値の取り出しの結果。取り出しが型を受けなかった誤り (TypeError) だけを
/// `{name} must be {expected}, not {型}` の TypeError にし、ほかの誤り (`__index__`、
/// `__fspath__`、`__iter__` が投げた例外など) はそのまま返す。
///
/// 取り出しが成功したかどうかで型を決めると、型の合った値の誤りまで TypeError になる。型の
/// 誤りは、取り出しが投げた TypeError で見分ける。
pub(crate) fn type_checked<T, E: Into<PyErr>>(
    result: Result<T, E>,
    v: &Bound<'_, PyAny>,
    name: &str,
    expected: &str,
) -> PyResult<T> {
    result.map_err(|e| {
        let e = e.into();
        if e.is_instance_of::<PyTypeError>(v.py()) {
            type_error(name, expected, v)
        } else {
            e
        }
    })
}

/// 整数の引数の値。`__index__` が返した Python の int で、大きさに制限は無い。
pub(crate) struct Int<'py>(Bound<'py, PyInt>);

impl Int<'_> {
    /// `T` に入る値なら、その値。入らなければ `None`。
    pub(crate) fn get<T: TryFrom<i128>>(&self) -> PyResult<Option<T>> {
        match self.0.extract::<i128>() {
            Ok(n) => Ok(T::try_from(n).ok()),
            // i128 に入らない値は、どの T にも入らない
            Err(e) if e.is_instance_of::<PyOverflowError>(self.0.py()) => Ok(None),
            Err(e) => Err(e),
        }
    }
}

/// 誤りの文に書く 10 進表記 (Python の str と同じ)。
impl fmt::Display for Int<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0.str() {
            Ok(s) => f.write_str(&s.to_string_lossy()),
            // 桁が sys.get_int_max_str_digits() を超える値は、Python が 10 進に直さない
            Err(_) => f.write_str("an int with too many digits to show"),
        }
    }
}

/// 整数の引数: `__index__` を持つ値 (int、numpy の整数など)。bool は受けない。値の大きさは
/// 見ない (範囲は [`Int::get`] で確かめる)。`__index__` を持たない値は
/// `{name} must be {expected}, not {型}` の TypeError。
pub(crate) fn int<'py>(v: &Bound<'py, PyAny>, name: &str, expected: &str) -> PyResult<Int<'py>> {
    if v.is_instance_of::<PyBool>() {
        return Err(type_error(name, expected, v));
    }
    // operator.index と同じ。i128 などへの取り出しと違って大きさに上限が無いので、範囲の外の
    // 値でも型の誤りにならない
    // SAFETY: `v` は生きているオブジェクト。PyNumber_Index は新しい参照を返すか、例外を立てて
    // NULL を返す
    let n = unsafe { Bound::from_owned_ptr_or_err(v.py(), ffi::PyNumber_Index(v.as_ptr())) };
    let n = type_checked(n, v, name, expected)?;
    // PyNumber_Index は int を返す (3.10 から、int のサブクラスではなく int そのもの)
    Ok(Int(n.cast_into::<PyInt>()?))
}

/// 整数として受ける値の説明 (型の誤りの文に書く)。
const AN_INT: &str = "an int";

/// 型に入らない整数は、どんな大きさでも
/// `{name} must be between {min} and {max} (got {値})` の InvalidArgumentError。`expected` は
/// 型の誤りの文に書く、受ける値の説明 (整数のほかの型も受ける引数では、それも書く)。
/// `min` と `max` は誤りの文にだけ使う。型に入った値は、操作ごとに検査する。
pub(crate) fn int_in<T: TryFrom<i128> + fmt::Display>(
    v: &Bound<'_, PyAny>,
    name: &str,
    expected: &str,
    min: T,
    max: T,
) -> PyResult<T> {
    let n = int(v, name, expected)?;
    n.get()?.ok_or_else(|| {
        errors::invalid(
            v.py(),
            format!("{name} must be between {min} and {max} (got {n})"),
        )
    })
}

/// 操作の宣言に範囲がある整数の変換。
pub(crate) fn integer<T: TryFrom<i128> + fmt::Display>(
    min: T,
    max: T,
) -> impl FnOnce(&Bound<'_, PyAny>, &str) -> PyResult<T> {
    move |v, name| int_in(v, name, AN_INT, min, max)
}

pub(crate) fn u8(v: &Bound<'_, PyAny>, name: &str) -> PyResult<u8> {
    int_in(v, name, AN_INT, u8::MIN, u8::MAX)
}

pub(crate) fn u32(v: &Bound<'_, PyAny>, name: &str) -> PyResult<u32> {
    int_in(v, name, AN_INT, u32::MIN, u32::MAX)
}

pub(crate) fn u64(v: &Bound<'_, PyAny>, name: &str) -> PyResult<u64> {
    int_in(v, name, AN_INT, u64::MIN, u64::MAX)
}

pub(crate) fn usize(v: &Bound<'_, PyAny>, name: &str) -> PyResult<usize> {
    int_in(v, name, AN_INT, usize::MIN, usize::MAX)
}

pub(crate) fn i32(v: &Bound<'_, PyAny>, name: &str) -> PyResult<i32> {
    int_in(v, name, AN_INT, i32::MIN, i32::MAX)
}

/// 真偽値 (bool と numpy.bool_)。
pub(crate) fn boolean(v: &Bound<'_, PyAny>, name: &str) -> PyResult<bool> {
    v.extract::<bool>()
        .map_err(|_| type_error(name, "a bool", v))
}

/// 数。
pub(crate) fn f64(v: &Bound<'_, PyAny>, name: &str) -> PyResult<f64> {
    number(v, name, "a number")
}

/// 数 (f32 の引数)。f64 で読んでから f32 にする。f32 で無限大になる有限の値は、float に入らない
/// 値と同じく `{name} is out of range` の InvalidArgumentError (無限大と NaN は、そのまま値の検査に
/// 渡す)。
pub(crate) fn f32(v: &Bound<'_, PyAny>, name: &str) -> PyResult<f32> {
    let x = f64(v, name)?;
    let narrowed = x as f32;
    if narrowed.is_infinite() && x.is_finite() {
        return Err(errors::invalid(v.py(), format!("{name} is out of range")));
    }
    Ok(narrowed)
}

/// 数: float と、`__float__` か `__index__` を持つ値 (int、numpy の数、Decimal など)。
/// bool、numpy.bool_、str は受けない。float に入らない大きさの値は `{name} is out of range` の
/// InvalidArgumentError。`expected` は型の誤りの文に書く、受ける値の説明。
fn number(v: &Bound<'_, PyAny>, name: &str, expected: &str) -> PyResult<f64> {
    // numpy.bool_ は bool を継承せず __float__ を持つので、boolean と同じ判定で除く。
    if v.extract::<bool>().is_ok() || v.is_instance_of::<PyString>() {
        return Err(type_error(name, expected, v));
    }
    let py = v.py();
    let x = v.extract::<f64>().map_err(|e| {
        if e.is_instance_of::<PyOverflowError>(py) {
            errors::invalid(py, format!("{name} is out of range"))
        } else {
            e
        }
    });
    type_checked(x, v, name, expected)
}

/// 列の要素。文字列とバイト列は列として受けない。
pub(crate) fn items<'py>(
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
    let iter = type_checked(v.try_iter(), v, name, expected)?;
    iter.collect()
}

/// 0 以上 2^64 未満の整数の列の列 (`Histogram` の counts)。誤りの文には、どの要素か
/// (`counts[1][3]`) を書く。
pub(crate) fn u64_lists(v: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<Vec<u64>>> {
    items(v, name, "a sequence of sequences of ints")?
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let row_name = format!("{name}[{i}]");
            items(row, &row_name, "a sequence of ints")?
                .iter()
                .enumerate()
                .map(|(j, x)| u64(x, &format!("{row_name}[{j}]")))
                .collect()
        })
        .collect()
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
    int_in(v, name, "a str or an int", u8::MIN, u8::MAX).map(Channels::Mask)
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
    } else {
        number(v, name, "a number of seconds or a datetime.timedelta")?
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
    type_checked(v.extract::<String>(), v, name, "a color name")
}

pub(crate) fn pixel_point(v: &Bound<'_, PyAny>, name: &str) -> PyResult<(u64, u64)> {
    let parts = items(v, name, "an (x, y) pair")?;
    let [x, y] = parts.as_slice() else {
        return Err(errors::invalid(
            v.py(),
            format!("{name} must have 2 values (x, y)"),
        ));
    };
    Ok((u64(x, name)?, u64(y, name)?))
}

pub(crate) fn sample_rect(v: &Bound<'_, PyAny>, name: &str) -> PyResult<(i32, i32, i32, i32)> {
    let parts = items(v, name, "a Rect or an (x, y, width, height) tuple")?;
    let [x, y, width, height] = parts.as_slice() else {
        return Err(errors::invalid(
            v.py(),
            format!("{name} must have 4 values"),
        ));
    };
    Ok((
        i32(x, name)?,
        i32(y, name)?,
        i32(width, name)?,
        i32(height, name)?,
    ))
}

pub(crate) fn rgb8(v: &Bound<'_, PyAny>, name: &str) -> PyResult<[u8; 3]> {
    let components = items(v, name, "an RGB triple")?;
    let [r, g, b] = components.as_slice() else {
        return Err(errors::invalid(
            v.py(),
            format!("{name} must have 3 channels"),
        ));
    };
    Ok([u8(r, name)?, u8(g, name)?, u8(b, name)?])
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
            let rgb = rgb8(&value, &format!("{name}[{label:?}]"))?;
            Ok((label, rgb))
        })
        .collect()
}

/// ファイルのパス: str か os.PathLike。
pub(crate) fn path(v: &Bound<'_, PyAny>, name: &str) -> PyResult<PathBuf> {
    type_checked(v.extract::<PathBuf>(), v, name, "a str or os.PathLike")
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

/// 文字列 (str だけを受ける)。
pub(crate) fn string(v: &Bound<'_, PyAny>, name: &str) -> PyResult<String> {
    choice(v, name).map(std::borrow::Cow::into_owned)
}

/// 未知の名前の InvalidArgumentError。
pub(crate) fn unknown_choice(py: Python<'_>, name: &str, got: &str, choices: &[&str]) -> PyErr {
    let list: Vec<String> = choices.iter().map(|c| format!("{c:?}")).collect();
    errors::invalid(
        py,
        format!("{name} must be one of {} (got {got:?})", list.join(", ")),
    )
}
