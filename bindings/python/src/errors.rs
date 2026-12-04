//! 例外。基底の `miwake.Error` と、miwake の [`ErrorKind`] ごとのクラス。
//!
//! 種類ごとのクラスは、意味の近い Python の組み込みの例外も継承する
//! (`InvalidArgumentError` は `ValueError`、`IoError` は `OSError` など)。`except ValueError` の
//! ような既存の書き方でも捕まえられ、`except miwake.Error` で miwake の例外だけをまとめて
//! 捕まえられる。
//!
//! `OSError` の errno による組み込みのサブクラスへの振り分け (`FileNotFoundError` など) は、
//! サブクラスには継承されない。そこで `IoError` と組み込みのサブクラスの両方を継承したクラスを
//! `IoError.FileNotFoundError` のように用意し、入出力のエラーの種類で選ぶ。`except
//! FileNotFoundError` でも `except miwake.IoError` でも捕まえられ、pickle もできる (クラスを
//! `miwake.IoError.FileNotFoundError` の名前で引ける)。
//!
//! 組み込みの基底を 2 つ持つクラスは PyO3 の `create_exception!` では作れないので、モジュールの
//! 初期化で `type(name, bases, dict)` を呼んで作る。

use std::any::Any;
use std::io::ErrorKind as IoKind;

use miwake::{Error, ErrorKind};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyTuple, PyType};

/// 種類ごとのクラスの宣言。
struct Class {
    kind: ErrorKind,
    name: &'static str,
    /// 組み込みの基底 (`builtins` の名前)。
    builtin: Option<&'static str>,
    doc: &'static str,
}

/// 種類ごとのクラス (モジュールに足す順)。
const CLASSES: [Class; 9] = [
    Class {
        kind: ErrorKind::InvalidArgument,
        name: "InvalidArgumentError",
        builtin: Some("ValueError"),
        doc: "An argument value is out of range or does not fit the image: a crop rectangle \
              outside the image, a template larger than the image, an unknown name, zncc with a \
              flat template, and so on.",
    },
    Class {
        kind: ErrorKind::UnsupportedFormat,
        name: "UnsupportedFormatError",
        builtin: Some("ValueError"),
        doc: "The file format, or the combination of pixel formats, is not supported.",
    },
    Class {
        kind: ErrorKind::Decode,
        name: "DecodeError",
        builtin: Some("ValueError"),
        doc: "The image file is broken.",
    },
    Class {
        kind: ErrorKind::Encode,
        name: "EncodeError",
        builtin: Some("ValueError"),
        doc: "The image cannot be written in the requested format.",
    },
    Class {
        kind: ErrorKind::LimitExceeded,
        name: "LimitExceededError",
        builtin: Some("ValueError"),
        doc: "The image is larger than the pixel limit (MIWAKE_LIMIT_PIXELS, or `limit_pixels`) \
              or a buffer would be too large.",
    },
    Class {
        kind: ErrorKind::Io,
        name: "IoError",
        builtin: Some("OSError"),
        doc: "A file cannot be read or written. `errno` is set (and `winerror` on Windows when the \
              system gave a code). Missing files and denied access raise the subclasses \
              `IoError.FileNotFoundError`, `IoError.PermissionError` and so on, which are also the \
              built-in exceptions of the same names.",
    },
    Class {
        kind: ErrorKind::TimeLimit,
        name: "TimeLimitError",
        builtin: Some("TimeoutError"),
        doc: "The `deadline` of a search ran out.",
    },
    Class {
        kind: ErrorKind::Cancelled,
        name: "CancelledError",
        builtin: None,
        doc: "The operation was cancelled.",
    },
    Class {
        kind: ErrorKind::Internal,
        name: "InternalError",
        builtin: Some("RuntimeError"),
        doc: "A bug in miwake. A Rust panic is reported as this error too.",
    },
];

/// `IoError` のサブクラス: 入出力のエラーの種類と、合わせて継承する組み込みの例外。
const IO_CLASSES: [(IoKind, &str); 5] = [
    (IoKind::NotFound, "FileNotFoundError"),
    (IoKind::AlreadyExists, "FileExistsError"),
    (IoKind::PermissionDenied, "PermissionError"),
    (IoKind::IsADirectory, "IsADirectoryError"),
    (IoKind::NotADirectory, "NotADirectoryError"),
];

/// 基底のクラスの説明。
const BASE_DOC: &str = "Base class of the errors raised by miwake.\n\nArguments of a wrong type \
                        raise the built-in TypeError instead.";

/// 作ったクラス。
struct Types {
    base: Py<PyType>,
    /// `CLASSES` の順。
    kinds: Vec<Py<PyType>>,
    /// `IO_CLASSES` の順。
    io: Vec<Py<PyType>>,
}

static TYPES: PyOnceLock<Types> = PyOnceLock::new();

fn types(py: Python<'_>) -> PyResult<&Types> {
    TYPES.get_or_try_init(py, || create(py))
}

/// クラスを作る。`__module__` は利用者が import する `miwake` にする。
fn create(py: Python<'_>) -> PyResult<Types> {
    let builtins = py.import("builtins")?;
    let type_ = builtins.getattr("type")?;
    let make = |name: &str,
                qualname: &str,
                bases: Vec<Bound<'_, PyAny>>,
                doc: &str|
     -> PyResult<Py<PyType>> {
        let dict = PyDict::new(py);
        dict.set_item("__module__", "miwake")?;
        dict.set_item("__qualname__", qualname)?;
        dict.set_item("__doc__", doc)?;
        Ok(type_
            .call1((name, PyTuple::new(py, bases)?, dict))?
            .cast_into::<PyType>()?
            .unbind())
    };
    let base = make(
        "Error",
        "Error",
        vec![builtins.getattr("Exception")?],
        BASE_DOC,
    )?;
    let mut kinds = Vec::new();
    for class in &CLASSES {
        let mut bases = vec![base.bind(py).clone().into_any()];
        if let Some(b) = class.builtin {
            bases.push(builtins.getattr(b)?);
        }
        kinds.push(make(class.name, class.name, bases, class.doc)?);
    }
    let io_base = kinds[position(ErrorKind::Io)].bind(py).clone();
    let mut io = Vec::new();
    for (_, name) in IO_CLASSES {
        let qualname = format!("IoError.{name}");
        let doc = format!("A miwake.IoError that is also the built-in {name}.");
        let ty = make(
            name,
            &qualname,
            vec![io_base.clone().into_any(), builtins.getattr(name)?],
            &doc,
        )?;
        io_base.setattr(name, ty.bind(py))?;
        io.push(ty);
    }
    Ok(Types { base, kinds, io })
}

/// クラスをモジュールに足す。
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let types = types(py)?;
    m.add("Error", types.base.bind(py))?;
    for (class, ty) in CLASSES.iter().zip(&types.kinds) {
        m.add(class.name, ty.bind(py))?;
    }
    Ok(())
}

/// 種類のクラスの位置 (`CLASSES` の位置)。
fn position(kind: ErrorKind) -> usize {
    CLASSES
        .iter()
        .position(|c| c.kind == kind)
        .expect("every kind has a class")
}

/// 種類のクラス。
fn class(py: Python<'_>, kind: ErrorKind) -> PyResult<Bound<'_, PyType>> {
    Ok(types(py)?.kinds[position(kind)].bind(py).clone())
}

/// 種類と文から例外を作る。
pub(crate) fn new_err(py: Python<'_>, kind: ErrorKind, message: impl Into<String>) -> PyErr {
    let message = message.into();
    match class(py, kind) {
        Ok(ty) => PyErr::from_type(ty, message),
        Err(e) => e,
    }
}

/// `miwake.InvalidArgumentError`。
pub(crate) fn invalid(py: Python<'_>, message: impl Into<String>) -> PyErr {
    new_err(py, ErrorKind::InvalidArgument, message)
}

/// `miwake.UnsupportedFormatError`。
pub(crate) fn unsupported(py: Python<'_>, message: impl Into<String>) -> PyErr {
    new_err(py, ErrorKind::UnsupportedFormat, message)
}

/// miwake のエラーを例外にする。文は Rust のエラーの文 (Pipeline の位置などを含む)。
pub(crate) fn to_py(py: Python<'_>, e: Error) -> PyErr {
    match io_inner(&e) {
        Some(io) => io_error(py, io, &e.to_string()),
        None => new_err(py, e.kind(), e.to_string()),
    }
}

/// エラーの中の `std::io::Error` (場所を添えたエラーの中も見る)。
fn io_inner(e: &Error) -> Option<&std::io::Error> {
    match e {
        Error::Io(io) => Some(io),
        Error::Context { error, .. } => io_inner(error),
        _ => None,
    }
}

/// 入出力のエラー。組み込みの OSError と同じ形で引数を渡して `errno` を設定する。
fn io_error(py: Python<'_>, io: &std::io::Error, message: &str) -> PyErr {
    let result = (|| -> PyResult<PyErr> {
        let types = types(py)?;
        let ty = match IO_CLASSES.iter().position(|(k, _)| *k == io.kind()) {
            Some(i) => types.io[i].bind(py).clone(),
            None => types.kinds[position(ErrorKind::Io)].bind(py).clone(),
        };
        #[cfg(windows)]
        if let Some(code) = io.raw_os_error() {
            // winerror を渡すと、Python が errno を winerror から決める
            let args = (0, message, py.None(), code).into_pyobject(py)?.unbind();
            return Ok(PyErr::from_type(ty, args));
        }
        #[cfg(not(windows))]
        if let Some(code) = io.raw_os_error() {
            let args = (code, message).into_pyobject(py)?.unbind();
            return Ok(PyErr::from_type(ty, args));
        }
        Ok(match errno_of(py, io.kind()) {
            Some(errno) => PyErr::from_type(ty, (errno, message).into_pyobject(py)?.unbind()),
            None => PyErr::from_type(ty, message.to_string()),
        })
    })();
    result.unwrap_or_else(|e| e)
}

/// 入出力のエラーの種類に当たる errno (Python の `errno` モジュールの値)。
fn errno_of(py: Python<'_>, kind: IoKind) -> Option<i32> {
    let name = match kind {
        IoKind::NotFound => "ENOENT",
        IoKind::PermissionDenied => "EACCES",
        IoKind::AlreadyExists => "EEXIST",
        IoKind::IsADirectory => "EISDIR",
        IoKind::NotADirectory => "ENOTDIR",
        IoKind::DirectoryNotEmpty => "ENOTEMPTY",
        IoKind::ReadOnlyFilesystem => "EROFS",
        IoKind::StorageFull => "ENOSPC",
        IoKind::FileTooLarge => "EFBIG",
        IoKind::InvalidFilename => "ENAMETOOLONG",
        IoKind::Interrupted => "EINTR",
        IoKind::WouldBlock => "EAGAIN",
        IoKind::TimedOut => "ETIMEDOUT",
        IoKind::BrokenPipe => "EPIPE",
        IoKind::InvalidInput => "EINVAL",
        _ => return None,
    };
    py.import("errno").ok()?.getattr(name).ok()?.extract().ok()
}

/// 捕まえたパニックを `miwake.InternalError` にする。
pub(crate) fn from_panic(py: Python<'_>, payload: Box<dyn Any + Send>) -> PyErr {
    let what = if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_string()
    };
    let message = format!("internal error: panic: {what}");
    match class(py, ErrorKind::Internal) {
        Ok(ty) => PyErr::from_type(ty, message),
        Err(_) => PyRuntimeError::new_err(message),
    }
}
