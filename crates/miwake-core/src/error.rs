/// miwake のすべての操作が返すエラー。
///
/// 種類は [`ErrorKind`] で取り出せる。Python と Ruby の拡張は、種類ごとに例外のクラスを分ける。
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// 範囲外の引数、画像より大きいテンプレート、分散が 0 のテンプレートと zncc など。
    #[error("{0}")]
    InvalidArgument(String),
    /// 対応していないファイル形式や、画素の形式の組み合わせ。
    #[error("{0}")]
    UnsupportedFormat(String),
    /// 壊れたファイル。
    #[error("{0}")]
    Decode(String),
    /// 書き出せない値。
    #[error("{0}")]
    Encode(String),
    /// 画素数やメモリの上限を超えた。
    #[error("{0}")]
    LimitExceeded(String),
    /// ファイルが開けない、書けない。
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// `deadline` を超えた。
    #[error("time limit exceeded")]
    TimeLimit,
    /// 呼び出し側から中断された (Python の KeyboardInterrupt、Ruby の Thread#raise など)。
    #[error("cancelled")]
    Cancelled,
    /// 内部の不具合。言語の境界で捕まえたパニックもこれになる。
    #[error("internal error: {0}")]
    Internal(String),
}

/// [`Error`] の種類。言語ごとの例外のクラスを選ぶのに使う。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ErrorKind {
    InvalidArgument,
    UnsupportedFormat,
    Decode,
    Encode,
    LimitExceeded,
    Io,
    TimeLimit,
    Cancelled,
    Internal,
}

impl Error {
    /// エラーの種類を返す。
    pub fn kind(&self) -> ErrorKind {
        match self {
            Error::InvalidArgument(_) => ErrorKind::InvalidArgument,
            Error::UnsupportedFormat(_) => ErrorKind::UnsupportedFormat,
            Error::Decode(_) => ErrorKind::Decode,
            Error::Encode(_) => ErrorKind::Encode,
            Error::LimitExceeded(_) => ErrorKind::LimitExceeded,
            Error::Io(_) => ErrorKind::Io,
            Error::TimeLimit => ErrorKind::TimeLimit,
            Error::Cancelled => ErrorKind::Cancelled,
            Error::Internal(_) => ErrorKind::Internal,
        }
    }

    /// [`Error::InvalidArgument`] を作る。
    pub fn invalid(message: impl Into<String>) -> Error {
        Error::InvalidArgument(message.into())
    }

    /// [`Error::UnsupportedFormat`] を作る。
    pub fn unsupported(message: impl Into<String>) -> Error {
        Error::UnsupportedFormat(message.into())
    }

    /// [`Error::Decode`] を作る。
    pub fn decode(message: impl Into<String>) -> Error {
        Error::Decode(message.into())
    }

    /// [`Error::Encode`] を作る。
    pub fn encode(message: impl Into<String>) -> Error {
        Error::Encode(message.into())
    }

    /// [`Error::Internal`] を作る。
    pub fn internal(message: impl Into<String>) -> Error {
        Error::Internal(message.into())
    }
}

/// miwake の `Result`。
pub type Result<T, E = Error> = std::result::Result<T, E>;
