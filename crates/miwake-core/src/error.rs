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
    /// 期限 ([`crate::Execution`] の `deadline`) になった。
    #[error("time limit exceeded")]
    TimeLimit,
    /// 呼び出し側から中断された (Python の KeyboardInterrupt、Ruby の Thread#raise など)。
    #[error("cancelled")]
    Cancelled,
    /// 内部の不具合。言語の境界で捕まえたパニックもこれになる。
    #[error("internal error: {0}")]
    Internal(String),
    /// 別のエラーに、起きた場所 (Pipeline の `ops[2].resize` など) を添えたもの。
    /// [`Error::with_context`] で作る。
    ///
    /// 種類 ([`Error::kind`]) は元のエラーのまま。文は `場所: 元のエラーの文` で、元のエラーの文を
    /// 含むので、[`std::error::Error::source`] には元のエラーを返さない (原因の連なりを表示する
    /// ときに、同じ文が 2 度出ないように)。元のエラーは `error` で取り出せる。
    #[error("{context}: {error}")]
    Context {
        /// 起きた場所。
        context: String,
        /// 元のエラー。
        error: Box<Error>,
    },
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

impl ErrorKind {
    /// 名前 (`invalid_argument` / `unsupported_format` / `decode` / `encode` / `limit_exceeded` /
    /// `io` / `time_limit` / `cancelled` / `internal`)。
    ///
    /// コマンドのエラーの表示と、言語の間の適合試験の期待値に現れる。
    pub const fn name(self) -> &'static str {
        match self {
            ErrorKind::InvalidArgument => "invalid_argument",
            ErrorKind::UnsupportedFormat => "unsupported_format",
            ErrorKind::Decode => "decode",
            ErrorKind::Encode => "encode",
            ErrorKind::LimitExceeded => "limit_exceeded",
            ErrorKind::Io => "io",
            ErrorKind::TimeLimit => "time_limit",
            ErrorKind::Cancelled => "cancelled",
            ErrorKind::Internal => "internal",
        }
    }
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
            Error::Context { error, .. } => error.kind(),
        }
    }

    /// 起きた場所 `context` を添えたエラーにする。種類は変えない。
    ///
    /// ```
    /// use miwake_core::{Error, ErrorKind};
    ///
    /// let e = Error::invalid("width must be positive").with_context("ops[2].resize");
    /// assert_eq!(e.kind(), ErrorKind::InvalidArgument);
    /// assert_eq!(e.to_string(), "ops[2].resize: width must be positive");
    /// ```
    pub fn with_context(self, context: impl Into<String>) -> Error {
        Error::Context {
            context: context.into(),
            error: Box::new(self),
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

#[cfg(test)]
mod tests {
    use std::error::Error as _;

    use super::*;

    #[test]
    fn context_keeps_the_kind_and_the_inner_error() {
        let io = std::io::Error::new(std::io::ErrorKind::NotFound, "a.png: not found");
        let e = Error::from(io).with_context("ops[0].open");
        assert_eq!(e.kind(), ErrorKind::Io);
        assert_eq!(e.to_string(), "ops[0].open: a.png: not found");
        // 文に元のエラーを含むので、原因としては返さない
        assert!(e.source().is_none());
        let Error::Context { context, error } = &e else {
            panic!("{e:?}");
        };
        assert_eq!(context, "ops[0].open");
        assert!(matches!(**error, Error::Io(_)));

        let nested = Error::TimeLimit.with_context("b").with_context("a");
        assert_eq!(nested.kind(), ErrorKind::TimeLimit);
        assert_eq!(nested.to_string(), "a: b: time limit exceeded");
    }
}
