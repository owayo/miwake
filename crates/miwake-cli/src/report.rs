//! 結果とエラーの書き出し。
//!
//! エラーは標準エラーに 1 件ずつ、人向けなら `error[KIND]: MESSAGE`、`--json` なら
//! `{"error":{"kind":"KIND","message":"MESSAGE"}}` の 1 行で書く。KIND はライブラリのエラーの
//! 種類 (`invalid_argument` など) か、コマンドラインの誤りを表す `usage`。エラーの終了コードは
//! どのコマンドでも 2。

use std::any::Any;
use std::fmt::Display;
use std::io::Write as _;
use std::path::Path;
use std::process::ExitCode;
use std::sync::Mutex;

use clap::error::ErrorKind as ClapKind;
use miwake::{Error, ErrorKind};
use serde::Serialize;

/// エラーの終了コード。
pub(crate) const ERROR: u8 = 2;

/// コマンドの失敗。
#[derive(Debug)]
pub(crate) enum Failure {
    /// コマンドラインの誤り (clap が見つけたものと、コマンドの検査で見つけたもの)。
    Usage(clap::Error),
    /// ライブラリのエラー。
    Error(Error),
    /// 標準出力の読み手が先に閉じた (`| head`)。何も報告せずに終わる (Unix のコマンドが
    /// SIGPIPE で黙って終わるのと同じ)。
    Closed,
}

impl From<Error> for Failure {
    fn from(e: Error) -> Failure {
        Failure::Error(e)
    }
}

/// コマンドの検査で見つけたコマンドラインの誤り。clap のエラーと同じ形 (使い方と `--help` の
/// 案内つき) にする。
pub(crate) fn usage_error(subcommand: &str, kind: ClapKind, message: impl Display) -> Failure {
    let mut cmd = crate::command();
    cmd.build();
    let sub = cmd
        .find_subcommand_mut(subcommand)
        .expect("a subcommand of miwake");
    Failure::Usage(sub.error(kind, message))
}

/// ライブラリのエラーの種類の名前。
pub(crate) fn kind_name(kind: ErrorKind) -> &'static str {
    match kind {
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

/// clap がコマンドラインを受け付けなかったときの報告。`--help` と `--version` は標準出力に
/// 書いて成功で終わる。
pub(crate) fn clap_error(e: &clap::Error, json: bool) -> ExitCode {
    match e.kind() {
        ClapKind::DisplayHelp | ClapKind::DisplayVersion => {
            let _ = e.print();
            ExitCode::SUCCESS
        }
        _ => {
            usage(e, json);
            ExitCode::from(ERROR)
        }
    }
}

/// 失敗を標準エラーに書き、終了コードを返す。読み手が閉じたときは何も書かず、成功で終わる。
pub(crate) fn failure(f: &Failure, json: bool) -> ExitCode {
    match f {
        Failure::Usage(e) => usage(e, json),
        Failure::Error(e) => error(e, None, json),
        Failure::Closed => return ExitCode::SUCCESS,
    }
    ExitCode::from(ERROR)
}

/// 最後のパニックの文と位置。
static LAST_PANIC: Mutex<Option<String>> = Mutex::new(None);

/// パニックを記録する hook を入れる。hook は書き出さない。ライブラリは中で捕まえたパニック
/// (デコーダーのものなど) をエラーにして返すので、報告するのは `main` まで届いたものだけ
/// ([`panicked`])。
pub(crate) fn record_panics() {
    std::panic::set_hook(Box::new(|info| {
        let what = info.payload_as_str().unwrap_or("panic");
        let message = match info.location() {
            Some(at) => format!("panicked at {}:{}: {what}", at.file(), at.line()),
            None => format!("panicked: {what}"),
        };
        if let Ok(mut last) = LAST_PANIC.lock() {
            *last = Some(message);
        }
    }));
}

/// `main` まで届いたパニック (miwake の不具合) を、種類 `internal` のエラーとして報告する。
pub(crate) fn panicked(payload: &(dyn Any + Send), json: bool) -> ExitCode {
    let recorded = LAST_PANIC.lock().ok().and_then(|mut last| last.take());
    let what = recorded.unwrap_or_else(|| {
        let what = payload
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("panic");
        format!("panicked: {what}")
    });
    let message = format!("{what}; this is a bug in miwake");
    if json {
        write_err(&json_error("internal", None, &message));
    } else {
        write_err(&format!("error[internal]: {message}\n"));
    }
    ExitCode::from(ERROR)
}

/// 入力ファイルごとのエラー (`info`)。人向けの文にはファイルの名前を添え、JSON では `path` に
/// 指定したファイル名を入れる。
pub(crate) fn file_error(e: &Error, path: &Path, json: bool) {
    if json {
        error(e, Some(&path.to_string_lossy()), true);
    } else {
        let kind = kind_name(e.kind());
        write_err(&format!(
            "error[{kind}]: {}: {e}\n",
            crate::input::input_name(path)
        ));
    }
}

/// コマンドラインの誤り。clap の文の先頭の `error:` を `error[usage]:` にする。JSON の文は、
/// 使い方の案内を除いた最初の段落。
fn usage(e: &clap::Error, json: bool) {
    let text = e.render().to_string();
    let body = text.strip_prefix("error: ").unwrap_or(&text);
    if json {
        let message = body.split("\n\n").next().unwrap_or(body).trim();
        write_err(&json_error("usage", None, message));
    } else {
        let mut line = format!("error[usage]: {body}");
        if !line.ends_with('\n') {
            line.push('\n');
        }
        write_err(&line);
    }
}

/// ライブラリのエラー。
fn error(e: &Error, path: Option<&str>, json: bool) {
    let kind = kind_name(e.kind());
    if json {
        write_err(&json_error(kind, path, &e.to_string()));
    } else {
        write_err(&format!("error[{kind}]: {e}\n"));
    }
}

/// エラーの JSON の 1 行。
fn json_error(kind: &str, path: Option<&str>, message: &str) -> String {
    #[derive(Serialize)]
    struct Body<'a> {
        kind: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        path: Option<&'a str>,
        message: &'a str,
    }
    #[derive(Serialize)]
    struct Doc<'a> {
        error: Body<'a>,
    }
    let mut line = serde_json::to_string(&Doc {
        error: Body {
            kind,
            path,
            message,
        },
    })
    .expect("strings always serialize");
    line.push('\n');
    line
}

/// 標準エラーに書く。書けなくても続ける (報告する先が無い)。
fn write_err(text: &str) {
    let _ = std::io::stderr().lock().write_all(text.as_bytes());
}

/// 標準出力に書く。
pub(crate) fn print(text: &str) -> Result<(), Failure> {
    print_bytes(text.as_bytes())
}

/// 標準出力にバイト列を書く。読み手が閉じていたら [`Failure::Closed`]。
pub(crate) fn print_bytes(bytes: &[u8]) -> Result<(), Failure> {
    let mut out = std::io::stdout().lock();
    out.write_all(bytes)
        .and_then(|()| out.flush())
        .map_err(|e| match e.kind() {
            std::io::ErrorKind::BrokenPipe => Failure::Closed,
            _ => Failure::Error(Error::from(e).with_context("standard output")),
        })
}

/// 値を 1 行の JSON で標準出力に書く。
pub(crate) fn print_json<T: Serialize>(value: &T) -> Result<(), Failure> {
    let mut text = serde_json::to_string(value)
        .map_err(|e| Failure::Error(Error::internal(format!("cannot write JSON: {e}"))))?;
    text.push('\n');
    print(&text)
}
