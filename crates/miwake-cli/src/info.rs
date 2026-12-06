//! `miwake info`: 画像ファイルを復号せずに調べ、形式、大きさ、チャネルの並びなどを表示する。
//!
//! 読めないファイルは標準エラーに書いて、残りのファイルを続ける。そのときの終了コードは 2。

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::error::ErrorKind as ClapKind;
use clap::{Arg, ArgAction, ArgMatches, Command, value_parser};
use miwake::codec::ImageInfo;
use miwake::{Error, Result};
use serde::Serialize;

use crate::input;
use crate::report::{self, ERROR, Failure};

/// コマンドの定義。
pub(crate) fn command() -> Command {
    Command::new("info")
        .about("Show the format, size and channel layout of image files")
        .long_about(
            "Inspect image files without decoding the pixels (each file is read whole) and show \
             the format, the size stored in the file (before the EXIF orientation is applied), \
             the channel layout and sample type that reading the file gives, the EXIF orientation \
             and whether the file has an ICC profile.",
        )
        .arg(
            Arg::new("files")
                .value_name("FILE")
                .required(true)
                .num_args(1..)
                .action(ArgAction::Append)
                .value_parser(value_parser!(PathBuf))
                .help("Image files (- for standard input)"),
        )
}

/// ファイル 1 つの情報 (`--json`)。
#[derive(Serialize)]
struct InfoJson<'a> {
    path: &'a str,
    format: &'static str,
    width: u32,
    height: u32,
    layout: &'static str,
    sample: &'static str,
    orientation: u8,
    icc: bool,
}

/// 実行する。
pub(crate) fn run(m: &ArgMatches, json: bool) -> std::result::Result<ExitCode, Failure> {
    let files: Vec<&PathBuf> = m.get_many("files").expect("clap requires it").collect();
    if input::stdin_twice(files.iter().map(|p| p.as_path())) {
        return Err(report::usage_error(
            "info",
            ClapKind::ArgumentConflict,
            "only one input can be - (standard input)",
        ));
    }

    let mut failed = false;
    let mut found: Vec<(String, ImageInfo)> = Vec::new();
    for path in files {
        let info = match probe(path) {
            Ok(info) => info,
            Err(e) => {
                report::file_error(&e, path, json);
                failed = true;
                continue;
            }
        };
        if json {
            found.push((path.to_string_lossy().into_owned(), info));
            continue;
        }
        let mut line = String::new();
        writeln!(
            line,
            "{}: format={} width={} height={} layout={} sample={} orientation={} icc={}",
            input::input_name(path),
            info.format.name(),
            info.width,
            info.height,
            info.layout.name(),
            info.sample.name(),
            info.orientation,
            info.has_icc
        )
        .unwrap();
        match report::print(&line) {
            Ok(()) => {}
            // 読み手が閉じたら、そこまでの結果で終わる
            Err(Failure::Closed) => break,
            Err(f) => return Err(f),
        }
    }

    if json {
        let list: Vec<InfoJson<'_>> = found
            .iter()
            .map(|(path, info)| InfoJson {
                path,
                format: info.format.name(),
                width: info.width,
                height: info.height,
                layout: info.layout.name(),
                sample: info.sample.name(),
                orientation: info.orientation,
                icc: info.has_icc,
            })
            .collect();
        match report::print_json(&list) {
            Ok(()) | Err(Failure::Closed) => {}
            Err(f) => return Err(f),
        }
    }
    Ok(if failed {
        ExitCode::from(ERROR)
    } else {
        ExitCode::SUCCESS
    })
}

/// ファイルを丸ごと読んで調べる (画素は復号しない)。エラーにファイルの名前は添えない
/// (報告するときに添える)。
fn probe(path: &Path) -> Result<ImageInfo> {
    let bytes = input::read_raw(path).map_err(Error::from)?;
    miwake::probe(&bytes)
}
