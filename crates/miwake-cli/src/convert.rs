//! `miwake convert`: 操作をオプションの順に当てて、画像を書き出す。
//!
//! 操作のオプション 1 つを Pipeline の JSON (版 1) の操作 1 つにして、`Pipeline::from_json` で
//! 操作を作る。省略した値の既定値と値の検査は Pipeline の JSON と同じで、当てる関数
//! (`Op::apply`) は即時のメソッドと同じ。

use std::fmt::Write as _;
use std::io::IsTerminal as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::error::ErrorKind as ClapKind;
use clap::{Arg, ArgAction, ArgMatches, Command, value_parser};
use miwake::codec::FileFormat;
use miwake::{Error, Image, ImageExt as _, Op, Pipeline, Result};
use serde::Serialize;
use serde_json::value::RawValue;

use crate::input;
use crate::options::{self, OPS, OUTPUT};
use crate::report::{self, Failure};
use crate::syntax::{OpOption, OpValue};

/// コマンドの定義。
pub(crate) fn command() -> Command {
    let mut cmd = Command::new("convert")
        .about("Apply operations in the order they are given, and write the image")
        .long_about(
            "Read INPUT, apply the operation options in the order they appear on the command \
             line, and write OUTPUT. Each operation option is one operation of pipeline JSON \
             version 1 with the same defaults, and the result is the same as calling the methods \
             of miwake::ImageExt in the same order.\n\n\
             A value is items separated by commas, in the order listed for each option, or \
             name=value: --crop 100,80,640,360, --levels 0.05,0.95,1.2, --resize 320x, \
             --levels gamma=1.2. Options shown as --name[=VALUE] can be given without a value, \
             and take a value only after = (--gray, --gray=bt709).",
        )
        .arg(
            Arg::new("input")
                .value_name("INPUT")
                .required(true)
                .value_parser(value_parser!(PathBuf))
                .help("Image to read (- for standard input)"),
        )
        .arg(
            Arg::new("output")
                .value_name("OUTPUT")
                .required(true)
                .value_parser(value_parser!(PathBuf))
                .help("File to write (- for standard output, with --format)"),
        )
        .next_help_heading("Operations")
        .arg(
            Arg::new("pipeline")
                .long("pipeline")
                .value_name("FILE")
                .action(ArgAction::Append)
                .num_args(1)
                .value_parser(value_parser!(PathBuf))
                .help("Apply the operations of a pipeline JSON file (version 1) at this place"),
        );
    for o in OPS {
        cmd = cmd.arg(o.arg());
    }
    cmd = cmd.next_help_heading("Output");
    for s in OUTPUT {
        cmd = cmd.arg(s.arg());
    }
    cmd
}

/// 当てる操作 1 つと、エラーの文に添える場所 (`--resize 320x`)。
struct Step {
    at: String,
    op: Op,
}

/// `--json` のときに書く結果。キーはフィールドの順に書く。
#[derive(Serialize)]
struct Summary<'a> {
    input: &'a str,
    output: &'a str,
    format: &'static str,
    width: u32,
    height: u32,
    layout: &'static str,
    sample: &'static str,
    /// 当てた操作。`Pipeline::to_json` の JSON (版 1) を、数の綴りも含めてそのまま書く。
    pipeline: &'a RawValue,
}

/// 実行する。
pub(crate) fn run(m: &ArgMatches, json: bool) -> std::result::Result<ExitCode, Failure> {
    let input_path: &PathBuf = m.get_one("input").expect("clap requires it");
    let output: &PathBuf = m.get_one("output").expect("clap requires it");
    let pipelines = m.get_many::<PathBuf>("pipeline").into_iter().flatten();
    input::only_one_stdin(
        "convert",
        std::iter::once(input_path)
            .chain(pipelines)
            .map(PathBuf::as_path),
    )?;
    let (format, encode, sync_new_file) = options::save(m)?;
    let format = output_format(output, format, json)?;
    // 値の誤りは、画像を読む前に見つける
    let steps = steps(m)?;

    let img = apply(&steps, input::image(input_path)?)?;
    if input::is_std(output) {
        let bytes = img
            .encode_with(format, &encode)
            .map_err(|e| e.with_context("standard output"))?;
        report::print_bytes(&bytes)?;
    } else {
        img.save_with_sync(output, Some(format), &encode, sync_new_file)
            .map_err(|e| match e {
                // ファイルの入出力エラーには保存先が付いている。
                Error::Io(_) => e,
                _ => e.with_context(output.display().to_string()),
            })?;
    }

    // 要約は画像を書けた後に作る (書けなければ要約は書かない)
    if json {
        let ops: Pipeline = steps.into_iter().map(|s| s.op).collect();
        let ops_json = ops.to_json()?;
        let pipeline = serde_json::from_str::<&RawValue>(&ops_json)
            .map_err(|e| Error::internal(format!("cannot write JSON: {e}")))?;
        report::print_json(&Summary {
            input: &input_path.to_string_lossy(),
            output: &output.to_string_lossy(),
            format: format.name(),
            width: img.width(),
            height: img.height(),
            layout: img.layout().name(),
            sample: img.sample_type().name(),
            pipeline,
        })?;
    }
    Ok(ExitCode::SUCCESS)
}

/// 書き出す形式。`--format` か、出力のファイル名の拡張子で決める。
fn output_format(
    output: &Path,
    format: Option<FileFormat>,
    json: bool,
) -> std::result::Result<FileFormat, Failure> {
    if input::is_std(output) {
        if json {
            return Err(report::usage_error(
                "convert",
                ClapKind::ArgumentConflict,
                "--json cannot be used when the image is written to standard output (-)",
            ));
        }
        let Some(format) = format else {
            return Err(report::usage_error(
                "convert",
                ClapKind::MissingRequiredArgument,
                "writing the image to standard output (-) needs --format",
            ));
        };
        if std::io::stdout().is_terminal() {
            return Err(report::usage_error(
                "convert",
                ClapKind::ValueValidation,
                "standard output is a terminal; redirect it to a file or a pipe, or give a file \
                 name for the output",
            ));
        }
        return Ok(format);
    }
    format
        .or_else(|| FileFormat::from_path(output))
        .ok_or_else(|| {
            Failure::Error(Error::unsupported(format!(
                "cannot tell the image format from the file name {} (expected .png, .jpg, .webp \
                 or .bmp); give --format",
                output.display()
            )))
        })
}

/// 操作のオプションと `--pipeline` を、コマンドラインの順に操作の列にする。
fn steps(m: &ArgMatches) -> Result<Vec<Step>> {
    /// 操作の出どころ。
    enum Source<'a> {
        Option(&'static OpOption, &'a OpValue),
        Pipeline(&'a Path),
    }

    // (コマンドラインの位置, 出どころ)。オプションは 1 回ごとに値を 1 つ持つ
    let mut found: Vec<(usize, Source<'_>)> = Vec::new();
    for o in OPS {
        if let (Some(at), Some(values)) = (m.indices_of(o.op), m.get_many::<OpValue>(o.op)) {
            debug_assert_eq!(at.len(), values.len(), "--{}", o.long);
            found.extend(at.zip(values).map(|(i, v)| (i, Source::Option(o, v))));
        }
    }
    if let (Some(at), Some(files)) = (m.indices_of("pipeline"), m.get_many::<PathBuf>("pipeline")) {
        debug_assert_eq!(at.len(), files.len());
        found.extend(
            at.zip(files)
                .map(|(i, f)| (i, Source::Pipeline(f.as_path()))),
        );
    }
    found.sort_by_key(|&(i, _)| i);

    let mut steps = Vec::new();
    for (_, source) in found {
        match source {
            Source::Option(o, v) => {
                let at = o.label(&v.text);
                let op = op(o, v).map_err(|e| e.with_context(at.as_str()))?;
                steps.push(Step { at, op });
            }
            Source::Pipeline(path) => {
                let at = format!("--pipeline {}", path.display());
                let bytes =
                    input::read_raw(path).map_err(|e| Error::from(e).with_context(at.as_str()))?;
                let bytes = input::json_bytes(&bytes).map_err(|e| e.with_context(at.as_str()))?;
                let text = std::str::from_utf8(bytes).map_err(|_| {
                    Error::invalid("a pipeline file must be UTF-8 text").with_context(at.as_str())
                })?;
                let pipeline =
                    Pipeline::from_json(text).map_err(|e| e.with_context(at.as_str()))?;
                for (i, op) in pipeline.into_ops().into_iter().enumerate() {
                    steps.push(Step {
                        at: format!("{at}: ops[{i}].{}", op.name()),
                        op,
                    });
                }
            }
        }
    }
    Ok(steps)
}

/// 操作を順に当てる。エラーには操作の場所を添える。
fn apply(steps: &[Step], mut img: Image) -> Result<Image> {
    for step in steps {
        img = step
            .op
            .apply(&img)
            .map_err(|e| e.with_context(step.at.as_str()))?;
    }
    Ok(img)
}

/// 操作のオプションの値から、Pipeline の JSON (版 1) を通して操作を作る。省略した param は JSON
/// の既定値になり、値の検査 (resize の 0 など) は `Pipeline::from_json` がする。
fn op(o: &OpOption, v: &OpValue) -> Result<Op> {
    let quote = |s: &str| serde_json::Value::from(s).to_string();
    let mut text = format!("{{\"version\":1,\"ops\":[{{\"op\":{}", quote(o.op));
    for (p, value) in o.params.iter().zip(&v.values) {
        if let Some(value) = value {
            write!(text, ",{}:{}", quote(p.name), value.to_json()).unwrap();
        }
    }
    text.push_str("}]}");
    // 場所はオプションで示すので、`Pipeline::from_json` が添えた `ops[0].resize` は外す
    let mut ops = Pipeline::from_json(&text)
        .map_err(|e| match e {
            Error::Context { error, .. } => *error,
            e => e,
        })?
        .into_ops();
    match (ops.pop(), ops.is_empty()) {
        (Some(op), true) => Ok(op),
        _ => Err(Error::internal(format!("{text} is not one operation"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// convert のコマンドラインを読む。
    fn parse(args: &[&str]) -> ArgMatches {
        let argv = ["miwake", "convert", "in.png", "out.png"]
            .iter()
            .chain(args)
            .copied();
        let m = crate::command()
            .try_get_matches_from(argv)
            .unwrap_or_else(|e| panic!("{args:?}: {e}"));
        m.subcommand_matches("convert").unwrap().clone()
    }

    fn ops(args: &[&str]) -> Vec<Op> {
        steps(&parse(args))
            .unwrap_or_else(|e| panic!("{args:?}: {e}"))
            .into_iter()
            .map(|s| s.op)
            .collect()
    }

    fn json_ops(json: &str) -> Vec<Op> {
        Pipeline::from_json(&format!("{{\"version\":1,\"ops\":[{json}]}}"))
            .unwrap_or_else(|e| panic!("{json}: {e}"))
            .into_ops()
    }

    #[test]
    fn examples_give_the_operations_of_their_json() {
        assert!(!options::EXAMPLES.is_empty());
        for (json, args) in options::EXAMPLES {
            assert_eq!(ops(args), json_ops(json), "{args:?}");
        }
    }

    #[test]
    fn operations_keep_the_command_line_order() {
        assert_eq!(
            ops(&["--rotate90", "1", "--gray", "--rotate90=-1", "--invert"]),
            json_ops(
                r#"{"op":"rotate90","turns":1},{"op":"gray"},{"op":"rotate90","turns":-1},
                   {"op":"invert"}"#
            )
        );
    }

    #[test]
    fn values_by_name_and_defaults() {
        assert_eq!(
            ops(&[
                "--levels",
                "gamma=1.2",
                "--resize",
                "x240,contain",
                "--gray=bt709"
            ]),
            json_ops(
                r#"{"op":"levels","gamma":1.2},{"op":"resize","height":240,"fit":"contain"},
                   {"op":"gray","weights":"bt709"}"#
            )
        );
    }

    #[test]
    fn errors_name_the_option() {
        // 操作を作るときの検査
        let e = steps(&parse(&["--gray", "--resize", "0x"])).err().unwrap();
        assert_eq!(e.kind(), miwake::ErrorKind::InvalidArgument);
        assert_eq!(
            e.to_string(),
            "--resize 0x: resize width and height must be positive (got 0xauto)"
        );
        // 当てるときの検査
        let steps = steps(&parse(&["--gray", "--levels=0.9,0.1"])).unwrap();
        let img = Image::from_fn_u8(4, 3, miwake::Layout::Rgb, |x, y, c| {
            (x + y + c as u32) as u8
        })
        .unwrap();
        let e = apply(&steps, img).err().unwrap();
        assert_eq!(e.kind(), miwake::ErrorKind::InvalidArgument);
        assert!(
            e.to_string()
                .starts_with("--levels 0.9,0.1: levels white point"),
            "{e}"
        );
    }
}
