//! 1 枚の画像から文字を読み、読む順にテキストまたは JSON で出力する。

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::process::ExitCode;

use crate::ocr_json;
use clap::{Arg, ArgAction, ArgMatches, Command, value_parser};
use miwake::ocr::{Charset, DEFAULT_MODEL_FILE, Engine, Mode, Options};

use crate::report::Failure;
use crate::{input, report};

pub(crate) fn command() -> Command {
    Command::new("recognize")
        .about("Read text lines from an image using an OCR model")
        .arg(
            Arg::new("image")
                .required(true)
                .value_name("IMAGE")
                .value_parser(value_parser!(PathBuf))
                .help("Input image (- for standard input)"),
        )
        .arg(
            Arg::new("model-dir")
                .long("model-dir")
                .value_name("DIR")
                .value_parser(value_parser!(PathBuf))
                .help(format!(
                    "Directory containing {DEFAULT_MODEL_FILE} (default: MIWAKE_MODEL_DIR or the user data directory)"
                )),
        )
        .arg(
            Arg::new("format")
                .long("format")
                .value_parser(["text", "json"])
                .help("Output format (default: text)"),
        )
        .arg(
            Arg::new("threads")
                .long("threads")
                .value_parser(value_parser!(NonZeroUsize))
                .help("Number of worker threads"),
        )
        .arg(
            Arg::new("mode")
                .long("mode")
                .value_parser(["auto", "accurate"])
                .default_value("auto"),
        )
        .arg(
            Arg::new("charset")
                .long("charset")
                .value_parser(["full", "jis"])
                .default_value("full"),
        )
        .arg(
            Arg::new("ruby")
                .long("ruby")
                .action(ArgAction::SetTrue)
                .help("Separate ruby annotations from the main text"),
        )
}

/// `--format json` で、結果とエラーを JSON で書くように指定したか。clap がコマンドラインを
/// 読めた後の値で決める。
pub(crate) fn wants_json(args: &ArgMatches) -> bool {
    args.get_one::<String>("format")
        .is_some_and(|format| format == "json")
}

pub(crate) fn run(args: &ArgMatches, json_output: bool) -> Result<ExitCode, Failure> {
    let mut opts = Options {
        mode: Mode::parse(args.get_one::<String>("mode").expect("default"))?,
        charset: Charset::parse(args.get_one::<String>("charset").expect("default"))?,
        ruby_separation: args.get_flag("ruby"),
        ..Options::default()
    };
    if let Some(n) = args.get_one::<NonZeroUsize>("threads") {
        miwake_core::parallel::set_threads(n.get())?;
        if n.get() == 1 {
            opts.execution.parallelism = miwake_core::Parallelism::Serial;
        }
    }
    let image = input::image(args.get_one::<PathBuf>("image").expect("required"))?;
    let engine = match args.get_one::<PathBuf>("model-dir") {
        Some(dir) => Engine::open(dir.join(DEFAULT_MODEL_FILE))?,
        None => Engine::load_default()?,
    };
    let page = engine.recognize(&image, &opts)?;
    if json_output {
        report::print_json(&ocr_json::document(&page))?;
    } else if !page.lines.is_empty() {
        report::print(&format!("{}\n", page.full_text()))?;
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `--format json` だけを見る (`--json` は main が見る)。
    #[test]
    fn json_by_format() {
        let wants = |args: &[&str]| {
            let line = [&["miwake", "recognize", "in.png"][..], args].concat();
            let m = crate::command()
                .try_get_matches_from(line)
                .unwrap_or_else(|e| panic!("{args:?}: {e}"));
            wants_json(m.subcommand_matches("recognize").unwrap())
        };
        assert!(wants(&["--format", "json"]));
        assert!(wants(&["--format=json"]));
        assert!(!wants(&["--format", "text"]));
        assert!(!wants(&[]));
        assert!(!wants(&["--json"]));
    }
}
