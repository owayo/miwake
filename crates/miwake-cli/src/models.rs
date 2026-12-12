//! OCR モデルのインストール。

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Arg, ArgMatches, Command, value_parser};

use crate::report::{self, Failure};

pub(crate) fn command() -> Command {
    Command::new("models")
        .about("Manage OCR models")
        .subcommand_required(true)
        .subcommand(
            Command::new("install")
                .about("Download and verify the OCR models for this version of miwake")
                .arg(
                    Arg::new("model-dir")
                        .long("model-dir")
                        .value_name("DIR")
                        .value_parser(value_parser!(PathBuf))
                        .help(
                            "Install in DIR (default: MIWAKE_MODEL_DIR or the user data directory)",
                        ),
                ),
        )
}

pub(crate) fn run(args: &ArgMatches, json: bool) -> Result<ExitCode, Failure> {
    let install = args
        .subcommand_matches("install")
        .expect("required subcommand");
    let dir = miwake::ocr::install_models(
        install
            .get_one::<PathBuf>("model-dir")
            .map(PathBuf::as_path),
    )?;
    if json {
        report::print_json(&serde_json::json!({"model_dir": dir.to_string_lossy()}))?;
    } else {
        report::print(&format!("OCR models ready in {}\n", dir.display()))?;
    }
    Ok(ExitCode::SUCCESS)
}
