//! コマンド `miwake`。画像の変換 (`convert`)、テンプレートの探索 (`find`)、画像ファイルの情報
//! (`info`)。
//!
//! 使い方は `docs/reference/cli.md` にある。`convert` の操作のオプションと `find` の設定は、
//! `cargo xtask codegen` が操作の宣言から生成した表 (`generated/options.rs`) から作る。

mod convert;
mod find;
mod info;
mod input;
mod ocr_json;
#[path = "generated/options.rs"]
mod options;
mod recognize;
mod report;
mod syntax;

use std::ffi::OsString;
use std::process::ExitCode;

use clap::{Arg, ArgAction, Command};

/// コマンドの定義。
pub(crate) fn command() -> Command {
    Command::new("miwake")
        // 使い方の文は、実行ファイルの名前 (`miwake.exe`) によらず `miwake` と書く
        .bin_name("miwake")
        .version(env!("CARGO_PKG_VERSION"))
        .about("Image processing and template matching")
        .after_help(concat!(
            "Reference: ",
            env!("CARGO_PKG_REPOSITORY"),
            "/blob/main/docs/reference/cli.md"
        ))
        .propagate_version(true)
        // `miwake` だけのときも、ほかの誤りと同じ形 (`error[usage]: ...`) で報告する
        .subcommand_required(true)
        .arg(
            Arg::new("json")
                .long("json")
                .action(ArgAction::SetTrue)
                .global(true)
                .help("Write the result, and errors, as JSON"),
        )
        .subcommand(convert::command())
        .subcommand(find::command())
        .subcommand(info::command())
        .subcommand(recognize::command())
}

/// コマンドラインに `--json` があるか (`--` より前)。コマンドラインが読めないときのエラーも、
/// これで JSON にする。
fn json_requested(args: &[OsString]) -> bool {
    args.iter()
        .skip(1)
        .take_while(|a| *a != "--")
        .any(|a| a == "--json")
}

fn main() -> ExitCode {
    let args: Vec<OsString> = std::env::args_os().collect();
    let json = json_requested(&args);
    report::record_panics();
    std::panic::catch_unwind(|| run(args, json))
        .unwrap_or_else(|payload| report::panicked(&*payload, json))
}

/// コマンドラインを読んで、サブコマンドを実行する。
fn run(args: Vec<OsString>, json: bool) -> ExitCode {
    let matches = match command().try_get_matches_from(args) {
        Ok(m) => m,
        Err(e) => return report::clap_error(&e, json),
    };
    let (name, sub) = matches.subcommand().expect("a subcommand is required");
    let json = sub.get_flag("json")
        || (name == "recognize" && sub.get_one::<String>("format").is_some_and(|f| f == "json"));
    let result = match name {
        "convert" => convert::run(sub, json),
        "find" => find::run(sub, json),
        "info" => info::run(sub, json),
        "recognize" => recognize::run(sub, json),
        other => unreachable!("unknown subcommand {other}"),
    };
    result.unwrap_or_else(|f| report::failure(&f, json))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_command_is_well_formed() {
        command().debug_assert();
    }

    #[test]
    fn json_anywhere_before_the_end_of_options() {
        let args = |v: &[&str]| v.iter().map(OsString::from).collect::<Vec<_>>();
        assert!(json_requested(&args(&[
            "miwake", "info", "a.png", "--json"
        ])));
        assert!(json_requested(&args(&["miwake", "--json", "info"])));
        assert!(!json_requested(&args(&["miwake", "info", "--", "--json"])));
        assert!(!json_requested(&args(&["miwake", "info", "--jsonx"])));
    }
}
