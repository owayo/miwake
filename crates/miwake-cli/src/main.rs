//! コマンド `miwake`。画像の変換 (`convert`)、テンプレートの探索 (`find`)、画像ファイルの情報
//! (`info`)、画像の文字の認識 (`recognize`)、OCR モデルの配置 (`models install`)。
//!
//! 使い方は `docs/reference/cli.md` にある。`convert` の操作のオプションと `find` の設定は、
//! `cargo xtask codegen` が操作の宣言から生成した表 (`generated/options.rs`) から作る。

mod convert;
mod find;
mod info;
mod input;
mod models;
mod ocr_json;
#[path = "generated/options.rs"]
mod options;
mod recognize;
mod regions;
mod report;
mod syntax;

use std::ffi::{OsStr, OsString};
use std::process::ExitCode;

use clap::{Arg, ArgAction, Command};

/// コマンドの定義。
pub(crate) fn command() -> Command {
    Command::new("miwake")
        // 使い方の文は、実行ファイルの名前 (`miwake.exe`) によらず `miwake` と書く
        .bin_name("miwake")
        .version(env!("CARGO_PKG_VERSION"))
        .about("Image processing, template matching and Japanese OCR")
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
        .subcommand(models::command())
        .subcommand(recognize::command())
}

/// エラーを JSON で書くか。clap に読ませる前の引数で決めるので、コマンドラインが読めないときの
/// エラーと、`main` まで届いたパニックの報告にも使える。見るのは `--` より前の引数で (後のものは
/// 値)、次のどちらかがあれば真。
///
/// - `--json` (どのサブコマンドでも、どこに置いてもよい)。
/// - サブコマンドが recognize のときの、その後の `--format json`
///   ([`recognize::wants_json_before_parsing`])。
///
/// サブコマンドは、プログラム名の後の、オプションでない最初の引数とする。全体のオプション
/// (`--json`、`--help`、`--version`) は値を取らないので、その前にオプションの値が来ることは無い。
/// サブコマンドより前の `--format` は clap の誤りで、convert の `--format` は画像の形式なので、
/// どちらも見ない。clap が読めたときの判定 ([`run`]) と同じ決まり。
fn json_requested(args: &[OsString]) -> bool {
    let args = args.get(1..).unwrap_or_default();
    let args = &args[..args.iter().position(|a| a == "--").unwrap_or(args.len())];
    if args.iter().any(|a| a == "--json") {
        return true;
    }
    match args.iter().position(|a| !is_option(a)) {
        Some(at) => {
            args[at] == "recognize" && recognize::wants_json_before_parsing(&args[at + 1..])
        }
        None => false,
    }
}

/// オプション (`-` で始まる引数) か。`-` だけのものは標準入出力を表す値で、clap もオプションと
/// しない (サブコマンドの位置なら、未知のサブコマンドの誤りにする)。
fn is_option(arg: &OsStr) -> bool {
    arg != "-" && arg.as_encoded_bytes().starts_with(b"-")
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
    // json_requested と同じ決まりを、clap が読んだ値で
    let json = sub.get_flag("json") || (name == "recognize" && recognize::wants_json(sub));
    let result = match name {
        "convert" => convert::run(sub, json),
        "find" => find::run(sub, json),
        "info" => info::run(sub, json),
        "models" => models::run(sub, json),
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

    /// recognize の `--format json` でも、clap が読む前に JSON と決める。見るのはサブコマンドが
    /// recognize のときの、その後で `--` より前の `--format` だけ。
    #[test]
    fn format_json_of_recognize() {
        for (line, json) in [
            (&["recognize", "in.png", "--format", "json"][..], true),
            (&["recognize", "in.png", "--format=json"], true),
            (&["recognize", "--format", "json", "in.png"], true),
            (&["--json", "recognize", "in.png", "--format", "text"], true),
            (&["recognize", "in.png", "--format", "text", "--json"], true),
            // 標準入力の `-` は値
            (&["recognize", "-", "--format", "json"], true),
            // 重ねたら (clap の誤り)、どれかが json なら JSON
            (&["recognize", "--format", "text", "--format", "json"], true),
            (&["recognize", "in.png", "--format", "text"], false),
            (&["recognize", "in.png", "--format"], false),
            (&["recognize", "in.png"], false),
            // `--` より後は値
            (&["recognize", "in.png", "--", "--format", "json"], false),
            (&["recognize", "--", "--format=json"], false),
            // convert の --format は画像の形式
            (&["convert", "in.png", "out.png", "--format", "json"], false),
            // 以下は clap の誤り。サブコマンドより前の --format は recognize のものではない
            (&["--format", "json", "recognize", "in.png"], false),
            (&["--format=json", "recognize", "in.png"], false),
            // サブコマンドの位置の `-` は値で、`--` の後の recognize も値
            (&["-", "recognize", "in.png", "--format", "json"], false),
            (&["--", "recognize", "in.png", "--format", "json"], false),
            // サブコマンドは help
            (&["help", "recognize", "--format", "json"], false),
        ] {
            let args: Vec<OsString> = std::iter::once("miwake")
                .chain(line.iter().copied())
                .map(OsString::from)
                .collect();
            assert_eq!(json_requested(&args), json, "{line:?}");
        }
    }
}
