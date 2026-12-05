//! `miwake find`: 画像からテンプレートを探す。`--all` ならすべての一致 (`find_all`)。
//!
//! 終了コードは、見つかれば 0、見つからなければ 1、エラーなら 2。

use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::error::ErrorKind as ClapKind;
use clap::{Arg, ArgAction, ArgMatches, Command, value_parser};
use miwake::ImageExt as _;
use miwake::matching::Match;
use serde::Serialize;

use crate::input;
use crate::options::{self, FIND};
use crate::report::{self, Failure};
use crate::syntax::setting;

/// 見つからなかったときの終了コード。
const NOT_FOUND: u8 = 1;

/// コマンドの定義。
pub(crate) fn command() -> Command {
    let mut cmd = Command::new("find")
        .about("Find a template in an image")
        .long_about(
            "Find TEMPLATE in IMAGE: the best match, or with --all every match, best first. \
             Writes one line per match (x, y, width, height, score); the exit code is 0 when a \
             match is found, 1 when none is found, and 2 on errors.",
        )
        .arg(
            Arg::new("image")
                .value_name("IMAGE")
                .required(true)
                .value_parser(value_parser!(PathBuf))
                .help("Image to search (- for standard input)"),
        )
        .arg(
            Arg::new("template")
                .value_name("TEMPLATE")
                .required(true)
                .value_parser(value_parser!(PathBuf))
                .help("Template to look for"),
        )
        .arg(
            Arg::new("all")
                .long("all")
                .action(ArgAction::SetTrue)
                .help("Return every match, best first, after removing overlaps"),
        );
    for s in FIND {
        let arg = s.arg();
        cmd = cmd.arg(if s.all_only { arg.requires("all") } else { arg });
    }
    cmd
}

/// 一致 1 件 (`--json`)。
#[derive(Serialize)]
struct MatchJson {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    score: f64,
}

/// `--json` のときに書く結果。
#[derive(Serialize)]
struct Found {
    matches: Vec<MatchJson>,
}

/// 実行する。
pub(crate) fn run(m: &ArgMatches, json: bool) -> Result<ExitCode, Failure> {
    let image_path: &PathBuf = m.get_one("image").expect("clap requires it");
    let template_path: &PathBuf = m.get_one("template").expect("clap requires it");
    let mask_path = setting(m, "mask").and_then(input::mask_path);
    let inputs = [image_path.as_path(), template_path.as_path()];
    if input::stdin_twice(inputs.into_iter().chain(mask_path)) {
        return Err(report::usage_error(
            "find",
            ClapKind::ArgumentConflict,
            "only one input can be - (standard input)",
        ));
    }

    let image = input::image(image_path)?;
    let template = input::image(template_path)?;
    let found: Vec<Match> = if m.get_flag("all") {
        image.find_all_with(&template, &options::find_all(m)?)?
    } else {
        image
            .find_with(&template, &options::find(m)?)?
            .into_iter()
            .collect()
    };

    // 終了コードは一致の有無で決まり、出力の読み手が先に閉じても変わらない
    let code = if found.is_empty() {
        ExitCode::from(NOT_FOUND)
    } else {
        ExitCode::SUCCESS
    };
    let written = if json {
        report::print_json(&Found {
            matches: found
                .iter()
                .map(|f| MatchJson {
                    x: f.x,
                    y: f.y,
                    width: f.width,
                    height: f.height,
                    score: f.score,
                })
                .collect(),
        })
    } else {
        let mut text = String::new();
        for f in &found {
            writeln!(
                text,
                "x={} y={} width={} height={} score={}",
                f.x, f.y, f.width, f.height, f.score
            )
            .unwrap();
        }
        report::print(&text)
    };
    match written {
        Ok(()) | Err(Failure::Closed) => Ok(code),
        Err(f) => Err(f),
    }
}
