//! 1 枚の画像から文字を読み、読む順にテキストまたは JSON で出力する。

use std::ffi::OsString;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::process::ExitCode;

use crate::ocr_json;
use clap::{Arg, ArgAction, ArgMatches, Command, value_parser};
use miwake::ocr::{
    Charset, DEFAULT_DETECTOR_FILE, DEFAULT_SET_FILE, DetectorChoice, Direction, Engine,
    EngineOptions, LineRegion, Mode, Options,
};

use crate::report::Failure;
use crate::syntax::{FromVal, Param, Setting, Ty, setting};
use crate::{input, regions, report};

/// 行の検出をしない読み方 (`--regions`、`--line`) と併用できない、行の検出の指定。
const DETECTION_OPTIONS: [&str; 5] = ["detector", "no-detector", "detector-scale", "ruby", "roi"];

/// `find --roi` と同じ矩形の書き方で、行を検出する範囲を指定する。
const ROI: Setting = Setting {
    param: Param {
        name: "roi",
        ty: Ty::Rect,
        required: false,
        null: false,
    },
    long: "roi",
    all_only: false,
    value_name: "X,Y,WIDTH,HEIGHT",
    help: "Detect lines only in this area of the image",
    long_help: "Detect lines only where this area overlaps the image. An empty intersection is an error. Line and ruby boxes use the coordinates of the whole image.",
};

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
                    "Directory of the OCR models and their default set, {DEFAULT_SET_FILE} (default: MIWAKE_MODEL_DIR or the user data directory)"
                )),
        )
        .arg(
            Arg::new("detector")
                .long("detector")
                .value_name("FILE")
                .num_args(0..=1)
                .require_equals(true)
                .value_parser(value_parser!(PathBuf))
                .help(format!(
                    "Detect lines with {DEFAULT_DETECTOR_FILE} of the model directory, or with --detector=FILE (default: the detector of the default set)"
                )),
        )
        .arg(
            Arg::new("no-detector")
                .long("no-detector")
                .action(ArgAction::SetTrue)
                .conflicts_with_all(["detector", "detector-scale"])
                .help("Detect lines by projection and connected components, without a detector model"),
        )
        .arg(
            Arg::new("detector-scale")
                .long("detector-scale")
                .value_name("FACTOR")
                .value_parser(value_parser!(f64))
                .help("Scale the detector input (default: the scale of the default set, or 1, with 1 raised to 1.5 for images about the size of part of a screen; capped by model dimensions)"),
        )
        .arg(ROI.arg())
        .arg(
            Arg::new("regions")
                .long("regions")
                .group("given-lines")
                .value_name("FILE")
                .value_parser(value_parser!(PathBuf))
                .conflicts_with("line")
                .conflicts_with_all(DETECTION_OPTIONS)
                .help("Read the regions listed in FILE (JSON; - for standard input) as one line each, without detecting lines"),
        )
        .arg(
            Arg::new("line")
                .long("line")
                .group("given-lines")
                .value_name("DIRECTION")
                .num_args(0..=1)
                .require_equals(true)
                .default_missing_value("horizontal")
                .value_parser(["horizontal", "vertical"])
                .conflicts_with_all(DETECTION_OPTIONS)
                .help("Read the whole image as one line, without detecting lines (--line=vertical for a vertical line)"),
        )
        .arg(
            Arg::new("trim-line-margins")
                .long("trim-line-margins")
                .action(ArgAction::SetTrue)
                .requires("given-lines")
                .help("Reduce wide, uniform top and bottom margins of horizontal lines supplied with --line or --regions"),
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
                .default_value("auto")
                .help("Use auto to read each line once. The deprecated accurate mode takes a majority vote across three readings (original, thicker and thinner strokes). On 605 lines from screenshots, it took about 4 times as long as auto and made more errors."),
        )
        .arg(
            Arg::new("charset")
                .long("charset")
                .value_parser(["ja", "full", "jis"])
                .default_value(Charset::default().name())
                .help("Character set for decoding (ja keeps Japanese, English letters, numbers, symbols, spaces and the Greek letters common in units, and leaves out the old kanji forms that are confused with their current forms or are read as them anyway, so a character in such a form may be misread or dropped; full allows every class of the model)"),
        )
        .arg(
            Arg::new("allowed-chars")
                .long("allowed-chars")
                .value_name("TEXT")
                .help("Restrict decoding to characters in both TEXT and --charset. Include separators such as commas or periods to keep them"),
        )
        .arg(
            Arg::new("ruby")
                .long("ruby")
                .action(ArgAction::SetTrue)
                .help("Separate ruby annotations from the main text"),
        )
}

/// `--format json` で、結果とエラーを JSON で書くように指定したか。clap がコマンドラインを
/// 読めた後の値で決める。読む前の引数で決めるのは [`wants_json_before_parsing`] で、clap が
/// 読めるコマンドラインでは同じ答えになる。
pub(crate) fn wants_json(args: &ArgMatches) -> bool {
    args.get_one::<String>("format")
        .is_some_and(|format| format == "json")
}

/// [`wants_json`] と同じ指定 (`--format json`) を、clap が読む前の引数から探す。clap が読めない
/// コマンドラインの誤りと、`main` まで届いたパニックも JSON で報告するため (`main` の
/// `json_requested` が使う)。`args` はサブコマンド recognize の後の引数で、`--` より前のもの
/// (後のものは値)。`--format json` (2 つの引数) か `--format=json` があれば真。recognize の
/// オプションは `--` で始まる値を取らないので、`--format` がほかのオプションの値になることは無い。
///
/// `--format` を重ねたコマンドラインは clap が誤りにするが、どれかが `json` なら真にする。変わる
/// のは、その誤りを JSON と文のどちらで書くかだけ。
pub(crate) fn wants_json_before_parsing(args: &[OsString]) -> bool {
    args.iter().any(|a| a == "--format=json")
        || args
            .windows(2)
            .any(|pair| pair[0] == "--format" && pair[1] == "json")
}

pub(crate) fn run(args: &ArgMatches, json_output: bool) -> Result<ExitCode, Failure> {
    let mut opts = Options {
        mode: Mode::parse(args.get_one::<String>("mode").expect("default"))?,
        charset: Charset::parse(args.get_one::<String>("charset").expect("default"))?,
        allowed_chars: args.get_one::<String>("allowed-chars").cloned(),
        ruby_separation: args.get_flag("ruby"),
        ..Options::default()
    };
    if let Some(n) = args.get_one::<NonZeroUsize>("threads") {
        miwake_core::parallel::set_threads(n.get())?;
        if n.get() == 1 {
            opts.execution.parallelism = miwake_core::Parallelism::Serial;
        }
    }
    let image_path = args.get_one::<PathBuf>("image").expect("required");
    let regions_path = args.get_one::<PathBuf>("regions");
    input::only_one_stdin(
        "recognize",
        [Some(image_path), regions_path]
            .into_iter()
            .flatten()
            .map(PathBuf::as_path),
    )?;
    let image = input::image(image_path)?;
    // 読む領域。`--regions` は一覧の領域、`--line` は画像の全体。どちらも無ければ行を検出する
    let given = match (regions_path, args.get_one::<String>("line")) {
        (Some(path), _) => {
            // エラーには、一覧の入力の名前を添える
            let name = || input::input_name(path);
            let bytes =
                input::read_raw(path).map_err(|e| miwake::Error::from(e).with_context(name()))?;
            Some(regions::parse(&bytes).map_err(|e| e.with_context(name()))?)
        }
        (None, Some(direction)) => {
            let direction = Direction::parse(direction)?;
            Some(vec![LineRegion::new(image.bounds()).direction(direction)])
        }
        (None, None) => None,
    };
    // 検出の選び方。無指定は、モデルのディレクトリの既定の組に従う。領域を渡すときは行を検出しない
    // ので、検出モデルを読み込まない
    let detector = if given.is_some() || args.get_flag("no-detector") {
        DetectorChoice::Classic
    } else if args.contains_id("detector") {
        match args.get_one::<PathBuf>("detector") {
            Some(file) => DetectorChoice::File(file.clone()),
            None => DetectorChoice::Installed,
        }
    } else {
        DetectorChoice::Default
    };
    let mut selection = EngineOptions::new().detector(detector);
    if let Some(&scale) = args.get_one::<f64>("detector-scale") {
        selection = selection.detector_scale(scale);
    }
    let mut engine = match args.get_one::<PathBuf>("model-dir") {
        Some(dir) => Engine::open_dir_with(dir, &selection)?,
        None => Engine::load_default_with(&selection)?,
    };
    if args.get_flag("trim-line-margins") {
        engine = engine.with_trimmed_line_margins();
    }
    let page = match (&given, setting(args, "roi")) {
        (Some(regions), _) => engine.recognize_lines(&image, regions, &opts)?,
        (None, Some(roi)) => engine.recognize_in(&image, miwake::Rect::from_val(roi), &opts)?,
        (None, None) => engine.recognize(&image, &opts)?,
    };
    if json_output {
        report::print_json(&ocr_json::document(&engine, &page))?;
    } else if !page.lines.is_empty() {
        report::print(&format!("{}\n", page.full_text()))?;
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 引数の列を `OsString` にする (`std::env::args_os` と同じ型)。
    fn os_args(args: &[&str]) -> Vec<OsString> {
        args.iter().map(OsString::from).collect()
    }

    #[test]
    fn accurate_is_deprecated_but_still_accepted() {
        let help = command().render_long_help().to_string();
        assert!(help.contains("deprecated accurate"), "{help}");
        let args = command().get_matches_from(["recognize", "in.png"]);
        assert_eq!(args.get_one::<String>("mode").unwrap(), "auto");
        let args = command().get_matches_from(["recognize", "in.png", "--mode", "accurate"]);
        assert_eq!(args.get_one::<String>("mode").unwrap(), "accurate");
    }

    #[test]
    fn japanese_is_the_default_and_all_charsets_can_be_selected() {
        let args = command().get_matches_from(["recognize", "in.png"]);
        assert_eq!(args.get_one::<String>("charset").unwrap(), "ja");
        for name in ["ja", "full", "jis"] {
            let args = command().get_matches_from(["recognize", "in.png", "--charset", name]);
            assert_eq!(args.get_one::<String>("charset").unwrap(), name);
        }
    }

    /// `--format json` だけを見る (`--json` は main が見る)。clap が読めるコマンドラインでは、
    /// 読む前の引数から決める [`wants_json_before_parsing`] も同じ答え。
    #[test]
    fn json_by_format() {
        let wants = |args: &[&str]| {
            let line = [&["miwake", "recognize", "in.png"][..], args].concat();
            let m = crate::command()
                .try_get_matches_from(&line)
                .unwrap_or_else(|e| panic!("{args:?}: {e}"));
            let parsed = wants_json(m.subcommand_matches("recognize").unwrap());
            assert_eq!(
                wants_json_before_parsing(&os_args(&line[2..])),
                parsed,
                "{args:?}"
            );
            parsed
        };
        assert!(wants(&["--format", "json"]));
        assert!(wants(&["--format=json"]));
        assert!(wants(&["--mode", "accurate", "--format", "json", "--ruby"]));
        assert!(!wants(&["--format", "text"]));
        assert!(!wants(&["--format=text", "--charset", "jis"]));
        assert!(!wants(&[]));
        assert!(!wants(&["--json"]));
    }

    /// clap が読めない引数でも、`--format json` と `--format=json` だけを探す。
    #[test]
    fn json_by_format_before_parsing() {
        let wants = |args: &[&str]| wants_json_before_parsing(&os_args(args));
        // 重ねたら clap の誤り。どれかが json なら JSON で報告する
        assert!(wants(&["in.png", "--format", "text", "--format", "json"]));
        assert!(wants(&["in.png", "--format=json", "--format", "text"]));
        assert!(wants(&["in.png", "--format", "json", "--mode", "bogus"]));
        assert!(!wants(&["in.png", "--format"]));
        assert!(!wants(&["in.png", "--format="]));
        assert!(!wants(&["in.png", "--format", "JSON"]));
        assert!(!wants(&["in.png", "--format=json=x"]));
        assert!(!wants(&["json", "--format"]));
        assert!(!wants(&["--formats", "json"]));
    }
}
