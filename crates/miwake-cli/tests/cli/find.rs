//! `miwake find`。

use miwake::prelude::*;
use miwake::{MatchOptions, Threshold};

use crate::{Dir, pattern};

/// `in.png` (64x48) と、その (20, 10) から切り出したテンプレート `tpl.png` (12x9)、どこにも
/// 無いテンプレート `other.png` を置いたディレクトリ。
fn setup(name: &str) -> (Dir, Image) {
    let dir = Dir::new(name);
    let img = pattern(64, 48, 0);
    dir.image("in.png", &img);
    dir.image("tpl.png", &img.crop(Rect::new(20, 10, 12, 9)).unwrap());
    dir.image("other.png", &pattern(12, 9, 7));
    (dir, img)
}

#[test]
fn found() {
    let (dir, img) = setup("find_found");
    let best = img
        .find(&dir.open("tpl.png"))
        .unwrap()
        .expect("the template is in the image");
    assert_eq!((best.x, best.y), (20, 10));

    let run = dir.run(&["find", "in.png", "tpl.png"]);
    run.success();
    assert_eq!(
        run.stdout(),
        format!("x=20 y=10 width=12 height=9 score={}\n", best.score)
    );

    let run = dir.run(&["find", "in.png", "tpl.png", "--json"]);
    run.success();
    let json = run.json();
    assert_eq!(
        json,
        serde_json::json!({"matches": [
            {"x": 20, "y": 10, "width": 12, "height": 9, "score": best.score}
        ]})
    );
    // 指標の値は省略せずに書く
    assert_eq!(
        json["matches"][0]["score"].as_f64().unwrap().to_bits(),
        best.score.to_bits()
    );
}

#[test]
fn not_found_is_exit_code_1() {
    let (dir, _) = setup("find_not_found");
    let run = dir.run(&["find", "in.png", "other.png"]);
    assert_eq!(run.code, 1, "{run:?}");
    assert!(run.stdout.is_empty() && run.stderr.is_empty(), "{run:?}");

    let run = dir.run(&["find", "in.png", "other.png", "--json"]);
    assert_eq!(run.code, 1, "{run:?}");
    assert_eq!(run.json(), serde_json::json!({"matches": []}));
    let run = dir.run(&["find", "in.png", "other.png", "--all", "--json"]);
    assert_eq!(run.code, 1, "{run:?}");
    assert_eq!(run.json(), serde_json::json!({"matches": []}));
}

/// しきい値の省略 (指標の既定)、`none` (しきい値なし)、値の 3 つを区別する。
#[test]
fn threshold_omitted_none_or_a_value() {
    let (dir, img) = setup("find_threshold");
    let other = dir.open("other.png");
    let best = img
        .find_with(
            &other,
            &MatchOptions {
                threshold: Threshold::Off,
                ..MatchOptions::default()
            },
        )
        .unwrap()
        .expect("without a threshold the best position is a match");

    let run = dir.run(&["find", "in.png", "other.png", "--threshold", "none"]);
    run.success();
    assert_eq!(
        run.stdout(),
        format!(
            "x={} y={} width=12 height=9 score={}\n",
            best.x, best.y, best.score
        )
    );
    // 最良の値より下のしきい値なら見つかり、上なら見つからない
    let below = format!("{}", best.score - 0.01);
    let above = format!("{}", best.score + 0.01);
    assert_eq!(
        dir.run(&["find", "in.png", "other.png", "--threshold", &below])
            .code,
        0
    );
    assert_eq!(
        dir.run(&["find", "in.png", "other.png", "--threshold", &above])
            .code,
        1
    );
    // 負の値も書ける (zncc は -1〜1)
    assert_eq!(
        dir.run(&["find", "in.png", "other.png", "--threshold", "-1"])
            .code,
        0
    );
}

/// 設定の値は `-` で始まってもよい。`=` でつないでも空白で分けても、指数で書いても同じ。
#[test]
fn negative_settings() {
    let (dir, img) = setup("find_negative");
    let options = MatchOptions {
        threshold: Threshold::Value(-0.001),
        limit: Some(2),
        ..MatchOptions::default()
    };
    let expected = img.find_all_with(&dir.open("other.png"), &options).unwrap();
    assert!(!expected.is_empty());
    let lines: String = expected
        .iter()
        .map(|m| {
            format!(
                "x={} y={} width={} height={} score={}\n",
                m.x, m.y, m.width, m.height, m.score
            )
        })
        .collect();
    for threshold in [
        &["--threshold=-1e-3"][..],
        &["--threshold", "-0.001"],
        &["--threshold", "-1e-3"],
    ] {
        let mut args = vec!["find", "in.png", "other.png", "--all", "--limit", "2"];
        args.extend(threshold);
        let run = dir.run(&args);
        run.success();
        assert_eq!(run.stdout(), lines, "{threshold:?}");
    }
    // 空の値はエラー
    let run = dir.run(&["find", "in.png", "other.png", "--threshold="]);
    assert!(
        run.failure()
            .starts_with("error[usage]: invalid value '' for '--threshold "),
        "{run:?}"
    );
}

/// `--all` は find_all と同じ。`--all` のときだけの設定も渡る。
#[test]
fn all_matches() {
    let (dir, img) = setup("find_all");
    let template = dir.open("tpl.png");
    let options = MatchOptions {
        threshold: Threshold::Value(-1.0),
        max_overlap: 1.0,
        limit: Some(3),
        ..MatchOptions::default()
    };
    let expected = img.find_all_with(&template, &options).unwrap();
    assert_eq!(expected.len(), 3);

    let run = dir.run(&[
        "find",
        "in.png",
        "tpl.png",
        "--all",
        "--threshold",
        "-1",
        "--max-overlap",
        "1",
        "--limit",
        "3",
        "--json",
    ]);
    run.success();
    let matches: Vec<serde_json::Value> = expected
        .iter()
        .map(|m| {
            serde_json::json!({
                "x": m.x, "y": m.y, "width": m.width, "height": m.height, "score": m.score
            })
        })
        .collect();
    assert_eq!(run.json(), serde_json::json!({ "matches": matches }));

    let run = dir.run(&[
        "find",
        "in.png",
        "tpl.png",
        "--all",
        "--threshold",
        "-1",
        "--max-overlap",
        "1",
        "--limit",
        "3",
    ]);
    run.success();
    let lines: Vec<String> = expected
        .iter()
        .map(|m| {
            format!(
                "x={} y={} width={} height={} score={}",
                m.x, m.y, m.width, m.height, m.score
            )
        })
        .collect();
    assert_eq!(run.stdout(), format!("{}\n", lines.join("\n")));
}

/// ほかの設定 (指標、範囲、マスク) も find_with に渡る。
#[test]
fn settings_reach_the_search() {
    let (dir, img) = setup("find_settings");
    let template = dir.open("tpl.png");
    // テンプレートの左半分だけを使うマスク
    let mask =
        Image::from_fn_u8(12, 9, Layout::Gray, |x, _, _| if x < 6 { 255 } else { 0 }).unwrap();
    dir.image("mask.png", &mask);
    let options = MatchOptions {
        metric: miwake::Metric::Ssd,
        threshold: Threshold::Off,
        roi: Some(Rect::new(10, 5, 40, 30)),
        mask: miwake::MaskMode::Image(mask),
        ..MatchOptions::default()
    };
    let best = img.find_with(&template, &options).unwrap().unwrap();
    let run = dir.run(&[
        "find",
        "in.png",
        "tpl.png",
        "--metric",
        "ssd",
        "--threshold",
        "none",
        "--roi",
        "10,5,40,30",
        "--mask",
        "mask.png",
        "--deadline",
        "60",
    ]);
    run.success();
    assert_eq!(
        run.stdout(),
        format!(
            "x={} y={} width=12 height=9 score={}\n",
            best.x, best.y, best.score
        )
    );
}

/// 画像、テンプレート、マスクのファイルのどれか 1 つを標準入力 (`-`) から読める。マスクの
/// `alpha` と `off` はファイルではないので、標準入力に数えない。
#[test]
fn standard_input() {
    let (dir, _) = setup("find_stdin");
    let mask =
        Image::from_fn_u8(12, 9, Layout::Gray, |x, _, _| if x < 6 { 255 } else { 0 }).unwrap();
    dir.image("mask.png", &mask);
    let read = |name: &str| std::fs::read(dir.path(name)).unwrap();
    for (args, input, same_as) in [
        (
            &["find", "-", "tpl.png", "--mask", "alpha"][..],
            read("in.png"),
            &["find", "in.png", "tpl.png", "--mask", "alpha"][..],
        ),
        (
            &["find", "in.png", "-", "--mask", "off"],
            read("tpl.png"),
            &["find", "in.png", "tpl.png", "--mask", "off"],
        ),
        (
            &[
                "find",
                "in.png",
                "tpl.png",
                "--mask",
                "-",
                "--metric",
                "ssd",
                "--threshold",
                "none",
            ],
            read("mask.png"),
            &[
                "find",
                "in.png",
                "tpl.png",
                "--mask",
                "mask.png",
                "--metric",
                "ssd",
                "--threshold",
                "none",
            ],
        ),
    ] {
        let expected = dir.run(same_as);
        expected.success();
        let run = dir.run_with_input(args, &input);
        run.success();
        assert_eq!(run.stdout(), expected.stdout(), "{args:?}");
    }
}

#[test]
fn errors_are_exit_code_2() {
    let (dir, _) = setup("find_errors");
    // テンプレートが画像より大きい
    let run = dir.run(&["find", "tpl.png", "in.png"]);
    assert!(
        run.failure().starts_with("error[invalid_argument]: "),
        "{run:?}"
    );
    let run = dir.run(&["find", "in.png", "missing.png"]);
    assert!(
        run.failure().starts_with("error[io]: missing.png: "),
        "{run:?}"
    );
    // --all のときだけの設定
    let run = dir.run(&["find", "in.png", "tpl.png", "--limit", "3"]);
    assert!(run.failure().starts_with("error[usage]: "), "{run:?}");
    assert!(run.stderr.contains("--all"), "{run:?}");
    let run = dir.run(&["find", "in.png", "tpl.png", "--threshold", "high", "--json"]);
    let error = run.error_json();
    assert_eq!(error["error"]["kind"], "usage");
    // 標準入力は 1 度だけ
    let run = dir.run(&["find", "-", "-"]);
    assert!(run.failure().starts_with("error[usage]: "), "{run:?}");
    // マスクのパスは前の空白も含めてそのまま
    let run = dir.run(&["find", "in.png", "tpl.png", "--mask", " tpl.png"]);
    assert!(
        run.failure().starts_with("error[io]:  tpl.png: "),
        "{run:?}"
    );
}
