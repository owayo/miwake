//! エラーの書き方、種類、終了コード。

use crate::{with_input, with_templates};

/// 値の意味の誤りは、ライブラリと同じ種類と文に、オプションを添える。
#[test]
fn errors_name_the_option() {
    let (dir, _) = with_input("errors_option");
    let run = dir.run(&["convert", "in.png", "out.png", "--gray", "--resize", "0x"]);
    assert_eq!(
        run.failure(),
        "error[invalid_argument]: --resize 0x: resize width and height must be positive (got \
         0xauto)"
    );
    assert_eq!(run.stderr.lines().count(), 1, "{run:?}");
    assert!(!dir.path("out.png").exists());

    // 当てるときの誤り
    let run = dir.run(&["convert", "in.png", "out.png", "--crop", "60,40,10,10"]);
    assert_eq!(
        run.failure(),
        "error[invalid_argument]: --crop 60,40,10,10: crop rectangle 10x10+60+40 is outside the \
         64x48 image"
    );

    let run = dir.run(&["convert", "in.png", "out.png", "--resize", "0x", "--json"]);
    assert_eq!(
        run.error_json(),
        serde_json::json!({"error": {
            "kind": "invalid_argument",
            "message": "--resize 0x: resize width and height must be positive (got 0xauto)"
        }})
    );
}

/// Pipeline のファイルの誤りには、ファイルと操作の位置を添える。
#[test]
fn errors_name_the_place_in_a_pipeline_file() {
    let (dir, _) = with_input("errors_pipeline");
    // 当てるときの誤り
    dir.file(
        "levels.json",
        r#"{"version": 1, "ops": [{"op": "gray"}, {"op": "levels", "black": 0.9, "white": 0.1}]}"#,
    );
    let run = dir.run(&["convert", "in.png", "out.png", "--pipeline", "levels.json"]);
    assert_eq!(
        run.failure(),
        "error[invalid_argument]: --pipeline levels.json: ops[1].levels: levels white point (0.1) \
         must be greater than the black point (0.9)"
    );
    // 操作を作るときの誤り
    dir.file(
        "resize.json",
        r#"{"version": 1, "ops": [{"op": "gray"}, {"op": "resize", "width": 0}]}"#,
    );
    let run = dir.run(&["convert", "in.png", "out.png", "--pipeline", "resize.json"]);
    assert_eq!(
        run.failure(),
        "error[invalid_argument]: --pipeline resize.json: ops[1].resize: resize width and height \
         must be positive (got 0xauto)"
    );
    // 読めない JSON
    dir.file(
        "unknown.json",
        r#"{"version": 1, "ops": [{"op": "gray"}, {"op": "blur"}]}"#,
    );
    let run = dir.run(&["convert", "in.png", "out.png", "--pipeline", "unknown.json"]);
    assert!(
        run.failure()
            .starts_with("error[invalid_argument]: --pipeline unknown.json: ops[1]: "),
        "{run:?}"
    );
    dir.file("v2.json", r#"{"version": 2, "ops": []}"#);
    let run = dir.run(&["convert", "in.png", "out.png", "--pipeline", "v2.json"]);
    assert_eq!(
        run.failure(),
        "error[unsupported_format]: --pipeline v2.json: unsupported pipeline version 2 (this \
         build reads version 1)"
    );
    let run = dir.run(&["convert", "in.png", "out.png", "--pipeline", "missing.json"]);
    assert!(
        run.failure()
            .starts_with("error[io]: --pipeline missing.json: "),
        "{run:?}"
    );
}

#[test]
fn json_inputs_report_utf16_and_keep_json_errors() {
    let (dir, _) = with_input("errors_json_encoding");
    for args in [
        &["convert", "in.png", "out.png", "--pipeline", "input.json"][..],
        &["recognize", "in.png", "--regions", "input.json"],
    ] {
        for utf16 in [b"\xff\xfe[\0]\0", b"\xfe\xff\0[\0]"] {
            dir.file("input.json", utf16);
            let run = dir.run(args);
            let text = run.failure();
            assert!(text.starts_with("error[invalid_argument]: "), "{text}");
            assert!(text.contains("input.json"), "{text}");
            assert!(text.contains("UTF-16") && text.contains("UTF-8"), "{text}");
        }
        dir.file("input.json", "{");
        let broken = dir.run(args);
        assert!(broken.failure().contains("line 1 column 1"), "{broken:?}");
        dir.file("input.json", "\u{feff}{");
        assert_eq!(dir.run(args).failure(), broken.failure());
    }
}

/// コマンドラインの誤りは種類 usage で、使い方を添える。
#[test]
fn command_line_errors_are_usage() {
    let (dir, _) = with_input("errors_usage");
    let run = dir.run(&["convert", "in.png", "out.png", "--bogus"]);
    assert_eq!(
        run.failure(),
        "error[usage]: unexpected argument '--bogus' found"
    );
    assert!(run.stderr.contains("Usage: miwake convert"), "{run:?}");
    let run = dir.run(&["convert", "in.png", "out.png", "--bogus", "--json"]);
    assert_eq!(
        run.error_json(),
        serde_json::json!({"error": {
            "kind": "usage",
            "message": "unexpected argument '--bogus' found"
        }})
    );

    // 値の書き方の誤り
    let run = dir.run(&["convert", "in.png", "out.png", "--crop", "1,2,3"]);
    assert_eq!(
        run.failure(),
        "error[usage]: invalid value '1,2,3' for '--crop <X,Y,WIDTH,HEIGHT>': `height` is missing \
         (the items are X,Y,WIDTH,HEIGHT)"
    );
    let run = dir.run(&["convert", "in.png", "out.png", "--resize", "320"]);
    assert!(
        run.failure()
            .contains("`320` is not WIDTHxHEIGHT; a part can be left empty, but `x` cannot"),
        "{run:?}"
    );
    let run = dir.run(&["convert", "in.png", "out.png", "--rotate90", "--gray"]);
    assert!(
        run.failure()
            .starts_with("error[usage]: a value is required for '--rotate90 <TURNS>'"),
        "{run:?}"
    );
    let run = dir.run(&["convert", "in.png", "out.png", "--flip-vertical=1"]);
    assert!(run.failure().starts_with("error[usage]: "), "{run:?}");
    // 空の値は既定値で黙って進まずにエラー (シェルの変数が空だったときなど)
    for (args, reason) in [
        (&["--levels="][..], "the value is empty (the items are "),
        (&["--levels", " "], "the value is empty (the items are "),
        (
            &["--gray="],
            "the value is empty; write --gray without = to use the defaults",
        ),
    ] {
        let mut all = vec!["convert", "in.png", "out.png"];
        all.extend(args);
        let run = dir.run(&all);
        let first = run.failure();
        assert!(
            first.starts_with("error[usage]: invalid value ") && first.contains(reason),
            "{args:?}: {run:?}"
        );
    }
    assert!(!dir.path("out.png").exists());

    // 出力の形式
    let run = dir.run(&["convert", "in.png", "-"]);
    assert_eq!(
        run.failure(),
        "error[usage]: writing the image to standard output (-) needs --format"
    );
    let run = dir.run(&["convert", "in.png", "-", "--format", "png", "--json"]);
    assert_eq!(run.error_json()["error"]["kind"], "usage");
    let run = dir.run(&["convert", "in.png", "out.tiff"]);
    assert!(
        run.failure().starts_with(
            "error[unsupported_format]: cannot tell the image format from the file name out.tiff"
        ),
        "{run:?}"
    );
    let run = dir.run(&["convert", "-", "out.png", "--pipeline", "-"]);
    assert_eq!(
        run.failure(),
        "error[usage]: only one input can be - (standard input)"
    );

    // サブコマンドが無い
    let run = dir.run(&[]);
    assert_eq!(
        run.failure(),
        "error[usage]: 'miwake' requires a subcommand but one was not provided"
    );
    assert!(run.stderr.contains("Usage: miwake"), "{run:?}");
    let run = dir.run(&["--json"]);
    assert_eq!(run.error_json()["error"]["kind"], "usage");
}

/// recognize の `--format json` でも、`--json` と同じく、コマンドラインの誤りを JSON で書く。
/// `--` より後の `--format json` と、convert の `--format` (画像の形式) では文のまま。
#[test]
fn recognize_format_json_writes_usage_errors_as_json() {
    let (dir, _) = with_input("errors_format_json");
    let expected = serde_json::json!({"error": {
        "kind": "usage",
        "message": "invalid value 'bogus' for '--mode <mode>'\n  [possible values: auto, accurate]"
    }});
    for args in [
        &["recognize", "in.png", "--json", "--mode", "bogus"][..],
        &["recognize", "in.png", "--format", "json", "--mode", "bogus"],
        &["recognize", "in.png", "--format=json", "--mode", "bogus"],
    ] {
        let run = dir.run(args);
        assert_eq!(run.error_json(), expected, "{args:?}");
        assert!(run.stdout.is_empty(), "{args:?}: {run:?}");
    }

    let run = dir.run(&[
        "recognize",
        "in.png",
        "--mode",
        "bogus",
        "--",
        "--format",
        "json",
    ]);
    assert_eq!(
        run.failure(),
        "error[usage]: unexpected argument '--format' found"
    );
    let run = dir.run(&[
        "convert", "in.png", "out.png", "--format", "json", "--bogus",
    ]);
    assert_eq!(
        run.failure(),
        "error[usage]: unexpected argument '--bogus' found"
    );
    assert!(!dir.path("out.png").exists());
}

/// 標準入力 (`-`) を読む入力は 1 つだけ。2 つ以上なら、ファイルを読む前に、出力の形式や値の
/// 誤りより先に、種類 usage の誤りにする。
#[test]
fn only_one_input_can_be_standard_input() {
    let (dir, _) = with_input("errors_stdin");
    let png = std::fs::read(dir.path("in.png")).unwrap();
    for args in [
        // 入力の画像と、すべての --pipeline
        &[
            "convert",
            "-",
            "out.png",
            "--pipeline",
            "missing.json",
            "--pipeline",
            "-",
        ][..],
        &[
            "convert",
            "in.png",
            "out.png",
            "--pipeline",
            "-",
            "--pipeline",
            "missing.json",
            "--pipeline",
            "-",
        ],
        &["convert", "-", "-", "--pipeline", "-"],
        &["convert", "-", "out.tiff", "--pipeline", "-"],
        &[
            "convert",
            "-",
            "out.png",
            "--pipeline",
            "-",
            "--resize",
            "0x",
        ],
        // 画像、テンプレート、ファイルのマスク
        &["find", "-", "-", "--mask", "missing.png"],
        &["find", "missing.png", "-", "--mask", "-"],
        &["find", "-", "missing.png", "--mask", "-"],
        &["info", "missing.png", "-", "-"],
    ] {
        let run = dir.run_with_input(args, &png);
        assert_eq!(
            run.failure(),
            "error[usage]: only one input can be - (standard input)",
            "{args:?}"
        );
        assert!(
            run.stderr
                .contains(&format!("\n\nUsage: miwake {} ", args[0])),
            "{args:?}: {run:?}"
        );
    }
    let run = dir.run_with_input(&["find", "-", "-", "--json"], &png);
    assert_eq!(
        run.error_json(),
        serde_json::json!({"error": {
            "kind": "usage",
            "message": "only one input can be - (standard input)"
        }})
    );
    assert!(!dir.path("out.png").exists());
}

/// 標準出力の読み手が先に閉じたら (`| head`)、何も報告せずに終わる。終了コードは、閉じなかった
/// ときと同じ (find の 0 と 1、info の先のファイルのエラーの 2)。
#[test]
fn a_closed_output_is_not_reported() {
    let (dir, img) = with_templates("errors_closed");
    let png = std::fs::read(dir.path("in.png")).unwrap();

    // find: 見つかれば 0、見つからなければ 1 (人向けでも JSON でも)
    for (template, code) in [("tpl.png", 0), ("other.png", 1)] {
        for json in [false, true] {
            let mut args = vec!["find", "-", template];
            if json {
                args.push("--json");
            }
            let run = dir.run_closed(&args, &png);
            assert_eq!((run.code, run.stderr.as_str()), (code, ""), "{args:?}");
        }
    }

    // info: 先に読めないファイルがあれば 2 で、そのエラーだけを書く
    for json in [false, true] {
        let mut args = vec!["info", "-", "in.png"];
        if json {
            args.push("--json");
        }
        let run = dir.run_closed(&args, &png);
        assert_eq!((run.code, run.stderr.as_str()), (0, ""), "{args:?}");
        args[2] = "missing.png";
        args.swap(1, 2);
        let run = dir.run_closed(&args, &png);
        assert_eq!(run.code, 2, "{args:?}: {run:?}");
        assert_eq!(run.stderr.lines().count(), 1, "{args:?}: {run:?}");
        assert!(run.stderr.contains("missing.png"), "{args:?}: {run:?}");
    }

    // convert: 画像を標準出力に書く
    let run = dir.run_closed(&["convert", "-", "-", "--format", "png", "--gray"], &png);
    assert_eq!((run.code, run.stderr.as_str()), (0, ""), "{run:?}");
    // convert --json: 画像はファイルに書き終え、要約を書くときに読み手が閉じている
    let run = dir.run_closed(&["convert", "-", "out.png", "--json"], &png);
    assert_eq!((run.code, run.stderr.as_str()), (0, ""), "{run:?}");
    assert!(dir.open("out.png").same_pixels(&img));
}

/// 入力のエラーには入力の名前を添える。
#[test]
fn input_errors_name_the_file() {
    let (dir, _) = with_input("errors_input");
    let run = dir.run(&["convert", "missing.png", "out.png"]);
    assert!(
        run.failure().starts_with("error[io]: missing.png: "),
        "{run:?}"
    );
    dir.file("bad.png", "not an image");
    let run = dir.run(&["convert", "bad.png", "out.png"]);
    assert_eq!(
        run.failure(),
        "error[unsupported_format]: bad.png: unrecognized image data (expected PNG, JPEG, WebP or \
         BMP)"
    );
    let run = dir.run_with_input(&["convert", "-", "out.png"], b"not an image");
    assert_eq!(
        run.failure(),
        "error[unsupported_format]: standard input: unrecognized image data (expected PNG, JPEG, \
         WebP or BMP)"
    );
}

/// `--help` と `--version` は成功で終わる。
#[test]
fn help_and_version() {
    let (dir, _) = with_input("errors_help");
    for args in [
        &["--help"][..],
        &["convert", "--help"],
        &["find", "-h"],
        &["info", "--help"],
    ] {
        let run = dir.run(args);
        run.success();
        assert!(run.stdout().contains("Usage: miwake"), "{run:?}");
    }
    let run = dir.run(&["--version"]);
    run.success();
    assert_eq!(
        run.stdout(),
        format!("miwake {}\n", env!("CARGO_PKG_VERSION"))
    );
}
