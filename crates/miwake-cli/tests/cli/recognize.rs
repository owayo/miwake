mod options;

use crate::{Dir, with_input};
use miwake::prelude::*;
use serde_json::{Value, json};

/// 試験用の小さな認識モデルと検出モデル。検出モデルは、どのページにもページ全体の枠を 1 つ返す。
const RECOGNITION: &[u8] = include_bytes!("../../../miwake-nn/tests/data/tiny.mwk");
const DETECTOR: &[u8] = include_bytes!("../../../miwake-nn/tests/data/tiny-det.mwk");
/// リリースが配る既定の組。
const RELEASED_SET: &str = include_str!("../../../../.github/model-inputs/OCR-DEFAULT-SET.txt");

/// 白いページの 6 行 (200 × 150)。学習した検出を使う大きさ。
fn page() -> Image {
    Image::from_fn_u8(200, 150, Layout::Gray, |x, y, _| {
        let (row, offset) = (y / 24, y % 24);
        let line = row < 6 && (6..18).contains(&offset) && (10..20 + 25 * row).contains(&x);
        if line && (x - 10) % (6 + 3 * row) < 2 + row {
            0
        } else {
            255
        }
    })
    .unwrap()
}

/// インストーラが置く形のモデルのディレクトリ (認識モデル・検出モデル・既定の組) に、`page.png` と
/// `in.png` (64 × 48) を足したもの。
fn installed(name: &str) -> Dir {
    let (dir, _) = with_input(name);
    dir.image("page.png", &page());
    dir.file("miwake-ocr-ja.mwk", RECOGNITION);
    dir.file("miwake-det-db-small.mwk", DETECTOR);
    dir.file("miwake-ocr-default.txt", RELEASED_SET);
    dir
}

/// `recognize <args> --model-dir . --format json` の出力。
fn read(dir: &Dir, args: &[&str]) -> Value {
    let line = [
        &["recognize"],
        args,
        &["--model-dir", ".", "--format", "json"],
    ]
    .concat();
    dir.run(&line).success().json()
}

/// ファイルの名前 (JSON の `path` の最後の要素)。
fn file_name(path: &Value) -> &str {
    let path = path.as_str().expect("a path");
    path.rsplit(['/', '\\']).next().unwrap()
}

#[test]
#[ignore = "requires miwake-ocr-ja.mwk in MIWAKE_MODEL_DIR"]
fn blank_page_through_stdin_and_default_model() {
    let dir = Dir::new("recognize_blank");
    let blank = Image::from_fn_u8(64, 32, Layout::Gray, |_, _, _| 255).unwrap();
    dir.image("blank.png", &blank);
    let input = std::fs::read(dir.path("blank.png")).unwrap();
    let run = dir.run_with_input(
        &["recognize", "-", "--format", "json", "--threads", "1"],
        &input,
    );
    assert_eq!(
        run.success().json()["pages"],
        json!([{"height": 32, "width": 64, "detection": {"method": "classic"}, "lines": []}]),
    );
    assert!(
        dir.run(&["recognize", "blank.png"])
            .success()
            .stdout
            .is_empty()
    );
}

#[test]
fn a_small_image_near_the_pixel_limit_is_read_without_the_detector_check() {
    let dir = installed("recognize_small_limit");
    let small = Image::from_fn_u8(128, 40, Layout::Gray, |x, y, _| {
        if (20..100).contains(&x) && (12..28).contains(&y) && (x / 4 + y / 4) % 2 == 0 {
            20
        } else {
            235
        }
    })
    .unwrap();
    dir.image("small.png", &small);
    // 画像は上限に収まり、検出モデルで確かめるための余白を足すと超える
    let args = [
        "recognize",
        "small.png",
        "--model-dir",
        ".",
        "--format",
        "json",
    ];
    let run = dir.run_with_env(&args, &[("MIWAKE_LIMIT_PIXELS", "10000")]);
    let detection = &run.success().json()["pages"][0]["detection"];
    assert_eq!(*detection, json!({"method": "classic"}));
}

#[test]
fn the_default_set_of_the_model_directory_selects_the_detector() {
    let dir = installed("recognize_set");
    // 無指定のページは、組の検出モデル (倍率 1。小さいページなので 1.5 倍に広げる) で読む。検出モデルを
    // 明示したときと同じ結果
    let default = read(&dir, &["page.png"]);
    assert_eq!(
        default["pages"][0]["detection"],
        json!({"method": "learned", "scale": 1.0, "effective_scale": 1.5})
    );
    assert_eq!(default["pages"][0]["lines"].as_array().unwrap().len(), 1);
    let models = &default["models"];
    assert_eq!(
        file_name(&models["recognition"]["path"]),
        "miwake-ocr-ja.mwk"
    );
    assert_eq!(
        file_name(&models["detector"]["path"]),
        "miwake-det-db-small.mwk"
    );
    // 変換元の重みの場所と SHA-256 (モデルのメタデータの出自)
    assert_eq!(models["recognition"]["source"]["path"], "tiny.onnx");
    assert_eq!(models["detector"]["source"]["path"], "db.onnx");
    for model in ["recognition", "detector"] {
        let digest = models[model]["source"]["sha256"].as_str().unwrap();
        assert_eq!(digest.len(), 64, "{model}");
    }
    assert_eq!(read(&dir, &["page.png", "--detector"]), default);
    assert_eq!(
        read(&dir, &["page.png", "--detector=miwake-det-db-small.mwk"])["pages"],
        default["pages"]
    );
    // テキストの出力は 1 行
    let text = dir.run(&["recognize", "page.png", "--model-dir", "."]);
    assert_eq!(text.success().stdout().lines().count(), 1);

    // 倍率は、既定の検出にも効く
    let tall = Image::from_fn_u8(128, 2176, Layout::Gray, |_, _, _| 255).unwrap();
    dir.image("tall.png", &tall);
    let whole = read(&dir, &["tall.png"]);
    assert_eq!(
        whole["pages"][0]["detection"],
        json!({"method": "learned", "scale": 1.0, "effective_scale": 0.5})
    );
    let part = read(&dir, &["tall.png", "--roi", "0,100,120,150"]);
    assert_eq!(
        part["pages"][0]["detection"],
        default["pages"][0]["detection"]
    );

    // 倍率を指定すれば、小さいページでもその倍率で読む
    for scale in [1.0, 1.5] {
        let scaled = read(&dir, &["page.png", "--detector-scale", &scale.to_string()]);
        assert_eq!(
            scaled["pages"][0]["detection"],
            json!({"method": "learned", "scale": scale, "effective_scale": scale})
        );
    }

    // 環境変数のディレクトリでも、同じ組を読む
    let model_dir = dir.path("");
    let model_dir = model_dir.to_str().unwrap();
    let run = dir.run_with_env(
        &["recognize", "page.png", "--format", "json"],
        &[("MIWAKE_MODEL_DIR", model_dir)],
    );
    assert_eq!(run.success().json()["pages"], default["pages"]);

    // --no-detector は古典的な検出。検出モデルは読み込まない
    let classic = read(&dir, &["page.png", "--no-detector"]);
    assert_eq!(
        classic["pages"][0]["detection"],
        json!({"method": "classic"})
    );
    assert_eq!(classic["pages"][0]["lines"].as_array().unwrap().len(), 6);
    assert_eq!(classic["models"]["detector"], Value::Null);
    assert_eq!(classic["models"]["recognition"], models["recognition"]);

    // 小さい画像は、検出モデルを読み込んでいても古典的な検出で読む
    let small = read(&dir, &["in.png"]);
    assert_eq!(small["pages"][0]["detection"], json!({"method": "classic"}));
    assert_eq!(small["models"], default["models"]);
    assert_eq!(
        small["pages"],
        read(&dir, &["in.png", "--no-detector"])["pages"]
    );
}

#[test]
fn a_directory_without_a_set_reads_as_before() {
    let dir = installed("recognize_no_set");
    std::fs::remove_file(dir.path("miwake-ocr-default.txt")).unwrap();
    let default = read(&dir, &["page.png"]);
    assert_eq!(
        default["pages"][0]["detection"],
        json!({"method": "classic"})
    );
    assert_eq!(default["pages"][0]["lines"].as_array().unwrap().len(), 6);
    assert_eq!(default["models"]["detector"], Value::Null);
    // 検出モデルのファイルが無くても同じ。--no-detector も同じ
    assert_eq!(read(&dir, &["page.png", "--no-detector"]), default);
    std::fs::remove_file(dir.path("miwake-det-db-small.mwk")).unwrap();
    assert_eq!(read(&dir, &["page.png"]), default);
    // 組のあるディレクトリの --no-detector とも同じ行
    let with_set = installed("recognize_no_set_reference");
    assert_eq!(
        read(&with_set, &["page.png", "--no-detector"])["pages"],
        default["pages"]
    );
    // 倍率だけを指定しても、検出モデルは選ばれない
    let error = dir
        .run(&[
            "recognize",
            "page.png",
            "--model-dir",
            ".",
            "--detector-scale",
            "1.5",
            "--format",
            "json",
        ])
        .error_json();
    assert_eq!(error["error"]["kind"], "invalid_argument");
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("detector_scale needs a detector")
    );
}

#[test]
fn a_set_that_names_a_missing_detector_is_an_error_unless_it_is_not_used() {
    let dir = installed("recognize_broken_set");
    std::fs::remove_file(dir.path("miwake-det-db-small.mwk")).unwrap();
    let error = dir
        .run(&[
            "recognize",
            "page.png",
            "--model-dir",
            ".",
            "--format",
            "json",
        ])
        .error_json();
    assert_eq!(error["error"]["kind"], "io");
    let message = error["error"]["message"].as_str().unwrap();
    assert!(message.contains("miwake-ocr-default.txt"), "{message}");
    assert!(message.contains("miwake-det-db-small.mwk"), "{message}");
    // 古典的な検出を選べば読める
    let classic = read(&dir, &["page.png", "--no-detector"]);
    assert_eq!(
        classic["pages"][0]["detection"],
        json!({"method": "classic"})
    );
    // 行を指定したときも、組の検出モデルは開かない。
    dir.file("none.json", "[]");
    for given in [&["--line"][..], &["--regions", "none.json"]] {
        let args = [&["page.png"][..], given].concat();
        let page = read(&dir, &args);
        assert_eq!(page["pages"][0]["detection"]["method"], "given");
        assert_eq!(page["models"]["detector"], Value::Null);
    }
    // 読めない設定は、どの選び方でも誤り
    dir.file("miwake-ocr-default.txt", "format = 2\n");
    for option in [&[][..], &["--no-detector"]] {
        let line = [
            &[
                "recognize",
                "page.png",
                "--model-dir",
                ".",
                "--format",
                "json",
            ],
            option,
        ]
        .concat();
        let error = dir.run(&line).error_json();
        assert_eq!(error["error"]["kind"], "unsupported_format");
    }
}

#[test]
fn no_detector_excludes_the_detector_options() {
    let dir = installed("recognize_no_detector_usage");
    for options in [
        &["--no-detector", "--detector"][..],
        &["--no-detector", "--detector=miwake-det-db-small.mwk"],
        &["--no-detector", "--detector-scale", "2"],
    ] {
        let line = [&["recognize", "page.png", "--model-dir", "."], options].concat();
        let failure = dir.run(&line);
        assert!(
            failure.failure().starts_with("error[usage]:"),
            "{options:?}: {failure:?}"
        );
    }
}

/// `recognize <args> --model-dir . --format json` のエラー。
fn error(dir: &Dir, args: &[&str]) -> Value {
    let line = [
        &["recognize"],
        args,
        &["--model-dir", ".", "--format", "json"],
    ]
    .concat();
    dir.run(&line).error_json()["error"].clone()
}

#[test]
fn regions_are_read_without_detecting_lines() {
    let dir = installed("recognize_regions");
    // ページを読んだ出力を、そのまま領域の一覧として渡せる。行を探さずに、同じ行を読む
    let classic = read(&dir, &["page.png", "--no-detector"]);
    let lines = classic["pages"][0]["lines"].as_array().unwrap();
    assert_eq!(lines.len(), 6);
    dir.file("lines.json", classic.to_string());
    let given = read(&dir, &["page.png", "--regions", "lines.json"]);
    dir.file("bom.json", format!("\u{feff}{classic}"));
    assert_eq!(read(&dir, &["page.png", "--regions", "bom.json"]), given);
    assert_eq!(given["pages"][0]["detection"], json!({"method": "given"}));
    assert_eq!(given["pages"][0]["lines"], classic["pages"][0]["lines"]);
    assert_eq!(
        (
            given["pages"][0]["width"].as_u64(),
            given["pages"][0]["height"].as_u64()
        ),
        (Some(200), Some(150))
    );
    // 既定の組に検出モデルがあっても、読み込まない
    assert_eq!(given["models"]["detector"], Value::Null);
    assert_eq!(
        given["models"]["recognition"],
        classic["models"]["recognition"]
    );

    // 領域の配列。渡した順に読み、向きを省いた領域は横書き
    let picked = json!([
        {"bbox": lines[4]["bbox"]},
        {"bbox": lines[0]["bbox"], "direction": "horizontal"},
    ])
    .to_string();
    dir.file("picked.json", &picked);
    let two = read(&dir, &["page.png", "--regions", "picked.json"]);
    assert_eq!(two["pages"][0]["lines"], json!([lines[4], lines[0]]));
    // 標準入力からも読める
    let piped = dir.run_with_input(
        &[
            "recognize",
            "page.png",
            "--regions",
            "-",
            "--model-dir",
            ".",
            "--format",
            "json",
        ],
        picked.as_bytes(),
    );
    assert_eq!(piped.success().json(), two);
    // テキストは領域ごとに 1 行
    let text = dir.run(&[
        "recognize",
        "page.png",
        "--regions",
        "picked.json",
        "--model-dir",
        ".",
    ]);
    assert_eq!(text.success().stdout().lines().count(), 2);

    // 縦書きの領域は、回して読む。矩形と向きは渡したまま返す
    let column =
        json!([{"bbox": {"x": 150, "y": 0, "width": 12, "height": 150}, "direction": "vertical"}]);
    dir.file("column.json", column.to_string());
    let vertical = read(&dir, &["page.png", "--regions", "column.json"]);
    let line = &vertical["pages"][0]["lines"][0];
    assert_eq!(
        (&line["bbox"], &line["direction"]),
        (&column[0]["bbox"], &json!("vertical"))
    );
    assert_eq!(line["ruby"], json!([]));

    // 領域が無ければ行も無く、テキストには何も書かない
    dir.file("none.json", "[]");
    let none = read(&dir, &["page.png", "--regions", "none.json"]);
    assert_eq!(none["pages"][0]["detection"], json!({"method": "given"}));
    assert_eq!(none["pages"][0]["lines"], json!([]));
    let text = dir.run(&[
        "recognize",
        "page.png",
        "--regions",
        "none.json",
        "--model-dir",
        ".",
    ]);
    assert!(text.success().stdout.is_empty());
}

#[test]
fn the_whole_image_is_read_as_one_line() {
    let dir = installed("recognize_line");
    let whole = json!({"x": 0, "y": 0, "width": 200, "height": 150});
    for (option, direction) in [
        ("--line", "horizontal"),
        ("--line=horizontal", "horizontal"),
        ("--line=vertical", "vertical"),
    ] {
        let page = read(&dir, &["page.png", option]);
        assert_eq!(
            page["pages"][0]["detection"],
            json!({"method": "given"}),
            "{option}"
        );
        let lines = page["pages"][0]["lines"].as_array().unwrap();
        assert_eq!(lines.len(), 1, "{option}");
        assert_eq!(
            (&lines[0]["bbox"], &lines[0]["direction"]),
            (&whole, &json!(direction))
        );
        assert_eq!(page["models"]["detector"], Value::Null);
    }
    // 同じ領域を一覧で渡すのと同じ
    dir.file(
        "whole.json",
        json!([{"bbox": whole, "direction": "vertical"}]).to_string(),
    );
    assert_eq!(
        read(&dir, &["page.png", "--line=vertical"]),
        read(&dir, &["page.png", "--regions", "whole.json"])
    );
    // 行を 1 つ切り出した画像は、行を探して読むと、もう一度 行の検出が走る。--line は全体を 1 行に読む
    let text = dir.run(&["recognize", "in.png", "--line", "--model-dir", "."]);
    assert_eq!(text.success().stdout().lines().count(), 1);
    // 値は = でつなぐ (離した語は画像の名前になる)
    let failure = dir.run(&[
        "recognize",
        "--line",
        "vertical",
        "page.png",
        "--model-dir",
        ".",
    ]);
    assert!(
        failure.failure().starts_with("error[usage]:"),
        "{failure:?}"
    );
}

#[test]
fn regions_and_the_whole_line_exclude_the_detection_options() {
    let dir = installed("recognize_regions_usage");
    dir.file("none.json", "[]");
    for given in [
        &["--regions", "none.json"][..],
        &["--line"],
        &["--line=vertical"],
    ] {
        for option in [
            &["--detector"][..],
            &["--detector=miwake-det-db-small.mwk"],
            &["--no-detector"],
            &["--detector-scale", "2"],
            &["--ruby"],
        ] {
            let line = [
                &["recognize", "page.png", "--model-dir", "."],
                given,
                option,
            ]
            .concat();
            let failure = dir.run(&line);
            assert!(
                failure.failure().starts_with("error[usage]:"),
                "{given:?} {option:?}: {failure:?}"
            );
        }
    }
    let both = dir.run(&[
        "recognize",
        "page.png",
        "--regions",
        "none.json",
        "--line",
        "--model-dir",
        ".",
    ]);
    assert!(both.failure().starts_with("error[usage]:"), "{both:?}");
    let automatic = dir.run(&[
        "recognize",
        "page.png",
        "--trim-line-margins",
        "--model-dir",
        ".",
    ]);
    assert!(
        automatic.failure().starts_with("error[usage]:"),
        "{automatic:?}"
    );
    for given in [&["--line"][..], &["--regions", "none.json"]] {
        let args = [&["page.png", "--trim-line-margins"][..], given].concat();
        let page = read(&dir, &args);
        assert_eq!(page["pages"][0]["detection"]["method"], "given");
    }
    // 画像と領域の一覧の両方を標準入力からは読めない
    let stdin = dir.run_with_input(
        &["recognize", "-", "--regions", "-", "--model-dir", "."],
        b"[]",
    );
    assert!(
        stdin.failure().contains("only one input can be -"),
        "{stdin:?}"
    );
    // ほかの設定は、行を探して読むときと同じに効く
    let restricted = read(
        &dir,
        &[
            "page.png",
            "--line",
            "--mode",
            "accurate",
            "--charset",
            "jis",
            "--threads",
            "1",
        ],
    );
    assert_eq!(restricted["pages"][0]["lines"].as_array().unwrap().len(), 1);
}

#[test]
fn malformed_and_misplaced_regions_are_reported_with_their_index() {
    let dir = installed("recognize_regions_errors");
    let message = |name: &str, content: &str| {
        dir.file(name, content);
        let error = error(&dir, &["page.png", "--regions", name]);
        assert_eq!(error["kind"], "invalid_argument", "{content}");
        error["message"].as_str().unwrap().to_string()
    };
    let inside = r#"{"bbox": {"x": 0, "y": 0, "width": 200, "height": 150}}"#;
    // 読めない一覧。ファイルの名前と、何番目の領域のどこかを添える
    let text = message("broken.json", "[");
    assert!(
        text.contains("broken.json") && text.contains("the regions are not JSON"),
        "{text}"
    );
    let text = message("shape.json", r#"{"lines": []}"#);
    assert!(text.contains("expected an array of regions"), "{text}");
    let text = message(
        "field.json",
        &format!(r#"[{inside}, {{"bbox": {{"x": 0, "y": 0, "width": -3, "height": 4}}}}]"#),
    );
    assert!(
        text.contains("field.json") && text.contains("regions[1].bbox.width"),
        "{text}"
    );
    let text = message(
        "direction.json",
        r#"[{"bbox": {"x": 0, "y": 0, "width": 3, "height": 4}, "direction": "up"}]"#,
    );
    assert!(text.contains("regions[0].direction"), "{text}");
    // 空の矩形と、画像の外に出る矩形
    let text = message(
        "empty.json",
        &format!(r#"[{inside}, {{"bbox": {{"x": 5, "y": 5, "width": 0, "height": 4}}}}]"#),
    );
    assert!(text.contains("regions[1] is empty"), "{text}");
    let text = message(
        "outside.json",
        &format!(
            r#"[{inside}, {inside}, {{"bbox": {{"x": 190, "y": 0, "width": 11, "height": 4}}}}]"#
        ),
    );
    assert!(
        text.contains("regions[2]") && text.contains("outside the 200x150 image"),
        "{text}"
    );
    // 無い一覧
    let missing = error(&dir, &["page.png", "--regions", "missing.json"]);
    assert_eq!(missing["kind"], "io");
    assert!(
        missing["message"]
            .as_str()
            .unwrap()
            .contains("missing.json")
    );
}

#[test]
fn without_a_set_the_detector_is_opt_in_and_validates_the_model_kind() {
    let (dir, _) = with_input("recognize_detector");
    std::fs::write(dir.path("miwake-ocr-ja.mwk"), RECOGNITION).unwrap();
    std::fs::write(dir.path("miwake-det-db-small.mwk"), RECOGNITION).unwrap();
    dir.run(&["recognize", "in.png", "--model-dir", "."])
        .success();
    for option in ["--detector", "--detector=miwake-det-db-small.mwk"] {
        let err = dir
            .run(&[
                "recognize",
                "in.png",
                "--model-dir",
                ".",
                option,
                "--format",
                "json",
            ])
            .error_json();
        assert!(
            err["error"]["message"]
                .as_str()
                .unwrap()
                .contains("DB text detection model")
        );
    }
}

#[test]
fn an_existing_v6_installation_uses_the_filename_in_its_set() {
    let (dir, _) = with_input("recognize_installed_v6");
    dir.file("miwake-ocr-ja-current.mwk", RECOGNITION);
    dir.file("miwake-det-db-small.mwk", DETECTOR);
    dir.file("miwake-ocr-default.txt", "format = 1\nrecognition = miwake-ocr-ja-current.mwk\ndetector = miwake-det-db-small.mwk\ndetector-scale = 1\n");
    read(&dir, &["in.png"]);
}

#[test]
fn missing_explicit_model_is_an_error() {
    let (dir, _) = with_input("recognize_missing");
    let run = dir.run(&[
        "recognize",
        "in.png",
        "--model-dir",
        "missing",
        "--format",
        "json",
    ]);
    assert!(run.stdout.is_empty());
    let error = run.error_json();
    assert_eq!(error["error"]["kind"], "io");
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("miwake-ocr-ja.mwk")
    );
}

#[test]
fn corrupt_input_reports_a_decode_error() {
    let dir = Dir::new("recognize_corrupt");
    dir.file("bad.png", b"\x89PNG\r\n\x1a\n");
    let run = dir.run(&["recognize", "bad.png", "--json"]);
    assert_eq!(run.error_json()["error"]["kind"], "decode");
}
