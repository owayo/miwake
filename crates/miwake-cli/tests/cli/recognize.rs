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
    dir.file("miwake-ocr-ja-current.mwk", RECOGNITION);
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
fn the_default_set_of_the_model_directory_selects_the_detector() {
    let dir = installed("recognize_set");
    // 無指定のページは、組の検出モデル (倍率 1) で読む。検出モデルを明示したときと同じ結果
    let default = read(&dir, &["page.png"]);
    assert_eq!(
        default["pages"][0]["detection"],
        json!({"method": "learned", "scale": 1.0})
    );
    assert_eq!(default["pages"][0]["lines"].as_array().unwrap().len(), 1);
    let models = &default["models"];
    assert_eq!(
        file_name(&models["recognition"]["path"]),
        "miwake-ocr-ja-current.mwk"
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
    let scaled = read(&dir, &["page.png", "--detector-scale", "1.5"]);
    assert_eq!(
        scaled["pages"][0]["detection"],
        json!({"method": "learned", "scale": 1.5})
    );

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
    // v26.12.105 のインストーラが作るディレクトリ: 検出モデルはあるが、組の設定は無い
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
fn model_directory_prefers_the_installed_selection_and_reads_legacy_directories() {
    let (dir, _) = with_input("recognize_selection");
    let run = || {
        dir.run(&[
            "recognize",
            "in.png",
            "--model-dir",
            ".",
            "--format",
            "json",
        ])
    };
    std::fs::write(dir.path("miwake-ocr-ja.mwk"), RECOGNITION).unwrap();
    run().success();
    std::fs::write(
        dir.path("miwake-ocr-ja-current.mwk"),
        b"invalid selected model",
    )
    .unwrap();
    let error = run().error_json();
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("miwake-ocr-ja-current.mwk")
    );
    std::fs::write(dir.path("miwake-ocr-ja-current.mwk"), RECOGNITION).unwrap();
    std::fs::write(dir.path("miwake-ocr-ja.mwk"), b"invalid legacy model").unwrap();
    run().success();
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
