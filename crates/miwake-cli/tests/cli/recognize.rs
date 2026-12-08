use crate::{Dir, with_input};
use miwake::prelude::*;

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
        run.success().json(),
        serde_json::json!({"pages": [{"height": 32, "width": 64, "lines": []}]}),
    );
    assert!(
        dir.run(&["recognize", "blank.png"])
            .success()
            .stdout
            .is_empty()
    );
}

#[test]
fn detector_is_opt_in_and_validates_the_model_kind() {
    let (dir, _) = with_input("recognize_detector");
    let tiny = include_bytes!("../../../miwake-nn/tests/data/tiny.mwk");
    std::fs::write(dir.path("miwake-ocr-ja.mwk"), tiny).unwrap();
    std::fs::write(dir.path("miwake-det-db-small.mwk"), tiny).unwrap();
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
    let tiny = include_bytes!("../../../miwake-nn/tests/data/tiny.mwk");
    std::fs::write(dir.path("miwake-ocr-ja.mwk"), tiny).unwrap();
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
    std::fs::write(dir.path("miwake-ocr-ja-current.mwk"), tiny).unwrap();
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
