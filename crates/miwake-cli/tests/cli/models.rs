//! リリースをローカルに用意して、ネットワークを使わずにインストールを試す。

use std::fmt::Write as _;
use std::fs;

use miwake::ocr::{DEFAULT_DETECTOR_FILE, DEFAULT_MODEL_FILE, DEFAULT_SET_FILE, Engine};
use sha2::{Digest, Sha256};

use crate::Dir;

const SET: &str = "OCR-DEFAULT-SET.txt";
const RELEASED: &[u8] = include_bytes!("../../../../.github/model-inputs/OCR-DEFAULT-SET.txt");
const MODEL: &[u8] = include_bytes!("../../../miwake-nn/tests/data/tiny.mwk");
const DETECTOR: &[u8] = include_bytes!("../../../miwake-nn/tests/data/tiny-det.mwk");

fn release(dir: &Dir, set: &[u8]) -> String {
    let base = dir.path("release files");
    fs::create_dir_all(&base).unwrap();
    let mut sums = String::new();
    for (name, data) in [
        (SET, set),
        (DEFAULT_MODEL_FILE, MODEL),
        (DEFAULT_DETECTOR_FILE, DETECTOR),
    ] {
        fs::write(base.join(name), data).unwrap();
        for byte in Sha256::digest(data) {
            write!(sums, "{byte:02x}").unwrap();
        }
        writeln!(sums, "  {name}").unwrap();
    }
    fs::write(base.join("SHA256SUMS"), sums).unwrap();
    url::Url::from_directory_path(base).unwrap().into()
}

#[test]
fn install_and_reuse_a_release_in_the_selected_directory() {
    let dir = Dir::new("install");
    let base = release(&dir, RELEASED);
    let env = [
        ("MIWAKE_OCR_RELEASE_URL", base.as_str()),
        ("MIWAKE_MODEL_DIR", "models"),
    ];
    let run = dir.run_with_env(&["--json", "models", "install"], &env);
    assert_eq!(run.success().json()["model_dir"], "models");
    let models = dir.path("models");
    let engine = Engine::open_dir(&models).unwrap();
    assert_eq!(
        engine.model_path().unwrap(),
        models.join(DEFAULT_MODEL_FILE)
    );
    assert_eq!(
        engine.detector().unwrap().0,
        models.join(DEFAULT_DETECTOR_FILE)
    );
    assert_eq!(fs::read(models.join(DEFAULT_SET_FILE)).unwrap(), RELEASED);
    assert_eq!(fs::read_dir(&models).unwrap().count(), 3);

    // コマンドラインの指定は環境変数より優先する。
    let args = ["models", "install", "--model-dir", "another dir"];
    dir.run_with_env(&args, &env).success();
    assert!(dir.path("another dir").join(DEFAULT_SET_FILE).is_file());

    // 2 度目は SHA256SUMS だけがあればよい。
    for file in [SET, DEFAULT_MODEL_FILE, DEFAULT_DETECTOR_FILE] {
        fs::remove_file(dir.path("release files").join(file)).unwrap();
    }
    dir.run_with_env(&["models", "install"], &env).success();
}

#[test]
fn bad_downloads_leave_the_previous_files_intact() {
    let dir = Dir::new("bad_download");
    let base = release(&dir, RELEASED);
    let install = || {
        dir.run_with_env(
            &["models", "install", "--json"],
            &[
                ("MIWAKE_OCR_RELEASE_URL", &base),
                ("MIWAKE_MODEL_DIR", "models"),
            ],
        )
    };
    let models = dir.path("models");
    fs::create_dir(&models).unwrap();
    fs::write(models.join(DEFAULT_MODEL_FILE), "previous").unwrap();
    fs::write(
        dir.path("release files").join(DEFAULT_DETECTOR_FILE),
        "broken",
    )
    .unwrap();
    let error = install().error_json();
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("SHA-256 mismatch")
    );
    release(
        &dir,
        b"format=1\nrecognition=miwake-ocr-ja.mwk\ndetector=other.mwk\n",
    );
    assert_eq!(
        install().error_json()["error"]["kind"],
        "unsupported_format"
    );
    assert_eq!(fs::read_dir(&models).unwrap().count(), 1);
    assert_eq!(
        fs::read(models.join(DEFAULT_MODEL_FILE)).unwrap(),
        b"previous"
    );

    release(&dir, RELEASED);
    install().success();
    assert_eq!(fs::read(models.join(DEFAULT_MODEL_FILE)).unwrap(), MODEL);
}
