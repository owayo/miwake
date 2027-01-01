//! モデルのディレクトリの既定の組と、検出モデルの選び方。
//!
//! モデルは miwake-nn の試験用の小さなもの。検出モデル (`tiny-det.mwk`) は、どのページにも
//! ページ全体の枠を 1 つ返すので、学習した検出を使ったかどうかが行の数に出る。

use std::path::Path;

use miwake_core::{ErrorKind, Image, Layout};
use miwake_ocr::{
    DEFAULT_DETECTOR_FILE, DEFAULT_MODEL_FILE, DEFAULT_SET_FILE, Detection, DetectorChoice, Engine,
    EngineOptions, OcrResult, Options,
};

const RECOGNITION: &[u8] = include_bytes!("../../miwake-nn/tests/data/tiny.mwk");
const DETECTOR: &[u8] = include_bytes!("../../miwake-nn/tests/data/tiny-det.mwk");
/// リリースが配る組。
const RELEASED_SET: &str = include_str!("../../../.github/model-inputs/OCR-DEFAULT-SET.txt");

/// `files` を置いたモデルのディレクトリ。
fn directory(files: &[(&str, &[u8])]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    for (name, bytes) in files {
        std::fs::write(dir.path().join(name), bytes).unwrap();
    }
    dir
}

/// リリースの組どおりに、認識モデル・検出モデル・設定を置いたディレクトリ。
fn installed() -> tempfile::TempDir {
    directory(&[
        (DEFAULT_MODEL_FILE, RECOGNITION),
        (DEFAULT_DETECTOR_FILE, DETECTOR),
        (DEFAULT_SET_FILE, RELEASED_SET.as_bytes()),
    ])
}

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

/// 学習した検出を使わない大きさの画像 (短い辺が 64 px)。
fn small() -> Image {
    Image::from_fn_u8(160, 64, Layout::Gray, |x, y, _| {
        let row = (8..20).contains(&y) || (40..52).contains(&y);
        if row && (10..140).contains(&x) && x % 20 < 9 {
            0
        } else {
            255
        }
    })
    .unwrap()
}

fn read(engine: &Engine, image: &Image) -> OcrResult {
    engine.recognize(image, &Options::default()).unwrap()
}

/// 開けないことを確かめ、エラーの種類と文を返す。
fn open_error(dir: &Path, options: &EngineOptions) -> (ErrorKind, String) {
    match Engine::open_dir_with(dir, options) {
        Ok(_) => panic!("the directory was opened"),
        Err(e) => (e.kind(), e.to_string()),
    }
}

fn set(lines: &str) -> Vec<u8> {
    format!("format = 1\n{lines}").into_bytes()
}

#[test]
fn a_directory_with_a_set_reads_pages_with_its_detector() {
    let dir = installed();
    let recognition = dir.path().join(DEFAULT_MODEL_FILE);
    let detector = dir.path().join(DEFAULT_DETECTOR_FILE);
    let engine = Engine::open_dir(dir.path()).unwrap();
    assert_eq!(engine.model_path(), Some(recognition.as_path()));
    assert_eq!(engine.detector(), Some((detector.as_path(), 1.0)));
    assert!(engine.detector_model().is_some());

    // ページは学習した検出で読む。小さいページなので、入力を 1.5 倍に広げる。検出モデルとその倍率を明示して
    // 付けたエンジンと同じ行になる
    let learned = read(&engine, &page());
    assert_eq!(learned.detection, Detection::Learned { scale: 1.0 });
    assert_eq!(learned.effective_detector_scale, Some(1.5));
    assert_eq!(learned.lines.len(), 1);
    let explicit = |scale| {
        let engine = Engine::open(&recognition).unwrap();
        read(&engine.with_detector(&detector, scale).unwrap(), &page())
    };
    assert_eq!(explicit(1.5).lines, learned.lines);
    // 倍率を明示したエンジンは、小さいページでも広げない
    assert_eq!(explicit(1.0).effective_detector_scale, Some(1.0));

    // 古典的な検出を選ぶと、組の検出モデルは読み込まない。認識モデルだけのエンジンと同じ結果
    let classic = EngineOptions::new().detector(DetectorChoice::Classic);
    let classic = Engine::open_dir_with(dir.path(), &classic).unwrap();
    assert_eq!(classic.model_path(), Some(recognition.as_path()));
    assert_eq!(classic.detector(), None);
    assert!(classic.detector_model().is_none());
    let lines = read(&classic, &page());
    assert_eq!(lines.detection, Detection::Classic);
    assert_eq!(lines.lines.len(), 6);
    assert_eq!(lines, read(&Engine::open(&recognition).unwrap(), &page()));

    // 小さい画像は、検出モデルがあっても古典的な検出で読む
    let tiny = read(&engine, &small());
    assert_eq!(tiny.detection, Detection::Classic);
    assert_eq!(tiny, read(&classic, &small()));
    assert_eq!(tiny.lines.len(), 2);
}

#[test]
fn the_scale_and_the_explicit_choices_replace_those_of_the_set() {
    let dir = directory(&[
        (DEFAULT_MODEL_FILE, RECOGNITION),
        (DEFAULT_DETECTOR_FILE, DETECTOR),
        ("other-det.mwk", DETECTOR),
        (
            DEFAULT_SET_FILE,
            &set("recognition = miwake-ocr-ja.mwk\ndetector = other-det.mwk\ndetector-scale = 2\n"),
        ),
    ]);
    let open = |options: EngineOptions| Engine::open_dir_with(dir.path(), &options).unwrap();
    let path = |name: &str| dir.path().join(name);
    // 既定は組の検出モデルと倍率。倍率を指定すれば、その値
    let engine = open(EngineOptions::new());
    assert_eq!(
        engine.detector(),
        Some((path("other-det.mwk").as_path(), 2.0))
    );
    assert_eq!(
        read(&engine, &page()).detection,
        Detection::Learned { scale: 2.0 }
    );
    let engine = open(EngineOptions::new().detector_scale(1.5));
    assert_eq!(
        engine.detector(),
        Some((path("other-det.mwk").as_path(), 1.5))
    );
    assert_eq!(
        read(&engine, &page()).detection,
        Detection::Learned { scale: 1.5 }
    );
    // 明示した検出モデルは、組の倍率を引き継がない
    let engine = open(EngineOptions::new().detector(DetectorChoice::Installed));
    assert_eq!(
        engine.detector(),
        Some((path(DEFAULT_DETECTOR_FILE).as_path(), 1.0))
    );
    let file = DetectorChoice::File(path("other-det.mwk"));
    let engine = open(EngineOptions::new().detector(file.clone()));
    assert_eq!(
        engine.detector(),
        Some((path("other-det.mwk").as_path(), 1.0))
    );
    let engine = open(EngineOptions::new().detector(file).detector_scale(0.5));
    assert_eq!(
        engine.detector(),
        Some((path("other-det.mwk").as_path(), 0.5))
    );
    // 検出モデルを使わないのに倍率を指定するのは誤り (1 でも)。倍率は正の有限の数
    let classic = EngineOptions::new()
        .detector(DetectorChoice::Classic)
        .detector_scale(1.0);
    let (kind, message) = open_error(dir.path(), &classic);
    assert_eq!(kind, ErrorKind::InvalidArgument);
    assert!(
        message.contains("detector_scale needs a detector"),
        "{message}"
    );
    for scale in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let (kind, message) = open_error(dir.path(), &EngineOptions::new().detector_scale(scale));
        assert_eq!(kind, ErrorKind::InvalidArgument, "{scale}");
        assert_eq!(message, "detector scale must be positive and finite");
    }
}

#[test]
fn a_directory_without_a_set_keeps_classic_detection() {
    let dir = directory(&[
        (DEFAULT_MODEL_FILE, RECOGNITION),
        (DEFAULT_DETECTOR_FILE, DETECTOR),
    ]);
    let engine = Engine::open_dir(dir.path()).unwrap();
    assert_eq!(
        engine.model_path(),
        Some(dir.path().join(DEFAULT_MODEL_FILE).as_path())
    );
    assert_eq!(engine.detector(), None);
    let lines = read(&engine, &page());
    assert_eq!(lines.detection, Detection::Classic);
    assert_eq!(lines.lines.len(), 6);
    // 置かれた検出モデルは、明示すれば使える
    let installed = EngineOptions::new().detector(DetectorChoice::Installed);
    let engine = Engine::open_dir_with(dir.path(), &installed).unwrap();
    assert_eq!(
        read(&engine, &page()).detection,
        Detection::Learned { scale: 1.0 }
    );
    // 倍率だけを指定しても、検出モデルは選ばれない
    let (kind, _) = open_error(dir.path(), &EngineOptions::new().detector_scale(1.5));
    assert_eq!(kind, ErrorKind::InvalidArgument);

    // 無指定では壊れた検出モデルを読まない。明示すればエラーになる
    let dir = directory(&[
        (DEFAULT_MODEL_FILE, RECOGNITION),
        (DEFAULT_DETECTOR_FILE, b"not a model"),
    ]);
    let engine = Engine::open_dir(dir.path()).unwrap();
    assert_eq!(
        engine.model_path(),
        Some(dir.path().join(DEFAULT_MODEL_FILE).as_path())
    );
    let (kind, message) = open_error(dir.path(), &installed);
    assert_ne!(kind, ErrorKind::InvalidArgument);
    assert!(message.contains(DEFAULT_DETECTOR_FILE), "{message}");
}

#[test]
fn a_broken_recognition_model_takes_precedence_over_a_broken_detector() {
    let dir = directory(&[
        (DEFAULT_MODEL_FILE, b"broken recognition"),
        (DEFAULT_DETECTOR_FILE, b"broken detector"),
        (DEFAULT_SET_FILE, RELEASED_SET.as_bytes()),
    ]);
    let classic = EngineOptions::new().detector(DetectorChoice::Classic);
    let expected = open_error(dir.path(), &classic);
    assert!(expected.1.contains(DEFAULT_SET_FILE));
    assert!(expected.1.contains(DEFAULT_MODEL_FILE));
    let err = Engine::open_dir(dir.path()).unwrap_err();
    assert_eq!((err.kind(), err.to_string()), expected);
}

#[test]
fn a_set_that_cannot_be_followed_is_an_error() {
    let default = EngineOptions::new();
    let classic = EngineOptions::new().detector(DetectorChoice::Classic);
    let with = |lines: &str, extra: &[(&str, &[u8])]| {
        let mut files: Vec<(&str, &[u8])> = vec![(DEFAULT_MODEL_FILE, RECOGNITION)];
        files.extend_from_slice(extra);
        let dir = directory(&files);
        std::fs::write(dir.path().join(DEFAULT_SET_FILE), set(lines)).unwrap();
        dir
    };
    // 組が指す検出モデルが無い。古典的な検出に切り替えず、設定と検出モデルの場所を伝える
    let dir = with("recognition = miwake-ocr-ja.mwk\ndetector = det.mwk\n", &[]);
    let (kind, message) = open_error(dir.path(), &default);
    assert_eq!(kind, ErrorKind::Io);
    assert!(message.contains(DEFAULT_SET_FILE), "{message}");
    assert!(message.contains("det.mwk"), "{message}");
    // 古典的な検出を明示すれば、組の検出モデルは読まないので開ける
    assert!(Engine::open_dir_with(dir.path(), &classic).is_ok());

    // 組が指す検出モデルが、検出モデルではない
    let dir = with(
        "recognition = miwake-ocr-ja.mwk\ndetector = det.mwk\n",
        &[("det.mwk", RECOGNITION)],
    );
    let (kind, message) = open_error(dir.path(), &default);
    assert_eq!(kind, ErrorKind::UnsupportedFormat);
    assert!(message.contains("DB text detection model"), "{message}");

    // 組が指す認識モデルが無い。選択したモデルがあっても、それには切り替えない
    let dir = with("recognition = missing.mwk\n", &[]);
    for options in [&default, &classic] {
        let (kind, message) = open_error(dir.path(), options);
        assert_eq!(kind, ErrorKind::Io);
        assert!(message.contains("missing.mwk"), "{message}");
    }

    // 認識モデルは組のもの。選択したモデルの名前のファイルが壊れていても読まない
    let dir = directory(&[
        (DEFAULT_MODEL_FILE, b"not a model"),
        ("rec.mwk", RECOGNITION),
        (DEFAULT_SET_FILE, &set("recognition = rec.mwk\n")),
    ]);
    let engine = Engine::open_dir(dir.path()).unwrap();
    assert_eq!(
        engine.model_path(),
        Some(dir.path().join("rec.mwk").as_path())
    );
    assert_eq!(engine.detector(), None);

    // 読めない設定と、新しい版の設定。どの選び方でも誤り
    for (text, expected) in [
        (
            "format = 1\nrecognition = miwake-ocr-ja.mwk\ndetecotr = det.mwk\n",
            ErrorKind::Decode,
        ),
        (
            "format = 2\nrecognition = miwake-ocr-ja.mwk\n",
            ErrorKind::UnsupportedFormat,
        ),
        ("", ErrorKind::Decode),
    ] {
        let dir = directory(&[
            (DEFAULT_MODEL_FILE, RECOGNITION),
            (DEFAULT_SET_FILE, text.as_bytes()),
        ]);
        for options in [&default, &classic] {
            let (kind, message) = open_error(dir.path(), options);
            assert_eq!(kind, expected, "{text:?}");
            assert!(message.contains(DEFAULT_SET_FILE), "{message}");
        }
    }
}

#[test]
fn one_model_opens_without_the_set_of_its_directory() {
    let dir = installed();
    let recognition = dir.path().join(DEFAULT_MODEL_FILE);
    let detector = dir.path().join(DEFAULT_DETECTOR_FILE);
    // 認識モデルを 1 つ指定すると、同じディレクトリの組は読まない
    let engine = Engine::open(&recognition).unwrap();
    assert_eq!(engine.detector(), None);
    assert_eq!(read(&engine, &page()).detection, Detection::Classic);
    let engine = Engine::open_with(&recognition, &EngineOptions::new()).unwrap();
    assert_eq!(engine.detector(), None);
    // 置かれた検出モデルは、認識モデルと同じディレクトリから読む
    let installed = EngineOptions::new()
        .detector(DetectorChoice::Installed)
        .detector_scale(1.5);
    let engine = Engine::open_with(&recognition, &installed).unwrap();
    assert_eq!(engine.detector(), Some((detector.as_path(), 1.5)));
    assert_eq!(
        read(&engine, &page()).detection,
        Detection::Learned { scale: 1.5 }
    );
    let file = EngineOptions::new().detector(DetectorChoice::File(detector.clone()));
    let engine = Engine::open_with(&recognition, &file).unwrap();
    assert_eq!(engine.detector(), Some((detector.as_path(), 1.0)));
    // 検出モデルを選ばないのに倍率を指定するのは誤り
    let scaled = EngineOptions::new().detector_scale(1.0);
    let error = Engine::open_with(&recognition, &scaled).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);

    // 倍率の範囲は、認識モデルのファイルを開く前に確かめる
    let invalid = installed.detector_scale(0.0);
    let error = Engine::open_with(dir.path().join("missing.mwk"), &invalid).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidArgument);
    assert_eq!(
        error.to_string(),
        "detector scale must be positive and finite"
    );
}
