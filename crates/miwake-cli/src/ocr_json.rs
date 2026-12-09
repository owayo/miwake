//! JSON output shared by single-image and batch recognition.

use std::path::Path;

use miwake::Rect;
use miwake::ocr::{Detection, Direction, Engine, OcrResult, TextLine};
use serde_json::{Value, json};

/// 1 枚の画像の結果。`pages[0]` に画像の大きさ、行の検出の方式、読んだ行を書き、`models` に
/// エンジンが読み込んだモデルを書く。
pub(crate) fn document(engine: &Engine, page: &OcrResult) -> Value {
    let lines: Vec<_> = page.lines.iter().map(line_json).collect();
    json!({
        "pages": [{
            "width": page.width,
            "height": page.height,
            "detection": detection_json(page.detection),
            "lines": lines,
        }],
        "models": models_json(engine),
    })
}

/// その画像の行を見つけるのに使った方式。`scale` は学習した検出のときだけ (指定した入力の倍率)。
fn detection_json(detection: Detection) -> Value {
    match detection {
        Detection::Learned { scale } => json!({"method": detection.name(), "scale": scale}),
        _ => json!({"method": detection.name()}),
    }
}

/// 読み込んだモデル。`path` は読んだファイル、`source` は変換元の重み (上流での場所と SHA-256)。
/// 検出モデルを読み込んでいなければ `detector` は null。
fn models_json(engine: &Engine) -> Value {
    let model = |path: Option<&Path>, source: &str, sha256: &str| {
        json!({
            "path": path.map(|p| p.display().to_string()),
            "source": {"path": source, "sha256": sha256},
        })
    };
    let recognition = &engine.model().meta().provenance().model;
    json!({
        "recognition": model(engine.model_path(), &recognition.path, &recognition.sha256),
        "detector": match (engine.detector(), engine.detector_model()) {
            (Some((path, _)), Some(detector)) => {
                let source = &detector.meta().provenance().model;
                model(Some(path), &source.path, &source.sha256)
            }
            _ => Value::Null,
        },
    })
}

fn rect(r: &Rect) -> Value {
    json!({"x": r.x, "y": r.y, "width": r.width, "height": r.height})
}

fn line_json(line: &TextLine) -> Value {
    let direction = match line.direction {
        Direction::Horizontal => "horizontal",
        Direction::Vertical => "vertical",
    };
    json!({
        "text": line.text,
        "bbox": rect(&line.bbox),
        "confidence": line.confidence,
        "direction": direction,
        "ruby": line.ruby.iter().map(rect).collect::<Vec<_>>(),
    })
}
