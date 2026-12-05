//! JSON output shared by single-image and batch recognition.

use miwake::Rect;
use miwake::ocr::{Direction, OcrResult, TextLine};
use serde_json::{Value, json};

pub(crate) fn document(page: &OcrResult) -> Value {
    let lines: Vec<_> = page.lines.iter().map(line_json).collect();
    json!({"pages": [{"width": page.width, "height": page.height, "lines": lines}]})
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
