//! 読んだ JSON の値から、領域の一覧を作る。形式は、親のモジュールの説明にある。
//!
//! `examples/prepare_inputs.rs` も、このファイルを `#[path]` で取り込んで使う。例の側には親の
//! モジュールが無いので、ここでは外のクレートの項目だけを使う (`super` と `crate` の項目は
//! 使わない)。

use miwake::ocr::{Direction, LineRegion};
use miwake::{Error, Rect, Result};
use serde_json::Value;

/// 読んだ JSON の値から、領域の一覧を作る。
pub(super) fn from_value(value: &Value) -> Result<Vec<LineRegion>> {
    let shape = "expected an array of regions, or the JSON output of recognize";
    let regions = match value {
        Value::Array(regions) => regions,
        Value::Object(document) => {
            let pages = document
                .get("pages")
                .and_then(Value::as_array)
                .ok_or_else(|| Error::invalid(shape))?;
            // ほかの画像の領域を黙って読まないよう、ページが 1 つの出力だけを受け付ける
            let [page] = pages.as_slice() else {
                return Err(Error::invalid(format!(
                    "expected the output of one image, found {} pages",
                    pages.len()
                )));
            };
            page.get("lines")
                .and_then(Value::as_array)
                .ok_or_else(|| Error::invalid("pages[0].lines must be an array"))?
        }
        _ => return Err(Error::invalid(shape)),
    };
    regions
        .iter()
        .enumerate()
        .map(|(i, item)| region(item).map_err(|what| Error::invalid(format!("regions[{i}]{what}"))))
        .collect()
}

/// 1 つの領域。誤りは、`regions[i]` に続ける文で返す。
fn region(item: &Value) -> std::result::Result<LineRegion, String> {
    let bbox = item
        .get("bbox")
        .and_then(Value::as_object)
        .ok_or(".bbox must be an object with x, y, width and height")?;
    let field = |name: &str| {
        bbox.get(name)
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| format!(".bbox.{name} must be an integer from 0 to {}", u32::MAX))
    };
    let rect = Rect::new(field("x")?, field("y")?, field("width")?, field("height")?);
    let direction = match item.get("direction") {
        None => Direction::Horizontal,
        Some(Value::String(name)) if name == "horizontal" => Direction::Horizontal,
        Some(Value::String(name)) if name == "vertical" => Direction::Vertical,
        Some(other) => {
            return Err(format!(
                ".direction must be \"horizontal\" or \"vertical\", not {other}"
            ));
        }
    };
    Ok(LineRegion::new(rect).direction(direction))
}
