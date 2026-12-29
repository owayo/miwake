//! `recognize --regions` の領域の一覧 (JSON) を読む。
//!
//! 一覧は、領域の配列か、`recognize --format json` の出力 (ページが 1 つのもの)。
//!
//! ```json
//! [{"bbox": {"x": 40, "y": 600, "width": 1200, "height": 48}},
//!  {"bbox": {"x": 1180, "y": 80, "width": 40, "height": 400}, "direction": "vertical"}]
//! ```
//!
//! 領域は `bbox` (`x`・`y`・`width`・`height`。0 以上の整数) と `direction` (`horizontal` か
//! `vertical`。省くと `horizontal`) を持つ。ほかのキー (`text`・`confidence`・`ruby`) は読まない
//! ので、出力の `lines` をそのまま渡せる。

mod value;

use miwake::ocr::LineRegion;
use miwake::{Error, Result};
use serde_json::Value;
use value::from_value;

/// 領域の一覧の JSON を読む。
pub(crate) fn parse(bytes: &[u8]) -> Result<Vec<LineRegion>> {
    let value: Value = serde_json::from_slice(crate::input::json_bytes(bytes)?)
        .map_err(|e| Error::invalid(format!("the regions are not JSON: {e}")))?;
    from_value(&value)
}

#[cfg(test)]
mod tests {
    use miwake::Rect;
    use miwake::ocr::Direction;

    use super::*;

    fn message(json: &str) -> String {
        parse(json.as_bytes()).unwrap_err().to_string()
    }

    #[test]
    fn regions_are_an_array_or_the_lines_of_one_page() {
        let first = LineRegion::new(Rect::new(1, 2, 30, 4));
        let second = LineRegion::new(Rect::new(5, 6, 7, 80)).direction(Direction::Vertical);
        let array = r#"[
            {"bbox": {"x": 1, "y": 2, "width": 30, "height": 4}},
            {"bbox": {"x": 5, "y": 6, "width": 7, "height": 80}, "direction": "vertical"}
        ]"#;
        assert_eq!(parse(array.as_bytes()).unwrap(), [first, second]);
        // recognize の出力。行のほかのキーは読まない
        let document = r#"{"pages": [{"width": 100, "height": 100, "lines": [
            {"text": "a", "bbox": {"x": 1, "y": 2, "width": 30, "height": 4}, "confidence": 0.5,
             "direction": "horizontal", "ruby": [{"x": 0, "y": 0, "width": 1, "height": 1}]}
        ]}], "models": {}}"#;
        assert_eq!(parse(document.as_bytes()).unwrap(), [first]);
        assert!(parse(b"[]").unwrap().is_empty());
        assert!(parse(br#"{"pages": [{"lines": []}]}"#).unwrap().is_empty());
    }

    #[test]
    fn malformed_regions_name_the_region_and_the_field() {
        assert!(message("[").starts_with("the regions are not JSON"));
        for other in ["3", "\"a\"", "{}", r#"{"pages": 1}"#] {
            assert!(message(other).starts_with("expected an array of regions"));
        }
        assert_eq!(
            message(r#"{"pages": []}"#),
            "expected the output of one image, found 0 pages"
        );
        assert_eq!(
            message(r#"{"pages": [{"lines": []}, {"lines": []}]}"#),
            "expected the output of one image, found 2 pages"
        );
        assert_eq!(
            message(r#"{"pages": [{}]}"#),
            "pages[0].lines must be an array"
        );
        let good = r#"{"bbox": {"x": 1, "y": 2, "width": 3, "height": 4}}"#;
        let second = |bad: &str| message(&format!("[{good}, {bad}]"));
        assert_eq!(
            second("7"),
            "regions[1].bbox must be an object with x, y, width and height"
        );
        assert_eq!(
            second(r#"{"bbox": [1, 2, 3, 4]}"#),
            "regions[1].bbox must be an object with x, y, width and height"
        );
        for bad in ["-1", "1.5", "4294967296", "\"3\"", "null"] {
            let region = format!(r#"{{"bbox": {{"x": 1, "y": 2, "width": {bad}, "height": 4}}}}"#);
            assert_eq!(
                second(&region),
                "regions[1].bbox.width must be an integer from 0 to 4294967295",
                "{bad}"
            );
        }
        assert_eq!(
            second(r#"{"bbox": {"x": 1, "y": 2, "width": 3}}"#),
            "regions[1].bbox.height must be an integer from 0 to 4294967295"
        );
        for bad in ["\"up\"", "null", "1"] {
            let region = format!(
                r#"{{"bbox": {{"x": 1, "y": 2, "width": 3, "height": 4}}, "direction": {bad}}}"#
            );
            assert_eq!(
                second(&region),
                format!("regions[1].direction must be \"horizontal\" or \"vertical\", not {bad}")
            );
        }
    }
}
