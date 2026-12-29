use super::{error, installed, read};
use miwake::Rect;
use serde_json::json;

#[test]
fn roi_limits_detection_and_keeps_image_coordinates() {
    let dir = installed("recognize_roi");
    // 画像の下 2 行に絞る。はみ出した範囲は切り詰め、短い辺が 64 px 以下なので古典的な検出になる。
    let roi = read(&dir, &["page.png", "--roi", "5, 96, 300, 80"]);
    let page = &roi["pages"][0];
    assert_eq!(page["width"], 200);
    assert_eq!(page["height"], 150);
    assert_eq!(page["detection"]["method"], "classic");

    let crop = dir
        .open("page.png")
        .crop(Rect::new(5, 96, 195, 54))
        .unwrap();
    dir.image("crop.png", &crop);
    let mut local = read(&dir, &["crop.png"]);
    let lines = local["pages"][0]["lines"].as_array_mut().unwrap();
    assert!(!lines.is_empty());
    for line in lines {
        let bbox = &mut line["bbox"];
        bbox["x"] = json!(bbox["x"].as_u64().unwrap() + 5);
        bbox["y"] = json!(bbox["y"].as_u64().unwrap() + 96);
    }
    assert_eq!(page["lines"], local["pages"][0]["lines"]);
}

#[test]
fn roi_needs_detection_and_a_nonempty_intersection() {
    let dir = installed("recognize_roi_errors");
    for given in [&["--line"][..], &["--regions", "lines.json"]] {
        let args = [&["page.png", "--roi", "0,0,1,1"][..], given].concat();
        assert_eq!(error(&dir, &args)["kind"], "usage");
    }
    for invalid in ["0,0,1", "0,0,1,1,1", "0,0,1,4294967296", "0,-1,1,1"] {
        assert_eq!(
            error(&dir, &["page.png", "--roi", invalid])["kind"],
            "usage"
        );
    }
    for empty in ["200,0,1,1", "1,1,0,1"] {
        let failure = error(&dir, &["page.png", "--roi", empty]);
        assert_eq!(failure["kind"], "invalid_argument");
        assert!(failure["message"].as_str().unwrap().contains("roi"));
    }
}

#[test]
fn allowed_chars_restricts_both_detected_and_given_lines() {
    let dir = installed("recognize_allowed_chars");
    // 試験用の認識モデルには数字のクラスが無い。指定した行は空のまま残る。
    let detected = read(&dir, &["page.png", "--allowed-chars", "123"]);
    assert_eq!(detected["pages"][0]["lines"], json!([]));
    let given = read(&dir, &["page.png", "--line", "--allowed-chars", "123"]);
    assert_eq!(given["pages"][0]["lines"][0]["text"], "");
    let failure = error(&dir, &["page.png", "--allowed-chars="]);
    assert_eq!(failure["kind"], "invalid_argument");
    assert!(
        failure["message"]
            .as_str()
            .unwrap()
            .contains("allowed_chars")
    );
}
