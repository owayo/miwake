//! 整数の型に入らない値は usage のまま、操作の宣言にある範囲を示す。

use std::process::Command;

#[test]
fn integer_errors_use_the_declared_range() {
    for (flag, value, param, min, max) in [
        ("--quality", "300", "quality", 1, 100),
        ("--compression", "300", "compression", 0, 9),
        ("--posterize", "-1", "levels", 2, u32::MAX),
        ("--resize", "-1x", "width", 1, u32::MAX),
        ("--resize", "x-1", "height", 1, u32::MAX),
        ("--draw-rect", "thickness=-1", "thickness", 1, u32::MAX),
        ("--draw-circle", "thickness=-1", "thickness", 1, u32::MAX),
        ("--draw-circle", "radius=-1", "radius", 1, u32::MAX),
        ("--crop", "width=-1", "width", 0, u32::MAX),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_miwake"))
            .args(["convert", "in.png", "out.png", flag, value, "--json"])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
        let report: serde_json::Value = serde_json::from_slice(&output.stderr).unwrap();
        let error = &report["error"];
        assert_eq!(error["kind"], "usage", "{report}");
        let expected = format!("`{param}` must be an integer from {min} to {max}");
        assert!(
            error["message"].as_str().unwrap().contains(&expected),
            "{report}"
        );
    }
}
