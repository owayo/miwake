//! `miwake info`。

use miwake::prelude::*;

use crate::{Dir, pattern, with_input};

/// RGB の PNG `in.png` (64x48)、グレーとアルファの PNG `ga.png` (8x4)、JPEG の `photo.jpg`
/// (40x30)、画像でない `bad.png` を置いたディレクトリ。
fn setup(name: &str) -> Dir {
    let (dir, _) = with_input(name);
    let ga =
        Image::from_fn_u8(8, 4, Layout::GrayA, |x, y, c| (x * 30 + y + c as u32) as u8).unwrap();
    dir.image("ga.png", &ga);
    dir.image("photo.jpg", &pattern(40, 30, 1));
    dir.file("bad.png", "not an image");
    dir
}

#[test]
fn one_line_per_file() {
    let dir = setup("info_lines");
    let run = dir.run(&["info", "in.png", "ga.png", "photo.jpg"]);
    run.success();
    assert_eq!(
        run.stdout(),
        "in.png: format=png width=64 height=48 layout=rgb sample=u8 orientation=1 icc=false\n\
         ga.png: format=png width=8 height=4 layout=graya sample=u8 orientation=1 icc=false\n\
         photo.jpg: format=jpeg width=40 height=30 layout=rgb sample=u8 orientation=1 icc=false\n"
    );
}

#[test]
fn json_list() {
    let dir = setup("info_json");
    let run = dir.run(&["info", "--json", "in.png", "photo.jpg"]);
    run.success();
    assert_eq!(
        run.stdout(),
        concat!(
            r#"[{"path":"in.png","format":"png","width":64,"height":48,"layout":"rgb","#,
            r#""sample":"u8","orientation":1,"icc":false},"#,
            r#"{"path":"photo.jpg","format":"jpeg","width":40,"height":30,"layout":"rgb","#,
            r#""sample":"u8","orientation":1,"icc":false}]"#,
            "\n"
        )
    );
}

/// 読めないファイルは標準エラーに書き、残りを続ける。終了コードは 2。
#[test]
fn a_file_that_cannot_be_read() {
    let dir = setup("info_errors");
    let run = dir.run(&["info", "in.png", "bad.png", "missing.png", "ga.png"]);
    assert_eq!(run.code, 2, "{run:?}");
    assert_eq!(
        run.stdout(),
        "in.png: format=png width=64 height=48 layout=rgb sample=u8 orientation=1 icc=false\n\
         ga.png: format=png width=8 height=4 layout=graya sample=u8 orientation=1 icc=false\n"
    );
    let errors: Vec<&str> = run.stderr.lines().collect();
    assert_eq!(errors.len(), 2, "{run:?}");
    assert_eq!(
        errors[0],
        "error[unsupported_format]: bad.png: unrecognized image data (expected PNG, JPEG, WebP \
         or BMP)"
    );
    assert!(errors[1].starts_with("error[io]: missing.png: "), "{run:?}");
    assert_eq!(errors[1].matches("missing.png").count(), 1);
    let missing = dir.run(&["info", "missing.png", "--json"]);
    let error = missing.error_json();
    assert_eq!(error["error"]["path"], "missing.png");
    assert!(
        !error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("missing.png")
    );

    let run = dir.run(&["info", "in.png", "bad.png", "--json"]);
    assert_eq!(run.code, 2, "{run:?}");
    assert_eq!(run.json().as_array().unwrap().len(), 1);
    assert_eq!(
        run.error_json(),
        serde_json::json!({"error": {
            "kind": "unsupported_format",
            "path": "bad.png",
            "message": "unrecognized image data (expected PNG, JPEG, WebP or BMP)"
        }})
    );
}

#[test]
fn bmp_file_and_standard_input_agree() {
    let dir = setup("info_bmp");
    dir.image("rgb.bmp", &pattern(40, 30, 1));
    let bmp = std::fs::read(dir.path("rgb.bmp")).unwrap();
    let run = dir.run_with_input(&["info", "rgb.bmp", "-"], &bmp);
    run.success();
    assert_eq!(
        run.stdout(),
        "rgb.bmp: format=bmp width=40 height=30 layout=rgb sample=u8 orientation=1 icc=false\n\
         standard input: format=bmp width=40 height=30 layout=rgb sample=u8 orientation=1 icc=false\n"
    );
}

#[test]
fn standard_input() {
    let dir = setup("info_stdin");
    let png = std::fs::read(dir.path("in.png")).unwrap();
    let run = dir.run_with_input(&["info", "-", "--json"], &png);
    run.success();
    assert_eq!(run.json()[0]["path"], "-");
    let run = dir.run_with_input(&["info", "-"], &png);
    run.success();
    assert!(
        run.stdout()
            .starts_with("standard input: format=png width=64 height=48 "),
        "{run:?}"
    );
    let run = dir.run(&["info", "-", "-"]);
    assert!(run.failure().starts_with("error[usage]: "), "{run:?}");
}
