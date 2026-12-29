//! `miwake convert`。

use miwake::codec::{EncodeOptions, FileFormat};
use miwake::prelude::*;
use miwake::{Channels, GrayWeights, Levels, NamedChannels, ResizeOptions};

use crate::{Dir, with_input};

/// 同じ名前に変換結果を保存しても、入れ替え前の画像を指す別名は変えない。
#[test]
fn in_place_conversion_replaces_only_the_output_path() {
    let (dir, img) = with_input("convert_in_place");
    std::fs::hard_link(dir.path("in.png"), dir.path("original.png")).unwrap();
    dir.run(&["convert", "in.png", "in.png", "--gray"])
        .success();
    assert!(dir.open("in.png").same_pixels(&img.gray().unwrap()));
    assert!(dir.open("original.png").same_pixels(&img));
    assert_eq!(std::fs::read_dir(dir.path("")).unwrap().count(), 2);
}

/// リンク自体は残し、リンク先の画像だけを入れ替える。
#[cfg(unix)]
#[test]
fn save_through_a_symlink_keeps_the_link_and_permissions() {
    use std::os::unix::fs::{PermissionsExt as _, symlink};

    let (dir, img) = with_input("convert_symlink");
    let path = dir.path("in.png");
    // 作成時の umask でグループの書き込み権限が落ちる環境でも維持する。
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o660)).unwrap();
    symlink("in.png", dir.path("link.png")).unwrap();
    dir.run(&["convert", "in.png", "link.png", "--gray"])
        .success();
    assert!(dir.path("link.png").is_symlink());
    assert!(dir.open("in.png").same_pixels(&img.gray().unwrap()));
    assert_eq!(path.metadata().unwrap().permissions().mode() & 0o777, 0o660);
}

/// Windows で書き込みは許可し、完成後の入れ替えだけを失敗させる。
#[cfg(windows)]
#[test]
fn failed_in_place_conversion_preserves_the_input() {
    use std::os::windows::fs::OpenOptionsExt as _;

    let (dir, _) = with_input("convert_in_place_error");
    let path = dir.path("in.png");
    let before = std::fs::read(&path).unwrap();
    let _reader = std::fs::File::options()
        .read(true)
        .share_mode(3) // FILE_SHARE_READ | FILE_SHARE_WRITE
        .open(&path)
        .unwrap();
    let run = dir.run(&["convert", "in.png", "in.png", "--gray", "--json"]);
    let error = run.error_json();
    assert_eq!(error["error"]["kind"], "io");
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .starts_with("in.png: ")
    );
    assert!(run.stdout.is_empty());
    assert_eq!(std::fs::read(path).unwrap(), before);
    assert_eq!(std::fs::read_dir(dir.path("")).unwrap().count(), 1);
}

/// 結果の画像が、即時のメソッドを同じ順に呼んだものと画素まで同じ。
#[test]
fn the_result_is_the_methods_in_the_same_order() {
    let (dir, img) = with_input("convert_same_as_methods");
    dir.run(&[
        "convert",
        "in.png",
        "out.png",
        "--crop",
        "4,2,40,30",
        "--levels",
        "0.05,0.95,1.2",
        "--resize",
        "20x",
        "--gray",
    ])
    .success();
    let levels = Levels {
        black: 0.05,
        white: 0.95,
        gamma: 1.2,
        ..Levels::default()
    };
    let expected = img
        .crop(Rect::new(4, 2, 40, 30))
        .unwrap()
        .levels(&levels)
        .unwrap()
        .resize(&ResizeOptions::width(20).unwrap())
        .unwrap()
        .gray()
        .unwrap();
    assert!(dir.open("out.png").same_pixels(&expected));

    // 負の数、名前つきの値、`=` の後の値
    dir.run(&[
        "convert",
        "in.png",
        "out2.png",
        "--rotate90",
        "-1",
        "--brightness-contrast",
        "-0.2,0.1",
        "--curves",
        "0:0,0.5:0.6,1:1",
        "--invert=r",
        "--levels",
        "0.1,gamma=0.8",
        "--gray=bt709",
    ])
    .success();
    let levels = Levels {
        black: 0.1,
        gamma: 0.8,
        ..Levels::default()
    };
    let expected = img
        .rotate90(-1)
        .brightness_contrast(-0.2, 0.1)
        .unwrap()
        .curves(&[(0.0, 0.0), (0.5, 0.6), (1.0, 1.0)])
        .unwrap()
        .invert_with(Channels::Named(NamedChannels::R))
        .unwrap()
        .levels(&levels)
        .unwrap()
        .gray_with(GrayWeights::Bt709)
        .unwrap();
    assert!(dir.open("out2.png").same_pixels(&expected));
}

/// 操作はオプションの順に当て、`--pipeline` はその位置で当てる。
#[test]
fn operations_follow_the_command_line_order() {
    let (dir, img) = with_input("convert_order");
    let crop = Rect::new(2, 3, 30, 20);
    dir.file(
        "crop.json",
        r#"{"version": 1, "ops": [{"op": "crop", "x": 2, "y": 3, "width": 30, "height": 20}]}"#,
    );
    dir.run(&[
        "convert",
        "in.png",
        "a.png",
        "--rotate90",
        "1",
        "--pipeline",
        "crop.json",
        "--rotate90=-1",
    ])
    .success();
    let expected = img.rotate90(1).crop(crop).unwrap().rotate90(-1);
    assert!(dir.open("a.png").same_pixels(&expected));

    // 順を変えると結果も変わる
    dir.run(&[
        "convert",
        "in.png",
        "b.png",
        "--pipeline",
        "crop.json",
        "--rotate90",
        "1",
        "--rotate90",
        "-1",
    ])
    .success();
    let expected = img.crop(crop).unwrap();
    assert!(dir.open("b.png").same_pixels(&expected));
    assert!(!dir.open("a.png").same_pixels(&dir.open("b.png")));
}

/// `--pipeline` は、同じ操作をオプションで書いたものと同じ。`--json` の `pipeline` を保存して
/// 渡しても同じ。
#[test]
fn a_pipeline_file_is_the_same_as_the_options() {
    let (dir, _) = with_input("convert_pipeline");
    dir.file(
        "recipe.json",
        r#"{"version": 1, "ops": [
            {"op": "crop", "x": 4, "y": 2, "width": 40, "height": 30},
            {"op": "levels", "black": 0.05, "white": 0.95, "gamma": 1.2},
            {"op": "resize", "width": 20},
            {"op": "gray", "weights": "bt709"}
        ]}"#,
    );
    let by_file = dir.run(&[
        "convert",
        "in.png",
        "file.png",
        "--pipeline",
        "recipe.json",
        "--json",
    ]);
    let by_options = dir.run(&[
        "convert",
        "in.png",
        "options.png",
        "--crop",
        "4,2,40,30",
        "--levels",
        "0.05,0.95,1.2",
        "--resize",
        "20x",
        "--gray=bt709",
        "--json",
    ]);
    by_file.success();
    by_options.success();
    assert!(dir.open("file.png").same_pixels(&dir.open("options.png")));
    let pipeline = by_options.json()["pipeline"].clone();
    assert_eq!(by_file.json()["pipeline"], pipeline);

    // 結果の pipeline を保存して渡す
    dir.file("saved.json", pipeline.to_string());
    dir.run(&["convert", "in.png", "saved.png", "--pipeline", "saved.json"])
        .success();
    assert!(dir.open("saved.png").same_pixels(&dir.open("options.png")));

    // UTF-8 の BOM があっても同じ操作を当てる
    dir.file("bom.json", format!("\u{feff}{pipeline}"));
    dir.run(&["convert", "in.png", "bom.png", "--pipeline", "bom.json"])
        .success();
    assert!(dir.open("bom.png").same_pixels(&dir.open("saved.png")));
}

/// `--json` の形 (キーの順も)。`--json` が無ければ何も出さない。
#[test]
fn json_summary() {
    let (dir, _) = with_input("convert_json");
    let run = dir.run(&[
        "convert", "in.png", "out.png", "--json", "--crop", "0,0,8,6", "--resize", "4x",
    ]);
    run.success();
    assert_eq!(
        run.stdout(),
        concat!(
            r#"{"input":"in.png","output":"out.png","format":"png","width":4,"height":3,"#,
            r#""layout":"rgb","sample":"u8","pipeline":{"version":1,"ops":["#,
            r#"{"op":"crop","x":0,"y":0,"width":8,"height":6},"#,
            r#"{"op":"resize","width":4,"fit":"stretch","filter":"lanczos3","linear":false}]}}"#,
            "\n"
        )
    );
    // 操作が無くてもよい
    let run = dir.run(&["convert", "in.png", "copy.bmp", "--json"]);
    run.success();
    assert_eq!(
        run.stdout(),
        concat!(
            r#"{"input":"in.png","output":"copy.bmp","format":"bmp","width":64,"height":48,"#,
            r#""layout":"rgb","sample":"u8","pipeline":{"version":1,"ops":[]}}"#,
            "\n"
        )
    );

    let run = dir.run(&["convert", "in.png", "quiet.png", "--gray"]);
    run.success();
    assert!(run.stdout.is_empty());
}

/// `--json` の pipeline の数は、Pipeline の JSON と同じ綴り (往復できる最短の表記。整数の値も
/// 小数で書く)。
#[test]
fn json_summary_numbers() {
    let (dir, _) = with_input("convert_json_numbers");
    let run = dir.run(&[
        "convert",
        "in.png",
        "out.png",
        "--json",
        "--levels",
        "1e-7,0.30000000000000004,1e21,-0,123456789012345680000",
        "--gamma",
        "2",
        "--brightness-contrast",
        "-0.25,.5",
        "--threshold",
        "1",
    ]);
    run.success();
    assert_eq!(
        run.stdout(),
        concat!(
            r#"{"input":"in.png","output":"out.png","format":"png","width":64,"height":48,"#,
            r#""layout":"rgb","sample":"u8","pipeline":{"version":1,"ops":["#,
            r#"{"op":"levels","black":1e-7,"white":0.30000000000000004,"gamma":1e+21,"#,
            r#""out_black":-0.0,"out_white":1.2345678901234568e+20,"channels":"color"},"#,
            r#"{"op":"gamma","g":2.0,"channels":"color"},"#,
            r#"{"op":"brightness_contrast","brightness":-0.25,"contrast":0.5,"#,
            r#""channels":"color"},"#,
            r#"{"op":"threshold","value":1.0,"channels":"color"}]}}"#,
            "\n"
        )
    );
}

/// `--json` の input と output は、コマンドラインに書いたパスを JSON の文字列にしたもの (`\` と
/// `"` はエスケープし、ASCII でない文字はそのまま)。標準入力は `-`。
#[test]
fn json_summary_paths() {
    let (dir, img) = with_input("convert_json_paths");
    let summary = |input: &str, output: &str| {
        format!(
            "{{\"input\":{input},\"output\":{output},\"format\":\"png\",\"width\":64,\
             \"height\":48,\"layout\":\"rgb\",\"sample\":\"u8\",\
             \"pipeline\":{{\"version\":1,\"ops\":[]}}}}\n"
        )
    };
    // Windows では sub の中のファイル、ほかの OS では名前に `\` を含むファイル
    std::fs::create_dir(dir.path("sub")).unwrap();
    dir.image("sub\\in.png", &img);
    let run = dir.run(&["convert", "sub\\in.png", "sub\\out.png", "--json"]);
    run.success();
    assert_eq!(
        run.stdout(),
        summary(r#""sub\\in.png""#, r#""sub\\out.png""#)
    );
    assert!(dir.open("sub\\out.png").same_pixels(&img));

    let run = dir.run(&["convert", "in.png", "画像 1.png", "--json"]);
    run.success();
    assert_eq!(run.stdout(), summary(r#""in.png""#, r#""画像 1.png""#));

    let png = std::fs::read(dir.path("in.png")).unwrap();
    let run = dir.run_with_input(&["convert", "-", "out.png", "--json"], &png);
    run.success();
    assert_eq!(run.stdout(), summary(r#""-""#, r#""out.png""#));

    // `"` はファイルの名前に使える OS だけで
    #[cfg(unix)]
    {
        dir.image("say \"hi\".png", &img);
        let run = dir.run(&["convert", "say \"hi\".png", "a\"b.png", "--json"]);
        run.success();
        assert_eq!(
            run.stdout(),
            summary(r#""say \"hi\".png""#, r#""a\"b.png""#)
        );
    }
}

/// 要約は画像を書いた後に作る。書き出し (符号化と書き込み) に失敗したら、要約を書かずに
/// エラーだけを書く。
#[test]
fn no_summary_when_writing_fails() {
    let (dir, _) = with_input("convert_json_write_fails");
    let run = dir.run(&["convert", "in.png", "missing/out.png", "--json", "--gray"]);
    let error = run.error_json();
    assert!(run.stdout.is_empty(), "{run:?}");
    assert_eq!(error["error"]["kind"], "io");
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .starts_with("missing/out.png: "),
        "{run:?}"
    );

    // JPEG には u16 を書けない
    let run = dir.run(&["convert", "in.png", "out.jpg", "--json", "--depth", "u16"]);
    let error = run.error_json();
    assert!(run.stdout.is_empty(), "{run:?}");
    assert_eq!(error["error"]["kind"], "unsupported_format");
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .starts_with("out.jpg: "),
        "{run:?}"
    );
    assert!(!dir.path("out.jpg").exists());
}

/// 形式は拡張子か `--format` で決め、`--quality` と `--compression` は encode_with と同じ。
#[test]
fn output_format_and_encode_options() {
    let (dir, img) = with_input("convert_format");
    let encoded = |format, quality, compression| {
        img.encode_with(
            format,
            &EncodeOptions {
                quality,
                compression,
            },
        )
        .unwrap()
    };
    let read = |name: &str| std::fs::read(dir.path(name)).unwrap();

    dir.run(&["convert", "in.png", "out.jpg", "--quality", "80"])
        .success();
    assert_eq!(read("out.jpg"), encoded(FileFormat::Jpeg, Some(80), None));
    dir.run(&["convert", "in.png", "new.png", "--sync-new-file", "false"])
        .success();
    assert_eq!(read("new.png"), encoded(FileFormat::Png, None, None));
    // 拡張子より --format
    dir.run(&["convert", "in.png", "out.img", "--format", "webp"])
        .success();
    assert_eq!(read("out.img"), encoded(FileFormat::WebP, None, None));
    dir.run(&["convert", "in.png", "out.png", "--compression", "9"])
        .success();
    assert_eq!(read("out.png"), encoded(FileFormat::Png, None, Some(9)));
}

/// `-` は標準入出力。
#[test]
fn standard_input_and_output() {
    let (dir, img) = with_input("convert_std");
    let png = std::fs::read(dir.path("in.png")).unwrap();
    let run = dir.run_with_input(
        &["convert", "-", "-", "--format", "bmp", "--flip-vertical"],
        &png,
    );
    assert_eq!(run.code, 0, "{run:?}");
    assert_eq!(
        run.stdout,
        img.flip_vertical().encode(FileFormat::Bmp).unwrap()
    );

    // パイプラインも標準入力から読める
    let recipe = br#"{"version": 1, "ops": [{"op": "flip_horizontal"}]}"#;
    dir.run_with_input(&["convert", "in.png", "out.png", "--pipeline", "-"], recipe)
        .success();
    assert!(dir.open("out.png").same_pixels(&img.flip_horizontal()));

    // 出力の `-` は、標準入力を読む入力に数えない
    let run = dir.run_with_input(
        &[
            "convert",
            "in.png",
            "-",
            "--format",
            "bmp",
            "--pipeline",
            "-",
        ],
        recipe,
    );
    run.success();
    assert_eq!(
        run.stdout,
        img.flip_horizontal().encode(FileFormat::Bmp).unwrap()
    );
}

/// 入力は `miwake::open` と同じく読む (形式は中身で決める)。
#[test]
fn input_is_read_like_open() {
    let dir = Dir::new("convert_open");
    let img = crate::pattern(40, 30, 1);
    dir.image("in.jpg", &img);
    dir.run(&["convert", "in.jpg", "out.png"]).success();
    assert!(dir.open("out.png").same_pixels(&dir.open("in.jpg")));
}
