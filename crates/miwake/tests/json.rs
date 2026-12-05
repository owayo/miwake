//! Pipeline の JSON (版 1) の読み書き: 書く形、版 1 で固定した既定値、拒むもの、エラーの位置。
#![cfg(feature = "json")]

use miwake::prelude::*;
use miwake::{
    ErrorKind, GrayWeights, Levels, NamedChannels, Op, PadMode, ResizeOptions, TargetSize,
};

fn read(text: &str) -> miwake::Result<Pipeline> {
    Pipeline::from_json(text)
}

/// 操作を 1 つだけ持つ文書を読む。
fn read_op(op: &str) -> miwake::Result<Pipeline> {
    read(&format!(r#"{{"version": 1, "ops": [{op}]}}"#))
}

/// 読めずに、種類 `kind` のエラーで、文が `prefix` で始まること。
#[track_caller]
fn rejects(text: &str, kind: ErrorKind, prefix: &str) -> String {
    match read(text) {
        Ok(p) => panic!("{text} was read as {p:?}"),
        Err(e) => {
            assert_eq!(e.kind(), kind, "{text}: {e}");
            let message = e.to_string();
            assert!(
                message.starts_with(prefix),
                "{text}: {message:?} does not start with {prefix:?}"
            );
            message
        }
    }
}

#[test]
fn the_documented_example_reads() {
    let p = read(r#"{"version":1,"ops":[{"op":"gray"},{"op":"resize","width":320}]}"#).unwrap();
    assert_eq!(
        p,
        Pipeline::new()
            .gray()
            .resize(&ResizeOptions::width(320).unwrap())
    );
    let empty = read(r#"{"ops": [], "version": 1}"#).unwrap();
    assert!(empty.is_empty());
}

#[test]
fn every_value_is_written() {
    let p = Pipeline::new()
        .gray()
        .resize(&ResizeOptions::width(320).unwrap());
    assert_eq!(
        p.to_json().unwrap(),
        r#"{"version":1,"ops":[{"op":"gray","weights":"bt601"},{"op":"resize","width":320,"fit":"stretch","filter":"lanczos3","linear":false}]}"#
    );
    assert!(
        p.to_json_pretty()
            .unwrap()
            .starts_with("{\n  \"version\": 1,\n  \"ops\": [\n    {\n      \"op\": \"gray\",")
    );
    assert_eq!(
        Pipeline::new().to_json().unwrap(),
        r#"{"version":1,"ops":[]}"#
    );

    // 値の書き方
    let p = Pipeline::new()
        .crop(Rect::new(1, 2, 3, 4))
        .invert_with(Channels::Named(NamedChannels::B | NamedChannels::R))
        .invert_with(Channels::Mask(5))
        .curves(&[(0.0, 0.25), (1.0, 0.5)])
        .draw_rect(Rect::new(5, 6, 7, 8), &[0.1]);
    assert_eq!(
        p.to_json().unwrap(),
        concat!(
            r#"{"version":1,"ops":["#,
            r#"{"op":"crop","x":1,"y":2,"width":3,"height":4},"#,
            r#"{"op":"invert","channels":"rb"},"#,
            r#"{"op":"invert","channels":5},"#,
            r#"{"op":"curves","points":[[0.0,0.25],[1.0,0.5]],"channels":"color"},"#,
            r#"{"op":"draw_rect","rect":{"x":5,"y":6,"width":7,"height":8},"color":[0.1],"thickness":1}"#,
            r#"]}"#
        )
    );
}

#[test]
fn omitted_values_take_the_fixed_v1_defaults() {
    let cases = [
        (
            r#"{"op": "pad"}"#,
            Op::Pad {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
                mode: PadMode::Constant,
                fill: vec![0.0],
            },
        ),
        (r#"{"op": "rotate90"}"#, Op::Rotate90 { turns: 1 }),
        (
            r#"{"op": "gray"}"#,
            Op::Gray {
                weights: GrayWeights::Bt601,
            },
        ),
        (
            r#"{"op": "levels"}"#,
            Op::Levels {
                levels: Levels {
                    black: 0.0,
                    white: 1.0,
                    gamma: 1.0,
                    out_black: 0.0,
                    out_white: 1.0,
                },
                channels: Channels::Color,
            },
        ),
        (
            r#"{"op": "brightness_contrast"}"#,
            Op::BrightnessContrast {
                brightness: 0.0,
                contrast: 0.0,
                channels: Channels::Color,
            },
        ),
        (
            r#"{"op": "contrast_stretch"}"#,
            Op::ContrastStretch {
                black: 0.0,
                white: 0.0,
                channels: Channels::Color,
            },
        ),
        (
            r#"{"op": "draw_rect", "rect": {"x": 0, "y": 0, "width": 1, "height": 1}, "color": [1]}"#,
            Op::DrawRect {
                rect: Rect::new(0, 0, 1, 1),
                color: vec![1.0],
                thickness: 1,
            },
        ),
    ];
    for (text, op) in cases {
        assert_eq!(read_op(text).unwrap(), Pipeline::from(vec![op]), "{text}");
    }
    // resize は幅か高さの片方だけでもよい。null は省略と同じ
    let width_only = Pipeline::new().resize(&ResizeOptions::width(3).unwrap());
    assert_eq!(
        read_op(r#"{"op": "resize", "width": 3}"#).unwrap(),
        width_only
    );
    assert_eq!(
        read_op(r#"{"op": "resize", "width": 3, "height": null}"#).unwrap(),
        width_only
    );
    assert_eq!(
        read_op(r#"{"op": "resize", "height": 5, "fit": "cover"}"#).unwrap(),
        Pipeline::new().resize(
            &ResizeOptions::new(TargetSize::from_sides(None, Some(5)).unwrap())
                .with_fit(miwake::Fit::Cover)
        )
    );
}

#[test]
fn values_are_read_exactly() {
    let p = read_op(
        r#"{"op": "levels", "black": 0.1, "white": 0.30000000000000004, "gamma": 1e-3, "channels": "gray"}"#,
    )
    .unwrap();
    assert_eq!(
        p,
        Pipeline::new().levels_with(
            &Levels {
                black: 0.1,
                white: 0.1 + 0.2,
                gamma: 0.001,
                ..Levels::default()
            },
            Channels::Named(NamedChannels::Y)
        )
    );
    // 整数は数として読める
    assert_eq!(
        read_op(r#"{"op": "gamma", "g": 2}"#).unwrap(),
        Pipeline::new().gamma(2.0)
    );
}

#[test]
fn the_version_is_required_and_must_be_1() {
    rejects(
        r#"{"ops": []}"#,
        ErrorKind::InvalidArgument,
        "pipeline JSON needs \"version\"",
    );
    rejects(
        r#"{"version": null, "ops": []}"#,
        ErrorKind::InvalidArgument,
        "pipeline JSON needs \"version\"",
    );
    rejects(
        r#"{"version": 2, "ops": []}"#,
        ErrorKind::UnsupportedFormat,
        "unsupported pipeline version 2",
    );
    rejects(
        r#"{"version": 0, "ops": []}"#,
        ErrorKind::UnsupportedFormat,
        "unsupported pipeline version 0",
    );
    for bad in [r#""1""#, "1.0", "true", "[1]"] {
        rejects(
            &format!(r#"{{"version": {bad}, "ops": []}}"#),
            ErrorKind::InvalidArgument,
            "pipeline \"version\" must be an integer",
        );
    }
    // 新しい版は、中身を読む前に版で断る
    rejects(
        r#"{"version": 2, "ops": [{"op": "blur", "sigma": 1}]}"#,
        ErrorKind::UnsupportedFormat,
        "unsupported pipeline version 2",
    );
}

#[test]
fn unknown_operations_and_keys_are_rejected() {
    let m = rejects(
        r#"{"version": 1, "ops": [{"op": "gray"}, {"op": "blur"}]}"#,
        ErrorKind::InvalidArgument,
        "ops[1]: ",
    );
    assert!(m.contains("blur"), "{m}");
    let m = rejects(
        r#"{"version": 1, "ops": [{"op": "resize", "width": 3, "widht": 4}]}"#,
        ErrorKind::InvalidArgument,
        "ops[0]: ",
    );
    assert!(m.contains("widht"), "{m}");
    // 引数の無い操作でも、余分なキーは拒む
    for op in [
        r#"{"op": "flip_vertical", "turns": 1}"#,
        r#"{"op": "premultiply", "x": null}"#,
        r#"{"op": "unpremultiply", "channels": "all"}"#,
    ] {
        rejects(
            &format!(r#"{{"version": 1, "ops": [{op}]}}"#),
            ErrorKind::InvalidArgument,
            "ops[0]: ",
        );
    }
    // 矩形の中の余分なキーも拒む
    rejects(
        r#"{"version": 1, "ops": [{"op": "draw_rect", "rect": {"x": 0, "y": 0, "width": 1, "height": 1, "depth": 1}, "color": [1]}]}"#,
        ErrorKind::InvalidArgument,
        "ops[0]: ",
    );
    // 文書の余分なキー
    rejects(
        r#"{"version": 1, "ops": [], "name": "x"}"#,
        ErrorKind::InvalidArgument,
        "unknown field `name`",
    );
    // op の無い操作
    rejects(
        r#"{"version": 1, "ops": [{"width": 3}]}"#,
        ErrorKind::InvalidArgument,
        "ops[0]: ",
    );
    // 未知の列挙の値
    let m = rejects(
        r#"{"version": 1, "ops": [{"op": "gray", "weights": "bt2020"}]}"#,
        ErrorKind::InvalidArgument,
        "ops[0]: ",
    );
    assert!(m.contains("bt2020"), "{m}");
    rejects(
        r#"{"version": 1, "ops": [{"op": "invert", "channels": "Color"}]}"#,
        ErrorKind::InvalidArgument,
        "ops[0]: ",
    );
}

#[test]
fn missing_and_null_values() {
    let m = rejects(
        r#"{"version": 1, "ops": [{"op": "gamma"}]}"#,
        ErrorKind::InvalidArgument,
        "ops[0]: ",
    );
    assert!(m.contains("missing field `g`"), "{m}");
    rejects(
        r#"{"version": 1}"#,
        ErrorKind::InvalidArgument,
        "missing field `ops`",
    );
    // 既定値のある値と必須の値の null は誤り
    for op in [
        r#"{"op": "gray", "weights": null}"#,
        r#"{"op": "gamma", "g": null}"#,
        r#"{"op": "levels", "channels": null}"#,
        r#"{"op": "pad", "fill": null}"#,
    ] {
        rejects(
            &format!(r#"{{"version": 1, "ops": [{op}]}}"#),
            ErrorKind::InvalidArgument,
            "ops[0]: ",
        );
    }
    // resize の幅も高さも無い (どちらも省略、または null)
    for op in [
        r#"{"op": "resize"}"#,
        r#"{"op": "resize", "width": null, "height": null}"#,
    ] {
        rejects(
            &format!(r#"{{"version": 1, "ops": [{{"op": "gray"}}, {op}]}}"#),
            ErrorKind::InvalidArgument,
            "ops[1].resize: resize needs a width, a height or both",
        );
    }
    rejects(
        r#"{"version": 1, "ops": [{"op": "resize", "width": 0}]}"#,
        ErrorKind::InvalidArgument,
        "ops[0].resize: resize width and height must be positive",
    );
}

#[test]
fn malformed_documents_are_rejected() {
    let cases = [
        // JSON ではない
        "nope",
        "",
        // 末尾の余分な文字
        r#"{"version": 1, "ops": []} x"#,
        // オブジェクトの代わりの配列
        r#"[1, []]"#,
        r#"{"version": 1, "ops": [["gray"]]}"#,
        r#"{"version": 1, "ops": [{"op": "draw_rect", "rect": [0, 0, 1, 1], "color": [1]}]}"#,
        // ops が配列でない
        r#"{"version": 1, "ops": {"op": "gray"}}"#,
        // キーの重複
        r#"{"version": 1, "version": 1, "ops": []}"#,
        r#"{"version": 1, "ops": [], "ops": []}"#,
        r#"{"version": 1, "ops": [{"op": "resize", "width": 3, "width": 4}]}"#,
        r#"{"version": 1, "ops": [{"op": "gray", "op": "invert"}]}"#,
        // 型の違い
        r#"{"version": 1, "ops": [{"op": "resize", "width": "3"}]}"#,
        r#"{"version": 1, "ops": [{"op": "resize", "width": 3.0}]}"#,
        r#"{"version": 1, "ops": [{"op": "resize", "width": -3}]}"#,
        r#"{"version": 1, "ops": [{"op": "resize", "width": 4294967296}]}"#,
        r#"{"version": 1, "ops": [{"op": "gamma", "g": "2"}]}"#,
        r#"{"version": 1, "ops": [{"op": "invert", "channels": 256}]}"#,
        r#"{"version": 1, "ops": [{"op": "invert", "channels": ""}]}"#,
        r#"{"version": 1, "ops": [{"op": "curves", "points": [[0, 0, 0]]}]}"#,
        r#"{"version": 1, "ops": [{"op": "gray", "weights": 1}]}"#,
    ];
    for text in cases {
        let e = read(text).expect_err(text);
        assert_eq!(e.kind(), ErrorKind::InvalidArgument, "{text}: {e}");
    }
}

#[test]
fn errors_tell_the_position() {
    let m = rejects(
        r#"{"version": 1, "ops": [{"op": "gray"}, {"op": "invert"}, {"op": "resize", "width": 3, "bogus": 1}]}"#,
        ErrorKind::InvalidArgument,
        "ops[2]: ",
    );
    assert!(m.contains("bogus"), "{m}");
    rejects(
        r#"{"version": 1, "ops": [{"op": "gray"}, ["invert"]]}"#,
        ErrorKind::InvalidArgument,
        "ops[1]: ",
    );
}

#[test]
fn numbers_that_json_cannot_hold_are_not_written() {
    for (p, prefix) in [
        (Pipeline::new().gamma(f64::NAN), "ops[0].gamma: "),
        (
            Pipeline::new().invert().lut(&[0.0, f64::INFINITY]),
            "ops[1].lut: ",
        ),
        (
            Pipeline::new()
                .gray()
                .gray()
                .curves(&[(0.0, 0.0), (f64::NEG_INFINITY, 1.0)]),
            "ops[2].curves: ",
        ),
        (
            Pipeline::new().levels(&Levels {
                gamma: f64::INFINITY,
                ..Levels::default()
            }),
            "ops[0].levels: ",
        ),
    ] {
        let e = p.to_json().unwrap_err();
        assert_eq!(e.kind(), ErrorKind::InvalidArgument);
        assert!(e.to_string().starts_with(prefix), "{e}");
        assert!(e.to_string().contains("only finite numbers"), "{e}");
    }
    // 何も選ばないチャネルの名前も書けない
    let e = Pipeline::new()
        .invert_with(Channels::Named(NamedChannels::EMPTY))
        .to_json()
        .unwrap_err();
    assert!(e.to_string().starts_with("ops[0].invert: "), "{e}");
}

#[test]
fn a_read_pipeline_runs() {
    let img = Image::from_fn_u8(20, 10, Layout::Rgb, |x, y, c| {
        (x * 10 + y * 3 + c as u32) as u8
    })
    .unwrap();
    let p = read(
        r#"{"version": 1, "ops": [
            {"op": "crop", "x": 2, "y": 1, "width": 16, "height": 8},
            {"op": "gray"},
            {"op": "levels", "black": 0.1, "white": 0.9},
            {"op": "resize", "width": 8, "filter": "bilinear"},
            {"op": "posterize", "levels": 4}
        ]}"#,
    )
    .unwrap();
    let by_hand = img
        .crop(Rect::new(2, 1, 16, 8))
        .unwrap()
        .gray()
        .unwrap()
        .levels(&Levels {
            black: 0.1,
            white: 0.9,
            ..Levels::default()
        })
        .unwrap()
        .resize(
            &ResizeOptions::width(8)
                .unwrap()
                .with_filter(miwake::Filter::Bilinear),
        )
        .unwrap()
        .posterize(4)
        .unwrap();
    let out = p.run(&img).unwrap();
    assert!(out.same_pixels(&by_hand));
    assert_eq!((out.width(), out.height()), (8, 4));
}
