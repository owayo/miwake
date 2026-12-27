//! Pipeline: 実行の結果が、同じ操作を即時のメソッドで順に呼んだものと画素まで同じであること、
//! エラーに操作の位置と名前が付くこと、JSON で往復しても同じ Pipeline に戻ること。

mod common;

use std::collections::BTreeSet;

use common::identical;
use miwake::pipeline::JSON_SCHEMA_V1;
use miwake::prelude::*;
use miwake::{
    Error, ErrorKind, Filter, Fit, GrayWeights, Levels, NamedChannels, Op, PadMode, ResizeOptions,
    TargetSize,
};
use proptest::prelude::*;

/// 操作を即時のメソッドで当てる。Pipeline の実行 ([`Op::apply`]) とは別に、手で書いた対応。
fn immediate(img: &Image, op: &Op) -> miwake::Result<Image> {
    match op {
        Op::Crop { rect } => img.crop(*rect),
        Op::Pad {
            left,
            top,
            right,
            bottom,
            mode,
            fill,
        } => img.pad_with(*left, *top, *right, *bottom, *mode, fill),
        Op::FlipVertical => Ok(img.flip_vertical()),
        Op::FlipHorizontal => Ok(img.flip_horizontal()),
        Op::Rotate90 { turns } => Ok(img.rotate90(*turns)),
        Op::Resize { options } => img.resize(options),
        Op::Gray { weights } => img.gray_with(*weights),
        Op::To { layout } => img.to(*layout),
        Op::Premultiply => img.premultiply(),
        Op::Unpremultiply => img.unpremultiply(),
        Op::Depth { sample } => img.depth(*sample),
        Op::Channel { index } => img.channel(*index),
        Op::Levels { levels, channels } => img.levels_with(levels, *channels),
        Op::Gamma { g, channels } => img.gamma_with(*g, *channels),
        Op::BrightnessContrast {
            brightness,
            contrast,
            channels,
        } => img.brightness_contrast_with(*brightness, *contrast, *channels),
        Op::Curves { points, channels } => img.curves_with(points, *channels),
        Op::AutoLevel { channels } => img.auto_level_with(*channels),
        Op::ContrastStretch {
            black,
            white,
            channels,
        } => img.contrast_stretch_with(*black, *white, *channels),
        Op::Normalize { channels } => img.normalize_with(*channels),
        Op::Invert { channels } => img.invert_with(*channels),
        Op::Threshold { value, channels } => img.threshold_with(*value, *channels),
        Op::Posterize { levels, channels } => img.posterize_with(*levels, *channels),
        Op::Lut { table, channels } => img.lut_with(table, *channels),
        Op::DrawRect {
            rect,
            color,
            thickness,
        } => img.draw_rect_with(*rect, color, *thickness),
        Op::DrawCircle {
            center,
            radius,
            color,
            thickness,
        } => img.draw_circle_with(*center, *radius, color, *thickness),
        other => panic!("this test does not know {other:?}; add it to `immediate` and `op()`"),
    }
}

/// 操作を即時のメソッドで順に当てる。失敗したら、その位置とエラー。
fn run_immediately(img: &Image, ops: &[Op]) -> Result<Image, (usize, Error)> {
    let mut img = img.clone();
    for (i, op) in ops.iter().enumerate() {
        img = immediate(&img, op).map_err(|e| (i, e))?;
    }
    Ok(img)
}

/// Pipeline の実行と即時のメソッドの結果が同じこと (エラーなら、種類が同じで、文は位置と名前を
/// 添えたもの)。
fn check_same(img: &Image, ops: &[Op]) -> Result<(), TestCaseError> {
    match (
        Pipeline::from(ops.to_vec()).run(img),
        run_immediately(img, ops),
    ) {
        (Ok(a), Ok(b)) => prop_assert!(identical(&a, &b), "the images differ for {ops:?}"),
        (Err(a), Err((i, b))) => {
            prop_assert_eq!(a.kind(), b.kind());
            prop_assert_eq!(a.to_string(), format!("ops[{i}].{}: {b}", ops[i].name()));
        }
        (a, b) => prop_assert!(
            false,
            "{ops:?}: the pipeline gave {:?}, the methods {:?}",
            a.map(|_| ()),
            b.map(|_| ())
        ),
    }
    Ok(())
}

/// 試験が知っている操作を 1 つずつ。
fn one_of_each() -> Vec<Op> {
    vec![
        Op::Crop {
            rect: Rect::new(1, 1, 4, 3),
        },
        Op::Pad {
            left: 1,
            top: 2,
            right: 0,
            bottom: 1,
            mode: PadMode::Edge,
            fill: vec![0.0],
        },
        Op::FlipVertical,
        Op::FlipHorizontal,
        Op::Rotate90 { turns: 3 },
        Op::Resize {
            options: ResizeOptions::size(4, 5)
                .unwrap()
                .with_fit(Fit::Contain)
                .with_filter(Filter::Mitchell),
        },
        Op::Gray {
            weights: GrayWeights::Bt709,
        },
        Op::To {
            layout: Layout::Bgra,
        },
        Op::Premultiply,
        Op::Unpremultiply,
        Op::Depth {
            sample: SampleType::U16,
        },
        Op::Channel { index: 0 },
        Op::Levels {
            levels: Levels {
                black: 0.1,
                white: 0.9,
                gamma: 1.4,
                out_black: 0.0,
                out_white: 1.0,
            },
            channels: Channels::All,
        },
        Op::Gamma {
            g: 2.2,
            channels: Channels::Color,
        },
        Op::BrightnessContrast {
            brightness: 0.1,
            contrast: -0.3,
            channels: Channels::Color,
        },
        Op::Curves {
            points: vec![(0.0, 0.0), (0.5, 0.7), (1.0, 1.0)],
            channels: Channels::Color,
        },
        Op::AutoLevel {
            channels: Channels::Color,
        },
        Op::ContrastStretch {
            black: 0.05,
            white: 0.05,
            channels: Channels::Color,
        },
        Op::Normalize {
            channels: Channels::Color,
        },
        Op::Invert {
            channels: Channels::Alpha,
        },
        Op::Threshold {
            value: 0.5,
            channels: Channels::Color,
        },
        Op::Posterize {
            levels: 3,
            channels: Channels::Color,
        },
        Op::Lut {
            table: vec![1.0, 0.25, 0.0],
            channels: Channels::Color,
        },
        Op::DrawRect {
            rect: Rect::new(0, 1, 3, 3),
            color: vec![1.0, 0.0, 0.5],
            thickness: 1,
        },
        Op::DrawCircle {
            center: (3, 2),
            radius: 2,
            color: vec![0.5],
            thickness: 1,
        },
    ]
}

/// JSON Schema に載っている操作の名前 (`#/$defs/op_<name>` への参照)。
fn schema_op_names() -> BTreeSet<String> {
    let marker = "\"#/$defs/op_";
    JSON_SCHEMA_V1
        .match_indices(marker)
        .map(|(i, _)| {
            let rest = &JSON_SCHEMA_V1[i + marker.len()..];
            rest[..rest.find('"').expect("a closed string")].to_string()
        })
        .collect()
}

#[test]
fn the_tests_cover_every_pipeline_operation() {
    let tested: BTreeSet<String> = one_of_each()
        .iter()
        .map(|op| op.name().to_string())
        .collect();
    let schema = schema_op_names();
    assert!(!schema.is_empty());
    assert_eq!(tested, schema);
}

fn sample(layout: Layout, sample_type: SampleType) -> Image {
    Image::from_fn_u8(7, 5, layout, |x, y, c| {
        ((x * 41 + y * 13 + c as u32 * 67 + 5) % 256) as u8
    })
    .unwrap()
    .depth(sample_type)
    .unwrap()
}

#[test]
fn every_operation_runs_like_its_method() {
    for layout in Layout::ALL {
        for sample_type in [SampleType::U8, SampleType::U16, SampleType::F32] {
            let img = sample(layout, sample_type);
            for op in one_of_each() {
                check_same(&img, std::slice::from_ref(&op)).unwrap();
            }
            // 全部を続けて
            check_same(&img, &one_of_each()).unwrap();
        }
    }
}

#[test]
fn pointwise_tones_match_every_u8_value() {
    for layout in Layout::ALL {
        let img = Image::from_fn_u8(261, 6, layout, |x, y, c| (x + 37 * y + 71 * c as u32) as u8)
            .unwrap()
            .with_icc_profile(Some([1, 2, 3].into()));
        let view = img.crop(Rect::new(2, 1, 256, 4)).unwrap();
        for ch in [
            Channels::Color,
            Channels::All,
            Channels::Alpha,
            Channels::Mask(0b10),
            Channels::Named(NamedChannels::R | NamedChannels::A),
            Channels::Named(NamedChannels::Y),
        ] {
            let p = Pipeline::new()
                .gamma_with(2.2, ch)
                .invert_with(ch)
                .brightness_contrast_with(0.0, -0.6, ch)
                .levels_with(
                    &Levels {
                        gamma: 0.7,
                        ..Levels::default()
                    },
                    ch,
                )
                .curves_with(&[(0.0, 1.0), (0.42, 0.33), (1.0, 0.1)], ch)
                .lut_with(&[1.0, 0.25, 0.9], ch)
                .posterize_with(7, ch)
                .threshold_with(0.5, ch);
            // 末尾の 2 値化などで途中の丸めの差が隠れないように、各段の出力を比べる。
            for end in 2..=p.len() {
                check_same(&view, &p.ops()[..end]).unwrap();
            }
        }
    }
}

#[test]
fn tone_runs_stop_at_image_dependent_steps() {
    let img = sample(Layout::Rgba, SampleType::U8);
    let p = Pipeline::new()
        .gamma(2.2)
        .invert()
        .auto_level()
        .invert()
        .gamma(1.4)
        .contrast_stretch(0.1, 0.2)
        .invert_with(Channels::Alpha)
        .posterize_with(6, Channels::Alpha)
        .invert()
        .gamma(1.7)
        .normalize()
        .premultiply()
        .gamma(1.9)
        .invert()
        .unpremultiply()
        .invert()
        .gamma(0.7);
    check_same(&img, p.ops()).unwrap();
    let p = Pipeline::new().gamma(2.2).invert().threshold(0.5);
    check_same(&img.premultiply().unwrap(), p.ops()).unwrap();
    for sample in [SampleType::F32, SampleType::U16] {
        check_same(&img.depth(sample).unwrap(), p.ops()).unwrap();
    }
}

#[test]
fn tone_runs_report_the_first_error_in_operation_order() {
    let img = sample(Layout::Rgb, SampleType::U8);
    let a = Channels::Alpha;
    for p in [
        Pipeline::new().invert_with(a).gamma_with(-1.0, a),
        Pipeline::new().gamma_with(0.0, a).invert_with(a),
        Pipeline::new()
            .gray()
            .invert()
            .gamma(2.2)
            .posterize(1)
            .gamma(0.0),
        Pipeline::new().invert().invert().lut(&[0.0]).curves(&[]),
        Pipeline::new()
            .invert()
            .invert()
            .gray()
            .invert_with(a)
            .invert_with(a),
    ] {
        check_same(&img, p.ops()).unwrap();
    }
}

#[test]
fn consecutive_drawings_match_immediate_operations_on_shared_crops() {
    for layout in Layout::ALL {
        let color = &[0.8, 0.2, 0.1, 0.5][..layout.channels()];
        let p = Pipeline::new()
            .draw_rect_with(Rect::new(0, 0, 4, 3), color, 2)
            .draw_circle_with((2, 1), 2, &[0.7], 2)
            .draw_rect(Rect::new(3, 1, 7, 9), &[0.25])
            .draw_circle((0, 0), 2, color)
            .draw_rect(Rect::new(u32::MAX, u32::MAX, 2, 2), &[0.9])
            .draw_circle((u64::MAX, u64::MAX), u32::MAX, &[1.0]);
        for depth in [SampleType::U8, SampleType::U16, SampleType::F32] {
            let img = sample(layout, depth).with_icc_profile(Some([1, 2, 3].into()));
            let before = img.copy();
            let view = img.crop(Rect::new(1, 1, 5, 3)).unwrap();
            let shared = view.clone();
            for end in 2..=p.len() {
                check_same(&view, &p.ops()[..end]).unwrap();
            }
            if layout.has_alpha() {
                check_same(&view.with_premultiplied(true), p.ops()).unwrap();
            }
            assert!(identical(&img, &before));
            assert!(identical(
                &shared,
                &before.crop(Rect::new(1, 1, 5, 3)).unwrap()
            ));
        }
    }
}

#[test]
fn drawings_and_tone_tables_run_in_order() {
    let img = sample(Layout::Rgba, SampleType::U8);
    let p = Pipeline::new()
        .gamma(2.2)
        .invert()
        .draw_circle((1, 2), 2, &[0.2])
        .draw_rect(Rect::new(0, 0, 5, 4), &[0.8])
        .invert()
        .gamma(0.7)
        .draw_rect(Rect::new(2, 1, 4, 3), &[0.6])
        .draw_circle((5, 1), 3, &[0.1]);
    check_same(&img, p.ops()).unwrap();
}

#[test]
fn drawing_errors_keep_validation_order_and_absolute_indices() {
    let img = sample(Layout::Rgb, SampleType::U8);
    let rect = Rect::new(0, 0, 3, 3);
    let p = Pipeline::new().invert().gamma(1.2).draw_rect(rect, &[0.5]);
    for bad in [
        p.clone().draw_circle_with((1, 1), 0, &[], 0),
        p.clone().draw_rect_with(Rect::new(0, 0, 0, 3), &[], 0),
        p.clone().draw_rect_with(rect, &[], 0),
        p.clone().draw_circle((u64::MAX, u64::MAX), 1, &[f64::NAN]),
        p.draw_circle((1, 1), 1, &[0.3])
            .draw_rect(rect, &[0.0, 0.5]),
    ] {
        check_same(&img, bad.draw_circle((1, 1), 0, &[]).gamma(0.0).ops()).unwrap();
    }
}

#[test]
fn an_empty_pipeline_returns_the_input() {
    let img = sample(Layout::Rgba, SampleType::U8).with_premultiplied(true);
    let empty = Pipeline::new();
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert!(identical(&empty.run(&img).unwrap(), &img));
}

#[test]
fn errors_name_the_failing_operation() {
    let img = sample(Layout::Rgb, SampleType::U8);
    // gray で 1 チャネルになるので、channel(2) が失敗する
    let pipeline = Pipeline::new().gray().invert().channel(2).flip_vertical();
    let err = pipeline.run(&img).unwrap_err();
    let direct = img
        .gray()
        .unwrap()
        .invert()
        .unwrap()
        .channel(2)
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidArgument);
    assert_eq!(err.kind(), direct.kind());
    assert_eq!(err.to_string(), format!("ops[2].channel: {direct}"));
    let Error::Context { context, error } = &err else {
        panic!("{err:?}");
    };
    assert_eq!(context, "ops[2].channel");
    assert_eq!(error.to_string(), direct.to_string());

    // 引数の検査は実行のとき
    let bad = Pipeline::new().gamma(-1.0);
    let err = bad.run(&img).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidArgument);
    assert!(err.to_string().starts_with("ops[0].gamma: "), "{err}");
}

#[test]
fn builders_store_the_same_operations_as_the_variants() {
    let resize = ResizeOptions::width(320).unwrap();
    let built = Pipeline::new()
        .gray()
        .resize(&resize)
        .pad(1, 2, 3, 4)
        .levels(&Levels::default())
        .draw_rect(Rect::new(0, 0, 2, 2), &[1.0]);
    let expected = Pipeline::from(vec![
        Op::Gray {
            weights: GrayWeights::Bt601,
        },
        Op::Resize { options: resize },
        Op::Pad {
            left: 1,
            top: 2,
            right: 3,
            bottom: 4,
            mode: PadMode::Constant,
            fill: vec![0.0],
        },
        Op::Levels {
            levels: Levels::default(),
            channels: Channels::Color,
        },
        Op::DrawRect {
            rect: Rect::new(0, 0, 2, 2),
            color: vec![1.0],
            thickness: 1,
        },
    ]);
    assert_eq!(built, expected);
    assert_eq!(built.ops().len(), 5);
    let mut pushed = Pipeline::new();
    pushed.extend(expected.clone().into_ops());
    assert_eq!(pushed, expected);
    assert_eq!(
        expected.ops().iter().cloned().collect::<Pipeline>(),
        expected
    );
}

/// 版 1 の JSON が、生成した JSON Schema の形に収まること (キーは Schema の `properties` に
/// あり、`required` はすべてある)。
#[cfg(feature = "json")]
#[test]
fn the_json_matches_the_schema() {
    let schema: serde_json::Value = serde_json::from_str(JSON_SCHEMA_V1).unwrap();
    assert_eq!(
        schema["$schema"],
        "https://json-schema.org/draft/2020-12/schema"
    );
    let doc: serde_json::Value =
        serde_json::from_str(&Pipeline::from(one_of_each()).to_json().unwrap()).unwrap();
    assert_eq!(doc["version"], 1);
    for op in doc["ops"].as_array().unwrap() {
        let name = op["op"].as_str().unwrap();
        let def = &schema["$defs"][format!("op_{name}")];
        let properties = def["properties"].as_object().unwrap();
        for key in op.as_object().unwrap().keys() {
            assert!(
                properties.contains_key(key),
                "{name}: {key} is not in the schema"
            );
        }
        for key in def["required"].as_array().unwrap() {
            assert!(
                op.get(key.as_str().unwrap()).is_some(),
                "{name}: {key} is missing"
            );
        }
    }
}

fn channels() -> impl Strategy<Value = Channels> {
    let named = (1u8..32).prop_map(|bits| {
        let all = [
            NamedChannels::R,
            NamedChannels::G,
            NamedChannels::B,
            NamedChannels::A,
            NamedChannels::Y,
        ];
        Channels::Named(
            all.iter()
                .enumerate()
                .filter(|&(i, _)| bits & (1 << i) != 0)
                .fold(NamedChannels::EMPTY, |acc, (_, &n)| acc | n),
        )
    });
    prop_oneof![
        3 => Just(Channels::Color),
        1 => Just(Channels::All),
        1 => Just(Channels::Alpha),
        1 => (0u8..32).prop_map(Channels::Mask),
        1 => named,
    ]
}

fn layout() -> impl Strategy<Value = Layout> {
    prop::sample::select(Layout::ALL.to_vec())
}

fn sample_type() -> impl Strategy<Value = SampleType> {
    prop::sample::select(vec![SampleType::U8, SampleType::U16, SampleType::F32])
}

fn unit() -> impl Strategy<Value = f64> {
    0.0f64..=1.0
}

fn rect() -> impl Strategy<Value = Rect> {
    (0u32..6, 0u32..6, 0u32..9, 0u32..9).prop_map(|(x, y, w, h)| Rect::new(x, y, w, h))
}

/// 操作。範囲外の引数も混ぜて、エラーの道も比べる。
fn op() -> impl Strategy<Value = Op> {
    let pad_mode = prop::sample::select(vec![PadMode::Constant, PadMode::Edge, PadMode::Reflect]);
    let fit = prop::sample::select(vec![Fit::Stretch, Fit::Contain, Fit::Cover]);
    let filter = prop::sample::select(vec![
        Filter::Nearest,
        Filter::Box,
        Filter::Bilinear,
        Filter::Bicubic,
        Filter::Mitchell,
        Filter::Lanczos3,
    ]);
    let weights = prop::sample::select(vec![
        GrayWeights::Bt601,
        GrayWeights::Bt709,
        GrayWeights::Average,
    ]);
    prop_oneof![
        rect().prop_map(|rect| Op::Crop { rect }),
        (
            0u32..3,
            0u32..3,
            0u32..3,
            0u32..3,
            pad_mode,
            prop::collection::vec(unit(), 1..5)
        )
            .prop_map(|(left, top, right, bottom, mode, fill)| Op::Pad {
                left,
                top,
                right,
                bottom,
                mode,
                fill,
            }),
        Just(Op::FlipVertical),
        Just(Op::FlipHorizontal),
        (-5i32..6).prop_map(|turns| Op::Rotate90 { turns }),
        (
            prop::option::of(1u32..10),
            prop::option::of(1u32..10),
            fit,
            filter,
            any::<bool>()
        )
            .prop_filter_map("resize needs a side", |(w, h, fit, filter, linear)| {
                let target = TargetSize::from_sides(w, h).ok()?;
                Some(Op::Resize {
                    options: ResizeOptions::new(target)
                        .with_fit(fit)
                        .with_filter(filter)
                        .with_linear(linear),
                })
            }),
        weights.prop_map(|weights| Op::Gray { weights }),
        layout().prop_map(|layout| Op::To { layout }),
        Just(Op::Premultiply),
        Just(Op::Unpremultiply),
        sample_type().prop_map(|sample| Op::Depth { sample }),
        (0usize..5).prop_map(|index| Op::Channel { index }),
        (
            0.0f64..0.5,
            0.4f64..1.0,
            0.2f64..3.0,
            unit(),
            unit(),
            channels()
        )
            .prop_map(|(black, white, gamma, out_black, out_white, channels)| {
                Op::Levels {
                    levels: Levels {
                        black,
                        white,
                        gamma,
                        out_black,
                        out_white,
                    },
                    channels,
                }
            }),
        (-0.5f64..4.0, channels()).prop_map(|(g, channels)| Op::Gamma { g, channels }),
        (-1.0f64..=1.0, -1.0f64..=1.0, channels()).prop_map(|(brightness, contrast, channels)| {
            Op::BrightnessContrast {
                brightness,
                contrast,
                channels,
            }
        }),
        (prop::collection::vec((unit(), unit()), 1..5), channels())
            .prop_map(|(points, channels)| Op::Curves { points, channels }),
        channels().prop_map(|channels| Op::AutoLevel { channels }),
        (0.0f64..0.6, 0.0f64..0.6, channels()).prop_map(|(black, white, channels)| {
            Op::ContrastStretch {
                black,
                white,
                channels,
            }
        }),
        channels().prop_map(|channels| Op::Normalize { channels }),
        channels().prop_map(|channels| Op::Invert { channels }),
        (unit(), channels()).prop_map(|(value, channels)| Op::Threshold { value, channels }),
        (0u32..6, channels()).prop_map(|(levels, channels)| Op::Posterize { levels, channels }),
        (prop::collection::vec(unit(), 1..6), channels())
            .prop_map(|(table, channels)| Op::Lut { table, channels }),
        (rect(), prop::collection::vec(unit(), 1..5), 0u32..4).prop_map(
            |(rect, color, thickness)| Op::DrawRect {
                rect,
                color,
                thickness,
            }
        ),
        (
            (0u64..12, 0u64..12),
            0u32..10,
            prop::collection::vec(unit(), 1..5),
            0u32..4
        )
            .prop_map(|(center, radius, color, thickness)| Op::DrawCircle {
                center,
                radius,
                color,
                thickness,
            }),
    ]
}

/// 入力の画像。並び、サンプルの型、乗算済みの印、大きさを変える。
fn image() -> impl Strategy<Value = Image> {
    (
        1u32..10,
        1u32..10,
        layout(),
        sample_type(),
        any::<bool>(),
        any::<u32>(),
    )
        .prop_map(|(w, h, layout, sample_type, premultiplied, seed)| {
            Image::from_fn_u8(w, h, layout, |x, y, c| {
                let v = seed
                    .wrapping_add(x.wrapping_mul(0x9e37_79b9))
                    .wrapping_add(y.wrapping_mul(0x85eb_ca6b))
                    .wrapping_add((c as u32).wrapping_mul(0xc2b2_ae35));
                (v ^ (v >> 15)).to_le_bytes()[1]
            })
            .unwrap()
            .depth(sample_type)
            .unwrap()
            .with_premultiplied(premultiplied && layout.has_alpha())
        })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]

    #[test]
    fn running_a_pipeline_equals_calling_the_methods(
        img in image(),
        ops in prop::collection::vec(op(), 0..7),
    ) {
        check_same(&img, &ops)?;
    }

    #[cfg(feature = "json")]
    #[test]
    fn json_round_trips_to_the_same_pipeline(ops in prop::collection::vec(op(), 0..7)) {
        let pipeline = Pipeline::from(ops);
        let json = pipeline.to_json().unwrap();
        prop_assert_eq!(&Pipeline::from_json(&json).unwrap(), &pipeline);
        let pretty = pipeline.to_json_pretty().unwrap();
        prop_assert_eq!(&Pipeline::from_json(&pretty).unwrap(), &pipeline);
    }
}
