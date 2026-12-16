//! facade のメソッドが実装のクレートの関数をそのまま呼ぶこと (結果が画素まで同じ) と、短い形が
//! 既定値を渡した `_with` の形と同じであること。

mod common;

use common::identical;
use miwake::prelude::*;
use miwake::{Filter, Fit, GrayWeights, Levels, NamedChannels, PadMode, ResizeOptions, ops};

/// 13×9 の、画素の値がばらばらな画像。
fn sample(layout: Layout) -> Image {
    Image::from_fn_u8(13, 9, layout, |x, y, c| {
        ((x * 29 + y * 7 + c as u32 * 53 + 11) % 251) as u8
    })
    .unwrap()
}

/// 画像の結果が同じ (エラーなら種類と文が同じ)。
#[track_caller]
fn assert_same(a: miwake::Result<Image>, b: miwake::Result<Image>) {
    match (a, b) {
        (Ok(a), Ok(b)) => assert!(identical(&a, &b), "the images differ"),
        (Err(a), Err(b)) => {
            assert_eq!(a.kind(), b.kind());
            assert_eq!(a.to_string(), b.to_string());
        }
        (a, b) => panic!("one failed: {a:?} / {b:?}"),
    }
}

#[test]
fn color_sampling_uses_the_default_palette_and_requested_levels() {
    let img = Image::from_fn_u8(2, 1, Layout::Rgb, |x, _, c| {
        [[0, 0, 64], [0, 0, 192]][x as usize][c]
    })
    .unwrap();
    assert_eq!(img.color_at(0, 0).unwrap(), "#000040");
    assert_eq!(img.color_name_at(0, 0).unwrap(), "black");
    assert_eq!(img.color_at_with(-1, 0, (3, 1), 2).unwrap(), "#0000FF");
    let palette = [("on".into(), [0, 0, 255]), ("off".into(), [0, 0, 0])];
    assert_eq!(img.color_run_length((0, 0), 2, "black").unwrap(), 1);
    assert_eq!(
        img.color_run_length_with((-1, 0), 4, "on", true, 2, Some(&palette))
            .unwrap(),
        2
    );
    assert_eq!(
        img.color_name_at_with(-1, 0, (3, 1), 2, Some(&palette), false)
            .unwrap(),
        "on"
    );
}

#[test]
fn count_color_counts_scattered_pixels_within_inclusive_bounds() {
    let img = Image::from_fn_u8(5, 5, Layout::Rgb, |x, y, c| {
        if x % 4 == 0 && y % 4 == 0 && c == 0 {
            250
        } else {
            0
        }
    })
    .unwrap();
    assert_eq!(img.color_at_with(0, 0, (5, 5), 256).unwrap(), "#280000");
    let count = |rect| img.count_color(rect, [220, 0, 0], [250, 60, 60]).unwrap();
    assert_eq!(count((0, 0, 5, 5)), 4);
    assert_eq!(count((-1, 0, 5, 6)), 2);
    assert_eq!(count((5, 0, 3, 5)), 0);
    assert_eq!(count((i32::MIN, 0, i32::MAX, 1)), 0);
    assert!(img.count_color((0, 0, 0, 0), [1, 2, 3], [3, 1, 3]).is_err());
}

#[test]
fn geometry_methods_call_the_ops_functions() {
    for layout in Layout::ALL {
        let img = sample(layout);
        assert_same(
            img.pad_with(1, 2, 3, 4, PadMode::Reflect, &[0.5]),
            ops::geometry::pad(&img, 1, 2, 3, 4, PadMode::Reflect, &[0.5]),
        );
        assert_same(
            img.pad(2, 0, 1, 3),
            img.pad_with(2, 0, 1, 3, PadMode::Constant, &[0.0]),
        );

        let framed = img.pad_with(2, 1, 3, 2, PadMode::Constant, &[1.0]).unwrap();
        let (a, ra) = framed.trim_with(0.0, Some(&[1.0])).unwrap();
        let (b, rb) = ops::geometry::trim(&framed, 0.0, Some(&[1.0])).unwrap();
        assert!(identical(&a, &b));
        assert_eq!(ra, rb);
        let (c, rc) = framed.trim().unwrap();
        let (d, rd) = framed.trim_with(0.0, None).unwrap();
        assert!(identical(&c, &d));
        assert_eq!(rc, rd);

        assert!(identical(
            &img.flip_vertical(),
            &ops::geometry::flip_vertical(&img)
        ));
        assert!(identical(
            &img.flip_horizontal(),
            &ops::geometry::flip_horizontal(&img)
        ));
        for turns in -5..=5 {
            assert!(identical(
                &img.rotate90(turns),
                &ops::geometry::rotate90(&img, turns)
            ));
        }
        for options in [
            ResizeOptions::width(5).unwrap(),
            ResizeOptions::height(20).unwrap(),
            ResizeOptions::size(4, 7)
                .unwrap()
                .with_fit(Fit::Cover)
                .with_filter(Filter::Bicubic)
                .with_linear(true),
        ] {
            assert_same(img.resize(&options), ops::resize::resize(&img, &options));
        }
    }
}

#[test]
fn color_methods_call_the_ops_functions() {
    for layout in Layout::ALL {
        let img = sample(layout);
        for weights in [GrayWeights::Bt601, GrayWeights::Bt709, GrayWeights::Average] {
            assert_same(img.gray_with(weights), ops::color::gray(&img, weights));
        }
        assert_same(img.gray(), img.gray_with(GrayWeights::Bt601));
        for to in Layout::ALL {
            assert_same(img.to(to), ops::color::to_layout(&img, to));
        }
        assert_same(img.premultiply(), ops::color::premultiply(&img));
        let pre = img.with_premultiplied(layout.has_alpha());
        assert_same(pre.unpremultiply(), ops::color::unpremultiply(&pre));
        for sample_type in [SampleType::U8, SampleType::U16, SampleType::F32] {
            assert_same(img.depth(sample_type), ops::color::depth(&img, sample_type));
        }
        for index in 0..5 {
            assert_same(img.channel(index), ops::color::channel(&img, index));
        }
        let a = img.split();
        let b = ops::color::split(&img);
        assert_eq!(a.len(), b.len());
        assert!(a.iter().zip(&b).all(|(a, b)| identical(a, b)));
    }
}

#[test]
fn tone_methods_call_the_ops_functions() {
    let channel_choices = [
        Channels::Color,
        Channels::All,
        Channels::Alpha,
        Channels::Mask(0b101),
        Channels::Named(NamedChannels::R | NamedChannels::A),
    ];
    let levels = Levels {
        black: 0.1,
        white: 0.8,
        gamma: 1.3,
        out_black: 0.05,
        out_white: 0.9,
    };
    for layout in Layout::ALL {
        let img = sample(layout);
        assert_same(
            img.levels(&levels),
            img.levels_with(&levels, Channels::Color),
        );
        assert_same(img.gamma(2.2), img.gamma_with(2.2, Channels::Color));
        assert_same(
            img.brightness_contrast(0.1, 0.3),
            img.brightness_contrast_with(0.1, 0.3, Channels::Color),
        );
        for ch in channel_choices {
            assert_same(
                img.levels_with(&levels, ch),
                ops::tone::levels(&img, &levels, ch),
            );
            assert_same(img.gamma_with(0.7, ch), ops::tone::gamma(&img, 0.7, ch));
            assert_same(
                img.brightness_contrast_with(-0.2, 0.4, ch),
                ops::tone::brightness_contrast(&img, -0.2, 0.4, ch),
            );
            let points = [(0.0, 0.1), (0.4, 0.6), (1.0, 0.9)];
            assert_same(
                img.curves_with(&points, ch),
                ops::tone::curves(&img, &points, ch),
            );
            assert_same(img.auto_level_with(ch), ops::tone::auto_level(&img, ch));
            assert_same(
                img.contrast_stretch_with(0.05, 0.1, ch),
                ops::tone::contrast_stretch(&img, 0.05, 0.1, ch),
            );
            assert_same(img.normalize_with(ch), ops::tone::normalize(&img, ch));
            assert_same(img.invert_with(ch), ops::tone::invert(&img, ch));
            assert_same(
                img.threshold_with(0.4, ch),
                ops::tone::threshold(&img, 0.4, ch),
            );
            assert_same(img.posterize_with(3, ch), ops::tone::posterize(&img, 3, ch));
            let table = [0.0, 0.7, 0.2, 1.0];
            assert_same(img.lut_with(&table, ch), ops::tone::lut(&img, &table, ch));
        }
        let points = [(0.0, 1.0), (1.0, 0.0)];
        assert_same(
            img.curves(&points),
            img.curves_with(&points, Channels::Color),
        );
        assert_same(img.auto_level(), img.auto_level_with(Channels::Color));
        assert_same(
            img.contrast_stretch(0.01, 0.02),
            img.contrast_stretch_with(0.01, 0.02, Channels::Color),
        );
        assert_same(img.normalize(), img.normalize_with(Channels::Color));
        assert_same(img.invert(), img.invert_with(Channels::Color));
        assert_same(img.threshold(0.5), img.threshold_with(0.5, Channels::Color));
        assert_same(img.posterize(4), img.posterize_with(4, Channels::Color));
        assert_same(
            img.lut(&[1.0, 0.0]),
            img.lut_with(&[1.0, 0.0], Channels::Color),
        );
    }
}

#[test]
fn draw_and_stats_methods_call_the_ops_functions() {
    for layout in Layout::ALL {
        let img = sample(layout);
        let rect = Rect::new(2, 1, 8, 6);
        assert_same(
            img.draw_rect_with(rect, &[0.2, 0.4, 0.6], 2),
            ops::draw::draw_rect(&img, rect, &[0.2, 0.4, 0.6], 2),
        );
        assert_same(
            img.draw_rect(rect, &[1.0]),
            img.draw_rect_with(rect, &[1.0], 1),
        );
        assert_eq!(
            img.histogram_with(7).unwrap(),
            ops::stats::histogram(&img, 7).unwrap()
        );
        assert_eq!(img.histogram().unwrap(), img.histogram_with(256).unwrap());
        assert_eq!(img.stats().unwrap(), ops::stats::stats(&img).unwrap());
    }
}

#[cfg(feature = "match")]
#[test]
fn matching_methods_call_the_match_functions() {
    use miwake::{MatchOptions, Metric, Threshold, matching};

    let img = sample(Layout::Rgb);
    let template = img.crop(Rect::new(3, 2, 5, 4)).unwrap().copy();
    let options = MatchOptions {
        metric: Metric::Ssd,
        threshold: Threshold::Off,
        max_overlap: 1.0,
        limit: Some(5),
        ..MatchOptions::default()
    };
    assert_eq!(
        img.find_with(&template, &options).unwrap(),
        matching::find(&img, &template, &options).unwrap()
    );
    assert_eq!(
        img.find(&template).unwrap(),
        img.find_with(&template, &MatchOptions::default()).unwrap()
    );
    let found = img
        .find(&template)
        .unwrap()
        .expect("the template is in the image");
    assert_eq!((found.x, found.y), (3, 2));
    assert_eq!(
        img.find_all_with(&template, &options).unwrap(),
        matching::find_all(&img, &template, &options).unwrap()
    );
    assert_eq!(
        img.find_all(&template).unwrap(),
        img.find_all_with(&template, &MatchOptions::default())
            .unwrap()
    );
    assert_same(
        img.score_map_with(&template, &options),
        matching::score_map(&img, &template, &options),
    );
    assert_same(
        img.score_map(&template),
        img.score_map_with(&template, &MatchOptions::default()),
    );
}

#[cfg(feature = "codec")]
#[test]
fn codec_methods_call_the_codec_functions() {
    use miwake::{EncodeOptions, FileFormat, codec};

    let img = sample(Layout::Rgba);
    for format in [
        FileFormat::Png,
        FileFormat::Jpeg,
        FileFormat::Bmp,
        FileFormat::WebP,
    ] {
        let options = EncodeOptions {
            quality: Some(70),
            compression: Some(9),
        };
        let rgb = img.to(Layout::Rgb).unwrap();
        let input = if format == FileFormat::Jpeg {
            &rgb
        } else {
            &img
        };
        assert_eq!(
            input.encode_with(format, &options).unwrap(),
            codec::encode(input, format, &options).unwrap()
        );
        assert_eq!(
            input.encode(format).unwrap(),
            input
                .encode_with(format, &EncodeOptions::default())
                .unwrap()
        );
    }

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.png");
    img.save(&path).unwrap();
    assert_eq!(
        std::fs::read(&path).unwrap(),
        img.encode(FileFormat::Png).unwrap()
    );
    // 拡張子と違う形式を指定できる
    let path = dir.path().join("b.bin");
    img.save_with(&path, Some(FileFormat::Bmp), &EncodeOptions::default())
        .unwrap();
    assert_eq!(
        std::fs::read(&path).unwrap(),
        img.encode(FileFormat::Bmp).unwrap()
    );
    // 片付けの失敗も試験の失敗にする (drop では無視される)
    dir.close().unwrap();
}
