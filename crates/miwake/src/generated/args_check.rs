// `cargo xtask codegen` が生成した。手で書き換えない。
// 元は xtask/src/ops/ の操作の宣言。

//! 操作の宣言の式が実装の型と合うこと、Rust の既定値が宣言の既定値と同じことを確かめる。
//!
//! 関数の中には、コンパイルで確かめるだけで呼ばないものもある。param の値は、宣言の
//! 並びのままタプルで返す。
#![allow(dead_code, clippy::type_complexity)]

#[cfg(feature = "codec")]
mod open {
    pub(super) fn path(value: std::path::PathBuf) -> std::path::PathBuf {
        value
    }

    pub(super) fn options(
        gray: bool,
        orient: bool,
        limit_pixels: Option<u64>,
    ) -> miwake_core::Result<crate::OpenOptions> {
        Ok(crate::OpenOptions::default()
            .with_gray(gray)
            .with_orient(orient)
            .with_limit_pixels(limit_pixels))
    }

    pub(super) fn options_params(options: &crate::OpenOptions) -> (bool, bool, Option<u64>) {
        (options.gray, options.orient, options.limit_pixels)
    }

    pub(super) fn call(
        path: impl AsRef<std::path::Path>,
        options: &crate::OpenOptions,
    ) -> miwake_core::Result<miwake_core::Image> {
        crate::open_with(path, options)
    }
}

#[cfg(feature = "codec")]
mod decode {
    pub(super) fn bytes(value: Vec<u8>) -> Vec<u8> {
        value
    }

    pub(super) fn options(
        gray: bool,
        orient: bool,
        limit_pixels: Option<u64>,
    ) -> miwake_core::Result<crate::OpenOptions> {
        Ok(crate::OpenOptions::default()
            .with_gray(gray)
            .with_orient(orient)
            .with_limit_pixels(limit_pixels))
    }

    pub(super) fn options_params(options: &crate::OpenOptions) -> (bool, bool, Option<u64>) {
        (options.gray, options.orient, options.limit_pixels)
    }

    pub(super) fn call(
        bytes: &[u8],
        options: &crate::OpenOptions,
    ) -> miwake_core::Result<miwake_core::Image> {
        crate::decode_with(bytes, options)
    }
}

#[cfg(feature = "codec")]
mod save {
    pub(super) fn path(value: std::path::PathBuf) -> std::path::PathBuf {
        value
    }

    pub(super) fn format(
        value: Option<miwake_codec::FileFormat>,
    ) -> Option<miwake_codec::FileFormat> {
        value
    }

    pub(super) fn options(
        quality: Option<u8>,
        compression: Option<u8>,
    ) -> miwake_core::Result<miwake_codec::EncodeOptions> {
        Ok(miwake_codec::EncodeOptions {
            quality,
            compression,
        })
    }

    pub(super) fn options_params(
        options: &miwake_codec::EncodeOptions,
    ) -> (Option<u8>, Option<u8>) {
        (options.quality, options.compression)
    }

    pub(super) fn sync_new_file(value: bool) -> bool {
        value
    }
}

#[cfg(feature = "codec")]
mod encode {
    pub(super) fn format(value: miwake_codec::FileFormat) -> miwake_codec::FileFormat {
        value
    }

    pub(super) fn options(
        quality: Option<u8>,
        compression: Option<u8>,
    ) -> miwake_core::Result<miwake_codec::EncodeOptions> {
        Ok(miwake_codec::EncodeOptions {
            quality,
            compression,
        })
    }

    pub(super) fn options_params(
        options: &miwake_codec::EncodeOptions,
    ) -> (Option<u8>, Option<u8>) {
        (options.quality, options.compression)
    }
}

mod crop {
    pub(super) fn rect(
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> miwake_core::Result<miwake_core::Rect> {
        Ok(miwake_core::Rect::new(x, y, width, height))
    }

    pub(super) fn rect_params(rect: &miwake_core::Rect) -> (u32, u32, u32, u32) {
        (rect.x, rect.y, rect.width, rect.height)
    }

    pub(super) fn call(
        img: &miwake_core::Image,
        rect: miwake_core::Rect,
    ) -> miwake_core::Result<miwake_core::Image> {
        img.crop(rect)
    }
}

mod copy {
    pub(super) fn call(img: &miwake_core::Image) -> miwake_core::Image {
        img.copy()
    }
}

mod pad {
    pub(super) fn left(value: u32) -> u32 {
        value
    }

    pub(super) fn top(value: u32) -> u32 {
        value
    }

    pub(super) fn right(value: u32) -> u32 {
        value
    }

    pub(super) fn bottom(value: u32) -> u32 {
        value
    }

    pub(super) fn mode(value: miwake_ops::geometry::PadMode) -> miwake_ops::geometry::PadMode {
        value
    }

    pub(super) fn fill(value: Vec<f64>) -> Vec<f64> {
        value
    }
}

mod trim {
    pub(super) fn fuzz(value: f64) -> f64 {
        value
    }

    pub(super) fn background(value: Option<Vec<f64>>) -> Option<Vec<f64>> {
        value
    }
}

mod rotate90 {
    pub(super) fn turns(value: i32) -> i32 {
        value
    }
}

mod resize {
    pub(super) fn options(
        width: Option<u32>,
        height: Option<u32>,
        fit: miwake_ops::resize::Fit,
        filter: miwake_ops::resize::Filter,
        linear: bool,
    ) -> miwake_core::Result<miwake_ops::resize::ResizeOptions> {
        Ok(
            miwake_ops::resize::ResizeOptions::new(miwake_ops::resize::TargetSize::from_sides(
                width, height,
            )?)
            .with_fit(fit)
            .with_filter(filter)
            .with_linear(linear),
        )
    }

    pub(super) fn options_params(
        options: &miwake_ops::resize::ResizeOptions,
    ) -> (
        Option<u32>,
        Option<u32>,
        miwake_ops::resize::Fit,
        miwake_ops::resize::Filter,
        bool,
    ) {
        (
            options.target.width(),
            options.target.height(),
            options.fit,
            options.filter,
            options.linear,
        )
    }
}

mod vertical_join {
    pub(super) fn images(value: Vec<miwake_core::Image>) -> Vec<miwake_core::Image> {
        value
    }

    pub(super) fn call(images: &[miwake_core::Image]) -> miwake_core::Result<miwake_core::Image> {
        miwake_ops::geometry::vertical_join(images)
    }
}

mod gray {
    pub(super) fn weights(value: miwake_ops::color::GrayWeights) -> miwake_ops::color::GrayWeights {
        value
    }
}

mod to {
    pub(super) fn layout(value: miwake_core::Layout) -> miwake_core::Layout {
        value
    }
}

mod depth {
    pub(super) fn sample(value: miwake_core::SampleType) -> miwake_core::SampleType {
        value
    }
}

mod channel {
    pub(super) fn index(value: usize) -> usize {
        value
    }
}

mod merge {
    pub(super) fn planes(value: Vec<miwake_core::Image>) -> Vec<miwake_core::Image> {
        value
    }

    pub(super) fn layout(value: miwake_core::Layout) -> miwake_core::Layout {
        value
    }

    pub(super) fn call(
        planes: &[miwake_core::Image],
        layout: miwake_core::Layout,
    ) -> miwake_core::Result<miwake_core::Image> {
        miwake_ops::color::merge(planes, layout)
    }
}

mod color_at {
    pub(super) fn x(value: i32) -> i32 {
        value
    }

    pub(super) fn y(value: i32) -> i32 {
        value
    }

    pub(super) fn size(width: i32, height: i32) -> miwake_core::Result<(i32, i32)> {
        Ok((width, height))
    }

    pub(super) fn size_params(size: &(i32, i32)) -> (i32, i32) {
        (size.0, size.1)
    }

    pub(super) fn levels(value: u32) -> u32 {
        value
    }
}

mod color_name_at {
    pub(super) fn x(value: i32) -> i32 {
        value
    }

    pub(super) fn y(value: i32) -> i32 {
        value
    }

    pub(super) fn size(width: i32, height: i32) -> miwake_core::Result<(i32, i32)> {
        Ok((width, height))
    }

    pub(super) fn size_params(size: &(i32, i32)) -> (i32, i32) {
        (size.0, size.1)
    }

    pub(super) fn levels(value: u32) -> u32 {
        value
    }

    pub(super) fn palette(value: Option<Vec<(String, [u8; 3])>>) -> Option<Vec<(String, [u8; 3])>> {
        value
    }

    pub(super) fn quiet(value: bool) -> bool {
        value
    }
}

mod count_color {
    pub(super) fn rect(value: (i32, i32, i32, i32)) -> (i32, i32, i32, i32) {
        value
    }

    pub(super) fn lower(value: [u8; 3]) -> [u8; 3] {
        value
    }

    pub(super) fn upper(value: [u8; 3]) -> [u8; 3] {
        value
    }
}

mod color_run_length {
    pub(super) fn start(x: i32, y: i32) -> miwake_core::Result<(i32, i32)> {
        Ok((x, y))
    }

    pub(super) fn start_params(start: &(i32, i32)) -> (i32, i32) {
        (start.0, start.1)
    }

    pub(super) fn length(value: u32) -> u32 {
        value
    }

    pub(super) fn color(value: String) -> String {
        value
    }

    pub(super) fn invert(value: bool) -> bool {
        value
    }

    pub(super) fn levels(value: u32) -> u32 {
        value
    }

    pub(super) fn palette(value: Option<Vec<(String, [u8; 3])>>) -> Option<Vec<(String, [u8; 3])>> {
        value
    }
}

mod levels {
    pub(super) fn levels(
        black: f64,
        white: f64,
        gamma: f64,
        out_black: f64,
        out_white: f64,
    ) -> miwake_core::Result<miwake_ops::tone::Levels> {
        Ok(miwake_ops::tone::Levels {
            black,
            white,
            gamma,
            out_black,
            out_white,
        })
    }

    pub(super) fn levels_params(levels: &miwake_ops::tone::Levels) -> (f64, f64, f64, f64, f64) {
        (
            levels.black,
            levels.white,
            levels.gamma,
            levels.out_black,
            levels.out_white,
        )
    }

    pub(super) fn channels(value: miwake_ops::Channels) -> miwake_ops::Channels {
        value
    }
}

mod gamma {
    pub(super) fn g(value: f64) -> f64 {
        value
    }

    pub(super) fn channels(value: miwake_ops::Channels) -> miwake_ops::Channels {
        value
    }
}

mod brightness_contrast {
    pub(super) fn brightness(value: f64) -> f64 {
        value
    }

    pub(super) fn contrast(value: f64) -> f64 {
        value
    }

    pub(super) fn channels(value: miwake_ops::Channels) -> miwake_ops::Channels {
        value
    }
}

mod curves {
    pub(super) fn points(value: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
        value
    }

    pub(super) fn channels(value: miwake_ops::Channels) -> miwake_ops::Channels {
        value
    }
}

mod auto_level {
    pub(super) fn channels(value: miwake_ops::Channels) -> miwake_ops::Channels {
        value
    }
}

mod contrast_stretch {
    pub(super) fn black(value: f64) -> f64 {
        value
    }

    pub(super) fn white(value: f64) -> f64 {
        value
    }

    pub(super) fn channels(value: miwake_ops::Channels) -> miwake_ops::Channels {
        value
    }
}

mod normalize {
    pub(super) fn channels(value: miwake_ops::Channels) -> miwake_ops::Channels {
        value
    }
}

mod invert {
    pub(super) fn channels(value: miwake_ops::Channels) -> miwake_ops::Channels {
        value
    }
}

mod threshold {
    pub(super) fn value(value: f64) -> f64 {
        value
    }

    pub(super) fn channels(value: miwake_ops::Channels) -> miwake_ops::Channels {
        value
    }
}

mod posterize {
    pub(super) fn levels(value: u32) -> u32 {
        value
    }

    pub(super) fn channels(value: miwake_ops::Channels) -> miwake_ops::Channels {
        value
    }
}

mod lut {
    pub(super) fn table(value: Vec<f64>) -> Vec<f64> {
        value
    }

    pub(super) fn channels(value: miwake_ops::Channels) -> miwake_ops::Channels {
        value
    }
}

mod draw_rect {
    pub(super) fn rect(value: miwake_core::Rect) -> miwake_core::Rect {
        value
    }

    pub(super) fn color(value: Vec<f64>) -> Vec<f64> {
        value
    }

    pub(super) fn thickness(value: u32) -> u32 {
        value
    }
}

mod draw_circle {
    pub(super) fn center(value: (u64, u64)) -> (u64, u64) {
        value
    }

    pub(super) fn radius(value: u32) -> u32 {
        value
    }

    pub(super) fn color(value: Vec<f64>) -> Vec<f64> {
        value
    }

    pub(super) fn thickness(value: u32) -> u32 {
        value
    }
}

mod histogram {
    pub(super) fn bins(value: usize) -> usize {
        value
    }
}

#[cfg(feature = "match")]
mod find {
    pub(super) fn template(value: miwake_core::Image) -> miwake_core::Image {
        value
    }

    pub(super) fn threshold_state(value: Option<Option<f64>>) -> miwake_match::Threshold {
        match value {
            None => miwake_match::Threshold::Default,
            Some(None) => miwake_match::Threshold::Off,
            Some(Some(v)) => miwake_match::Threshold::Value(v),
        }
    }

    pub(super) fn options(
        metric: miwake_match::Metric,
        threshold: miwake_match::Threshold,
        tolerance: f64,
        roi: Option<miwake_core::Rect>,
        mask: miwake_match::MaskMode,
        deadline: Option<std::time::Duration>,
    ) -> miwake_core::Result<miwake_match::MatchOptions> {
        Ok(miwake_match::MatchOptions {
            metric,
            threshold,
            tolerance,
            roi,
            mask,
            deadline,
            ..miwake_match::MatchOptions::default()
        })
    }

    pub(super) fn options_params(
        options: &miwake_match::MatchOptions,
    ) -> (
        miwake_match::Metric,
        miwake_match::Threshold,
        f64,
        Option<miwake_core::Rect>,
        miwake_match::MaskMode,
        Option<std::time::Duration>,
    ) {
        (
            options.metric,
            options.threshold,
            options.tolerance,
            options.roi,
            options.mask.clone(),
            options.deadline,
        )
    }
}

#[cfg(feature = "match")]
mod find_all {
    pub(super) fn template(value: miwake_core::Image) -> miwake_core::Image {
        value
    }

    pub(super) fn threshold_state(value: Option<Option<f64>>) -> miwake_match::Threshold {
        match value {
            None => miwake_match::Threshold::Default,
            Some(None) => miwake_match::Threshold::Off,
            Some(Some(v)) => miwake_match::Threshold::Value(v),
        }
    }

    pub(super) fn options(
        metric: miwake_match::Metric,
        threshold: miwake_match::Threshold,
        tolerance: f64,
        roi: Option<miwake_core::Rect>,
        mask: miwake_match::MaskMode,
        max_overlap: f64,
        limit: Option<usize>,
        deadline: Option<std::time::Duration>,
    ) -> miwake_core::Result<miwake_match::MatchOptions> {
        Ok(miwake_match::MatchOptions {
            metric,
            threshold,
            tolerance,
            roi,
            mask,
            max_overlap,
            limit,
            deadline,
            ..miwake_match::MatchOptions::default()
        })
    }

    pub(super) fn options_params(
        options: &miwake_match::MatchOptions,
    ) -> (
        miwake_match::Metric,
        miwake_match::Threshold,
        f64,
        Option<miwake_core::Rect>,
        miwake_match::MaskMode,
        f64,
        Option<usize>,
        Option<std::time::Duration>,
    ) {
        (
            options.metric,
            options.threshold,
            options.tolerance,
            options.roi,
            options.mask.clone(),
            options.max_overlap,
            options.limit,
            options.deadline,
        )
    }
}

#[cfg(feature = "match")]
mod score_map {
    pub(super) fn template(value: miwake_core::Image) -> miwake_core::Image {
        value
    }

    pub(super) fn options(
        metric: miwake_match::Metric,
        tolerance: f64,
        roi: Option<miwake_core::Rect>,
        mask: miwake_match::MaskMode,
        deadline: Option<std::time::Duration>,
    ) -> miwake_core::Result<miwake_match::MatchOptions> {
        Ok(miwake_match::MatchOptions {
            metric,
            tolerance,
            roi,
            mask,
            deadline,
            ..miwake_match::MatchOptions::default()
        })
    }

    pub(super) fn options_params(
        options: &miwake_match::MatchOptions,
    ) -> (
        miwake_match::Metric,
        f64,
        Option<miwake_core::Rect>,
        miwake_match::MaskMode,
        Option<std::time::Duration>,
    ) {
        (
            options.metric,
            options.tolerance,
            options.roi,
            options.mask.clone(),
            options.deadline,
        )
    }
}

/// Rust の既定値から取り出した param の値が、宣言の既定値と同じ。
#[test]
fn rust_defaults_are_the_declared_defaults() {
    #[cfg(feature = "codec")]
    {
        let (gray, orient, limit_pixels) = open::options_params(&crate::OpenOptions::default());
        assert_eq!(format!("{:?}", gray), format!("{:?}", false), "open: gray");
        assert_eq!(
            format!("{:?}", orient),
            format!("{:?}", true),
            "open: orient"
        );
        assert_eq!(format!("{:?}", limit_pixels), "None", "open: limit_pixels");
    }
    #[cfg(feature = "codec")]
    {
        let (gray, orient, limit_pixels) = decode::options_params(&crate::OpenOptions::default());
        assert_eq!(
            format!("{:?}", gray),
            format!("{:?}", false),
            "decode: gray"
        );
        assert_eq!(
            format!("{:?}", orient),
            format!("{:?}", true),
            "decode: orient"
        );
        assert_eq!(
            format!("{:?}", limit_pixels),
            "None",
            "decode: limit_pixels"
        );
    }
    #[cfg(feature = "codec")]
    {
        let (quality, compression) = save::options_params(&miwake_codec::EncodeOptions::default());
        assert_eq!(format!("{:?}", quality), "None", "save: quality");
        assert_eq!(format!("{:?}", compression), "None", "save: compression");
    }
    #[cfg(feature = "codec")]
    {
        let (quality, compression) =
            encode::options_params(&miwake_codec::EncodeOptions::default());
        assert_eq!(format!("{:?}", quality), "None", "encode: quality");
        assert_eq!(format!("{:?}", compression), "None", "encode: compression");
    }
    {
        let default = (1, 1);
        let (width, height) = color_at::size_params(&default);
        assert_eq!(
            format!("{:?}", width),
            format!("{:?}", 1),
            "color_at: width"
        );
        assert_eq!(
            format!("{:?}", height),
            format!("{:?}", 1),
            "color_at: height"
        );
    }
    {
        let default = (1, 1);
        let (width, height) = color_name_at::size_params(&default);
        assert_eq!(
            format!("{:?}", width),
            format!("{:?}", 1),
            "color_name_at: width"
        );
        assert_eq!(
            format!("{:?}", height),
            format!("{:?}", 1),
            "color_name_at: height"
        );
    }
    #[cfg(feature = "match")]
    {
        let (metric, threshold, tolerance, roi, mask, deadline) =
            find::options_params(&miwake_match::MatchOptions::default());
        assert_eq!(
            format!("{:?}", metric),
            format!("{:?}", miwake_match::Metric::Auto),
            "find: metric"
        );
        assert_eq!(
            format!("{:?}", threshold),
            format!("{:?}", miwake_match::Threshold::Default),
            "find: threshold"
        );
        assert_eq!(
            format!("{:?}", tolerance),
            format!("{:?}", 0.0),
            "find: tolerance"
        );
        assert_eq!(format!("{:?}", roi), "None", "find: roi");
        assert_eq!(
            format!("{:?}", mask),
            format!("{:?}", miwake_match::MaskMode::Alpha),
            "find: mask"
        );
        assert_eq!(format!("{:?}", deadline), "None", "find: deadline");
    }
    #[cfg(feature = "match")]
    {
        let (metric, threshold, tolerance, roi, mask, max_overlap, limit, deadline) =
            find_all::options_params(&miwake_match::MatchOptions::default());
        assert_eq!(
            format!("{:?}", metric),
            format!("{:?}", miwake_match::Metric::Auto),
            "find_all: metric"
        );
        assert_eq!(
            format!("{:?}", threshold),
            format!("{:?}", miwake_match::Threshold::Default),
            "find_all: threshold"
        );
        assert_eq!(
            format!("{:?}", tolerance),
            format!("{:?}", 0.0),
            "find_all: tolerance"
        );
        assert_eq!(format!("{:?}", roi), "None", "find_all: roi");
        assert_eq!(
            format!("{:?}", mask),
            format!("{:?}", miwake_match::MaskMode::Alpha),
            "find_all: mask"
        );
        assert_eq!(
            format!("{:?}", max_overlap),
            format!("{:?}", 0.3),
            "find_all: max_overlap"
        );
        assert_eq!(format!("{:?}", limit), "None", "find_all: limit");
        assert_eq!(format!("{:?}", deadline), "None", "find_all: deadline");
    }
    #[cfg(feature = "match")]
    {
        let (metric, tolerance, roi, mask, deadline) =
            score_map::options_params(&miwake_match::MatchOptions::default());
        assert_eq!(
            format!("{:?}", metric),
            format!("{:?}", miwake_match::Metric::Auto),
            "score_map: metric"
        );
        assert_eq!(
            format!("{:?}", tolerance),
            format!("{:?}", 0.0),
            "score_map: tolerance"
        );
        assert_eq!(format!("{:?}", roi), "None", "score_map: roi");
        assert_eq!(
            format!("{:?}", mask),
            format!("{:?}", miwake_match::MaskMode::Alpha),
            "score_map: mask"
        );
        assert_eq!(format!("{:?}", deadline), "None", "score_map: deadline");
    }
}
