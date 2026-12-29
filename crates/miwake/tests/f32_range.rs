//! 0〜1 の範囲を外れた f32 の値を公開 API に渡したときの扱い。

use miwake::prelude::*;
use miwake::{ImageBuf, PixelFormat};

fn gray_f32(values: &[f32]) -> Image {
    let format = PixelFormat::new(SampleType::F32, Layout::Gray);
    let mut buf = ImageBuf::new(values.len() as u32, 1, format).unwrap();
    buf.row_f32_mut(0).copy_from_slice(values);
    buf.into_image()
}

#[test]
fn gamma_keeps_the_sign_and_posterize_clamps_before_rounding() {
    let image = gray_f32(&[-0.5, 0.25, 1.5, 2.0]);
    assert_eq!(
        image.gamma(0.5).unwrap().row_f32(0),
        &[-0.25, 0.0625, 2.25, 4.0]
    );
    assert_eq!(
        image.posterize(2).unwrap().row_f32(0),
        &[0.0, 0.0, 1.0, 1.0]
    );
}

#[cfg(feature = "match")]
#[test]
fn only_positive_f32_mask_values_count_even_with_a_u8_template() {
    use miwake::{MaskMode, MatchOptions, Metric};

    let format = PixelFormat::new(SampleType::U8, Layout::Gray);
    let gray = |pixels: &[u8]| Image::from_packed(4, 1, format, pixels).unwrap();
    let image = gray(&[1, 2, 3, 4]);
    let options = MatchOptions {
        metric: Metric::Exact,
        mask: MaskMode::Image(gray_f32(&[0.25, -1.0, 0.0, f32::NAN])),
        ..MatchOptions::default()
    };
    let template = gray(&[1, 0, 0, 0]);
    assert!(image.find_with(&template, &options).unwrap().is_some());
    let template = gray(&[0, 2, 3, 4]);
    assert!(image.find_with(&template, &options).unwrap().is_none());
}
