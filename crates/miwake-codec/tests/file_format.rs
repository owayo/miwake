//! リファレンスの `file_format` 表に沿って、書き出して読み直した画像の並びと値を確かめる。

use miwake_codec::{DecodeOptions, EncodeOptions, FileFormat, decode, encode};
use miwake_core::{ErrorKind, Image, Layout, PixelFormat, SampleType};

fn pixel(layout: Layout, values: &[u8]) -> Image {
    Image::from_packed(1, 1, PixelFormat::new(SampleType::U8, layout), values).unwrap()
}

fn round_trip(img: &Image, format: FileFormat) -> Image {
    let bytes = encode(img, format, &EncodeOptions::default()).unwrap();
    let decoded = decode(&bytes, &DecodeOptions::default()).unwrap();
    assert_eq!(decoded.format, format);
    assert_eq!(decoded.image.sample_type(), img.sample_type(), "{format:?}");
    decoded.image
}

#[test]
fn transparent_red_keeps_its_color_but_jpeg_drops_alpha() {
    let red = pixel(Layout::Rgba, &[255, 0, 0, 0]);
    for format in [FileFormat::Png, FileFormat::WebP, FileFormat::Bmp] {
        let img = round_trip(&red, format);
        assert_eq!(img.layout(), Layout::Rgba, "{format:?}");
        assert_eq!(img.row(0), red.row(0), "{format:?}");
    }

    let img = round_trip(&red, FileFormat::Jpeg);
    assert_eq!(img.layout(), Layout::Rgb);
    // JPEG は非可逆なので、同じ赤の RGB 画像も往復させて比べる。
    let opaque = round_trip(&pixel(Layout::Rgb, &[255, 0, 0]), FileFormat::Jpeg);
    assert_eq!(img.row(0), opaque.row(0));
}

#[test]
fn gray_with_and_without_alpha() {
    let gray = pixel(Layout::Gray, &[128]);
    let graya = pixel(Layout::GrayA, &[128, 64]);
    for format in FileFormat::ALL {
        let plain = round_trip(&gray, format);
        let alpha = round_trip(&graya, format);
        match format {
            FileFormat::Png => {
                assert_eq!(plain.layout(), Layout::Gray);
                assert_eq!(plain.row(0), gray.row(0));
                assert_eq!(alpha.layout(), Layout::GrayA);
                assert_eq!(alpha.row(0), graya.row(0));
            }
            FileFormat::Jpeg => {
                assert_eq!(plain.layout(), Layout::Gray);
                assert_eq!(alpha.layout(), Layout::Gray);
                assert_eq!(alpha.row(0), plain.row(0));
            }
            FileFormat::WebP | FileFormat::Bmp => {
                assert_eq!(plain.layout(), Layout::Rgb, "{format:?}");
                assert_eq!(plain.row(0), &[128, 128, 128], "{format:?}");
                assert_eq!(alpha.layout(), Layout::Rgba, "{format:?}");
                assert_eq!(alpha.row(0), &[128, 128, 128, 64], "{format:?}");
            }
        }
    }
}

#[test]
fn only_png_accepts_gray_u16() {
    let format = PixelFormat::new(SampleType::U16, Layout::Gray);
    let gray = Image::from_packed(1, 1, format, &0x1234u16.to_ne_bytes()).unwrap();
    let img = round_trip(&gray, FileFormat::Png);
    assert_eq!(img.layout(), Layout::Gray);
    assert_eq!(img.row_u16(0), &[0x1234]);

    for format in [FileFormat::Jpeg, FileFormat::WebP, FileFormat::Bmp] {
        let err = encode(&gray, format, &EncodeOptions::default()).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::UnsupportedFormat, "{format:?}");
    }
}
