use super::*;
use miwake_core::{
    Rect,
    simd::{self, SimdLevel},
};

fn fixture(w: u32, h: u32, layout: Layout, padded: bool) -> Image {
    let inset = u32::from(padded);
    let format = PixelFormat::new(SampleType::U8, layout);
    let mut buf = ImageBuf::new(w + inset * 3, h + inset, format).unwrap();
    let mut random = 1u32;
    for v in buf.data_mut() {
        random = random.wrapping_mul(1664525).wrapping_add(1013904223);
        *v = (random >> 24) as u8;
    }
    buf.into_image()
        .crop(Rect::new(inset, inset, w, h))
        .unwrap()
}

fn check(img: &Image, quality: u8) {
    let expected = encode_rows(img, quality).unwrap();
    let mut levels = vec![SimdLevel::Scalar];
    if simd::available().contains(&SimdLevel::Avx2) {
        levels.push(SimdLevel::Avx2);
    }
    for level in levels {
        let actual = scan::encode(img, quality, level).unwrap().unwrap();
        let difference = expected.iter().zip(&actual).position(|(a, b)| a != b);
        assert!(
            actual == expected,
            "{img:?}, quality {quality}, {level:?}, first difference {difference:?}, lengths {} vs {}",
            actual.len(),
            expected.len()
        );
    }
}

#[test]
fn scan_matches_jpeg_encoder() {
    let icc = Arc::<[u8]>::from([0xff, 0xc0, 0xff, 0xda, 0xff, 0xd9, 0x42]);
    for (w, h) in [
        (1, 1),
        (1, 17),
        (19, 1),
        (7, 9),
        (8, 8),
        (9, 7),
        (15, 17),
        (16, 16),
        (17, 15),
        (17, 17),
        (63, 32),
        (65, 33),
    ] {
        for layout in Layout::ALL {
            for padded in [false, true] {
                let image = fixture(w, h, layout, padded);
                for profile in [None, Some(icc.clone())] {
                    let img = image.with_icc_profile(profile);
                    for quality in [1, 50, 85, 89, 90, 91, 99, 100] {
                        check(&img, quality);
                    }
                }
            }
        }
    }
}

#[test]
fn constant_and_high_contrast_blocks_match_jpeg_encoder() {
    let mut buf = ImageBuf::new(49, 17, PixelFormat::new(SampleType::U8, Layout::Gray)).unwrap();
    for (i, v) in buf.data_mut().iter_mut().enumerate() {
        let x = i % 49;
        *v = match x {
            0..8 => 0,
            8..16 => 255,
            16..24 => 128,
            24..32 => (x % 2) as u8 * 255,
            32..40 => ((i / 49) % 2) as u8 * 255,
            _ => (i % 2) as u8 * 255,
        };
    }
    let image = buf.into_image();
    for quality in 1..=100 {
        check(&image, quality);
    }
}

#[test]
fn premultiplied_images_keep_the_rows_path() {
    for layout in [Layout::GrayA, Layout::Rgba, Layout::Bgra] {
        let img = fixture(17, 15, layout, true).with_premultiplied(true);
        for quality in [89, 90] {
            let opts = EncodeOptions {
                quality: Some(quality),
                ..Default::default()
            };
            assert_eq!(
                encode(&img, &opts).unwrap(),
                encode_rows(&img, quality).unwrap()
            );
        }
    }
}
