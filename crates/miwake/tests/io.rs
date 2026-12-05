//! 読み込み: EXIF の向きを 1 回だけ画素に反映すること、グレーで読むこと、書いたものが読めること。
#![cfg(feature = "codec")]

use miwake::prelude::*;
use miwake::{EncodeOptions, ErrorKind, FileFormat, OpenOptions};

/// 3×2 の、画素ごとに値の違う RGB の画像。
fn source() -> Image {
    Image::from_fn_u8(3, 2, Layout::Rgb, |x, y, c| {
        (y * 30 + x * 10 + c as u32) as u8
    })
    .unwrap()
}

/// 画素 (x, y) の値。
fn pixel(img: &Image, x: u32, y: u32) -> Vec<u8> {
    let c = img.channels();
    img.row(y)[x as usize * c..(x as usize + 1) * c].to_vec()
}

/// Orientation だけを持つ EXIF (TIFF、ビッグエンディアン)。
fn exif(orientation: u16) -> Vec<u8> {
    let mut t = b"MM\0\x2a\0\0\0\x08".to_vec();
    t.extend(1u16.to_be_bytes()); // 項目の数
    t.extend(0x0112u16.to_be_bytes()); // Orientation
    t.extend(3u16.to_be_bytes()); // SHORT
    t.extend(1u32.to_be_bytes()); // 1 個
    t.extend(orientation.to_be_bytes());
    t.extend([0, 0]);
    t.extend(0u32.to_be_bytes()); // 次の IFD は無い
    t
}

/// PNG の IHDR の後ろに eXIf のチャンクを足す。
fn with_exif(png: &[u8], orientation: u16) -> Vec<u8> {
    let data = exif(orientation);
    let mut chunk = (data.len() as u32).to_be_bytes().to_vec();
    chunk.extend(b"eXIf");
    chunk.extend(&data);
    chunk.extend(crc32fast::hash(&chunk[4..]).to_be_bytes());
    // 署名 8 バイトと IHDR (長さ 4 + 種類 4 + 13 + CRC 4) の後ろ
    let at = 8 + 25;
    assert_eq!(&png[12..16], b"IHDR");
    let mut out = png[..at].to_vec();
    out.extend(chunk);
    out.extend(&png[at..]);
    out
}

/// 向き `o` を反映した画像の (x, y) が、元の画像のどの画素か (幅 w、高さ h の元の画像で)。
fn oriented_source(o: u16, x: u32, y: u32, w: u32, h: u32) -> (u32, u32) {
    match o {
        1 => (x, y),
        2 => (w - 1 - x, y),
        3 => (w - 1 - x, h - 1 - y),
        4 => (x, h - 1 - y),
        5 => (y, x),
        6 => (y, h - 1 - x),
        7 => (w - 1 - y, h - 1 - x),
        8 => (w - 1 - y, x),
        _ => unreachable!(),
    }
}

#[test]
fn exif_orientation_is_applied_once() {
    let src = source();
    let png = src.encode(FileFormat::Png).unwrap();
    let (w, h) = (src.width(), src.height());
    for o in 1..=8u16 {
        let bytes = with_exif(&png, o);
        assert_eq!(miwake::probe(&bytes).unwrap().orientation, o as u8);
        let img = miwake::decode(&bytes).unwrap();
        let (ow, oh) = if o >= 5 { (h, w) } else { (w, h) };
        assert_eq!((img.width(), img.height()), (ow, oh), "orientation {o}");
        for y in 0..oh {
            for x in 0..ow {
                let (sx, sy) = oriented_source(o, x, y, w, h);
                assert_eq!(
                    pixel(&img, x, y),
                    pixel(&src, sx, sy),
                    "orientation {o} at ({x}, {y})"
                );
            }
        }
        // 関数を直接呼んでも同じ
        let raw = miwake::decode_with(&bytes, &OpenOptions::default().with_orient(false)).unwrap();
        assert!(raw.same_pixels(&src), "orientation {o}");
        assert!(miwake::apply_orientation(&raw, o as u8).same_pixels(&img));
    }
}

#[test]
fn gray_reads_gray_and_keeps_alpha() {
    let rgba = Image::from_fn_u8(5, 4, Layout::Rgba, |x, y, c| {
        if c == 3 {
            200
        } else {
            (x * 40 + y * 20 + c as u32 * 7) as u8
        }
    })
    .unwrap();
    let png = with_exif(&rgba.encode(FileFormat::Png).unwrap(), 6);
    let gray = miwake::decode_with(&png, &OpenOptions::default().with_gray(true)).unwrap();
    assert_eq!(gray.layout(), Layout::GrayA);
    // グレー化と向きの両方を反映する
    let expected = rgba.gray().unwrap().rotate90(1);
    assert!(gray.same_pixels(&expected));

    let options = OpenOptions::default().with_gray(true).with_orient(false);
    let raw = miwake::decode_with(&png, &options).unwrap();
    assert!(raw.same_pixels(&rgba.gray().unwrap()));
}

#[test]
fn the_pixel_limit_is_checked_before_decoding() {
    let png = source().encode(FileFormat::Png).unwrap();
    let small = OpenOptions::default().with_limit_pixels(Some(5));
    let e = miwake::decode_with(&png, &small).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::LimitExceeded);
    let enough = OpenOptions::default().with_limit_pixels(Some(6));
    assert!(
        miwake::decode_with(&png, &enough)
            .unwrap()
            .same_pixels(&source())
    );
}

#[test]
fn saved_files_open_again() {
    let dir = std::env::temp_dir().join(format!("miwake-io-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let img = Image::from_fn_u8(9, 7, Layout::Rgba, |x, y, c| {
        (x * 25 + y * 9 + c as u32 * 3) as u8
    })
    .unwrap();
    for (name, format) in [
        ("a.png", FileFormat::Png),
        ("a.bmp", FileFormat::Bmp),
        ("a.webp", FileFormat::WebP),
    ] {
        let path = dir.join(name);
        img.save(&path).unwrap();
        assert_eq!(miwake::probe_file(&path).unwrap().format, format);
        let back = miwake::open(&path).unwrap();
        assert!(back.same_pixels(&img), "{name}");
        let gray = miwake::open_with(&path, &OpenOptions::default().with_gray(true)).unwrap();
        assert!(gray.same_pixels(&img.gray().unwrap()), "{name}");
    }
    // JPEG は非可逆なので、大きさと並びだけ
    let path = dir.join("a.jpg");
    let rgb = img.to(Layout::Rgb).unwrap();
    rgb.save_with(
        &path,
        None,
        &EncodeOptions {
            quality: Some(95),
            compression: None,
        },
    )
    .unwrap();
    let back = miwake::open(&path).unwrap();
    assert_eq!(
        (back.width(), back.height(), back.layout()),
        (9, 7, Layout::Rgb)
    );
    let missing = miwake::open(dir.join("missing.png")).unwrap_err();
    assert_eq!(missing.kind(), ErrorKind::Io);
    std::fs::remove_dir_all(&dir).unwrap();
}
