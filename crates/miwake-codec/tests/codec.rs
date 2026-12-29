//! 読み書きの試験。

mod common;

use std::cell::Cell;
use std::path::Path;
use std::sync::{Arc, Once};

use common::{bmp_file, dib_header, ihdr, png_chunk, png_file, riff_chunk, riff_webp, zlib_stored};
use miwake_codec::{
    DecodeOptions, Decoded, EncodeOptions, FileFormat, decode, encode, probe, probe_file,
    read_file, write_file,
};
use miwake_core::{ErrorKind, Image, ImageBuf, Layout, PixelFormat, Rect, SampleType};

// ---- 画像と比較の道具 ----

fn dec(bytes: &[u8]) -> Decoded {
    decode(bytes, &DecodeOptions::default()).expect("decode")
}

fn enc(img: &Image, format: FileFormat) -> Vec<u8> {
    encode(img, format, &EncodeOptions::default()).expect("encode")
}

fn quality(q: u8) -> EncodeOptions {
    EncodeOptions {
        quality: Some(q),
        ..Default::default()
    }
}

/// 細かい模様の u8 画像。
fn pattern(w: u32, h: u32, layout: Layout) -> Image {
    Image::from_fn_u8(w, h, layout, |x, y, c| {
        (x * 37 + y * 101 + c as u32 * 59 + (x ^ y) * 13) as u8
    })
    .unwrap()
}

/// なめらかな u8 画像 (JPEG 用)。
fn smooth(w: u32, h: u32, layout: Layout) -> Image {
    Image::from_fn_u8(w, h, layout, |x, y, c| {
        let fx = x as f64 / (w - 1) as f64;
        let fy = y as f64 / (h - 1) as f64;
        let v = match c {
            0 => 40.0 + 170.0 * fx,
            1 => 30.0 + 180.0 * fy,
            2 => 60.0 + 60.0 * (fx + fy),
            _ => 255.0 * fx,
        };
        v.round() as u8
    })
    .unwrap()
}

/// u16 の模様。
fn pattern_u16(w: u32, h: u32, layout: Layout) -> Image {
    let mut buf = ImageBuf::new(w, h, PixelFormat::new(SampleType::U16, layout)).unwrap();
    let c = layout.channels() as u32;
    for y in 0..h {
        for (i, v) in buf.row_u16_mut(y).iter_mut().enumerate() {
            let (x, ch) = (i as u32 / c, i as u32 % c);
            *v = (x * 4099 + y * 7919 + ch * 30011 + 1) as u16;
        }
    }
    buf.into_image()
}

/// 画素ごとのサンプル (u8 も u16 も u32 にする)。
fn pixels(img: &Image) -> Vec<Vec<u32>> {
    let c = img.channels();
    let mut out = Vec::new();
    for y in 0..img.height() {
        let row: Vec<u32> = match img.sample_type() {
            SampleType::U8 => img.row(y).iter().map(|&v| v as u32).collect(),
            SampleType::U16 => img.row_u16(y).iter().map(|&v| v as u32).collect(),
            SampleType::F32 => panic!("f32 is not compared"),
        };
        out.extend(row.chunks_exact(c).map(|p| p.to_vec()));
    }
    out
}

/// 画素を `target` の並びに直す。アルファの無い入力は不透明とする。
fn reorder(img: &Image, target: Layout) -> Vec<Vec<u32>> {
    let src = img.layout();
    let max = img.sample_type().max_value() as u32;
    pixels(img)
        .into_iter()
        .map(|px| {
            let [r, g, b] = match src.rgb_indices() {
                Some([ri, gi, bi]) => [px[ri], px[gi], px[bi]],
                None => [px[0]; 3],
            };
            let a = src.alpha_index().map_or(max, |i| px[i]);
            match target {
                Layout::Gray => vec![r],
                Layout::GrayA => vec![r, a],
                Layout::Rgb => vec![r, g, b],
                Layout::Rgba => vec![r, g, b, a],
                Layout::Bgr => vec![b, g, r],
                Layout::Bgra => vec![b, g, r, a],
            }
        })
        .collect()
}

/// 書いて読み直したときの並び。
fn decoded_layout(format: FileFormat, src: Layout) -> Layout {
    match format {
        FileFormat::Png => match src {
            Layout::Bgr => Layout::Rgb,
            Layout::Bgra => Layout::Rgba,
            other => other,
        },
        FileFormat::Jpeg if src.is_gray() => Layout::Gray,
        FileFormat::Jpeg => Layout::Rgb,
        FileFormat::WebP | FileFormat::Bmp if src.has_alpha() => Layout::Rgba,
        FileFormat::WebP | FileFormat::Bmp => Layout::Rgb,
    }
}

fn psnr(a: &[Vec<u32>], b: &[Vec<u32>]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut sum, mut n) = (0.0f64, 0usize);
    for (pa, pb) in a.iter().zip(b) {
        assert_eq!(pa.len(), pb.len());
        for (&x, &y) in pa.iter().zip(pb) {
            let d = x as f64 - y as f64;
            sum += d * d;
            n += 1;
        }
    }
    let mse = sum / n as f64;
    if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0 * 255.0 / mse).log10()
    }
}

/// decode の失敗の種類と文。
fn decode_err(bytes: &[u8]) -> (ErrorKind, String) {
    let err = decode(bytes, &DecodeOptions::default()).expect_err("decode should fail");
    (err.kind(), err.to_string())
}

/// probe の失敗の種類と文。
fn probe_err(bytes: &[u8]) -> (ErrorKind, String) {
    let err = probe(bytes).expect_err("probe should fail");
    (err.kind(), err.to_string())
}

/// 期待する失敗の種類と文。
fn failure(kind: ErrorKind, message: &str) -> (ErrorKind, String) {
    (kind, message.to_string())
}

/// 読み込んだ画像の並びと、行を詰めた画素。probe の並びが同じであることも確かめる。
fn decoded(bytes: &[u8]) -> (Layout, Vec<u8>) {
    let img = dec(bytes).image;
    assert_eq!(probe(bytes).unwrap().layout, img.layout());
    (img.layout(), img.to_packed_vec())
}

// ---- パニックの検出 ----

thread_local! {
    static PANICS: Cell<usize> = const { Cell::new(0) };
}

/// パニックをこのスレッドで数えるフックを入れる (catch_unwind で捕まえたものも数える)。
fn count_panics() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            PANICS.with(|p| p.set(p.get() + 1));
            previous(info);
        }));
    });
}

/// decode と probe が、中でパニックせずに返ることを確かめる。decode の結果を返す。
fn no_panic(bytes: &[u8]) -> miwake_core::Result<Decoded> {
    count_panics();
    let before = PANICS.with(|p| p.get());
    // 壊れたヘッダが大きな画像を名乗っても試験が重くならないよう、上限を下げる
    let opts = DecodeOptions {
        limit_pixels: Some(1 << 22),
        ..Default::default()
    };
    let result = decode(bytes, &opts);
    let _ = probe(bytes);
    let after = PANICS.with(|p| p.get());
    assert_eq!(after, before, "a decoder panicked on {} bytes", bytes.len());
    result
}

// ---- 手作りのファイル (共用の組立は common) ----

/// png クレートで書いた PNG。
fn png_with(
    w: u32,
    h: u32,
    color: png::ColorType,
    depth: png::BitDepth,
    palette: Option<Vec<u8>>,
    trns: Option<Vec<u8>>,
    data: &[u8],
) -> Vec<u8> {
    let mut out = Vec::new();
    let mut e = png::Encoder::new(&mut out, w, h);
    e.set_color(color);
    e.set_depth(depth);
    if let Some(p) = palette {
        e.set_palette(p);
    }
    if let Some(t) = trns {
        e.set_trns(t);
    }
    let mut writer = e.write_header().unwrap();
    writer.write_image_data(data).unwrap();
    writer.finish().unwrap();
    out
}

/// Adam7 でインターレースした 8 ビット RGB の PNG を手で作る (png クレートは書けない)。
fn interlaced_png(img: &Image) -> Vec<u8> {
    assert_eq!(img.layout(), Layout::Rgb);
    let (w, h) = (img.width(), img.height());
    let passes = [
        (0, 0, 8, 8),
        (4, 0, 8, 8),
        (0, 4, 4, 8),
        (2, 0, 4, 4),
        (0, 2, 2, 4),
        (1, 0, 2, 2),
        (0, 1, 1, 2),
    ];
    let mut raw = Vec::new();
    for (x0, y0, dx, dy) in passes {
        if x0 >= w || y0 >= h {
            continue;
        }
        for y in (y0..h).step_by(dy) {
            raw.push(0);
            for x in (x0..w).step_by(dx) {
                let i = x as usize * 3;
                raw.extend_from_slice(&img.row(y)[i..i + 3]);
            }
        }
    }
    png_file(&[
        ihdr(w, h, 8, 2, 1),
        png_chunk(b"IDAT", &zlib_stored(&raw)),
        png_chunk(b"IEND", &[]),
    ])
}

/// Orientation だけを持つ TIFF (リトルエンディアン)。
fn tiff_orientation(value: u16) -> Vec<u8> {
    let mut t = b"II*\0".to_vec();
    t.extend_from_slice(&8u32.to_le_bytes());
    t.extend_from_slice(&1u16.to_le_bytes());
    t.extend_from_slice(&0x0112u16.to_le_bytes());
    t.extend_from_slice(&3u16.to_le_bytes());
    t.extend_from_slice(&1u32.to_le_bytes());
    t.extend_from_slice(&value.to_le_bytes());
    t.extend_from_slice(&[0, 0]);
    t.extend_from_slice(&0u32.to_le_bytes());
    t
}

/// SOI の直後に APP1 (EXIF) を差し込む。
fn with_jpeg_exif(jpeg: &[u8], tiff: &[u8]) -> Vec<u8> {
    let mut segment = b"Exif\0\0".to_vec();
    segment.extend_from_slice(tiff);
    let mut out = jpeg[..2].to_vec();
    out.extend_from_slice(&[0xFF, 0xE1]);
    out.extend_from_slice(&((segment.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(&segment);
    out.extend_from_slice(&jpeg[2..]);
    out
}

/// JPEG のセグメント (マーカー、中身の長さ + 2、中身)。
fn jpeg_segment(marker: u8, body: &[u8]) -> Vec<u8> {
    let mut out = vec![0xFF, marker];
    out.extend_from_slice(&((body.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(body);
    out
}

/// `bytes` の `at` の位置に `insert` を差し込む。
fn splice(bytes: &[u8], at: usize, insert: &[u8]) -> Vec<u8> {
    [&bytes[..at], insert, &bytes[at..]].concat()
}

/// 整った JPEG (エンコーダの出力) のマーカーと、その FF の位置を先頭から並べる。
/// SOS の後ろの符号化されたデータ (FF00 と RSTn を含む) は飛ばす。
fn jpeg_markers(bytes: &[u8]) -> Vec<(u8, usize)> {
    let mut out = vec![(0xD8, 0)];
    let mut pos = 2;
    loop {
        assert_eq!(bytes[pos], 0xFF, "no marker at {pos}");
        let marker = bytes[pos + 1];
        out.push((marker, pos));
        if marker == 0xD9 {
            return out;
        }
        pos += 2 + u16::from_be_bytes([bytes[pos + 2], bytes[pos + 3]]) as usize;
        if marker == 0xDA {
            while bytes[pos] != 0xFF || matches!(bytes[pos + 1], 0x00 | 0xD0..=0xD7) {
                pos += 1;
            }
        }
    }
}

/// 最初のマーカー `marker` の FF の位置。
fn jpeg_marker(bytes: &[u8], marker: u8) -> usize {
    let found = jpeg_markers(bytes).into_iter().find(|&(m, _)| m == marker);
    found.unwrap_or_else(|| panic!("no marker {marker:02X}")).1
}

/// jpeg-encoder の設定を `configure` で変えて書いた、品質 90 の RGB の JPEG。
fn jpeg_with(
    img: &Image,
    configure: impl FnOnce(&mut jpeg_encoder::Encoder<&mut Vec<u8>>),
) -> Vec<u8> {
    assert_eq!(img.layout(), Layout::Rgb);
    let mut out = Vec::new();
    let mut e = jpeg_encoder::Encoder::new(&mut out, 90);
    configure(&mut e);
    e.encode(
        &img.to_packed_vec(),
        img.width() as u16,
        img.height() as u16,
        jpeg_encoder::ColorType::Rgb,
    )
    .unwrap();
    out
}

fn u24(v: u32) -> [u8; 3] {
    let b = v.to_le_bytes();
    [b[0], b[1], b[2]]
}

/// WebP のファイルから、最上位のチャンクの中身を取り出す。
fn webp_chunk(file: &[u8], id: &[u8; 4]) -> Vec<u8> {
    let mut pos = 12;
    while pos + 8 <= file.len() {
        let len = u32::from_le_bytes(file[pos + 4..pos + 8].try_into().unwrap()) as usize;
        if &file[pos..pos + 4] == id {
            return file[pos + 8..pos + 8 + len].to_vec();
        }
        pos += 8 + len + (len & 1);
    }
    panic!("chunk not found");
}

/// 可逆のフレームを並べたアニメーションの WebP (重ねずに置き換える)。
/// 最初のフレームがアルファを持てば、VP8X にアルファの印を付ける。
fn animated_webp(frames: &[Image]) -> Vec<u8> {
    let (w, h) = (frames[0].width(), frames[0].height());
    let flags = if frames[0].layout().has_alpha() {
        0x12
    } else {
        0x02
    };
    let mut vp8x = vec![flags, 0, 0, 0];
    vp8x.extend_from_slice(&u24(w - 1));
    vp8x.extend_from_slice(&u24(h - 1));
    let mut body = riff_chunk(b"VP8X", &vp8x);
    body.extend(riff_chunk(b"ANIM", &[0, 0, 0, 0, 0, 0]));
    for f in frames {
        let vp8l = webp_chunk(&enc(f, FileFormat::WebP), b"VP8L");
        let mut anmf = Vec::new();
        anmf.extend_from_slice(&u24(0));
        anmf.extend_from_slice(&u24(0));
        anmf.extend_from_slice(&u24(w - 1));
        anmf.extend_from_slice(&u24(h - 1));
        anmf.extend_from_slice(&u24(100));
        anmf.push(0b10);
        anmf.extend(riff_chunk(b"VP8L", &vp8l));
        body.extend(riff_chunk(b"ANMF", &anmf));
    }
    riff_webp(&body)
}

/// image-webp で書いた WebP。`lossy` なら非可逆 (アルファは ALPH に可逆で入る)。
fn webp_with(img: &Image, lossy: bool, exif: Option<Vec<u8>>) -> Vec<u8> {
    let color = match img.layout() {
        Layout::Rgb => image_webp::ColorType::Rgb8,
        Layout::Rgba => image_webp::ColorType::Rgba8,
        other => panic!("{other:?}"),
    };
    let mut out = Vec::new();
    let mut e = image_webp::WebPEncoder::new(&mut out);
    if lossy {
        let mut params = image_webp::EncoderParams::default();
        params.use_lossy = true;
        params.lossy_quality = 90;
        e.set_params(params);
    }
    if let Some(x) = exif {
        e.set_exif_metadata(x);
    }
    e.encode(&img.to_packed_vec(), img.width(), img.height(), color)
        .unwrap();
    out
}

/// BITMAPINFOHEADER の BMP。`extra` はヘッダの直後 (マスク)、パレットは BGRX。
/// 画素の大きさの欄 (biSizeImage) は `data` の長さ、色の数の欄はパレットの色の数にする。
fn bmp_info(
    width: i32,
    height: i32,
    bits: u16,
    compression: u32,
    extra: &[u8],
    palette: &[[u8; 4]],
    data: &[u8],
) -> Vec<u8> {
    let mut dib = dib_header(40, width, height, bits, compression);
    put_u32_le(&mut dib, 20, data.len() as u32);
    put_u32_le(&mut dib, 32, palette.len() as u32);
    bmp_file(&dib, &[extra, palette.as_flattened()].concat(), data)
}

/// `bytes` の `at` にリトルエンディアンの `value` を書く。
fn put_u32_le(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

/// リトルエンディアンの u32 の並び (マスクや 32 ビットの画素)。
fn u32s_le(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// リトルエンディアンの u16 の並び (16 ビットの画素)。
fn u16s_le(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn rgb_image(w: u32, h: u32, px: &[[u8; 3]]) -> Vec<Vec<u32>> {
    assert_eq!(px.len(), (w * h) as usize);
    px.iter()
        .map(|p| p.iter().map(|&v| v as u32).collect())
        .collect()
}

// ---- 形式の名前と判定 ----

#[test]
fn names_extensions_and_paths() {
    for f in FileFormat::ALL {
        assert_eq!(FileFormat::parse(f.name()).unwrap(), f);
        assert_eq!(FileFormat::from_extension(f.name()), Some(f));
    }
    assert_eq!(FileFormat::Png.mime_type(), "image/png");
    assert_eq!(FileFormat::Jpeg.mime_type(), "image/jpeg");
    assert_eq!(FileFormat::WebP.mime_type(), "image/webp");
    assert_eq!(FileFormat::Bmp.mime_type(), "image/bmp");
    for (name, f) in [
        ("PNG", FileFormat::Png),
        ("jpg", FileFormat::Jpeg),
        ("JPEG", FileFormat::Jpeg),
        ("jpe", FileFormat::Jpeg),
        ("jfif", FileFormat::Jpeg),
        ("WebP", FileFormat::WebP),
        ("bmp", FileFormat::Bmp),
        ("DIB", FileFormat::Bmp),
    ] {
        assert_eq!(FileFormat::parse(name).unwrap(), f, "{name}");
    }
    for bad in ["gif", "", "png ", ".png"] {
        assert_eq!(
            FileFormat::parse(bad).unwrap_err().kind(),
            ErrorKind::UnsupportedFormat
        );
    }
    assert_eq!(FileFormat::from_extension(".JPG"), Some(FileFormat::Jpeg));
    assert_eq!(FileFormat::from_extension("Jpeg"), Some(FileFormat::Jpeg));
    assert_eq!(FileFormat::from_extension(".webp"), Some(FileFormat::WebP));
    assert_eq!(FileFormat::from_extension("dib"), Some(FileFormat::Bmp));
    assert_eq!(FileFormat::from_extension(""), None);
    assert_eq!(FileFormat::from_extension("tiff"), None);
    assert_eq!(
        FileFormat::from_path(Path::new("dir/photo.Jpg")),
        Some(FileFormat::Jpeg)
    );
    assert_eq!(
        FileFormat::from_path(Path::new("a.tar.bmp")),
        Some(FileFormat::Bmp)
    );
    assert_eq!(FileFormat::from_path(Path::new("noext")), None);
    assert_eq!(FileFormat::from_path(Path::new("x.gif")), None);
}

#[test]
fn detect_magic_numbers() {
    for f in FileFormat::ALL {
        let bytes = enc(&pattern(3, 2, Layout::Rgb), f);
        assert_eq!(FileFormat::detect(&bytes), Some(f), "{f:?}");
    }
    let mut bmp_zero = b"BM".to_vec();
    bmp_zero.extend_from_slice(&[0; 16]);
    for unrelated in [
        &b""[..],
        b"GIF89a\x01\x00\x01\x00",
        b"\x89PNG\r\n",
        b"RIFF\x10\x00\x00\x00WAVEfmt ",
        b"BM",
        &bmp_zero,
        &[0xFF, 0xD8],
        b"II*\x00\x08\x00\x00\x00",
        b"<svg></svg>",
    ] {
        assert_eq!(FileFormat::detect(unrelated), None, "{unrelated:?}");
        assert_eq!(
            decode(unrelated, &DecodeOptions::default())
                .unwrap_err()
                .kind(),
            ErrorKind::UnsupportedFormat
        );
        assert_eq!(
            probe(unrelated).unwrap_err().kind(),
            ErrorKind::UnsupportedFormat
        );
    }
}

// ---- 往復 ----

#[test]
fn png_round_trip_all_layouts_and_depths() {
    for layout in Layout::ALL {
        let want = decoded_layout(FileFormat::Png, layout);
        let img = pattern(13, 7, layout);
        let d = dec(&enc(&img, FileFormat::Png));
        assert_eq!(d.format, FileFormat::Png);
        assert_eq!(d.orientation, 1);
        assert_eq!(d.image.layout(), want, "{layout:?}");
        assert_eq!(d.image.sample_type(), SampleType::U8);
        assert_eq!(pixels(&d.image), reorder(&img, want), "{layout:?}");

        let img16 = pattern_u16(13, 7, layout);
        let d16 = dec(&enc(&img16, FileFormat::Png));
        assert_eq!(d16.image.layout(), want, "{layout:?}");
        assert_eq!(d16.image.sample_type(), SampleType::U16);
        assert_eq!(pixels(&d16.image), reorder(&img16, want), "{layout:?} u16");
    }
}

#[test]
fn png_compression_preserves_strided_views() {
    for layout in [Layout::Gray, Layout::GrayA, Layout::Rgb, Layout::Rgba] {
        for image in [pattern(37, 19, layout), pattern_u16(37, 19, layout)] {
            let view = image.crop(Rect::new(3, 2, 29, 15)).unwrap();
            let expected = pixels(&view);
            for level in 0..=9 {
                let opts = EncodeOptions {
                    compression: Some(level),
                    ..Default::default()
                };
                let bytes = encode(&view, FileFormat::Png, &opts).unwrap();
                let decoded = dec(&bytes).image;
                assert_eq!(decoded.layout(), layout);
                assert_eq!(decoded.sample_type(), view.sample_type());
                assert_eq!(pixels(&decoded), expected, "{layout:?} level {level}");
            }
        }
    }
}

#[test]
fn fast_png_levels_keep_the_same_bytes_including_the_icc_profile() {
    let mut buf = ImageBuf::new(113, 73, PixelFormat::new(SampleType::U16, Layout::Gray)).unwrap();
    for y in 0..73 {
        for (i, v) in buf.row_u16_mut(y).iter_mut().enumerate() {
            *v = (i * 923 + y as usize * 317) as u16;
        }
    }
    let profile: Vec<u8> = (0..3000).map(|i| (i * 7 % 251) as u8).collect();
    let view = buf
        .into_image()
        .crop(Rect::new(5, 3, 103, 67))
        .unwrap()
        .with_icc_profile(Some(profile.into()));
    // 圧縮の実装を切り替える前の PNG 全体の CRC。iCCP だけの差も検出する。
    for (level, crc) in [(0, 0x7c83_d2f2), (1, 0x63d2_f094), (2, 0xb72b_6bee)] {
        let opts = EncodeOptions {
            compression: Some(level),
            ..Default::default()
        };
        let bytes = encode(&view, FileFormat::Png, &opts).unwrap();
        assert_eq!(common::crc32(&bytes), crc, "level {level}");
        assert_eq!(dec(&bytes).image.icc_profile(), view.icc_profile());
    }
}

#[test]
fn png_compression_levels() {
    let img = pattern(31, 17, Layout::Rgba);
    let mut sizes = Vec::new();
    for level in 0..=9 {
        let opts = EncodeOptions {
            compression: Some(level),
            ..Default::default()
        };
        let bytes = encode(&img, FileFormat::Png, &opts).unwrap();
        assert_eq!(pixels(&dec(&bytes).image), pixels(&img), "level {level}");
        sizes.push(bytes.len());
    }
    // 0 は圧縮しない
    assert!(sizes[0] > sizes[9], "{sizes:?}");
    for bad in [10, 255] {
        let opts = EncodeOptions {
            compression: Some(bad),
            ..Default::default()
        };
        assert_eq!(
            encode(&img, FileFormat::Png, &opts).unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );
    }
}

#[test]
fn jpeg_round_trip_is_close() {
    for layout in Layout::ALL {
        let want = decoded_layout(FileFormat::Jpeg, layout);
        let img = smooth(48, 40, layout);
        let d = dec(&encode(&img, FileFormat::Jpeg, &quality(95)).unwrap());
        assert_eq!(d.format, FileFormat::Jpeg);
        assert_eq!(d.image.layout(), want, "{layout:?}");
        let p = psnr(&pixels(&d.image), &reorder(&img, want));
        assert!(p > 40.0, "{layout:?}: PSNR {p:.1} dB");
    }
}

/// 品質 90 未満では色差を縦横半分に間引く (4:2:0)。間引く画素の平均を残すので、1 px ごとに色の変わる縞も
/// 1 px の線も、位置によらず元の色を平均した色に近くなる。
#[test]
fn jpeg_chroma_subsampling_averages_the_color() {
    let read_back = |img: &Image| dec(&encode(img, FileFormat::Jpeg, &quality(89)).unwrap()).image;
    for shift in 0..2u32 {
        // 赤と青の縦の縞
        let stripes = Image::from_fn_u8(64, 64, Layout::Rgb, |x, _, c| {
            let on = if (x + shift).is_multiple_of(2) { 0 } else { 2 };
            if c == on { 255 } else { 0 }
        })
        .unwrap();
        let px = pixels(&read_back(&stripes));
        let mean = [0, 1, 2].map(|c| px.iter().map(|p| p[c] as f64).sum::<f64>() / px.len() as f64);
        assert!(
            (mean[0] - 127.5).abs() < 8.0 && mean[1] < 24.0 && (mean[2] - 127.5).abs() < 8.0,
            "stripes shifted by {shift}: {mean:?}"
        );
        // 白地に赤い横線
        let at = 30 + shift;
        let line = Image::from_fn_u8(64, 64, Layout::Rgb, |_, y, c| {
            if y == at { [220, 0, 0][c] } else { 255 }
        })
        .unwrap();
        let out = read_back(&line);
        let px = &out.row(at)[32 * 3..][..3];
        assert!(
            px[0] > px[1].saturating_add(50) && px[0] > px[2].saturating_add(50),
            "line at {at}: {px:?}"
        );
    }
}

#[test]
fn jpeg_quality_option() {
    let img = smooth(32, 32, Layout::Rgb);
    let low = encode(&img, FileFormat::Jpeg, &quality(10)).unwrap();
    let high = encode(&img, FileFormat::Jpeg, &quality(100)).unwrap();
    let default = enc(&img, FileFormat::Jpeg);
    assert!(low.len() < default.len() && default.len() < high.len());
    assert_eq!(
        default,
        encode(&img, FileFormat::Jpeg, &quality(90)).unwrap()
    );
    for bad in [0, 101, 255] {
        assert_eq!(
            encode(&img, FileFormat::Jpeg, &quality(bad))
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
    }
    // ほかの形式では使わない設定は無視する
    encode(&img, FileFormat::Png, &quality(0)).unwrap();
    let opts = EncodeOptions {
        compression: Some(99),
        ..Default::default()
    };
    encode(&img, FileFormat::Jpeg, &opts).unwrap();
}

#[test]
fn webp_round_trip_is_lossless() {
    for layout in Layout::ALL {
        let want = decoded_layout(FileFormat::WebP, layout);
        let img = pattern(13, 7, layout);
        let d = dec(&enc(&img, FileFormat::WebP));
        assert_eq!(d.format, FileFormat::WebP);
        assert_eq!(d.image.layout(), want, "{layout:?}");
        assert_eq!(pixels(&d.image), reorder(&img, want), "{layout:?}");
    }
}

#[test]
fn bmp_round_trip_all_layouts() {
    for layout in Layout::ALL {
        let want = decoded_layout(FileFormat::Bmp, layout);
        for (w, h) in [(13, 7), (1, 1), (4, 3)] {
            let img = pattern(w, h, layout);
            let bytes = enc(&img, FileFormat::Bmp);
            let d = dec(&bytes);
            assert_eq!(d.format, FileFormat::Bmp);
            assert_eq!(d.image.layout(), want, "{layout:?}");
            assert_eq!(pixels(&d.image), reorder(&img, want), "{layout:?} {w}x{h}");
        }
    }
    // 書き方: Gray は 8 ビットのパレット、Rgb は 24 ビット、アルファは V4 の BI_BITFIELDS
    let header = |bytes: &[u8]| {
        (
            u32::from_le_bytes(bytes[14..18].try_into().unwrap()),
            u16::from_le_bytes(bytes[28..30].try_into().unwrap()),
            u32::from_le_bytes(bytes[30..34].try_into().unwrap()),
        )
    };
    assert_eq!(
        header(&enc(&pattern(5, 3, Layout::Gray), FileFormat::Bmp)),
        (40, 8, 0)
    );
    assert_eq!(
        header(&enc(&pattern(5, 3, Layout::Bgr), FileFormat::Bmp)),
        (40, 24, 0)
    );
    assert_eq!(
        header(&enc(&pattern(5, 3, Layout::Rgba), FileFormat::Bmp)),
        (108, 32, 3)
    );
    assert_eq!(
        header(&enc(&pattern(5, 3, Layout::GrayA), FileFormat::Bmp)),
        (108, 32, 3)
    );
}

#[test]
fn unsupported_sample_types() {
    let u16img = pattern_u16(4, 4, Layout::Rgb);
    for f in [FileFormat::Jpeg, FileFormat::WebP, FileFormat::Bmp] {
        assert_eq!(
            encode(&u16img, f, &EncodeOptions::default())
                .unwrap_err()
                .kind(),
            ErrorKind::UnsupportedFormat,
            "{f:?}"
        );
    }
    let f32img = ImageBuf::new(4, 4, PixelFormat::new(SampleType::F32, Layout::Rgb))
        .unwrap()
        .into_image();
    for f in FileFormat::ALL {
        assert_eq!(
            encode(&f32img, f, &EncodeOptions::default())
                .unwrap_err()
                .kind(),
            ErrorKind::UnsupportedFormat,
            "{f:?}"
        );
    }
}

#[test]
fn strided_views_are_written_row_by_row() {
    for layout in [Layout::Gray, Layout::Rgb, Layout::Bgra, Layout::GrayA] {
        let big = pattern(20, 15, layout);
        let view = big.crop(Rect::new(3, 2, 11, 9)).unwrap();
        assert!(!view.is_packed());
        let packed = view.copy();
        for f in FileFormat::ALL {
            // 書き出しは決定的なので、詰めた複製と同じバイト列になる
            assert_eq!(enc(&view, f), enc(&packed, f), "{f:?} {layout:?}");
        }
        for f in [FileFormat::Png, FileFormat::WebP, FileFormat::Bmp] {
            let want = decoded_layout(f, layout);
            assert_eq!(
                pixels(&dec(&enc(&view, f)).image),
                reorder(&view, want),
                "{f:?} {layout:?}"
            );
        }
    }
    let big = pattern_u16(20, 15, Layout::Rgba);
    let view = big.crop(Rect::new(5, 1, 7, 13)).unwrap();
    assert_eq!(
        pixels(&dec(&enc(&view, FileFormat::Png)).image),
        pixels(&view)
    );
}

#[test]
fn icc_profiles_round_trip() {
    let icc: Arc<[u8]> = (0..3000u32)
        .map(|i| (i * 7 % 251) as u8)
        .collect::<Vec<_>>()
        .into();
    for f in FileFormat::ALL {
        for layout in [Layout::Rgb, Layout::Rgba, Layout::Gray] {
            let img = pattern(9, 5, layout).with_icc_profile(Some(icc.clone()));
            let bytes = enc(&img, f);
            assert!(probe(&bytes).unwrap().has_icc, "{f:?} {layout:?}");
            let d = dec(&bytes);
            assert_eq!(d.image.icc_profile(), Some(&icc[..]), "{f:?} {layout:?}");
            if f != FileFormat::Jpeg {
                let want = decoded_layout(f, layout);
                assert_eq!(pixels(&d.image), reorder(&img, want), "{f:?} {layout:?}");
            }
        }
        let plain = enc(&pattern(9, 5, Layout::Rgb), f);
        assert!(!probe(&plain).unwrap().has_icc, "{f:?}");
        assert!(dec(&plain).image.icc_profile().is_none(), "{f:?}");
    }
    // BMP は ICC があるときだけ V5 ヘッダ
    let bmp = enc(
        &pattern(4, 4, Layout::Rgb).with_icc_profile(Some(icc.clone())),
        FileFormat::Bmp,
    );
    assert_eq!(u32::from_le_bytes(bmp[14..18].try_into().unwrap()), 124);
    // JPEG を輝度だけで読むと、色の ICC プロファイルは画素を表さないので捨てる
    let jpeg = enc(
        &smooth(8, 8, Layout::Rgb).with_icc_profile(Some(icc.clone())),
        FileFormat::Jpeg,
    );
    let gray = DecodeOptions {
        gray: true,
        ..Default::default()
    };
    assert!(decode(&jpeg, &gray).unwrap().image.icc_profile().is_none());
}

#[test]
fn premultiplied_alpha_is_undone_on_write() {
    let alphas = [255u8, 128, 64, 0];
    let straight = Image::from_fn_u8(8, 4, Layout::Rgba, |x, y, c| {
        if c == 3 {
            alphas[(x % 4) as usize]
        } else {
            (40 + x * 20 + y * 10 + c as u32 * 5) as u8
        }
    })
    .unwrap();
    let pre = Image::from_fn_u8(8, 4, Layout::Rgba, |x, y, c| {
        let px = &straight.row(y)[x as usize * 4..x as usize * 4 + 4];
        if c == 3 {
            px[3]
        } else {
            ((px[c] as u32 * px[3] as u32 + 127) / 255) as u8
        }
    })
    .unwrap()
    .with_premultiplied(true);
    for f in [FileFormat::Png, FileFormat::WebP, FileFormat::Bmp] {
        let d = dec(&enc(&pre, f)).image;
        assert_eq!(d.layout(), Layout::Rgba);
        assert!(!d.format().premultiplied);
        for (got, want) in pixels(&d).iter().zip(pixels(&straight)) {
            let a = want[3];
            assert_eq!(got[3], a, "{f:?}");
            for c in 0..3 {
                // 乗算で丸めた分だけずれる。アルファが 0 なら色は 0
                match 255u32.checked_div(a) {
                    None => assert_eq!(got[c], 0, "{f:?}"),
                    Some(step) => assert!(
                        got[c].abs_diff(want[c]) <= step + 1,
                        "{f:?} {got:?} {want:?}"
                    ),
                }
            }
        }
    }
    // JPEG はアルファを捨てる (戻してから)
    let d = dec(&enc(&pre, FileFormat::Jpeg)).image;
    assert_eq!(d.layout(), Layout::Rgb);
}

// ---- probe ----

#[test]
fn probe_reports_header() {
    for f in FileFormat::ALL {
        for layout in Layout::ALL {
            let bytes = enc(&pattern(17, 6, layout), f);
            let info = probe(&bytes).unwrap();
            let d = dec(&bytes);
            assert_eq!((info.width, info.height), (17, 6));
            assert_eq!(info.format, f);
            assert_eq!(info.layout, decoded_layout(f, layout), "{f:?} {layout:?}");
            assert_eq!(info.layout, d.image.layout());
            assert_eq!(info.sample, SampleType::U8);
            assert_eq!(info.orientation, 1);
            assert!(!info.has_icc);
        }
    }
    let info = probe(&enc(&pattern_u16(5, 4, Layout::GrayA), FileFormat::Png)).unwrap();
    assert_eq!((info.sample, info.layout), (SampleType::U16, Layout::GrayA));
}

// ---- PNG の細部 ----

#[test]
fn png_16bit_gray() {
    let values: [u16; 6] = [0, 1, 256, 65535, 0x1234, 0xABCD];
    let data: Vec<u8> = values.iter().flat_map(|v| v.to_be_bytes()).collect();
    let bytes = png_with(
        3,
        2,
        png::ColorType::Grayscale,
        png::BitDepth::Sixteen,
        None,
        None,
        &data,
    );
    let img = dec(&bytes).image;
    assert_eq!(
        (img.sample_type(), img.layout()),
        (SampleType::U16, Layout::Gray)
    );
    assert_eq!(img.row_u16(0), &values[..3]);
    assert_eq!(img.row_u16(1), &values[3..]);
}

#[test]
fn png_palette_is_expanded() {
    let palette = vec![255, 0, 0, 0, 255, 0, 0, 0, 255];
    let indices = [0u8, 1, 2, 1, 2, 0, 1, 0];
    let colors = [[255u8, 0, 0], [0, 255, 0], [0, 0, 255]];
    let bytes = png_with(
        4,
        2,
        png::ColorType::Indexed,
        png::BitDepth::Eight,
        Some(palette.clone()),
        None,
        &indices,
    );
    let img = dec(&bytes).image;
    assert_eq!(img.layout(), Layout::Rgb);
    let want: Vec<[u8; 3]> = indices.iter().map(|&i| colors[i as usize]).collect();
    assert_eq!(pixels(&img), rgb_image(4, 2, &want));
    assert_eq!(probe(&bytes).unwrap().layout, Layout::Rgb);

    // tRNS があれば Rgba。足りない番号は不透明
    let bytes = png_with(
        4,
        2,
        png::ColorType::Indexed,
        png::BitDepth::Eight,
        Some(palette),
        Some(vec![255, 128]),
        &indices,
    );
    let img = dec(&bytes).image;
    assert_eq!(img.layout(), Layout::Rgba);
    assert_eq!(probe(&bytes).unwrap().layout, Layout::Rgba);
    let alpha = [255u32, 128, 255];
    for (px, &i) in pixels(&img).iter().zip(&indices) {
        assert_eq!(&px[..3], &colors[i as usize].map(|v| v as u32)[..]);
        assert_eq!(px[3], alpha[i as usize]);
    }

    // 4 ビットのパレット
    let packed = [0x01, 0x21, 0x20, 0x10];
    let bytes = png_with(
        4,
        2,
        png::ColorType::Indexed,
        png::BitDepth::Four,
        Some(vec![255, 0, 0, 0, 255, 0, 0, 0, 255]),
        None,
        &packed,
    );
    assert_eq!(pixels(&dec(&bytes).image), rgb_image(4, 2, &want));
}

#[test]
fn png_low_bit_gray_is_scaled() {
    // 1 ビット: 10 画素 × 2 行
    let one = [0b1010_1010, 0b1000_0000, 0b0000_0111, 0b1100_0000];
    let img = dec(&png_with(
        10,
        2,
        png::ColorType::Grayscale,
        png::BitDepth::One,
        None,
        None,
        &one,
    ))
    .image;
    assert_eq!(
        (img.layout(), img.sample_type()),
        (Layout::Gray, SampleType::U8)
    );
    assert_eq!(img.row(0), &[255, 0, 255, 0, 255, 0, 255, 0, 255, 0]);
    assert_eq!(img.row(1), &[0, 0, 0, 0, 0, 255, 255, 255, 255, 255]);
    // 2 ビット: × 85
    let img = dec(&png_with(
        4,
        1,
        png::ColorType::Grayscale,
        png::BitDepth::Two,
        None,
        None,
        &[0b00_01_10_11],
    ))
    .image;
    assert_eq!(img.row(0), &[0, 85, 170, 255]);
    // 4 ビット: × 17
    let img = dec(&png_with(
        3,
        1,
        png::ColorType::Grayscale,
        png::BitDepth::Four,
        None,
        None,
        &[0x0F, 0x70],
    ))
    .image;
    assert_eq!(img.row(0), &[0, 255, 119]);
}

#[test]
fn png_trns_becomes_alpha() {
    let bytes = png_with(
        3,
        1,
        png::ColorType::Grayscale,
        png::BitDepth::Eight,
        None,
        Some(vec![0, 10]),
        &[10, 20, 10],
    );
    let img = dec(&bytes).image;
    assert_eq!(img.layout(), Layout::GrayA);
    assert_eq!(img.row(0), &[10, 0, 20, 255, 10, 0]);

    let bytes = png_with(
        2,
        1,
        png::ColorType::Rgb,
        png::BitDepth::Eight,
        None,
        Some(vec![0, 1, 0, 2, 0, 3]),
        &[1, 2, 3, 4, 5, 6],
    );
    let img = dec(&bytes).image;
    assert_eq!(img.layout(), Layout::Rgba);
    assert_eq!(img.row(0), &[1, 2, 3, 0, 4, 5, 6, 255]);

    // 16 ビットの tRNS
    let data: Vec<u8> = [1000u16, 2000]
        .iter()
        .flat_map(|v| v.to_be_bytes())
        .collect();
    let bytes = png_with(
        2,
        1,
        png::ColorType::Grayscale,
        png::BitDepth::Sixteen,
        None,
        Some(2000u16.to_be_bytes().to_vec()),
        &data,
    );
    let img = dec(&bytes).image;
    assert_eq!(
        (img.layout(), img.sample_type()),
        (Layout::GrayA, SampleType::U16)
    );
    assert_eq!(img.row_u16(0), &[1000, 65535, 2000, 0]);
}

#[test]
fn png_interlaced() {
    for (w, h) in [(9, 7), (1, 1), (3, 10), (16, 16)] {
        let img = pattern(w, h, Layout::Rgb);
        let bytes = interlaced_png(&img);
        let d = dec(&bytes);
        assert_eq!(pixels(&d.image), pixels(&img), "{w}x{h}");
        assert_eq!(probe(&bytes).unwrap().layout, Layout::Rgb);
    }
}

#[test]
fn png_exif_orientation() {
    let base = enc(&pattern(4, 3, Layout::Rgb), FileFormat::Png);
    // IHDR (8 + 25 バイト) の直後に eXIf を置く
    let mut bytes = base[..33].to_vec();
    bytes.extend(png_chunk(b"eXIf", &tiff_orientation(3)));
    bytes.extend_from_slice(&base[33..]);
    assert_eq!(dec(&bytes).orientation, 3);
    assert_eq!(probe(&bytes).unwrap().orientation, 3);
}

#[test]
fn png_missing_iend_is_an_error() {
    let bytes = enc(&pattern(6, 5, Layout::Rgb), FileFormat::Png);
    let cut = &bytes[..bytes.len() - 12];
    assert_eq!(
        decode(cut, &DecodeOptions::default()).unwrap_err().kind(),
        ErrorKind::Decode
    );
    // ヘッダは読める
    assert_eq!(probe(cut).unwrap().width, 6);
}

// ---- JPEG の細部 ----

#[test]
fn jpeg_exif_orientation() {
    let base = enc(&smooth(16, 8, Layout::Rgb), FileFormat::Jpeg);
    for value in [6u16, 8, 3, 1] {
        let bytes = with_jpeg_exif(&base, &tiff_orientation(value));
        let d = dec(&bytes);
        assert_eq!(d.orientation, value as u8);
        assert_eq!((d.image.width(), d.image.height()), (16, 8), "not rotated");
        assert_eq!(probe(&bytes).unwrap().orientation, value as u8);
    }
    // 範囲外は 1
    assert_eq!(
        dec(&with_jpeg_exif(&base, &tiff_orientation(9))).orientation,
        1
    );
    assert_eq!(dec(&base).orientation, 1);
}

#[test]
fn jpeg_gray_option_decodes_luma() {
    let img = smooth(40, 24, Layout::Rgb);
    let bytes = encode(&img, FileFormat::Jpeg, &quality(95)).unwrap();
    let color = dec(&bytes).image;
    let gray_opts = DecodeOptions {
        gray: true,
        ..Default::default()
    };
    let gray = decode(&bytes, &gray_opts).unwrap().image;
    assert_eq!(gray.layout(), Layout::Gray);
    for (g, c) in pixels(&gray).iter().zip(pixels(&color)) {
        let luma = (19595 * c[0] + 38470 * c[1] + 7471 * c[2] + 32768) >> 16;
        assert!(g[0].abs_diff(luma) <= 3, "{} vs {luma}", g[0]);
    }
    // ほかの形式では無視する
    let png = enc(&pattern(4, 4, Layout::Rgb), FileFormat::Png);
    assert_eq!(
        decode(&png, &gray_opts).unwrap().image.layout(),
        Layout::Rgb
    );
    // グレーの JPEG はそのまま Gray
    let gray_jpeg = enc(&smooth(9, 9, Layout::Gray), FileFormat::Jpeg);
    assert_eq!(dec(&gray_jpeg).image.layout(), Layout::Gray);
    assert_eq!(
        decode(&gray_jpeg, &gray_opts).unwrap().image.layout(),
        Layout::Gray
    );
}

#[test]
fn jpeg_cmyk_becomes_rgb() {
    let (w, h) = (16u16, 8u16);
    let data: Vec<u8> = (0..w as usize * h as usize)
        .flat_map(|i| [(i * 3) as u8, 40, 200, 30])
        .collect();
    let mut out = Vec::new();
    let mut e = jpeg_encoder::Encoder::new(&mut out, 90);
    e.add_icc_profile(&[1, 2, 3, 4]).unwrap();
    e.encode(&data, w, h, jpeg_encoder::ColorType::Cmyk)
        .unwrap();
    let d = dec(&out);
    assert_eq!(d.image.layout(), Layout::Rgb);
    // CMYK の ICC プロファイルは RGB の画素を表さないので捨てる
    assert!(d.image.icc_profile().is_none());
    assert!(!probe(&out).unwrap().has_icc);
    let gray = DecodeOptions {
        gray: true,
        ..Default::default()
    };
    assert_eq!(decode(&out, &gray).unwrap().image.layout(), Layout::Gray);
}

#[test]
fn jpeg_truncation_is_an_error() {
    let bytes = enc(&smooth(32, 32, Layout::Rgb), FileFormat::Jpeg);
    for n in [bytes.len() - 2, bytes.len() - 1, bytes.len() / 2, 200] {
        assert_eq!(
            decode(&bytes[..n], &DecodeOptions::default())
                .unwrap_err()
                .kind(),
            ErrorKind::Decode,
            "{n}"
        );
    }
    // EOI の後ろの余分なバイトは構わない
    let mut extra = bytes.clone();
    extra.extend_from_slice(b"trailing garbage");
    assert_eq!(pixels(&dec(&extra).image), pixels(&dec(&bytes).image));
}

#[test]
fn jpeg_unsupported_coding_is_not_a_decode_error() {
    let base = enc(&smooth(16, 16, Layout::Rgb), FileFormat::Jpeg);
    // フレームヘッダ (SOF0) の位置
    let mut sof = 2;
    while base[sof + 1] != 0xC0 {
        sof += 2 + u16::from_be_bytes([base[sof + 2], base[sof + 3]]) as usize;
    }
    let mut arithmetic = base.clone();
    arithmetic[sof + 1] = 0xC9;
    let mut lossless = base.clone();
    lossless[sof + 1] = 0xC3;
    let mut twelve_bit = base.clone();
    twelve_bit[sof + 4] = 12;
    for (name, bytes) in [
        ("arithmetic", arithmetic),
        ("lossless", lossless),
        ("12-bit", twelve_bit),
    ] {
        let err = decode(&bytes, &DecodeOptions::default()).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::UnsupportedFormat, "{name}: {err}");
        assert_eq!(
            probe(&bytes).unwrap_err().kind(),
            ErrorKind::UnsupportedFormat,
            "{name}"
        );
    }
}

/// EOI が見つからないときの文。
const NO_EOI: &str = "JPEG is truncated (no EOI marker)";

#[test]
fn jpeg_scan_data_is_skipped_to_the_next_marker() {
    let base = enc(&pattern(32, 32, Layout::Rgb), FileFormat::Jpeg);
    let want = pixels(&dec(&base).image);
    let sos = jpeg_marker(&base, 0xDA);
    let scan = sos + 2 + u16::from_be_bytes([base[sos + 2], base[sos + 3]]) as usize;
    // 符号化されたデータの中の FF00 (値が FF のバイトに詰め物の 00 を足したもの)
    let ff00 = scan
        + base[scan..]
            .windows(2)
            .position(|w| w == [0xFF, 0x00])
            .expect("the scan data has a stuffed FF");
    // FF00 の後ろや、FF と 00 の間で切れていれば EOI は無い。probe は EOI を見ない
    for cut in [ff00 + 2, ff00 + 1] {
        assert_eq!(
            decode_err(&base[..cut]),
            failure(ErrorKind::Decode, NO_EOI),
            "{cut}"
        );
        assert_eq!(probe(&base[..cut]).unwrap().width, 32);
    }
    // FF と 00 の間の詰め物の FF
    assert_eq!(pixels(&dec(&splice(&base, ff00, &[0xFF])).image), want);
    // FF00 の 00 を TEM・SOI・EOI に替えると、画素を読み切る前に走査が途切れる
    let replaced = |marker: u8| {
        let mut v = base.clone();
        v[ff00 + 1] = marker;
        v
    };
    assert_eq!(
        decode_err(&replaced(0x01)),
        failure(
            ErrorKind::Decode,
            "invalid JPEG: \"Unknown marker in bit stream\""
        )
    );
    let premature = failure(
        ErrorKind::Decode,
        "invalid JPEG: \"Premature marker in JPEG scan\"",
    );
    assert_eq!(decode_err(&replaced(0xD8)), premature);
    let early = replaced(0xD9);
    assert_eq!(decode_err(&early), premature);
    // 早すぎる EOI の直後でファイルも終わると、復号器はデータ不足を先に報告する
    assert_eq!(
        decode_err(&early[..ff00 + 2]),
        failure(
            ErrorKind::Decode,
            "invalid JPEG: Exhausted data in the image"
        )
    );
    // 符号化されたデータと EOI の間の余分なバイト
    let eoi = base.len() - 2;
    assert_eq!(pixels(&dec(&splice(&base, eoi, &[0x11, 0x22])).image), want);

    // RST0〜7 (再開の間隔ごとに置くマーカー)
    let img = pattern(64, 48, Layout::Rgb);
    let want = pixels(&dec(&jpeg_with(&img, |_| {})).image);
    let rst = jpeg_with(&img, |e| e.set_restart_interval(1));
    let sos = jpeg_marker(&rst, 0xDA);
    let restarts: Vec<usize> = (sos..rst.len() - 1)
        .filter(|&i| rst[i] == 0xFF && (0xD0..=0xD7).contains(&rst[i + 1]))
        .collect();
    for marker in 0xD0..=0xD7 {
        assert!(
            restarts.iter().any(|&i| rst[i + 1] == marker),
            "RST{}",
            marker - 0xD0
        );
    }
    assert_eq!(pixels(&dec(&rst).image), want);
    assert_eq!(
        decode_err(&rst[..restarts[0] + 2]),
        failure(ErrorKind::Decode, NO_EOI)
    );
    // RST の前の詰め物の FF
    assert_eq!(
        pixels(&dec(&splice(&rst, restarts[0], &[0xFF])).image),
        want
    );
}

#[test]
fn jpeg_eoi_is_found_past_every_scan() {
    let img = pattern(64, 48, Layout::Rgb);
    let want = pixels(&dec(&jpeg_with(&img, |_| {})).image);
    // プログレッシブは SOS を何度も持つ
    let prog = jpeg_with(&img, |e| e.set_progressive(true));
    let scans: Vec<usize> = jpeg_markers(&prog)
        .into_iter()
        .filter(|&(m, _)| m == 0xDA)
        .map(|(_, pos)| pos)
        .collect();
    assert!(scans.len() > 1, "{} scans", scans.len());
    assert_eq!(pixels(&dec(&prog).image), want);
    // 2 つ目の SOS の手前で切れていれば EOI は無い
    assert_eq!(
        decode_err(&prog[..scans[1]]),
        failure(ErrorKind::Decode, NO_EOI)
    );
    // 2 つ目の SOS の長さが壊れていれば (2 未満、ファイルの外まで)、EOI まで歩けない
    for len in [0u16, 1, 0xFFFF] {
        let mut v = prog.clone();
        v[scans[1] + 2..scans[1] + 4].copy_from_slice(&len.to_be_bytes());
        assert_eq!(
            decode_err(&v),
            failure(ErrorKind::Decode, NO_EOI),
            "length {len}"
        );
    }
    // 走査の間の COM の中の FFD9 は EOI ではない
    let com = splice(&prog, scans[1], &jpeg_segment(0xFE, &[0xFF, 0xD9]));
    assert_eq!(pixels(&dec(&com).image), want);
    assert_eq!(
        decode_err(&com[..com.len() - 2]),
        failure(ErrorKind::Decode, NO_EOI)
    );
}

#[test]
fn jpeg_eoi_inside_segments_or_past_the_end_is_not_seen() {
    let base = enc(&pattern(32, 32, Layout::Rgb), FileFormat::Jpeg);
    let want = pixels(&dec(&base).image);
    let eoi = base.len() - 2;
    assert_eq!(base[eoi..], [0xFF, 0xD9]);
    // APP の中の FFD9 は EOI ではない (長さで飛ばす)
    let app = splice(&base, 2, &jpeg_segment(0xE1, &[0xFF, 0xD9, 0xFF, 0xD9]));
    assert_eq!(pixels(&dec(&app).image), want);
    assert_eq!(
        decode_err(&app[..app.len() - 2]),
        failure(ErrorKind::Decode, NO_EOI)
    );
    // EOI が無い、途中で切れている。probe は EOI を見ない
    for cut in [eoi, eoi + 1] {
        assert_eq!(
            decode_err(&base[..cut]),
            failure(ErrorKind::Decode, NO_EOI),
            "{cut}"
        );
        assert_eq!(probe(&base[..cut]).unwrap().width, 32);
    }
    // EOI の前の詰め物の FF
    assert_eq!(pixels(&dec(&splice(&base, eoi, &[0xFF, 0xFF])).image), want);
    // EOI の代わりの COM。中の FFD9、ファイルの外までの長さ、2 未満の長さ、欠けた長さ
    let tail = |segment: &[u8]| [&base[..eoi], segment].concat();
    for (name, bytes) in [
        ("FFD9 inside", tail(&jpeg_segment(0xFE, &[0xFF, 0xD9]))),
        ("past the end", tail(&[0xFF, 0xFE, 0x00, 0x10, 0xFF, 0xD9])),
        ("length 0", tail(&[0xFF, 0xFE, 0x00, 0x00, 0xFF, 0xD9])),
        ("length 1", tail(&[0xFF, 0xFE, 0x00, 0x01, 0xFF, 0xD9])),
        ("cut length", tail(&[0xFF, 0xFE, 0x00])),
    ] {
        assert_eq!(
            decode_err(&bytes),
            failure(ErrorKind::Decode, NO_EOI),
            "{name}"
        );
        assert_eq!(probe(&bytes).unwrap().width, 32, "{name}");
    }
}

#[test]
fn jpeg_frame_type_is_checked_before_the_decoder() {
    let base = enc(&pattern(32, 32, Layout::Rgb), FileFormat::Jpeg);
    let want = pixels(&dec(&base).image);
    let sof = jpeg_marker(&base, 0xC0);
    let eoi = base.len() - 2;
    let with_marker = |marker: u8| {
        let mut v = base.clone();
        v[sof + 1] = marker;
        v
    };
    let coding = |n: u8| {
        failure(
            ErrorKind::UnsupportedFormat,
            &format!(
                "JPEG coding process SOF{n} (arithmetic, lossless or hierarchical) is not supported"
            ),
        )
    };
    // 非対応の方式は、EOI の欠落より先に、decode でも probe でも非対応の種別で報告する
    for n in [3u8, 5, 9, 15] {
        let v = with_marker(0xC0 + n);
        for bytes in [&v[..], &v[..eoi]] {
            assert_eq!(decode_err(bytes), coding(n), "SOF{n}");
            assert_eq!(probe_err(bytes), coding(n), "SOF{n}");
        }
    }
    // SOF1 (拡張逐次、8 ビット) は読める
    assert_eq!(pixels(&dec(&with_marker(0xC1)).image), want);
    // 精度は方式の後に見る
    for precision in [0u8, 12, 16] {
        let mut v = base.clone();
        v[sof + 4] = precision;
        let bits = failure(
            ErrorKind::UnsupportedFormat,
            &format!("{precision}-bit JPEG is not supported (only 8-bit)"),
        );
        assert_eq!(decode_err(&v), bits);
        assert_eq!(probe_err(&v), bits);
        v[sof + 1] = 0xC3;
        assert_eq!(decode_err(&v), coding(3), "{precision}-bit SOF3");
    }
    // 精度の手前で切れていれば、方式だけを見て、残りの SOF 本体 (RGB では 15 バイト) は復号器に任せる
    let not_enough = failure(
        ErrorKind::Decode,
        "invalid JPEG: I/O errors Not enough bytes, expected 15 but found 0\n",
    );
    assert_eq!(decode_err(&base[..sof + 4]), not_enough);
    assert_eq!(probe_err(&base[..sof + 4]), not_enough);
    assert_eq!(decode_err(&with_marker(0xC3)[..sof + 4]), coding(3));
    // 詰め物の FF とセグメントの間の余分なバイトは飛ばして SOF を見る
    for skipped in [&[0xFF, 0xFF][..], &[0x00, 0x11, 0x22]] {
        assert_eq!(
            decode_err(&splice(&with_marker(0xC3), sof, skipped)),
            coding(3),
            "{skipped:02X?}"
        );
    }
    // 余分なバイトの後ろの SOF0 は対応する方式なので、あとは復号器に任せる (strict で誤り)
    assert_eq!(
        decode_err(&splice(&base, sof, &[0x00, 0x11, 0x22])),
        failure(
            ErrorKind::Decode,
            "invalid JPEG: \"[strict-mode]: Extra bytes between headers\""
        )
    );
    // DHT・JPG・DAC は SOF ではない
    let before_sof = |marker: u8| splice(&base, sof, &jpeg_segment(marker, &[0, 0]));
    assert_eq!(
        decode_err(&before_sof(0xC4)),
        failure(
            ErrorKind::Decode,
            "invalid JPEG: \"Bogus Huffman table definition\""
        )
    );
    assert_eq!(pixels(&dec(&before_sof(0xC8)).image), want);
    // DAC があっても SOF0 のハフマン符号の復号には影響しない
    assert_eq!(pixels(&dec(&before_sof(0xCC)).image), want);
    // 長さが壊れた (2 未満、欠けた) セグメントの後ろは見ず、復号器に任せる
    for len in [0u16, 1] {
        let mut app = vec![0xFF, 0xE2];
        app.extend_from_slice(&len.to_be_bytes());
        let v = splice(&with_marker(0xC3), 2, &app);
        let small = failure(ErrorKind::Decode, "invalid JPEG: \"Marker length < 2\"");
        assert_eq!(decode_err(&v), small, "length {len}");
        assert_eq!(probe_err(&v), small, "length {len}");
    }
    assert_eq!(
        decode_err(&[0xFF, 0xD8, 0xFF, 0xE1]),
        failure(
            ErrorKind::Decode,
            "invalid JPEG: I/O errors Not enough bytes, expected 2 but found 0\n"
        )
    );
    assert_eq!(
        decode_err(&[0xFF, 0xD8, 0xFF]),
        failure(
            ErrorKind::Decode,
            "invalid JPEG: I/O errors Not enough bytes, expected 1 but found 0\n"
        )
    );
    // SOF を覆う長さのセグメントの中は見ない
    let sof_len = u16::from_be_bytes([base[sof + 2], base[sof + 3]]) as usize;
    let mut app = vec![0xFF, 0xE2];
    app.extend_from_slice(&((2 + 2 + sof_len) as u16).to_be_bytes());
    assert_eq!(
        decode_err(&splice(&with_marker(0xC3), sof, &app)),
        failure(
            ErrorKind::Decode,
            "invalid JPEG: \"Error decoding SOF Marker, Number of components cannot be zero.\""
        )
    );
    // EOI と SOS の後ろの SOF は見ない
    let premature = failure(
        ErrorKind::Decode,
        "invalid JPEG: \"Premature End of image\"",
    );
    assert_eq!(
        decode_err(&splice(&with_marker(0xC3), 2, &[0xFF, 0xD9])),
        premature
    );
    assert_eq!(decode_err(&[0xFF, 0xD8, 0xFF, 0xD9]), premature);
    let late = splice(
        &base,
        eoi,
        &jpeg_segment(0xC3, &[8, 0, 1, 0, 1, 1, 1, 0x11, 0]),
    );
    assert_eq!(
        decode_err(&late),
        failure(
            ErrorKind::Decode,
            "invalid JPEG: \"Marker SOF(3) found where not expected\""
        )
    );
    assert_eq!(probe(&late).unwrap().width, 32);
}

// ---- WebP の細部 ----

#[test]
fn webp_lossy_with_alpha() {
    let img = smooth(24, 16, Layout::Rgba);
    let bytes = webp_with(&img, true, None);
    let d = dec(&bytes);
    assert_eq!(d.image.layout(), Layout::Rgba);
    let got = pixels(&d.image);
    let want = pixels(&img);
    // アルファは可逆、色は近い
    for (g, w) in got.iter().zip(&want) {
        assert_eq!(g[3], w[3]);
    }
    let rgb = |v: &[Vec<u32>]| v.iter().map(|p| p[..3].to_vec()).collect::<Vec<_>>();
    let p = psnr(&rgb(&got), &rgb(&want));
    assert!(p > 30.0, "PSNR {p:.1} dB");

    // 非可逆のアルファなし
    let img = smooth(24, 16, Layout::Rgb);
    let d = dec(&webp_with(&img, true, None));
    assert_eq!(d.image.layout(), Layout::Rgb);
    assert!(psnr(&pixels(&d.image), &pixels(&img)) > 30.0);
}

#[test]
fn webp_animation_returns_first_frame() {
    for layout in [Layout::Rgba, Layout::Rgb] {
        let first = pattern(10, 6, layout);
        let second = smooth(10, 6, layout);
        let bytes = animated_webp(&[first.clone(), second]);
        let d = dec(&bytes);
        assert_eq!(d.image.layout(), layout);
        assert_eq!(pixels(&d.image), pixels(&first), "{layout:?}");
        let info = probe(&bytes).unwrap();
        assert_eq!((info.width, info.height, info.layout), (10, 6, layout));
    }
}

#[test]
fn webp_exif_orientation() {
    let img = pattern(5, 4, Layout::Rgb);
    let bytes = webp_with(&img, false, Some(tiff_orientation(6)));
    assert_eq!(dec(&bytes).orientation, 6);
    assert_eq!(probe(&bytes).unwrap().orientation, 6);
}

#[test]
fn webp_inconsistent_sizes_are_errors() {
    // VP8X のキャンバスと中身の大きさが違う
    let inner = webp_chunk(
        &enc(&pattern(8, 8, Layout::Rgba), FileFormat::WebP),
        b"VP8L",
    );
    let mut vp8x = vec![0x10, 0, 0, 0];
    vp8x.extend_from_slice(&u24(15));
    vp8x.extend_from_slice(&u24(15));
    let mut body = riff_chunk(b"VP8X", &vp8x);
    body.extend(riff_chunk(b"VP8L", &inner));
    let bytes = riff_webp(&body);
    assert_eq!(
        decode(&bytes, &DecodeOptions::default())
            .unwrap_err()
            .kind(),
        ErrorKind::Decode
    );
    // RIFF の長さがファイルより長い
    let mut bytes = enc(&pattern(8, 8, Layout::Rgb), FileFormat::WebP);
    bytes.truncate(bytes.len() - 1);
    assert_eq!(
        decode(&bytes, &DecodeOptions::default())
            .unwrap_err()
            .kind(),
        ErrorKind::Decode
    );
}

// ---- BMP の細部 ----

const A: [u8; 3] = [10, 20, 30];
const B: [u8; 3] = [40, 50, 60];
const C: [u8; 3] = [70, 80, 90];
const D: [u8; 3] = [100, 110, 120];
const E: [u8; 3] = [130, 140, 150];
const F: [u8; 3] = [160, 170, 180];

fn bgr(p: [u8; 3]) -> [u8; 3] {
    [p[2], p[1], p[0]]
}

#[test]
fn bmp_bottom_up_and_top_down() {
    // 3x2、24 ビット。1 行 9 バイト + 詰め物 3 バイト
    let row = |px: [[u8; 3]; 3]| {
        let mut r: Vec<u8> = px.iter().flat_map(|&p| bgr(p)).collect();
        r.extend_from_slice(&[0, 0, 0]);
        r
    };
    let want = rgb_image(3, 2, &[A, B, C, D, E, F]);
    let mut bottom_up = row([D, E, F]);
    bottom_up.extend(row([A, B, C]));
    let mut top_down = row([A, B, C]);
    top_down.extend(row([D, E, F]));
    for (height, data) in [(2, &bottom_up), (-2, &top_down)] {
        let bytes = bmp_info(3, height, 24, 0, &[], &[], data);
        let d = dec(&bytes);
        assert_eq!(d.image.layout(), Layout::Rgb);
        assert_eq!(pixels(&d.image), want, "height {height}");
        let info = probe(&bytes).unwrap();
        assert_eq!((info.width, info.height, info.layout), (3, 2, Layout::Rgb));
    }
    // 最後の行の詰め物は無くてもよい
    let cut = bmp_info(3, 2, 24, 0, &[], &[], &bottom_up[..bottom_up.len() - 3]);
    assert_eq!(pixels(&dec(&cut).image), want);
    // 画素が足りない
    let short = bmp_info(3, 2, 24, 0, &[], &[], &bottom_up[..bottom_up.len() - 4]);
    assert_eq!(
        decode(&short, &DecodeOptions::default())
            .unwrap_err()
            .kind(),
        ErrorKind::Decode
    );
}

#[test]
fn bmp_palettes() {
    let palette = [
        [30, 20, 10, 0],
        [60, 50, 40, 0],
        [90, 80, 70, 0],
        [120, 110, 100, 0],
    ];
    let color = |i: usize| bgr([palette[i][0], palette[i][1], palette[i][2]]);
    // 8 ビット、3x2。範囲外の番号 (9) は 0 番の色
    let data = [1, 2, 3, 0, 0, 9, 2, 0];
    let bytes = bmp_info(3, 2, 8, 0, &[], &palette, &data);
    let d = dec(&bytes);
    assert_eq!(d.image.layout(), Layout::Rgb);
    assert_eq!(
        pixels(&d.image),
        rgb_image(
            3,
            2,
            &[color(0), color(0), color(2), color(1), color(2), color(3)]
        )
    );
    // 4 ビット、3x1
    let bytes = bmp_info(3, 1, 4, 0, &[], &palette, &[0x12, 0x30, 0, 0]);
    assert_eq!(
        pixels(&dec(&bytes).image),
        rgb_image(3, 1, &[color(1), color(2), color(3)])
    );
    // 1 ビット、10x1
    let bw = [[0, 0, 0, 0], [255, 255, 255, 0]];
    let bytes = bmp_info(10, 1, 1, 0, &[], &bw, &[0b1010_1010, 0b1000_0000, 0, 0]);
    let img = dec(&bytes).image;
    let row: Vec<u8> = img.row(0).chunks(3).map(|p| p[0]).collect();
    assert_eq!(row, [255, 0, 255, 0, 255, 0, 255, 0, 255, 0]);
    // BITMAPCOREHEADER (12 バイト、パレットは 3 バイト)、2x2、8 ビット
    let mut core = b"BM".to_vec();
    let offset = 14 + 12 + 2 * 3;
    core.extend_from_slice(&((offset + 8) as u32).to_le_bytes());
    core.extend_from_slice(&[0; 4]);
    core.extend_from_slice(&(offset as u32).to_le_bytes());
    core.extend_from_slice(&12u32.to_le_bytes());
    core.extend_from_slice(&2u16.to_le_bytes());
    core.extend_from_slice(&2u16.to_le_bytes());
    core.extend_from_slice(&1u16.to_le_bytes());
    core.extend_from_slice(&8u16.to_le_bytes());
    core.extend_from_slice(&[3, 2, 1, 6, 5, 4]);
    core.extend_from_slice(&[0, 1, 0, 0, 1, 1, 0, 0]);
    let d = dec(&core);
    assert_eq!(
        pixels(&d.image),
        rgb_image(2, 2, &[[4, 5, 6], [4, 5, 6], [1, 2, 3], [4, 5, 6]])
    );
}

#[test]
fn bmp_32bit_alpha() {
    // BI_RGB: 4 バイト目がすべて 0 なら Rgb
    let bytes = bmp_info(2, 1, 32, 0, &[], &[], &[10, 20, 30, 0, 40, 50, 60, 0]);
    let d = dec(&bytes);
    assert_eq!(d.image.layout(), Layout::Rgb);
    assert_eq!(probe(&bytes).unwrap().layout, Layout::Rgb);
    assert_eq!(
        pixels(&d.image),
        rgb_image(2, 1, &[[30, 20, 10], [60, 50, 40]])
    );
    // どれかが 0 でなければ Rgba
    let bytes = bmp_info(2, 1, 32, 0, &[], &[], &[10, 20, 30, 128, 40, 50, 60, 0]);
    let d = dec(&bytes);
    assert_eq!(d.image.layout(), Layout::Rgba);
    assert_eq!(probe(&bytes).unwrap().layout, Layout::Rgba);
    assert_eq!(d.image.row(0), &[30, 20, 10, 128, 60, 50, 40, 0]);
    // BI_ALPHABITFIELDS (INFOHEADER の後ろに 4 つのマスク)、アルファのマスクを下位に
    let masks: Vec<u8> = [0xFF00_0000u32, 0x00FF_0000, 0x0000_FF00, 0x0000_00FF]
        .iter()
        .flat_map(|m| m.to_le_bytes())
        .collect();
    let px = u32::from_le_bytes([77, 3, 2, 1]);
    let bytes = bmp_info(1, 1, 32, 6, &masks, &[], &px.to_le_bytes());
    let d = dec(&bytes);
    assert_eq!(d.image.layout(), Layout::Rgba);
    assert_eq!(d.image.row(0), &[1, 2, 3, 77]);
}

#[test]
fn bmp_16bit() {
    // BI_RGB は 555
    let px = [0x7C00u16, (31 << 5) | 15];
    let data: Vec<u8> = px.iter().flat_map(|v| v.to_le_bytes()).collect();
    let d = dec(&bmp_info(2, 1, 16, 0, &[], &[], &data));
    let b15 = (15 * 255 + 15) / 31;
    assert_eq!(d.image.row(0), &[255, 0, 0, 0, 255, b15 as u8]);
    // BI_BITFIELDS の 565
    let masks: Vec<u8> = [0xF800u32, 0x07E0, 0x001F]
        .iter()
        .flat_map(|m| m.to_le_bytes())
        .collect();
    let px = [0xFFFFu16, (16 << 11) | (32 << 5) | 8];
    let data: Vec<u8> = px.iter().flat_map(|v| v.to_le_bytes()).collect();
    let d = dec(&bmp_info(2, 1, 16, 3, &masks, &[], &data));
    assert_eq!(d.image.layout(), Layout::Rgb);
    let r = (16 * 255 + 15) / 31;
    let g = (32 * 255 + 31) / 63;
    let b = (8 * 255 + 15) / 31;
    assert_eq!(d.image.row(0), &[255, 255, 255, r as u8, g as u8, b as u8]);
}

#[test]
fn bmp_rle() {
    let palette = [[0, 0, 0, 0], [0, 0, 255, 0], [0, 255, 0, 0], [255, 0, 0, 0]];
    let k = [0u8, 0, 0];
    let red = [255u8, 0, 0];
    let green = [0u8, 255, 0];
    let blue = [0u8, 0, 255];
    // 4x3 の RLE8。下の行から
    let data = [
        3, 1, 0, 0, // 赤を 3 つ、行の終わり
        0, 4, 2, 3, 1, 2, 0, 0, // そのままの 4 つ、行の終わり
        0, 2, 1, 0, // 右へ 1 つ飛ばす
        2, 3, // 青を 2 つ
        0, 1, // 画像の終わり
    ];
    let bytes = bmp_info(4, 3, 8, 1, &[], &palette, &data);
    let d = dec(&bytes);
    assert_eq!(d.image.layout(), Layout::Rgb);
    assert_eq!(
        pixels(&d.image),
        rgb_image(
            4,
            3,
            &[
                k, blue, blue, k, //
                green, blue, red, green, //
                red, red, red, k,
            ]
        )
    );
    // 奇数長のそのままの並びは 2 バイト境界まで詰める
    let data = [0, 3, 1, 2, 3, 0, 1, 1, 0, 1];
    let d = dec(&bmp_info(4, 1, 8, 1, &[], &palette, &data));
    assert_eq!(pixels(&d.image), rgb_image(4, 1, &[red, green, blue, red]));
    // RLE4: 番号を交互に、そのままの並び
    let data = [4, 0x12, 0, 1];
    let d = dec(&bmp_info(4, 1, 4, 2, &[], &palette, &data));
    assert_eq!(pixels(&d.image), rgb_image(4, 1, &[red, green, red, green]));
    let data = [0, 3, 0x31, 0x20, 1, 0x30, 0, 1];
    let d = dec(&bmp_info(4, 1, 4, 2, &[], &palette, &data));
    assert_eq!(pixels(&d.image), rgb_image(4, 1, &[blue, red, green, blue]));
    // 終わりの印の前で切れている
    let data = [3, 1, 0, 0, 2];
    assert_eq!(
        decode(
            &bmp_info(4, 3, 8, 1, &[], &palette, &data),
            &DecodeOptions::default()
        )
        .unwrap_err()
        .kind(),
        ErrorKind::Decode
    );
}

#[test]
fn bmp_header_errors_come_in_order() {
    let file_header = |signature: &[u8; 2], size: u32| {
        let mut v = signature.to_vec();
        v.extend_from_slice(&[0; 12]);
        v.extend_from_slice(&size.to_le_bytes());
        v
    };
    // BM の署名と既知の DIB の大きさは、形式の判定で見る
    for bytes in [
        b"BM".to_vec(),
        file_header(b"MB", 40),
        file_header(b"BM", 41),
    ] {
        assert_eq!(
            decode_err(&bytes),
            failure(
                ErrorKind::UnsupportedFormat,
                "unrecognized image data (expected PNG, JPEG, WebP or BMP)"
            ),
            "{bytes:?}"
        );
    }
    let bmp = |size: u32, width: i32, height: i32, bits: u16, compression: u32| {
        bmp_file(
            &dib_header(size, width, height, bits, compression),
            &[],
            &[0; 16],
        )
    };
    let with_offset = |mut bytes: Vec<u8>, offset: u32| {
        put_u32_le(&mut bytes, 10, offset);
        bytes
    };
    let mut masks_cut = bmp_file(&dib_header(40, 2, 2, 16, 3), &[], &[]);
    masks_cut.extend_from_slice(&[0xFF; 10]);
    let bitfields = bmp_file(
        &dib_header(40, 2, 2, 16, 3),
        &u32s_le(&[0xF800, 0x07E0, 0x001F]),
        &[0; 16],
    );
    let truncated = failure(ErrorKind::Decode, "BMP header is truncated");
    let unsupported = |message: &str| failure(ErrorKind::UnsupportedFormat, message);
    let corrupt = |message: &str| failure(ErrorKind::Decode, message);
    let cases = [
        // 判定を通った後で、DIB ヘッダや、その後ろのマスクが欠けている
        ("info header cut", file_header(b"BM", 40), truncated.clone()),
        ("core header cut", file_header(b"BM", 12), truncated.clone()),
        ("masks cut", masks_cut, truncated.clone()),
        // 幅が負なら、高さが 0 でも幅を報告する
        (
            "negative width",
            bmp(40, -3, 0, 24, 0),
            corrupt("BMP width -3 is negative"),
        ),
        // 画素が無ければ、圧縮が未知でも、OS/2 の圧縮でも、画素の無いことを報告する
        (
            "no pixels",
            bmp(40, 0, 2, 24, 7),
            corrupt("BMP has no pixels (0x2)"),
        ),
        (
            "OS/2 no pixels",
            bmp(64, 0, 2, 24, 3),
            corrupt("BMP has no pixels (0x2)"),
        ),
        // OS/2 2.x (64 バイト) の圧縮 3 以上は Windows と意味が違う
        (
            "OS/2 compression 3",
            bmp(64, 2, 2, 24, 3),
            unsupported("unsupported OS/2 BMP compression 3"),
        ),
        (
            "OS/2 compression 4",
            bmp(64, 2, 2, 24, 4),
            unsupported("unsupported OS/2 BMP compression 4"),
        ),
        // 圧縮とビット数
        (
            "RLE8 4-bit",
            bmp(40, 2, 2, 4, 1),
            corrupt("BMP compression 1 does not fit 4 bits per pixel"),
        ),
        (
            "bitfields 24-bit",
            bmp(40, 2, 2, 24, 3),
            corrupt("BMP compression 3 does not fit 24 bits per pixel"),
        ),
        (
            "2-bit",
            bmp(40, 2, 2, 2, 0),
            unsupported("unsupported BMP bit depth 2"),
        ),
        (
            "RLE4 3-bit",
            bmp(40, 2, 2, 3, 2),
            unsupported("unsupported BMP bit depth 3"),
        ),
        (
            "JPEG",
            bmp(40, 2, 2, 24, 4),
            unsupported("BMP with embedded JPEG or PNG data is not supported"),
        ),
        (
            "PNG",
            bmp(40, 2, 2, 0, 5),
            unsupported("BMP with embedded JPEG or PNG data is not supported"),
        ),
        (
            "compression 7",
            bmp(40, 2, 2, 3, 7),
            unsupported("unsupported BMP compression 7"),
        ),
        // 画素の位置がヘッダを指すことは、符号化の後、パレットの前に確かめる
        (
            "offset 0, compression 7",
            with_offset(bmp(40, 2, 2, 24, 7), 0),
            unsupported("unsupported BMP compression 7"),
        ),
        (
            "offset 10",
            with_offset(bmp(40, 2, 2, 24, 0), 10),
            corrupt("BMP pixel data offset 10 points into the header"),
        ),
        (
            "offset into the masks",
            with_offset(bitfields, 62),
            corrupt("BMP pixel data offset 62 points into the header"),
        ),
        (
            "offset 20, no palette",
            with_offset(bmp(40, 2, 2, 8, 0), 20),
            corrupt("BMP pixel data offset 20 points into the header"),
        ),
        (
            "no palette",
            bmp(40, 2, 2, 8, 0),
            corrupt("BMP palette is missing"),
        ),
        // ヘッダの誤りは、画素数の上限より先
        (
            "huge, no palette",
            bmp(40, 100_000, 100_000, 8, 0),
            corrupt("BMP palette is missing"),
        ),
    ];
    for (name, bytes, want) in &cases {
        assert_eq!(&decode_err(bytes), want, "{name}");
        assert_eq!(&probe_err(bytes), want, "{name}");
    }
    // 画素の位置と長さは、画素数の上限の後に確かめる (probe は見ない)
    let small = DecodeOptions {
        limit_pixels: Some(100),
        ..Default::default()
    };
    let beyond = with_offset(bmp(40, 20, 20, 24, 0), 100_000);
    let short = bmp_file(&dib_header(40, 20, 20, 24, 0), &[], &[0; 100]);
    for bytes in [&beyond, &short] {
        let err = decode(bytes, &small).unwrap_err();
        assert_eq!(
            (err.kind(), err.to_string()),
            failure(
                ErrorKind::LimitExceeded,
                "image of 20x20 = 400 pixels exceeds the limit of 100 pixels"
            )
        );
        assert_eq!(probe(bytes).unwrap().layout, Layout::Rgb);
    }
    assert_eq!(decode_err(&beyond), corrupt("BMP pixel data is missing"));
    assert_eq!(
        decode_err(&short),
        corrupt("BMP pixel data is truncated (100 of 1200 bytes)")
    );
}

/// 2 行の BMP を、上の行から (高さが負) と下の行から並べて読み、`want` になることを確かめる。
/// 最後の行の詰め物は省き、画素が 1 バイト欠ければ誤りになることも確かめる。
fn check_bmp_rows(
    name: &str,
    dib: impl Fn(i32) -> Vec<u8>,
    extra: &[u8],
    rows: [&[u8]; 2],
    want: &(Layout, Vec<u8>),
) {
    let stride = rows[0].len().next_multiple_of(4);
    for (height, first, last) in [(-2, rows[0], rows[1]), (2, rows[1], rows[0])] {
        let mut data = first.to_vec();
        data.resize(stride, 0);
        data.extend_from_slice(last);
        let header = dib(height);
        let bytes = bmp_file(&header, extra, &data);
        // 組み立てた画素は、最後の行の詰め物を含まない
        assert_eq!(
            bytes.len(),
            14 + header.len() + extra.len() + stride + last.len(),
            "{name}"
        );
        assert_eq!(&decoded(&bytes), want, "{name}: height {height}");
        let need = stride + last.len();
        assert_eq!(
            decode_err(&bytes[..bytes.len() - 1]),
            failure(
                ErrorKind::Decode,
                &format!("BMP pixel data is truncated ({} of {need} bytes)", need - 1)
            ),
            "{name}: height {height}"
        );
    }
}

#[test]
fn bmp_rows_padding_orientation_and_masks() {
    let info = |width: i32, bits: u16, compression: u32| {
        move |height: i32| dib_header(40, width, height, bits, compression)
    };
    let gray = |levels: &[u8]| -> Vec<u8> { levels.iter().flat_map(|&v| [v * 255; 3]).collect() };
    let palette = [
        [30u8, 20, 10, 0],
        [60, 50, 40, 0],
        [90, 80, 70, 0],
        [120, 110, 100, 0],
    ];
    let colors = |indices: &[usize]| -> Vec<u8> {
        indices
            .iter()
            .flat_map(|&i| bgr([palette[i][0], palette[i][1], palette[i][2]]))
            .collect()
    };
    // 1 ビット、10x2。1 行 2 バイト + 詰め物 2 バイト
    check_bmp_rows(
        "1-bit",
        info(10, 1, 0),
        &[[0u8, 0, 0, 0], [255, 255, 255, 0]].concat(),
        [&[0b1010_1010, 0b1000_0000], &[0b0000_0111, 0b1100_0000]],
        &(
            Layout::Rgb,
            gray(&[1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]),
        ),
    );
    // 4 ビット、3x2
    check_bmp_rows(
        "4-bit",
        info(3, 4, 0),
        &palette.concat(),
        [&[0x12, 0x30], &[0x30, 0x10]],
        &(Layout::Rgb, colors(&[1, 2, 3, 3, 0, 1])),
    );
    // 8 ビット、3x2
    check_bmp_rows(
        "8-bit",
        info(3, 8, 0),
        &palette.concat(),
        [&[2, 1, 0], &[0, 3, 2]],
        &(Layout::Rgb, colors(&[2, 1, 0, 0, 3, 2])),
    );
    // 16 ビットの BI_RGB は 555。最上位のビットは捨てる
    check_bmp_rows(
        "16-bit 555",
        info(3, 16, 0),
        &[],
        [
            &u16s_le(&[0x7C00, 0x83E0, 0x001F]),
            &u16s_le(&[0x7FFF, 0x0000, 0x4210]),
        ],
        &(
            Layout::Rgb,
            vec![
                255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 132, 132, 132,
            ],
        ),
    );
    // 16 ビットの BI_BITFIELDS。0 のマスクのチャネルは 0
    check_bmp_rows(
        "16-bit zero mask",
        info(3, 16, 3),
        &u32s_le(&[0xF800, 0, 0x001F]),
        [
            &u16s_le(&[0xFFFF, 0xF800, 0x001F]),
            &u16s_le(&[0x0000, 0x8010, 0x07E0]),
        ],
        &(
            Layout::Rgb,
            vec![
                255, 0, 255, 255, 0, 0, 0, 0, 255, 0, 0, 0, 132, 0, 132, 0, 0, 0,
            ],
        ),
    );
    // 16 ビットの BI_ALPHABITFIELDS (1555)
    check_bmp_rows(
        "16-bit 1555",
        info(2, 16, 6),
        &u32s_le(&[0x7C00, 0x03E0, 0x001F, 0x8000]),
        [&u16s_le(&[0xFC00, 0x7FFF]), &u16s_le(&[0x8000, 0x03E0])],
        &(
            Layout::Rgba,
            vec![255, 0, 0, 255, 255, 255, 255, 0, 0, 0, 0, 255, 0, 255, 0, 0],
        ),
    );
    // 32 ビットの BI_RGB は、4 バイト目がすべて 0 なら Rgb、どれかが 0 でなければ Rgba
    let top = [1, 2, 3, 0, 4, 5, 6, 0];
    check_bmp_rows(
        "32-bit BGRX",
        info(2, 32, 0),
        &[],
        [&top, &[7, 8, 9, 0, 10, 11, 12, 0]],
        &(Layout::Rgb, vec![3, 2, 1, 6, 5, 4, 9, 8, 7, 12, 11, 10]),
    );
    check_bmp_rows(
        "32-bit BGRA",
        info(2, 32, 0),
        &[],
        [&top, &[7, 8, 9, 200, 10, 11, 12, 0]],
        &(
            Layout::Rgba,
            vec![3, 2, 1, 0, 6, 5, 4, 0, 9, 8, 7, 200, 12, 11, 10, 0],
        ),
    );
    // 32 ビットの標準のマスク。アルファのマスクが 0 なら 4 バイト目は捨てる
    let rows: [&[u8]; 2] = [&[1, 2, 3, 99, 4, 5, 6, 0], &[7, 8, 9, 0, 10, 11, 12, 255]];
    let bgr_masks = [0x00FF_0000, 0x0000_FF00, 0x0000_00FF];
    check_bmp_rows(
        "32-bit standard masks",
        info(2, 32, 3),
        &u32s_le(&bgr_masks),
        rows,
        &(Layout::Rgb, vec![3, 2, 1, 6, 5, 4, 9, 8, 7, 12, 11, 10]),
    );
    check_bmp_rows(
        "32-bit standard masks with alpha",
        info(2, 32, 6),
        &u32s_le(&[bgr_masks[0], bgr_masks[1], bgr_masks[2], 0xFF00_0000]),
        rows,
        &(
            Layout::Rgba,
            vec![3, 2, 1, 99, 6, 5, 4, 0, 9, 8, 7, 0, 12, 11, 10, 255],
        ),
    );
    // 標準でないアルファのマスクは任意のマスクとして読む
    check_bmp_rows(
        "32-bit 4-bit alpha",
        info(2, 32, 6),
        &u32s_le(&[bgr_masks[0], bgr_masks[1], bgr_masks[2], 0x0F00_0000]),
        rows,
        &(
            Layout::Rgba,
            vec![3, 2, 1, 51, 6, 5, 4, 0, 9, 8, 7, 0, 12, 11, 10, 255],
        ),
    );
    // 任意のマスク (メモリ上で R、G、B、A の順と、10-10-10-2)
    check_bmp_rows(
        "32-bit RGBA masks",
        info(2, 32, 6),
        &u32s_le(&[0x0000_00FF, 0x0000_FF00, 0x00FF_0000, 0xFF00_0000]),
        rows,
        &(
            Layout::Rgba,
            vec![1, 2, 3, 99, 4, 5, 6, 0, 7, 8, 9, 0, 10, 11, 12, 255],
        ),
    );
    check_bmp_rows(
        "32-bit 10-10-10-2",
        info(1, 32, 6),
        &u32s_le(&[0x3FF0_0000, 0x000F_FC00, 0x0000_03FF, 0xC000_0000]),
        [
            &u32s_le(&[(2 << 30) | (1023 << 20) | (512 << 10)]),
            &u32s_le(&[(3 << 30) | 1023]),
        ],
        &(Layout::Rgba, vec![255, 128, 0, 170, 0, 0, 255, 255]),
    );

    // BI_RGB の 32 ビットの並びは、データにある完全な画素の 4 バイト目だけで決める (probe)
    let partial = bmp_file(
        &dib_header(40, 2, 2, 32, 0),
        &[],
        &[1, 2, 3, 0, 4, 5, 6, 0, 7, 8, 9],
    );
    assert_eq!(probe(&partial).unwrap().layout, Layout::Rgb);
    assert_eq!(
        decode_err(&partial),
        failure(
            ErrorKind::Decode,
            "BMP pixel data is truncated (11 of 16 bytes)"
        )
    );
    let alpha = bmp_file(
        &dib_header(40, 2, 2, 32, 0),
        &[],
        &[1, 2, 3, 0, 4, 5, 6, 0, 7, 8, 9, 5],
    );
    assert_eq!(probe(&alpha).unwrap().layout, Layout::Rgba);
    assert_eq!(
        decode_err(&alpha),
        failure(
            ErrorKind::Decode,
            "BMP pixel data is truncated (12 of 16 bytes)"
        )
    );
}

#[test]
fn bmp_masks_in_the_header_and_other_headers() {
    // V2 (52) 以降はヘッダの中にマスクを持つ。アルファのマスクは V3 (56) から
    let header = |size: u32, compression: u32, masks: &[u32]| {
        let mut d = dib_header(size, 2, 1, 32, compression);
        for (i, &m) in masks.iter().enumerate() {
            put_u32_le(&mut d, 40 + i * 4, m);
        }
        d
    };
    let data = [1, 2, 3, 99, 4, 5, 6, 0];
    let bgra = [0x00FF_0000, 0x0000_FF00, 0x0000_00FF, 0xFF00_0000];
    // V2 は BI_ALPHABITFIELDS でも、アルファのマスクをヘッダの中からも後ろからも読まない
    let v2 = bmp_file(&header(52, 6, &bgra[..3]), &u32s_le(&bgra[3..]), &data);
    assert_eq!(decoded(&v2), (Layout::Rgb, vec![3, 2, 1, 6, 5, 4]));
    // V3 の標準のマスク。アルファのマスクが 0 なら 4 バイト目は捨てる
    let v3 = bmp_file(&header(56, 3, &bgra[..3]), &[], &data);
    assert_eq!(decoded(&v3), (Layout::Rgb, vec![3, 2, 1, 6, 5, 4]));
    let v3 = bmp_file(&header(56, 3, &bgra), &[], &data);
    assert_eq!(decoded(&v3), (Layout::Rgba, vec![3, 2, 1, 99, 6, 5, 4, 0]));
    let v3 = bmp_file(
        &header(56, 3, &[bgra[0], bgra[1], bgra[2], 0x0F00_0000]),
        &[],
        &data,
    );
    assert_eq!(decoded(&v3), (Layout::Rgba, vec![3, 2, 1, 51, 6, 5, 4, 0]));
    // V4 の任意のマスク
    let v4 = bmp_file(
        &header(
            108,
            3,
            &[0x0000_00FF, 0x0000_FF00, 0x00FF_0000, 0xFF00_0000],
        ),
        &[],
        &data,
    );
    assert_eq!(decoded(&v4), (Layout::Rgba, vec![1, 2, 3, 99, 4, 5, 6, 0]));
    // BITMAPCOREHEADER (12) は常に下の行から
    let core = bmp_file(
        &dib_header(12, 2, 2, 24, 0),
        &[],
        &[7, 8, 9, 10, 11, 12, 0, 0, 1, 2, 3, 4, 5, 6],
    );
    assert_eq!(
        decoded(&core),
        (Layout::Rgb, vec![3, 2, 1, 6, 5, 4, 9, 8, 7, 12, 11, 10])
    );
    // OS/2 2.x (64) の BI_RGB と RLE8 は Windows と同じ
    let os2 = bmp_file(&dib_header(64, 1, 1, 24, 0), &[], &[1, 2, 3]);
    assert_eq!(decoded(&os2), (Layout::Rgb, vec![3, 2, 1]));
    let os2 = bmp_file(
        &dib_header(64, 2, 1, 8, 1),
        &[0, 0, 255, 0, 0, 255, 0, 0],
        &[2, 1, 0, 1],
    );
    assert_eq!(decoded(&os2), (Layout::Rgb, vec![0, 255, 0, 0, 255, 0]));
}

#[test]
fn bmp_palette_reads_only_present_entries() {
    let palette = [[30u8, 20, 10, 0], [60, 50, 40, 0], [90, 80, 70, 0]];
    let colors = |indices: &[usize]| -> Vec<u8> {
        indices
            .iter()
            .flat_map(|&i| bgr([palette[i][0], palette[i][1], palette[i][2]]))
            .collect()
    };
    let data = [0u8, 1, 2, 0];
    // 色の数 (biClrUsed) が 0 なら 256 色だが、画素の位置までにある色だけを読む。無い番号は 0 番の色
    let two = bmp_file(
        &dib_header(40, 3, 1, 8, 0),
        &[palette[0], palette[1]].concat(),
        &data,
    );
    assert_eq!(decoded(&two), (Layout::Rgb, colors(&[0, 1, 0])));
    // 途中で切れた色は読まない
    let partial = bmp_file(
        &dib_header(40, 3, 1, 8, 0),
        &[&palette[0][..], &palette[1], &palette[2][..3]].concat(),
        &data,
    );
    assert_eq!(decoded(&partial), (Layout::Rgb, colors(&[0, 1, 0])));
    // 色の数が書かれていれば、その後ろの色は読まない。256 を超える数でも誤りにしない
    let mut header = dib_header(40, 3, 1, 8, 0);
    put_u32_le(&mut header, 32, 2);
    let declared = bmp_file(&header, &palette.concat(), &data);
    assert_eq!(decoded(&declared), (Layout::Rgb, colors(&[0, 1, 0])));
    put_u32_le(&mut header, 32, 300);
    let many = bmp_file(&header, &palette.concat(), &data);
    assert_eq!(decoded(&many), (Layout::Rgb, colors(&[0, 1, 2])));
    // 画素の位置がファイルの外なら、ファイルの終わりまでの色を読む
    let mut beyond = bmp_file(&dib_header(40, 3, 1, 8, 0), &palette.concat(), &[]);
    put_u32_le(&mut beyond, 10, 1000);
    assert_eq!(probe(&beyond).unwrap().layout, Layout::Rgb);
    assert_eq!(
        decode_err(&beyond),
        failure(ErrorKind::Decode, "BMP pixel data is missing")
    );
    // 1 色に満たなければパレットが無い
    let tiny = bmp_file(&dib_header(40, 3, 1, 8, 0), &palette[0][..3], &data);
    assert_eq!(
        decode_err(&tiny),
        failure(ErrorKind::Decode, "BMP palette is missing")
    );
    // RLE8 も同じ。書かれない画素も 0 番の色
    let rle = bmp_file(
        &dib_header(40, 3, 1, 8, 1),
        &[palette[0], palette[1]].concat(),
        &[1, 1, 1, 2, 0, 1],
    );
    assert_eq!(decoded(&rle), (Layout::Rgb, colors(&[1, 0, 0])));
    // BITMAPCOREHEADER は 3 バイトの色で、色の数の欄が無い
    let core = bmp_file(
        &dib_header(12, 3, 1, 8, 0),
        &[&palette[0][..3], &palette[1][..3], &palette[2][..3]].concat(),
        &data,
    );
    assert_eq!(decoded(&core), (Layout::Rgb, colors(&[0, 1, 2])));
}

#[test]
fn bmp_embedded_icc_out_of_range_is_ignored() {
    // V5 のプロファイルの位置 (112) と大きさ (116)。位置は V5 ヘッダの先頭から数える
    let v5 = |cs_type: u32, offset: u32, len: u32| {
        let mut d = dib_header(124, 1, 1, 24, 0);
        put_u32_le(&mut d, 56, cs_type);
        put_u32_le(&mut d, 112, offset);
        put_u32_le(&mut d, 116, len);
        bmp_file(&d, &[], &[1, 2, 3, 0, 9, 8, 7])
    };
    // PROFILE_EMBEDDED (`MBED`)。プロファイルは画素の行の後ろの 3 バイト
    let embedded = 0x4D42_4544;
    let inside = v5(embedded, 124 + 4, 3);
    let d = dec(&inside);
    assert_eq!(d.image.icc_profile(), Some(&[9u8, 8, 7][..]));
    assert_eq!(d.image.row(0), &[3, 2, 1]);
    assert!(probe(&inside).unwrap().has_icc);
    // 範囲の外、空、桁あふれする位置と大きさ、埋め込みでない色空間は、誤りにせず無視する
    let mut v4 = dib_header(108, 1, 1, 24, 0);
    put_u32_le(&mut v4, 56, embedded);
    for (name, bytes) in [
        ("1 byte past the end", v5(embedded, 124 + 4, 4)),
        ("empty", v5(embedded, 124 + 4, 0)),
        ("overflow", v5(embedded, u32::MAX, u32::MAX)),
        ("sRGB", v5(0x7352_4742, 124 + 4, 3)),
        // V4 はプロファイルの欄を持たない
        ("V4", bmp_file(&v4, &[], &[1, 2, 3, 0, 9, 8, 7])),
    ] {
        let d = dec(&bytes);
        assert!(d.image.icc_profile().is_none(), "{name}");
        assert_eq!(d.image.row(0), &[3, 2, 1], "{name}");
        assert!(!probe(&bytes).unwrap().has_icc, "{name}");
    }
}

// ---- 書き出しの前提の検査 ----

#[test]
fn encoder_checks_come_in_order() {
    let blank = |w: u32, h: u32, sample: SampleType| {
        ImageBuf::new(w, h, PixelFormat::new(sample, Layout::Gray))
            .unwrap()
            .into_image()
    };
    let encode_err = |img: &Image, f: FileFormat, opts: &EncodeOptions| {
        let err = encode(img, f, opts).unwrap_err();
        (err.kind(), err.to_string())
    };
    let u8_only = |format: &str, sample: &str| {
        failure(
            ErrorKind::UnsupportedFormat,
            &format!(
                "{format} can only store u8 samples (got {sample}); convert with depth() first"
            ),
        )
    };
    // 品質も圧縮の強さも範囲外
    let bad = EncodeOptions {
        quality: Some(0),
        compression: Some(10),
    };
    let none = EncodeOptions::default();
    let wide16 = blank(65_536, 1, SampleType::U16);
    let wide = blank(65_536, 1, SampleType::U8);
    let tall = blank(1, 65_536, SampleType::U8);
    // JPEG: サンプルの型、品質、大きさの順
    assert_eq!(
        encode_err(&wide16, FileFormat::Jpeg, &bad),
        u8_only("JPEG", "u16")
    );
    assert_eq!(
        encode_err(&blank(65_536, 1, SampleType::F32), FileFormat::Jpeg, &bad),
        u8_only("JPEG", "f32")
    );
    assert_eq!(
        encode_err(&wide, FileFormat::Jpeg, &bad),
        failure(
            ErrorKind::InvalidArgument,
            "JPEG quality must be 1 to 100 (got 0)"
        )
    );
    assert_eq!(
        encode_err(&tall, FileFormat::Jpeg, &quality(101)),
        failure(
            ErrorKind::InvalidArgument,
            "JPEG quality must be 1 to 100 (got 101)"
        )
    );
    assert_eq!(
        encode_err(&wide, FileFormat::Jpeg, &none),
        failure(
            ErrorKind::Encode,
            "JPEG is limited to 65535x65535 pixels (got 65536x1)"
        )
    );
    assert_eq!(
        encode_err(&tall, FileFormat::Jpeg, &none),
        failure(
            ErrorKind::Encode,
            "JPEG is limited to 65535x65535 pixels (got 1x65536)"
        )
    );
    assert!(encode(&blank(65_535, 1, SampleType::U8), FileFormat::Jpeg, &none).is_ok());
    // WebP: サンプルの型、大きさの順。品質と圧縮の強さは見ない
    assert_eq!(
        encode_err(&blank(16_385, 1, SampleType::U16), FileFormat::WebP, &bad),
        u8_only("WebP", "u16")
    );
    assert_eq!(
        encode_err(&blank(16_385, 1, SampleType::U8), FileFormat::WebP, &bad),
        failure(
            ErrorKind::Encode,
            "WebP is limited to 16384x16384 pixels (got 16385x1)"
        )
    );
    assert_eq!(
        encode_err(&blank(1, 16_385, SampleType::U8), FileFormat::WebP, &bad),
        failure(
            ErrorKind::Encode,
            "WebP is limited to 16384x16384 pixels (got 1x16385)"
        )
    );
    assert!(encode(&blank(16_384, 1, SampleType::U8), FileFormat::WebP, &bad).is_ok());
    // BMP: サンプルの型。辺の上限 (i32::MAX) は画素数の上限より大きく、画像を作れない
    assert_eq!(
        encode_err(&wide16, FileFormat::Bmp, &bad),
        u8_only("BMP", "u16")
    );
    assert_eq!(
        encode_err(&blank(4, 4, SampleType::F32), FileFormat::Bmp, &bad),
        u8_only("BMP", "f32")
    );
    // PNG: サンプルの型、圧縮の強さの順
    assert_eq!(
        encode_err(&blank(65_536, 1, SampleType::F32), FileFormat::Png, &bad),
        failure(
            ErrorKind::UnsupportedFormat,
            "PNG cannot store f32 samples; convert to u8 or u16 with depth() first"
        )
    );
    assert_eq!(
        encode_err(&wide16, FileFormat::Png, &bad),
        failure(
            ErrorKind::InvalidArgument,
            "PNG compression must be 0 to 9 (got 10)"
        )
    );
}

// ---- 上限 ----

fn huge_png() -> Vec<u8> {
    png_file(&[
        ihdr(100_000, 100_000, 8, 2, 0),
        png_chunk(b"IDAT", &zlib_stored(&[0; 16])),
        png_chunk(b"IEND", &[]),
    ])
}

fn huge_bmp() -> Vec<u8> {
    bmp_info(100_000, 100_000, 24, 0, &[], &[], &[0; 64])
}

#[test]
fn huge_headers_exceed_the_limit() {
    for bytes in [huge_png(), huge_bmp()] {
        let err = decode(&bytes, &DecodeOptions::default()).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::LimitExceeded, "{err}");
        // probe は上限を確かめずに大きさを返す
        let info = probe(&bytes).unwrap();
        assert_eq!((info.width, info.height), (100_000, 100_000));
    }
}

#[test]
fn limit_pixels_option() {
    for f in FileFormat::ALL {
        let bytes = enc(&pattern(10, 10, Layout::Rgb), f);
        let at = |limit| DecodeOptions {
            limit_pixels: Some(limit),
            ..Default::default()
        };
        assert_eq!(
            decode(&bytes, &at(99)).unwrap_err().kind(),
            ErrorKind::LimitExceeded,
            "{f:?}"
        );
        assert!(decode(&bytes, &at(100)).is_ok(), "{f:?}");
    }
}

// ---- 壊れた入力 ----

/// 壊す元のファイル。
fn samples() -> Vec<(&'static str, Vec<u8>)> {
    let icc: Arc<[u8]> = vec![7u8; 300].into();
    let palette_png = png_with(
        5,
        3,
        png::ColorType::Indexed,
        png::BitDepth::Two,
        Some(vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 9, 9, 9]),
        Some(vec![0, 128]),
        &[
            0b0001_1011,
            0b0100_0000,
            0b1110_0100,
            0b1000_0000,
            0b0101_0101,
            0,
        ],
    );
    let rle = bmp_info(
        4,
        3,
        8,
        1,
        &[],
        &[[0, 0, 0, 0], [0, 0, 255, 0], [0, 255, 0, 0], [255, 0, 0, 0]],
        &[3, 1, 0, 0, 0, 4, 2, 3, 1, 2, 0, 0, 0, 2, 1, 0, 2, 3, 0, 1],
    );
    let jpeg_exif = with_jpeg_exif(
        &enc(&smooth(16, 16, Layout::Rgb), FileFormat::Jpeg),
        &tiff_orientation(6),
    );
    vec![
        (
            "png-rgba",
            enc(&pattern(13, 9, Layout::Rgba), FileFormat::Png),
        ),
        (
            "png-u16",
            enc(&pattern_u16(7, 5, Layout::GrayA), FileFormat::Png),
        ),
        ("png-palette", palette_png),
        (
            "png-interlaced",
            interlaced_png(&pattern(9, 7, Layout::Rgb)),
        ),
        (
            "png-icc",
            enc(
                &pattern(6, 4, Layout::Gray).with_icc_profile(Some(icc.clone())),
                FileFormat::Png,
            ),
        ),
        (
            "jpeg-rgb",
            encode(&smooth(24, 16, Layout::Rgb), FileFormat::Jpeg, &quality(80)).unwrap(),
        ),
        (
            "jpeg-gray",
            enc(&smooth(17, 9, Layout::Gray), FileFormat::Jpeg),
        ),
        ("jpeg-exif", jpeg_exif),
        (
            "jpeg-icc",
            enc(
                &smooth(8, 8, Layout::Rgb).with_icc_profile(Some(icc.clone())),
                FileFormat::Jpeg,
            ),
        ),
        (
            "webp-lossless",
            enc(&pattern(13, 9, Layout::Rgba), FileFormat::WebP),
        ),
        (
            "webp-lossy-alpha",
            webp_with(&smooth(16, 12, Layout::Rgba), true, None),
        ),
        (
            "webp-animated",
            animated_webp(&[pattern(6, 4, Layout::Rgba), smooth(6, 4, Layout::Rgba)]),
        ),
        (
            "webp-icc-exif",
            webp_with(
                &pattern(5, 4, Layout::Rgb),
                false,
                Some(tiff_orientation(6)),
            ),
        ),
        ("bmp-24", enc(&pattern(13, 9, Layout::Rgb), FileFormat::Bmp)),
        (
            "bmp-32",
            enc(&pattern(13, 9, Layout::Rgba), FileFormat::Bmp),
        ),
        ("bmp-8", enc(&pattern(13, 9, Layout::Gray), FileFormat::Bmp)),
        ("bmp-rle8", rle),
        (
            "bmp-icc",
            enc(
                &pattern(5, 3, Layout::Rgb).with_icc_profile(Some(icc)),
                FileFormat::Bmp,
            ),
        ),
    ]
}

#[test]
fn truncated_inputs_do_not_panic() {
    for (name, bytes) in samples() {
        no_panic(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
        for n in 0..bytes.len() {
            let result = no_panic(&bytes[..n]);
            // BMP 以外は、途中で切れたファイルをエラーにする
            // (BMP は最後の行の詰め物や、画素の後ろの ICC プロファイルが欠けても読める)
            if !name.starts_with("bmp") {
                assert!(result.is_err(), "{name} cut at {n} was accepted");
            }
        }
    }
}

#[test]
fn mutated_inputs_do_not_panic() {
    // 回数は MIWAKE_CODEC_FUZZ_ROUNDS で増やせる (手元で深く試すとき)
    let rounds = std::env::var("MIWAKE_CODEC_FUZZ_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(400);
    // 固定の種の xorshift
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for (_, bytes) in samples() {
        for _ in 0..rounds {
            let mut m = bytes.clone();
            let edits = 1 + next() % 4;
            for _ in 0..edits {
                let i = (next() % m.len() as u64) as usize;
                m[i] = next() as u8;
            }
            let _ = no_panic(&m);
        }
    }
}

// ---- ファイル ----

#[test]
fn bmp_files_match_encode_and_validate_before_opening_the_destination() {
    let dir = std::env::temp_dir().join(format!("miwake-bmp-write-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("image.bmp");
    let opts = EncodeOptions::default();
    // パレット、行末の詰め物、アルファ、末尾の ICC と、バッファをまたぐ画像。
    for img in [
        pattern(5, 7, Layout::Gray),
        pattern(9, 4, Layout::GrayA),
        pattern(513, 181, Layout::Rgb),
        pattern(19, 3, Layout::Bgra).with_icc_profile(Some(Arc::from([1, 2, 3, 4]))),
    ] {
        write_file(&img, &path, None, &opts).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), enc(&img, FileFormat::Bmp));
    }
    let original = std::fs::read(&path).unwrap();
    let invalid = pattern_u16(2, 2, Layout::Gray);
    for dest in [&path, &dir.join("missing").join("image.bmp")] {
        let err = write_file(&invalid, dest, None, &opts).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::UnsupportedFormat);
    }
    assert_eq!(std::fs::read(&path).unwrap(), original);
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(dir).unwrap();
}

#[cfg(unix)]
#[test]
fn bmp_replaces_the_symlink_target_and_preserves_its_mode() {
    use std::fs;
    use std::os::unix::fs::{PermissionsExt as _, symlink};

    let dir = std::env::temp_dir().join(format!("miwake-bmp-links-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("original.bmp");
    let link = dir.join("link.bmp");
    let other = dir.join("other.bmp");
    fs::write(&path, b"original").unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o640)).unwrap();
    fs::hard_link(&path, &other).unwrap();
    symlink("original.bmp", &link).unwrap();
    let img = pattern(7, 5, Layout::Bgr);
    let opts = EncodeOptions::default();
    write_file(&img, &link, None, &opts).unwrap();
    assert!(link.is_symlink());
    assert_eq!(fs::read(&path).unwrap(), enc(&img, FileFormat::Bmp));
    assert_eq!(
        fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o640
    );
    assert_eq!(fs::read(&other).unwrap(), b"original");
    fs::remove_file(path).unwrap();
    let err = write_file(&img, &link, None, &opts).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Io);
    assert!(err.to_string().contains("link.bmp"));
    assert!(link.is_symlink());
    fs::remove_file(link).unwrap();
    fs::remove_file(other).unwrap();
    fs::remove_dir(dir).unwrap();
}

/// 拡張子を使わず、中身と切り詰め位置が同じなら全項目とエラーが一致する。
#[test]
fn file_probe_matches_slice_probe() {
    let path = std::env::temp_dir().join(format!("miwake-probe-{}.bin", std::process::id()));
    let comparable = |result: miwake_core::Result<miwake_codec::ImageInfo>| {
        result
            .map(|i| {
                (
                    i.width,
                    i.height,
                    i.format,
                    i.sample,
                    i.layout,
                    i.orientation,
                    i.has_icc,
                )
            })
            .map_err(|e| (e.kind(), e.to_string()))
    };
    let mut cases = samples();
    cases.extend([
        (
            "bmp-core",
            bmp_file(&dib_header(12, 1, 1, 4, 0), &[1, 2, 3], &[0]),
        ),
        (
            "bmp-bgrx",
            bmp_file(
                &dib_header(40, 2, -1, 32, 0),
                &[],
                &[0, 0, 0, 0, 1, 2, 3, 4],
            ),
        ),
        (
            "bmp-masks",
            bmp_file(&dib_header(40, 1, 1, 32, 6), &[1; 16], &[0; 4]),
        ),
    ]);
    for (name, bytes) in cases {
        let mut cuts = vec![
            0,
            17,
            18,
            25,
            53,
            54,
            57,
            69,
            70,
            137,
            138,
            bytes.len() / 2,
            bytes.len() - 1,
            bytes.len(),
        ];
        cuts.sort_unstable();
        cuts.dedup();
        for n in cuts.into_iter().filter(|&n| n <= bytes.len()) {
            let input = &bytes[..n];
            std::fs::write(&path, input).unwrap();
            assert_eq!(
                comparable(probe_file(&path)),
                comparable(probe(input)),
                "{name} cut at {n}"
            );
        }
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn files_round_trip() {
    let dir = std::env::temp_dir().join(format!("miwake-codec-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let img = pattern(9, 6, Layout::Rgb);
    let none = EncodeOptions::default();
    for (name, f) in [
        ("a.png", FileFormat::Png),
        ("b.JPG", FileFormat::Jpeg),
        ("c.webp", FileFormat::WebP),
        ("d.bmp", FileFormat::Bmp),
    ] {
        let path = dir.join(name);
        write_file(&img, &path, None, &none).unwrap();
        let d = read_file(&path, &DecodeOptions::default()).unwrap();
        assert_eq!(d.format, f);
        assert_eq!((d.image.width(), d.image.height()), (9, 6));
        assert_eq!(probe_file(&path).unwrap().format, f);
        std::fs::remove_file(&path).unwrap();
        miwake_codec::write_file_with_sync(&img, &path, None, &none, false).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), enc(&img, f));
    }
    // 形式を指定すれば拡張子と違ってよい。読み込みは中身で判定する
    let path = dir.join("e.png");
    write_file(&img, &path, Some(FileFormat::Bmp), &none).unwrap();
    assert_eq!(
        read_file(&path, &DecodeOptions::default()).unwrap().format,
        FileFormat::Bmp
    );
    for name in ["f.gif", "noext"] {
        assert_eq!(
            write_file(&img, dir.join(name), None, &none)
                .unwrap_err()
                .kind(),
            ErrorKind::UnsupportedFormat
        );
    }
    let missing = dir.join("missing.png");
    assert_eq!(
        read_file(&missing, &DecodeOptions::default())
            .unwrap_err()
            .kind(),
        ErrorKind::Io
    );
    assert_eq!(probe_file(&missing).unwrap_err().kind(), ErrorKind::Io);
    std::fs::remove_dir_all(&dir).ok();
}
