//! 読み書きの試験。

use std::cell::Cell;
use std::path::Path;
use std::sync::{Arc, Once};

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

// ---- 手作りのファイル ----

fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &d in data {
        a = (a + d as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

/// 圧縮しない (stored) ブロックだけの zlib。
fn zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    if data.is_empty() {
        out.extend_from_slice(&[1, 0, 0, 0xFF, 0xFF]);
    }
    let mut blocks = data.chunks(65535).peekable();
    while let Some(block) = blocks.next() {
        out.push(blocks.peek().is_none() as u8);
        let len = block.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(block);
    }
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

fn png_chunk(ty: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = (data.len() as u32).to_be_bytes().to_vec();
    out.extend_from_slice(ty);
    out.extend_from_slice(data);
    let mut crc_input = ty.to_vec();
    crc_input.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
    out
}

fn ihdr(w: u32, h: u32, depth: u8, color: u8, interlace: u8) -> Vec<u8> {
    let mut d = w.to_be_bytes().to_vec();
    d.extend_from_slice(&h.to_be_bytes());
    d.extend_from_slice(&[depth, color, 0, 0, interlace]);
    png_chunk(b"IHDR", &d)
}

fn png_file(chunks: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    for c in chunks {
        out.extend_from_slice(c);
    }
    out
}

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

/// RIFF のチャンク (リトルエンディアン、奇数長は詰める)。
fn riff_chunk(id: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = id.to_vec();
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(data);
    if data.len() % 2 == 1 {
        out.push(0);
    }
    out
}

fn riff_webp(body: &[u8]) -> Vec<u8> {
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
    out.extend_from_slice(b"WEBP");
    out.extend_from_slice(body);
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
fn bmp_info(
    width: i32,
    height: i32,
    bits: u16,
    compression: u32,
    extra: &[u8],
    palette: &[[u8; 4]],
    data: &[u8],
) -> Vec<u8> {
    let offset = 14 + 40 + extra.len() + palette.len() * 4;
    let mut v = b"BM".to_vec();
    v.extend_from_slice(&((offset + data.len()) as u32).to_le_bytes());
    v.extend_from_slice(&[0; 4]);
    v.extend_from_slice(&(offset as u32).to_le_bytes());
    v.extend_from_slice(&40u32.to_le_bytes());
    v.extend_from_slice(&width.to_le_bytes());
    v.extend_from_slice(&height.to_le_bytes());
    v.extend_from_slice(&1u16.to_le_bytes());
    v.extend_from_slice(&bits.to_le_bytes());
    v.extend_from_slice(&compression.to_le_bytes());
    v.extend_from_slice(&(data.len() as u32).to_le_bytes());
    v.extend_from_slice(&[0; 8]);
    v.extend_from_slice(&(palette.len() as u32).to_le_bytes());
    v.extend_from_slice(&0u32.to_le_bytes());
    v.extend_from_slice(extra);
    for p in palette {
        v.extend_from_slice(p);
    }
    v.extend_from_slice(data);
    v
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
    assert!(decode(&extra, &DecodeOptions::default()).is_ok());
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
