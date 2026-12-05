//! 大きな画像を名乗るヘッダで、大きなメモリを確保しないことの試験。
//!
//! 1 回に確保した最大の大きさを数えるアロケータを使うので、試験はこのファイルに 1 つだけ置く
//! (ほかの試験が並んで走ると、その確保も数えてしまう)。

use std::alloc::{GlobalAlloc, Layout as AllocLayout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use miwake_codec::{DecodeOptions, EncodeOptions, FileFormat, decode, encode, probe};
use miwake_core::{ErrorKind, Image, Layout, limits};

/// 1 回の確保の最大の大きさを覚えるアロケータ。
struct Largest;

static LARGEST: AtomicUsize = AtomicUsize::new(0);

// SAFETY: 確保と解放は System にそのまま任せ、大きさを記録するだけ
unsafe impl GlobalAlloc for Largest {
    unsafe fn alloc(&self, layout: AllocLayout) -> *mut u8 {
        LARGEST.fetch_max(layout.size(), Ordering::Relaxed);
        // SAFETY: 呼び出し側の約束をそのまま System に渡す
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: AllocLayout) -> *mut u8 {
        LARGEST.fetch_max(layout.size(), Ordering::Relaxed);
        // SAFETY: 同上
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: AllocLayout, new_size: usize) -> *mut u8 {
        LARGEST.fetch_max(new_size, Ordering::Relaxed);
        // SAFETY: 同上
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: AllocLayout) {
        // SAFETY: 同上
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Largest = Largest;

/// これより大きな確保をしたら失敗とする。どの入力も数 GB 以上の画像を名乗る。
const BUDGET: usize = 16 << 20;

/// `f` の中で 1 回に確保した最大の大きさ。
fn largest_allocation<T>(f: impl FnOnce() -> T) -> (T, usize) {
    LARGEST.store(0, Ordering::Relaxed);
    let out = f();
    (out, LARGEST.load(Ordering::Relaxed))
}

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

fn png_chunk(ty: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = (data.len() as u32).to_be_bytes().to_vec();
    out.extend_from_slice(ty);
    out.extend_from_slice(data);
    let mut crc_input = ty.to_vec();
    crc_input.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
    out
}

/// 100000x100000 を名乗る PNG (IDAT は空の zlib)。
fn huge_png(color: u8, depth: u8) -> Vec<u8> {
    let mut ihdr = 100_000u32.to_be_bytes().to_vec();
    ihdr.extend_from_slice(&100_000u32.to_be_bytes());
    ihdr.extend_from_slice(&[depth, color, 0, 0, 0]);
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    out.extend(png_chunk(b"IHDR", &ihdr));
    if color == 3 {
        out.extend(png_chunk(b"PLTE", &[1, 2, 3, 4, 5, 6]));
    }
    out.extend(png_chunk(
        b"IDAT",
        &[0x78, 0x01, 1, 0, 0, 0xFF, 0xFF, 0, 0, 0, 1],
    ));
    out.extend(png_chunk(b"IEND", &[]));
    out
}

/// 100000x100000 を名乗る BMP。
fn huge_bmp(bits: u16, height: i32) -> Vec<u8> {
    let data = [0u8; 64];
    let offset = 14 + 40;
    let mut v = b"BM".to_vec();
    v.extend_from_slice(&((offset + data.len()) as u32).to_le_bytes());
    v.extend_from_slice(&[0; 4]);
    v.extend_from_slice(&(offset as u32).to_le_bytes());
    v.extend_from_slice(&40u32.to_le_bytes());
    v.extend_from_slice(&100_000i32.to_le_bytes());
    v.extend_from_slice(&height.to_le_bytes());
    v.extend_from_slice(&1u16.to_le_bytes());
    v.extend_from_slice(&bits.to_le_bytes());
    v.extend_from_slice(&[0; 24]);
    v.extend_from_slice(&data);
    v
}

/// 小さな JPEG のフレームヘッダを書き換え、65535x65535 を名乗らせる。
fn huge_jpeg() -> Vec<u8> {
    let img = Image::from_fn_u8(16, 16, Layout::Rgb, |x, y, c| {
        (x * 9 + y * 5 + c as u32) as u8
    })
    .unwrap();
    let mut bytes = encode(&img, FileFormat::Jpeg, &EncodeOptions::default()).unwrap();
    let mut pos = 2;
    loop {
        assert_eq!(bytes[pos], 0xFF);
        let marker = bytes[pos + 1];
        let len = u16::from_be_bytes([bytes[pos + 2], bytes[pos + 3]]) as usize;
        if (0xC0..=0xC2).contains(&marker) {
            bytes[pos + 5..pos + 9].copy_from_slice(&[0xFF; 4]);
            return bytes;
        }
        pos += 2 + len;
    }
}

/// 16x16 のキャンバスの中に、16383x16383 を名乗る VP8 を入れた WebP。
fn webp_with_oversized_vp8() -> Vec<u8> {
    let mut vp8 = vec![0x50, 0x02, 0x00, 0x9D, 0x01, 0x2A];
    vp8.extend_from_slice(&0x3FFFu16.to_le_bytes());
    vp8.extend_from_slice(&0x3FFFu16.to_le_bytes());
    vp8.extend_from_slice(&[0; 32]);
    let mut vp8x = vec![0, 0, 0, 0];
    vp8x.extend_from_slice(&[15, 0, 0, 15, 0, 0]);
    let mut body = b"VP8X".to_vec();
    body.extend_from_slice(&(vp8x.len() as u32).to_le_bytes());
    body.extend_from_slice(&vp8x);
    body.extend_from_slice(b"VP8 ");
    body.extend_from_slice(&(vp8.len() as u32).to_le_bytes());
    body.extend_from_slice(&vp8);
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
    out.extend_from_slice(b"WEBP");
    out.extend_from_slice(&body);
    out
}

#[test]
fn oversized_headers_do_not_allocate() {
    // 試験の道具の確保 (エンコーダなど) を先に済ませる
    let cases = [
        ("png rgb8", huge_png(2, 8), ErrorKind::LimitExceeded),
        ("png rgba16", huge_png(6, 16), ErrorKind::LimitExceeded),
        ("png palette", huge_png(3, 8), ErrorKind::LimitExceeded),
        (
            "bmp 24 bottom-up",
            huge_bmp(24, 100_000),
            ErrorKind::LimitExceeded,
        ),
        (
            "bmp 32 top-down",
            huge_bmp(32, -100_000),
            ErrorKind::LimitExceeded,
        ),
        ("jpeg 65535", huge_jpeg(), ErrorKind::LimitExceeded),
        (
            "webp vp8 > canvas",
            webp_with_oversized_vp8(),
            ErrorKind::Decode,
        ),
    ];
    let opts = DecodeOptions::default();
    for (name, bytes, kind) in &cases {
        let (result, largest) = largest_allocation(|| decode(bytes, &opts));
        let err = result.expect_err(name);
        assert_eq!(err.kind(), *kind, "{name}: {err}");
        assert!(
            largest < BUDGET,
            "{name}: decode allocated {largest} bytes at once"
        );

        let (result, largest) = largest_allocation(|| probe(bytes));
        assert!(
            largest < BUDGET,
            "{name}: probe allocated {largest} bytes at once"
        );
        if *kind == ErrorKind::LimitExceeded {
            let info = result.unwrap_or_else(|e| panic!("{name}: {e}"));
            // probe は上限を確かめず、名乗る大きさを返す
            assert!(info.width >= 65535 && info.height >= 65535, "{name}");
        }
    }

    // 呼び出し側の上限 (limit_pixels) も、確保の前に確かめる
    let img = Image::from_fn_u8(300, 200, Layout::Rgba, |x, y, c| (x ^ y) as u8 ^ c as u8).unwrap();
    let small = DecodeOptions {
        limit_pixels: Some(1000),
        ..Default::default()
    };
    for f in FileFormat::ALL {
        let bytes = encode(&img, f, &EncodeOptions::default()).unwrap();
        let (result, largest) = largest_allocation(|| decode(&bytes, &small));
        assert_eq!(
            result.unwrap_err().kind(),
            ErrorKind::LimitExceeded,
            "{f:?}"
        );
        // 画素のバッファ (300 x 200 x 4 = 240000 バイト) を確保していない
        assert!(
            largest < 200_000,
            "{f:?}: allocated {largest} bytes at once"
        );
    }

    // limit_pixels で全体の上限 (limits::max_pixels) を緩めることはできない
    // (全体の上限を変えるので、このファイルの試験は 1 つだけにしておく)
    let loose = DecodeOptions {
        limit_pixels: Some(u64::MAX),
        ..Default::default()
    };
    let png = encode(&img, FileFormat::Png, &EncodeOptions::default()).unwrap();
    limits::set_max_pixels(1000);
    let result = decode(&png, &loose);
    limits::set_max_pixels(0);
    assert_eq!(result.unwrap_err().kind(), ErrorKind::LimitExceeded);
    assert!(decode(&png, &loose).is_ok());
}
