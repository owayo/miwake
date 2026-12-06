//! 大きな画像を名乗るヘッダで、大きなメモリを確保しないことの試験。
//!
//! 1 回に確保した最大の大きさを数えるアロケータを使うので、試験はこのファイルに 1 つだけ置く
//! (ほかの試験が並んで走ると、その確保も数えてしまう)。

mod common;

use std::alloc::{GlobalAlloc, Layout as AllocLayout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use common::{bmp_file, dib_header, ihdr, png_chunk, png_file, riff_chunk, riff_webp, zlib_stored};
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

/// 100000x100000 を名乗る PNG (IDAT は空の zlib)。
fn huge_png(color: u8, depth: u8) -> Vec<u8> {
    let mut chunks = vec![ihdr(100_000, 100_000, depth, color, 0)];
    if color == 3 {
        chunks.push(png_chunk(b"PLTE", &[1, 2, 3, 4, 5, 6]));
    }
    chunks.push(png_chunk(b"IDAT", &zlib_stored(&[])));
    chunks.push(png_chunk(b"IEND", &[]));
    png_file(&chunks)
}

/// 100000x100000 を名乗る BMP (画素は 64 バイトだけで、biSizeImage は 0)。
fn huge_bmp(bits: u16, height: i32) -> Vec<u8> {
    bmp_file(&dib_header(40, 100_000, height, bits, 0), &[], &[0; 64])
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
    let vp8x = [0, 0, 0, 0, 15, 0, 0, 15, 0, 0];
    riff_webp(&[riff_chunk(b"VP8X", &vp8x), riff_chunk(b"VP8 ", &vp8)].concat())
}

#[test]
fn oversized_headers_do_not_allocate() {
    // 組み立てた入力は、名乗る大きさに比べて中身が足りないまま (共用の組立が補わない)
    for (name, bytes, len) in [
        // 署名、IHDR、(PLTE、) 空の zlib の IDAT、IEND
        ("png", huge_png(2, 8), 8 + 25 + 23 + 12),
        ("png palette", huge_png(3, 8), 8 + 25 + 18 + 23 + 12),
        // ファイルヘッダ、BITMAPINFOHEADER、64 バイトの画素
        ("bmp", huge_bmp(24, 100_000), 14 + 40 + 64),
        // RIFF のヘッダ、VP8X (10 バイト)、VP8 (42 バイト)
        ("webp", webp_with_oversized_vp8(), 12 + 18 + 50),
    ] {
        assert_eq!(bytes.len(), len, "{name}");
    }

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
