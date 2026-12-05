//! 試験の補助。

use std::sync::Mutex;

use miwake_core::{Image, ImageBuf, Layout, PixelFormat, Rect, SampleType};

static THREADS: Mutex<()> = Mutex::new(());

/// スレッドの数を `n` にして `f` を呼び、既定に戻す。
///
/// スレッドの数はプロセスで 1 つなので、これを使う試験どうしは直列にする。
pub(crate) fn with_threads<R>(n: usize, f: impl FnOnce() -> R) -> R {
    let _guard = THREADS.lock().unwrap_or_else(|e| e.into_inner());
    miwake_core::parallel::set_threads(n).unwrap();
    let r = f();
    miwake_core::parallel::set_threads(0).unwrap();
    r
}

/// 1 スレッドと 8 スレッドで `f` の結果が画素単位で同じことを確かめる。
pub(crate) fn assert_thread_invariant(f: impl Fn() -> Image) {
    let one = with_threads(1, &f);
    let eight = with_threads(8, &f);
    assert!(
        one.same_pixels(&eight),
        "results differ between 1 and 8 threads"
    );
}

/// 画素ごとの関数から `u16` の画像を作る。
pub(crate) fn from_fn_u16(
    width: u32,
    height: u32,
    layout: Layout,
    f: impl Fn(u32, u32, usize) -> u16,
) -> Image {
    let mut buf = ImageBuf::new(width, height, PixelFormat::new(SampleType::U16, layout)).unwrap();
    let c = layout.channels();
    for y in 0..height {
        let row = buf.row_u16_mut(y);
        for x in 0..width {
            for ch in 0..c {
                row[x as usize * c + ch] = f(x, y, ch);
            }
        }
    }
    buf.into_image()
}

/// 画素ごとの関数から `f32` の画像を作る。
pub(crate) fn from_fn_f32(
    width: u32,
    height: u32,
    layout: Layout,
    f: impl Fn(u32, u32, usize) -> f32,
) -> Image {
    let mut buf = ImageBuf::new(width, height, PixelFormat::new(SampleType::F32, layout)).unwrap();
    let c = layout.channels();
    for y in 0..height {
        let row = buf.row_f32_mut(y);
        for x in 0..width {
            for ch in 0..c {
                row[x as usize * c + ch] = f(x, y, ch);
            }
        }
    }
    buf.into_image()
}

/// 同じ画素を持つ、切り出したビュー (ストライドが行より大きい画像) を作る。
///
/// 周りには、読んではいけない値 (0xA5 の繰り返し) を置く。
pub(crate) fn strided(img: &Image) -> Image {
    let (w, h) = (img.width(), img.height());
    let mut buf = ImageBuf::new(w + 5, h + 4, img.format()).unwrap();
    buf.data_mut().fill(0xA5);
    let bpp = img.bytes_per_pixel();
    for y in 0..h {
        buf.row_mut(y + 1)[2 * bpp..(2 + w as usize) * bpp].copy_from_slice(img.row(y));
    }
    let view = buf
        .into_image()
        .crop(Rect::new(2, 1, w, h))
        .unwrap()
        .inherit_metadata(img);
    assert!(!view.is_packed() || h == 1);
    assert!(view.same_pixels(img));
    view
}

/// `u8` の画像の全画素 (行を詰めた並び)。
pub(crate) fn bytes(img: &Image) -> Vec<u8> {
    img.to_packed_vec()
}

/// `u16` の画像の全画素 (行を詰めた並び)。
pub(crate) fn values_u16(img: &Image) -> Vec<u16> {
    (0..img.height())
        .flat_map(|y| img.row_u16(y).to_vec())
        .collect()
}

/// `f32` の画像の全画素 (行を詰めた並び)。
pub(crate) fn values_f32(img: &Image) -> Vec<f32> {
    (0..img.height())
        .flat_map(|y| img.row_f32(y).to_vec())
        .collect()
}

/// 全画素 (行を詰めた並び) `values` が、どれも `px` と等しいかどうか。
pub(crate) fn every_pixel_is<T: PartialEq>(values: &[T], px: &[T]) -> bool {
    !px.is_empty()
        && values.len().is_multiple_of(px.len())
        && values.chunks_exact(px.len()).all(|p| p == px)
}

/// 試験用の、値がよく散らばった `u8` の画像。
pub(crate) fn noise_u8(width: u32, height: u32, layout: Layout, seed: u32) -> Image {
    Image::from_fn_u8(width, height, layout, |x, y, c| {
        hash(x, y, c as u32, seed) as u8
    })
    .unwrap()
}

/// 試験用の、値がよく散らばった `u16` の画像。
pub(crate) fn noise_u16(width: u32, height: u32, layout: Layout, seed: u32) -> Image {
    from_fn_u16(width, height, layout, |x, y, c| {
        hash(x, y, c as u32, seed) as u16
    })
}

/// 座標から作る擬似乱数。
pub(crate) fn hash(x: u32, y: u32, c: u32, seed: u32) -> u32 {
    let mut v = x
        .wrapping_mul(0x9E37_79B1)
        .wrapping_add(y.wrapping_mul(0x85EB_CA77))
        .wrapping_add(c.wrapping_mul(0xC2B2_AE3D))
        .wrapping_add(seed.wrapping_mul(0x27D4_EB2F));
    v ^= v >> 15;
    v = v.wrapping_mul(0x2C1B_3C6D);
    v ^= v >> 12;
    v = v.wrapping_mul(0x297A_2D39);
    v ^ (v >> 15)
}
