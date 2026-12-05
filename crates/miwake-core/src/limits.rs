//! 画像の大きさの上限。
//!
//! 上限は、外から新しく受け取る大きさに効く。デコードする画像、外のバッファ、利用者が指定する
//! 出力の大きさ (拡大縮小、余白の追加など) は、そのときの上限で確かめる ([`ImageBuf::new`])。
//! すでにある画像から大きさが決まる出力 (複製、反転、回転、チャネルの分解、階調の変換など) は
//! 確かめない ([`ImageBuf::new_like`] など) ので、上限を後から下げても失敗しない。
//!
//! [`ImageBuf::new`]: crate::ImageBuf::new
//! [`ImageBuf::new_like`]: crate::ImageBuf::new_like

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::{Error, Result};

/// 既定の上限 (1 画像あたりの画素数)。
pub const DEFAULT_MAX_PIXELS: u64 = 1 << 28;

static MAX_PIXELS: AtomicU64 = AtomicU64::new(0);

fn initial() -> u64 {
    static INITIAL: OnceLock<u64> = OnceLock::new();
    *INITIAL.get_or_init(|| {
        std::env::var("MIWAKE_LIMIT_PIXELS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_MAX_PIXELS)
    })
}

/// 1 画像の画素数の上限。`MIWAKE_LIMIT_PIXELS` か [`set_max_pixels`] で変えられる。
pub fn max_pixels() -> u64 {
    match MAX_PIXELS.load(Ordering::Relaxed) {
        0 => initial(),
        v => v,
    }
}

/// 1 画像の画素数の上限を変える。0 を渡すと既定 (環境変数か 2^28) に戻す。
pub fn set_max_pixels(limit: u64) {
    MAX_PIXELS.store(limit, Ordering::Relaxed);
}

/// 幅と高さが上限の中にあることを確かめる。
pub fn check_dimensions(width: u32, height: u32) -> Result<()> {
    if width == 0 || height == 0 {
        return Err(Error::invalid(format!(
            "image dimensions must be positive (got {width}x{height})"
        )));
    }
    let pixels = width as u64 * height as u64;
    let limit = max_pixels();
    if pixels > limit {
        return Err(Error::LimitExceeded(format!(
            "image of {width}x{height} = {pixels} pixels exceeds the limit of {limit} pixels"
        )));
    }
    Ok(())
}
