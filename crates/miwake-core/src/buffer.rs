use std::sync::{Mutex, OnceLock};

/// 64 バイトの塊。`Vec<Block>` の先頭は 64 バイト境界にそろう。
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Block([u8; 64]);

/// 末尾に足す余白。
const PAD: usize = 64;

/// これより小さいバッファはプールに入れない (OS から取り直しても安い)。
const POOL_MIN_BYTES: usize = 64 * 1024;

/// 先頭が 64 バイト境界にそろい、末尾に 64 バイト以上の余白を持つ、0 で初期化したバイト列。
///
/// 解放するとプールに戻り、次の確保で再利用される。大きなバッファを毎回 OS から取り直すと、
/// ページフォールトの時間が処理そのものより長くなることがあるため。
pub struct AlignedBytes {
    blocks: Vec<Block>,
    len: usize,
}

impl AlignedBytes {
    /// 0 で埋めた `len` バイトを確保する。
    pub fn zeroed(len: usize) -> AlignedBytes {
        if let Some(mut b) = pool_take(len) {
            b.as_padded_mut().fill(0);
            return b;
        }
        Self::new_zeroed(len)
    }

    fn new_zeroed(len: usize) -> AlignedBytes {
        let blocks = vec![Block([0; 64]); (len + PAD).div_ceil(64)];
        AlignedBytes { blocks, len }
    }

    /// 画像の全行を詰めてコピーする。プールにある初期化済みの領域は、画素を
    /// 0 で埋めずに上書きする。新規に確保するときは従来どおり 0 で初期化する。
    pub(crate) fn copy_rows(src: &[u8], stride: usize, row_bytes: usize, height: usize) -> Self {
        let len = row_bytes
            .checked_mul(height)
            .expect("every image fits in an owned buffer");
        let mut bytes = pool_take(len).unwrap_or_else(|| Self::new_zeroed(len));
        bytes.overwrite_rows(src, stride, row_bytes);
        bytes
    }

    fn overwrite_rows(&mut self, src: &[u8], stride: usize, row_bytes: usize) {
        let len = self.len;
        let (pixels, padding) = self.as_padded_mut().split_at_mut(len);
        // 出力の全行を必ず埋める。最後の入力行の後ろに余白があるとは限らない。
        for (y, dst) in pixels.chunks_mut(row_bytes).enumerate() {
            let start = y * stride;
            dst.copy_from_slice(&src[start..start + row_bytes]);
        }
        padding.fill(0);
    }

    /// 長さ (バイト)。余白は含まない。
    pub fn len(&self) -> usize {
        self.len
    }

    /// 長さが 0 かどうか。
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// 確保している大きさ (バイト)。余白を含む。
    pub fn capacity(&self) -> usize {
        self.blocks.len() * 64
    }

    /// 中身。
    pub fn as_slice(&self) -> &[u8] {
        &self.as_padded()[..self.len]
    }

    /// 中身 (書き込み用)。
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        let len = self.len;
        &mut self.as_padded_mut()[..len]
    }

    fn as_padded(&self) -> &[u8] {
        // SAFETY: Block は [u8; 64] だけを持つ repr(C) の型で、余白なく並ぶ。
        // 長さは blocks.len() * 64 バイトで、すべて初期化済み。
        unsafe { std::slice::from_raw_parts(self.blocks.as_ptr().cast::<u8>(), self.capacity()) }
    }

    fn as_padded_mut(&mut self) -> &mut [u8] {
        let cap = self.capacity();
        // SAFETY: as_padded と同じ。&mut self から作るので、ほかの参照と重ならない。
        unsafe { std::slice::from_raw_parts_mut(self.blocks.as_mut_ptr().cast::<u8>(), cap) }
    }
}

impl Drop for AlignedBytes {
    fn drop(&mut self) {
        if self.capacity() >= POOL_MIN_BYTES {
            let blocks = std::mem::take(&mut self.blocks);
            pool_give(blocks);
        }
    }
}

/// Python や Ruby のオブジェクトなど、miwake の外が持つバッファ。
///
/// 実装は、`bytes` が返す範囲を、この値が生きている間は書き換えず、動かさないことを保証する。
pub trait ForeignBuffer: Send + Sync + 'static {
    /// 中身。呼ぶたびに同じ範囲を返す。
    fn bytes(&self) -> &[u8];
}

struct Pool {
    items: Vec<Vec<Block>>,
    total: usize,
}

fn pool() -> &'static Mutex<Pool> {
    static POOL: OnceLock<Mutex<Pool>> = OnceLock::new();
    POOL.get_or_init(|| {
        Mutex::new(Pool {
            items: Vec::new(),
            total: 0,
        })
    })
}

/// プールに持っておくバイト数の上限。`MIWAKE_POOL_MB` で変えられる (既定 256 MiB)。
pub(crate) fn pool_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("MIWAKE_POOL_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(256)
            .saturating_mul(1024 * 1024)
    })
}

fn pool_take(len: usize) -> Option<AlignedBytes> {
    let need = (len + PAD).div_ceil(64);
    if need * 64 < POOL_MIN_BYTES {
        return None;
    }
    // ロックが取れなければプールを使わない。fork の直後に、別のスレッドが持っていたロックで
    // 止まらないようにするため。
    let mut pool = pool().try_lock().ok()?;
    let idx = pool
        .items
        .iter()
        .position(|b| b.len() >= need && b.len() <= need * 2 + 64)?;
    let blocks = pool.items.swap_remove(idx);
    pool.total -= blocks.len() * 64;
    Some(AlignedBytes { blocks, len })
}

fn pool_give(blocks: Vec<Block>) {
    let bytes = blocks.len() * 64;
    let limit = pool_limit();
    if bytes > limit / 2 {
        return;
    }
    let Ok(mut pool) = pool().try_lock() else {
        return;
    };
    while pool.total + bytes > limit && !pool.items.is_empty() {
        let old = pool.items.remove(0);
        pool.total -= old.len() * 64;
    }
    pool.total += bytes;
    pool.items.push(blocks);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_and_zeroed() {
        for len in [0usize, 1, 63, 64, 65, 100_000, 300_000] {
            let mut b = AlignedBytes::zeroed(len);
            assert_eq!(b.len(), len);
            assert_eq!(b.as_slice().as_ptr() as usize % 64, 0);
            assert!(b.capacity() >= len + PAD);
            assert!(b.as_slice().iter().all(|&v| v == 0));
            b.as_mut_slice().fill(7);
            drop(b);
            // プールから戻ってきたものも 0 で埋まっている
            let again = AlignedBytes::zeroed(len);
            assert!(again.as_padded().iter().all(|&v| v == 0));
        }
    }

    #[test]
    fn copying_rows_replaces_old_pixels_and_clears_all_spare_blocks() {
        let row_bytes = 257;
        let stride = row_bytes + 5;
        let len = row_bytes * 257;
        let mut src = vec![0; len + 256 * 5];
        for (y, row) in src.chunks_mut(stride).enumerate() {
            row[..row_bytes].fill((y % 251) as u8);
        }
        // 大きな画像に使った領域を pool_take が短い len で返した状態を再現する。
        // プールの設定や、ほかの試験による取り出しに依存しない。
        for extra in [0, 1, 500] {
            let mut bytes = AlignedBytes {
                blocks: vec![Block([0xff; 64]); (len + PAD).div_ceil(64) + extra],
                len,
            };
            bytes.overwrite_rows(&src, stride, row_bytes);
            for (y, row) in bytes.as_slice().chunks(row_bytes).enumerate() {
                assert!(row.iter().all(|&v| v == (y % 251) as u8));
            }
            assert!(bytes.as_padded()[len..].iter().all(|&v| v == 0));
        }
    }
}
