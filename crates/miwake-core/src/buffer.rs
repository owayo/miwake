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
            b.len = len;
            b.as_padded_mut().fill(0);
            return b;
        }
        let blocks = vec![Block([0; 64]); (len + PAD).div_ceil(64)];
        AlignedBytes { blocks, len }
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
            assert!(again.as_slice().iter().all(|&v| v == 0));
        }
    }
}
