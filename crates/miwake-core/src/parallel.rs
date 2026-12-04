//! 専用のスレッドプール。最初に必要になったときに作る。
//!
//! 数は既定で論理コア数。`MIWAKE_THREADS` か [`set_threads`] で変えられる。
//! `fork` の後の子プロセスでは、プールを作り直す (Ruby の Puma や Python の multiprocessing)。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use rayon::ThreadPool;

use crate::{Error, Result};

struct State {
    pool: Option<Arc<ThreadPool>>,
    pid: u32,
    threads: usize,
}

static REQUESTED: AtomicUsize = AtomicUsize::new(0);

fn state() -> &'static Mutex<State> {
    static STATE: OnceLock<Mutex<State>> = OnceLock::new();
    STATE.get_or_init(|| {
        Mutex::new(State {
            pool: None,
            pid: 0,
            threads: 0,
        })
    })
}

fn default_threads() -> usize {
    static DEFAULT: OnceLock<usize> = OnceLock::new();
    *DEFAULT.get_or_init(|| {
        std::env::var("MIWAKE_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
    })
}

/// 使うスレッドの数。
pub fn threads() -> usize {
    match REQUESTED.load(Ordering::Relaxed) {
        0 => default_threads(),
        n => n,
    }
}

/// スレッドの数を変える。0 で既定に戻す。次の処理から効く。
pub fn set_threads(n: usize) -> Result<()> {
    if n > 4096 {
        return Err(Error::invalid(format!("too many threads: {n}")));
    }
    REQUESTED.store(n, Ordering::Relaxed);
    Ok(())
}

/// プールを返す。スレッドの数が変わったときと、fork の後は作り直す。
pub fn pool() -> Arc<ThreadPool> {
    let want = threads();
    let pid = std::process::id();
    let mut st = match state().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    if let Some(p) = &st.pool
        && st.pid == pid
        && st.threads == want
    {
        return Arc::clone(p);
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(want)
        .thread_name(|i| format!("miwake-{i}"))
        .build()
        .map(Arc::new)
        .unwrap_or_else(|_| {
            Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .build()
                    .expect("failed to build a single-thread pool"),
            )
        });
    // fork の後は、親のプールのスレッドが子に無い。古い Arc は解放せずに捨てる
    // (Drop がいないスレッドを待たないように)
    if st.pid != pid
        && let Some(old) = st.pool.take()
    {
        std::mem::forget(old);
    }
    st.pool = Some(Arc::clone(&pool));
    st.pid = pid;
    st.threads = want;
    pool
}

/// `op` をプールの中で実行する。すでにプールのスレッドの上なら、そのまま実行する。
pub fn install<R: Send>(op: impl FnOnce() -> R + Send) -> R {
    if rayon::current_thread_index().is_some() {
        return op();
    }
    pool().install(op)
}
