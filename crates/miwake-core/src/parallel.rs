//! 専用のスレッドプールと、直列と並列を切り替える補助関数。
//!
//! プールは最初に必要になったときに作る。スレッドの数は既定で論理コア数。`MIWAKE_THREADS` か
//! [`set_threads`] で変えられる。`fork` の後の子プロセスでは、プールを作り直す (Ruby の Puma や
//! Python の multiprocessing)。
//!
//! 補助関数 ([`for_each_chunk_mut`] など) は、呼び出しごとの [`Parallelism`] に従う。
//! [`Parallelism::Auto`] ならプールの中で並列に (Rayon のプールのスレッドの上から呼んだときは
//! そのプールで) 処理し、[`Parallelism::Serial`] なら呼んだスレッドだけで番号の順に処理する。
//! `Serial` はプールを作らず、プールにも入らず、Rayon の並列のイテレータも使わない。
//! 仕事が 1 つ以下なら、`Auto` でもプールに入らずに呼んだスレッドで処理する ([`try_map_gated`] は、
//! 項目の数が始める前には分からないので、項目が 1 つでもプールの中で処理する)。
//!
//! 仕事の切り方 (切れ端の長さ、番号や項目の数) は呼び出し側が決め、`Parallelism` では変わらない。
//! 各部分の結果が切り方だけで決まるようにすれば、成功したときの結果はどちらでも同じになる。
//! 中断と期限は補助関数では確かめないので、`f` の中で [`crate::Execution::check`] を呼ぶ。
//!
//! プールは 1 つなので、外からの呼び出しが重なると、後の呼び出しは手が空くまで待つ。長く待つと困る処理の
//! ために、待つ間も中断と期限を確かめる [`install_checked`] と、呼んだスレッドが待たずに自分で始める
//! [`assist`] がある。

use std::any::Any;
use std::ops::Deref;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Duration;

use rayon::ThreadPool;
use rayon::prelude::*;

use crate::{Error, Execution, Parallelism, Result};

/// プールの順番を待つ間に、中断と期限を確かめる間隔 ([`install_checked`])。
const WAIT: Duration = Duration::from_millis(10);

struct State {
    pool: Option<Arc<ThreadPool>>,
    /// `pool` を外から使っている呼び出しの数 ([`Visit`])。
    visits: Arc<AtomicUsize>,
    pid: u32,
    threads: usize,
}

/// スレッドの数の上限。[`set_threads`] はこれを超える数をエラーにし、`MIWAKE_THREADS` の値が
/// これを超えるときは既定の数を使う。
pub const MAX_THREADS: usize = 4096;

static REQUESTED: AtomicUsize = AtomicUsize::new(0);

fn state() -> &'static Mutex<State> {
    static STATE: OnceLock<Mutex<State>> = OnceLock::new();
    STATE.get_or_init(|| {
        Mutex::new(State {
            pool: None,
            visits: Arc::default(),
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
            .and_then(|v| parse_threads(&v))
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map_or(1, |n| n.get())
                    .min(MAX_THREADS)
            })
    })
}

/// `MIWAKE_THREADS` の値を読む。1〜[`MAX_THREADS`] の整数でなければ `None` (既定の数を使う)。
fn parse_threads(v: &str) -> Option<usize> {
    v.trim()
        .parse::<usize>()
        .ok()
        .filter(|n| (1..=MAX_THREADS).contains(n))
}

/// 使うスレッドの数。
pub fn threads() -> usize {
    match REQUESTED.load(Ordering::Relaxed) {
        0 => default_threads(),
        n => n,
    }
}

/// スレッドの数を変える。0 で既定に戻す。次の処理から効く。[`MAX_THREADS`] を超える数はエラー。
///
/// プロセス全体の設定なので、同時に走るほかの呼び出しにも効く。1 つの呼び出しだけを直列にするには
/// [`Parallelism::Serial`] を使う。
pub fn set_threads(n: usize) -> Result<()> {
    if n > MAX_THREADS {
        return Err(Error::invalid(format!(
            "too many threads: {n} (the limit is {MAX_THREADS})"
        )));
    }
    REQUESTED.store(n, Ordering::Relaxed);
    Ok(())
}

/// プールを返す。スレッドの数が変わったときと、fork の後は作り直す。
pub fn pool() -> Arc<ThreadPool> {
    current().0
}

/// プールと、それを外から使っている呼び出しの数。
fn current() -> (Arc<ThreadPool>, Arc<AtomicUsize>) {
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
        return (Arc::clone(p), Arc::clone(&st.visits));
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
    st.visits = Arc::default();
    st.pid = pid;
    st.threads = want;
    (pool, Arc::clone(&st.visits))
}

/// 外からの呼び出しが、プールの順番を待つか、プールで処理している間の印。
struct Visit(Arc<AtomicUsize>);

impl Visit {
    fn enter(visits: Arc<AtomicUsize>) -> Visit {
        visits.fetch_add(1, Ordering::Relaxed);
        Visit(visits)
    }
}

impl Drop for Visit {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// ほかの呼び出しが使っていないプール ([`idle_pool`])。持っている間は、使用中に数える。
pub struct IdlePool {
    pool: Arc<ThreadPool>,
    _visit: Visit,
}

impl Deref for IdlePool {
    type Target = ThreadPool;

    fn deref(&self) -> &ThreadPool {
        &self.pool
    }
}

/// 外からのどの呼び出しも使っていなければ、プールを返す。
///
/// 使用中のプールに積んだ仕事は、いまの計算の手が空くまで始まらない。待たずに始めたい呼び出しが、
/// プールと別のスレッドのどちらで始めるかを決めるのに使う。
pub fn idle_pool() -> Option<IdlePool> {
    let (pool, visits) = current();
    visits
        .compare_exchange(0, 1, Ordering::Relaxed, Ordering::Relaxed)
        .ok()?;
    Some(IdlePool {
        pool,
        _visit: Visit(visits),
    })
}

/// `op` をプールの中で実行する。すでに Rayon のプール (miwake のものでも、呼び出し側のものでも) の
/// スレッドの上なら、そのまま実行する。
///
/// [`install_with`] に [`Parallelism::Auto`] を渡したものと同じ。
pub fn install<R: Send>(op: impl FnOnce() -> R + Send) -> R {
    // 試験では、プールの上かどうかを見る前に数える (誤ってここを通ったことを見逃さないように)
    #[cfg(test)]
    tests::count_install();
    if rayon::current_thread_index().is_some() {
        return op();
    }
    let (pool, visits) = current();
    let _visit = Visit::enter(visits);
    pool.install(op)
}

/// `op` を `parallelism` に従って実行する。
///
/// `Auto` なら [`install`] と同じくプールの中で、`Serial` なら呼んだスレッドでそのまま実行する。
/// 補助関数をいくつも続けて呼ぶ処理を包むと、プールへ仕事を渡すのが 1 回で済む。
pub fn install_with<R: Send>(parallelism: Parallelism, op: impl FnOnce() -> R + Send) -> R {
    match parallelism {
        Parallelism::Auto => install(op),
        Parallelism::Serial => op(),
    }
}

/// [`install_with`] と同じ。ただし、プールの順番を待つ間も `execution` の中断と期限を確かめ、`op` が
/// 始まる前に止まれば、`op` を呼ばずにそのエラーを返す。
///
/// 始まった後の中断と期限は、`op` の中で確かめる。並列は `parallelism` に従い、`execution` の値は見ない。
pub fn install_checked<R: Send>(
    parallelism: Parallelism,
    execution: &Execution,
    op: impl FnOnce() -> R + Send,
) -> Result<R> {
    let endless = execution.cancel.is_none() && execution.deadline.is_none();
    if parallelism == Parallelism::Serial || endless || rayon::current_thread_index().is_some() {
        return Ok(install_with(parallelism, op));
    }
    #[cfg(test)]
    tests::count_install();
    let op = Mutex::new(Some(op));
    let result = Mutex::new(None);
    let work = || {
        // 錠を持ったまま呼ばないように、取り出してから呼ぶ
        let op = lock(&op).take();
        if let Some(op) = op {
            let value = op();
            *lock(&result) = Some(value);
        }
    };
    let (pool, visits) = current();
    let _visit = Visit::enter(visits);
    // SAFETY: `work` は、`crew` を捨てて受け付けを閉めた後まで生きている (先に宣言した)。
    let crew = unsafe { OpenCrew::new(&work, 1, Some(&pool)) };
    crew.wait(|| execution.check())?;
    crew.finish();
    let result = lock(&result).take();
    result.ok_or_else(|| Error::internal("the pool dropped a job"))
}

/// `work` をこのスレッドで呼び、プールの手の空いたスレッド (`helpers` 個まで) からも同時に呼ぶ。
///
/// `work` は、共有の列から仕事を 1 つずつ取って処理し、無くなったら戻る形にする。このスレッドは順番を
/// 待たずに始めるので、プールがほかの計算でふさがっていても仕事が進み、中断と期限にもすぐ応じられる。
/// 手が空いたスレッドは、来た時点から加わる。このスレッドの `work` が戻ったら、まだ来ていない手伝いは
/// 断り、来た手伝いが終わるのを待って戻る。
///
/// 手伝いが何人来るか、どの仕事をどのスレッドが取るかは決まっていない。Rayon のプールのスレッドの上から
/// 呼んだときは、そのプールのスレッドが手伝う。
///
/// `work` の中でパニックしたら、来た手伝いが終わるのを待ってから、呼び出し側へ伝える。
pub fn assist(helpers: usize, work: impl Fn() + Sync) {
    if helpers == 0 {
        return work();
    }
    let outside = rayon::current_thread_index().is_none().then(|| {
        let (pool, visits) = current();
        (pool, Visit::enter(visits))
    });
    let pool = outside.as_ref().map(|(pool, _)| &**pool);
    // SAFETY: `work` は、`crew` を捨てて受け付けを閉めた後まで生きている (引数)。
    let crew = unsafe { OpenCrew::new(&work, helpers, pool) };
    work();
    crew.finish();
}

/// プールのスレッドに、呼び出し側のスタックにある関数を手伝ってもらう受け付け。
///
/// 頼んだ手伝いは、プールの順番が来てから始まる。呼び出し側の用が先に済めば、受け付けを閉めて戻る。
/// 閉めた後に順番が来た手伝いは、関数を呼ばずに終わる。
struct Crew {
    state: Mutex<CrewState>,
    /// 手伝いが 1 人終わるたびに知らせる。
    changed: Condvar,
    /// 呼び出し側の関数。使えるのは、受け付けが開いている間と、始めた手伝いが終わるまで。
    work: *const (dyn Fn() + Sync),
}

struct CrewState {
    open: bool,
    /// これから頼む手伝いの数。
    left: usize,
    /// `work` を呼んでいる手伝いの数。
    running: usize,
    /// `work` を呼び終えた手伝いの数。
    finished: usize,
    /// 最初に見たパニック。
    panic: Option<Box<dyn Any + Send>>,
}

// SAFETY: `work` は `Sync` な関数を指し、共有の参照としてだけ使う。残りは錠と条件変数。
unsafe impl Send for Crew {}
// SAFETY: 同じ理由。
unsafe impl Sync for Crew {}

impl Crew {
    /// 手伝いを 1 人頼む。プールの外からは `pool` に、プールのスレッドの上ではそのプールに積む。
    fn call(self: &Arc<Crew>, pool: Option<&ThreadPool>) {
        let crew = Arc::clone(self);
        let job = move || crew.help();
        match pool {
            Some(pool) => pool.spawn(job),
            None => rayon::spawn(job),
        }
    }

    /// 順番が来た手伝い。まだ頼んでいない分があれば、2 人ずつ呼んでから始める。
    fn help(self: &Arc<Crew>) {
        let more = {
            let mut state = lock(&self.state);
            if !state.open {
                return;
            }
            state.running += 1;
            let more = state.left.min(2);
            state.left -= more;
            more
        };
        for _ in 0..more {
            self.call(None);
        }
        let done = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: 受け付けが開いている間に `running` に数えたので、呼び出し側は、これが終わるまで
            // [`Crew::close`] で待つ。それまで `work` は生きている。
            unsafe { (*self.work)() }
        }));
        let mut state = lock(&self.state);
        state.running -= 1;
        state.finished += 1;
        if let Err(panic) = done {
            state.panic.get_or_insert(panic);
        }
        self.changed.notify_all();
    }

    /// 受け付けを閉め、始めた手伝いが終わるのを待つ。手伝いがパニックしていれば、その中身を返す。
    fn close(&self) -> Option<Box<dyn Any + Send>> {
        let mut state = lock(&self.state);
        state.open = false;
        while state.running > 0 {
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        state.panic.take()
    }
}

/// 開いている受け付け。捨てるとき (パニックで抜けるときも) に閉める。
struct OpenCrew(Arc<Crew>);

impl OpenCrew {
    /// 受け付けを開け、`helpers` 人 (1 以上) までのうち、最初の 1 人を頼む。
    ///
    /// # Safety
    ///
    /// 返した値を捨て終わるまで、`work` が生きていること。
    unsafe fn new(work: &(dyn Fn() + Sync), helpers: usize, pool: Option<&ThreadPool>) -> OpenCrew {
        // SAFETY: 参照の生存期間だけを消す。生きている間だけ使うことは、呼び出し側が守る。
        let work =
            unsafe { std::mem::transmute::<&(dyn Fn() + Sync), &'static (dyn Fn() + Sync)>(work) };
        let crew = Arc::new(Crew {
            state: Mutex::new(CrewState {
                open: true,
                left: helpers - 1,
                running: 0,
                finished: 0,
                panic: None,
            }),
            changed: Condvar::new(),
            work,
        });
        crew.call(pool);
        OpenCrew(crew)
    }

    /// 手伝いが 1 人終わるのを待つ。始まる前に `stop` が失敗したら、受け付けを閉めてその失敗を返す。
    fn wait(&self, stop: impl Fn() -> Result<()>) -> Result<()> {
        let mut state = lock(&self.0.state);
        while state.finished == 0 {
            if state.running == 0
                && let Err(error) = stop()
            {
                state.open = false;
                return Err(error);
            }
            (state, _) = self
                .0
                .changed
                .wait_timeout(state, WAIT)
                .unwrap_or_else(PoisonError::into_inner);
        }
        Ok(())
    }

    /// 受け付けを閉め、始めた手伝いが終わるのを待つ。手伝いのパニックは、ここで続ける。
    fn finish(self) {
        if let Some(panic) = self.0.close() {
            resume_unwind(panic);
        }
    }
}

impl Drop for OpenCrew {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// ここで `parallelism` を渡して補助関数を呼んだときに、仕事を分けるスレッドの数の目安。
///
/// `Serial` は 1。`Auto` は、Rayon のプールのスレッドの上ならそのプールのスレッドの数、そうでなければ
/// [`threads`] (プールは作らない。プールを作れずに 1 スレッドにしたときは実際の数とずれる)。
/// 仕事の分け方を決めるのにだけ使い、分け方で結果が変わらないようにすること。
pub fn thread_count_hint(parallelism: Parallelism) -> usize {
    match parallelism {
        Parallelism::Serial => 1,
        Parallelism::Auto if rayon::current_thread_index().is_some() => {
            rayon::current_num_threads()
        }
        Parallelism::Auto => threads(),
    }
}

/// `data` を先頭から `chunk_len` 要素ずつの切れ端に分け (最後の切れ端は短くてよい)、
/// `f(切れ端の番号, 切れ端)` を呼ぶ。
///
/// `Serial` か、切れ端が 1 つ以下なら、呼んだスレッドで番号の順に呼ぶ。`data` が空なら呼ばない。
///
/// # Panics
///
/// `chunk_len` が 0 のとき (`data` が空でも)。
pub fn for_each_chunk_mut<T: Send>(
    parallelism: Parallelism,
    data: &mut [T],
    chunk_len: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    assert!(chunk_len > 0, "chunk_len must be positive");
    if parallelism == Parallelism::Serial || data.len() <= chunk_len {
        for (i, chunk) in data.chunks_mut(chunk_len).enumerate() {
            f(i, chunk);
        }
    } else {
        install(|| {
            data.par_chunks_mut(chunk_len)
                .enumerate()
                .for_each(|(i, chunk)| f(i, chunk));
        });
    }
}

/// [`for_each_chunk_mut`] の、`f` が失敗しうる形。
///
/// `Serial` では最初に失敗した切れ端のエラーを返し、残りは呼ばない。並列では、失敗を見たら
/// まだ始めていない切れ端を呼ばずに、どれかのエラーを返す (どれを返すかは決まっていない)。
///
/// # Panics
///
/// `chunk_len` が 0 のとき (`data` が空でも)。
pub fn try_for_each_chunk_mut<T: Send>(
    parallelism: Parallelism,
    data: &mut [T],
    chunk_len: usize,
    f: impl Fn(usize, &mut [T]) -> Result<()> + Sync,
) -> Result<()> {
    assert!(chunk_len > 0, "chunk_len must be positive");
    if parallelism == Parallelism::Serial || data.len() <= chunk_len {
        data.chunks_mut(chunk_len)
            .enumerate()
            .try_for_each(|(i, chunk)| f(i, chunk))
    } else {
        install(|| {
            data.par_chunks_mut(chunk_len)
                .enumerate()
                .try_for_each(|(i, chunk)| f(i, chunk))
        })
    }
}

/// `0..n` の各番号で `f` を呼ぶ。失敗の扱いは [`try_for_each_chunk_mut`] と同じ。
///
/// `Serial` か、`n` が 1 以下なら、呼んだスレッドで番号の順に呼ぶ。
pub fn try_for_each_index(
    parallelism: Parallelism,
    n: usize,
    f: impl Fn(usize) -> Result<()> + Sync,
) -> Result<()> {
    if parallelism == Parallelism::Serial || n <= 1 {
        (0..n).try_for_each(f)
    } else {
        install(|| (0..n).into_par_iter().try_for_each(&f))
    }
}

/// `items` の各項目で `f(作業領域, 項目)` を呼び、結果を項目の順に並べて返す。失敗の扱いは
/// [`try_for_each_chunk_mut`] と同じで、失敗したときはそれまでの結果を捨てる。
///
/// 項目は値で渡すので、番号 (`0..n`) のほか、項目ごとの可変の領域 (`slice.iter_mut()` や、それを
/// `zip` した列) も渡せる。`Serial` なら、呼んだスレッドで項目を 1 つずつ取り出して順に呼び、
/// 失敗したら残りは取り出さない。`Auto` なら、呼んだスレッドで項目をすべて取り出して集めてから、
/// 2 つ以上あれば並列に呼ぶ (1 つ以下なら呼んだスレッドで)。項目の取り出し方が `f` の進み方に
/// よらないようにすること。
///
/// 作業領域は `init` で作り、続けて処理する項目の間で使い回す。いくつ作るか、どの項目の間で
/// 使い回すかは決まっていないので、結果が作業領域の前の中身によらないようにすること。呼んだ
/// スレッドで処理するときは作業領域を 1 つだけ作る (項目が無ければ作らず、空の列を返す)。
pub fn try_map_collect<T: Send, S, A: Send>(
    parallelism: Parallelism,
    items: impl IntoIterator<Item = T>,
    init: impl Fn() -> S + Sync,
    f: impl Fn(&mut S, T) -> Result<A> + Sync,
) -> Result<Vec<A>> {
    match parallelism {
        Parallelism::Serial => map_in_order(items.into_iter(), &init, &f),
        Parallelism::Auto => {
            let items: Vec<T> = items.into_iter().collect();
            if items.len() <= 1 {
                map_in_order(items.into_iter(), &init, &f)
            } else {
                install(|| {
                    items
                        .into_par_iter()
                        .map_init(&init, |scratch, item| f(scratch, item))
                        .collect()
                })
            }
        }
    }
}

/// [`try_map_collect`] を呼んだスレッドで順に行う。作業領域は最初の項目で 1 つだけ作る。
fn map_in_order<T, S, A>(
    items: impl Iterator<Item = T>,
    init: impl Fn() -> S,
    f: impl Fn(&mut S, T) -> Result<A>,
) -> Result<Vec<A>> {
    let mut scratch = None;
    items
        .map(|item| f(scratch.get_or_insert_with(&init), item))
        .collect()
}

/// 同時に処理する項目を決める門。[`try_map_gated`] が、項目を始める前と、終えた後に呼ぶ。
///
/// 項目ごとに使うメモリが違い、同時に抱える量を抑えたい処理で使う (文字認識の行など)。門は、処理中の
/// 項目の数や大きさを自分で数え、次の項目を始めてよいかを答える。
pub trait Gate {
    /// 処理する項目。
    type Item: Send;
    /// 始めた項目の札。処理を終えたときに [`Gate::finish`] に返される (項目の大きさなど、門が数えて
    /// いた量を戻すのに使う)。
    type Ticket: Send;

    /// 次の項目を、いま始めてよければ取り出す。処理中の項目が終わるのを待つときと、残りが無いときは
    /// `None`。
    ///
    /// 処理中の項目が無いときは、残りがあれば必ず返すこと (返さなければ、残りの項目は処理されない)。
    fn start(&mut self) -> Option<(Self::Item, Self::Ticket)>;

    /// 処理を終えた (成功でも失敗でも) 項目の札を受け取る。
    fn finish(&mut self, ticket: Self::Ticket);
}

/// 門 `gate` が始めてよいと答えた項目を `f` で処理し、結果を、門が項目を出した順に並べて返す。
///
/// 項目を 1 つ終えるたびに、門に札を返して、次に始められる項目を聞く。項目を組に分けて組ごとに
/// 待つのと違い、同時に処理する量を門の上限に保ったまま、手の空いたスレッドがすぐ次の項目を始める。
/// 門の呼び出し ([`Gate::start`] と [`Gate::finish`]) は、1 つずつ順に行う。`Auto` では、門が出した
/// 項目について `f` を呼ぶ順は決まっていない (結果の順は、門が出した順)。
///
/// `Serial` なら、呼んだスレッドで、項目を 1 つずつ始めて終える。失敗したら、残りは始めない。`Auto`
/// では、失敗を見たら新しい項目を始めず、処理中の項目が終わってから、最初に見たエラーを返す
/// (失敗したときは、それまでの結果を捨てる)。項目が 1 つも無ければ、プールに入らずに空の列を返す。
/// 項目が 1 つだけでも、`Auto` ではプールの中で処理する (残りの数は、始めてみるまで分からない)。
///
/// 結果を `Serial` と同じにするには、項目ごとの `f` の結果が、ほかの項目の進み方によらないこと。
pub fn try_map_gated<G, A>(
    parallelism: Parallelism,
    mut gate: G,
    f: impl Fn(G::Item) -> Result<A> + Sync,
) -> Result<Vec<A>>
where
    G: Gate + Send,
    A: Send,
{
    if parallelism == Parallelism::Serial {
        let mut results = Vec::new();
        while let Some((item, ticket)) = gate.start() {
            let result = f(item);
            gate.finish(ticket);
            results.push(result?);
        }
        return Ok(results);
    }
    // 最初の項目は呼んだスレッドで取り出す (項目が無ければ、プールに入らない)
    let Some(first) = gate.start() else {
        return Ok(Vec::new());
    };
    let shared = Mutex::new(Gated {
        gate,
        results: vec![None],
        error: None,
    });
    install(|| {
        rayon::scope(|scope| {
            let (item, ticket) = first;
            run_gated(scope, &shared, &f, 0, item, ticket);
            admit(scope, &shared, &f);
        });
    });
    let done = shared.into_inner().unwrap_or_else(PoisonError::into_inner);
    match done.error {
        Some(error) => Err(error),
        None => done
            .results
            .into_iter()
            .map(|result| result.ok_or_else(|| Error::internal("a started item did not finish")))
            .collect(),
    }
}

/// [`try_map_gated`] の、スレッドの間で分け合う状態。
struct Gated<G, A> {
    gate: G,
    /// 始めた順の結果 (終わるまで `None`)。
    results: Vec<Option<A>>,
    /// 最初に見た失敗。
    error: Option<Error>,
}

/// 状態の錠を取る。渡された関数は錠の外で呼ぶので、錠を持ったままパニックするのは門 ([`Gate`]) だけ。
/// そのときも状態をそのまま使う (パニックは、処理中の項目が終わった後に呼び出し側へ伝わる)。
fn lock<T>(shared: &Mutex<T>) -> MutexGuard<'_, T> {
    shared.lock().unwrap_or_else(PoisonError::into_inner)
}

/// 門が許す項目を、許さなくなるまで始める (失敗を見た後は始めない)。
fn admit<'scope, G, A, F>(
    scope: &rayon::Scope<'scope>,
    shared: &'scope Mutex<Gated<G, A>>,
    f: &'scope F,
) where
    G: Gate + Send,
    A: Send,
    F: Fn(G::Item) -> Result<A> + Sync,
{
    loop {
        let (index, item, ticket) = {
            let mut state = lock(shared);
            if state.error.is_some() {
                return;
            }
            let Some((item, ticket)) = state.gate.start() else {
                return;
            };
            state.results.push(None);
            (state.results.len() - 1, item, ticket)
        };
        run_gated(scope, shared, f, index, item, ticket);
    }
}

/// `index` 番目に始めた項目を、プールの仕事にする。終わったら、門に札を返して結果を置き、次に
/// 始められる項目を始める。
fn run_gated<'scope, G, A, F>(
    scope: &rayon::Scope<'scope>,
    shared: &'scope Mutex<Gated<G, A>>,
    f: &'scope F,
    index: usize,
    item: G::Item,
    ticket: G::Ticket,
) where
    G: Gate + Send,
    A: Send,
    F: Fn(G::Item) -> Result<A> + Sync,
{
    scope.spawn(move |scope| {
        let result = f(item);
        {
            let mut state = lock(shared);
            state.gate.finish(ticket);
            match result {
                Ok(value) => state.results[index] = Some(value),
                Err(error) => {
                    state.error.get_or_insert(error);
                }
            }
        }
        admit(scope, shared, f);
    });
}

/// `0..n` の番号を `step(途中の値, 番号)` で畳み込む。失敗の扱いは [`try_for_each_chunk_mut`] と同じ。
///
/// `Serial` か、`n` が 1 以下なら、`init()` の値に番号の順に畳み込む (`n` が 0 なら `init()` を返す)。
/// 並列では、番号の列を連続した区間に分けて区間ごとに `init()` の値へ畳み込み、隣り合う区間の値を
/// 入力の順に `merge(前, 後)` でまとめる。区間の区切り方と、まとめる順の括弧の付け方は決まっていない。
/// 結果を `Serial` と同じにするには、隣り合う区間 `x`、`y` について「`x` に続けて `y` を畳み込んだ
/// 値」と「`merge(x を畳み込んだ値, y を畳み込んだ値)`」が同じになり、空の区間の値が `init()` で
/// あること (度数を数えて足す、最小・最大を取るなど)。
pub fn try_fold_reduce<A: Send>(
    parallelism: Parallelism,
    n: usize,
    init: impl Fn() -> A + Sync,
    step: impl Fn(&mut A, usize) -> Result<()> + Sync,
    merge: impl Fn(A, A) -> A + Sync,
) -> Result<A> {
    if parallelism == Parallelism::Serial || n <= 1 {
        let mut acc = init();
        for i in 0..n {
            step(&mut acc, i)?;
        }
        Ok(acc)
    } else {
        install(|| {
            (0..n)
                .into_par_iter()
                .try_fold(&init, |mut acc, i| {
                    step(&mut acc, i)?;
                    Ok(acc)
                })
                .try_reduce(&init, |a, b| Ok(merge(a, b)))
        })
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicBool, AtomicU64};
    use std::sync::{Barrier, Mutex, mpsc};
    use std::thread::{self, ThreadId};
    use std::time::Instant;

    use super::*;
    use crate::{Cancel, ErrorKind};

    thread_local! {
        /// このスレッドから [`install`] に入った回数 (試験用)。
        static INSTALLS: Cell<usize> = const { Cell::new(0) };
    }

    pub(super) fn count_install() {
        INSTALLS.with(|n| n.set(n.get() + 1));
    }

    /// `f` の間に、このスレッドから [`install`] に入った回数。
    fn installs_during<R>(f: impl FnOnce() -> R) -> (R, usize) {
        let before = INSTALLS.with(Cell::get);
        let r = f();
        (r, INSTALLS.with(Cell::get) - before)
    }

    #[test]
    fn thread_counts_are_bounded() {
        assert_eq!(parse_threads("8"), Some(8));
        assert_eq!(parse_threads(" 1 "), Some(1));
        assert_eq!(parse_threads("4096"), Some(MAX_THREADS));
        for bad in ["4097", "0", "-3", "", "many", "1e3"] {
            assert_eq!(parse_threads(bad), None, "{bad:?}");
        }
        assert!(set_threads(MAX_THREADS + 1).is_err());
    }

    /// プールのスレッドを全部ふさいだ状態。捨てると空ける。
    struct FullPool {
        release: Arc<(Mutex<bool>, Condvar)>,
        _turn: MutexGuard<'static, ()>,
    }

    /// プールのスレッドを全部ふさぐ。試験が失敗しても止まり続けないように、20 秒で空ける。
    fn fill_pool() -> FullPool {
        // 2 つの試験が同時にふさごうとすると、互いに残りのスレッドを待ち続けるので、順に行う
        static TURN: Mutex<()> = Mutex::new(());
        let turn = lock(&TURN);
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let (send, recv) = mpsc::channel();
        let pool = pool();
        for _ in 0..pool.current_num_threads() {
            let (release, send) = (Arc::clone(&release), send.clone());
            pool.spawn(move || {
                send.send(()).unwrap();
                let limit = Duration::from_secs(20);
                let released = lock(&release.0);
                drop(release.1.wait_timeout_while(released, limit, |r| !*r));
            });
        }
        for _ in 0..pool.current_num_threads() {
            recv.recv().unwrap();
        }
        FullPool {
            release,
            _turn: turn,
        }
    }

    impl Drop for FullPool {
        fn drop(&mut self) {
            *lock(&self.release.0) = true;
            self.release.1.notify_all();
        }
    }

    /// `done` が真になるまで待つ。10 秒で失敗にする。
    fn wait_until(done: impl Fn() -> bool) {
        let start = Instant::now();
        while !done() {
            assert!(start.elapsed() < Duration::from_secs(10), "timed out");
            thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn a_caller_that_works_itself_does_not_wait_for_a_full_pool() {
        let full = fill_pool();
        let start = Instant::now();
        let caller = thread::current().id();
        let (next, sum) = (AtomicUsize::new(0), AtomicUsize::new(0));
        assist(8, || {
            assert_eq!(thread::current().id(), caller);
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= 100 {
                    break;
                }
                sum.fetch_add(i, Ordering::Relaxed);
            }
        });
        assert_eq!(sum.into_inner(), 4950);
        assert!(start.elapsed() < Duration::from_secs(10));
        drop(full);
    }

    #[test]
    fn idle_threads_join_a_caller_that_works_itself() {
        let caller = thread::current().id();
        let (entered, left) = (AtomicUsize::new(0), AtomicUsize::new(0));
        assist(3, || {
            entered.fetch_add(1, Ordering::SeqCst);
            if thread::current().id() == caller {
                // 手伝いが来るまで終わらない
                wait_until(|| entered.load(Ordering::SeqCst) > 1);
            } else {
                thread::sleep(Duration::from_millis(20));
            }
            left.fetch_add(1, Ordering::SeqCst);
        });
        // 来た手伝いは、戻る前に全員終わっている
        assert_eq!(entered.into_inner(), left.into_inner());
        // 手伝いを頼まなければ、このスレッドだけで呼ぶ
        let calls = AtomicUsize::new(0);
        assist(0, || {
            assert_eq!(thread::current().id(), caller);
            calls.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(calls.into_inner(), 1);
    }

    #[test]
    fn a_panic_in_a_helper_reaches_the_caller() {
        let caller = thread::current().id();
        let entered = AtomicBool::new(false);
        let panic = catch_unwind(AssertUnwindSafe(|| {
            assist(1, || {
                if thread::current().id() == caller {
                    wait_until(|| entered.load(Ordering::SeqCst));
                } else {
                    entered.store(true, Ordering::SeqCst);
                    panic!("from a helper");
                }
            });
        }))
        .unwrap_err();
        assert_eq!(panic.downcast_ref::<&str>(), Some(&"from a helper"));
    }

    #[test]
    fn waiting_for_a_full_pool_ends_at_a_deadline_or_a_cancel() {
        let calls = AtomicUsize::new(0);
        let run = |execution: &Execution| {
            install_checked(Parallelism::Auto, execution, || {
                calls.fetch_add(1, Ordering::SeqCst)
            })
        };
        let full = fill_pool();
        let start = Instant::now();
        let late = Execution {
            deadline: Some(start + Duration::from_millis(30)),
            ..Execution::default()
        };
        assert_eq!(run(&late).unwrap_err().kind(), ErrorKind::TimeLimit);
        let cancel = Cancel::new();
        let stopped = Execution {
            cancel: Some(cancel.clone()),
            ..Execution::default()
        };
        thread::scope(|scope| {
            scope.spawn(|| {
                thread::sleep(Duration::from_millis(30));
                cancel.cancel();
            });
            assert_eq!(run(&stopped).unwrap_err().kind(), ErrorKind::Cancelled);
        });
        assert!(start.elapsed() < Duration::from_secs(10));
        // 直列なら、プールを待たずにこのスレッドで呼ぶ
        let live = Execution {
            deadline: Some(start + Duration::from_secs(600)),
            ..Execution::default()
        };
        let serial = install_checked(Parallelism::Serial, &live, || thread::current().id());
        assert_eq!(serial.unwrap(), thread::current().id());
        drop(full);
        // 断った仕事は、プールが空いた後も呼ばれない
        install(|| thread::sleep(Duration::from_millis(20)));
        assert_eq!(run(&live).unwrap(), 0);
        assert_eq!(calls.into_inner(), 1);
    }

    #[test]
    fn an_idle_pool_is_lent_to_one_caller() {
        // ほかの試験がプールを使い終わるのを待って借りる
        let lent = Cell::new(None);
        wait_until(|| {
            lent.set(idle_pool());
            let pool = lent.take();
            let got = pool.is_some();
            lent.set(pool);
            got
        });
        assert!(idle_pool().is_none());
        assert_eq!(lent.take().unwrap().install(|| 7), 7);
    }

    /// 畳み込みの試験の値。
    fn spread(i: usize) -> u64 {
        (i as u64 * 7919) % 1009
    }

    /// すべての補助関数を `parallelism` で呼び、結果を 1 列にまとめる。`f` を呼んだスレッドを
    /// `seen` に残す。
    fn run_every_helper(parallelism: Parallelism, seen: &Mutex<Vec<ThreadId>>) -> Vec<u64> {
        let note = || seen.lock().unwrap().push(thread::current().id());
        let mut out = Vec::new();

        out.push(install_with(parallelism, || {
            note();
            7
        }));

        let mut data: Vec<u64> = (0..1000).collect();
        for_each_chunk_mut(parallelism, &mut data, 7, |i, chunk| {
            note();
            for v in chunk {
                *v = *v * 3 + i as u64;
            }
        });
        out.extend_from_slice(&data);

        try_for_each_chunk_mut(parallelism, &mut data, 13, |i, chunk| {
            note();
            for v in chunk {
                *v ^= i as u64;
            }
            Ok(())
        })
        .unwrap();
        out.extend_from_slice(&data);

        let sum = AtomicU64::new(0);
        try_for_each_index(parallelism, 100, |i| {
            note();
            sum.fetch_add(i as u64 * i as u64, Ordering::Relaxed);
            Ok(())
        })
        .unwrap();
        out.push(sum.into_inner());

        let mapped = try_map_collect(
            parallelism,
            0..300,
            || vec![0u64; 4],
            |scratch, i: usize| {
                note();
                scratch.fill(i as u64);
                Ok(scratch.iter().sum::<u64>() + 1)
            },
        )
        .unwrap();
        out.extend(mapped);

        // 項目ごとの可変の領域を値で渡す (照合のタイルごとの出力の行のように)
        let mut rows = vec![0u64; 90];
        let sums = try_map_collect(
            parallelism,
            rows.chunks_mut(9).enumerate(),
            Vec::new,
            |scratch: &mut Vec<u64>, (i, row)| {
                note();
                scratch.clear();
                scratch.extend((0..row.len() as u64).map(|v| v * i as u64));
                row.copy_from_slice(scratch);
                Ok(scratch.iter().sum::<u64>())
            },
        )
        .unwrap();
        out.extend(sums);
        out.extend_from_slice(&rows);

        let (lo, hi, count) = try_fold_reduce(
            parallelism,
            500,
            || (u64::MAX, 0u64, 0u64),
            |acc, i| {
                note();
                let v = spread(i);
                *acc = (acc.0.min(v), acc.1.max(v), acc.2 + 1);
                Ok(())
            },
            |a, b| (a.0.min(b.0), a.1.max(b.1), a.2 + b.2),
        )
        .unwrap();
        out.extend([lo, hi, count]);
        out
    }

    #[test]
    fn serial_and_auto_give_the_same_results() {
        let seen = Mutex::new(Vec::new());
        let serial = run_every_helper(Parallelism::Serial, &seen);
        let auto = run_every_helper(Parallelism::Auto, &seen);
        assert_eq!(serial, auto);

        // 直列の素朴な計算と同じ
        let mut want = vec![7];
        let mut data: Vec<u64> = (0..1000).map(|v| v * 3 + v / 7).collect();
        want.extend_from_slice(&data);
        for (i, v) in data.iter_mut().enumerate() {
            *v ^= (i / 13) as u64;
        }
        want.extend_from_slice(&data);
        want.push((0..100u64).map(|i| i * i).sum());
        want.extend((0..300u64).map(|i| 4 * i + 1));
        want.extend((0..10u64).map(|i| 36 * i));
        want.extend((0..90u64).map(|j| j % 9 * (j / 9)));
        let values = || (0..500).map(spread);
        want.extend([
            values().min().unwrap(),
            values().max().unwrap(),
            values().count() as u64,
        ]);
        assert_eq!(serial, want);
    }

    /// 呼ばれてはいけない処理。
    fn never<T>(i: usize) -> T {
        panic!("called for {i}")
    }

    #[test]
    fn empty_work_calls_nothing() {
        for parallelism in [Parallelism::Serial, Parallelism::Auto] {
            let ((), installs) = installs_during(|| {
                for_each_chunk_mut(parallelism, &mut [0u8; 0], 3, |i, _| never(i));
                try_for_each_chunk_mut(parallelism, &mut [0u8; 0], 3, |i, _| never(i)).unwrap();
                try_for_each_index(parallelism, 0, never).unwrap();
                let mapped: Vec<u8> = try_map_collect(
                    parallelism,
                    0..0,
                    || -> u8 { panic!("the scratch was made") },
                    |_, i| never(i),
                )
                .unwrap();
                assert!(mapped.is_empty());
                let folded =
                    try_fold_reduce(parallelism, 0, || 5u8, |_, i| never(i), |_, _| 0).unwrap();
                assert_eq!(folded, 5);
            });
            // 仕事が無ければプールに入らない
            assert_eq!(installs, 0);
        }
    }

    #[test]
    fn a_failure_stops_the_work_and_is_returned() {
        for parallelism in [Parallelism::Serial, Parallelism::Auto] {
            let fail = |i: usize| -> Result<()> {
                if i == 3 {
                    Err(Error::Cancelled)
                } else {
                    Ok(())
                }
            };
            let mut data = vec![0u8; 100];
            let e = try_for_each_chunk_mut(parallelism, &mut data, 10, |i, _| fail(i));
            assert_eq!(e.unwrap_err().kind(), ErrorKind::Cancelled);
            let e = try_for_each_index(parallelism, 10, fail);
            assert_eq!(e.unwrap_err().kind(), ErrorKind::Cancelled);
            let e = try_map_collect(parallelism, 0..10, || (), |_, i| fail(i));
            assert_eq!(e.unwrap_err().kind(), ErrorKind::Cancelled);
            let e = try_fold_reduce(parallelism, 10, || (), |_, i| fail(i), |_, _| ());
            assert_eq!(e.unwrap_err().kind(), ErrorKind::Cancelled);
        }
        // 直列なら、失敗した後の番号は呼ばない
        let calls = AtomicU64::new(0);
        let e = try_for_each_index(Parallelism::Serial, 10, |i| {
            calls.fetch_add(1, Ordering::Relaxed);
            if i == 3 {
                Err(Error::TimeLimit)
            } else {
                Ok(())
            }
        });
        assert_eq!(e.unwrap_err().kind(), ErrorKind::TimeLimit);
        assert_eq!(calls.into_inner(), 4);
        // 直列なら、失敗した後の項目は取り出さない
        let mut pulled = 0;
        let e = try_map_collect(
            Parallelism::Serial,
            (0..10).inspect(|_| pulled += 1),
            || (),
            |_, i| {
                if i == 3 { Err(Error::Cancelled) } else { Ok(i) }
            },
        );
        assert_eq!(e.unwrap_err().kind(), ErrorKind::Cancelled);
        assert_eq!(pulled, 4);
    }

    #[test]
    fn serial_never_enters_a_pool_even_on_an_outside_pool() {
        let outside = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        outside.install(|| {
            let me = thread::current().id();
            let seen = Mutex::new(Vec::new());
            let (hint, installs) = installs_during(|| {
                run_every_helper(Parallelism::Serial, &seen);
                thread_count_hint(Parallelism::Serial)
            });
            // プールに入らず、すべて呼んだスレッドで処理した
            assert_eq!(installs, 0);
            assert_eq!(hint, 1);
            let seen = seen.into_inner().unwrap();
            assert!(seen.len() > 100);
            assert!(seen.iter().all(|&t| t == me));

            // 比べるため: Auto は呼び出し側のプールの上で並列にする (計数が働いていることも確かめる)
            let members = Mutex::new(Vec::new());
            let mut data = vec![0u8; 64];
            let ((), installs) = installs_during(|| {
                for_each_chunk_mut(Parallelism::Auto, &mut data, 4, |_, _| {
                    members
                        .lock()
                        .unwrap()
                        .push(outside.current_thread_index().is_some());
                });
            });
            assert_eq!(installs, 1);
            assert_eq!(thread_count_hint(Parallelism::Auto), 3);
            let members = members.into_inner().unwrap();
            assert_eq!(members.len(), 16);
            assert!(members.iter().all(|&m| m));
        });
    }

    #[test]
    fn serial_does_not_leak_into_a_concurrent_call() {
        let threads_before = threads();
        let miwake = pool();
        // 2 つの呼び出しは、どちらも最初の切れ端を処理している間に出会う (同時に走っている)
        let meet = Barrier::new(2);
        let run = |parallelism: Parallelism| {
            let workers = Mutex::new(Vec::new());
            let mut data = vec![0u32; 256];
            let ((), installs) = installs_during(|| {
                for_each_chunk_mut(parallelism, &mut data, 8, |i, chunk| {
                    if i == 0 {
                        meet.wait();
                        // 直列の呼び出しは、プロセス全体の設定を変えない
                        assert_eq!(threads(), threads_before);
                    }
                    workers.lock().unwrap().push((
                        thread::current().id(),
                        miwake.current_thread_index().is_some(),
                    ));
                    chunk.fill(i as u32);
                });
            });
            (data, installs, workers.into_inner().unwrap())
        };
        thread::scope(|s| {
            let serial = s.spawn(|| {
                let me = thread::current().id();
                let (data, installs, workers) = run(Parallelism::Serial);
                assert_eq!(installs, 0);
                assert!(workers.iter().all(|&(t, in_pool)| t == me && !in_pool));
                data
            });
            let auto = s.spawn(|| {
                let (data, installs, workers) = run(Parallelism::Auto);
                assert_eq!(installs, 1);
                // すべて miwake のプールのスレッドで処理した
                assert_eq!(workers.len(), 32);
                assert!(workers.iter().all(|&(_, in_pool)| in_pool));
                data
            });
            let (serial, auto) = (serial.join().unwrap(), auto.join().unwrap());
            assert_eq!(serial, auto);
            assert_eq!(serial[255], 31);
        });
    }

    /// 番号 `0..n` を順に出し、同時に `limit` 個までを許す門。始めた数と、同時に処理中だった数の
    /// 最大を数える。
    struct Window<'a> {
        next: usize,
        n: usize,
        limit: usize,
        in_flight: usize,
        started: &'a AtomicUsize,
        most: &'a AtomicUsize,
        /// この番号の項目が終わった後に、始めた項目の数 (`watch` で指定する)。
        watched: Option<(usize, &'a AtomicUsize)>,
        watched_finished: bool,
    }

    impl<'a> Window<'a> {
        fn new(n: usize, limit: usize, started: &'a AtomicUsize, most: &'a AtomicUsize) -> Self {
            Window {
                next: 0,
                n,
                limit,
                in_flight: 0,
                started,
                most,
                watched: None,
                watched_finished: false,
            }
        }

        /// 項目 `item` が終わった後に始めた項目を `after` に数える。
        fn watch(mut self, item: usize, after: &'a AtomicUsize) -> Self {
            self.watched = Some((item, after));
            self
        }
    }

    impl Gate for Window<'_> {
        type Item = usize;
        type Ticket = usize;

        fn start(&mut self) -> Option<(usize, usize)> {
            if self.next == self.n || self.in_flight == self.limit {
                return None;
            }
            self.in_flight += 1;
            self.most.fetch_max(self.in_flight, Ordering::Relaxed);
            self.started.fetch_add(1, Ordering::Relaxed);
            if let Some((_, after)) = self.watched
                && self.watched_finished
            {
                after.fetch_add(1, Ordering::Relaxed);
            }
            self.next += 1;
            Some((self.next - 1, self.next - 1))
        }

        fn finish(&mut self, ticket: usize) {
            assert!(ticket < self.next);
            self.in_flight -= 1;
            if self.watched.is_some_and(|(item, _)| item == ticket) {
                self.watched_finished = true;
            }
        }
    }

    #[test]
    fn gated_items_keep_the_limit_and_come_back_in_the_order_they_started() {
        for parallelism in [Parallelism::Serial, Parallelism::Auto] {
            for limit in [1, 3, 8] {
                let (started, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
                let running = AtomicUsize::new(0);
                let seen = AtomicUsize::new(0);
                let gate = Window::new(200, limit, &started, &most);
                let squares = try_map_gated(parallelism, gate, |i| {
                    let now = running.fetch_add(1, Ordering::SeqCst) + 1;
                    seen.fetch_max(now, Ordering::SeqCst);
                    // 項目ごとに長さを変える (終わる順が、始めた順と入れ替わる)
                    let spin = (i * 7919) % 97;
                    let mut x = i as u64;
                    for _ in 0..spin * 200 {
                        x = std::hint::black_box(
                            x.wrapping_mul(6364136223846793005).wrapping_add(1),
                        );
                    }
                    std::hint::black_box(x);
                    running.fetch_sub(1, Ordering::SeqCst);
                    Ok(i * i)
                })
                .unwrap();
                assert_eq!(squares, (0..200).map(|i| i * i).collect::<Vec<_>>());
                assert_eq!(started.into_inner(), 200);
                // 門が数えた数も、`f` の中で数えた数も、上限を超えない
                assert!(most.into_inner() <= limit, "{parallelism:?} {limit}");
                assert!(seen.into_inner() <= limit, "{parallelism:?} {limit}");
            }
        }
    }

    #[test]
    fn a_gate_starts_the_next_item_as_soon_as_one_finishes() {
        // 上限は 2。項目 0 は、項目 2 が始まるまで終わらない。組に分けて組ごとに待つ形では、項目 2 は
        // 項目 0 と 1 の両方が終わるまで始まらない (進まなくなる)。門は、項目 1 が終わると項目 2 を始める
        if pool().current_num_threads() < 2 {
            return;
        }
        let (started, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let third_started = (Mutex::new(false), std::sync::Condvar::new());
        let gate = Window::new(6, 2, &started, &most);
        let out = try_map_gated(Parallelism::Auto, gate, |i| {
            let (flag, changed) = &third_started;
            if i == 2 {
                *flag.lock().unwrap() = true;
                changed.notify_all();
            }
            if i == 0 {
                let wait = std::time::Duration::from_secs(60);
                let (guard, timeout) = changed
                    .wait_timeout_while(flag.lock().unwrap(), wait, |started| !*started)
                    .unwrap();
                assert!(*guard && !timeout.timed_out(), "item 2 never started");
            }
            Ok(i)
        })
        .unwrap();
        assert_eq!(out, [0, 1, 2, 3, 4, 5]);
        assert!(most.into_inner() <= 2);
    }

    #[test]
    fn a_gated_failure_stops_new_items_and_is_returned() {
        for parallelism in [Parallelism::Serial, Parallelism::Auto] {
            let (started, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
            let after = AtomicUsize::new(0);
            let gate = Window::new(10_000, 2, &started, &most).watch(3, &after);
            let e = try_map_gated(parallelism, gate, |i| {
                if i == 3 { Err(Error::Cancelled) } else { Ok(i) }
            });
            assert_eq!(e.unwrap_err().kind(), ErrorKind::Cancelled);
            // 失敗した項目の札を返した後は、1 つも始めない (それより前に始めた項目は、処理が終わる)
            assert_eq!(after.into_inner(), 0, "{parallelism:?}");
            let started = started.into_inner();
            assert!(started >= 4, "{parallelism:?} {started}");
            if parallelism == Parallelism::Serial {
                assert_eq!(started, 4);
            }
        }
    }

    #[test]
    fn gated_items_finish_on_an_outside_pool_of_one_thread() {
        // スレッドが 1 つのプールの上から呼んでも、止まらずに全部を処理する (項目は、呼んだ
        // スレッドが順に処理する)
        let outside = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let (started, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let out = outside.install(|| {
            let gate = Window::new(50, 3, &started, &most);
            try_map_gated(Parallelism::Auto, gate, |i| {
                assert!(outside.current_thread_index().is_some());
                Ok(i + 1)
            })
        });
        assert_eq!(out.unwrap(), (1..=50).collect::<Vec<_>>());
        assert!(most.into_inner() <= 3);
    }

    #[test]
    fn a_panic_in_a_gated_item_reaches_the_caller_after_the_others_finish() {
        let (started, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let finished = AtomicUsize::new(0);
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let gate = Window::new(40, 2, &started, &most);
            try_map_gated(Parallelism::Auto, gate, |i| {
                if i == 5 {
                    panic!("item 5 fails");
                }
                finished.fetch_add(1, Ordering::SeqCst);
                Ok(i)
            })
        }));
        assert!(caught.is_err());
        // 始めた項目は、パニックした 1 つを除いて、どれも最後まで処理されている
        assert_eq!(finished.into_inner() + 1, started.into_inner());
    }

    #[test]
    fn an_empty_gate_stays_out_of_the_pool() {
        for parallelism in [Parallelism::Serial, Parallelism::Auto] {
            let (started, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
            let (out, installs) = installs_during(|| {
                let gate = Window::new(0, 4, &started, &most);
                try_map_gated(parallelism, gate, |i| -> Result<usize> { never(i) }).unwrap()
            });
            assert!(out.is_empty());
            assert_eq!(installs, 0);
        }
        // 項目があれば、直列は呼んだスレッドで、Auto はプールの中で処理する
        let (started, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let me = thread::current().id();
        let (out, installs) = installs_during(|| {
            let gate = Window::new(1, 4, &started, &most);
            try_map_gated(Parallelism::Serial, gate, |i| {
                assert_eq!(thread::current().id(), me);
                Ok(i)
            })
            .unwrap()
        });
        assert_eq!((out, installs), (vec![0], 0));
        let miwake = pool();
        let (out, installs) = installs_during(|| {
            let gate = Window::new(1, 4, &started, &most);
            try_map_gated(Parallelism::Auto, gate, |i| {
                assert!(miwake.current_thread_index().is_some());
                Ok(i)
            })
            .unwrap()
        });
        assert_eq!((out, installs), (vec![0], 1));
    }

    #[test]
    #[should_panic(expected = "chunk_len must be positive")]
    fn an_empty_chunk_length_panics_even_for_empty_data() {
        for_each_chunk_mut(Parallelism::Serial, &mut [0u8; 0], 0, |_, _| {});
    }
}
