//! 計算の実行。GIL を離して計算し、miwake のエラーとパニックを例外にする。
//!
//! 中断できる計算 (テンプレートマッチングと文字認識) は、メインスレッドから呼ばれたときだけ、別の
//! スレッドで計算し、呼び出し側は一定の間隔で GIL を取り直してシグナルを確かめる。Ctrl-C
//! (KeyboardInterrupt) が来たら中断の合図を立て、計算が止まるのを待ってから、その例外を送出する。
//! シグナルを受けるのはメインスレッドだけなので、ほかのスレッドからの呼び出しはそのまま計算する。

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Duration;

use miwake::Cancel;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;

use crate::errors;

/// シグナルを確かめる間隔。
const POLL: Duration = Duration::from_millis(50);

/// 計算の結果 (パニックを含む)。
type Outcome<T> = std::thread::Result<miwake::Result<T>>;

/// GIL を離して `f` を実行する。
pub(crate) fn compute<T, F>(py: Python<'_>, f: F) -> PyResult<T>
where
    F: FnOnce() -> miwake::Result<T> + Send,
    T: Send,
{
    let outcome = py.detach(move || catch_unwind(AssertUnwindSafe(f)));
    finish(py, outcome)
}

/// GIL を離して `f` を実行する。メインスレッドからの呼び出しでは Ctrl-C で中断できる
/// (`cancel` は `f` の計算が見る中断の合図)。
pub(crate) fn cancellable<T, F>(py: Python<'_>, cancel: &Cancel, f: F) -> PyResult<T>
where
    F: FnOnce() -> miwake::Result<T> + Send,
    T: Send,
{
    if !on_main_thread(py)? {
        return compute(py, f);
    }
    std::thread::scope(|s| {
        let waiter = std::thread::current();
        let worker = s.spawn(move || {
            let outcome = catch_unwind(AssertUnwindSafe(f));
            waiter.unpark();
            outcome
        });
        loop {
            let finished = py.detach(|| {
                if !worker.is_finished() {
                    std::thread::park_timeout(POLL);
                }
                worker.is_finished()
            });
            if finished {
                break;
            }
            if let Err(interrupt) = py.check_signals() {
                cancel.cancel();
                // 計算はストリップの切れ目で止まる。結果は捨てる
                let _ = py.detach(|| worker.join());
                return Err(interrupt);
            }
        }
        let outcome = py.detach(|| worker.join()).unwrap_or_else(Err);
        // 最後の待ちの間に来たシグナルも、結果より先に扱う (ハンドラの例外をそのまま返す)
        py.check_signals()?;
        finish(py, outcome)
    })
}

/// 結果を Python の値か例外にする。
fn finish<T>(py: Python<'_>, outcome: Outcome<T>) -> PyResult<T> {
    match outcome {
        Ok(Ok(v)) => Ok(v),
        Ok(Err(e)) => Err(errors::to_py(py, e)),
        Err(payload) => Err(errors::from_panic(py, payload)),
    }
}

/// Python のメインスレッドかどうか。
fn on_main_thread(py: Python<'_>) -> PyResult<bool> {
    static FUNCS: PyOnceLock<(Py<PyAny>, Py<PyAny>)> = PyOnceLock::new();
    let (get_ident, main_thread) = FUNCS.get_or_try_init(py, || -> PyResult<_> {
        let threading = py.import("threading")?;
        Ok((
            threading.getattr("get_ident")?.unbind(),
            threading.getattr("main_thread")?.unbind(),
        ))
    })?;
    let me = get_ident.bind(py).call0()?;
    let main = main_thread.bind(py).call0()?.getattr("ident")?;
    me.eq(main)
}
