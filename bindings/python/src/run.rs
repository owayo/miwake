//! 計算の実行。GIL を離して計算し、miwake のエラーとパニックを例外にする。
//!
//! 中断できる計算 (テンプレートマッチングと文字認識) は、メインスレッドから呼ばれたときだけ、別の
//! スレッドで計算し、呼び出し側は一定の間隔で GIL を取り直してシグナルを確かめる。短い直列の
//! `find` は呼び出し元で計算し、前後にシグナルを確かめる。Ctrl-C
//! (KeyboardInterrupt) が来たら中断の合図を立て、計算が止まるのを待ってから、その例外を送出する。
//! シグナルを受けるのはメインスレッドだけなので、ほかのスレッドからの呼び出しはそのまま計算する。

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{RecvTimeoutError, sync_channel};
use std::time::Duration;

use miwake::{Cancel, Image, Rect};
use miwake_core::{Parallelism, parallel};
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

/// 最良の 1 件を探す。短い直列の探索では、プールとの往復に探索そのものと同じくらい時間がかかる。
/// 全位置で全テンプレートを最後まで比べても小さい場合だけ、GIL を離してこのスレッドで計算する。
/// 結果の数で後処理の時間が変わる `find_all` には使わない。
pub(crate) fn best_match<'a, T: Send>(
    py: Python<'_>,
    image: &Image,
    roi: Option<Rect>,
    templates: impl IntoIterator<Item = &'a Image>,
    f: impl FnOnce(Cancel) -> miwake::Result<T> + Send,
) -> PyResult<T> {
    // 探索領域の面積は探索位置数の上限。全テンプレートの合計で比較する画素数を制限し、
    // 1 画素のテンプレートでも走査する位置が多いときは定期的にシグナルを確かめる。
    let bounds = image.bounds();
    let positions = roi
        .filter(|r| !r.is_empty() && bounds.contains(r))
        .unwrap_or(bounds)
        .area();
    // 小さい画像に大量のテンプレートを渡されたときは、準備だけでも長くかかる。
    let max_template_pixels = 1024.min((1u64 << 22) / positions.max(1));
    if positions <= 1 << 16
        && parallel::thread_count_hint(Parallelism::Auto) == 1
        && templates
            .into_iter()
            .try_fold(max_template_pixels, |budget, tpl| {
                budget.checked_sub(tpl.pixel_count())
            })
            .is_some()
    {
        py.check_signals()?;
        let outcome = py.detach(move || catch_unwind(AssertUnwindSafe(|| f(Cancel::new()))));
        py.check_signals()?;
        return finish(py, outcome);
    }
    cancellable(py, f)
}

/// GIL を離して `f` を実行する。メインスレッドからの呼び出しでは Ctrl-C で中断できる。
///
/// 中断の合図はここで作って `f` に渡す (`f` はそれを計算の設定に入れる)。Ctrl-C が来たら、
/// 同じ合図を立てる。
pub(crate) fn cancellable<T, F>(py: Python<'_>, f: F) -> PyResult<T>
where
    F: FnOnce(Cancel) -> miwake::Result<T> + Send,
    T: Send,
{
    let cancel = Cancel::new();
    if !on_main_thread(py)? {
        // シグナルを受けるのはメインスレッドだけなので、この合図は立たない
        return compute(py, move || f(cancel));
    }
    // 呼び出し側は Python のメインスレッドに残し、計算だけを既存のプールに渡す。
    // 通知と結果を一緒に送るので、ワーカーの終了を別に確認する必要はない。
    miwake_core::parallel::pool().in_place_scope(|scope| {
        let (send, mut recv) = sync_channel(1);
        let token = cancel.clone();
        scope.spawn(move |_| {
            let outcome = catch_unwind(AssertUnwindSafe(move || f(token)));
            let _ = send.send(outcome);
        });
        loop {
            let receiver = &mut recv;
            match py.detach(move || receiver.recv_timeout(POLL)) {
                Ok(outcome) => {
                    // 最後の待ちの間に来たシグナルも、結果より先に扱う。
                    py.check_signals()?;
                    return finish(py, outcome);
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(pyo3::exceptions::PyRuntimeError::new_err(
                        "miwake worker exited without a result",
                    ));
                }
            }
            if let Err(interrupt) = py.check_signals() {
                cancel.cancel();
                // 借りた画像を解放する前に、GIL を離して計算の停止を待つ。
                let _ = py.detach(move || recv.recv());
                return Err(interrupt);
            }
        }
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
