//! 計算の実行。GIL を離して計算し、miwake のエラーとパニックを例外にする。
//!
//! 中断できる計算 (テンプレートマッチングと文字認識) は、メインスレッドから呼ばれたときだけ、別の
//! スレッドで計算し、呼び出し側は一定の間隔で GIL を取り直してシグナルを確かめる。短い
//! `find` と `find_all` は呼び出し元で計算を始め、前後にシグナルを確かめる。Ctrl-C
//! (KeyboardInterrupt) が来たら中断の合図を立て、計算が止まるのを待ってから、その例外を送出する。
//! シグナルを受けるのはメインスレッドだけなので、ほかのスレッドからの呼び出しはそのまま計算する。
//!
//! 別のスレッドには、ふだんは miwake のプールを使う。プールがほかの計算でふさがっているときは、順番を
//! 待たずに、呼び出しごとのスレッドを作って始める。

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{Receiver, RecvTimeoutError, sync_channel};
use std::time::{Duration, Instant};

use miwake::matching::MatchOptions;
use miwake::{Cancel, Image, Rect};
use miwake_core::parallel;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;

use crate::errors;

/// シグナルを確かめる間隔。
const POLL: Duration = Duration::from_millis(50);

/// 計算の結果 (パニックを含む)。
type Outcome<T> = std::thread::Result<miwake::Result<T>>;

/// 1 回の呼び出しの、中断の合図と、始まった時刻。
pub(crate) struct Call {
    pub cancel: Cancel,
    started: Instant,
}

impl Call {
    /// いま始まった呼び出し。入力を取り込む時間も制限時間に数えるときは、取り込む前に作る。
    pub(crate) fn start() -> Call {
        Call {
            cancel: Cancel::new(),
            started: Instant::now(),
        }
    }

    /// 探索の設定に、中断の合図と、残りの制限時間を入れる。Rust の探索は、探索に入った時刻から数えるので、
    /// 入力の取り込みや、計算が始まるまでの待ちに使った時間を引いておく。
    pub(crate) fn limit(self, options: &mut MatchOptions) {
        let spent = self.started.elapsed();
        options.deadline = options.deadline.map(|limit| limit.saturating_sub(spent));
        options.cancel = Some(self.cancel);
    }
}

/// GIL を離して `f` を実行する。
pub(crate) fn compute<T, F>(py: Python<'_>, f: F) -> PyResult<T>
where
    F: FnOnce() -> miwake::Result<T> + Send,
    T: Send,
{
    let outcome = py.detach(move || catch_unwind(AssertUnwindSafe(f)));
    finish(py, outcome)
}

/// 最良の 1 件を探すか、しきい値を満たす全件を探すか。
pub(crate) enum Search {
    Best,
    All,
}

impl Search {
    /// 全位置で全テンプレートを最後まで比べても、途中のシグナル確認を省ける規模か。
    fn is_small(&self, positions: u64, mut pixels: impl ExactSizeIterator<Item = u64>) -> bool {
        // 1 画素のテンプレートでも走査する位置が多いときは定期的にシグナルを確かめる。
        if positions > 1 << 16 {
            return false;
        }
        // find_all は並べ替えと重なりの除去もある。全テンプレートの全位置が候補になる場合で数える。
        if matches!(self, Self::All) && positions.saturating_mul(pixels.len() as u64) > 1 << 14 {
            return false;
        }
        // 比較する画素数の合計と、小さい画像でも準備にかかるテンプレートの総画素数を制限する。
        let budget = 1024.min((1u64 << 22) / positions.max(1));
        pixels.try_fold(budget, u64::checked_sub).is_some()
    }
}

/// 短い探索はプールとの往復を省き、GIL を離してこのスレッドで計算を始める。
/// 通常の探索と同様に、必要に応じてプールの手の空いたスレッドも加わる。
pub(crate) fn search<'a, T: Send>(
    py: Python<'_>,
    call: Call,
    kind: Search,
    image: &Image,
    roi: Option<Rect>,
    templates: impl IntoIterator<Item = &'a Image, IntoIter: ExactSizeIterator>,
    f: impl FnOnce(Call) -> miwake::Result<T> + Send,
) -> PyResult<T> {
    // 探索領域の面積はテンプレート 1 枚あたりの探索位置数の上限。
    let bounds = image.bounds();
    let positions = roi
        .filter(|r| !r.is_empty() && bounds.contains(r))
        .unwrap_or(bounds)
        .area();
    if kind.is_small(positions, templates.into_iter().map(Image::pixel_count)) {
        py.check_signals()?;
        let outcome = py.detach(move || catch_unwind(AssertUnwindSafe(|| f(call))));
        py.check_signals()?;
        return finish(py, outcome);
    }
    cancellable(py, call, f)
}

/// GIL を離して `f` を実行する。メインスレッドからの呼び出しでは Ctrl-C で中断できる。
///
/// 中断の合図は `call` のものを `f` に渡す (`f` はそれを計算の設定に入れる)。Ctrl-C が来たら、
/// 同じ合図を立てる。
pub(crate) fn cancellable<T, F>(py: Python<'_>, call: Call, f: F) -> PyResult<T>
where
    F: FnOnce(Call) -> miwake::Result<T> + Send,
    T: Send,
{
    if !on_main_thread(py)? {
        // シグナルを受けるのはメインスレッドだけなので、この合図は立たない
        return compute(py, move || f(call));
    }
    let cancel = call.cancel.clone();
    let (send, recv) = sync_channel(1);
    let job = move || {
        let outcome = catch_unwind(AssertUnwindSafe(move || f(call)));
        let _ = send.send(outcome);
    };
    // 呼び出し側は Python のメインスレッドに残し、計算だけをほかのスレッドに渡す
    match parallel::idle_pool() {
        Some(pool) => pool.in_place_scope(|scope| {
            scope.spawn(move |_| job());
            watch(py, &cancel, recv)
        }),
        // 使用中のプールに積むと、いまの計算の手が空くまで始まらず、その間は期限も Ctrl-C も効かない。
        // 照合はこのスレッドが自分で計算し、文字認識は中断を確かめながら順番を待つ
        None => std::thread::scope(|scope| {
            std::thread::Builder::new()
                .name("miwake-call".to_string())
                .spawn_scoped(scope, job)?;
            watch(py, &cancel, recv)
        }),
    }
}

/// 計算の結果を待つ。待つ間は一定の間隔でシグナルを確かめ、Ctrl-C が来たら中断する。通知と結果を一緒に
/// 受け取るので、計算したスレッドの終わりを別に確かめる必要はない。
fn watch<T: Send>(py: Python<'_>, cancel: &Cancel, mut recv: Receiver<Outcome<T>>) -> PyResult<T> {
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

#[cfg(test)]
mod tests {
    use super::Search;

    #[test]
    fn short_search_bounds_include_every_template() {
        assert!(Search::Best.is_small(65_536, [64].into_iter()));
        assert!(!Search::Best.is_small(65_537, [1].into_iter()));
        assert!(!Search::Best.is_small(65_536, [64, 1].into_iter()));
        assert!(Search::All.is_small(16_384, [256].into_iter()));
        assert!(!Search::All.is_small(16_385, [1].into_iter()));
        assert!(Search::All.is_small(8_192, [256, 256].into_iter()));
        assert!(!Search::All.is_small(8_193, [1, 1].into_iter()));
        assert!(!Search::All.is_small(8_192, [256, 257].into_iter()));
        assert!(!Search::All.is_small(1_024, [1024, 1].into_iter()));
    }
}
