//! 呼び出しごとの実行の制御 (中断、期限、並列)。
//!
//! 加工・探索・推論のどの処理も、同じ [`Execution`] を受け取る。中断と期限は協調的で、処理は入口、
//! 長い準備の前、行の束ごとなどの区切りと、成功を返す直前に [`Execution::check`] を呼ぶ。

use std::time::{Duration, Instant};

use crate::{Cancel, Error, Result};

/// 呼び出しの内側のループを並列にするかどうか。
///
/// どちらでも、成功したときの結果 (画素や数値のビット列) は同じ。切り替えは呼び出しごとで、
/// 同時に走るほかの呼び出しには影響しない。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Parallelism {
    /// miwake のスレッドプール ([`crate::parallel`]) で並列に処理する。スレッドの数は
    /// `MIWAKE_THREADS` か [`crate::parallel::set_threads`] で決まる。Rayon のプールのスレッドの上から
    /// 呼んだときは、そのプールで並列に処理する。
    #[default]
    Auto,
    /// 呼び出したスレッドだけで直列に処理する。Rayon のプールのスレッドの上から呼んでも、プールを
    /// 作らず、プールにも入らない。SIMD は使う。
    Serial,
}

impl Parallelism {
    /// `worth` が偽なら [`Parallelism::Serial`]、真ならこのまま。
    ///
    /// 小さな仕事を並列にしない (分ける手間の方が大きい) 判定に使う。
    /// `execution.parallelism.when(pixels >= LIMIT)` のように書く。
    pub fn when(self, worth: bool) -> Parallelism {
        if worth { self } else { Parallelism::Serial }
    }
}

/// 呼び出しごとの実行の制御。中断の合図、期限、並列。
///
/// 既定は、中断なし、期限なし、[`Parallelism::Auto`]。期限は時刻 (単調時計) なので、同じ
/// `Execution` を複数の処理 (検出と、行ごとの認識など) に渡すと、1 つの期限を共有する。
/// [`Cancel`] は複製しても同じ合図を見るので、`Execution` を複製して渡してよい。
///
/// ```
/// use std::time::Duration;
/// use miwake_core::{Cancel, ErrorKind, Execution, Parallelism};
///
/// # fn main() -> miwake_core::Result<()> {
/// let cancel = Cancel::new();
/// // 呼び出した時点から 2 秒の期限で、呼んだスレッドだけで処理する
/// let execution = Execution {
///     cancel: Some(cancel.clone()),
///     parallelism: Parallelism::Serial,
///     ..Execution::default()
/// }
/// .with_timeout(Duration::from_secs(2))?;
/// execution.check()?;
///
/// cancel.cancel();
/// assert_eq!(execution.check().unwrap_err().kind(), ErrorKind::Cancelled);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, Default)]
pub struct Execution {
    /// 中断の合図。立てると、処理は次の区切りで [`Error::Cancelled`] を返す。
    pub cancel: Option<Cancel>,
    /// 期限 (単調時計の時刻)。この時刻になると、処理は次の区切りで [`Error::TimeLimit`] を返す。
    pub deadline: Option<Instant>,
    /// 内側のループを並列にするかどうか。
    pub parallelism: Parallelism,
}

impl Execution {
    /// 中断と期限を確かめる。
    ///
    /// 合図が立っていれば [`Error::Cancelled`]、そうでなく今が期限かそれより後なら
    /// [`Error::TimeLimit`]。どちらでもなければ成功。
    pub fn check(&self) -> Result<()> {
        if let Some(cancel) = &self.cancel {
            cancel.check()?;
        }
        if let Some(deadline) = self.deadline
            && Instant::now() >= deadline
        {
            return Err(Error::TimeLimit);
        }
        Ok(())
    }

    /// 呼んだ時点から `timeout` 後を期限にする。すでに期限があれば、早い方を残す。
    ///
    /// 期限の時刻を表せないほど `timeout` が長ければ [`Error::InvalidArgument`]。`timeout` が 0 なら
    /// 期限はすぐに来る。
    pub fn with_timeout(self, timeout: Duration) -> Result<Execution> {
        let deadline = Instant::now().checked_add(timeout).ok_or_else(|| {
            Error::invalid(format!(
                "the timeout {timeout:?} is too long to represent as a deadline"
            ))
        })?;
        Ok(Execution {
            deadline: Some(self.deadline.map_or(deadline, |d| d.min(deadline))),
            ..self
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ErrorKind;

    fn kind(execution: &Execution) -> Option<ErrorKind> {
        execution.check().err().map(|e| e.kind())
    }

    #[test]
    fn the_default_runs_without_limits_in_parallel() {
        let execution = Execution::default();
        assert!(execution.cancel.is_none());
        assert!(execution.deadline.is_none());
        assert_eq!(execution.parallelism, Parallelism::Auto);
        assert_eq!(kind(&execution), None);
    }

    #[test]
    fn a_raised_cancel_is_cancelled() {
        let cancel = Cancel::new();
        let execution = Execution {
            cancel: Some(cancel.clone()),
            ..Execution::default()
        };
        // 立てていない合図は何もしない
        assert_eq!(kind(&execution), None);
        cancel.cancel();
        assert_eq!(kind(&execution), Some(ErrorKind::Cancelled));
        // 複製は同じ合図を見る
        assert_eq!(kind(&execution.clone()), Some(ErrorKind::Cancelled));
    }

    #[test]
    fn reaching_the_deadline_is_a_time_limit() {
        // 単調時計は戻らないので、確かめるときの時刻は期限と同じかそれより後
        let execution = Execution {
            deadline: Some(Instant::now()),
            ..Execution::default()
        };
        assert_eq!(kind(&execution), Some(ErrorKind::TimeLimit));
        let execution = Execution {
            deadline: Some(Instant::now() + Duration::from_secs(3600)),
            ..Execution::default()
        };
        assert_eq!(kind(&execution), None);
        // 0 の timeout は、すぐに期限が来る
        let execution = Execution::default().with_timeout(Duration::ZERO).unwrap();
        assert_eq!(kind(&execution), Some(ErrorKind::TimeLimit));
    }

    #[test]
    fn cancel_comes_before_the_deadline() {
        let cancel = Cancel::new();
        cancel.cancel();
        let execution = Execution {
            cancel: Some(cancel),
            deadline: Some(Instant::now()),
            ..Execution::default()
        };
        assert_eq!(kind(&execution), Some(ErrorKind::Cancelled));
    }

    #[test]
    fn a_timeout_too_long_to_represent_is_an_invalid_argument() {
        let err = Execution::default()
            .with_timeout(Duration::MAX)
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidArgument);
        // 親の期限があっても同じ
        let parent = Execution {
            deadline: Some(Instant::now()),
            ..Execution::default()
        };
        let err = parent.with_timeout(Duration::MAX).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidArgument);
    }

    #[test]
    fn with_timeout_keeps_an_earlier_parent_deadline() {
        let cancel = Cancel::new();
        let parent = Instant::now() + Duration::from_secs(1);
        let execution = Execution {
            cancel: Some(cancel.clone()),
            deadline: Some(parent),
            parallelism: Parallelism::Serial,
        };
        // 親の期限の方が早ければ、それを残す
        let child = execution
            .clone()
            .with_timeout(Duration::from_secs(3600))
            .unwrap();
        assert_eq!(child.deadline, Some(parent));
        // 中断の合図と並列はそのまま
        assert_eq!(child.parallelism, Parallelism::Serial);
        cancel.cancel();
        assert_eq!(kind(&child), Some(ErrorKind::Cancelled));

        // 新しい期限の方が早ければ、そちらにする (呼んだ時点から数える)
        let late = Instant::now() + Duration::from_secs(3600);
        let before = Instant::now();
        let child = Execution {
            deadline: Some(late),
            ..Execution::default()
        }
        .with_timeout(Duration::from_secs(1))
        .unwrap();
        let after = Instant::now();
        let deadline = child.deadline.unwrap();
        assert!(before + Duration::from_secs(1) <= deadline);
        assert!(deadline <= after + Duration::from_secs(1));
        assert!(deadline < late);
    }

    #[test]
    fn when_keeps_parallel_work_only_if_it_is_worth_it() {
        assert_eq!(Parallelism::Auto.when(true), Parallelism::Auto);
        assert_eq!(Parallelism::Auto.when(false), Parallelism::Serial);
        assert_eq!(Parallelism::Serial.when(true), Parallelism::Serial);
        assert_eq!(Parallelism::Serial.when(false), Parallelism::Serial);
        assert_eq!(Parallelism::default(), Parallelism::Auto);
    }
}
