use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::{Error, Result};

/// 長い処理を外から止めるためのフラグ。
///
/// 処理はストリップの切れ目で [`Cancel::check`] を呼び、立っていれば [`Error::Cancelled`] で戻る。
/// Ruby の拡張は GVL を離すときに渡す中断用の関数で、このフラグを立てる。
#[derive(Clone, Debug, Default)]
pub struct Cancel(Arc<AtomicBool>);

impl Cancel {
    /// 立っていないフラグを作る。
    pub fn new() -> Cancel {
        Cancel::default()
    }

    /// 中断を求める。
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    /// 中断を求められているかどうか。
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    /// 中断を求められていれば [`Error::Cancelled`] を返す。
    pub fn check(&self) -> Result<()> {
        if self.is_cancelled() {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    }
}

/// `Option<&Cancel>` を受け取る処理のための補助。
pub(crate) fn _check(cancel: Option<&Cancel>) -> Result<()> {
    cancel.map_or(Ok(()), Cancel::check)
}
