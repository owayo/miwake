use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::{Error, Result};

/// 長い処理を外から止めるためのフラグ。
///
/// 処理には [`crate::Execution`] の `cancel` に入れて渡す。処理は区切りごとに
/// [`crate::Execution::check`] を呼び、立っていれば [`Error::Cancelled`] で戻る。複製は同じフラグを
/// 指すので、複製を渡しておいて、元の値で立ててよい。たとえば Ruby の拡張を作る場合、GVL を離すときに
/// 渡す中断用の関数で、このフラグを立てられる。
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

    /// 中断を求められていれば [`Error::Cancelled`] を返す。フラグだけを見る (期限も合わせて
    /// 確かめるのは [`crate::Execution::check`])。
    pub fn check(&self) -> Result<()> {
        if self.is_cancelled() {
            Err(Error::Cancelled)
        } else {
            Ok(())
        }
    }
}
