//! 中断と制限時間。準備・探索・後処理のどの段階も、ここで確かめる。

use std::time::Instant;

use miwake_core::{Cancel, Error, Result};

/// 呼び出しの中断の合図と期限。
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Stop<'a> {
    pub cancel: Option<&'a Cancel>,
    /// 期限 (単調時計の時刻)。
    pub deadline: Option<Instant>,
}

impl Stop<'_> {
    /// 中断を求められていれば [`Error::Cancelled`]、そうでなく期限を過ぎていれば [`Error::TimeLimit`]。
    #[inline]
    pub(crate) fn check(&self) -> Result<()> {
        if let Some(c) = self.cancel {
            c.check()?;
        }
        if let Some(d) = self.deadline
            && Instant::now() >= d
        {
            return Err(Error::TimeLimit);
        }
        Ok(())
    }
}
