//! 前のフレームで準備したテンプレートの画素・統計と既定のブロック和を使い回す。

use std::fmt;
use std::sync::{Arc, Mutex, OnceLock, TryLockError};
use std::time::Duration;

use miwake_core::{Image, Layout, Result};

use crate::bound::BlockPlan;
use crate::metric::Metric;
use crate::prep::{self, MaskMode, Prepared};
use crate::stop::Stop;

pub(crate) struct TemplateData {
    pub pixels: Prepared,
    pub default_plan: OnceLock<BlockPlan>,
}

impl TemplateData {
    /// 準備が見る設定は、指標 (`zncc` なら平坦なテンプレートを誤りにする) と `exact` の許容差だけ。
    pub fn new(
        image: &Image,
        template: &Image,
        mask: &MaskMode,
        metric: Metric,
        tolerance: f64,
        stop: Stop<'_>,
    ) -> Result<Self> {
        Ok(Self {
            pixels: Prepared::new(image, template, mask, metric, tolerance, stop)?,
            default_plan: OnceLock::new(),
        })
    }
}

// マスクとテンプレートは登録のときに決まる。準備の結果は、そのほかに、探す画像のチャネルの並び、
// 平坦なテンプレートの検査をするか (`zncc` かどうか)、許容差の値そのものに依る。
#[derive(PartialEq, Eq)]
struct Key {
    layout: Layout,
    zncc: bool,
    tolerance: u64,
}

#[derive(Default)]
pub(crate) struct PreparedCache(Mutex<Option<(Key, Arc<TemplateData>)>>);

impl fmt::Debug for PreparedCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PreparedCache").finish_non_exhaustive()
    }
}

impl PreparedCache {
    /// 前の呼び出しとキー (画像のチャネルの並び、`zncc` かどうか、許容差) が同じなら、準備済みのものを
    /// 返す (探索領域の寸法と深度は毎回確かめる)。違えば準備し直して入れ替える。
    pub fn get(
        &self,
        image: &Image,
        template: &Image,
        mask: &MaskMode,
        metric: Metric,
        tolerance: f64,
        stop: Stop<'_>,
    ) -> Result<Arc<TemplateData>> {
        let key = Key {
            layout: image.layout(),
            zncc: metric == Metric::Zncc,
            tolerance: tolerance.to_bits(),
        };
        // 同時に初めて使われても、準備するのは 1 回だけ。期限の短い呼び出しは、別のスレッドが
        // テンプレートを展開している間に、待つのをやめられる。
        let mut slot = if stop.cancel.is_none() && stop.deadline.is_none() {
            self.0.lock().unwrap_or_else(|e| e.into_inner())
        } else {
            loop {
                stop.check()?;
                match self.0.try_lock() {
                    Ok(slot) => break slot,
                    Err(TryLockError::Poisoned(e)) => break e.into_inner(),
                    Err(TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(1)),
                }
            }
        };
        if let Some((stored_key, data)) = &*slot
            && key == *stored_key
        {
            prep::validate_image(image, template)?;
            return Ok(Arc::clone(data));
        }
        let data = Arc::new(TemplateData::new(
            image, template, mask, metric, tolerance, stop,
        )?);
        stop.check()?;
        *slot = Some((key, Arc::clone(&data)));
        Ok(data)
    }
}
