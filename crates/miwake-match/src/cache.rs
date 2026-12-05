//! 前のフレームで準備したテンプレートの画素・統計と既定のブロック和を使い回す。

use std::fmt;
use std::sync::{Arc, Mutex, OnceLock, TryLockError};
use std::time::Duration;

use miwake_core::{Image, Layout, Result};

use crate::bound::BlockPlan;
use crate::prep::{self, MaskMode, Prepared};
use crate::stop::Stop;
use crate::{MatchOptions, Metric};

pub(crate) struct TemplateData {
    pub pixels: Prepared,
    pub default_plan: OnceLock<BlockPlan>,
}

impl TemplateData {
    pub fn new(
        image: &Image,
        template: &Image,
        mask: &MaskMode,
        opts: &MatchOptions,
        stop: Stop<'_>,
    ) -> Result<Self> {
        Ok(Self {
            pixels: Prepared::new(image, template, mask, opts.metric, opts.tolerance, stop)?,
            default_plan: OnceLock::new(),
        })
    }
}

// The mask and template belong to the registration. Preparation also depends on
// the target's channel order, the flat-template check, and the exact tolerance.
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
    pub fn get(
        &self,
        image: &Image,
        template: &Image,
        mask: &MaskMode,
        opts: &MatchOptions,
        stop: Stop<'_>,
    ) -> Result<Arc<TemplateData>> {
        let key = Key {
            layout: image.layout(),
            zncc: opts.metric == Metric::Zncc,
            tolerance: opts.tolerance.to_bits(),
        };
        // A concurrent first use prepares once. A caller with a shorter deadline
        // can stop waiting while the other thread is still expanding the template.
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
        let data = Arc::new(TemplateData::new(image, template, mask, opts, stop)?);
        stop.check()?;
        *slot = Some((key, Arc::clone(&data)));
        Ok(data)
    }
}
