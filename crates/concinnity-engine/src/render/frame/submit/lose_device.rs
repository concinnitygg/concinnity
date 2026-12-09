//! Makes one submitted frame fail the way a lost device fails it, so a host's
//! recovery is tested on a device that is fine.

use alloc::string::ToString;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::render::backend::error::{DeviceLostReason, RenderError};

static NEXT_DRAW: AtomicBool = AtomicBool::new(false);

/// Have the next frame this process submits fail with a lost device instead of
/// drawing.
pub fn lose_device_on_next_draw() {
    NEXT_DRAW.store(true, Ordering::Release);
}

// The loss asked for, once.
pub(super) fn take() -> Option<RenderError> {
    NEXT_DRAW
        .swap(false, Ordering::AcqRel)
        .then(|| RenderError::DeviceLost {
            reason: DeviceLostReason::Removed,
            detail: "asked for by a test".to_string(),
        })
}
