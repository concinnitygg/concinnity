//! Counts the frames that failed to draw, so a test can tell a skipped frame
//! from a drawn one.

use core::sync::atomic::{AtomicU32, Ordering};

static FAILED: AtomicU32 = AtomicU32::new(0);

/// How many frames this process has failed to draw with an error no class of
/// its own covers. One such frame is skipped, and only logged as a warning.
pub fn failed_frames() -> u32 {
    FAILED.load(Ordering::Relaxed)
}

pub(super) fn count() {
    FAILED.fetch_add(1, Ordering::Relaxed);
}
