//! Ending a session's child once the server is gone: its stdin ends however
//! the server went, and the child then shuts its app down, and ends itself
//! hard if that takes too long.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use concinnity_engine::shutdown::ShutdownToken;

use super::super::child::exit::ORPHANED;

// How long the app has to shut down once the server is gone.
const GRACE: Duration = Duration::from_secs(5);

/// Shuts the app down once the server is gone, then ends the child.
#[derive(Clone)]
pub(super) struct Watchdog {
    // The app's token, once it is built.
    token: Arc<Mutex<Option<ShutdownToken>>>,
    grace: Duration,
    end: fn(),
}

impl Watchdog {
    /// One that ends this process.
    pub(super) fn ending_the_process() -> Self {
        Self::new(GRACE, end_now)
    }

    pub(super) fn new(grace: Duration, end: fn()) -> Self {
        Self {
            token: Arc::new(Mutex::new(None)),
            grace,
            end,
        }
    }

    /// Shut the app with `token` down once the server is gone.
    pub(super) fn watch(&self, token: ShutdownToken) {
        let mut slot = self.token.lock().unwrap_or_else(PoisonError::into_inner);
        if slot.as_ref().is_some_and(ShutdownToken::is_canceled) {
            token.cancel();
        }
        *slot = Some(token);
    }

    /// The server is gone: shut the app down, and end the child once the grace
    /// has passed, on this thread, which nothing else waits for.
    pub(super) fn expire(&self) {
        {
            let mut slot = self.token.lock().unwrap_or_else(PoisonError::into_inner);
            // An app built after this is shut down as it is watched.
            let token = slot.get_or_insert_with(ShutdownToken::new);
            token.cancel();
        }
        std::thread::sleep(self.grace);
        (self.end)();
    }
}

// End this process at once, running nothing more of it: an exit that ran its
// handlers could wait forever on what the app left behind.
fn end_now() {
    #[cfg(unix)]
    // SAFETY: `_exit` ends the process without touching its memory, and is
    // safe to call from any thread.
    unsafe {
        libc::_exit(ORPHANED)
    };
    #[cfg(windows)]
    {
        use windows::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
        // SAFETY: the pseudo-handle of the current process needs no closing.
        let process = unsafe { GetCurrentProcess() };
        // SAFETY: terminating this process touches none of its memory.
        drop(unsafe { TerminateProcess(process, ORPHANED.unsigned_abs()) });
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;

    static ENDED: AtomicBool = AtomicBool::new(false);

    fn note_the_end() {
        ENDED.store(true, Ordering::SeqCst);
    }

    #[test]
    fn a_gone_server_shuts_the_app_down_then_ends_the_child() {
        let watchdog = Watchdog::new(Duration::ZERO, note_the_end);
        let token = ShutdownToken::new();
        watchdog.watch(token.clone());
        watchdog.expire();
        assert!(token.is_canceled());
        assert!(ENDED.load(Ordering::SeqCst));
    }

    #[test]
    fn an_app_watched_after_the_server_went_is_shut_down_at_once() {
        let watchdog = Watchdog::new(Duration::ZERO, || {});
        watchdog.expire();
        let token = ShutdownToken::new();
        watchdog.watch(token.clone());
        assert!(token.is_canceled());
    }
}
