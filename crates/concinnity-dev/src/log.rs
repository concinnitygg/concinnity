//! The log of a process that runs dev sessions: one subscriber for the life of
//! the process, writing to stderr, and the session running now, which is handed
//! the errors and the editor's Console lines.
//!
//! The subscriber is installed once and never replaced, so a process can run
//! one session after another. stdout is left alone: under `cn serve` it carries
//! the protocol.

use std::io::IsTerminal;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use tracing::{Event, Level};
use tracing_subscriber::layer::{Context, SubscriberExt};
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{EnvFilter, Layer};

use crate::editor::ConsoleSink;
use crate::session::ErrorLog;

/// Where one session's share of the log goes.
#[derive(Clone, Default)]
pub(crate) struct SessionLog {
    /// Every error logged, from any target.
    pub(crate) errors: ErrorLog,
    /// What this crate logs, for the editor's Console panel.
    pub(crate) console: ConsoleSink,
}

impl SessionLog {
    fn record(&self, event: &Event<'_>) {
        self.errors.record(event);
        if is_own(event.metadata().target()) {
            self.console.mirror(event);
        }
    }
}

// Whether `target` is this crate or a module of it, and not another crate whose
// name starts the same.
fn is_own(target: &str) -> bool {
    target
        .strip_prefix(env!("CARGO_CRATE_NAME"))
        .is_some_and(|rest| rest.is_empty() || rest.starts_with("::"))
}

// The session running now.
struct Slot(Mutex<Option<SessionLog>>);

impl Slot {
    const fn new() -> Self {
        Self(Mutex::new(None))
    }

    fn lock(&self) -> MutexGuard<'_, Option<SessionLog>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn attach(&'static self, session: SessionLog) -> Attached {
        *self.lock() = Some(session);
        Attached(self)
    }
}

/// The log reports to one session for as long as this lives.
#[must_use = "the session is logged to only while this lives"]
pub(crate) struct Attached(&'static Slot);

impl Drop for Attached {
    fn drop(&mut self) {
        *self.0.lock() = None;
    }
}

static CURRENT: Slot = Slot::new();

struct SessionLayer(&'static Slot);

impl<S: tracing::Subscriber> Layer<S> for SessionLayer {
    fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
        // Cloned out, so nothing the sinks do runs under the slot's lock.
        let session = self.0.lock().clone();
        if let Some(session) = session {
            session.record(event);
        }
    }
}

/// Install the process's log, printing nothing when `quiet`. The first call
/// decides; a later one only says whether this log is the installed one, which
/// it is not when the process already had another subscriber.
pub(crate) fn install(quiet: bool) -> bool {
    static INSTALLED: OnceLock<bool> = OnceLock::new();
    *INSTALLED.get_or_init(|| {
        let default = if cfg!(debug_assertions) {
            "info"
        } else {
            "warn"
        };
        let fmt = (!quiet).then(|| {
            tracing_subscriber::fmt::layer()
                .with_writer(std::io::stderr)
                .with_ansi(std::io::stderr().is_terminal())
                .with_filter(
                    EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default)),
                )
        });
        let session = SessionLayer(&CURRENT).with_filter(
            tracing_subscriber::filter::LevelFilter::from_level(Level::INFO),
        );
        tracing_subscriber::registry()
            .with(fmt)
            .with(session)
            .with(concinnity_runtime::crash::RingLayer)
            .try_init()
            .is_ok()
    })
}

/// Report what the process logs to `session` while the returned guard lives.
pub(crate) fn attach(session: SessionLog) -> Attached {
    CURRENT.attach(session)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_session_is_logged_to_only_while_it_is_attached() {
        static SLOT: Slot = Slot::new();
        let (first, second) = (SessionLog::default(), SessionLog::default());
        let subscriber = tracing_subscriber::registry().with(SessionLayer(&SLOT));
        tracing::subscriber::with_default(subscriber, || {
            tracing::error!("before any session");
            let attached = SLOT.attach(first.clone());
            tracing::error!("in the first");
            drop(attached);
            tracing::error!("between sessions");
            let _attached = SLOT.attach(second.clone());
            tracing::error!("in the second");
        });

        let messages = |log: &SessionLog| -> Vec<String> {
            log.errors.take().into_iter().map(|e| e.message).collect()
        };
        assert_eq!(messages(&first), ["in the first"]);
        assert_eq!(messages(&second), ["in the second"]);
    }

    #[test]
    fn the_console_shows_this_crates_lines_and_the_errors_come_from_anywhere() {
        static SLOT: Slot = Slot::new();
        let log = SessionLog::default();
        let subscriber = tracing_subscriber::registry().with(SessionLayer(&SLOT));
        tracing::subscriber::with_default(subscriber, || {
            let _attached = SLOT.attach(log.clone());
            tracing::info!("saved");
            tracing::error!(target: "concinnity_device", "resize failed");
        });

        assert_eq!(log.console.len(), 1);
        assert_eq!(log.console.window(0, 1)[0].text, "saved");
        assert_eq!(log.errors.take().len(), 1);
    }
}
