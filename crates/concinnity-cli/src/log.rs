//! The log of a process that runs dev sessions: one subscriber for the life of
//! the process, writing to stderr, and the session running now, which is handed
//! the errors, and the watcher, which is handed every line.
//!
//! The subscriber is installed once and never replaced, so a process can run
//! one session after another. stdout is left alone: under `cn mcp` it carries
//! the protocol.

use std::io::IsTerminal;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use tracing::{Event, Level};
use tracing_subscriber::layer::{Context, SubscriberExt};
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{EnvFilter, Layer};

use crate::session::ErrorLog;

/// Where one session's share of the log goes.
#[derive(Clone, Default)]
pub(crate) struct SessionLog {
    /// Every error logged, from any target.
    pub(crate) errors: ErrorLog,
}

impl SessionLog {
    fn record(&self, event: &Event<'_>) {
        self.errors.record(event);
    }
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

/// One line the process logged, as a watcher is handed it.
pub(crate) struct Line<'a> {
    pub(crate) level: Level,
    pub(crate) target: &'a str,
    pub(crate) message: &'a str,
}

type Watcher = Arc<dyn Fn(&Line<'_>) + Send + Sync>;

// The watcher handed every line now.
struct WatchSlot(Mutex<Option<Watcher>>);

impl WatchSlot {
    const fn new() -> Self {
        Self(Mutex::new(None))
    }

    fn lock(&self) -> MutexGuard<'_, Option<Watcher>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn attach(&'static self, watcher: Watcher) -> Watching {
        *self.lock() = Some(watcher);
        Watching(self)
    }
}

/// The log hands its lines to one watcher for as long as this lives.
#[must_use = "the watcher is handed lines only while this lives"]
pub(crate) struct Watching(&'static WatchSlot);

impl Drop for Watching {
    fn drop(&mut self) {
        *self.0.lock() = None;
    }
}

static WATCHER: WatchSlot = WatchSlot::new();

struct WatchLayer(&'static WatchSlot);

impl<S: tracing::Subscriber> Layer<S> for WatchLayer {
    fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
        // Cloned out, so the watcher runs under no lock of the log's.
        let watcher = self.0.lock().clone();
        if let Some(watcher) = watcher {
            let metadata = event.metadata();
            watcher(&Line {
                level: *metadata.level(),
                target: metadata.target(),
                message: &text_of(event),
            });
        }
    }
}

/// Hand every line logged at the info level and above to `watcher` while the
/// returned guard lives. The watcher must log nothing itself.
pub(crate) fn watch(watcher: impl Fn(&Line<'_>) + Send + Sync + 'static) -> Watching {
    WATCHER.attach(Arc::new(watcher))
}

/// What `event` says: its message, or its other fields when it carries none.
pub(crate) fn text_of(event: &Event<'_>) -> String {
    let mut message = Message::default();
    event.record(&mut message);
    message.text()
}

#[derive(Default)]
struct Message {
    message: String,
    fields: Vec<String>,
}

impl Message {
    fn text(self) -> String {
        if self.message.is_empty() {
            self.fields.join(" ")
        } else {
            self.message
        }
    }
}

impl tracing::field::Visit for Message {
    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        if field.name() == "message" {
            value.clone_into(&mut self.message);
        } else {
            self.fields.push(format!("{}={value}", field.name()));
        }
    }

    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            self.message = format!("{value:?}");
        } else {
            self.fields.push(format!("{}={value:?}", field.name()));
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
        let watch = WatchLayer(&WATCHER).with_filter(
            tracing_subscriber::filter::LevelFilter::from_level(Level::INFO),
        );
        tracing_subscriber::registry()
            .with(fmt)
            .with(session)
            .with(watch)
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
    fn the_watcher_is_handed_each_line_only_while_it_watches() {
        static SLOT: WatchSlot = WatchSlot::new();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let subscriber = tracing_subscriber::registry().with(WatchLayer(&SLOT));
        tracing::subscriber::with_default(subscriber, || {
            tracing::warn!("before");
            let watching = SLOT.attach({
                let seen = Arc::clone(&seen);
                Arc::new(move |line: &Line<'_>| {
                    let entry = (
                        line.level,
                        line.target.to_string(),
                        line.message.to_string(),
                    );
                    seen.lock().unwrap().push(entry);
                })
            });
            tracing::warn!(target: "reload", "shader swapped");
            tracing::info!(slot = 3, "{}", "");
            drop(watching);
            tracing::error!("after");
        });
        assert_eq!(
            *seen.lock().unwrap(),
            [
                (
                    Level::WARN,
                    "reload".to_string(),
                    "shader swapped".to_string()
                ),
                (
                    Level::INFO,
                    module_path!().to_string(),
                    "slot=3".to_string()
                ),
            ]
        );
    }
}
