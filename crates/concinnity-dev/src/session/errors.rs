//! Every error an in-process session logs, kept for the driver to read back.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

// How the app tags a message from the Vulkan validation layer.
const VULKAN_MESSAGE: &str = "[Vulkan] ";

/// One distinct error a session logged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoggedError {
    /// The Vulkan validation message id, else the message itself.
    pub key: String,
    /// The first line of the first such message.
    pub message: String,
    /// How many times it was logged.
    pub count: usize,
}

/// Every event logged at the error level, from any target: one entry per
/// distinct error, in the order first seen.
#[derive(Clone, Default)]
pub(crate) struct ErrorLog(Arc<Mutex<Vec<LoggedError>>>);

impl ErrorLog {
    /// Keep `event` if it is an error.
    pub(crate) fn record(&self, event: &tracing::Event<'_>) {
        if *event.metadata().level() == tracing::Level::ERROR {
            let mut message = Message::default();
            event.record(&mut message);
            self.push(&message.text());
        }
    }

    /// Everything logged so far.
    pub(crate) fn seen(&self) -> Vec<LoggedError> {
        self.lock().clone()
    }

    /// Everything logged so far, forgotten here.
    pub(crate) fn take(&self) -> Vec<LoggedError> {
        std::mem::take(&mut *self.lock())
    }

    // Count `message` by its first line, or a Vulkan validation message by its
    // message id.
    pub(super) fn push(&self, message: &str) {
        let message = message.lines().next().unwrap_or_default();
        let (key, message) = message
            .strip_prefix(VULKAN_MESSAGE)
            .and_then(|tagged| tagged.strip_prefix('['))
            .and_then(|tagged| tagged.split_once("] "))
            .unwrap_or((message, message));
        let mut errors = self.lock();
        match errors.iter_mut().find(|e| e.key == key) {
            Some(seen) => seen.count += 1,
            None => errors.push(LoggedError {
                key: key.to_owned(),
                message: message.to_owned(),
                count: 1,
            }),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Vec<LoggedError>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

// An error event's message, or its other fields when it carries none.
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

#[cfg(test)]
mod tests {
    use super::*;
    use tracing_subscriber::layer::{Context, SubscriberExt};

    struct Recording(ErrorLog);

    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Recording {
        fn on_event(&self, event: &tracing::Event<'_>, _ctx: Context<'_, S>) {
            self.0.record(event);
        }
    }

    fn error(key: &str, message: &str, count: usize) -> LoggedError {
        LoggedError {
            key: key.to_owned(),
            message: message.to_owned(),
            count,
        }
    }

    #[test]
    fn only_errors_are_kept_and_each_is_taken_once() {
        let log = ErrorLog::default();
        let subscriber = tracing_subscriber::registry().with(Recording(log.clone()));
        tracing::subscriber::with_default(subscriber, || {
            tracing::info!("drawing");
            tracing::error!("resize failed: {} slots", 0);
            tracing::warn!("slow");
            tracing::error!(target: "stages", "device lost");
            tracing::error!(slot = 3, reason = "full");
        });

        assert_eq!(log.seen().len(), 3, "reading them keeps them");
        assert_eq!(
            log.take(),
            [
                error("resize failed: 0 slots", "resize failed: 0 slots", 1),
                error("device lost", "device lost", 1),
                error("slot=3 reason=full", "slot=3 reason=full", 1),
            ]
        );
        assert!(log.take().is_empty(), "taken once");
    }

    #[test]
    fn errors_group_by_message_and_validation_id_in_first_seen_order() {
        let log = ErrorLog::default();
        for message in [
            "[Vulkan] [VUID-update] set 0x1 is in use\nThe Vulkan spec states: a set in use",
            "D3D12 resize failed: out of slots",
            "[Vulkan] [VUID-update] set 0x2 is in use",
            "D3D12 resize failed: out of slots",
        ] {
            log.push(message);
        }

        assert_eq!(
            log.take(),
            [
                error("VUID-update", "set 0x1 is in use", 2),
                error(
                    "D3D12 resize failed: out of slots",
                    "D3D12 resize failed: out of slots",
                    2
                ),
            ]
        );
    }
}
