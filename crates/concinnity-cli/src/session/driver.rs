//! The side of a session that asks for things: verb calls and frames.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use serde_json::{Map, Value};

use super::errors::{ErrorLog, LoggedError};
use super::gate::FrameGate;
use super::spec::SessionEnd;
use crate::api::state::WorldSnapshot;

// How long the frames a driver asks for may take, which covers a pass rebuild
// on a software renderer.
pub(crate) const FRAME_TIMEOUT: Duration = Duration::from_secs(120);

/// Drives a running [`Session`](super::Session) from another thread: calls its
/// verbs and asks for its frames.
pub struct Driver {
    pub(super) shared: Arc<Mutex<WorldSnapshot>>,
    pub(super) gate: Arc<FrameGate>,
    pub(super) errors: ErrorLog,
}

impl Driver {
    /// Every verb the session answers, as `tools/list` entries: each one's name,
    /// description and input schema.
    pub fn verbs(&self) -> Vec<Value> {
        crate::api::catalog::all()
            .map(crate::api::transport::tools::descriptor)
            .collect()
    }

    /// Call verb `name` with `arguments`, a JSON object, and return its reply
    /// fields. Frames draw while the call is in flight.
    ///
    /// # Errors
    ///
    /// The verb's refusal, the engine's failure to answer in time, or an app
    /// that has stopped.
    pub fn call(&self, name: &str, arguments: Value) -> Result<Value, String> {
        match arguments {
            Value::Object(map) => self.call_with(name, map),
            Value::Null => self.call_with(name, Map::new()),
            other => Err(format!("{name}: arguments must be an object, not {other}")),
        }
    }

    pub(crate) fn call_with(
        &self,
        name: &str,
        arguments: Map<String, Value>,
    ) -> Result<Value, String> {
        if self.stopped() {
            return Err(format!("{name}: the app has stopped"));
        }
        let _drawing = self.gate.open();
        let reply = crate::api::catalog::run(name, arguments, &self.shared);
        if reply.is_err() && self.app_is_gone() {
            // The app stopped under the call. How it ended is known once it has
            // been torn down.
            self.gate.until_ended(FRAME_TIMEOUT)?;
            return Err(format!("{name}: the app has stopped"));
        }
        reply
    }

    /// Draw `count` more frames and wait until they have finished.
    ///
    /// # Errors
    ///
    /// When the app stops, or the frames do not finish within two minutes.
    pub fn frames(&self, count: u64) -> Result<(), String> {
        self.gate.draw(count, FRAME_TIMEOUT)
    }

    /// How many frames have finished.
    pub fn frames_drawn(&self) -> u64 {
        self.gate.drawn()
    }

    /// Every distinct error the session has logged so far.
    pub fn errors(&self) -> Vec<LoggedError> {
        self.errors.seen()
    }

    /// The limits in the tool's settings that hold the app under what it asks
    /// for, by name.
    pub(crate) fn capped(&self) -> Vec<String> {
        self.shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .capped
            .settings()
    }

    /// How the app ended, once it has ended by itself.
    pub fn end(&self) -> Option<SessionEnd> {
        self.gate.end_reason()
    }

    /// Whether the app has stopped. One that panicked has no [`end`](Self::end).
    pub(crate) fn stopped(&self) -> bool {
        self.gate.ended()
    }

    /// Let frames draw until the app's run loop has ended, as after the
    /// `shutdown` verb.
    ///
    /// # Errors
    ///
    /// When the app is still running after two minutes.
    pub fn until_stopped(&self) -> Result<(), String> {
        self.gate.until_ended(FRAME_TIMEOUT)
    }

    fn app_is_gone(&self) -> bool {
        self.shared
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .app_is_gone()
    }
}
