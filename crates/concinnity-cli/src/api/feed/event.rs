//! The events the feed carries, each a JSON object whose `kind` names it.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::Value;

/// One thing that happened.
#[derive(Debug, Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub(in crate::api) enum Event<'a> {
    /// A session opened, closed or ended, as `session-status` reports it.
    Session { status: &'a Value },
    /// The process logged a line.
    Log {
        level: &'a str,
        target: &'a str,
        message: &'a str,
        at: u64,
    },
    /// The tool's config changed.
    Config { values: Value },
    /// The project folders sessions may open changed.
    Projects { folders: &'a [String] },
}

impl Event<'_> {
    /// Whether this reports the session, the config or the projects, which
    /// the page also reads itself.
    pub(in crate::api) fn reports_state(&self) -> bool {
        matches!(
            self,
            Self::Session { .. } | Self::Config { .. } | Self::Projects { .. }
        )
    }
}

/// Milliseconds since the Unix epoch.
pub(in crate::api) fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, millis)
}

fn millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn an_event_is_named_by_its_kind() {
        let line = Event::Log {
            level: "WARN",
            target: "concinnity",
            message: "slow frame",
            at: 9,
        };
        assert_eq!(
            serde_json::to_value(&line).unwrap(),
            json!({ "kind": "log", "level": "WARN", "target": "concinnity", "message": "slow frame", "at": 9 })
        );
    }

    #[test]
    fn now_is_after_the_epoch() {
        assert!(now() > 0);
    }
}
