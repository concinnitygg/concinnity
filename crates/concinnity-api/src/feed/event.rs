//! The events the feed carries, each a JSON object whose `kind` names it.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::Value;

use crate::agent::prompt::RunView;
use crate::export;
use crate::host::projects::Listed;
use crate::status::State;

/// One thing that happened.
#[derive(Debug, Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Event<'a> {
    /// A session opened, closed or ended, as `session-status` reports it.
    Session {
        /// The status.
        status: &'a Value,
    },
    /// The process logged a line.
    Log {
        /// How bad it is.
        level: &'a str,
        /// The module that logged it.
        target: &'a str,
        /// What it says.
        message: &'a str,
        /// When, in milliseconds since the Unix epoch.
        at: u64,
    },
    /// The tool's settings changed.
    Settings {
        /// Every setting, by name.
        values: Value,
    },
    /// The project folders sessions may open changed.
    Projects {
        /// Every folder, as the page lists them.
        folders: &'a [Listed],
    },
    /// A long task's status line, for people. Every line of one task carries
    /// its `run`.
    Status {
        /// Which task.
        run: u64,
        /// What it is doing.
        line: &'a str,
        /// How much of the task is done, from 0 to 1, when it can say.
        progress: Option<f32>,
        /// Where it stands.
        state: State,
        /// When, in milliseconds since the Unix epoch.
        at: u64,
    },
    /// A prompt's run changed, or was undone.
    Agent(&'a RunView),
    /// The page's export started, ended or was dismissed.
    Export {
        /// The export, `None` once dismissed.
        export: Option<&'a export::View>,
    },
}

impl Event<'_> {
    /// Whether this reports the session, the settings, the projects or the export,
    /// which the page also reads itself.
    pub(crate) fn reports_state(&self) -> bool {
        matches!(
            self,
            Self::Session { .. }
                | Self::Settings { .. }
                | Self::Projects { .. }
                | Self::Export { .. }
        )
    }
}

/// Milliseconds since the Unix epoch.
pub(crate) fn now() -> u64 {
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
    fn a_status_line_carries_its_run_and_progress() {
        let line = Event::Status {
            run: 2,
            line: "Compiling 1/4",
            progress: Some(0.25),
            state: State::Running,
            at: 9,
        };
        assert_eq!(
            serde_json::to_value(&line).unwrap(),
            json!({ "kind": "status", "run": 2, "line": "Compiling 1/4", "progress": 0.25, "state": "running", "at": 9 })
        );
    }

    #[test]
    fn now_is_after_the_epoch() {
        assert!(now() > 0);
    }
}
