//! The events the feed carries, each a JSON object whose `kind` names it.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::{Map, Value};

/// Who made a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(in crate::api) enum Source {
    /// The page.
    Ui,
    /// An MCP client.
    Mcp,
}

/// One thing that happened.
#[derive(Debug, Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub(in crate::api) enum Event<'a> {
    /// A tool call was made.
    Call {
        id: u64,
        source: Source,
        name: &'a str,
        arguments: &'a Map<String, Value>,
        at: u64,
    },
    /// The call numbered `id` was answered with `reply`, its result's JSON.
    Answer {
        id: u64,
        ok: bool,
        reply: Value,
        ms: u64,
    },
    /// A session opened, closed or ended, as `session-status` reports it.
    Session { status: &'a Value },
    /// The process logged a line.
    Log {
        level: &'a str,
        target: &'a str,
        message: &'a str,
        at: u64,
    },
    /// An MCP client greeted the server.
    Client {
        name: &'a str,
        version: &'a str,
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

    /// The answer to call `id`: `result` is a `tools/call` result, whose text
    /// is the reply's JSON.
    pub(in crate::api) fn answer(id: u64, result: &Value, took: Duration) -> Event<'static> {
        let text = result["content"][0]["text"].as_str().unwrap_or_default();
        Event::Answer {
            id,
            ok: result["isError"] != Value::Bool(true),
            reply: serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_string())),
            ms: millis(took),
        }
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
    use crate::api::transport::tools::{call_result, text_result};

    #[test]
    fn an_event_is_named_by_its_kind() {
        let arguments = Map::new();
        let call = Event::Call {
            id: 4,
            source: Source::Mcp,
            name: "state",
            arguments: &arguments,
            at: 9,
        };
        assert_eq!(
            serde_json::to_value(&call).unwrap(),
            json!({ "kind": "call", "id": 4, "source": "mcp", "name": "state", "arguments": {}, "at": 9 })
        );
    }

    #[test]
    fn an_answer_carries_the_reply_its_result_holds() {
        let took = Duration::from_millis(12);
        let ok = Event::answer(1, &call_result(Ok(json!({ "frame": 3 }))), took);
        assert_eq!(
            serde_json::to_value(&ok).unwrap(),
            json!({ "kind": "answer", "id": 1, "ok": true, "reply": { "ok": true, "frame": 3 }, "ms": 12 })
        );
        let failed = Event::answer(2, &text_result("not json", true), took);
        let failed = serde_json::to_value(&failed).unwrap();
        assert_eq!(
            (&failed["ok"], &failed["reply"]),
            (&json!(false), &json!("not json"))
        );
    }

    #[test]
    fn now_is_after_the_epoch() {
        assert!(now() > 0);
    }
}
