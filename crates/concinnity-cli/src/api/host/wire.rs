//! What the server and a session's child say to each other: newline-delimited
//! JSON-RPC, with the server's calls and the child's replies as MCP's
//! `tools/call`, and the notices the child sends as it goes.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::session::LoggedError;
use crate::status::State;

/// What the child tells the server unasked.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "method", content = "params", rename_all = "lowercase")]
pub(super) enum Notice {
    /// A status line of the open.
    Status {
        line: String,
        progress: Option<f32>,
        state: State,
    },
    /// The open is over: the session drew its first frame, with its fields, or
    /// it never ran, and why.
    Opened {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fields: Option<Value>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
    /// The child is alive: the frames drawn so far and the errors logged.
    Heartbeat {
        frame: u64,
        errors: Vec<LoggedError>,
        /// The limits in the tool's settings that hold the app under what it
        /// asks for, by name.
        #[serde(default)]
        capped: Vec<String>,
    },
    /// A line the child logged.
    Log(LogLine),
    /// The session that ran has ended, just before the child exits.
    Ended {
        end: String,
        errors: Vec<LoggedError>,
    },
}

impl Notice {
    /// The open's outcome as a notice.
    pub(super) fn opened(outcome: Result<Value, String>) -> Self {
        match outcome {
            Ok(fields) => Self::Opened {
                fields: Some(fields),
                error: None,
            },
            Err(error) => Self::Opened {
                fields: None,
                error: Some(error),
            },
        }
    }

    /// The notice as one line.
    pub(super) fn line(&self) -> String {
        let mut message = serde_json::to_value(self).unwrap_or_default();
        message["jsonrpc"] = json!("2.0");
        message.to_string()
    }
}

/// A line a child logged.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct LogLine {
    pub(super) level: String,
    pub(super) target: String,
    pub(super) message: String,
    /// Milliseconds since the Unix epoch.
    pub(super) at: u64,
}

/// The first line the server writes to a child, which does nothing before it.
pub(in crate::api) const START: &str = r#"{"jsonrpc":"2.0","method":"start"}"#;

/// A call to the child's tool `name`, as one line.
pub(super) fn request(id: u64, name: &str, arguments: Map<String, Value>) -> String {
    let mut params = Map::new();
    params.insert("name".to_string(), json!(name));
    params.insert("arguments".to_string(), Value::Object(arguments));
    let mut message = Map::new();
    message.insert("jsonrpc".to_string(), json!("2.0"));
    message.insert("id".to_string(), json!(id));
    message.insert("method".to_string(), json!("tools/call"));
    message.insert("params".to_string(), Value::Object(params));
    Value::Object(message).to_string()
}

/// One line the child wrote.
#[derive(Debug, PartialEq)]
pub(super) enum FromChild {
    /// The answer to call `id`: its `tools/call` result, or the protocol's
    /// refusal.
    Reply {
        id: u64,
        result: Result<Value, String>,
    },
    Notice(Notice),
}

/// Read one line the child wrote, `None` for one that is neither.
pub(super) fn parse(line: &str) -> Option<FromChild> {
    let message: Value = serde_json::from_str(line).ok()?;
    if let Some(id) = message.get("id").and_then(Value::as_u64) {
        let result = match (message.get("result"), message.get("error")) {
            (Some(result), _) => Ok(result.clone()),
            (None, error) => Err(error
                .and_then(|e| e.get("message"))
                .and_then(Value::as_str)
                .unwrap_or("the session's reply could not be read")
                .to_string()),
        };
        return Some(FromChild::Reply { id, result });
    }
    let notice = json!({ "method": message.get("method")?, "params": message.get("params")? });
    serde_json::from_value(notice).ok().map(FromChild::Notice)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_notice_reads_back_as_written() {
        let notices = [
            Notice::Status {
                line: "Compiling 1/4".to_string(),
                progress: Some(0.25),
                state: State::Running,
            },
            Notice::opened(Ok(json!({ "world": "app.jsonl" }))),
            Notice::opened(Err("no window".to_string())),
            Notice::Heartbeat {
                frame: 9,
                errors: vec![LoggedError {
                    key: "k".to_string(),
                    message: "m".to_string(),
                    count: 2,
                }],
                capped: vec!["limit_fps".to_string()],
            },
            Notice::Log(LogLine {
                level: "WARN".to_string(),
                target: "concinnity".to_string(),
                message: "slow".to_string(),
                at: 3,
            }),
            Notice::Ended {
                end: "closed".to_string(),
                errors: Vec::new(),
            },
        ];
        for notice in notices {
            let line = notice.line();
            assert!(!line.contains('\n'), "{line}");
            assert_eq!(parse(&line), Some(FromChild::Notice(notice)), "{line}");
        }
    }

    #[test]
    fn a_reply_carries_its_result_or_the_refusal() {
        let ok = r#"{"jsonrpc":"2.0","id":4,"result":{"content":[]}}"#;
        assert_eq!(
            parse(ok),
            Some(FromChild::Reply {
                id: 4,
                result: Ok(json!({ "content": [] }))
            })
        );
        let refused =
            r#"{"jsonrpc":"2.0","id":5,"error":{"code":-32602,"message":"unknown tool: x"}}"#;
        assert_eq!(
            parse(refused),
            Some(FromChild::Reply {
                id: 5,
                result: Err("unknown tool: x".to_string())
            })
        );
        assert_eq!(parse("not json"), None);
        assert_eq!(
            parse(r#"{"jsonrpc":"2.0","method":"other","params":{}}"#),
            None
        );
    }

    #[test]
    fn a_request_is_a_tools_call() {
        let mut arguments = Map::new();
        arguments.insert("frames".to_string(), json!(3));
        let line: Value = serde_json::from_str(&request(7, "session-step", arguments)).unwrap();
        assert_eq!(line["id"], 7);
        assert_eq!(line["method"], "tools/call");
        assert_eq!(line["params"]["name"], "session-step");
        assert_eq!(line["params"]["arguments"]["frames"], 3);
    }
}
