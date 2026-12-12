//! The stdio transport carried to a running server: each message a client
//! writes on stdin is posted to the server's `/mcp`, and its answer written
//! back as a line.
//!
//! A `session-open` that names no project, or names one relative to where it
//! is, is given the folder this process was started in, which is where the
//! person started the client.

use std::io::{self, BufRead, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use serde_json::Value;

use super::client::Answer;
use super::jsonrpc::{self, INTERNAL_ERROR, Incoming};
use super::stdio::write_line;

/// Post each message on `input` with `post`, and write what answers it to
/// `output`, until `input` ends and every message is answered.
pub(in crate::api) fn serve<P, R, W>(post: P, folder: &Path, input: R, output: W)
where
    P: Fn(&str) -> io::Result<Answer> + Send + Sync + 'static,
    R: BufRead,
    W: Write + Send + 'static,
{
    let post = Arc::new(post);
    let output = Arc::new(Mutex::new(output));
    let mut running: Vec<JoinHandle<()>> = Vec::new();
    for line in input.lines() {
        let line = match line {
            Ok(line) => line,
            Err(e) => {
                tracing::warn!("stdin could not be read: {e}");
                break;
            }
        };
        if line.trim().is_empty() {
            continue;
        }
        let message = in_folder(&line, folder);
        let (post, output) = (Arc::clone(&post), Arc::clone(&output));
        let spawned = std::thread::Builder::new()
            .name("api-forward".to_string())
            .spawn(move || {
                if let Some(reply) = reply(&message, post(&message))
                    && let Err(e) = write_line(&output, &reply)
                {
                    tracing::debug!("forward: the client went away: {e}");
                }
            });
        match spawned {
            Ok(handle) => running.push(handle),
            Err(e) => tracing::warn!("forward: could not post a message: {e}"),
        }
        running.retain(|handle| !handle.is_finished());
    }
    for handle in running {
        if handle.join().is_err() {
            tracing::warn!("forward: a message's thread panicked");
        }
    }
}

// What the client is told for `message`: the server's reply, an error naming
// why there is none, or nothing for a notification.
fn reply(message: &str, answer: io::Result<Answer>) -> Option<String> {
    let failure = match answer {
        Ok(Answer { code: 401, .. }) => {
            "the Concinnity server has restarted since this MCP server joined it; restart \
             the MCP server"
                .to_string()
        }
        Ok(Answer { proven: false, .. }) => {
            "another server answered on the Concinnity server's port; restart the MCP server"
                .to_string()
        }
        Ok(Answer {
            code: 200, body, ..
        }) => return Some(body),
        Ok(Answer { code: 202, .. }) => return None,
        Ok(Answer { code, body, .. }) => {
            format!("the Concinnity server refused the message ({code}): {body}")
        }
        Err(e) => format!(
            "the Concinnity server could not be reached: {e}; it has stopped, so restart \
             the MCP server"
        ),
    };
    let id = match jsonrpc::parse(message) {
        Incoming::Call { id, .. } | Incoming::Invalid { id, .. } => id,
        Incoming::Silent => return None,
    };
    Some(jsonrpc::error(&id, INTERNAL_ERROR, &failure).to_string())
}

// `message`, with a `session-open` it carries opened in `folder` unless it names
// a project of its own by an absolute path.
fn in_folder(message: &str, folder: &Path) -> String {
    let Ok(mut value) = serde_json::from_str::<Value>(message) else {
        return message.to_string();
    };
    if value["method"] != "tools/call" || value["params"]["name"] != "session-open" {
        return message.to_string();
    }
    let Some(params) = value.get_mut("params").and_then(Value::as_object_mut) else {
        return message.to_string();
    };
    let arguments = params
        .entry("arguments")
        .or_insert_with(|| Value::Object(serde_json::Map::new()));
    let Some(arguments) = arguments.as_object_mut() else {
        return message.to_string();
    };
    let project = match arguments.get("project") {
        None => folder.to_path_buf(),
        Some(Value::String(named)) => folder.join(named),
        Some(_) => return message.to_string(),
    };
    arguments.insert(
        "project".to_string(),
        Value::String(project.to_string_lossy().into_owned()),
    );
    value.to_string()
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::path::PathBuf;

    use serde_json::json;

    use super::*;

    fn answer(code: u16, body: &str) -> Answer {
        Answer {
            code,
            proven: code != 401,
            body: body.to_string(),
        }
    }

    // An absolute folder on this platform; nothing reads it.
    const ROOT: &str = if cfg!(windows) { r"C:\work" } else { "/work" };

    fn folder() -> PathBuf {
        PathBuf::from(ROOT).join("arena")
    }

    fn opened_in(arguments: &Value) -> Value {
        let message = json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": { "name": "session-open", "arguments": arguments },
        });
        let sent: Value =
            serde_json::from_str(&in_folder(&message.to_string(), &folder())).unwrap();
        sent["params"]["arguments"]["project"].clone()
    }

    #[test]
    fn an_open_is_in_this_folder_unless_it_names_another_absolutely() {
        let here = folder().to_string_lossy().into_owned();
        assert_eq!(opened_in(&json!({})), json!(here));
        assert_eq!(
            opened_in(&json!({ "project": "levels" })),
            json!(folder().join("levels").to_string_lossy())
        );
        let elsewhere = PathBuf::from(ROOT).join("other");
        let elsewhere = elsewhere.to_string_lossy();
        assert_eq!(
            opened_in(&json!({ "project": elsewhere })),
            json!(elsewhere)
        );
    }

    #[test]
    fn every_other_message_goes_as_it_came() {
        for message in [
            r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"state"}}"#,
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"session-open","arguments":7}}"#,
            "{not json",
        ] {
            assert_eq!(in_folder(message, &folder()), message);
        }
    }

    #[test]
    fn a_reply_is_the_servers_or_an_error_for_a_call() {
        let call = r#"{"jsonrpc":"2.0","id":4,"method":"ping"}"#;
        let notice = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;
        assert_eq!(reply(call, Ok(answer(200, "{}"))), Some("{}".into()));
        assert_eq!(reply(notice, Ok(answer(202, ""))), None);
        for (answered, why) in [
            (Ok(answer(401, "")), "restarted"),
            (
                Ok(Answer {
                    proven: false,
                    ..answer(200, "{}")
                }),
                "another server",
            ),
            (Ok(answer(403, "MCP is turned off")), "turned off"),
            (
                Err(io::Error::from(io::ErrorKind::ConnectionRefused)),
                "could not be reached",
            ),
        ] {
            let error: Value = serde_json::from_str(&reply(call, answered).unwrap()).unwrap();
            assert_eq!(error["id"], 4);
            assert_eq!(error["error"]["code"], INTERNAL_ERROR);
            let message = error["error"]["message"].as_str().unwrap();
            assert!(message.contains(why), "{message}");
        }
        assert_eq!(reply(notice, Err(io::Error::other("gone"))), None);
    }

    #[test]
    fn each_message_is_posted_and_its_reply_written_as_a_line() {
        let output = Arc::new(Mutex::new(Vec::new()));
        struct Shared(Arc<Mutex<Vec<u8>>>);
        impl Write for Shared {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                self.0.lock().unwrap().write(bytes)
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let input = concat!(
            r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#,
            "\n\n",
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            "\n",
        );
        serve(
            |message: &str| {
                let id = serde_json::from_str::<Value>(message).unwrap()["id"].clone();
                let answered = if id.is_null() {
                    answer(202, "")
                } else {
                    answer(
                        200,
                        &json!({ "jsonrpc": "2.0", "id": id, "result": {} }).to_string(),
                    )
                };
                Ok(answered)
            },
            &folder(),
            Cursor::new(input),
            Shared(Arc::clone(&output)),
        );
        let written = String::from_utf8(output.lock().unwrap().clone()).unwrap();
        let lines: Vec<&str> = written.lines().collect();
        assert_eq!(lines.len(), 1, "{written}");
        assert!(lines[0].contains(r#""id":1"#), "{written}");
    }
}
