//! The stdio transport carried to a running server: each message a client
//! writes on stdin is posted to the server's `/mcp`, and its answer written
//! back as a line.
//!
//! A `session-open` that names no project, or names one relative to where it
//! is, is given the folder this process was started in, which is where the
//! person started the client. Once an answer comes from anything but the
//! server this joined, no more messages are posted.

use std::io::{self, BufRead, Write};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::thread::JoinHandle;

use serde_json::Value;

use super::client::Answer;
use concinnity_api::transport::jsonrpc::{self, INTERNAL_ERROR, Incoming};
use concinnity_api::transport::stdio::write_line;

const RESTARTED: &str = "the Concinnity server has restarted since this MCP server joined it; \
                         restart the MCP server";

const SQUATTED: &str =
    "another server answered on the Concinnity server's port; restart the MCP server";

/// Post each message on `input` with `post`, and write what answers it to
/// `output`, until `input` ends and every message is answered.
///
/// Tool calls are posted one after another, so the server runs them in the
/// order the client wrote them. Every other message is posted at once.
pub(crate) fn serve<P, R, W>(post: P, folder: &Path, input: R, output: W)
where
    P: Fn(&str) -> io::Result<Answer> + Send + Sync + 'static,
    R: BufRead,
    W: Write + Send + 'static,
{
    let forwarder = Arc::new(Forwarder {
        post,
        output: Mutex::new(output),
        distrust: OnceLock::new(),
    });
    let mut running: Vec<JoinHandle<()>> = Vec::new();
    let (calls, queued) = mpsc::channel::<Arc<str>>();
    let lane = Arc::clone(&forwarder);
    match spawn("server-forward-calls", move || {
        for message in queued {
            lane.forward(&message);
        }
    }) {
        Ok(handle) => running.push(handle),
        // The queue is closed, so each call is refused as it comes.
        Err(e) => tracing::warn!("forward: could not start posting calls: {e}"),
    }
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
        let message: Arc<str> = in_folder(&line, folder).into();
        if is_tool_call(&message) {
            if let Err(mpsc::SendError(message)) = calls.send(message) {
                forwarder.refuse(&message, "could not post the call");
            }
            continue;
        }
        let (sent, posting) = (Arc::clone(&message), Arc::clone(&forwarder));
        match spawn("server-forward", move || posting.forward(&sent)) {
            Ok(handle) => running.push(handle),
            Err(e) => forwarder.refuse(&message, &format!("could not post the message: {e}")),
        }
        running.retain(|handle| !handle.is_finished());
    }
    drop(calls);
    for handle in running {
        if handle.join().is_err() {
            tracing::warn!("forward: a message's thread panicked");
        }
    }
}

fn spawn(name: &str, run: impl FnOnce() + Send + 'static) -> io::Result<JoinHandle<()>> {
    std::thread::Builder::new()
        .name(name.to_string())
        .spawn(run)
}

// What carries each message to the server and its answer to the client.
struct Forwarder<P, W> {
    post: P,
    output: Mutex<W>,
    // Why the server is no longer trusted with a message, once it is not.
    distrust: OnceLock<&'static str>,
}

impl<P, W> Forwarder<P, W>
where
    P: Fn(&str) -> io::Result<Answer>,
    W: Write,
{
    fn forward(&self, message: &str) {
        let reply = if let Some(why) = self.distrust.get() {
            failed(message, why)
        } else {
            let answered = (self.post)(message);
            if let Some(why) = distrusted(&answered) {
                self.distrust.get_or_init(|| why);
            }
            reply(message, answered)
        };
        if let Some(reply) = reply {
            self.answer(&reply);
        }
    }

    fn refuse(&self, message: &str, why: &str) {
        tracing::warn!("forward: {why}");
        if let Some(reply) = failed(message, why) {
            self.answer(&reply);
        }
    }

    fn answer(&self, reply: &str) {
        if let Err(e) = write_line(&self.output, reply) {
            tracing::debug!("forward: the client went away: {e}");
        }
    }
}

fn is_tool_call(message: &str) -> bool {
    matches!(jsonrpc::parse(message), Incoming::Call { method, .. } if method == "tools/call")
}

// Why `answer` shows the server this joined is gone, when it does.
fn distrusted(answer: &io::Result<Answer>) -> Option<&'static str> {
    match answer {
        Ok(Answer { code: 401, .. }) => Some(RESTARTED),
        Ok(Answer { proven: false, .. }) => Some(SQUATTED),
        _ => None,
    }
}

// What the client is told for `message`: the server's reply, an error naming
// why there is none, or nothing for a notification.
fn reply(message: &str, answer: io::Result<Answer>) -> Option<String> {
    if let Some(why) = distrusted(&answer) {
        return failed(message, why);
    }
    let failure = match answer {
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
    failed(message, &failure)
}

// The error the client is told `message` failed with, or nothing for a
// notification.
fn failed(message: &str, why: &str) -> Option<String> {
    let id = match jsonrpc::parse(message) {
        Incoming::Call { id, .. } | Incoming::Invalid { id, .. } => id,
        Incoming::Silent => return None,
    };
    Some(jsonrpc::error(&id, INTERNAL_ERROR, why).to_string())
}

// `message`, with a `session-open` it carries opened in `folder` unless it names
// a project of its own by an absolute path, or the demo.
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
    if arguments.is_null() {
        *arguments = Value::Object(serde_json::Map::new());
    }
    let Some(arguments) = arguments.as_object_mut() else {
        return message.to_string();
    };
    // The demo is in no project of the client's.
    if arguments.get("demo") == Some(&Value::Bool(true)) {
        return message.to_string();
    }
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
        assert_eq!(opened_in(&Value::Null), json!(here));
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
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"session-open","arguments":{"demo":true}}}"#,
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

    fn call(id: u32, name: &str) -> String {
        format!(
            r#"{{"jsonrpc":"2.0","id":{id},"method":"tools/call","params":{{"name":"{name}"}}}}"#
        )
    }

    fn id_of(message: &str) -> Value {
        serde_json::from_str::<Value>(message).unwrap()["id"].clone()
    }

    fn ok(message: &str) -> Answer {
        let reply = json!({ "jsonrpc": "2.0", "id": id_of(message), "result": {} });
        answer(200, &reply.to_string())
    }

    #[test]
    fn calls_reach_the_server_in_the_order_they_were_written() {
        let posted = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&posted);
        let input = format!("{}\n{}\n", call(1, "session-open"), call(2, "session-step"));
        serve(
            move |message: &str| {
                if id_of(message) == 1 {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                seen.lock().unwrap().push(id_of(message));
                Ok(ok(message))
            },
            &folder(),
            Cursor::new(input),
            io::sink(),
        );
        assert_eq!(*posted.lock().unwrap(), [json!(1), json!(2)]);
    }

    #[test]
    fn a_ping_is_answered_while_a_call_runs() {
        let (pinged, ping) = mpsc::channel();
        let (pinged, ping) = (Mutex::new(pinged), Mutex::new(ping));
        // Checked once `serve` returns, since a panic on the thread posting
        // the call is only logged.
        let waited = Arc::new(Mutex::new(None));
        let call_waited = Arc::clone(&waited);
        let input = format!(
            "{}\n{}\n",
            call(1, "session-step"),
            r#"{"jsonrpc":"2.0","id":2,"method":"ping"}"#
        );
        serve(
            move |message: &str| {
                if id_of(message) == 1 {
                    let patience = std::time::Duration::from_secs(10);
                    let ping = ping.lock().unwrap().recv_timeout(patience);
                    *call_waited.lock().unwrap() = Some(ping.is_ok());
                } else {
                    pinged.lock().unwrap().send(()).unwrap();
                }
                Ok(ok(message))
            },
            &folder(),
            Cursor::new(input),
            io::sink(),
        );
        assert_eq!(
            *waited.lock().unwrap(),
            Some(true),
            "the ping waited behind the call"
        );
    }

    #[test]
    fn once_another_server_answers_nothing_more_is_posted() {
        // Each line the client is written, sent on as it is flushed.
        struct Lines(Vec<u8>, mpsc::Sender<String>);
        impl Write for Lines {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                self.0.extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                let line = String::from_utf8(std::mem::take(&mut self.0)).unwrap();
                self.1.send(line).unwrap();
                Ok(())
            }
        }
        let posted = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted = Arc::clone(&posted);
        let (sent, lines) = mpsc::channel();
        let (reader, mut writer) = io::pipe().unwrap();
        let forwarding = std::thread::spawn(move || {
            let squatter = move |_: &str| {
                counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(Answer {
                    code: 200,
                    proven: false,
                    body: "{}".to_string(),
                })
            };
            serve(
                squatter,
                &folder(),
                io::BufReader::new(reader),
                Lines(Vec::new(), sent),
            );
        });
        let call = |id: u32| format!(r#"{{"jsonrpc":"2.0","id":{id},"method":"ping"}}"#);
        writeln!(writer, "{}", call(1)).unwrap();
        let first = lines.recv().unwrap();
        writeln!(writer, "{}\n{}", call(2), call(3)).unwrap();
        drop(writer);
        forwarding.join().unwrap();
        let rest: Vec<String> = lines.iter().collect();
        assert_eq!(rest.len(), 2, "{rest:?}");
        for line in std::iter::once(first).chain(rest) {
            assert!(line.contains("another server"), "{line}");
        }
        assert_eq!(posted.load(std::sync::atomic::Ordering::SeqCst), 1);
    }
}
