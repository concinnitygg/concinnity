//! Newline-delimited JSON over a byte stream: the framing MCP clients use when
//! they spawn a server as a child process.
//!
//! One JSON message per line in, one per line out, and nothing else on the
//! output stream: a client parses every line it reads, so a stray print there
//! ends the session.

use std::io::{BufRead, Write};
use std::sync::{Arc, Mutex, PoisonError};

use super::server::{Executor, Server};

/// Serve until `input` ends. A call still running then is answered on `output`
/// when it finishes.
pub fn serve<E, R, W>(server: &Server<E>, input: R, output: &Arc<Mutex<W>>)
where
    E: Executor,
    R: BufRead,
    W: Write + Send + 'static,
{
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
        let output = Arc::clone(output);
        server.handle(&line, move |reply| {
            if let Some(reply) = reply
                && let Err(e) = write_line(&output, &reply.to_string())
            {
                tracing::debug!("stdio: the client went away: {e}");
            }
        });
    }
}

/// Serve the client on `input`, and `stop` once it is gone.
pub fn attend<E: Executor, R: BufRead, W: Write + Send + 'static>(
    server: &Server<E>,
    stop: impl FnOnce(),
    input: R,
    output: W,
) {
    serve(server, input, &Arc::new(Mutex::new(output)));
    stop();
}

/// Write one message as a line. Replies come from the reading thread and from
/// whichever one ran a call, so each is written whole under the lock.
///
/// # Errors
///
/// When `output` cannot be written to.
pub fn write_line<W: Write>(output: &Mutex<W>, line: &str) -> std::io::Result<()> {
    let mut output = output.lock().unwrap_or_else(PoisonError::into_inner);
    writeln!(output, "{line}")?;
    output.flush()
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use serde_json::{Map, Value};

    use super::super::server::Reply;
    use super::*;

    // Nothing here reaches a call, so the executor only has to exist.
    struct Never;

    impl Executor for Never {
        fn call(&self, _name: &str, _arguments: Map<String, Value>, _reply: Reply) {
            unreachable!("these messages never reach a tools/call")
        }
    }

    fn transcript(input: &str) -> Vec<Value> {
        let server = Server::new(Vec::new(), Never);
        let output = Arc::new(Mutex::new(Vec::new()));
        serve(&server, Cursor::new(input.to_string()), &output);
        let written = output.lock().expect("the output").clone();
        String::from_utf8(written)
            .expect("output is utf-8")
            .lines()
            .map(|line| serde_json::from_str(line).expect("each line is one JSON message"))
            .collect()
    }

    #[test]
    fn each_call_answers_on_its_own_line() {
        let lines = transcript(concat!(
            r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#,
            "\n",
            r#"{"jsonrpc":"2.0","id":2,"method":"ping"}"#,
            "\n",
        ));
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["id"], 1);
        assert_eq!(lines[1]["id"], 2);
    }

    #[test]
    fn a_notification_writes_nothing() {
        assert!(
            transcript("{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n")
                .is_empty()
        );
    }

    #[test]
    fn blank_lines_are_skipped_and_eof_ends_the_session() {
        let lines = transcript("\n  \n{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}");
        assert_eq!(lines.len(), 1);
        assert!(transcript("\n  \n").is_empty());
    }
}
