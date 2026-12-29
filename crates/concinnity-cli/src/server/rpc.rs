//! The Streamable HTTP transport in its stateless form: one JSON-RPC message
//! per `POST /mcp`, one response, one connection.
//!
//! The router has already checked who is asking. This reads the message and
//! answers `application/json` with the response, or 202 with no body when the
//! message was a notification. Everything here works over a `BufRead` /
//! `Write` pair, so the whole surface is exercised without a socket.

use std::io::{self, BufRead, Write};

use serde_json::Value;

use crate::http::{Head, write_head, write_text};
use concinnity_api::transport::server::{Executor, Server};

/// Largest body accepted, so a stray connection cannot exhaust memory.
const MAX_BODY: usize = 1 << 20;

/// Answer the request `head` opened, whose body is still on `input`, with
/// `fields` beside each answer's own.
pub(crate) fn serve<R, W, E>(
    server: &Server<E>,
    head: &Head,
    fields: &str,
    input: &mut R,
    output: &mut W,
) -> io::Result<()>
where
    R: BufRead,
    W: Write,
    E: Executor,
{
    let body = match read_body(head, input) {
        Ok(body) => body,
        Err((code, why)) => return write_text(output, code, fields, why),
    };
    match answer(server, &body) {
        Ok(Some(reply)) => {
            let text = reply.to_string();
            let fields = format!("{fields}Content-Type: application/json\r\n");
            write_head(output, 200, &fields, text.len())?;
            output.write_all(text.as_bytes())?;
            output.flush()
        }
        Ok(None) => {
            write_head(output, 202, fields, 0)?;
            output.flush()
        }
        Err(Unanswered) => write_text(output, 503, fields, "the server stopped before it answered"),
    }
}

// The server stopped before it answered a call.
struct Unanswered;

// Hand `body` to the server and wait for what it answers, on this thread.
#[expect(
    clippy::let_underscore_must_use,
    reason = "this thread waits for the one answer sent"
)]
fn answer<E: Executor>(server: &Server<E>, body: &str) -> Result<Option<Value>, Unanswered> {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    server.handle(body, move |reply| {
        let _ = tx.send(reply);
    });
    rx.recv().map_err(|_| Unanswered)
}

/// The JSON-RPC message a request carries, or the status that refuses it.
pub(crate) fn read_body<R: BufRead>(
    head: &Head,
    input: &mut R,
) -> Result<String, (u16, &'static str)> {
    let length = match head.header("content-length").map(str::parse::<usize>) {
        Some(Ok(length)) => length,
        Some(Err(_)) => return Err((400, "the Content-Length is not a number")),
        None => return Err((411, "a message needs a Content-Length")),
    };
    if length > MAX_BODY {
        return Err((413, "the message is too large"));
    }
    let mut body = vec![0u8; length];
    if input.read_exact(&mut body).is_err() {
        return Err((400, "the message ended early"));
    }
    String::from_utf8(body).map_err(|_| (400, "the message is not UTF-8"))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use serde_json::{Map, json};

    use super::*;
    use crate::http::read_head;
    use concinnity_api::transport::server::Reply;

    // A server whose calls all succeed, so the transport is what a test reads.
    struct Always;

    impl Executor for Always {
        fn call(&self, _name: &str, _arguments: Map<String, Value>, reply: Reply) {
            reply.send(concinnity_api::transport::tools::text_result(
                r#"{"ok":true}"#,
                false,
            ));
        }
    }

    fn request(body: &str) -> String {
        format!(
            "POST /mcp HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
    }

    fn answer(text: &str) -> String {
        answer_by(Always, text)
    }

    fn answer_by(execute: impl Executor, text: &str) -> String {
        let server = Server::new(vec![json!({ "name": "ping" })], execute);
        let mut input = Cursor::new(text.to_string());
        let head = read_head(&mut input).unwrap().unwrap();
        let mut output = Vec::new();
        serve(&server, &head, "X-Beside: 1\r\n", &mut input, &mut output).expect("serve");
        String::from_utf8(output).expect("the response is utf-8")
    }

    fn body_of(response: &str) -> &str {
        response.split_once("\r\n\r\n").expect("a header block").1
    }

    #[test]
    fn a_call_answers_two_hundred_with_the_json_response() {
        let response = answer(&request(r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#));
        assert!(response.starts_with("HTTP/1.1 200 OK\r\n"), "{response}");
        assert!(response.contains("Content-Type: application/json\r\n"));
        assert!(response.contains("Connection: close\r\n"));
        assert!(response.contains("X-Beside: 1\r\n"));

        let body = body_of(&response);
        assert!(response.contains(&format!("Content-Length: {}\r\n", body.len())));
        let parsed: Value = serde_json::from_str(body).expect("a JSON-RPC response");
        assert_eq!(parsed["id"], json!(1));
        assert_eq!(parsed["result"], json!({}));
    }

    #[test]
    fn a_notification_answers_two_hundred_and_two_with_no_body() {
        let response = answer(&request(
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
        ));
        assert!(
            response.starts_with("HTTP/1.1 202 Accepted\r\n"),
            "{response}"
        );
        assert!(response.contains("Content-Length: 0\r\n"));
        assert!(body_of(&response).is_empty());
    }

    #[test]
    fn a_tool_call_reaches_the_executor_through_the_transport() {
        let response = answer(&request(
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"ping"}}"#,
        ));
        let parsed: Value = serde_json::from_str(body_of(&response)).expect("a response");
        assert_eq!(parsed["result"]["isError"], json!(false));
        assert_eq!(parsed["result"]["content"][0]["text"], r#"{"ok":true}"#);
    }

    #[test]
    fn a_body_the_head_does_not_measure_is_refused() {
        for (text, status) in [
            ("POST /mcp HTTP/1.1\r\n\r\n{}", "411"),
            ("POST /mcp HTTP/1.1\r\nContent-Length: x\r\n\r\n{}", "400"),
            ("POST /mcp HTTP/1.1\r\nContent-Length: 40\r\n\r\n{}", "400"),
        ] {
            let response = answer(text);
            assert!(
                response.starts_with(&format!("HTTP/1.1 {status} ")),
                "{response}"
            );
            assert!(response.contains("X-Beside: 1\r\n"), "{response}");
        }
    }

    #[test]
    fn an_oversized_body_is_refused_before_it_is_read() {
        let text = format!(
            "POST /mcp HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
            MAX_BODY + 1
        );
        assert!(answer(&text).starts_with("HTTP/1.1 413 "));
    }

    #[test]
    fn a_call_the_server_drops_is_unavailable_rather_than_left_waiting() {
        struct Gone;
        impl Executor for Gone {
            fn call(&self, _name: &str, _arguments: Map<String, Value>, _reply: Reply) {}
        }
        let call = r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"ping"}}"#;
        let response = answer_by(Gone, &request(call));
        assert!(response.starts_with("HTTP/1.1 503 "), "{response}");
    }
}
