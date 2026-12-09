//! The Streamable HTTP transport in its stateless form: one JSON-RPC message
//! per request, one response, one connection.
//!
//! `POST /mcp` with a JSON-RPC body answers `application/json` with the
//! response, or 202 with no body when the message was a notification. An
//! `Origin` header naming anything but localhost is refused, which is what the
//! spec asks of a local server so a page in a browser cannot reach it by DNS
//! rebinding. Everything here works over a `BufRead` / `Write` pair, so the
//! whole surface is exercised without a socket.

use std::io::{BufRead, Write};

use serde_json::Value;

use super::server::{Executor, Server};
use crate::http::{HeadError, is_local_host, path_of, read_head};

/// The one resource this server exposes.
const PATH: &str = "/mcp";

/// Largest body accepted, so a stray connection cannot exhaust memory.
const MAX_BODY: usize = 1 << 20;

/// Why a request was refused before any protocol work.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Refusal {
    Malformed,
    UnknownPath,
    WrongMethod,
    NoLength,
    ForeignOrigin,
    TooLarge,
    HeadersTooLarge,
}

impl Refusal {
    fn status(self) -> (u16, &'static str) {
        match self {
            Self::Malformed => (400, "Bad Request"),
            Self::ForeignOrigin => (403, "Forbidden"),
            Self::UnknownPath => (404, "Not Found"),
            Self::WrongMethod => (405, "Method Not Allowed"),
            Self::NoLength => (411, "Length Required"),
            Self::TooLarge => (413, "Payload Too Large"),
            Self::HeadersTooLarge => (431, "Request Header Fields Too Large"),
        }
    }
}

/// What one connection turned out to carry.
#[derive(PartialEq, Eq, Debug)]
pub(super) enum Incoming {
    /// A JSON-RPC body to answer.
    Body(String),
    /// A refusal to answer with instead.
    Refused(Refusal),
    /// The peer closed without sending a request line; nothing to answer.
    Empty,
}

/// Answer one request, then leave the connection to be closed.
pub(super) fn serve<R, W, E>(
    server: &Server<E>,
    input: &mut R,
    output: &mut W,
) -> std::io::Result<()>
where
    R: BufRead,
    W: Write,
    E: Executor,
{
    match read_request(input) {
        Incoming::Empty => Ok(()),
        Incoming::Refused(refusal) => {
            let (code, reason) = refusal.status();
            write_head(output, code, reason, None)?;
            output.flush()
        }
        Incoming::Body(body) => {
            match answer(server, &body) {
                Ok(Some(reply)) => {
                    let text = reply.to_string();
                    write_head(output, 200, "OK", Some(text.len()))?;
                    output.write_all(text.as_bytes())?;
                }
                Ok(None) => write_head(output, 202, "Accepted", None)?,
                Err(Unanswered) => write_head(output, 503, "Service Unavailable", None)?,
            }
            output.flush()
        }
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

/// Read one HTTP/1.1 request and report the JSON-RPC body it carried.
pub(super) fn read_request<R: BufRead>(input: &mut R) -> Incoming {
    let head = match read_head(input) {
        Ok(Some(head)) => head,
        Ok(None) => return Incoming::Empty,
        Err(HeadError::Malformed) => return Incoming::Refused(Refusal::Malformed),
        Err(HeadError::TooLarge) => return Incoming::Refused(Refusal::HeadersTooLarge),
    };
    let length = match head.header("content-length").map(str::parse::<usize>) {
        Some(Ok(length)) => Some(length),
        Some(Err(_)) => return Incoming::Refused(Refusal::Malformed),
        None => None,
    };

    if head
        .header("origin")
        .is_some_and(|value| !is_local_origin(value))
    {
        return Incoming::Refused(Refusal::ForeignOrigin);
    }
    if path_of(&head.target) != PATH {
        return Incoming::Refused(Refusal::UnknownPath);
    }
    if !head.method.eq_ignore_ascii_case("POST") {
        return Incoming::Refused(Refusal::WrongMethod);
    }
    let Some(length) = length else {
        return Incoming::Refused(Refusal::NoLength);
    };
    if length > MAX_BODY {
        return Incoming::Refused(Refusal::TooLarge);
    }

    let mut body = vec![0u8; length];
    if input.read_exact(&mut body).is_err() {
        return Incoming::Refused(Refusal::Malformed);
    }
    match String::from_utf8(body) {
        Ok(text) => Incoming::Body(text),
        Err(_) => Incoming::Refused(Refusal::Malformed),
    }
}

// True for an origin that names this machine. Anything else is a page served
// from elsewhere reaching for this server, which never answers it.
fn is_local_origin(origin: &str) -> bool {
    let Some((scheme, rest)) = origin.split_once("://") else {
        return false;
    };
    (scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https"))
        && is_local_host(rest)
}

fn write_head<W: Write>(
    output: &mut W,
    code: u16,
    reason: &str,
    body_len: Option<usize>,
) -> std::io::Result<()> {
    write!(output, "HTTP/1.1 {code} {reason}\r\n")?;
    match body_len {
        Some(len) => write!(
            output,
            "Content-Type: application/json\r\nContent-Length: {len}\r\n"
        )?,
        None => write!(output, "Content-Length: 0\r\n")?,
    }
    write!(output, "Connection: close\r\n\r\n")
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use serde_json::{Map, json};

    use super::super::server::Reply;
    use super::*;

    // A server whose calls all succeed, so the transport is what a test reads.
    struct Always;

    impl Executor for Always {
        fn call(&self, _name: &str, _arguments: Map<String, Value>, reply: Reply) {
            reply.send(super::super::tools::text_result(r#"{"ok":true}"#, false));
        }
    }

    fn request(method: &str, target: &str, headers: &str, body: &str) -> String {
        format!(
            "{method} {target} HTTP/1.1\r\nHost: 127.0.0.1:8777\r\n{headers}Content-Length: {}\r\n\r\n{body}",
            body.len()
        )
    }

    fn incoming(text: &str) -> Incoming {
        read_request(&mut Cursor::new(text.to_string()))
    }

    fn answer(text: &str) -> String {
        answer_by(Always, text)
    }

    fn answer_by(execute: impl Executor, text: &str) -> String {
        let server = Server::new(vec![json!({ "name": "ping" })], execute);
        let mut output = Vec::new();
        serve(&server, &mut Cursor::new(text.to_string()), &mut output).expect("serve");
        String::from_utf8(output).expect("the response is utf-8")
    }

    fn body_of(response: &str) -> &str {
        response.split_once("\r\n\r\n").expect("a header block").1
    }

    #[test]
    fn a_post_to_the_endpoint_carries_its_body() {
        let call = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
        assert_eq!(
            incoming(&request("POST", PATH, "", call)),
            Incoming::Body(call.to_string())
        );
    }

    #[test]
    fn a_query_string_does_not_change_the_path() {
        let call = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
        assert_eq!(
            incoming(&request("POST", "/mcp?session=1", "", call)),
            Incoming::Body(call.to_string())
        );
    }

    #[test]
    fn a_body_without_a_content_length_is_refused() {
        let text = "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n{}";
        assert_eq!(incoming(text), Incoming::Refused(Refusal::NoLength));
    }

    #[test]
    fn another_path_is_not_found() {
        assert_eq!(
            incoming(&request("POST", "/", "", "{}")),
            Incoming::Refused(Refusal::UnknownPath)
        );
    }

    #[test]
    fn another_method_is_not_allowed() {
        for method in ["GET", "DELETE", "PUT"] {
            assert_eq!(
                incoming(&request(method, PATH, "", "{}")),
                Incoming::Refused(Refusal::WrongMethod),
                "{method}"
            );
        }
    }

    #[test]
    fn a_localhost_origin_is_accepted() {
        for origin in [
            "http://localhost",
            "http://localhost:3000",
            "http://127.0.0.1:8777",
            "https://LOCALHOST:1",
            "http://[::1]:8777",
        ] {
            let headers = format!("Origin: {origin}\r\n");
            assert!(
                matches!(
                    incoming(&request("POST", PATH, &headers, "{}")),
                    Incoming::Body(_)
                ),
                "{origin}"
            );
        }
    }

    #[test]
    fn an_origin_from_anywhere_else_is_refused() {
        for origin in [
            "http://evil.example",
            "https://localhost.evil.example",
            "null",
            "http://127.0.0.1.evil.example",
            "file://localhost",
        ] {
            let headers = format!("Origin: {origin}\r\n");
            assert_eq!(
                incoming(&request("POST", PATH, &headers, "{}")),
                Incoming::Refused(Refusal::ForeignOrigin),
                "{origin}"
            );
        }
    }

    #[test]
    fn an_oversized_body_is_refused_before_it_is_read() {
        let text = format!(
            "POST /mcp HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
            MAX_BODY + 1
        );
        assert_eq!(incoming(&text), Incoming::Refused(Refusal::TooLarge));
    }

    // A head past the shared reader's caps is refused as too large.
    #[test]
    fn a_head_past_the_caps_is_refused_as_too_large() {
        let headers = format!("X-Pad: {}\r\n", "a".repeat(1 << 16));
        assert_eq!(
            incoming(&request("POST", PATH, &headers, "{}")),
            Incoming::Refused(Refusal::HeadersTooLarge)
        );
    }

    #[test]
    fn a_truncated_body_is_malformed() {
        let text = "POST /mcp HTTP/1.1\r\nContent-Length: 40\r\n\r\n{}";
        assert_eq!(incoming(text), Incoming::Refused(Refusal::Malformed));
    }

    #[test]
    fn a_closed_connection_carries_nothing_to_answer() {
        assert_eq!(incoming(""), Incoming::Empty);
    }

    #[test]
    fn a_call_answers_two_hundred_with_the_json_response() {
        let response = answer(&request(
            "POST",
            PATH,
            "",
            r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#,
        ));
        assert!(response.starts_with("HTTP/1.1 200 OK\r\n"), "{response}");
        assert!(response.contains("Content-Type: application/json\r\n"));
        assert!(response.contains("Connection: close\r\n"));

        let body = body_of(&response);
        assert!(response.contains(&format!("Content-Length: {}\r\n", body.len())));
        let parsed: Value = serde_json::from_str(body).expect("a JSON-RPC response");
        assert_eq!(parsed["id"], json!(1));
        assert_eq!(parsed["result"], json!({}));
    }

    #[test]
    fn a_notification_answers_two_hundred_and_two_with_no_body() {
        let response = answer(&request(
            "POST",
            PATH,
            "",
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
    fn a_refusal_answers_its_status_with_no_body() {
        let response = answer(&request("GET", PATH, "", ""));
        assert!(
            response.starts_with("HTTP/1.1 405 Method Not Allowed\r\n"),
            "{response}"
        );
        assert!(body_of(&response).is_empty());
    }

    #[test]
    fn a_tool_call_reaches_the_executor_through_the_transport() {
        let response = answer(&request(
            "POST",
            PATH,
            "",
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"ping"}}"#,
        ));
        let parsed: Value = serde_json::from_str(body_of(&response)).expect("a response");
        assert_eq!(parsed["result"]["isError"], json!(false));
        assert_eq!(parsed["result"]["content"][0]["text"], r#"{"ok":true}"#);
    }

    #[test]
    fn a_call_the_server_drops_is_unavailable_rather_than_left_waiting() {
        struct Gone;
        impl Executor for Gone {
            fn call(&self, _name: &str, _arguments: Map<String, Value>, _reply: Reply) {}
        }
        let call = r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"ping"}}"#;
        let response = answer_by(Gone, &request("POST", PATH, "", call));
        assert!(response.starts_with("HTTP/1.1 503 "), "{response}");
    }
}
