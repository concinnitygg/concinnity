//! The head of an HTTP/1.1 request, read with bounded lines and fields, for the
//! local servers this crate runs: the MCP endpoint and the web run's static
//! server.

use std::io::{BufRead, Read};

/// Longest request or header line accepted, terminator included.
const MAX_LINE: usize = 8 << 10;

/// Most header fields accepted in one request.
const MAX_HEADERS: usize = 64;

/// A request's method, target and header fields, names lowercased.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Head {
    pub(crate) method: String,
    pub(crate) target: String,
    pub(crate) headers: Vec<(String, String)>,
}

impl Head {
    /// The value of the field called `name` (lowercase), if the request has one.
    pub(crate) fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(field, _)| field == name)
            .map(|(_, value)| value.as_str())
    }
}

/// Why a request head was not read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HeadError {
    /// Not an HTTP request line or header field.
    Malformed,
    /// A line past the length cap, or more fields than the field cap.
    TooLarge,
}

/// Read a request head, up to the blank line before its body. `None` when the
/// peer closed without sending a request line.
pub(crate) fn read_head<R: BufRead>(input: &mut R) -> Result<Option<Head>, HeadError> {
    let start = read_line(input)?;
    if start.trim().is_empty() {
        return Ok(None);
    }
    let mut fields = start.split_whitespace();
    let (Some(method), Some(target)) = (fields.next(), fields.next()) else {
        return Err(HeadError::Malformed);
    };
    let mut head = Head {
        method: method.to_string(),
        target: target.to_string(),
        headers: Vec::new(),
    };
    loop {
        let line = read_line(input)?;
        let line = line.trim_end_matches(['\r', '\n']);
        if line.is_empty() {
            return Ok(Some(head));
        }
        if head.headers.len() == MAX_HEADERS {
            return Err(HeadError::TooLarge);
        }
        let (name, value) = line.split_once(':').ok_or(HeadError::Malformed)?;
        head.headers
            .push((name.trim().to_ascii_lowercase(), value.trim().to_string()));
    }
}

// One line including its terminator, read no further than `MAX_LINE` bytes.
// An empty read is a clean EOF, reported as an empty line.
fn read_line<R: BufRead>(input: &mut R) -> Result<String, HeadError> {
    let mut line = String::new();
    let read = input
        .by_ref()
        .take(MAX_LINE as u64)
        .read_line(&mut line)
        .map_err(|_| HeadError::Malformed)?;
    if read == MAX_LINE && !line.ends_with('\n') {
        return Err(HeadError::TooLarge);
    }
    Ok(line)
}

/// The path of a request target, dropping any query string or fragment. An
/// absolute-form target (`http://host/path`) carries the same path after its
/// authority.
pub(crate) fn path_of(target: &str) -> &str {
    let path = target.split(['?', '#']).next().unwrap_or(target);
    match path.split_once("://") {
        Some((_, rest)) => match rest.find('/') {
            Some(at) => &rest[at..],
            None => "/",
        },
        None => path,
    }
}

/// Whether `authority` (`host` or `host:port`, an IPv6 host in brackets) names
/// this machine.
pub(crate) fn is_local_host(authority: &str) -> bool {
    let host = match authority.strip_prefix('[') {
        // An IPv6 literal keeps its brackets; the port follows the closer.
        Some(inside) => match inside.split_once(']') {
            Some((address, _)) => address,
            None => return false,
        },
        None => authority.split(':').next().unwrap_or(authority),
    };
    host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "::1"
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    fn head(text: &str) -> Result<Option<Head>, HeadError> {
        read_head(&mut Cursor::new(text.to_string()))
    }

    #[test]
    fn a_head_carries_its_method_target_and_fields() {
        let read = head("GET /a?b HTTP/1.1\r\nHost: x\r\nAccept-Encoding: gzip\r\n\r\nbody")
            .unwrap()
            .unwrap();
        assert_eq!(
            (read.method.as_str(), read.target.as_str()),
            ("GET", "/a?b")
        );
        assert_eq!(read.header("accept-encoding"), Some("gzip"));
        assert_eq!(read.header("origin"), None);
    }

    #[test]
    fn a_closed_connection_is_no_head() {
        assert_eq!(head(""), Ok(None));
    }

    #[test]
    fn a_line_without_a_target_or_a_field_without_a_colon_is_malformed() {
        assert_eq!(head("GET\r\n\r\n"), Err(HeadError::Malformed));
        assert_eq!(
            head("GET / HTTP/1.1\r\nnocolon\r\n\r\n"),
            Err(HeadError::Malformed)
        );
    }

    #[test]
    fn an_endless_line_or_too_many_fields_is_too_large() {
        let long = format!("GET /{} HTTP/1.1\r\n\r\n", "a".repeat(MAX_LINE));
        assert_eq!(head(&long), Err(HeadError::TooLarge));
        let fields = "X: y\r\n".repeat(MAX_HEADERS + 1);
        assert_eq!(
            head(&format!("GET / HTTP/1.1\r\n{fields}\r\n")),
            Err(HeadError::TooLarge)
        );
        let fields = "X: y\r\n".repeat(MAX_HEADERS);
        assert!(head(&format!("GET / HTTP/1.1\r\n{fields}\r\n")).is_ok());
        let pad = "a".repeat(MAX_LINE - "X: \r\n".len());
        assert!(head(&format!("GET / HTTP/1.1\r\nX: {pad}\r\n\r\n")).is_ok());
    }

    #[test]
    fn only_this_machine_is_a_local_host() {
        for local in [
            "localhost",
            "LOCALHOST:8000",
            "127.0.0.1",
            "127.0.0.1:1",
            "[::1]:80",
        ] {
            assert!(is_local_host(local), "{local}");
        }
        for remote in [
            "example.com",
            "evil.localhost.com",
            "10.0.0.1:80",
            "[::2]",
            "[::1",
            "",
        ] {
            assert!(!is_local_host(remote), "{remote}");
        }
    }

    #[test]
    fn the_path_drops_the_query_and_the_authority() {
        assert_eq!(path_of("/mcp?x=1"), "/mcp");
        assert_eq!(path_of("/a#frag"), "/a");
        assert_eq!(path_of("http://127.0.0.1:8777/mcp"), "/mcp");
        assert_eq!(path_of("http://127.0.0.1:8777"), "/");
    }
}
