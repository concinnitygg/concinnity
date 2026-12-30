//! The heads of HTTP/1.1 messages, read with bounded lines and fields, for the
//! local servers this crate runs and the client that forwards to one.

use std::io::{self, BufRead, Read, Write};
use std::path::Path;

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
        field(&self.headers, name)
    }
}

/// A response's status code and header fields, names lowercased.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Status {
    pub(crate) code: u16,
    pub(crate) headers: Vec<(String, String)>,
}

impl Status {
    /// The value of the field called `name` (lowercase), if the response has one.
    pub(crate) fn header(&self, name: &str) -> Option<&str> {
        field(&self.headers, name)
    }
}

fn field<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(field, _)| field == name)
        .map(|(_, value)| value.as_str())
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
    Ok(Some(Head {
        method: method.to_string(),
        target: target.to_string(),
        headers: read_fields(input)?,
    }))
}

/// Read a response head, up to the blank line before its body.
pub(crate) fn read_status<R: BufRead>(input: &mut R) -> Result<Status, HeadError> {
    let start = read_line(input)?;
    let mut fields = start.split_whitespace();
    let code = match (fields.next(), fields.next()) {
        (Some(version), Some(code)) if version.starts_with("HTTP/") => {
            code.parse().map_err(|_| HeadError::Malformed)?
        }
        _ => return Err(HeadError::Malformed),
    };
    Ok(Status {
        code,
        headers: read_fields(input)?,
    })
}

// Header fields up to the blank line that ends them.
fn read_fields<R: BufRead>(input: &mut R) -> Result<Vec<(String, String)>, HeadError> {
    let mut headers = Vec::new();
    loop {
        let line = read_line(input)?;
        let line = line.trim_end_matches(['\r', '\n']);
        if line.is_empty() {
            return Ok(headers);
        }
        if headers.len() == MAX_HEADERS {
            return Err(HeadError::TooLarge);
        }
        let (name, value) = line.split_once(':').ok_or(HeadError::Malformed)?;
        // A value loses only the spaces and tabs around it, so text another
        // alphabet counts as space is kept.
        let value = value.trim_matches([' ', '\t']);
        headers.push((name.trim().to_ascii_lowercase(), value.to_string()));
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

/// What the tool's server names itself in every response.
pub(crate) const SERVER: &str = "concinnity";

// Sent with every response the tool's server writes: its name, no sniffing a
// body as another type, no referrer leaving the page, and no page framing it.
const COMMON_FIELDS: &str = "X-Content-Type-Options: nosniff\r\n\
     Referrer-Policy: no-referrer\r\n\
     X-Frame-Options: DENY\r\n";

/// Write a response head for a body of `length` bytes, which the caller writes
/// after it. `fields` are header lines, each ended, beside the usual ones.
pub(crate) fn write_head<W: Write>(
    output: &mut W,
    code: u16,
    fields: &str,
    length: usize,
) -> io::Result<()> {
    write!(
        output,
        "HTTP/1.1 {code} {}\r\nServer: {SERVER}\r\n{COMMON_FIELDS}{fields}\
         Content-Length: {length}\r\nConnection: close\r\n\r\n",
        reason(code)
    )
}

/// Write the response head that turns the connection into a WebSocket, whose
/// frames the caller writes after it.
pub(crate) fn write_upgrade_head<W: Write>(output: &mut W, fields: &str) -> io::Result<()> {
    write!(
        output,
        "HTTP/1.1 101 Switching Protocols\r\nServer: {SERVER}\r\n{COMMON_FIELDS}{fields}\
         Upgrade: websocket\r\nConnection: Upgrade\r\n\r\n"
    )?;
    output.flush()
}

/// Write a whole response whose body is `text`, plain text for a person.
pub(crate) fn write_text<W: Write>(
    output: &mut W,
    code: u16,
    fields: &str,
    text: &str,
) -> io::Result<()> {
    let fields = format!("{fields}Content-Type: text/plain; charset=utf-8\r\n");
    write_head(output, code, &fields, text.len())?;
    output.write_all(text.as_bytes())?;
    output.flush()
}

fn reason(code: u16) -> &'static str {
    match code {
        200 => "OK",
        202 => "Accepted",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        411 => "Length Required",
        413 => "Payload Too Large",
        426 => "Upgrade Required",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Error",
    }
}

/// The media type a browser needs for a file, by its extension. A module must be
/// `application/wasm` for the browser to compile it as it downloads.
pub(crate) fn content_type(path: &Path) -> &'static str {
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    match extension.as_str() {
        "html" | "htm" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "wasm" => "application/wasm",
        "json" | "map" => "application/json",
        "css" => "text/css; charset=utf-8",
        "txt" => "text/plain; charset=utf-8",
        "png" => "image/png",
        "svg" => "image/svg+xml",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        _ => "application/octet-stream",
    }
}

/// `text` as a field value can carry it: `%`, whitespace and the ASCII
/// control characters written as `%` and two hex digits per byte, so nothing
/// ends the line or is trimmed. Every other character is kept, so text grows
/// only by what it escapes.
pub(crate) fn encode_field(text: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut encoded = String::with_capacity(text.len());
    for c in text.chars() {
        if c == '%' || c.is_whitespace() || c.is_ascii_control() {
            for &byte in c.encode_utf8(&mut [0; 4]).as_bytes() {
                encoded.push('%');
                encoded.push(char::from(HEX[usize::from(byte >> 4)]));
                encoded.push(char::from(HEX[usize::from(byte & 0xf)]));
            }
        } else {
            encoded.push(c);
        }
    }
    encoded
}

/// The text `encode_field` wrote as `field`, `None` when it is not one.
pub(crate) fn decode_field(field: &str) -> Option<String> {
    let mut bytes = Vec::with_capacity(field.len());
    let mut rest = field.bytes();
    while let Some(byte) = rest.next() {
        if byte == b'%' {
            let digits = [rest.next()?, rest.next()?];
            let digits = std::str::from_utf8(&digits).ok()?;
            bytes.push(u8::from_str_radix(digits, 16).ok()?);
        } else {
            bytes.push(byte);
        }
    }
    String::from_utf8(bytes).ok()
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
    fn a_value_loses_only_the_spaces_and_tabs_around_it() {
        let read = head("GET / HTTP/1.1\r\nX-Folder: \t/a\u{a0} \r\n\r\n")
            .unwrap()
            .unwrap();
        assert_eq!(read.header("x-folder"), Some("/a\u{a0}"));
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
    fn a_response_head_carries_its_status_and_fields() {
        let read = read_status(&mut Cursor::new(
            "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n".to_string(),
        ))
        .unwrap();
        assert_eq!(read.code, 401);
        assert_eq!(read.header("content-length"), Some("0"));
        for start in ["", "GET / HTTP/1.1\r\n\r\n", "HTTP/1.1 OK\r\n\r\n"] {
            assert_eq!(
                read_status(&mut Cursor::new(start.to_string())),
                Err(HeadError::Malformed),
                "{start}"
            );
        }
    }

    #[test]
    fn a_response_carries_its_reason_length_and_the_security_fields() {
        let mut output = Vec::new();
        write_text(&mut output, 401, "WWW-Authenticate: Bearer\r\n", "no token").unwrap();
        let text = String::from_utf8(output).unwrap();
        assert!(text.starts_with("HTTP/1.1 401 Unauthorized\r\n"), "{text}");
        for field in [
            "WWW-Authenticate: Bearer\r\n",
            "Server: concinnity\r\n",
            "Content-Length: 8\r\n",
            "X-Content-Type-Options: nosniff\r\n",
            "X-Frame-Options: DENY\r\n",
        ] {
            assert!(text.contains(field), "{field}: {text}");
        }
        assert!(text.ends_with("\r\n\r\nno token"), "{text}");
    }

    #[test]
    fn a_module_is_served_as_wasm() {
        assert_eq!(content_type(Path::new("a/b_bg.wasm")), "application/wasm");
        assert_eq!(
            content_type(Path::new("INDEX.HTML")),
            "text/html; charset=utf-8"
        );
        assert_eq!(content_type(Path::new("font.woff2")), "font/woff2");
        assert_eq!(
            content_type(Path::new("data/0")),
            "application/octet-stream"
        );
    }

    #[test]
    fn the_path_drops_the_query_and_the_authority() {
        assert_eq!(path_of("/mcp?x=1"), "/mcp");
        assert_eq!(path_of("/a#frag"), "/a");
        assert_eq!(path_of("http://127.0.0.1:8777/mcp"), "/mcp");
        assert_eq!(path_of("http://127.0.0.1:8777"), "/");
    }

    #[test]
    fn a_field_carries_any_text_and_gives_it_back() {
        for text in [
            "/work/arena",
            "C:\\work\\a b",
            "/tmp/a\nb",
            "/tmp/50%",
            "/caf\u{e9}",
            " /work/arena ",
            "/tmp/arena\u{a0}",
        ] {
            let encoded = encode_field(text);
            assert!(
                !encoded.contains(|c: char| c.is_whitespace() || c.is_ascii_control()),
                "{encoded}"
            );
            assert_eq!(decode_field(&encoded).as_deref(), Some(text));
        }
        assert_eq!(encode_field("/work/arena"), "/work/arena");
        assert_eq!(encode_field("/tmp/a\nb"), "/tmp/a%0Ab");
        assert_eq!(encode_field("/work/arena "), "/work/arena%20");
        assert_eq!(encode_field("/tmp/arena\u{a0}"), "/tmp/arena%C2%A0");
        let long = format!("/{}", "\u{e9}".repeat(3000));
        assert_eq!(
            encode_field(&long),
            long,
            "only what HTTP cannot carry is escaped"
        );
        for broken in ["%", "%4", "%zz", "%FF"] {
            assert_eq!(decode_field(broken), None, "{broken}");
        }
    }
}
