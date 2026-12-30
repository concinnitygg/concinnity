//! The server's end of a WebSocket ([RFC 6455]) that only the server sends
//! messages on: the handshake, then unmasked frames. What the page sends is
//! read only to find its close, which the server has to answer: a browser that
//! waits for the answer in vain holds back its next connections.
//!
//! [RFC 6455]: https://www.rfc-editor.org/rfc/rfc6455

use std::io::{self, BufRead, ErrorKind, Write};
use std::sync::atomic::{AtomicBool, Ordering};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use sha1::{Digest, Sha1};

use crate::http::{Head, write_upgrade_head};

// The subprotocol the server speaks, and what the page puts before its token
// to offer it as another: a page cannot set a WebSocket's other headers.
const PROTOCOL: &str = "concinnity";
const BEARER: &str = "bearer.";

// The one version of the protocol there is.
const VERSION: &str = "13";

/// The header lines that tell a client which upgrade is wanted.
pub(super) const WANTED: &str = "Upgrade: websocket\r\nSec-WebSocket-Version: 13\r\n";

// What the protocol has a server append to a client's key.
const ACCEPT_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

// The kinds of frame sent, each a whole message.
const TEXT: u8 = 0x81;
const CLOSE: u8 = 0x88;
const PONG: u8 = 0x8a;

// The bit that marks a client's payload as masked, as all of them are, and the
// bytes of its mask.
const MASKED: u8 = 0x80;
const MASK_BYTES: u8 = 4;

// The longest payload a control frame carries. A page sends no other kind, so
// a longer frame ends the connection.
const MAX_CONTROL: u8 = 125;

/// The token `head` offers among its subprotocols.
pub(super) fn token(head: &Head) -> Option<&str> {
    listed(head, "sec-websocket-protocol").find_map(|offered| offered.strip_prefix(BEARER))
}

/// The key of the WebSocket `head` asks for, or `None` when it asks for none
/// this server can open.
pub(super) fn key(head: &Head) -> Option<&str> {
    let wanted = listed(head, "upgrade").any(|to| to.eq_ignore_ascii_case("websocket"))
        && listed(head, "sec-websocket-protocol").any(|offered| offered == PROTOCOL)
        && head.header("sec-websocket-version") == Some(VERSION);
    head.header("sec-websocket-key").filter(|_| wanted)
}

// The comma-separated values of the field called `name`.
fn listed<'a>(head: &'a Head, name: &str) -> impl Iterator<Item = &'a str> {
    let values = head.header(name).unwrap_or_default();
    values.split(',').map(str::trim)
}

/// Open the WebSocket whose client sent `key`.
pub(super) fn accept<W: Write>(key: &str, output: &mut W) -> io::Result<()> {
    let digest = Sha1::new()
        .chain_update(key)
        .chain_update(ACCEPT_GUID)
        .finalize();
    let fields = format!(
        "Sec-WebSocket-Accept: {}\r\nSec-WebSocket-Protocol: {PROTOCOL}\r\n",
        BASE64.encode(digest)
    );
    write_upgrade_head(output, &fields)
}

/// Send `text` as one message.
pub(super) fn send<W: Write>(output: &mut W, text: &str) -> io::Result<()> {
    frame(output, TEXT, text.as_bytes())
}

/// Send what the client skips: a pong it did not ask for, which fails once the
/// client has gone.
pub(super) fn keep_alive<W: Write>(output: &mut W) -> io::Result<()> {
    frame(output, PONG, &[])
}

/// Read what the client sends, keeping none of it, until it closes the
/// WebSocket or goes, or `ended` is set. `input` gives up a quiet read now and
/// then, which is when `ended` is seen.
pub(super) fn read_until_closed<R: BufRead>(input: &mut R, ended: &AtomicBool) {
    while let Some(kind) = next_byte(input, ended) {
        let Some(length) = next_byte(input, ended) else {
            return;
        };
        if kind == CLOSE || length & MASKED == 0 || length & !MASKED > MAX_CONTROL {
            return;
        }
        for _ in 0..MASK_BYTES + (length & !MASKED) {
            if next_byte(input, ended).is_none() {
                return;
            }
        }
    }
}

// The next byte the client sends, or `None` once it has gone or `ended` is set.
fn next_byte<R: BufRead>(input: &mut R, ended: &AtomicBool) -> Option<u8> {
    while !ended.load(Ordering::Relaxed) {
        match input.fill_buf() {
            Ok(bytes) => {
                let byte = bytes.first().copied()?;
                input.consume(1);
                return Some(byte);
            }
            Err(e) => match e.kind() {
                ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted => {}
                _ => return None,
            },
        }
    }
    None
}

/// Say that nothing more is coming.
pub(super) fn close<W: Write>(output: &mut W) -> io::Result<()> {
    frame(output, CLOSE, &[])
}

// One frame, its length in as few bytes as hold it, written at once.
fn frame<W: Write>(output: &mut W, kind: u8, payload: &[u8]) -> io::Result<()> {
    let mut frame = Vec::with_capacity(payload.len() + 10);
    frame.push(kind);
    let length = payload.len();
    if let Some(short) = u8::try_from(length).ok().filter(|length| *length < 126) {
        frame.push(short);
    } else if let Ok(length) = u16::try_from(length) {
        frame.push(126);
        frame.extend_from_slice(&length.to_be_bytes());
    } else {
        frame.push(127);
        frame.extend_from_slice(&(length as u64).to_be_bytes());
    }
    frame.extend_from_slice(payload);
    output.write_all(&frame)?;
    output.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    // The key and answer the protocol's own specification gives.
    #[test]
    fn the_handshake_answers_the_clients_key() {
        let mut output = Vec::new();
        accept("dGhlIHNhbXBsZSBub25jZQ==", &mut output).unwrap();
        let text = String::from_utf8(output).unwrap();
        assert!(text.starts_with("HTTP/1.1 101 "), "{text}");
        for field in [
            "Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n",
            "Sec-WebSocket-Protocol: concinnity\r\n",
            "Upgrade: websocket\r\n",
            "Connection: Upgrade\r\n",
        ] {
            assert!(text.contains(field), "{field}: {text}");
        }
        assert!(text.ends_with("\r\n\r\n"), "{text}");
    }

    #[test]
    fn a_frame_gives_its_length_in_as_few_bytes_as_hold_it() {
        for (length, head) in [
            (0, vec![TEXT, 0]),
            (125, vec![TEXT, 125]),
            (126, vec![TEXT, 126, 0, 126]),
            (0xffff, vec![TEXT, 126, 0xff, 0xff]),
            (0x1_0000, vec![TEXT, 127, 0, 0, 0, 0, 0, 1, 0, 0]),
        ] {
            let text = "a".repeat(length);
            let mut output = Vec::new();
            send(&mut output, &text).unwrap();
            assert_eq!(output[..head.len()], head, "{length}");
            assert_eq!(&output[head.len()..], text.as_bytes(), "{length}");
        }
    }
}
