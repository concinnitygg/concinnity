//! `GET /events`: the feed as Server-Sent Events, the kept events first and
//! then each new one, for as long as the page holds the connection. A comment
//! line opens the stream, since some browsers hold the response until its body
//! starts, and another now and then finds a page that has gone.

use std::io::{self, Write};
use std::sync::mpsc::RecvTimeoutError;
use std::time::Duration;

use super::super::feed::{Feed, Text};
use crate::http::write_open_head;

/// How long the stream stays quiet before it checks the page is still there.
pub(super) const KEEP_ALIVE: Duration = Duration::from_secs(15);

/// Stream `feed` to `output` until the page goes, or the feed drops it for
/// falling behind.
pub(super) fn serve<W: Write>(
    feed: &Feed,
    fields: &str,
    keep_alive: Duration,
    output: &mut W,
) -> io::Result<()> {
    let subscription = feed.subscribe();
    let fields = format!("{fields}Content-Type: text/event-stream\r\nCache-Control: no-store\r\n");
    write_open_head(output, &fields)?;
    comment(output, "open")?;
    for text in &subscription.backlog {
        send(output, text)?;
    }
    loop {
        match subscription.events.recv_timeout(keep_alive) {
            Ok(text) => send(output, &text)?,
            Err(RecvTimeoutError::Timeout) => comment(output, "still here")?,
            Err(RecvTimeoutError::Disconnected) => return Ok(()),
        }
    }
}

// A comment line, which the page skips.
fn comment<W: Write>(output: &mut W, text: &str) -> io::Result<()> {
    write!(output, ": {text}\n\n")?;
    output.flush()
}

// One event: its JSON on a `data` line, which holds no newline of its own.
fn send<W: Write>(output: &mut W, text: &Text) -> io::Result<()> {
    output.write_all(b"data: ")?;
    output.write_all(text.as_bytes())?;
    output.write_all(b"\n\n")?;
    output.flush()
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::{Receiver, Sender, channel};

    use serde_json::json;

    use super::super::super::feed::Event;
    use super::*;

    // A page that reads what the stream writes, and has gone once the test
    // drops its end.
    struct Page(Sender<Vec<u8>>);

    impl Write for Page {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0
                .send(bytes.to_vec())
                .map_err(|_| io::Error::from(io::ErrorKind::BrokenPipe))?;
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn read_until(written: &Receiver<Vec<u8>>, text: &mut String, wanted: &str) {
        while !text.contains(wanted) {
            let bytes = written.recv_timeout(Duration::from_secs(5)).expect("more");
            text.push_str(&String::from_utf8(bytes).unwrap());
        }
    }

    fn settings(port: u16) -> Event<'static> {
        Event::Settings {
            values: json!({ "port": port }),
        }
    }

    #[test]
    fn the_kept_events_come_first_then_each_new_one_until_the_page_goes() {
        let feed = Feed::default();
        feed.publish(&settings(1));
        let (sender, written) = channel();
        let streaming = {
            let feed = feed.clone();
            std::thread::spawn(move || {
                serve(&feed, "X-Beside: 1\r\n", KEEP_ALIVE, &mut Page(sender))
            })
        };
        let mut text = String::new();
        read_until(&written, &mut text, r#"{"port":1}"#);
        assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");
        assert!(text.contains("Content-Type: text/event-stream\r\n"));
        assert!(text.contains("X-Beside: 1\r\n"));
        assert!(!text.contains("Content-Length"), "{text}");
        assert!(text.contains("\r\n\r\n: open\n\ndata: "), "{text}");

        feed.publish(&settings(2));
        read_until(&written, &mut text, "{\"port\":2}}\n\n");
        assert!(
            text.ends_with("data: {\"seq\":2,\"kind\":\"settings\",\"values\":{\"port\":2}}\n\n"),
            "{text}"
        );

        drop(written);
        feed.publish(&settings(3));
        assert!(streaming.join().unwrap().is_err(), "the page is gone");
    }

    // With no kept events, the body still starts at once.
    #[test]
    fn a_stream_opens_with_a_comment() {
        let (sender, written) = channel();
        std::thread::spawn(move || serve(&Feed::default(), "", KEEP_ALIVE, &mut Page(sender)));
        let mut text = String::new();
        read_until(&written, &mut text, "\r\n\r\n: open\n\n");
    }

    #[test]
    fn a_quiet_stream_checks_the_page_is_there() {
        let feed = Feed::default();
        let (sender, written) = channel();
        std::thread::spawn(move || serve(&feed, "", Duration::from_millis(5), &mut Page(sender)));
        let mut text = String::new();
        read_until(&written, &mut text, ": still here\n\n");
    }
}
