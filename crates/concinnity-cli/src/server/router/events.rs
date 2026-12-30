//! The feed at `/events`, over the page's WebSocket: the kept events first and
//! then each new one, a message each, until the page closes the connection or
//! goes. A frame the page skips now and then finds one that went silently.

use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::RecvTimeoutError;
use std::time::Duration;

use super::websocket;
use concinnity_api::feed::{Feed, Subscription};
use concinnity_host::thread::{ThreadRole, set_current_thread_role};

/// How long the connection stays quiet before it checks the page is still
/// there.
pub(super) const KEEP_ALIVE: Duration = Duration::from_secs(15);

/// Send `feed` over an open WebSocket until the page closes it or goes, or the
/// feed drops it for falling behind. A thread beside this one reads `input`,
/// and ends the page's subscription at its close, so this one alone writes.
pub(super) fn serve<R: BufRead + Send, W: Write>(
    feed: &Feed,
    keep_alive: Duration,
    input: &mut R,
    output: &mut W,
) -> io::Result<()> {
    let subscription = feed.subscribe();
    let id = subscription.id;
    let ended = AtomicBool::new(false);
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .name("server-http-read".to_string())
            .spawn_scoped(scope, || {
                set_current_thread_role(ThreadRole::Background);
                websocket::read_until_closed(input, &ended);
                feed.unsubscribe(id);
            })?;
        let sent = send(&subscription, keep_alive, output);
        ended.store(true, Ordering::Relaxed);
        sent
    })
}

// Send the subscription's events until they end, then close.
fn send<W: Write>(
    subscription: &Subscription,
    keep_alive: Duration,
    output: &mut W,
) -> io::Result<()> {
    for text in &subscription.backlog {
        websocket::send(output, text)?;
    }
    loop {
        match subscription.events.recv_timeout(keep_alive) {
            Ok(text) => websocket::send(output, &text)?,
            Err(RecvTimeoutError::Timeout) => websocket::keep_alive(output)?,
            Err(RecvTimeoutError::Disconnected) => return websocket::close(output),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufReader, Cursor, Read};
    use std::sync::mpsc::{Receiver, Sender, channel};

    use serde_json::json;

    use super::*;
    use concinnity_api::feed::Event;

    // A page that reads what the server writes, and has gone once the test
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

    // Each frame is written at once.
    fn next(written: &Receiver<Vec<u8>>) -> Vec<u8> {
        written.recv_timeout(Duration::from_secs(5)).expect("more")
    }

    fn message(text: &str) -> Vec<u8> {
        let mut frame = Vec::new();
        websocket::send(&mut frame, text).unwrap();
        frame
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
        let sending = {
            let feed = feed.clone();
            std::thread::spawn(move || send(&feed.subscribe(), KEEP_ALIVE, &mut Page(sender)))
        };
        let kept = r#"{"seq":1,"kind":"settings","values":{"port":1}}"#;
        assert_eq!(next(&written), message(kept));

        feed.publish(&settings(2));
        let new = r#"{"seq":2,"kind":"settings","values":{"port":2}}"#;
        assert_eq!(next(&written), message(new));

        drop(written);
        feed.publish(&settings(3));
        assert!(sending.join().unwrap().is_err(), "the page is gone");
    }

    #[test]
    fn a_quiet_connection_checks_the_page_is_there() {
        let feed = Feed::default();
        let (sender, written) = channel();
        std::thread::spawn(move || {
            send(
                &feed.subscribe(),
                Duration::from_millis(5),
                &mut Page(sender),
            )
        });
        let mut skipped = Vec::new();
        websocket::keep_alive(&mut skipped).unwrap();
        assert_eq!(next(&written), skipped);
    }

    // A page that has nothing more to say but holds the connection.
    struct Quiet;

    impl Read for Quiet {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            std::thread::sleep(Duration::from_millis(1));
            Err(io::ErrorKind::WouldBlock.into())
        }
    }

    #[test]
    fn a_pages_close_is_answered_with_one() {
        let (sender, written) = channel();
        std::thread::spawn(move || {
            // A masked pong that holds a close's first byte, then a masked close.
            let pong = [0x8a, 0x82, 1, 2, 3, 4, 0x88, 0x80];
            let close = [0x88, 0x82, 1, 2, 3, 4, 2, 0xea];
            let sent = Cursor::new([pong, close].concat());
            let mut input = BufReader::new(sent.chain(Quiet));
            serve(&Feed::default(), KEEP_ALIVE, &mut input, &mut Page(sender))
        });
        assert_eq!(next(&written), [0x88, 0]);
    }
}
