//! Log output for a browser, which has no stdout: each event becomes one
//! console call at the event's level.

// One event's formatted text. A writer may receive an event over several
// writes, and it ends with the newline a console line already implies.
#[derive(Default)]
struct EventText(Vec<u8>);

impl EventText {
    // Add the next piece of the event.
    fn push(&mut self, bytes: &[u8]) {
        self.0.extend_from_slice(bytes);
    }

    // Hand the event to `send` as one line, unless nothing was written.
    fn send_line(&self, send: impl FnOnce(&str)) {
        let text = String::from_utf8_lossy(&self.0);
        let line = text.trim_end_matches('\n');
        if !line.is_empty() {
            send(line);
        }
    }
}

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
pub(crate) use browser::ConsoleLog;

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
mod browser {
    use super::EventText;
    use concinnity_host::console::{self, Level};
    use tracing_subscriber::fmt::MakeWriter;

    // The writer the formatter is handed for one event: the text, sent to the
    // console when the event is complete.
    pub(crate) struct ConsoleEvent {
        level: Level,
        text: EventText,
    }

    impl std::io::Write for ConsoleEvent {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.text.push(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl Drop for ConsoleEvent {
        fn drop(&mut self) {
            self.text.send_line(|line| console::write(self.level, line));
        }
    }

    /// The browser console as a log destination.
    pub(crate) struct ConsoleLog;

    impl<'a> MakeWriter<'a> for ConsoleLog {
        type Writer = ConsoleEvent;

        fn make_writer(&'a self) -> Self::Writer {
            ConsoleEvent {
                level: Level::Info,
                text: EventText::default(),
            }
        }

        fn make_writer_for(&'a self, meta: &tracing::Metadata<'_>) -> Self::Writer {
            let level = match *meta.level() {
                tracing::Level::ERROR => Level::Error,
                tracing::Level::WARN => Level::Warn,
                tracing::Level::INFO => Level::Info,
                tracing::Level::DEBUG | tracing::Level::TRACE => Level::Debug,
            };
            ConsoleEvent {
                level,
                text: EventText::default(),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sent(text: &EventText) -> Option<String> {
        let mut line = None;
        text.send_line(|sent| line = Some(sent.to_owned()));
        line
    }

    #[test]
    fn an_event_written_in_pieces_is_one_line_without_its_newline() {
        let mut text = EventText::default();
        text.push(b" INFO world: ");
        text.push(b"started\n");
        assert_eq!(sent(&text).as_deref(), Some(" INFO world: started"));
    }

    #[test]
    fn an_event_with_no_text_sends_nothing() {
        let mut text = EventText::default();
        assert_eq!(sent(&text), None);
        text.push(b"\n");
        assert_eq!(sent(&text), None);
    }

    #[test]
    fn invalid_utf8_still_reaches_the_console() {
        let mut text = EventText::default();
        text.push(b"bad \xff byte\n");
        assert_eq!(sent(&text).as_deref(), Some("bad \u{fffd} byte"));
    }
}
