use std::collections::VecDeque;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use concinnity_runtime::runloop::StopCause;
use serde_json::{Value, json};

use super::super::child::Process;
use super::super::wire::{self, FromChild, Notice};
use super::watchdog::Watchdog;
use super::{fake, serve};
use crate::session::{FAKE_GRAPHICS_API, FakeApp, SessionSpec, Source};
use crate::status::State;

// The server's end of a fake child.
struct Server {
    input: Box<dyn Write + Send>,
    output: BufReader<Box<dyn Read + Send>>,
    process: Box<dyn Process>,
    next: u64,
    // Notices read while waiting for a reply.
    heard: VecDeque<Notice>,
}

impl Server {
    fn start(app: FakeApp) -> Self {
        let spec = SessionSpec::new("/work/arena", Source::App(None));
        let child = fake::spawn(spec, app).expect("started");
        Self {
            input: child.input,
            output: BufReader::new(child.output),
            process: child.process,
            next: 0,
            heard: VecDeque::new(),
        }
    }

    fn send(&mut self, name: &str, arguments: &Value) -> u64 {
        self.next += 1;
        let arguments = arguments.as_object().cloned().unwrap_or_default();
        writeln!(self.input, "{}", wire::request(self.next, name, arguments)).expect("sent");
        self.next
    }

    // The next line the child wrote, `None` once it wrote no more.
    fn next(&mut self) -> Option<FromChild> {
        let mut line = String::new();
        let read = self.output.read_line(&mut line).expect("a line");
        (read > 0).then(|| wire::parse(&line).expect("the protocol"))
    }

    // The next notice, skipping the status lines and logs of the open.
    fn notice(&mut self) -> Notice {
        if let Some(notice) = self.heard.pop_front() {
            return notice;
        }
        loop {
            match self.next().expect("a notice") {
                FromChild::Notice(Notice::Status { .. } | Notice::Log(_)) => {}
                FromChild::Notice(notice) => return notice,
                FromChild::Reply { id, .. } => panic!("an unasked reply {id}"),
            }
        }
    }

    // Call `name`, skipping the notices before its reply, and read the reply's
    // fields, or its error.
    fn call(&mut self, name: &str, arguments: &Value) -> Result<Value, String> {
        let asked = self.send(name, arguments);
        loop {
            match self.next().expect("a reply") {
                FromChild::Reply { id, result } if id == asked => {
                    let result = result?;
                    let text = result["content"][0]["text"].as_str().expect("text");
                    let reply: Value = serde_json::from_str(text).expect("JSON");
                    return if result["isError"] == true {
                        Err(reply["error"].as_str().expect("an error").to_string())
                    } else {
                        Ok(reply)
                    };
                }
                FromChild::Reply { id, .. } => panic!("a reply to {id}, not {asked}"),
                FromChild::Notice(Notice::Status { .. } | Notice::Log(_)) => {}
                FromChild::Notice(notice) => self.heard.push_back(notice),
            }
        }
    }

    fn opened(&mut self) -> Value {
        match self.notice() {
            Notice::Opened {
                fields: Some(fields),
                error: None,
            } => fields,
            other => panic!("not opened: {other:?}"),
        }
    }
}

#[test]
fn the_child_opens_steps_answers_verbs_and_closes() {
    let mut server = Server::start(FakeApp::default());
    let opened = server.opened();
    assert_eq!(opened["world"], "fake.jsonl");
    assert_eq!(
        opened["graphics_api"],
        FAKE_GRAPHICS_API.key(),
        "the one it opened on"
    );
    assert_eq!(opened["play"], false);

    let step = server
        .call("session-step", &json!({ "frames": 150 }))
        .expect("stepped");
    assert_eq!(step["frames"], 150);
    assert!(step["frame"].as_u64().expect("a frame") >= 151, "{step}");
    assert!(server.call("state", &json!({})).expect("a verb")["frame"].is_u64());

    let closed = server.call("session-close", &json!({})).expect("closed");
    assert_eq!(closed["end"], "closed");
    match server.heard.pop_back().expect("an end") {
        Notice::Ended { end, errors } => {
            assert_eq!(end, "closed");
            assert!(errors.is_empty());
        }
        other => panic!("not ended: {other:?}"),
    }
    assert_eq!(
        server.process.wait(),
        super::super::child::exit::Exit::Code(0)
    );
}

#[test]
fn the_child_answers_only_the_tools_it_serves() {
    let mut server = Server::start(FakeApp::default());
    server.opened();
    let refused = server.call("session-restart", &json!({})).unwrap_err();
    assert_eq!(refused, "unknown tool: session-restart");
    server.call("session-close", &json!({})).expect("closed");
}

#[test]
fn the_child_says_it_is_alive_with_its_frames() {
    let mut server = Server::start(FakeApp::default());
    server.opened();
    server
        .call("session-step", &json!({ "frames": 3 }))
        .expect("stepped");
    match server.notice() {
        Notice::Heartbeat {
            frame,
            errors,
            capped,
        } => {
            assert!(frame >= 4, "{frame}");
            assert!(errors.is_empty() && capped.is_empty());
        }
        other => panic!("not a heartbeat: {other:?}"),
    }
    server.call("session-close", &json!({})).expect("closed");
}

#[test]
fn an_app_that_cannot_start_says_so_and_the_child_ends() {
    let mut server = Server::start(FakeApp {
        refuses: Some("no window platform"),
        ..FakeApp::default()
    });
    match server.notice() {
        Notice::Opened {
            fields: None,
            error: Some(error),
        } => assert_eq!(error, "the session did not start: no window platform"),
        other => panic!("not refused: {other:?}"),
    }
    server.process.wait();
}

#[test]
fn an_app_that_ends_on_its_first_frame_never_opened() {
    let mut server = Server::start(FakeApp {
        stops: Some((1, StopCause::WindowClosed)),
        ..FakeApp::default()
    });
    match server.notice() {
        Notice::Opened {
            error: Some(error), ..
        } => assert!(error.starts_with("the window was closed"), "{error}"),
        other => panic!("not refused: {other:?}"),
    }
    server.process.wait();
}

#[test]
fn an_app_that_ends_under_a_call_says_it_ended_before_failing_the_call() {
    let mut server = Server::start(FakeApp {
        logs: Some("a texture is missing"),
        stops: Some((10, StopCause::DeviceLost("removed".to_string()))),
        ..FakeApp::default()
    });
    server.opened();
    let failed = server
        .call("session-step", &json!({ "frames": 1000 }))
        .unwrap_err();
    assert!(failed.starts_with("device lost (removed)"), "{failed}");
    let heard: Vec<&Notice> = server
        .heard
        .iter()
        .filter(|notice| !matches!(notice, Notice::Heartbeat { .. }))
        .collect();
    match heard.as_slice() {
        [Notice::Ended { end, errors }] => {
            assert_eq!(end, "device lost (removed)");
            assert_eq!(errors[0].message, "a texture is missing");
        }
        other => panic!("not ended first: {other:?}"),
    }
    server.process.wait();
}

#[test]
fn an_app_that_ends_by_itself_says_so_and_the_child_ends() {
    let mut server = Server::start(FakeApp::default());
    server.opened();
    server
        .call("shutdown", &json!({}))
        .expect("the verb answers");
    loop {
        match server.notice() {
            Notice::Heartbeat { .. } => {}
            Notice::Ended { end, .. } => break assert_eq!(end, "the app shut down"),
            other => panic!("not ended: {other:?}"),
        }
    }
    server.process.wait();
}

#[test]
fn a_server_that_is_gone_shuts_the_app_down() {
    let mut server = Server::start(FakeApp::default());
    server.opened();
    drop(std::mem::replace(&mut server.input, Box::new(io::sink())));
    // Hanging up and the watchdog both end it, whichever comes first.
    match server.notice() {
        Notice::Ended { end, .. } => assert!(end == "closed" || end == "the app shut down"),
        other => panic!("not ended: {other:?}"),
    }
    server.process.wait();
}

#[test]
fn the_open_reports_its_status_lines() {
    let mut server = Server::start(FakeApp::default());
    match server.next() {
        Some(FromChild::Notice(Notice::Status {
            line,
            progress,
            state,
        })) => {
            assert_eq!(line, fake::COOKING);
            assert_eq!(progress, Some(0.5));
            assert_eq!(state, State::Running);
        }
        other => panic!("not a status line: {other:?}"),
    }
    server.opened();
    server.call("session-close", &json!({})).expect("closed");
}

// Whether a child given `input` opened its session, and what it wrote.
fn serve_given(input: &str) -> (bool, Vec<u8>) {
    let opened = Arc::new(AtomicBool::new(false));
    let output = Arc::new(Mutex::new(Vec::new()));
    let spec = SessionSpec::new("/work/arena", Source::App(None));
    let opens = Arc::clone(&opened);
    serve(
        spec,
        move |_, _| {
            opens.store(true, Ordering::SeqCst);
            Err(io::Error::other("refused"))
        },
        io::Cursor::new(input.as_bytes().to_vec()),
        &output,
        &Watchdog::new(Duration::ZERO, || {}),
    );
    let written = output.lock().expect("unpoisoned").clone();
    (opened.load(Ordering::SeqCst), written)
}

#[test]
fn a_child_whose_input_ends_before_the_start_line_does_nothing() {
    assert_eq!(serve_given(""), (false, Vec::new()));
}

#[test]
fn a_child_whose_first_line_is_not_the_start_line_does_nothing() {
    let call = wire::request(1, "state", serde_json::Map::new());
    assert_eq!(serve_given(&format!("{call}\n")), (false, Vec::new()));
}

#[test]
fn a_child_opens_once_told_to_start() {
    let (opened, written) = serve_given(&format!("{}\n", wire::START));
    assert!(opened);
    let written = String::from_utf8(written).expect("text");
    assert!(
        written.contains("the session did not open: refused"),
        "{written}"
    );
}
