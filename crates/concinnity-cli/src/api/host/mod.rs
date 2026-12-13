//! The host behind `cn serve` and `cn mcp`: opens sessions,
//! hands the open one its calls, and closes it, one session at a time.
//!
//! Every transport puts its calls on one queue. The host's thread, which on
//! macOS must be the main one, waits on the queue while no session is open. While
//! one is, that thread runs the app and the queue is read by the thread driving
//! the session. An app that ends by itself puts a wake on the queue, so the
//! driving thread returns without polling. Each call carries its own way back to
//! the client that made it.

pub(in crate::api) mod projects;
mod running;
#[cfg(test)]
mod tests;
pub(crate) mod tools;

use std::io;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, channel};

use concinnity_core::platform::Platform;
use concinnity_engine::launch::LaunchRequest;
use serde_json::{Map, Value, json};

use super::feed::{Event as FeedEvent, Feed};
use super::transport::server::{Executor, Reply};
use super::transport::tools::call_result;
use crate::session::{LoggedError, Session, SessionEnd, SessionSpec};
use running::{Done, Running};
use tools::{Asked, Defaults, SessionCall};

const NO_SESSION: &str = "no session is open; call session-open first";

/// One `tools/call`, and where its result goes.
struct Call {
    name: String,
    arguments: Map<String, Value>,
    reply: Reply,
}

impl Call {
    fn answer(self, reply: Result<Value, String>) {
        self.reply.send(call_result(reply));
    }
}

enum Event {
    Call(Call),
    // The app ended. It only wakes the driving thread, which reads the reason
    // off the session, so one left over from an earlier session means nothing.
    Ended,
    // The client that spawned the server closed its stdin.
    Hangup,
}

/// The transports' end of the host's queue.
#[derive(Clone)]
pub(super) struct Calls(Sender<Event>);

impl Calls {
    /// The client is gone: close the session and end the host, once every call
    /// queued before this is answered.
    pub(super) fn hang_up(&self) {
        self.send(Event::Hangup);
    }

    // A host that is gone answers nothing more: dropping the event drops its
    // reply, which tells a transport waiting on it.
    #[expect(
        clippy::let_underscore_must_use,
        reason = "a send fails only once the host is gone"
    )]
    fn send(&self, event: Event) {
        let _ = self.0.send(event);
    }
}

impl Executor for Calls {
    fn call(&self, name: &str, arguments: Map<String, Value>, reply: Reply) {
        self.send(Event::Call(Call {
            name: name.to_string(),
            arguments,
            reply,
        }));
    }
}

/// When a session draws its frames.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pace {
    /// While a call is in flight or when a step asks.
    Gated,
    /// Freely, for a person to play.
    Play,
    /// Freely, through its benchmark.
    Bench,
}

impl Pace {
    fn of(spec: &SessionSpec) -> Self {
        if spec.launch.benchmarks() {
            Self::Bench
        } else if spec.play {
            Self::Play
        } else {
            Self::Gated
        }
    }
}

/// What a session was opened on, for its replies.
struct Opened {
    world: PathBuf,
    project: PathBuf,
    graphics_api: &'static str,
    graphics_validation: bool,
    pace: Pace,
    // Whether it is the demo's.
    demo: bool,
}

impl Opened {
    fn fields(&self) -> Value {
        json!({
            "world": self.world.to_string_lossy(),
            "project": self.project.to_string_lossy(),
            "graphics_api": self.graphics_api,
            "graphics_validation": self.graphics_validation,
            "play": self.pace != Pace::Gated,
            "bench": self.pace == Pace::Bench,
            "demo": self.demo,
        })
    }
}

/// A session that ended by itself, reported until it is closed or another has
/// opened. An open that fails leaves it.
struct Past {
    end: SessionEnd,
    errors: Vec<LoggedError>,
}

/// Opens sessions with `open` and answers calls until it is hung up on, telling
/// the feed as each session opens and ends.
pub(super) struct Host<O> {
    events: Receiver<Event>,
    calls: Calls,
    defaults: Defaults,
    open: O,
    past: Option<Past>,
    feed: Feed,
}

impl<O: FnMut(SessionSpec) -> io::Result<Session>> Host<O> {
    pub(super) fn new(defaults: Defaults, open: O, feed: Feed) -> Self {
        let (sender, events) = channel();
        Self {
            events,
            calls: Calls(sender),
            defaults,
            open,
            past: None,
            feed,
        }
    }

    /// The end of the queue a transport puts its calls on.
    pub(super) fn calls(&self) -> Calls {
        self.calls.clone()
    }

    /// The folders its sessions may open.
    pub(super) fn projects(&self) -> projects::Projects {
        self.defaults.projects.clone()
    }

    /// Have every session render with `api`.
    pub(super) fn render_with(&mut self, api: Platform) {
        self.defaults.launch.graphics_api = Some(api);
    }

    /// Answer calls on this thread until hung up on.
    pub(super) fn run(mut self) {
        // A call the last session's driver took after its app had ended.
        let mut held = None;
        loop {
            let call = match held
                .take()
                .map_or_else(|| self.events.recv(), |c| Ok(Event::Call(c)))
            {
                Ok(Event::Call(call)) => call,
                Ok(Event::Ended) => continue,
                Ok(Event::Hangup) | Err(_) => return,
            };
            match self.idle(call) {
                After::Idle => {}
                After::Call(call) => held = Some(call),
                After::Hangup => return,
            }
        }
    }

    // Answer one call with no session open.
    fn idle(&mut self, mut call: Call) -> After {
        let Some(tool) = tools::find(&call.name) else {
            call.answer(Err(self.no_session()));
            return After::Idle;
        };
        let args = match tool.arguments(std::mem::take(&mut call.arguments)) {
            Ok(args) => args,
            Err(e) => {
                call.answer(Err(e));
                return After::Idle;
            }
        };
        match tool.run {
            SessionCall::Open => match tools::asked(args, &self.defaults) {
                Ok(asked) => return self.session(asked, call),
                Err(e) => call.answer(Err(e)),
            },
            SessionCall::Status => call.answer(Ok(self.idle_status())),
            SessionCall::Step => call.answer(Err(self.no_session())),
            SessionCall::Close => match self.past.take() {
                Some(past) => self.report_close(call, &past.end, &past.errors),
                None => call.answer(Err(NO_SESSION.to_string())),
            },
        }
        After::Idle
    }

    // Open a session, answer `opening` once it has drawn, and run it to its end
    // on this thread.
    fn session(&mut self, asked: Asked, opening: Call) -> After {
        let Asked { spec, demo } = asked;
        let project = spec.project.clone();
        let pace = Pace::of(&spec);
        let graphics_validation = LaunchRequest {
            args: spec.launch.clone(),
            ..Default::default()
        }
        .resolve_validation();
        let session = match (self.open)(spec) {
            Ok(session) => session,
            Err(e) => {
                opening.answer(Err(format!("the session did not open: {e}")));
                return After::Idle;
            }
        };
        let opened = Opened {
            world: session.world().to_path_buf(),
            project,
            graphics_api: concinnity_runtime::platform::current().key(),
            graphics_validation,
            pace,
            demo,
        };
        let mut status = opened.fields();
        status["open"] = json!(true);
        self.announce(&status);

        let mut opening = Some(opening);
        let calls = self.calls.clone();
        let ran = session.run_waking(
            || calls.send(Event::Ended),
            |driver| Running::new(driver, &opened, &mut self.events).drive(&mut opening),
        );
        let ran = match ran {
            Ok(ran) => ran,
            Err(e) => {
                // The report of any session before stays, as `session-status`
                // keeps it; the opening call carries why this one failed.
                self.announce(&self.idle_status());
                if let Some(opening) = opening {
                    opening.answer(Err(format!("the session did not start: {e}")));
                }
                return After::Idle;
            }
        };
        match ran.value {
            Done::Close(call) => {
                self.past = None;
                self.report_close(call, &ran.end, &ran.errors);
                After::Idle
            }
            Done::Hangup => After::Hangup,
            Done::Ended(call) => {
                self.past = Some(Past {
                    end: ran.end,
                    errors: ran.errors,
                });
                self.announce(&self.idle_status());
                call.map_or(After::Idle, After::Call)
            }
        }
    }

    fn announce(&self, status: &Value) {
        self.feed.publish(&FeedEvent::Session { status });
    }

    // Answer `call` with how the session it closed went, and tell the feed the
    // session is closed with that report.
    fn report_close(&self, call: Call, end: &SessionEnd, errors: &[LoggedError]) {
        let report = closed(end, errors);
        let mut status = report.clone();
        status["open"] = json!(false);
        self.announce(&status);
        call.answer(Ok(report));
    }

    fn no_session(&self) -> String {
        self.past
            .as_ref()
            .map_or_else(|| NO_SESSION.to_string(), |past| ended(&past.end))
    }

    fn idle_status(&self) -> Value {
        match &self.past {
            None => json!({ "open": false }),
            Some(past) => json!({
                "open": false,
                "ended": ended(&past.end),
                "errors": errors_json(&past.errors),
            }),
        }
    }
}

// What the host does after a call made with no session open.
enum After {
    Idle,
    Call(Call),
    Hangup,
}

// What a call is told once its session ended by itself.
fn ended(end: &SessionEnd) -> String {
    format!("{end}; the session has ended, call session-open to start another")
}

// What `session-close` answers, whether it ended the session or found it ended.
fn closed(end: &SessionEnd, errors: &[LoggedError]) -> Value {
    json!({ "end": end.to_string(), "errors": errors_json(errors) })
}

fn errors_json(errors: &[LoggedError]) -> Value {
    errors
        .iter()
        .map(|e| json!({ "key": e.key, "message": e.message, "count": e.count }))
        .collect()
}
