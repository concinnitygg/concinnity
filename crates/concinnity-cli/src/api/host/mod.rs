//! The host behind `cn serve` and `cn mcp`: opens sessions, hands the open one
//! its calls, and closes it, one session at a time. The vendor tools are
//! answered beside its queue.
//!
//! Each session runs in a child process the host starts and watches, so an app
//! that crashes or hangs leaves the server running. Every transport puts its
//! calls on one queue, which the host's thread reads. It forwards a session's
//! calls to its child and answers its own tools, so it never waits on the app:
//! a child that stops answering can still be stopped. Each call carries its
//! own way back to the client that made it.
//!
//!   session  the open session's child, from its start to its end
//!   child    a child as the host watches it
//!   control  the child's side: `cn run --control stdio`
//!   running  the child's thread that drives its app
//!   wire     what the host and a child say to each other

mod child;
pub(crate) mod control;
pub(in crate::api) mod projects;
mod running;
mod session;
#[cfg(test)]
mod tests;
pub(crate) mod tools;
pub(crate) mod vendor;
mod wire;

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::time::{Duration, Instant};

use concinnity_core::platform::Platform;
use serde_json::{Map, Value, json};

use super::console::settings::LiveSettings;
use super::feed::{Event as FeedEvent, Feed};
use super::transport::server::{Executor, Reply};
use super::transport::tools::{call_result, error_result};
use crate::session::{LoggedError, SessionSpec, Source};
use crate::status::Reporter;
use crate::vendor::MissingTool;
use child::Clock;

use child::health::State;
use session::{Live, Outcome, Over, Settled};
use tools::{Asked, Defaults, SessionCall};
use vendor::Vendor;

pub(in crate::api) use child::exit::{Exit, end_now};
pub(in crate::api) use child::{Process, Spawned, group, spawn, start};
pub(in crate::api) use wire::START;

const NO_SESSION: &str = "no session is open; call session-open first";

// The tool a restart opens the session again with.
const OPEN: &str = "session-open";

// What a call is told once the server is shutting down.
const ENDING: &str = "the server is shutting down";

// How often the host looks at a live child while nothing else happens.
const TICK: Duration = Duration::from_millis(250);

/// Who a call comes from, which decides what it may install.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::api) enum Caller {
    /// The server's own page, which may install the tools a session needs.
    Console,
    /// A worker of the page's prompt, looking at its own work.
    Look,
    /// An MCP client, which installs nothing.
    Mcp,
}

impl Caller {
    // Whether it may install the shader tools a session needs: the page's
    // user asked for what a worker of their prompt does.
    fn installs(self) -> bool {
        matches!(self, Self::Console | Self::Look)
    }
}

/// One `tools/call`, who made it, and where its result goes.
struct Call {
    name: String,
    arguments: Map<String, Value>,
    caller: Caller,
    reply: Reply,
}

impl Call {
    fn answer(self, reply: Result<Value, String>) {
        self.reply.send(call_result(reply));
    }

    // Fail with `error` and the fields a client can act on.
    fn fail_with(self, error: &str, fields: Value) {
        self.reply.send(error_result(error, fields));
    }
}

enum Event {
    Call(Call),
    // Something changed that the host reads off the session: a child opened,
    // ended or exited, or an app ended. One left over from an earlier session
    // means nothing.
    Wake,
    // The client that spawned the server closed its stdin, or Ctrl+C.
    Hangup,
}

/// One caller's end of the host's queue, and the vendor tools answered beside
/// it.
#[derive(Clone)]
pub(super) struct Calls {
    events: Sender<Event>,
    vendor: Vendor,
    caller: Caller,
}

impl Calls {
    /// The client is gone: stop the session and end the host, once every call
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
        let _ = self.events.send(event);
    }
}

impl Executor for Calls {
    fn call(&self, name: &str, arguments: Map<String, Value>, reply: Reply) {
        if let Some(tool) = vendor::find(name) {
            return self.vendor.call(tool, self.caller, arguments, reply);
        }
        self.send(Event::Call(Call {
            name: name.to_string(),
            arguments,
            caller: self.caller,
            reply,
        }));
    }
}

/// When a session draws its frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
    graphics_api: String,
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

// What a session runs, for a status line: the application or file its open
// named, else its project.
fn subject(asked: &Asked) -> String {
    let base = |path: &Path| {
        path.file_name()
            .unwrap_or(path.as_os_str())
            .to_string_lossy()
            .into_owned()
    };
    match &asked.spec.source {
        _ if asked.demo => "the demo".to_string(),
        Source::App(Some(app)) => app.clone(),
        Source::App(None) => base(&asked.spec.project),
        Source::File(file) => base(file),
    }
}

// What a session is doing once it has drawn, for a status line.
fn doing(asked: &Asked) -> String {
    let what = subject(asked);
    match Pace::of(&asked.spec) {
        Pace::Gated => format!("Opened {what}"),
        Pace::Play => format!("Playing {what}"),
        Pace::Bench => format!("Benchmarking {what}"),
    }
}

/// A session that is over, reported until it is closed or another has opened.
/// An open that fails leaves it.
#[derive(Debug, Clone)]
struct Past {
    // What it was asked to run.
    asked: Box<Asked>,
    end: String,
    errors: Vec<LoggedError>,
    // Whether its child exited without ending it.
    crashed: bool,
    exit: Option<Exit>,
    stderr: Vec<String>,
}

impl Past {
    fn state(&self) -> State {
        if self.crashed {
            State::Crashed
        } else {
            State::Ended
        }
    }

    // What `session-close` answers for it.
    fn report(&self) -> Value {
        let mut report = closed(&self.end, &self.errors);
        self.asked.tell(&mut report);
        report["state"] = json!(self.state());
        if let Some(exit) = self.exit {
            report["exit"] = exit.to_json();
            report["stderr_tail"] = json!(self.stderr);
        }
        report
    }
}

/// Starts a session's child with `spawn`, and answers calls until it is hung
/// up on, telling the feed as each session starts, opens and ends.
pub(super) struct Host<S> {
    events: Receiver<Event>,
    calls: Calls,
    defaults: Defaults,
    spawn: S,
    clock: Clock,
    live: Option<Live>,
    // Opens asked for while the live session opens, or before the children of
    // ended sessions have exited, and the calls made after one that waits for
    // those children. Answered in order once the wait is over.
    queued: VecDeque<Call>,
    // Children whose sessions ended, given a moment to exit before they are
    // killed.
    leaving: Vec<(child::Supervised, Instant)>,
    past: Option<Past>,
    // The arguments of the last open that started a child, which a restart
    // opens with again.
    last: Option<Map<String, Value>>,
    feed: Feed,
    // Hung up on: the session stops and the host returns.
    ending: bool,
}

impl<S: FnMut(&SessionSpec) -> std::io::Result<Spawned>> Host<S> {
    pub(super) fn new(defaults: Defaults, spawn: S, feed: Feed) -> Self {
        Self::with_clock(defaults, spawn, feed, Arc::new(Instant::now))
    }

    fn with_clock(defaults: Defaults, spawn: S, feed: Feed, clock: Clock) -> Self {
        let (sender, events) = channel();
        let vendor = Vendor::new(defaults.vendoring.clone(), feed.clone());
        Self {
            events,
            calls: Calls {
                events: sender,
                vendor,
                // Only ever wakes the host, so it carries the least trusted caller.
                caller: Caller::Mcp,
            },
            defaults,
            spawn,
            clock,
            live: None,
            leaving: Vec::new(),
            past: None,
            last: None,
            feed,
            ending: false,
            queued: VecDeque::new(),
        }
    }

    /// The end of the queue a transport puts `caller`'s calls on.
    pub(super) fn calls(&self, caller: Caller) -> Calls {
        Calls {
            caller,
            ..self.calls.clone()
        }
    }

    /// The folders its sessions may open.
    pub(super) fn projects(&self) -> projects::Projects {
        self.defaults.projects.clone()
    }

    /// The settings its sessions run under.
    pub(super) fn settings(&self) -> Arc<LiveSettings> {
        Arc::clone(&self.defaults.settings)
    }

    /// Answer calls on this thread until hung up on, then wait for the
    /// installs still running to answer. A session open then is stopped first,
    /// and the children of ended sessions are given their moment to exit.
    pub(super) fn run(mut self) {
        let vendor = self.calls.vendor.clone();
        self.serve();
        vendor.settle();
    }

    fn serve(&mut self) {
        loop {
            let watching = self.live.is_some() || !self.leaving.is_empty();
            let event = if watching {
                self.events.recv_timeout(TICK)
            } else {
                self.events
                    .recv()
                    .map_err(|_| RecvTimeoutError::Disconnected)
            };
            match event {
                Ok(Event::Call(call)) => self.dispatch(call),
                Ok(Event::Wake) | Err(RecvTimeoutError::Timeout) => {}
                Ok(Event::Hangup) | Err(RecvTimeoutError::Disconnected) => self.hang_up(),
            }
            self.settle();
            if self.ending && self.live.is_none() && self.leaving.is_empty() {
                return;
            }
        }
    }

    // Stop the session, if one is open, and end once it has stopped.
    fn hang_up(&mut self) {
        self.ending = true;
        let now = (self.clock)();
        if let Some(live) = &mut self.live {
            live.fail_held(ENDING);
            live.stop(now);
        }
    }

    // Answer `call`, or forward it to the session.
    fn dispatch(&mut self, mut call: Call) {
        let tool = tools::find(&call.name);
        let opens = tool.is_some_and(|tool| tool.run == SessionCall::Open);
        // An open still says what is wrong with what it asked for.
        if self.ending && !opens {
            return call.answer(Err(ENDING.to_string()));
        }
        let waits = if let Some(live) = &self.live {
            opens && live.opening()
        } else {
            let status = tool.is_some_and(|tool| tool.run == SessionCall::Status);
            !self.leaving.is_empty() && (opens || !self.queued.is_empty() && !status)
        };
        if waits {
            return self.queued.push_back(call);
        }
        let Some(tool) = tool else {
            return self.forward(call, None);
        };
        let arguments = std::mem::take(&mut call.arguments);
        let kept = if opens { arguments.clone() } else { Map::new() };
        let args = match tool.arguments(arguments) {
            Ok(args) => args,
            Err(e) => return call.answer(Err(e)),
        };
        let now = (self.clock)();
        match (tool.run, &mut self.live) {
            (SessionCall::Open, Some(live)) => call.answer(Err(live.already_open())),
            (SessionCall::Open, None) => self.open(args, kept, call),
            (SessionCall::Status, _) => call.answer(Ok(self.status())),
            (SessionCall::Step, _) => match tools::frames(args) {
                Ok(frames) => self.forward(call, Some(frames)),
                Err(e) => call.answer(Err(e)),
            },
            (SessionCall::Close, Some(live)) => live.close(call, now),
            (SessionCall::Close, None) => match self.past.take() {
                Some(past) => self.report_close(call, &past.report()),
                None => call.answer(Err(NO_SESSION.to_string())),
            },
            (SessionCall::Restart, Some(live)) => live.restart(call, now),
            (SessionCall::Restart, None) => self.reopen(call),
        }
    }

    // Hand a verb, or a step of `frames`, to the session.
    fn forward(&mut self, mut call: Call, frames: Option<u64>) {
        let Some(live) = &mut self.live else {
            return call.answer(Err(self.no_session()));
        };
        if let Some(frames) = frames {
            call.arguments = Map::from_iter([("frames".to_string(), json!(frames))]);
        }
        live.forward(call, frames, (self.clock)());
    }

    // Open the last session again for `call`, as an open of its own.
    fn reopen(&mut self, mut call: Call) {
        let Some(arguments) = self.last.clone() else {
            return call.answer(Err(NO_SESSION.to_string()));
        };
        call.name = OPEN.to_string();
        call.arguments = arguments;
        self.dispatch(call);
    }

    // Open the session `args` asks for once the shader tools it needs resolve,
    // reporting how that goes as one run's status. A restart opens with
    // `arguments` again.
    fn open(&mut self, args: crate::api::verb::Args, arguments: Map<String, Value>, call: Call) {
        let status = self.feed.reporter();
        let mut asked = match tools::asked(args, &self.defaults, &status) {
            Ok(asked) => asked,
            Err(e) => {
                status.failed(&e);
                return call.answer(Err(e));
            }
        };
        // The page's plays and benchmarks show their cook in the window they
        // open in.
        asked.spec.loading = call.caller == Caller::Console && asked.spec.play;
        asked.look = call.caller == Caller::Look;
        // An agent sees and plays the application as a new player does, and
        // leaves the person's own saves alone.
        asked.spec.fresh = asked.look;
        let install = match tools::settings_in(&asked.spec.project, asked.demo, &self.defaults) {
            Ok(settings) => call.caller.installs() && settings.install_tools,
            Err(e) => {
                status.failed(&e);
                return call.answer(Err(e));
            }
        };
        if let Err(missing) = self.ensure_tools(&asked.spec, install, &status) {
            let error = format!("session-open: {}", missing.reason);
            status.failed(&error);
            let reply = match call.caller {
                Caller::Console | Caller::Look => error,
                Caller::Mcp => {
                    format!("{error}; ask the person to install it from the server's page")
                }
            };
            return call.fail_with(&reply, missing_tool(&missing));
        }
        self.start(asked, arguments, call, &status);
    }

    // Make sure the shader tools `spec` compiles with resolve for the graphics
    // API it would render with, installing them for the page when `install`
    // allows.
    fn ensure_tools(
        &self,
        spec: &SessionSpec,
        install: bool,
        status: &Reporter,
    ) -> Result<(), MissingTool> {
        let webgpu = (self.defaults.graphics_api)(spec) == Platform::WebGpu;
        (self.defaults.tools)(&self.defaults.vendoring, webgpu, install, status)
    }

    // Start the child for `asked`, opened with `arguments`, whose open answers
    // `opening` once it has drawn.
    fn start(
        &mut self,
        asked: Asked,
        arguments: Map<String, Value>,
        opening: Call,
        status: &Reporter,
    ) {
        if self.ending {
            status.failed(ENDING);
            return opening.answer(Err(ENDING.to_string()));
        }
        // One that has not yet exited may still hold the GPU, and dropping it
        // here would kill it part way through its exit.
        debug_assert!(
            self.leaving.is_empty(),
            "an open waits for the children of ended sessions"
        );
        let spawned = match (self.spawn)(&asked.spec) {
            Ok(spawned) => spawned,
            Err(e) => {
                let error = format!("the session did not open: {e}");
                status.failed(&error);
                return opening.answer(Err(error));
            }
        };
        let feed = self.feed.clone();
        let calls = self.calls.clone();
        let hooks = child::Hooks {
            status: status.clone(),
            log: Box::new(move |line| {
                feed.publish(&FeedEvent::Log {
                    level: &line.level,
                    target: &line.target,
                    message: &line.message,
                    at: line.at,
                });
            }),
            wake: Box::new(move || calls.send(Event::Wake)),
        };
        let plays = Pace::of(&asked.spec) != Pace::Gated;
        let child = child::Supervised::watch(spawned, plays, hooks, Arc::clone(&self.clock));
        self.last = Some(arguments);
        self.live = Some(Live::new(child, asked, opening, status.clone()));
        self.announce(&self.status());
    }

    // Let go of the children that have exited or run out of time, carry the
    // live session along, and answer the queued calls once nothing holds them
    // up.
    fn settle(&mut self) {
        let now = (self.clock)();
        self.leaving
            .retain(|(child, deadline)| child.exit().is_none() && now < *deadline);
        self.settle_live(now);
        if self.leaving.is_empty() && !self.live.as_ref().is_some_and(Live::opening) {
            for call in std::mem::take(&mut self.queued) {
                self.dispatch(call);
            }
        }
    }

    // Carry the live session along, and tell the feed of a new state.
    fn settle_live(&mut self, now: Instant) {
        let Some(live) = &mut self.live else { return };
        match live.settle(now) {
            Settled::Live { told, released } => {
                if told {
                    self.announce(&self.status());
                }
                for call in released {
                    self.dispatch(call);
                }
            }
            Settled::Over(ending) => {
                if let Some(live) = self.live.take() {
                    self.finish(live.finish(ending), now);
                }
            }
        }
    }

    // The live session is over.
    fn finish(&mut self, over: Over, now: Instant) {
        let Over {
            child,
            outcome,
            reopen,
        } = over;
        if child.exit().is_none() {
            child.close_input();
            self.leaving.push((child, now + session::LEAVING));
        }
        let report = match outcome {
            Outcome::Kept(past) => {
                self.past = Some(past);
                None
            }
            Outcome::Reported(report) => {
                self.past = None;
                Some(report)
            }
            Outcome::Failed => None,
        };
        match (reopen, report) {
            // Ahead of the opens asked for since, once the child has exited.
            (Some(call), _) if !self.ending => self.queued.push_front(call),
            (Some(call), _) => call.answer(Err(ENDING.to_string())),
            (None, Some(mut report)) => {
                report["open"] = json!(false);
                self.announce(&report);
            }
            (None, None) => self.announce(&self.status()),
        }
    }

    fn announce(&self, status: &Value) {
        self.feed.publish(&FeedEvent::Session { status });
    }

    // Answer `call` with `report`, how the session it found ended went, and
    // tell the feed the session is closed with that report.
    fn report_close(&self, call: Call, report: &Value) {
        let mut status = report.clone();
        status["open"] = json!(false);
        self.announce(&status);
        call.answer(Ok(report.clone()));
    }

    fn no_session(&self) -> String {
        self.past
            .as_ref()
            .map_or_else(|| NO_SESSION.to_string(), |past| ended(&past.end))
    }

    fn status(&self) -> Value {
        let Some(live) = &self.live else {
            let mut status = self.idle_status();
            // Only an open waits with no session live, and calls behind it.
            if !self.queued.is_empty() {
                status["opening"] = json!(true);
            }
            return status;
        };
        live.status((self.clock)())
    }

    fn idle_status(&self) -> Value {
        match &self.past {
            None => json!({ "open": false }),
            Some(past) => {
                let mut status = json!({
                    "open": false,
                    "state": past.state(),
                    "ended": ended(&past.end),
                    "errors": errors_json(&past.errors),
                });
                past.asked.tell(&mut status);
                if let Some(exit) = past.exit {
                    status["exit"] = exit.to_json();
                    status["stderr_tail"] = json!(past.stderr);
                }
                status
            }
        }
    }
}

// The fields a refusal for a missing shader tool carries, which name the
// component that provides it.
fn missing_tool(missing: &MissingTool) -> Value {
    json!({ "code": "missing_tool", "component": missing.component })
}

// What a call is told once its session ended by itself.
fn ended(end: &str) -> String {
    format!("{end}; the session has ended, call session-open to start another")
}

// What `session-close` answers, whether it ended the session or found it ended.
fn closed(end: &str, errors: &[LoggedError]) -> Value {
    json!({ "end": end, "errors": errors_json(errors) })
}

fn errors_json(errors: &[LoggedError]) -> Value {
    errors
        .iter()
        .map(|e| json!({ "key": e.key, "message": e.message, "count": e.count }))
        .collect()
}
