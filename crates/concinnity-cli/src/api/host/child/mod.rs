//! A session's child as the server sees it: calls forwarded to it with ids and
//! answered from its replies, what it tells unasked, how well it is, and its
//! exit.
//!
//! Four threads serve each child: one writes the calls forwarded to it, one
//! reads its replies and notices, one keeps the end of what it writes to
//! stderr, and one waits for it to exit, so no child is left unreaped. The host
//! never waits on the child itself, and is woken when something changes.
//!
//!   argv    the child's command line
//!   spawn   starting the child, kept from outliving the server
//!   exit    how a child exited, as a person reads it
//!   group   a program run to its end, with all it starts
//!   health  whether a child is well, and the steps of a stop

mod argv;
pub(in crate::api) mod exit;
pub(in crate::api) mod group;
pub(super) mod health;
mod spawn;
#[cfg(test)]
mod tests;

use std::collections::{HashMap, VecDeque};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use serde_json::{Map, Value};

use super::wire::{self, FromChild, LogLine, Notice};
use crate::api::transport::server::Reply;
use crate::api::transport::tools::call_result;
use crate::session::LoggedError;
use crate::status::{Reporter, State as Line};
use exit::Exit;
use health::{Health, State};

pub(in crate::api) use spawn::{spawn, start};

// How many of the lines a child wrote to stderr are kept.
const STDERR_LINES: usize = 200;

// How long an exit waits for the child's last replies and notices to be read.
const DRAIN: Duration = Duration::from_secs(1);

/// What a session whose child exited during a stop, or because its input
/// closed, without saying it ended reports.
pub(super) const STOPPED: &str = "the session was stopped";

/// A started child: its pid, its pipes and the process itself.
pub(in crate::api) struct Spawned {
    pub(in crate::api) pid: u32,
    pub(in crate::api) input: Box<dyn Write + Send>,
    pub(in crate::api) output: Box<dyn Read + Send>,
    pub(in crate::api) errors: Box<dyn Read + Send>,
    pub(in crate::api) process: Box<dyn Process>,
}

/// The process a child runs in.
pub(in crate::api) trait Process: Send + Sync {
    /// Wait until it has exited, and reap it. Called once.
    fn wait(&self) -> Exit;
    /// End it now. Once it is reaped, this does nothing.
    fn kill(&self);
    /// Ask it to end, which it does at once and after what it holds: on Unix a
    /// `SIGTERM`, elsewhere as `kill`.
    fn end(&self) {
        self.kill();
    }
}

/// The time now, as a child's watchers read it.
pub(super) type Clock = Arc<dyn Fn() -> Instant + Send + Sync>;

/// Where what a child tells unasked goes.
pub(super) struct Hooks {
    /// The open's status lines.
    pub(super) status: Reporter,
    /// The lines it logs.
    pub(super) log: Box<dyn Fn(LogLine) + Send + Sync>,
    /// Told when it opened, ended or exited.
    pub(super) wake: Box<dyn Fn() + Send + Sync>,
}

/// How a session that ran ended, as its child told it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Ended {
    pub(super) end: String,
    pub(super) errors: Vec<LoggedError>,
}

/// One child, watched.
pub(super) struct Supervised {
    pid: u32,
    // The calls for its stdin with their ids, until the input is closed.
    input: Mutex<Option<Sender<(u64, String)>>>,
    process: Arc<dyn Process>,
    watched: Arc<Mutex<Watched>>,
    next_id: Mutex<u64>,
}

// What the watchers have learned of a child.
struct Watched {
    health: Health,
    pending: HashMap<u64, Pending>,
    opened: Option<Result<Value, String>>,
    // Whether the open has been handed to the host.
    taken: bool,
    errors: Vec<LoggedError>,
    capped: Vec<String>,
    ended: Option<Ended>,
    exit: Option<Exit>,
    stderr: VecDeque<String>,
}

// A call the child has not answered.
struct Pending {
    reply: Reply,
    // When it fails unanswered, `None` for one that waits for the child.
    deadline: Option<Instant>,
    // Whether it draws frames, so its reply says how many have.
    steps: bool,
}

impl Supervised {
    /// Watch `spawned`, whose session draws freely when `plays`.
    pub(super) fn watch(spawned: Spawned, plays: bool, hooks: Hooks, clock: Clock) -> Self {
        let Spawned {
            pid,
            input,
            output,
            errors,
            process,
        } = spawned;
        let process: Arc<dyn Process> = Arc::from(process);
        let watched = Arc::new(Mutex::new(Watched {
            health: Health::new(plays, clock()),
            pending: HashMap::new(),
            opened: None,
            taken: false,
            errors: Vec::new(),
            capped: Vec::new(),
            ended: None,
            exit: None,
            stderr: VecDeque::new(),
        }));
        let hooks = Arc::new(hooks);
        let watchers = Watchers {
            watched: Arc::clone(&watched),
            hooks,
            clock,
        };
        let input = watchers.write(input);
        let drained = watchers.read(output);
        watchers.keep_stderr(errors);
        watchers.wait(Arc::clone(&process), drained);
        Self {
            pid,
            input: Mutex::new(Some(input)),
            process,
            watched,
            next_id: Mutex::new(0),
        }
    }

    pub(super) fn pid(&self) -> u32 {
        self.pid
    }

    /// Forward a call to the child's tool `name`, answered through `reply` once
    /// the child answers, or failed once `deadline` has passed.
    pub(super) fn call(
        &self,
        name: &str,
        arguments: Map<String, Value>,
        reply: Reply,
        deadline: Instant,
    ) {
        self.forward(name, arguments, reply, Some(deadline));
    }

    /// Ask the session to close, which ends it once it has. The close is
    /// reported when the session ends, and the stop that asked keeps its own
    /// time.
    pub(super) fn ask_close(&self) {
        self.forward("session-close", Map::new(), Reply::new(drop), None);
        self.stopping();
    }

    fn forward(
        &self,
        name: &str,
        arguments: Map<String, Value>,
        reply: Reply,
        deadline: Option<Instant>,
    ) {
        let id = {
            let mut next = lock(&self.next_id);
            *next += 1;
            *next
        };
        {
            let mut watched = lock(&self.watched);
            if let Some(gone) = watched.gone() {
                drop(watched);
                return reply.send(call_result(Err(gone)));
            }
            watched.pending.insert(
                id,
                Pending {
                    reply,
                    deadline,
                    steps: name == "session-step",
                },
            );
        }
        let line = wire::request(id, name, arguments);
        let queued = lock(&self.input)
            .as_ref()
            .is_some_and(|input| input.send((id, line)).is_ok());
        if !queued {
            fail(&self.watched, id, "its input is closed");
        }
    }

    /// Say a stop is under way.
    pub(super) fn stopping(&self) {
        lock(&self.watched).health.stopping();
    }

    /// Close the child's stdin once the calls already forwarded are written,
    /// which its watchdog takes as the server gone.
    pub(super) fn close_input(&self) {
        lock(&self.input).take();
    }

    /// End the child now.
    pub(super) fn kill(&self) {
        self.stopping();
        self.process.kill();
    }

    /// The open's outcome, handed out once.
    pub(super) fn take_opened(&self) -> Option<Result<Value, String>> {
        let mut watched = lock(&self.watched);
        if watched.taken || watched.opened.is_none() {
            return None;
        }
        watched.taken = true;
        watched.opened.clone()
    }

    /// How the session ended, once the child said.
    pub(super) fn ended(&self) -> Option<Ended> {
        lock(&self.watched).ended.clone()
    }

    /// How the child exited, once it has.
    pub(super) fn exit(&self) -> Option<Exit> {
        lock(&self.watched).exit
    }

    /// Whether the child exited without ending its session, unasked.
    pub(super) fn crashed(&self) -> bool {
        lock(&self.watched).crashed()
    }

    /// Where the session stands at `now`.
    pub(super) fn state(&self, now: Instant) -> State {
        let watched = lock(&self.watched);
        match (&watched.ended, watched.exit) {
            (None, Some(_)) if watched.crashed() => State::Crashed,
            (Some(_), _) | (None, Some(_)) => State::Ended,
            (None, None) => watched.health.state(now),
        }
    }

    /// The frames drawn so far.
    pub(super) fn frame(&self) -> u64 {
        lock(&self.watched).health.frame()
    }

    /// The errors logged so far.
    pub(super) fn errors(&self) -> Vec<LoggedError> {
        let watched = lock(&self.watched);
        watched
            .ended
            .as_ref()
            .map_or_else(|| watched.errors.clone(), |ended| ended.errors.clone())
    }

    /// The limits in the tool's settings that hold its app under what it asks
    /// for, by name.
    pub(super) fn capped(&self) -> Vec<String> {
        lock(&self.watched).capped.clone()
    }

    /// The last `count` lines the child wrote to stderr.
    pub(super) fn stderr_tail(&self, count: usize) -> Vec<String> {
        let watched = lock(&self.watched);
        let skip = watched.stderr.len().saturating_sub(count);
        watched.stderr.iter().skip(skip).cloned().collect()
    }

    /// Fail the calls whose time ran out by `now`.
    pub(super) fn expire(&self, now: Instant) {
        let overdue: Vec<Pending> = {
            let mut watched = lock(&self.watched);
            let ids: Vec<u64> = watched
                .pending
                .iter()
                .filter(|(_, pending)| pending.deadline.is_some_and(|due| due <= now))
                .map(|(&id, _)| id)
                .collect();
            ids.iter()
                .filter_map(|id| watched.pending.remove(id))
                .collect()
        };
        for pending in overdue {
            pending.reply.send(call_result(Err(
                "the session did not answer in time".to_string()
            )));
        }
    }
}

// The waiter reaps the child once the kill takes, and wakes a host that has
// moved on, so nothing here waits for a child that will not die.
impl Drop for Supervised {
    fn drop(&mut self) {
        self.close_input();
        self.process.kill();
    }
}

impl Watched {
    // Whether the child exited without ending its session, during no stop.
    fn crashed(&self) -> bool {
        self.ended.is_none() && !self.health.is_stopping() && self.exit.is_some()
    }

    // Why a call to a child that has exited fails, `None` while it lives.
    fn gone(&self) -> Option<String> {
        let exit = self.exit?;
        Some(match &self.ended {
            Some(ended) => super::ended(&ended.end),
            None if self.crashed() => format!("the app crashed: {}", exit.reason()),
            None => super::ended(STOPPED),
        })
    }
}

// What each of a child's threads shares.
#[derive(Clone)]
struct Watchers {
    watched: Arc<Mutex<Watched>>,
    hooks: Arc<Hooks>,
    clock: Clock,
}

impl Watchers {
    // Write the calls queued for the child to its stdin on a thread of its
    // own, failing one that cannot be written. Its stdin closes once the
    // sender handed back is dropped.
    fn write(&self, input: Box<dyn Write + Send>) -> Sender<(u64, String)> {
        let watched = Arc::clone(&self.watched);
        let (lines, queued) = channel::<(u64, String)>();
        Self::spawn("session-requests", move || {
            let mut input = input;
            for (id, line) in queued {
                if let Err(e) = writeln!(input, "{line}").and_then(|()| input.flush()) {
                    fail(&watched, id, &e.to_string());
                }
            }
        });
        lines
    }

    // Read the child's replies and notices on a thread of its own. The
    // receiver handed back disconnects once all of its output is read.
    fn read(&self, output: Box<dyn Read + Send>) -> Receiver<()> {
        let watchers = self.clone();
        let (reading, drained) = channel::<()>();
        Self::spawn("session-replies", move || {
            let _reading = reading;
            for line in BufReader::new(output).lines() {
                let Ok(line) = line else { break };
                match wire::parse(&line) {
                    Some(FromChild::Reply { id, result }) => watchers.answer(id, result),
                    Some(FromChild::Notice(notice)) => watchers.hear(notice),
                    None => tracing::debug!("a session wrote what is not its protocol: {line}"),
                }
            }
        });
        drained
    }

    fn answer(&self, id: u64, result: Result<Value, String>) {
        let pending = lock(&self.watched).pending.remove(&id);
        let Some(pending) = pending else { return };
        let result = match result {
            Ok(result) => result,
            Err(e) => call_result(Err(e)),
        };
        if pending.steps
            && let Some(frame) = drawn(&result)
        {
            lock(&self.watched).health.drew(frame, (self.clock)());
        }
        pending.reply.send(result);
    }

    fn hear(&self, notice: Notice) {
        let now = (self.clock)();
        match notice {
            Notice::Status {
                line,
                progress,
                state,
            } => match state {
                Line::Running => self.hooks.status.running(&line, progress),
                Line::Done => self.hooks.status.done(&line),
                Line::Failed => self.hooks.status.failed(&line),
            },
            Notice::Opened { fields, error } => {
                let mut watched = lock(&self.watched);
                watched.opened = Some(match (fields, error) {
                    (Some(fields), None) => {
                        watched.health.opened(now);
                        Ok(fields)
                    }
                    (_, error) => Err(error.unwrap_or_default()),
                });
                drop(watched);
                (self.hooks.wake)();
            }
            Notice::Heartbeat {
                frame,
                errors,
                capped,
            } => {
                let mut watched = lock(&self.watched);
                watched.health.beat(frame, now);
                watched.errors = errors;
                watched.capped = capped;
            }
            Notice::Log(line) => (self.hooks.log)(line),
            Notice::Ended { end, errors } => {
                lock(&self.watched).ended = Some(Ended { end, errors });
                (self.hooks.wake)();
            }
        }
    }

    // Keep the end of what the child writes to stderr, and pass it on to this
    // process's own, on a thread of its own.
    fn keep_stderr(&self, errors: Box<dyn Read + Send>) {
        let watched = Arc::clone(&self.watched);
        Self::spawn("session-stderr", move || {
            let mut errors = BufReader::new(errors);
            let mut line = Vec::new();
            while matches!(errors.read_until(b'\n', &mut line), Ok(read) if read > 0) {
                let text = String::from_utf8_lossy(&line).trim_end().to_string();
                line.clear();
                // A server whose stderr is gone still drains the child's, so
                // the child never blocks on it.
                drop(writeln!(io::stderr(), "{text}"));
                let mut watched = lock(&watched);
                if watched.stderr.len() == STDERR_LINES {
                    watched.stderr.pop_front();
                }
                watched.stderr.push_back(text);
            }
        });
    }

    // Reap the child once it exits on a thread of its own, failing the calls it
    // left unanswered once what it wrote before it exited is read.
    fn wait(&self, process: Arc<dyn Process>, drained: Receiver<()>) {
        let watchers = self.clone();
        Self::spawn("session-waiter", move || {
            let exit = process.wait();
            // Disconnects at once when the child's output has ended.
            drained.recv_timeout(DRAIN).unwrap_or_default();
            let (unanswered, gone) = {
                let mut watched = lock(&watchers.watched);
                watched.exit = Some(exit);
                let gone = watched.gone().unwrap_or_default();
                let unanswered: Vec<Pending> = watched
                    .pending
                    .drain()
                    .map(|(_, pending)| pending)
                    .collect();
                (unanswered, gone)
            };
            for pending in unanswered {
                pending.reply.send(call_result(Err(gone.clone())));
            }
            (watchers.hooks.wake)();
        });
    }

    fn spawn(name: &str, run: impl FnOnce() + Send + 'static) {
        if let Err(e) = std::thread::Builder::new()
            .name(name.to_string())
            .spawn(run)
        {
            tracing::error!("a session cannot be watched: {e}");
        }
    }
}

// Fail the call `id` the child was never handed, because of `why`.
fn fail(watched: &Mutex<Watched>, id: u64, why: &str) {
    let pending = lock(watched).pending.remove(&id);
    if let Some(pending) = pending {
        pending
            .reply
            .send(call_result(Err(format!("the session is gone: {why}"))));
    }
}

// The frames a step's reply says have been drawn.
fn drawn(result: &Value) -> Option<u64> {
    let text = result["content"][0]["text"].as_str()?;
    let reply: Value = serde_json::from_str(text).ok()?;
    reply["frame"].as_u64()
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
