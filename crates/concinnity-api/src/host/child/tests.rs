use std::io::{BufRead, BufReader, PipeReader, PipeWriter, Write, pipe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use super::*;
use crate::status::tests::kept;

const LONG: Duration = Duration::from_secs(20);

const KILLED: Exit = Exit::Signal(9);

// A process whose exit the test decides, or that a kill ends.
struct Scripted {
    exits: Mutex<Receiver<Exit>>,
    kills: Mutex<Sender<Exit>>,
    killed: Arc<AtomicBool>,
}

impl Process for Scripted {
    fn wait(&self) -> Exit {
        lock(&self.exits).recv().unwrap_or(KILLED)
    }

    fn kill(&self) {
        self.killed.store(true, Ordering::SeqCst);
        lock(&self.kills).send(KILLED).unwrap_or_default();
    }
}

// The child's end of a supervised child, written by the test, and a clock it
// moves.
struct Child {
    supervised: Supervised,
    // What the supervisor writes to the child.
    requests: BufReader<PipeReader>,
    output: PipeWriter,
    stderr: PipeWriter,
    exit: Sender<Exit>,
    killed: Arc<AtomicBool>,
    woken: Receiver<()>,
    logged: Receiver<()>,
    now: Arc<Mutex<Instant>>,
    start: Instant,
    status: crate::status::tests::Kept,
}

impl Child {
    fn start(plays: bool) -> Self {
        let (requests, input) = pipe().unwrap();
        let (from_child, output) = pipe().unwrap();
        let (errors, stderr) = pipe().unwrap();
        let (exit, exits) = channel();
        let killed = Arc::new(AtomicBool::new(false));
        let start = Instant::now();
        let now = Arc::new(Mutex::new(start));
        let clock = {
            let now = Arc::clone(&now);
            Arc::new(move || *lock(&now)) as Clock
        };
        let (wake, woken) = channel();
        let wake = Mutex::new(wake);
        let (reporter, status) = kept();
        let (log, logged) = channel();
        let log = Mutex::new(log);
        let supervised = Supervised::watch(
            Spawned {
                pid: 42,
                input: Box::new(input),
                output: Box::new(from_child),
                errors: Box::new(errors),
                process: Box::new(Scripted {
                    exits: Mutex::new(exits),
                    kills: Mutex::new(exit.clone()),
                    killed: Arc::clone(&killed),
                }),
            },
            plays,
            Hooks {
                status: reporter,
                log: Box::new(move |_| {
                    lock(&log).send(()).unwrap_or_default();
                }),
                wake: Box::new(move || {
                    lock(&wake).send(()).unwrap_or_default();
                }),
            },
            clock,
        );
        Self {
            supervised,
            requests: BufReader::new(requests),
            output,
            stderr,
            exit,
            killed,
            woken,
            logged,
            now,
            start,
            status,
        }
    }

    fn at(&self, seconds: u64) -> Instant {
        let at = self.start + Duration::from_secs(seconds);
        *lock(&self.now) = at;
        at
    }

    fn tell(&mut self, notice: &Notice) {
        writeln!(self.output, "{}", notice.line()).unwrap();
    }

    // Tell `notice`, and wait until the supervisor has heard it.
    fn tell_waking(&mut self, notice: &Notice) {
        self.tell(notice);
        self.woken.recv_timeout(LONG).expect("woken");
    }

    // Tell `notice` at `seconds`, and wait until the supervisor has heard it.
    fn tell_at(&mut self, seconds: u64, notice: &Notice) {
        self.at(seconds);
        self.tell(notice);
        self.tell(&Notice::Log(LogLine {
            level: "INFO".to_string(),
            target: "test".to_string(),
            message: "heard".to_string(),
            at: 0,
        }));
        self.logged.recv_timeout(LONG).expect("heard");
    }

    // The next call the supervisor forwarded: its id and its name.
    fn request(&mut self) -> (u64, Value) {
        let mut line = String::new();
        self.requests.read_line(&mut line).unwrap();
        let request: Value = serde_json::from_str(&line).unwrap();
        (request["id"].as_u64().unwrap(), request["params"].clone())
    }

    fn reply(&mut self, id: u64, fields: &Value) {
        let result = call_result(Ok(fields.clone()));
        let line = json!({ "jsonrpc": "2.0", "id": id, "result": result });
        writeln!(self.output, "{line}").unwrap();
    }

    fn exit(&self, exit: Exit) {
        self.exit.send(exit).unwrap();
        self.woken.recv_timeout(LONG).expect("woken");
    }
}

fn until(mut done: impl FnMut() -> bool) {
    let deadline = Instant::now() + LONG;
    while !done() {
        assert!(Instant::now() < deadline, "timed out");
        std::thread::yield_now();
    }
}

// A forwarded call, and where its result arrives.
fn call(child: &Child, name: &str, deadline: Instant) -> Receiver<Value> {
    let (sender, results) = channel();
    let reply = Reply::new(move |result| sender.send(result).unwrap());
    child.supervised.call(name, Map::new(), reply, deadline);
    results
}

fn error(results: &Receiver<Value>) -> String {
    let result = results.recv_timeout(LONG).expect("an answer");
    assert_eq!(result["isError"], true, "{result}");
    let text: Value = serde_json::from_str(result["content"][0]["text"].as_str().unwrap()).unwrap();
    text["error"].as_str().unwrap().to_string()
}

#[test]
fn a_child_starts_opens_once_and_runs_while_it_beats() {
    let mut child = Child::start(false);
    assert_eq!(child.supervised.pid(), 42);
    assert_eq!(child.supervised.state(child.at(30)), State::Starting);
    assert_eq!(child.supervised.take_opened(), None);

    child.tell(&Notice::Status {
        line: "Cooking".to_string(),
        progress: Some(0.5),
        state: Line::Running,
    });
    child.tell_waking(&Notice::opened(Ok(json!({ "world": "app.jsonl" }))));
    assert_eq!(
        child.supervised.take_opened(),
        Some(Ok(json!({ "world": "app.jsonl" })))
    );
    assert_eq!(child.supervised.take_opened(), None, "handed out once");
    assert_eq!(lock(&child.status)[0].0, "Cooking");
    assert_eq!(child.supervised.state(child.at(34)), State::Running);

    // The heartbeat stops, and the child is not responding until it beats.
    assert_eq!(child.supervised.state(child.at(35)), State::NotResponding);
    child.tell_at(
        35,
        &Notice::Heartbeat {
            frame: 7,
            errors: Vec::new(),
            capped: vec!["limit_fps".to_string()],
        },
    );
    assert_eq!(child.supervised.frame(), 7);
    assert_eq!(child.supervised.capped(), ["limit_fps"]);
    assert_eq!(child.supervised.state(child.at(36)), State::Running);
}

#[test]
fn a_played_session_whose_frames_stall_is_not_responding() {
    let mut child = Child::start(true);
    child.tell_waking(&Notice::opened(Ok(json!({}))));
    for second in 1..=5 {
        child.tell_at(
            second,
            &Notice::Heartbeat {
                frame: 10,
                errors: Vec::new(),
                capped: Vec::new(),
            },
        );
    }
    // It beats on, but its frames last moved at 1 s.
    assert_eq!(child.supervised.state(child.at(5)), State::Running);
    assert_eq!(child.supervised.state(child.at(6)), State::NotResponding);
}

#[test]
fn a_forwarded_call_is_answered_by_its_id_and_a_late_one_fails() {
    let mut child = Child::start(false);
    child.tell_waking(&Notice::opened(Ok(json!({}))));
    let now = child.at(0);
    let late = call(&child, "state", now + Duration::from_secs(10));
    let answered = call(&child, "session-step", now + Duration::from_secs(10));
    let (late_id, params) = child.request();
    assert_eq!(params["name"], "state");
    let (id, params) = child.request();
    assert_eq!(params["name"], "session-step");
    child.reply(id, &json!({ "frames": 1, "frame": 12 }));
    let result = answered.recv_timeout(LONG).expect("answered");
    assert_eq!(result["isError"], false);
    assert_eq!(
        child.supervised.frame(),
        12,
        "a step's reply moves the frame"
    );

    child.supervised.expire(child.at(9));
    assert!(late.try_recv().is_err(), "not yet");
    child.supervised.expire(child.at(10));
    assert_eq!(error(&late), "the session did not answer in time");
    // Its answer, once it comes, has nowhere to go.
    child.reply(late_id, &json!({}));
}

#[test]
fn a_child_that_ends_its_session_has_ended_and_then_exits() {
    let mut child = Child::start(false);
    child.tell_waking(&Notice::opened(Ok(json!({}))));
    let errors = vec![LoggedError {
        key: "k".to_string(),
        message: "a texture is missing".to_string(),
        count: 1,
    }];
    child.tell_waking(&Notice::Ended {
        end: "the window was closed".to_string(),
        errors: errors.clone(),
    });
    assert_eq!(child.supervised.state(child.at(1)), State::Ended);
    let ended = child.supervised.ended().expect("ended");
    assert_eq!(ended.end, "the window was closed");
    assert_eq!(child.supervised.errors(), errors);

    child.exit(Exit::Code(0));
    assert_eq!(child.supervised.state(child.at(2)), State::Ended);
    let after = call(&child, "state", child.at(2));
    assert!(error(&after).starts_with("the window was closed; the session has ended"));
}

#[test]
fn a_child_that_exits_without_ending_crashed_and_fails_what_it_left_unanswered() {
    let mut child = Child::start(false);
    child.tell_waking(&Notice::opened(Ok(json!({}))));
    let left = call(&child, "state", child.at(0) + LONG);
    child.request();
    writeln!(child.stderr, "thread 'main' panicked at src/app.rs:9").unwrap();
    until(|| !child.supervised.stderr_tail(50).is_empty());
    child.exit(Exit::Code(101));

    assert_eq!(child.supervised.state(child.at(1)), State::Crashed);
    assert_eq!(child.supervised.exit(), Some(Exit::Code(101)));
    assert_eq!(
        error(&left),
        "the app crashed: exited with code 101 (a panic)"
    );
    assert_eq!(
        child.supervised.stderr_tail(50),
        ["thread 'main' panicked at src/app.rs:9"]
    );
}

#[test]
fn a_stop_asks_the_child_to_close_then_closes_its_input_and_kills_it() {
    let mut child = Child::start(false);
    child.tell_waking(&Notice::opened(Ok(json!({}))));
    child.supervised.ask_close();
    assert_eq!(child.request().1["name"], "session-close");
    assert_eq!(child.supervised.state(child.at(1)), State::Stopping);

    child.supervised.close_input();
    let mut line = String::new();
    assert_eq!(
        child.requests.read_line(&mut line).unwrap(),
        0,
        "its stdin ends"
    );

    child.supervised.kill();
    assert!(child.killed.load(Ordering::SeqCst));
    child.woken.recv_timeout(LONG).expect("woken");
    assert_eq!(child.supervised.exit(), Some(KILLED));
    assert_eq!(child.supervised.state(child.at(2)), State::Ended);
    assert!(!child.supervised.crashed(), "it was stopped");
}

// A stop while the child cooks closes its input before it can answer, and the
// watchdog ends it without an end notice: that is a stop, not a crash.
#[test]
fn a_child_stopped_while_it_cooks_that_ends_itself_was_stopped() {
    let mut child = Child::start(false);
    let held = call(&child, "state", child.at(0) + LONG);
    child.request();
    child.supervised.ask_close();
    child.request();
    child.supervised.close_input();
    child.exit(Exit::Code(exit::ORPHANED));

    assert_eq!(child.supervised.state(child.at(15)), State::Ended);
    assert!(!child.supervised.crashed());
    assert_eq!(error(&held), super::super::ended(STOPPED));
}

// Windows' CRT abort exits with the watchdog's code, so with no stop under way
// that code is a crash like any other.
#[test]
fn a_child_that_exits_with_the_watchdogs_code_during_no_stop_crashed() {
    let mut child = Child::start(false);
    child.tell_waking(&Notice::opened(Ok(json!({}))));
    child.exit(Exit::Code(exit::ORPHANED));
    assert_eq!(child.supervised.state(child.at(1)), State::Crashed);
    assert!(child.supervised.crashed());
}

#[test]
fn a_child_that_exits_during_a_stop_was_stopped_whatever_its_code() {
    let mut child = Child::start(false);
    child.tell_waking(&Notice::opened(Ok(json!({}))));
    child.supervised.ask_close();
    child.request();
    child.exit(Exit::Code(1));
    assert_eq!(child.supervised.state(child.at(1)), State::Ended);
    assert!(!child.supervised.crashed());
}

// A process that no kill ends, as one stuck in a driver.
struct Stuck {
    exits: Mutex<Receiver<Exit>>,
    killed: Arc<AtomicBool>,
}

impl Process for Stuck {
    fn wait(&self) -> Exit {
        lock(&self.exits).recv().unwrap_or(KILLED)
    }

    fn kill(&self) {
        self.killed.store(true, Ordering::SeqCst);
    }
}

#[test]
fn dropping_a_child_that_will_not_die_kills_it_and_waits_for_nothing() {
    let (_, input) = pipe().unwrap();
    let (output, _output) = pipe().unwrap();
    let (errors, _errors) = pipe().unwrap();
    let (exit, exits) = channel();
    let killed = Arc::new(AtomicBool::new(false));
    let supervised = Supervised::watch(
        Spawned {
            pid: 42,
            input: Box::new(input),
            output: Box::new(output),
            errors: Box::new(errors),
            process: Box::new(Stuck {
                exits: Mutex::new(exits),
                killed: Arc::clone(&killed),
            }),
        },
        false,
        Hooks {
            status: Reporter::none(),
            log: Box::new(|_| {}),
            wake: Box::new(|| {}),
        },
        Arc::new(Instant::now),
    );
    drop(supervised);
    assert!(killed.load(Ordering::SeqCst));
    // The waiter goes on until the child exits.
    exit.send(KILLED).unwrap();
}

#[test]
fn only_the_last_lines_of_stderr_are_kept() {
    let mut child = Child::start(false);
    for n in 0..=STDERR_LINES {
        writeln!(child.stderr, "line {n}").unwrap();
    }
    let last = format!("line {STDERR_LINES}");
    until(|| child.supervised.stderr_tail(1) == [last.clone()]);
    let kept = child.supervised.stderr_tail(usize::MAX);
    assert_eq!(kept.len(), STDERR_LINES);
    assert_eq!(kept[0], "line 1");
    child.exit(Exit::Code(0));
}

#[cfg(target_os = "linux")]
#[test]
fn a_child_can_undo_the_kernels_kill() {
    // SAFETY: `prctl` takes only a signal number here and touches no memory.
    let set = unsafe { libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) };
    assert_eq!(set, 0);
    drop_death_signal();
    let mut signal = -1;
    // SAFETY: `prctl` writes one int here, to `signal`, which outlives the call.
    let read = unsafe { libc::prctl(libc::PR_GET_PDEATHSIG, &raw mut signal) };
    assert_eq!((read, signal), (0, 0));
}
