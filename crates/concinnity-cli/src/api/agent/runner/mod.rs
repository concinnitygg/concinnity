//! One prompt on a thread of its own: start the coordinator with the prompt,
//! which answers it, sends a small fix to one worker, or passes it to the
//! planner; make the areas the plan names, run each task once the tasks it waits for
//! are done, several at once, each with a worker of its own whose writes are
//! answered from its task's claim, check and cook each task's work one task at
//! a time on a thread of its own, put back a task that failed and, once the
//! tasks running have ended, start the planner to plan again, and keep what
//! it changed after each task and once it has ended.
//!
//! Each agent is a program of its own, started with a token of its own,
//! which goes when it ends: the coordinator ends once it has sent the
//! request on, the planner once its plan is in, and
//! what an agent that ended still sends reaches no one. The tokens they all
//! use add up to the prompt's limit, checked each time one reports its use.

mod agents;
mod checks;
mod claims;
mod put_back;
mod schedule;
mod settle;
#[cfg(test)]
mod tests;

use std::collections::{BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::area;
use super::check::{CookFailed, Known, Routed, Routing, Verdict};
use super::claim::{Ask, Claim, Granted};
use super::generated::Generated;
use super::history::History;
use super::journal::{Journal, Snapshot, TaskRecord};
use super::left::Left;
use super::plan::{Plan, Route};
use super::process::Output;
use super::prompt::{Prompt, RunView, Who};
use super::provider::{Choice, Provider};
use super::scope::Scope;
use super::tools::Told;
use agents::Live;

pub(in crate::api) use agents::{Pass, Passes};
pub(super) use put_back::{Ended, Kept};

// How often a prompt looks at the clock while nothing happens.
const TICK: Duration = Duration::from_millis(250);

// How often a prompt with a task running notes that it still runs, so what
// changed after a server stopped is told from what its tasks wrote.
const ALIVE: Duration = Duration::from_secs(1);

/// What a prompt is told.
pub(super) enum RunEvent {
    /// What one of its agents wrote, by its number among the agents the
    /// prompt started.
    Output(u32, Output),
    /// What one of its agents said through the server's tools.
    Told(u32, Told),
    /// What the coordinator does with the request: whether it is taken, or
    /// why not, goes back on `reply`.
    Route {
        agent: u32,
        route: Route,
        reply: Sender<Result<(), String>>,
    },
    /// The planner's plan, checked whole: whether it is taken, or why not,
    /// goes back on `reply`.
    Plan {
        agent: u32,
        plan: Plan,
        reply: Sender<Result<(), String>>,
    },
    /// A worker asks to hold more: the answer goes back on `reply`, all its
    /// task holds, or why nothing was granted.
    Claim {
        agent: u32,
        ask: Ask,
        reply: Sender<Result<Claim, String>>,
    },
    /// A worker asks to write the file at `full` with the server's own file
    /// tools: the path the project names it by, now its task's, or why not,
    /// goes back on `reply`.
    Write {
        agent: u32,
        full: PathBuf,
        reply: Sender<Result<String, String>>,
    },
    /// The write a worker was let make with the server's own file tools, to
    /// the file the project names `path`, is done.
    Written { path: String },
    /// A worker's own check asks whose each problem is: the answer goes back
    /// on `reply`.
    Routing { agent: u32, reply: Sender<Routing> },
    /// The server's check and cook of task `task` ended.
    Verified {
        task: String,
        verdict: Verdict,
        routed: Routed,
    },
    /// The user's answer to a question waiting: the one of task `to`, of the
    /// coordinator when `to` is the prompt's own number or of the planner when
    /// it is the planner's, or the first waiting when it is `None`.
    Answer { to: Option<String>, text: String },
    /// The user stopped it.
    Stop,
}

/// What one prompt needs beside its events.
pub(super) struct Context {
    pub(super) program: PathBuf,
    /// Whose program it is, which says how its agents are driven.
    pub(super) provider: &'static Provider,
    /// The file of the application the prompt is about, when it names one: new
    /// areas join it.
    pub(super) app: Option<String>,
    /// Starts the new application the prompt asks for, when it does and until
    /// its first plan names it.
    pub(super) make: Option<Make>,
    /// That application once it is started, which goes when the prompt ends
    /// with nothing kept.
    pub(super) started: Option<area::NewApp>,
    /// What its agents may see and write, and where the project is.
    pub(super) scope: Scope,
    /// Where its agents reach their tools, and the token each live one
    /// presents.
    pub(super) tools_url: String,
    pub(super) passes: Arc<Mutex<Passes>>,
    /// The tokens all its agents may use together, none for no limit.
    pub(super) token_limit: Option<u64>,
    /// The model its agents run, and how; the coordinator runs it at its
    /// lowest effort.
    pub(super) choice: Choice,
    pub(super) coordinator_choice: Choice,
    /// How many workers may run at once.
    pub(super) workers: usize,
    /// How many days a prompt that has ended can still be undone, zero for
    /// as long as it is kept.
    pub(super) undo_keep_days: u16,
    /// The coordinator's instructions, the planner's and a worker's, written
    /// as each one starts so they show the project as it is then.
    pub(super) coordinator_system: System,
    pub(super) planner_system: System,
    pub(super) worker_system: System,
    pub(super) journal: Journal,
    /// Where the files its agents make are listed.
    pub(super) generated: Generated,
    pub(super) history: History,
    /// The folder of files its agents are started with, gone when it ends.
    pub(super) files: PathBuf,
    /// Cooks the project at a folder once its check is clean.
    pub(super) cook: Cook,
    /// Grants a task what it asks to hold.
    pub(super) grant: Grant,
    /// Lets go of what a task holds, and of what it opened.
    pub(super) release: Box<dyn Fn(&str) + Send>,
    /// The reference pages a plan names, one after another.
    pub(super) pages: fn(&[String]) -> String,
    /// Set once the user stops the prompt, ahead of the stop itself, so a
    /// cook that holds it up ends.
    pub(super) stopping: Arc<AtomicBool>,
}

impl Context {
    // The project's folder, which its runs are kept for, its cooks run in and
    // its agents work in.
    fn root(&self) -> &Path {
        self.scope.layout().root()
    }
}

/// Writes an agent's instructions, given the file of the application the prompt
/// is about, when it has one.
pub(super) type System = Box<dyn Fn(Option<&str>) -> String + Send>;

/// Starts an application by the title given, telling the function given of each
/// file it is about to make.
pub(super) type Make = Box<
    dyn Fn(
            &str,
            &mut dyn FnMut(&area::NewApp) -> Result<(), String>,
        ) -> Result<area::NewApp, String>
        + Send,
>;

/// Cooks the project at a folder until the flag is set: nothing, or why it
/// failed. Shared with the thread a check runs on.
pub(super) type Cook = Arc<dyn Fn(&Path, &AtomicBool) -> Result<(), CookFailed> + Send + Sync>;

/// Grants a task what it asks to hold within a scope, making any new areas in
/// the application whose file is given, when the prompt is about one: all it
/// now holds and the files written for it, or why nothing was granted.
pub(super) type Grant =
    Box<dyn Fn(&str, Option<&str>, &Ask, &Scope) -> Result<Granted, String> + Send>;

// The project before a task: its files and folders, and what its check found.
struct Before {
    files: Snapshot,
    folders: BTreeSet<String>,
    known: Known,
}

/// Drive `prompt` to its end, telling `publish` each change. `events` is the
/// prompt's, and `sender` its other end, which its agents' output is sent on.
pub(super) fn drive(
    prompt: Prompt,
    context: Context,
    events: &Receiver<RunEvent>,
    sender: &Sender<RunEvent>,
    publish: &dyn Fn(&RunView),
) -> RunView {
    let mut drive = Drive {
        last: prompt.view(),
        prompt,
        sender: sender.clone(),
        publish,
        coordinator: None,
        planner: None,
        workers: Vec::new(),
        checks: Checks::default(),
        replan: false,
        started: 0,
        left: Left::of(context.root()),
        context,
        noted: 0,
        unmade: Vec::new(),
        alive: Instant::now(),
    };
    publish(&drive.last);
    let message = drive.prompt.text().to_string();
    drive.start_coordinator(&message);
    drive.show();
    loop {
        if drive.prompt.is_over()
            && drive.coordinator.is_none()
            && drive.planner.is_none()
            && drive.no_worker_live()
        {
            break;
        }
        match events.recv_timeout(TICK) {
            Ok(event) => drive.take(event),
            Err(RecvTimeoutError::Timeout) => drive.expire(),
            Err(RecvTimeoutError::Disconnected) => break,
        }
        drive.alive();
        drive.show();
    }
    // A check still going on ends with the prompt: its cook reads the flag.
    if drive.checks.busy.is_some() {
        drive.context.stopping.store(true, Ordering::Relaxed);
    }
    drive.end()
}

// A running task's worker: its program while it runs, the project before it
// began, and whether its check waits on another task.
struct Worker {
    id: String,
    live: Option<Live>,
    before: Before,
    // When `before` was noted, counted within the prompt.
    since: u64,
    // The files something else changed while it ran.
    strayed: BTreeSet<String>,
    waiting: bool,
}

// The tasks waiting for the server's check, and the one being checked: one at
// a time, so cooks never overlap.
#[derive(Default)]
struct Checks {
    queue: VecDeque<String>,
    busy: Option<String>,
}

struct Drive<'a> {
    prompt: Prompt,
    context: Context,
    sender: Sender<RunEvent>,
    publish: &'a dyn Fn(&RunView),
    // The view last published.
    last: RunView,
    coordinator: Option<Live>,
    planner: Option<Live>,
    workers: Vec<Worker>,
    checks: Checks,
    // A task failed: no new task starts, and the prompt is planned again
    // once the running ones end.
    replan: bool,
    // How many agents it has started.
    started: u32,
    // How many tasks' projects it has noted before they began.
    noted: u64,
    // The files it wrote, each as it last left it.
    left: Left,
    // Areas of failed tasks still joined to the application's file, which
    // another running task holds: they are taken away once none does.
    unmade: Vec<Unmade>,
    // When it last noted that it runs.
    alive: Instant,
}

// The areas a failed task made, still joined to the application's file while
// another running task holds it.
struct Unmade {
    // The failed task.
    id: String,
    names: Vec<String>,
    // The folders above them that were made for them, deepest first.
    above: Vec<String>,
    // What the task changed in the application's file and the areas' index
    // files, which the prompt's record takes once they are taken away.
    taken: TaskRecord,
}

impl Drive<'_> {
    // Publish the prompt if it changed since it last was.
    fn show(&mut self) {
        let view = self.prompt.view();
        if view != self.last {
            self.prompt.raise();
            self.last = self.prompt.view();
            (self.publish)(&self.last);
        }
    }

    fn no_worker_live(&self) -> bool {
        self.workers.iter().all(|w| w.live.is_none())
    }

    // Which live agent is agent `number`.
    fn who(&self, number: u32) -> Option<Who> {
        if self
            .coordinator
            .as_ref()
            .is_some_and(|l| l.number == number)
        {
            return Some(Who::Coordinator);
        }
        if self.planner.as_ref().is_some_and(|l| l.number == number) {
            return Some(Who::Planner);
        }
        self.workers
            .iter()
            .find(|w| w.live.as_ref().is_some_and(|l| l.number == number))
            .map(|w| Who::Worker(w.id.clone()))
    }

    fn live(&mut self, who: &Who) -> Option<&mut Live> {
        match who {
            Who::Coordinator => self.coordinator.as_mut(),
            Who::Planner => self.planner.as_mut(),
            Who::Worker(id) => self
                .workers
                .iter_mut()
                .find(|w| &w.id == id)
                .and_then(|w| w.live.as_mut()),
        }
    }

    fn worker(&mut self, id: &str) -> Option<&mut Worker> {
        self.workers.iter_mut().find(|w| w.id == id)
    }

    fn take(&mut self, event: RunEvent) {
        match event {
            RunEvent::Output(number, output) => {
                // What an agent that has gone still wrote reaches no one.
                let Some(who) = self.who(number) else {
                    return;
                };
                match output {
                    Output::Line(line) => self.read(&who, &line),
                    Output::Exited { exit, stderr } => {
                        let last = stderr
                            .last()
                            .map_or_else(String::new, |line| format!(": {line}"));
                        let why = format!("{}{last}", exit.reason());
                        self.exited(&who, &why);
                    }
                }
            }
            RunEvent::Told(number, told) => self.told(number, told),
            RunEvent::Route {
                agent,
                route,
                reply,
            } => {
                let taken = match self.who(agent) {
                    Some(Who::Coordinator) => self.prompt.routed(route),
                    _ => Err("no coordinator is running".to_string()),
                };
                drop(reply.send(taken));
            }
            RunEvent::Plan { agent, plan, reply } => {
                let taken = match self.who(agent) {
                    Some(Who::Planner) => self.prompt.planned(plan),
                    _ => Err("no planner is running".to_string()),
                };
                drop(reply.send(taken));
            }
            // The claim is granted here, between the prompt's other events, so
            // a stop never leaves an area made that the task did not note.
            RunEvent::Claim { agent, ask, reply } => {
                let granted = match self.who(agent) {
                    Some(Who::Worker(id)) => self.widen(&id, &ask),
                    _ => Err("no task is running".to_string()),
                };
                drop(reply.send(granted));
            }
            RunEvent::Write { agent, full, reply } => {
                let allowed = match self.who(agent) {
                    Some(who) => self.allow(&who, &full.to_string_lossy()),
                    None => Err("no task is running".to_string()),
                };
                drop(reply.send(allowed));
            }
            RunEvent::Written { path } => self.left.written(&path),
            RunEvent::Routing { agent, reply } => {
                if let Some(Who::Worker(id)) = self.who(agent)
                    && let Some(routing) = self.routing(&id)
                {
                    drop(reply.send(routing));
                }
            }
            RunEvent::Verified {
                task,
                verdict,
                routed,
            } => self.verified(&task, verdict, &routed),
            RunEvent::Answer { to, text } => self.answer(to, &text),
            // Closing their input would let the agents finish their turns,
            // edits and all, so a stop ends them at once.
            RunEvent::Stop => {
                self.context.stopping.store(true, Ordering::Relaxed);
                self.prompt.stop();
                self.kill();
            }
        }
    }

    // What agent `number` said through the server's tools. A role is offered
    // only its own tools.
    fn told(&mut self, number: u32, told: Told) {
        let Some(who) = self.who(number) else {
            return;
        };
        match (who, told) {
            (who, Told::Asked(question)) => self.prompt.ask(&who, question),
            (Who::Worker(id), Told::Done(report)) => {
                if let Some(run) = self.prompt.worker(&id) {
                    run.done(report);
                }
            }
            (Who::Worker(id), Told::HandedBack(why)) => {
                if self
                    .prompt
                    .worker(&id)
                    .is_some_and(|run| run.hand_back(&why))
                {
                    self.close(&Who::Worker(id));
                }
            }
            (Who::Worker(id), Told::CheckFailed(problems)) => {
                if let Some(run) = self.prompt.worker(&id) {
                    run.check_failed(&problems);
                }
            }
            _ => {}
        }
    }

    // Note that the prompt still runs, while a task does or it has an
    // application to take away.
    fn alive(&mut self) {
        let leaves = !self.workers.is_empty() || self.context.started.is_some();
        if leaves && self.alive.elapsed() >= ALIVE {
            self.context.journal.alive(self.prompt.id());
            self.alive = Instant::now();
        }
    }
}
