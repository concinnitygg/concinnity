//! One prompt on a thread of its own: start the coordinator with the prompt,
//! make the areas its plan names, run each task once the tasks it waits for
//! are done, several at once, each with a worker of its own whose writes are
//! answered from its task's claim, check and cook each task's work one task at
//! a time on a thread of its own, put back a task that failed and, once the
//! tasks running have ended, start a coordinator to plan again, and keep what
//! it changed after each task and once it has ended.
//!
//! Each agent is a program of its own, started with a token of its own,
//! which goes when it ends: the coordinator ends once its plan is in, and
//! what an agent that ended still sends reaches no one. The tokens they all
//! use add up to the prompt's limit, checked each time one reports its use.

use std::collections::{BTreeSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use super::area;
use super::brief;
use super::check::{CookFailed, Known, Other, Routed, Routing, Verdict, check, verify};
use super::claim::{Ask, Claim, Granted, permitted};
use super::generated::Generated;
use super::history::History;
use super::journal::{Journal, Open, Recorded, Snapshot, TaskRecord, UndoError};
use super::kept;
use super::left::Left;
use super::plan::{self, Plan, Task};
use super::process::{Agent, Output};
use super::prompt::{Prompt, RunView, Who};
use super::provider::{Activity, Adapter, Brief, Permit, Provider, Read, Wants, others_keys};
use super::run::{AfterCheck, Run, State, TurnEnd};
use super::scope::Scope;
use super::tools::{Role, Told};
use crate::api::feed::now;
use crate::api::router::token::Token;
use crate::authoring::named;

// How often a prompt looks at the clock while nothing happens.
const TICK: Duration = Duration::from_millis(250);

// How often a prompt with a task running notes that it still runs, so what
// changed after a server stopped is told from what its tasks wrote.
const ALIVE: Duration = Duration::from_secs(1);

// How long an agent whose input closed has to end before it is killed.
const GRACE: Duration = Duration::from_secs(5);

// The fewest tokens left that a new agent is started with.
const LEAST_TOKENS: u64 = 10_000;

// Why a prompt that used its tokens ended.
const BUDGET: &str = "the prompt reached its token limit";

// Why a prompt failed whose coordinator planned nothing and said nothing.
const NO_PLAN: &str = "the coordinator ended its turn without a plan";

/// What a prompt is told.
pub(super) enum RunEvent {
    /// What one of its agents wrote, by its number among the agents the
    /// prompt started.
    Output(u32, Output),
    /// What one of its agents said through the server's tools.
    Told(u32, Told),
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
    /// The user's answer to a question waiting: the one of task `to`, or of
    /// the coordinator when `to` is the prompt's own number, or the first
    /// waiting when it is `None`.
    Answer { to: Option<String>, text: String },
    /// The user stopped it.
    Stop,
}

/// What one prompt needs beside its events.
pub(super) struct Context {
    pub(super) program: PathBuf,
    /// Whose program it is, which says how its agents are driven.
    pub(super) provider: &'static Provider,
    /// The project's folder, which its runs are kept for and its cooks run in.
    pub(super) project: PathBuf,
    /// The project's assets folder, which its agents work in.
    pub(super) folder: PathBuf,
    /// The file, in that folder, of the application the prompt is about, when
    /// it names one: new areas join it.
    pub(super) app: Option<String>,
    /// What that application's file was started with, when it was started
    /// for the prompt, which asked for a new one: it goes when the prompt ends
    /// with nothing kept.
    pub(super) started: Option<String>,
    /// What its workers may write.
    pub(super) scope: Scope,
    /// Where its agents reach their tools, and the token each live one
    /// presents.
    pub(super) tools_url: String,
    pub(super) passes: Arc<Mutex<Passes>>,
    /// The tokens all its agents may use together, none for no limit.
    pub(super) token_limit: Option<u64>,
    pub(super) model: Option<String>,
    pub(super) effort: Option<String>,
    /// How many workers may run at once.
    pub(super) workers: usize,
    /// How many days a prompt that has ended can still be undone, zero for
    /// as long as it is kept.
    pub(super) undo_keep_days: u16,
    /// The coordinator's instructions, written as each one starts so they
    /// show the project as it is then, and a worker's.
    pub(super) coordinator_system: Box<dyn Fn() -> String + Send>,
    pub(super) worker_system: String,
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
    /// The application started for the prompt, when one was.
    pub(super) fn new_app(&self) -> Option<area::NewApp> {
        Some(area::NewApp {
            file: self.app.clone()?,
            text: self.started.clone()?,
        })
    }
}

/// Who presents a token: the role, the agent's number among the prompt's
/// agents, and a worker's task.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::api) struct Pass {
    pub(in crate::api) role: Role,
    pub(super) agent: u32,
    pub(super) task: Option<String>,
}

/// The token each live agent of the prompt presents for its tools: one made
/// for each agent as it starts, and gone once it ends.
#[derive(Default)]
pub(in crate::api) struct Passes(Vec<(Token, Pass)>);

impl Passes {
    /// Whose `token` is, while that agent runs.
    pub(in crate::api) fn admits(&self, token: &str) -> Option<Pass> {
        self.0
            .iter()
            .find(|(held, _)| held.matches(token))
            .map(|(_, pass)| pass.clone())
    }

    fn give(&mut self, token: Token, pass: Pass) {
        self.0.push((token, pass));
    }

    fn retire(&mut self, agent: u32) {
        self.0.retain(|(_, pass)| pass.agent != agent);
    }

    /// How many agents hold a token now.
    #[cfg(all(test, unix))]
    fn len(&self) -> usize {
        self.0.len()
    }
}

/// Cooks the project at a folder until the flag is set: nothing, or why it
/// failed. Shared with the thread a check runs on.
pub(super) type Cook = Arc<dyn Fn(&Path, &AtomicBool) -> Result<(), CookFailed> + Send + Sync>;

/// Grants task `task` what it asks to hold, making any new areas: all it now
/// holds and the files written for it, or why nothing was granted.
pub(super) type Grant = Box<dyn Fn(&str, &Ask) -> Result<Granted, String> + Send>;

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
        workers: Vec::new(),
        checks: Checks::default(),
        replan: false,
        started: 0,
        left: Left::of(&context.folder),
        context,
        noted: 0,
        unmade: Vec::new(),
        alive: Instant::now(),
    };
    publish(&drive.last);
    let message = brief::request(drive.prompt.text(), drive.prompt.direction());
    drive.start_coordinator(&message);
    drive.show();
    loop {
        if drive.prompt.is_over() && drive.coordinator.is_none() && drive.no_worker_live() {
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

// An agent of the prompt that is running: its program, its protocol, and
// when it must have ended once its input closed.
struct Live {
    // Its number among the agents the prompt started.
    number: u32,
    agent: Agent,
    adapter: Box<dyn Adapter>,
    closing: Option<Instant>,
    _files: RunFiles,
}

impl Live {
    // Close its input, and give it a moment to end.
    fn close(&mut self) {
        self.agent.close_input();
        self.closing.get_or_insert_with(|| Instant::now() + GRACE);
    }

    // Kill it if it has not ended in its moment.
    fn expire(&self) {
        if self
            .closing
            .is_some_and(|deadline| Instant::now() >= deadline)
        {
            self.agent.kill();
        }
    }

    // Tell it `lines`, in order.
    fn send(&self, lines: &[String]) -> std::io::Result<()> {
        lines.iter().try_for_each(|line| self.agent.send(line))
    }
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
    // Whether the folder of areas was made for them.
    all: bool,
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
        self.workers
            .iter()
            .find(|w| w.live.as_ref().is_some_and(|l| l.number == number))
            .map(|w| Who::Worker(w.id.clone()))
    }

    fn live(&mut self, who: &Who) -> Option<&mut Live> {
        match who {
            Who::Coordinator => self.coordinator.as_mut(),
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

    // Agent `number` has ended or is ending: its token reaches nothing now.
    fn retire(&self, number: u32) {
        self.context
            .passes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retire(number);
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
                    Some(who) => {
                        let full = full.to_string_lossy().into_owned();
                        self.allow(&who, "", &Wants::Write(Some(full)))
                    }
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
            (Who::Coordinator, Told::Planned(plan)) => self.prompt.planned(plan),
            (who, Told::Asked(question)) => self.prompt.ask(&who, question),
            (Who::Worker(id), Told::Done(report)) => {
                if let Some(run) = self.prompt.worker(&id) {
                    run.done(report);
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

    // What task `id`'s problems are told apart by.
    fn routing(&mut self, id: &str) -> Option<Routing> {
        let others = self.others(id);
        let before = self.worker(id)?.before.known.clone();
        let wrote = self.prompt.worker(id)?.wrote().clone();
        Some(Routing {
            wrote,
            earlier: self.prompt.wrote_before(),
            before,
            others,
        })
    }

    // The prompt's running tasks other than `id`, and what each holds. A task
    // whose run is over still counts until its worker is gone: what it wrote
    // stays in the project until then, and is not another's to fix.
    fn others(&mut self, id: &str) -> Vec<Other> {
        let workers = &self.workers;
        self.prompt
            .workers()
            .filter(|run| {
                let other = &run.view().id;
                other != id && (!run.state().is_over() || workers.iter().any(|w| &w.id == other))
            })
            .map(|run| Other {
                id: run.view().id.clone(),
                title: run.view().title.clone(),
                claim: run.claim().clone(),
            })
            .collect()
    }

    // One line the agent `who` wrote.
    fn read(&mut self, who: &Who, line: &str) {
        let Some(live) = self.live(who) else {
            return;
        };
        let Read {
            activities,
            replies,
            permits,
            done,
        } = live.adapter.read(line);
        if let Who::Worker(id) = who {
            for request in done {
                self.left.done(id, &request);
            }
        }
        if !replies.is_empty() && !self.say(who, "a reply", |_| replies) {
            return;
        }
        for Permit { request, wants } in permits {
            self.permit(who, &request, &wants);
        }
        for activity in activities {
            let spend = matches!(activity, Activity::Spend { .. });
            let turn = self.prompt.run_of(who).and_then(|run| run.fold(activity));
            if let Some(turn) = turn {
                match who {
                    Who::Coordinator => self.coordinator_turn(turn),
                    Who::Worker(id) => self.worker_turn(id, turn),
                }
            }
            if spend {
                self.budget();
            }
        }
    }

    // Tell agent `who` the lines its adapter makes, which are `what`: whether
    // it took them. One that did not is closed, and its run goes no further.
    fn say(
        &mut self,
        who: &Who,
        what: &str,
        lines: impl FnOnce(&mut dyn Adapter) -> Vec<String>,
    ) -> bool {
        let Some(live) = self.live(who) else {
            return false;
        };
        let lines = lines(live.adapter.as_mut());
        let Err(e) = live.send(&lines) else {
            return true;
        };
        live.close();
        self.lost(who, &format!("the agent did not take {what}: {e}"));
        false
    }

    // Close agent `who`'s input, and let its token reach nothing more.
    fn close(&mut self, who: &Who) {
        if let Some(live) = self.live(who) {
            live.close();
            let number = live.number;
            self.retire(number);
        }
    }

    // Answer agent `who`'s `request` for what it `wants`: a write the task's
    // claim holds is allowed, and is the task's from then on; anything else
    // is refused with why. The coordinator writes nothing.
    fn permit(&mut self, who: &Who, request: &str, wants: &Wants) {
        let answer = self.allow(who, request, wants).err();
        self.say(who, "an answer", |adapter| {
            adapter.permit(request, answer.as_deref())
        });
    }

    // Whether agent `who` may do what it `wants`: the project's file it
    // writes, now the task's, or why not, which shows as its step. The
    // coordinator holds nothing, so it may write nothing. A file something
    // else changed since the prompt left it is noted, as the write is over
    // that change. A write of the agent's own is let under `request`.
    fn allow(&mut self, who: &Who, request: &str, wants: &Wants) -> Result<String, String> {
        let (folder, scope) = (&self.context.folder, &self.context.scope);
        let run = self.prompt.run_of(who).ok_or("no task is running")?;
        let allowed = permitted(wants, folder, run.claim(), scope);
        // Kept with the open task too, so a server that stops knows what
        // was the agent's to put back.
        if let (Ok(path), Who::Worker(id)) = (&allowed, who) {
            self.context.journal.let_write(id, path);
            let began = self
                .workers
                .iter()
                .find(|w| w.id == *id)
                .and_then(|w| w.before.files.get(path))
                .map(|entry| entry.hash().to_string());
            if self.left.let_write(path, id, request, began.as_deref()) {
                self.strayed(path);
            }
        }
        let run = self.prompt.run_of(who).ok_or("no task is running")?;
        run.fold(match &allowed {
            Ok(path) => Activity::Wrote(path.clone()),
            Err(why) => Activity::Step(format!("Refused: {why}")),
        });
        allowed
    }

    // Agent `who` could not be told something, for `why`.
    fn lost(&mut self, who: &Who, why: &str) {
        if let Some(run) = self.prompt.run_of(who) {
            run.exited(why.to_string());
        }
        if *who == Who::Coordinator {
            self.prompt.fail(format!("the coordinator stopped: {why}"));
        }
    }

    // Task `id`'s worker asks to hold more: granted unless a task of the
    // prompt not run yet writes part of it, or another live task holds it.
    fn widen(&mut self, id: &str, ask: &Ask) -> Result<Claim, String> {
        if let Some(title) = plan::owner(self.prompt.later(), ask) {
            return Err(format!(
                "the task '{title}' comes after you and writes that; leave it to that task, \
                 and say in `unsolved` what it needs"
            ));
        }
        if let Some(name) = self.unmaking(ask) {
            return Err(format!(
                "the area {name} is being taken away, as the task that made it failed; \
                 claim something else, or ask the user"
            ));
        }
        let run = self.prompt.worker(id).ok_or("no task is running")?;
        if run.state().is_over() {
            return Err("the task has ended".to_string());
        }
        // Kept before the grant makes them, as when the task began, so a
        // server that stops from here on takes the new areas away too.
        if !ask.new_areas.is_empty() {
            self.reopen(id, &ask.new_areas)
                .map_err(|e| format!("the project could not be noted: {e}"))?;
        }
        self.note_strayed();
        let granted = (self.context.grant)(id, ask);
        self.left.settle(
            granted
                .iter()
                .flat_map(|g| g.wrote.iter().map(String::as_str)),
        );
        if granted.is_err()
            && let Err(e) = self.reopen(id, &[])
        {
            tracing::warn!("what the task holds could not be kept: {e}");
        }
        let Granted { claim, wrote, .. } = granted?;
        let run = self.prompt.worker(id).ok_or("no task is running")?;
        run.claimed(claim.clone(), wrote, &ask.new_areas);
        if let Err(e) = self.reopen(id, &[]) {
            tracing::warn!("what the task holds could not be kept: {e}");
        }
        Ok(claim)
    }

    // Keep running task `id`'s open record again, as the task stands now,
    // with the areas `more` about to be made for it.
    fn reopen(&mut self, id: &str, more: &[String]) -> std::io::Result<()> {
        let Some(run) = self.prompt.worker(id) else {
            return Ok(());
        };
        let (title, claim) = (run.view().title.clone(), run.claim().clone());
        let wrote = run.wrote().iter().cloned().collect();
        // Only a name nothing is under: an area that is there is not the
        // task's, and the grant refuses it.
        let free = more
            .iter()
            .filter(|name| area::is_free(&self.context.folder, name));
        let made = run.made().iter().chain(free).cloned().collect();
        let Some(worker) = self.workers.iter().find(|w| w.id == id) else {
            return Ok(());
        };
        self.context.journal.open(&Open {
            task: id.to_string(),
            title,
            since: worker.since,
            before: worker.before.files.clone(),
            folders: worker.before.folders.clone(),
            claim,
            wrote,
            made,
        })
    }

    // The user answered a question waiting: that of `to`, or the one shown.
    // The prompt keeps it for any coordinator that plans again.
    fn answer(&mut self, to: Option<String>, text: &str) {
        let Some(asking) = self.prompt.asking() else {
            return;
        };
        let target = to.unwrap_or(asking);
        let who = if target == self.prompt.id() {
            Who::Coordinator
        } else {
            Who::Worker(target)
        };
        let asked = self
            .prompt
            .run_of(&who)
            .filter(|run| run.state() == State::Asking)
            .and_then(|run| run.view().asked.clone());
        let Some(asked) = asked else {
            return;
        };
        if self.say(&who, "the answer", |adapter| adapter.message(text)) {
            if let Some(run) = self.prompt.run_of(&who) {
                run.answered();
            }
            self.prompt.heard(asked.question, text.to_string());
        }
    }

    // End the prompt for having used its tokens, or only the polish task
    // when that is all that runs: what the plan's tasks did is done.
    fn budget(&mut self) {
        let limit = self.context.token_limit;
        if self.prompt.is_over() || limit.is_none_or(|limit| self.prompt.spent() < limit) {
            return;
        }
        if let Some(run) = self.prompt.polishing() {
            run.failed(BUDGET.to_string());
            self.kill();
            return;
        }
        self.context.stopping.store(true, Ordering::Relaxed);
        self.prompt.fail(BUDGET.to_string());
        self.kill();
    }

    // End every agent at once, after the line that ends a turn in progress
    // for a program that has one.
    fn kill(&mut self) {
        let lives = self
            .coordinator
            .iter_mut()
            .chain(self.workers.iter_mut().filter_map(|w| w.live.as_mut()));
        for live in lives {
            let lines = live.adapter.interrupt();
            drop(live.send(&lines));
            live.agent.kill();
        }
    }

    fn expire(&self) {
        if let Some(live) = &self.coordinator {
            live.expire();
        }
        for live in self.workers.iter().filter_map(|w| w.live.as_ref()) {
            live.expire();
        }
    }

    // Whether the limit, if there is one, leaves too few tokens to start an
    // agent with.
    fn short_of_tokens(&self) -> bool {
        self.context
            .token_limit
            .is_some_and(|limit| limit.saturating_sub(self.prompt.spent()) < LEAST_TOKENS)
    }

    // Start agent `role`, for task `task` when it is a worker, with `system`,
    // and send it `message`. It is refused when the limit leaves too few
    // tokens to start an agent with.
    fn launch(
        &mut self,
        role: Role,
        task: Option<String>,
        system: String,
        message: &str,
    ) -> Result<Live, String> {
        if self.short_of_tokens() {
            return Err(BUDGET.to_string());
        }
        self.started += 1;
        let number = self.started;
        let token = Token::generate().map_err(|e| format!("the agent's token: {e}"))?;
        let brief = Brief {
            role,
            system,
            tools_url: self.context.tools_url.clone(),
            token: token.as_str().to_string(),
            model: self.context.model.clone(),
            effort: self.context.effort.clone(),
            folder: self.context.folder.clone(),
        };
        let context = &self.context;
        // A folder each, so one ending never takes the next one's files.
        let files = RunFiles::at(&context.files.join(format!("{}-{number}", role.name())));
        let mut adapter = (context.provider.adapter)(&context.folder);
        let launch = adapter
            .start(&brief, &files.0)
            .map_err(|e| format!("the agent's files could not be written: {e}"))?;
        context
            .passes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .give(
                token,
                Pass {
                    role,
                    agent: number,
                    task,
                },
            );
        let agent = Agent::launch(
            &context.program,
            &launch.args,
            &others_keys(context.provider.id),
            &context.folder,
            self.sender.clone(),
            move |output| RunEvent::Output(number, output),
        );
        let mut live = match agent {
            Ok(agent) => Live {
                number,
                agent,
                adapter,
                closing: None,
                _files: files,
            },
            Err(e) => {
                self.retire(number);
                return Err(format!("the agent did not start: {e}"));
            }
        };
        let mut lines = launch.lines;
        lines.extend(live.adapter.message(message));
        if let Err(e) = live.send(&lines) {
            live.close();
            self.retire(number);
            return Err(format!("the agent did not take its brief: {e}"));
        }
        Ok(live)
    }

    // Start a coordinator and send it `message`: the prompt, or why a task
    // failed. An earlier one has ended, or is ending, and is killed.
    fn start_coordinator(&mut self, message: &str) {
        let system = (self.context.coordinator_system)();
        match self.launch(Role::Coordinator, None, system, message) {
            Ok(live) => {
                if let Some(old) = self.coordinator.replace(live) {
                    old.agent.kill();
                }
                self.prompt.coordinator.restarted();
                self.prompt.coordinator.sent();
            }
            Err(why) => {
                self.prompt.coordinator.exited(why.clone());
                self.prompt.fail(why);
            }
        }
    }

    // What follows the end of one of the coordinator's turns.
    fn coordinator_turn(&mut self, turn: TurnEnd) {
        match turn {
            TurnEnd::Pending | TurnEnd::AwaitAnswer => {}
            TurnEnd::Over => {
                let why = self
                    .prompt
                    .coordinator
                    .view()
                    .error
                    .clone()
                    .unwrap_or_else(|| "the coordinator ended".to_string());
                self.prompt.fail(why);
                self.close(&Who::Coordinator);
            }
            TurnEnd::Check => {
                if let Some(plan) = self.prompt.take_plan() {
                    self.follow(plan);
                } else {
                    // What it said instead is why, as far as it knows.
                    let said = self.prompt.coordinator.view().said.as_deref();
                    let why = said.map(str::trim).filter(|said| !said.is_empty());
                    let why = why.unwrap_or(NO_PLAN).to_string();
                    self.prompt.fail(why);
                    self.close(&Who::Coordinator);
                }
            }
        }
    }

    // Run the tasks of `plan`, or end the prompt with its answer.
    fn follow(&mut self, plan: Plan) {
        let first = self.prompt.first_plan();
        self.prompt.coordinator.idle();
        if plan.tasks.is_empty() {
            let answer = plan.answer.unwrap_or_default();
            if first {
                self.prompt.answered(answer);
            } else {
                self.prompt.fail(answer);
            }
            self.close(&Who::Coordinator);
            return;
        }
        self.prompt.directed(plan.direction, plan.polish);
        self.prompt.take_tasks(plan.tasks);
        // Its work is done until a task fails, when a new one, capped by what
        // the workers left, plans again.
        self.close(&Who::Coordinator);
        self.fill();
    }

    // Start every task that is ready, while a worker is free, or end the
    // prompt when none is left.
    fn fill(&mut self) {
        // Found once, as starting a task never moves it.
        let mut app = None;
        loop {
            if self.prompt.is_over() {
                self.close(&Who::Coordinator);
                return;
            }
            if self.replan || self.workers.len() >= self.context.workers {
                return;
            }
            if self.prompt.later().next().is_none() {
                if self.workers.is_empty() {
                    // The polish is extra, so it is left out sooner than it
                    // ends the prompt for its tokens.
                    let folder = &self.context.folder;
                    if !self.short_of_tokens()
                        && self.prompt.add_polish(|name| area::exists(folder, name))
                    {
                        continue;
                    }
                    self.prompt.finished();
                    self.close(&Who::Coordinator);
                }
                return;
            }
            if self.short_of_tokens() {
                if self.workers.is_empty() {
                    self.prompt.fail(BUDGET.to_string());
                    self.close(&Who::Coordinator);
                }
                return;
            }
            // A task that makes an area, or that names the application's
            // file, waits while another task holds that file.
            let app = app.get_or_insert_with(|| self.app_name()).as_deref();
            let held = app.filter(|app| self.prompt.claims().any(|claim| claim.covers(app)));
            let Some((id, task)) = self.prompt.next_task(|task| {
                held.is_none_or(|app| {
                    task.new_areas.is_empty()
                        && !task
                            .files
                            .iter()
                            .any(|file| file.trim_start_matches("./") == app)
                })
            }) else {
                // Each waits for a task still running, or for one that will
                // never be done, which only a failure leaves and a replan
                // takes up.
                if self.workers.is_empty() {
                    self.prompt
                        .fail("the tasks left wait for tasks that did not finish".to_string());
                    self.close(&Who::Coordinator);
                }
                return;
            };
            // A task whose worker never started ends here, as a failed one
            // does: what was made for it is put back, and a new plan is asked
            // for.
            if let Err(why) = self.start_worker(&id, &task) {
                if let Some(run) = self.prompt.worker(&id) {
                    run.exited(why);
                }
                if self.worker(&id).is_none_or(|w| w.live.is_none()) {
                    self.task_over(&id);
                }
                return;
            }
        }
    }

    // The application's file as the project names it, none while the project
    // has several and the prompt is about none. Finding it may walk the whole
    // project.
    fn app_name(&self) -> Option<String> {
        let folder = &self.context.folder;
        let app = area::app_file(folder, self.context.app.as_deref()).ok()?;
        Some(named(folder, &app))
    }

    // Whether a running task other than `id` holds the application's file,
    // which its agent may be writing.
    fn app_held_beside(&self, id: &str) -> bool {
        self.prompt.claims_but(id).next().is_some()
            && self
                .app_name()
                .is_some_and(|app| self.prompt.claims_but(id).any(|claim| claim.covers(&app)))
    }

    // Note the project, grant the task its claim, and start its worker.
    fn start_worker(&mut self, id: &str, task: &Task) -> Result<(), String> {
        let folder = self.context.folder.clone();
        // Noted afresh for each task: the one started just before has made its
        // areas, and its agent may be writing.
        let (files, folders) = self
            .context
            .journal
            .noted(&folder, &self.context.scope)
            .map_err(|e| format!("the project could not be noted: {e}"))?;
        self.noted += 1;
        // Kept before anything is written for the task, so a server that
        // stops from here on can still put it back.
        let mut open = Open {
            task: id.to_string(),
            title: task.title.clone(),
            since: self.noted,
            before: files.clone(),
            folders: folders.clone(),
            claim: Claim::default(),
            wrote: Vec::new(),
            // Only a name nothing is under, as for a later claim.
            made: task
                .new_areas
                .iter()
                .filter(|name| area::is_free(&folder, name))
                .cloned()
                .collect(),
        };
        self.context.journal.alive(self.prompt.id());
        self.alive = Instant::now();
        self.context
            .journal
            .open(&open)
            .map_err(|e| format!("the project could not be noted: {e}"))?;
        // The prompt is kept before the first write for its first task too,
        // so a server that stops from here on finds it.
        self.keep_so_far();
        self.workers.push(Worker {
            id: id.to_string(),
            since: self.noted,
            live: None,
            before: Before {
                files,
                folders,
                known: check(&folder).known(),
            },
            strayed: BTreeSet::new(),
            waiting: false,
        });
        self.note_strayed();
        let granted = (self.context.grant)(id, &task.ask());
        self.left.settle(
            granted
                .iter()
                .flat_map(|g| g.wrote.iter().map(String::as_str)),
        );
        let Granted { claim, wrote, .. } =
            granted.map_err(|why| format!("its claim was refused: {why}"))?;
        open.claim = claim.clone();
        open.wrote.clone_from(&wrote);
        if let Err(e) = self.context.journal.open(&open) {
            tracing::warn!("what the task holds could not be kept: {e}");
        }
        if let Some(run) = self.prompt.worker(id) {
            run.claimed(claim.clone(), wrote, &task.new_areas);
        }
        // Kept with the task begun, so a server that stops shows it so.
        self.keep_so_far();
        let message = brief::task(&brief::Work {
            request: self.prompt.text(),
            direction: self.prompt.direction(),
            redirected: self.prompt.redirected(),
            task,
            claim: &claim,
            earlier: &self.prompt.earlier_for(id),
            beside: &self.prompt.beside(id),
            pages: &(self.context.pages)(&task.docs),
        });
        let system = self.context.worker_system.clone();
        let live = self.launch(Role::Worker, Some(id.to_string()), system, &message)?;
        if let Some(worker) = self.worker(id) {
            worker.live = Some(live);
        }
        if let Some(run) = self.prompt.worker(id) {
            run.sent();
        }
        Ok(())
    }

    // Note that the prompt still runs, while a task does.
    fn alive(&mut self) {
        if !self.workers.is_empty() && self.alive.elapsed() >= ALIVE {
            self.context.journal.alive(self.prompt.id());
            self.alive = Instant::now();
        }
    }

    // What follows the end of one of task `id`'s worker's turns.
    fn worker_turn(&mut self, id: &str, turn: TurnEnd) {
        match turn {
            TurnEnd::Pending | TurnEnd::AwaitAnswer => {}
            TurnEnd::Over => self.close(&Who::Worker(id.to_string())),
            TurnEnd::Check => {
                if let Some(run) = self.prompt.worker(id) {
                    run.checking();
                }
                if !self.checks.queue.iter().any(|queued| queued == id) {
                    self.checks.queue.push_back(id.to_string());
                }
                self.pump();
            }
        }
    }

    // The index files of the areas made for task `id` that hold nothing.
    fn left_empty(&mut self, id: &str) -> Vec<String> {
        let made = self
            .prompt
            .worker(id)
            .map_or_else(Vec::new, |run| run.made().to_vec());
        made.iter()
            .map(|name| area::index_of(name))
            .filter(|index| {
                fs::read_to_string(self.context.folder.join(index))
                    .is_ok_and(|text| text.trim().is_empty())
            })
            .collect()
    }

    // Check the next task waiting for it, on a thread of its own, unless one
    // is being checked.
    fn pump(&mut self) {
        if self.checks.busy.is_some() || self.context.stopping.load(Ordering::Relaxed) {
            return;
        }
        while let Some(id) = self.checks.queue.pop_front() {
            let checking = self
                .prompt
                .worker(&id)
                .is_some_and(|run| run.state() == State::Checking);
            if !checking {
                continue;
            }
            let Some(routing) = self.routing(&id) else {
                continue;
            };
            let folder = self.context.folder.clone();
            let cook = Arc::clone(&self.context.cook);
            let stopping = Arc::clone(&self.context.stopping);
            let sender = self.sender.clone();
            let task = id.clone();
            let spawned = std::thread::Builder::new()
                .name("agent-check".to_string())
                .spawn(move || {
                    let cook = |root: &Path| cook(root, &stopping);
                    let (verdict, routed) = verify(&folder, &routing, &cook);
                    drop(sender.send(RunEvent::Verified {
                        task,
                        verdict,
                        routed,
                    }));
                });
            match spawned {
                Ok(_) => {
                    self.checks.busy = Some(id);
                    return;
                }
                Err(e) => {
                    if let Some(run) = self.prompt.worker(&id) {
                        run.failed(format!("the check could not start: {e}"));
                    }
                    self.close(&Who::Worker(id));
                }
            }
        }
    }

    // The server's check of task `id` ended with `verdict`.
    fn verified(&mut self, id: &str, verdict: Verdict, routed: &Routed) {
        if self.checks.busy.as_deref() == Some(id) {
            self.checks.busy = None;
        }
        // The stop on its way ends the prompt; the agent is told nothing.
        if self.context.stopping.load(Ordering::Relaxed) {
            return;
        }
        // A task is not done while an area made for it holds nothing: the
        // agent is told, as of any problem of its own.
        let empty = self.left_empty(id);
        let verdict = match verdict {
            Verdict::Clean if !empty.is_empty() => Verdict::Fix(format!(
                "These areas were made for the task and their index files are still empty: {}. Write each area's assets in its index file.",
                empty.join(", ")
            )),
            verdict => verdict,
        };
        // The running task this one's cook waits on, if any.
        let waits_on = match &verdict {
            Verdict::Wait(other) | Verdict::Theirs { id: other, .. } => Some(other.clone()),
            _ => None,
        };
        let waited = waits_on.as_deref().map(|other| {
            self.prompt
                .title(other)
                .unwrap_or_else(|| other.to_string())
        });
        let after = match self.prompt.worker(id) {
            Some(run) if run.state() == State::Checking => {
                run.found_elsewhere(&routed.elsewhere(), &routed.unused);
                match verdict {
                    Verdict::Fail(why) => {
                        run.failed(why);
                        Some(AfterCheck::Over)
                    }
                    Verdict::Fix(problems) => Some(run.checked(Err(problems))),
                    Verdict::Clean => {
                        Some(run.checked_elsewhere(&routed.appeared, &routed.dropped))
                    }
                    Verdict::Wait(_) => None,
                    Verdict::Theirs { id: other, why } => {
                        self.tell_cook_failed(&other, &why);
                        None
                    }
                }
            }
            _ => None,
        };
        if let (Some(other), Some(title)) = (&waits_on, &waited) {
            if let Some(run) = self.prompt.worker(id) {
                run.fold(Activity::Step(format!("Waiting for '{title}' to cook")));
            }
            // A task that ended while this check ran will not check again,
            // so this one is checked again now rather than left waiting.
            if self.workers.iter().any(|w| &w.id == other) {
                if let Some(worker) = self.worker(id) {
                    worker.waiting = true;
                }
            } else if !self.checks.queue.iter().any(|queued| queued == id) {
                self.checks.queue.push_back(id.to_string());
            }
            self.end_waits();
        }
        match after {
            Some(AfterCheck::Retry(message)) => self.tell(id, &message),
            Some(AfterCheck::Over) => self.close(&Who::Worker(id.to_string())),
            None => {}
        }
        // A check that ended other than waiting may let a waiting one cook.
        if waits_on.is_none() {
            self.recheck_waiting();
        }
        self.pump();
    }

    // The cook failed on an id in running task `other`'s area, for `why`: tell
    // its worker, as a new turn.
    fn tell_cook_failed(&mut self, other: &str, why: &str) {
        let Some(run) = self.prompt.worker(other) else {
            return;
        };
        if run.state().is_over() || run.state() == State::Asking {
            return;
        }
        run.check_failed(&format!("The cook failed: {why}"));
        run.sent();
        if let Some(worker) = self.worker(other) {
            worker.waiting = false;
        }
        self.checks.queue.retain(|queued| queued != other);
        self.tell(
            other,
            &format!(
                "The cook of the application failed on an id in your area. Fix it, then \
                 call done again.\n\n{why}"
            ),
        );
    }

    // Send task `id`'s worker `message` as its next turn.
    fn tell(&mut self, id: &str, message: &str) {
        self.say(&Who::Worker(id.to_string()), "the check", |adapter| {
            adapter.message(message)
        });
    }

    // When nothing is left to check and every running task waits on another,
    // none of them can cook: each ends as clean without a cook, as one with a
    // problem elsewhere does, so they never wait on each other for ever.
    fn end_waits(&mut self) {
        let stuck = self.checks.busy.is_none()
            && self.checks.queue.is_empty()
            && !self.workers.is_empty()
            && self.workers.iter().all(|w| w.waiting);
        if !stuck {
            return;
        }
        let waiting: Vec<String> = self
            .workers
            .iter_mut()
            .map(|w| {
                w.waiting = false;
                w.id.clone()
            })
            .collect();
        for id in waiting {
            let over = self
                .prompt
                .worker(&id)
                .filter(|run| run.state() == State::Checking)
                .map(|run| run.checked(Ok(())));
            if over == Some(AfterCheck::Over) {
                self.close(&Who::Worker(id));
            }
        }
    }

    // Take away the areas of failed tasks left joined to the application's
    // file, once no running task holds it, and keep that in the prompt's
    // record. What could not be taken away is said on its task.
    fn unmake(&mut self) {
        if self.unmade.is_empty()
            || self
                .app_name()
                .is_some_and(|app| self.prompt.claims().any(|claim| claim.covers(&app)))
        {
            return;
        }
        let prompt_id = self.prompt.id().to_string();
        let folder = &self.context.folder;
        let kept = Kept::of(&self.context, &prompt_id, &self.workers);
        let mut left = Vec::new();
        for unmade in std::mem::take(&mut self.unmade) {
            // An index written since is not this task's to take away; one
            // gone already is.
            let (stayed, gone): (Vec<String>, Vec<String>) =
                unmade.names.into_iter().partition(|name| {
                    fs::metadata(folder.join(area::index_of(name))).is_ok_and(|m| m.len() > 0)
                });
            let taken = area::application(folder, self.context.app.as_deref())
                .and_then(|app| area::unmake(folder, &app.path, &gone, unmade.all));
            kept.keep_now(unmade.taken, folder);
            match taken {
                Err(e) => left.push((
                    unmade.id,
                    format!("its areas could not be taken away: {e}"),
                    gone.into_iter().chain(stayed).collect(),
                )),
                Ok(()) if !stayed.is_empty() => left.push((
                    unmade.id,
                    "another task wrote in its areas meanwhile".to_string(),
                    stayed,
                )),
                Ok(()) => {}
            }
        }
        for (id, why, names) in left {
            self.left_behind(&id, &why, &names);
        }
    }

    // Say on task `id`, which is over, that areas `names` it made stay, for
    // `why`.
    fn left_behind(&mut self, id: &str, why: &str, names: &[String]) {
        let files: Vec<String> = names.iter().map(|name| area::index_of(name)).collect();
        self.prompt
            .left_behind(id, &format!("{why}: {}", files.join(", ")), &files);
    }

    // The area of `ask` that a failed task made and is to be taken away.
    fn unmaking(&self, ask: &Ask) -> Option<String> {
        ask.parts().into_iter().find_map(|part| {
            let name = area::in_areas(&part)?.split('/').next()?;
            self.unmade
                .iter()
                .flat_map(|unmade| &unmade.names)
                .find(|unmade| unmade.eq_ignore_ascii_case(name))
                .cloned()
        })
    }

    // Check again each task whose check waits on another.
    fn recheck_waiting(&mut self) {
        let waiting: Vec<String> = self
            .workers
            .iter_mut()
            .filter_map(|w| std::mem::take(&mut w.waiting).then(|| w.id.clone()))
            .collect();
        for id in waiting {
            if !self.checks.queue.contains(&id) {
                self.checks.queue.push_back(id);
            }
        }
    }

    // Agent `who`'s program ended, for `why`.
    fn exited(&mut self, who: &Who, why: &str) {
        let live = match who {
            Who::Coordinator => self.coordinator.take(),
            Who::Worker(id) => self.worker(id).and_then(|w| w.live.take()),
        };
        if let Some(live) = live {
            self.retire(live.number);
        }
        match who {
            // Ended between tasks, it cannot plan again; ended mid-turn, the
            // prompt cannot go on.
            Who::Coordinator => {
                if !self.prompt.is_over() && !self.prompt.coordinator.state().is_over() {
                    let why = format!("the coordinator {why}");
                    self.prompt.coordinator.exited(why.clone());
                    self.prompt.fail(why);
                    self.kill();
                }
            }
            Who::Worker(id) => {
                if let Some(run) = self.prompt.worker(id) {
                    run.exited(format!("the agent {why}"));
                }
                self.task_over(id);
            }
        }
    }

    // Task `id` is over: note what it changed, keep that in the prompt's
    // record, or put it back if the task failed, keep the prompt as it stands,
    // then go on.
    fn task_over(&mut self, id: &str) {
        // What its agent last wrote is as it left it, unless something else
        // changed that since.
        self.left.over(id);
        self.note_strayed();
        let at = self.workers.iter().position(|w| w.id == id);
        let worker = at.map(|at| self.workers.remove(at));
        self.checks.queue.retain(|queued| queued != id);
        let strayed = worker
            .as_ref()
            .map_or_else(BTreeSet::new, |w| w.strayed.clone());
        // Whether the folder of areas was made while the task ran.
        let areas_made = worker
            .as_ref()
            .is_some_and(|w| !w.before.folders.contains(area::AREAS));
        let prompt_id = self.prompt.id().to_string();
        let app = self.app_name();
        let Some(run) = self.prompt.worker(id) else {
            return;
        };
        let (record, mut recorded) = note(&self.context, worker, run);
        let outside = self
            .context
            .scope
            .outside(recorded.agent.iter().map(|file| file.path.as_str()));
        run.finish(recorded.agent, &outside);
        (self.context.release)(id);
        let state = run.state();
        let puts_back = state == State::Failed && !record.is_empty();
        // Putting a file back would lose what something else changed in it
        // while the task ran, so the task's changes stay. The application's
        // file is put back whole only for a task that held it: otherwise
        // only the lines of the task's areas come out of it, and what else
        // changed in it stays.
        let whole_app = app.as_ref().is_some_and(|app| run.claim().covers(app));
        let edited: Vec<String> = record
            .paths()
            .filter(|path| strayed.contains(*path))
            .filter(|path| whole_app || Some(*path) != app.as_deref())
            .map(str::to_string)
            .collect();
        let app_held = puts_back && self.app_held_beside(id);
        // What the prompt's other tasks wrote is theirs, not something else's.
        recorded
            .others
            .retain(|file| !self.prompt.wrote_beside(id, &file.path));
        // Noted beside each task still running, before any of it is put
        // back: a server that stops must not put one of those back onto
        // what it began with where this task changed it since.
        for worker in &self.workers {
            self.context.journal.beside(&worker.id, record.paths());
        }
        let kept = Kept::of(&self.context, &prompt_id, &self.workers);
        let back = match self.prompt.worker(id) {
            Some(run) if puts_back && !edited.is_empty() => {
                kept.kept_back(record, run, UndoError::Changed(edited));
                PutBack::default()
            }
            Some(run) if puts_back => kept.put_back(
                record,
                run,
                &self.context.folder,
                app_held,
                areas_made,
                Ended::Failed,
            ),
            _ => {
                kept.keep(record);
                PutBack::default()
            }
        };
        if let Some((names, taken)) = back.later {
            self.unmade.push(Unmade {
                id: id.to_string(),
                names,
                all: areas_made,
                taken,
            });
        }
        self.context.journal.shut(id);
        self.prompt.task_over(id, recorded.others);
        if let Some((why, names)) = back.stayed {
            self.left_behind(id, &why, &names);
        }
        self.unmake();
        self.left.settle([]);
        // With no task running, a file back as it was leaves the record.
        if self.workers.is_empty()
            && let Err(e) = self
                .context
                .journal
                .keep(&prompt_id, TaskRecord::default(), &[])
        {
            tracing::warn!("the prompt's record could not be settled: {e}");
        }
        self.keep_so_far();
        if self.prompt.is_over() {
            self.close(&Who::Coordinator);
            return;
        }
        // A polish task that failed is put back and left at that.
        if state != State::Done && !self.prompt.is_polish(id) {
            self.replan = true;
        }
        // Another task's check may have waited on this one.
        self.recheck_waiting();
        self.pump();
        self.go_on();
    }

    // After a task: start what is ready, or, once a task has failed and the
    // running ones have ended, plan again.
    fn go_on(&mut self) {
        if !self.replan {
            self.fill();
            return;
        }
        if !self.workers.is_empty() {
            return;
        }
        self.replan = false;
        if !self.prompt.may_replan() {
            let why = self.prompt.failures().last().map_or_else(String::new, |f| {
                format!("the task '{}' failed: {}", f.title, f.why)
            });
            self.prompt.fail(why);
            self.close(&Who::Coordinator);
            return;
        }
        let pending: Vec<Task> = self.prompt.later().cloned().collect();
        let message = brief::failed(&brief::Replan {
            request: self.prompt.text(),
            direction: self.prompt.direction(),
            polish: self.prompt.polish_wanted(),
            heard: self.prompt.answers(),
            earlier: &self.prompt.earlier(),
            failures: self.prompt.failures(),
            pending: &pending,
        });
        self.start_coordinator(&message);
    }

    // Note each file something else changed since the prompt left it, before
    // the server writes for the prompt again.
    fn note_strayed(&mut self) {
        for path in self.left.strayed() {
            self.strayed(&path);
        }
    }

    // Something else changed the file at `path` since the prompt left it:
    // noted for the prompt's undo, and for each task running, which is not
    // put back over it should it fail.
    fn strayed(&mut self, path: &str) {
        self.context.journal.stray(self.prompt.id(), path);
        for worker in &mut self.workers {
            worker.strayed.insert(path.to_string());
        }
    }

    // Keep the prompt as it stands, so a server that ends before it does
    // keeps what its finished tasks did.
    fn keep_so_far(&mut self) {
        self.show();
        let view = RunView {
            undoable: self.context.journal.has(self.prompt.id()),
            ..self.last.clone()
        };
        if let Err(e) = self.keep(&view) {
            tracing::warn!("the prompt could not be kept: {e}");
        }
    }

    // Keep `view` of the prompt, with its tasks' briefs.
    fn keep(&self, view: &RunView) -> std::io::Result<()> {
        let context = &self.context;
        context
            .history
            .save_with(view, self.prompt.briefs(), &context.project)
    }

    // The prompt is over: keep it, and tell `publish`.
    fn end(mut self) -> RunView {
        let id = self.prompt.id().to_string();
        self.context.journal.over(&id);
        let undoable = self.context.journal.has(&id);
        self.drop_unused_app(undoable);
        self.prompt.close(now(), undoable);
        self.show();
        if let Err(e) = self.keep(&self.last) {
            tracing::warn!("the prompt could not be kept: {e}");
        }
        kept::clear_old(
            &self.context.journal,
            &self.context.history,
            self.context.undo_keep_days,
            now(),
        );
        self.last
    }
}

impl Drive<'_> {
    // Take away the application started for the prompt when it ends with
    // none of its changes `kept`, so a prompt that failed or was stopped
    // before a task finished leaves no empty application. Kept changes are
    // the Undo's to take away, the application with them.
    fn drop_unused_app(&self, kept: bool) {
        if kept {
            return;
        }
        if let Some(started) = self.context.new_app()
            && let Err(e) = started.take_away(&self.context.folder)
        {
            let app = &started.file;
            tracing::warn!("the unused application in {app} could not be taken away: {e}");
        }
    }
}

// Note on `run` what its task, which `worker` ran, changed: the record of it,
// and the files. Only what the agent was let write is its doing: a file the
// user saved meanwhile is reported, neither blamed on it nor undone. A task
// whose project could not be noted before it began changed nothing.
fn note(context: &Context, worker: Option<Worker>, run: &mut Run) -> (TaskRecord, Recorded) {
    let Some(Worker { before, since, .. }) = worker else {
        return Default::default();
    };
    let scope = &context.scope;
    match context.journal.snapshot(&context.folder, scope) {
        Ok(after) => {
            let wrote = |path: &str| run.wrote().contains(path);
            let (record, recorded) =
                Journal::task(&before.files, &after, &before.folders, wrote, scope);
            (record.since(since), recorded)
        }
        Err(e) => {
            run.exited(format!("what the task changed could not be noted: {e}"));
            Default::default()
        }
    }
}

// What became of a failed task's areas as it was put back: those to take
// away once no running task holds the application's file, with what the task
// changed in it and their index files, and those that stay, and why.
#[derive(Default)]
pub(super) struct PutBack {
    later: Option<(Vec<String>, TaskRecord)>,
    pub(super) stayed: Option<(String, Vec<String>)>,
}

// How a task that is put back ended.
#[derive(Clone, Copy)]
pub(super) enum Ended {
    // It failed in a running prompt: what cannot go back is kept for the
    // prompt's undo.
    Failed,
    // A server stopped under it: what cannot go back stays, and none of it
    // is the undo's. `wrote_app` says whether its agent was let write the
    // application's file itself.
    Halted { wrote_app: bool },
}

// Where a prompt's tasks' changes are kept: the journal, the prompt, and
// what the tasks still running began with, which they may yet put back.
pub(super) struct Kept<'a> {
    // The file of the application the prompt is about, when it names one.
    pub(super) app: Option<&'a str>,
    pub(super) journal: &'a Journal,
    pub(super) generated: &'a Generated,
    pub(super) prompt: &'a str,
    pub(super) live: Vec<&'a Snapshot>,
}

impl<'a> Kept<'a> {
    // Where the changes of prompt `prompt`, whose tasks `workers` still run,
    // are kept.
    fn of(context: &'a Context, prompt: &'a str, workers: &'a [Worker]) -> Self {
        Self {
            app: context.app.as_deref(),
            journal: &context.journal,
            generated: &context.generated,
            prompt,
            live: workers.iter().map(|w| &w.before.files).collect(),
        }
    }

    // Put back what failed task `run` changed, as `record` holds, or keep it
    // in the prompt's record when a file changed since, saying so on the run.
    // The areas it made joined the application's file, which another task may
    // have changed since, so that file is never put back whole: the areas are
    // taken away, their lines and all, with the folder of areas when `all`
    // says it was made for them, and the prompt's record keeps that file as
    // it is then. While `app_held` says another running task holds
    // that file, whose agent may be writing it, each area's index stays,
    // empty, and the areas to take away later are returned, with what the
    // task changed in those files. Areas that could not be taken away or
    // emptied are returned too, to be said on the task once it is over.
    pub(super) fn put_back(
        &self,
        mut record: TaskRecord,
        run: &mut Run,
        folder: &Path,
        app_held: bool,
        all: bool,
        ended: Ended,
    ) -> PutBack {
        let made = run.made().to_vec();
        let halted = matches!(ended, Ended::Halted { .. });
        let joined = area::application(folder, self.app).ok().and_then(|app| {
            let app_name = named(folder, &app.path);
            // A task that held the file itself, or whose agent was let
            // write it under a server that stopped, is put back whole.
            let whole = match ended {
                Ended::Failed => run.claim().covers(&app_name),
                Ended::Halted { wrote_app } => wrote_app,
            };
            (!made.is_empty() && !whole).then(|| {
                let taken = record.take(&app_name);
                let mut indexes = TaskRecord::default();
                for name in &made {
                    indexes.join(record.take(&area::index_of(name)));
                }
                // With a task a server stopped under, whoever else wrote the
                // file while it ran cannot be told from the task: the
                // prompt's record takes the file as it is once the lines are
                // out only where it held the file just as it is now.
                let ours = !halted || self.journal.kept_as_now(self.prompt, &app_name, folder);
                (taken, indexes, app.path, ours)
            })
        });
        // Nothing is written unless all of it can be: each file to put back
        // and each index to take away is as the task left it, and the areas'
        // lines come out of the application's file first, so a write of it
        // that fails leaves everything in place.
        let ready = Journal::unchanged(&record, folder).and_then(|()| match &joined {
            Some((_, indexes, app, _)) => {
                Journal::unchanged(indexes, folder)?;
                if app_held {
                    return Ok(());
                }
                area::unjoin(folder, app, &made).map_err(|e| {
                    UndoError::Io(format!(
                        "its areas could not be taken out of the application's file: {e}"
                    ))
                })
            }
            None => Ok(()),
        });
        match ready.and_then(|()| self.journal.put_back(&record, folder)) {
            Ok(_) => {
                let mut back = PutBack::default();
                if let Some((mut taken, indexes, app, ours)) = joined {
                    if !ours {
                        taken = TaskRecord::default();
                    }
                    taken.join(indexes);
                    if app_held {
                        for name in &made {
                            if let Err(e) = fs::write(folder.join(area::index_of(name)), "") {
                                back.stayed = Some((
                                    format!("its areas could not be emptied: {e}"),
                                    made.clone(),
                                ));
                            }
                        }
                        // Kept now as well, so the contents it began with
                        // are kept meanwhile, and an undo takes the areas
                        // away should the server end before they go.
                        self.keep_now(taken.clone(), folder);
                        back.later = Some((made, taken));
                    } else {
                        if let Err(e) = area::unmake(folder, &app, &made, all) {
                            back.stayed =
                                Some((format!("its areas could not be taken away: {e}"), made));
                        }
                        self.keep_now(taken, folder);
                    }
                }
                run.put_back(None);
                back
            }
            // In doubt, a task a server stopped under stays as it is, and
            // none of it goes to the prompt's undo.
            Err(e) if halted => {
                run.put_back(Some(why_kept(e)));
                PutBack::default()
            }
            Err(e) => {
                if let Some((taken, indexes, ..)) = joined {
                    record.join(taken);
                    record.join(indexes);
                }
                self.kept_back(record, run, e);
                PutBack::default()
            }
        }
    }

    // Keep `record`, which could not be put back for `e`, saying so on `run`.
    fn kept_back(&self, record: TaskRecord, run: &mut Run, e: UndoError) {
        run.put_back(Some(why_kept(e)));
        self.keep(record);
    }

    // Add `record` to the prompt's, each file's after as it is under
    // `folder` now.
    fn keep_now(&self, record: TaskRecord, folder: &Path) {
        match self.journal.noted_now(record, folder) {
            Ok(record) => self.keep(record),
            Err(e) => tracing::warn!("what a task changed could not be noted: {e}"),
        }
    }

    // Add `record` to the prompt's, so its undo puts it back, and what it
    // made to the files agents made.
    fn keep(&self, record: TaskRecord) {
        self.generated.note(self.app, &record);
        if let Err(e) = self.journal.keep(self.prompt, record, &self.live) {
            tracing::warn!("what a task changed could not be kept: {e}");
        }
    }
}

// Why what a task changed could not be put back, for `e`.
fn why_kept(e: UndoError) -> String {
    match e {
        UndoError::Changed(paths) => format!("these changed since: {}", paths.join(", ")),
        e => e.to_string(),
    }
}

// The folder of files an agent is started with, such as its token: made
// empty for it, and taken away when it ends, however it ends.
struct RunFiles(PathBuf);

impl RunFiles {
    fn at(dir: &Path) -> Self {
        drop(fs::remove_dir_all(dir));
        Self(dir.to_path_buf())
    }
}

impl Drop for RunFiles {
    fn drop(&mut self) {
        if let Err(e) = fs::remove_dir_all(&self.0)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            tracing::warn!("the run's files could not be removed: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    use std::sync::mpsc::channel;

    use concinnity_testing::TempTree;

    use super::*;
    #[cfg(unix)]
    use crate::api::agent::claim::Claims;
    #[cfg(unix)]
    use crate::api::agent::provider;
    #[cfg(unix)]
    use crate::api::agent::run::{FileChange, Question};

    // The first agent a prompt starts.
    #[cfg(unix)]
    const COORDINATOR: u32 = 1;

    #[cfg(unix)]
    const APP: &str = "[\"AppConfig\",{\"name\":\"arena\"}]\n";

    // What the stand-in agent noted, in the store.
    #[cfg(unix)]
    const WOKEN: &str = "woken";
    #[cfg(unix)]
    const COORDINATORS: &str = "coordinators";
    #[cfg(unix)]
    const TOKENS: &str = "tokens";
    #[cfg(unix)]
    const KEPT: &str = "kept.json";
    #[cfg(unix)]
    const ORDER: &str = "order";
    #[cfg(unix)]
    const COOKING: &str = "cooking";
    // The answer to the test's claim, in the store.
    #[cfg(unix)]
    const CLAIMED: &str = "claimed";

    // What was noted beside the task on the application's file once the
    // market's had ended.
    #[cfg(unix)]
    const BESIDE: &str = "beside";

    // The open tasks' records as the latest grant found them, and as the
    // test's claim left them, in the store.
    #[cfg(unix)]
    const OPENING: &str = "opening";
    #[cfg(unix)]
    const OPENED: &str = "opened";

    // The records of the tasks open in the journal in `store`, as kept.
    #[cfg(unix)]
    fn open_records(store: &Path) -> String {
        let mut records: Vec<String> = fs::read_dir(store.join("journal/open"))
            .into_iter()
            .flatten()
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| path.extension().is_some_and(|e| e == "json"))
            .filter_map(|path| fs::read_to_string(path).ok())
            .collect();
        records.sort();
        records.join("\n")
    }

    // A stand-in for Claude Code in both roles, which notes each token it is
    // given. As the coordinator, which is given only the reading tools, it
    // notes how it was started and each message, and ends each turn. As a
    // worker, it first copies the prompt's kept record, then asks to write
    // its area's index file and writes `line` there once allowed, then ends
    // each turn it is given, reporting `used` tokens, until its input closes.
    // With `lose`, it then deletes the journal's copies, so what it wrote
    // cannot be put back. With `Pair::Meet`, the workers of the market and
    // the lamps each wait, for a while, until both have written; with
    // `Pair::Vanish`, the lamps' worker exits once a cook has begun; with
    // `Pair::Hold`, each waits, for a while, once it has written. A brief
    // that names no area is for a task on the application's file, which it
    // adds `line` to. Each notes when it starts and ends.
    #[cfg(unix)]
    fn agent(
        project: &Path,
        store: &Path,
        line: &str,
        used: u64,
        lose: bool,
        pair: Pair,
    ) -> String {
        let ask = |area: &str| {
            let file = if area == "app" {
                project.join("app.jsonl")
            } else {
                project.join(format!("areas/{area}/{area}.jsonl"))
            };
            let input = serde_json::json!({ "file_path": file, "content": "" });
            serde_json::json!({
                "type": "control_request",
                "request_id": "r1",
                "request": { "subtype": "can_use_tool", "tool_name": "Write", "input": input },
            })
            .to_string()
        };
        let result = |used: u64| {
            format!(
                r#"{{"type":"result","subtype":"success","is_error":false,"modelUsage":{{"m":{{"inputTokens":{used},"outputTokens":0}}}}}}"#
            )
        };
        format!(
            r#"#!/bin/sh
for arg in "$@"; do
  [ "$prev" = --mcp-config ] && grep -o 'Bearer [0-9a-f]*' "$arg" >> '{tokens}'
  prev="$arg"
done
case "$*" in
*Read,Glob,Grep*)
  echo "$*" >> '{coordinators}'
  while read message; do
    echo "$message" >> '{woken}'
    echo '{coordinator}'
  done
  exit 0;;
esac
cp '{history}' '{kept}' 2>/dev/null
read brief
case "$brief" in
*'`areas/stalls/`'*) area=stalls; echo '{stalls}';;
*'`areas/market/`'*) area=market; echo '{market}';;
*'`areas/lamps/`'*) area=lamps; echo '{lamps}';;
*) area=app; echo '{app}';;
esac
echo "start $area" >> '{order}'
read answer
case "$answer" in *'"allow"'*)
  if [ $area = app ]; then
    printf '%s\n' '{line}' | sed "s/AREA/$area/" >> app.jsonl
  else
    printf '%s\n' '{line}' | sed "s/AREA/$area/" > areas/$area/$area.jsonl
  fi;;
esac
{lose}
{meet}
echo "end $area" >> '{order}'
echo '{worker}'
while read more; do echo '{worker}'; done
"#,
            market = ask("market"),
            stalls = ask("stalls"),
            lamps = ask("lamps"),
            app = ask("app"),
            order = store.join(ORDER).display(),
            meet = match pair {
                Pair::Apart => String::new(),
                Pair::Meet => "if [ $area != stalls ]; then\n  n=0\n  while [ $n -lt 200 ] && ! { [ -s areas/market/market.jsonl ] && [ -s areas/lamps/lamps.jsonl ]; }; do sleep 0.05; n=$((n+1)); done\nfi".to_string(),
                Pair::Hold => "if [ $area != stalls ]; then\n  n=0\n  while [ $n -lt 200 ]; do sleep 0.05; n=$((n+1)); done\nfi".to_string(),
                Pair::Outlast => format!(
                    "if [ $area = app ]; then\n  n=0\n  while [ $n -lt 200 ] && ! grep -q 'end market' '{order}'; do sleep 0.05; n=$((n+1)); done\n  while [ $n -lt 400 ] && [ -s areas/market/market.jsonl ]; do sleep 0.05; n=$((n+1)); done\n  cat '{open}'/*.{beside} > '{noted}' 2>/dev/null\nfi",
                    order = store.join(ORDER).display(),
                    open = store.join("journal/open").display(),
                    beside = "beside",
                    noted = store.join(BESIDE).display(),
                ),
                Pair::Claimed => format!(
                    "n=0\nif [ $area = app ]; then\n  while [ $n -lt 200 ] && ! grep -q 'end market' '{order}'; do sleep 0.05; n=$((n+1)); done\n  while [ $n -lt 400 ] && [ -s areas/market/market.jsonl ]; do sleep 0.05; n=$((n+1)); done\nfi\nif [ $area = stalls ]; then\n  while [ $n -lt 400 ] && {{ [ -d areas/market ] || ! grep -q 'end market' '{order}'; }}; do sleep 0.05; n=$((n+1)); done\nfi\nif [ $area != market ]; then\n  while [ $n -lt 600 ] && [ ! -f '{claimed}' ]; do sleep 0.05; n=$((n+1)); done\nfi\nif [ $area = stalls ]; then\n  echo '{app}'\n  read again\n  case \"$again\" in *'\"allow\"'*) printf '%s\\n' '{line}' | sed s/AREA/app/ >> app.jsonl;; esac\nfi",
                    order = store.join(ORDER).display(),
                    claimed = store.join(CLAIMED).display(),
                    app = ask("app"),
                    line = line,
                ),
                Pair::Vanish => format!(
                    "if [ $area = lamps ]; then\n  n=0\n  while [ $n -lt 200 ] && [ ! -f '{cooking}' ]; do sleep 0.05; n=$((n+1)); done\n  exit 0\nfi",
                    cooking = store.join(COOKING).display()
                ),
            },
            coordinator = result(1_000),
            worker = result(used),
            tokens = store.join(TOKENS).display(),
            coordinators = store.join(COORDINATORS).display(),
            woken = store.join(WOKEN).display(),
            history = store.join("history/runs.json").display(),
            kept = store.join(KEPT).display(),
            lose = if lose {
                format!("rm -rf '{}'", store.join("journal/blobs").display())
            } else {
                String::new()
            },
        )
    }

    // A stand-in for Codex's app server in both roles, which notes each
    // thread it starts and each turn. It answers the handshake, starts a
    // thread, and ends each turn it is given, reporting tokens; as a worker,
    // which its instructions name, it says what it built first.
    #[cfg(unix)]
    fn codex(project: &Path, store: &Path) -> String {
        format!(
            r#"#!/bin/sh
role=coordinator
while IFS= read -r line; do
  case "$line" in
  *'"method":"initialize"'*) echo '{{"id":1,"result":{{}}}}';;
  *'"method":"config/read"'*) echo '{{"id":2,"result":{{"config":{{"mcp_servers":{{"mine":{{}}}}}}}}}}';;
  *'"method":"thread/start"'*)
    printf '%s
' "$line" >> '{threads}'
    case "$line" in *WORKER*) role=worker;; esac
    echo '{{"id":3,"result":{{"thread":{{"id":"th1"}},"model":"gpt-6.2-sol"}}}}';;
  *'"method":"turn/start"'*)
    id=$(printf '%s' "$line" | sed 's/^{{"id":\([0-9]*\),.*//')
    echo "{{"id":$id,"result":{{}}}}"
    echo "{{"method":"turn/started","params":{{"turn":{{"id":"tu$id"}}}}}}"
    echo "turn $role" >> '{order}'
    echo '{{"method":"thread/tokenUsage/updated","params":{{"tokenUsage":{{"total":{{"inputTokens":1000,"cachedInputTokens":0,"outputTokens":100}}}}}}}}'
    [ $role = worker ] && echo '["PointLight",{{"$id":"market.lamp"}}]' > '{index}'
    [ $role = worker ] && echo '{{"method":"item/completed","params":{{"item":{{"type":"agentMessage","text":"Built it."}}}}}}'
    echo '{{"method":"turn/completed","params":{{"turn":{{"status":"completed"}}}}}}';;
  esac
done
"#,
            index = project.join("areas/market/market.jsonl").display(),
            threads = store.join(THREADS).display(),
            order = store.join(ORDER).display(),
        )
    }

    #[cfg(unix)]
    const THREADS: &str = "threads";

    // How the stand-in workers of the market and the lamps run beside each
    // other.
    #[cfg(unix)]
    #[derive(Clone, Copy)]
    enum Pair {
        Apart,
        Meet,
        Vanish,
        // Each waits, for a while, once it has written: until it is stopped.
        Hold,
        // The one that edits the application's file waits, for a while, until
        // the market's agent has written its index and the index is empty
        // again, as a failed task's put-back leaves it while that file is
        // held.
        Outlast,
        // As `Outlast`, and then the one on the application's file waits, for
        // a while, until the test's claim was answered. The stalls' worker
        // waits until the market's area is gone and that claim was answered,
        // then asks to write the application's file and adds `line` to it,
        // for the app.
        Claimed,
    }

    // A claim a test asks for, once the first holds of the store and the
    // project, for the agent of that number.
    #[cfg(unix)]
    type Claimer = (fn(&Path, &Path) -> bool, u32, Ask);

    #[cfg(unix)]
    struct Fixture {
        project: TempTree,
        store: TempTree,
        folder: PathBuf,
        token_limit: Option<u64>,
        workers: usize,
        passes: Arc<Mutex<Passes>>,
        cook: Cook,
        // When the user stops the prompt: once this holds of the store.
        stop_when: Option<fn(&Path) -> bool>,
        // A claim the test asks for.
        claim: Option<Claimer>,
        // The provider whose protocol the stand-in speaks.
        provider: &'static str,
        // The file of the application the prompt is about.
        app: Option<String>,
        // What that application was started with, when for the prompt.
        started: Option<String>,
        // Whether the plan asks for a polish task.
        polish: bool,
    }

    #[cfg(unix)]
    impl Fixture {
        // A project whose stand-in worker writes `line`, with `AREA` for its
        // area's name, and uses a thousand tokens.
        fn new(line: &str) -> Self {
            Self::spending(line, 1_000)
        }

        // As `new`, with a worker that uses `used` tokens.
        fn spending(line: &str, used: u64) -> Self {
            Self::with(line, used, false, Pair::Apart)
        }

        // As `new`, with a worker that leaves nothing to put its changes
        // back from.
        fn losing(line: &str) -> Self {
            Self::with(line, 1_000, true, Pair::Apart)
        }

        // As `new`, running two tasks at once, whose cook fails on the
        // market's ids while the market's index holds anything.
        fn failing_market(line: &str, pair: Pair) -> Self {
            let fixture = Self::with(line, 1_000, false, pair);
            let index = fixture.folder.join("areas/market/market.jsonl");
            Self {
                workers: 2,
                cook: Arc::new(move |_, _| {
                    let text = fs::read_to_string(&index).unwrap_or_default();
                    if text.is_empty() {
                        Ok(())
                    } else {
                        Err(CookFailed::Broken("unknown id market.lamp".into()))
                    }
                }),
                ..fixture
            }
        }

        // As `new`, running two tasks at once, whose workers for the market
        // and the lamps wait for each other.
        fn meeting(line: &str) -> Self {
            Self {
                workers: 2,
                ..Self::with(line, 1_000, false, Pair::Meet)
            }
        }

        // As `new`, running two tasks at once, whose first cook notes that
        // it began, waits for the lamps' worker to exit, and fails on an id
        // in the lamps' area; every later cook passes.
        fn vanishing(line: &str) -> Self {
            let fixture = Self::with(line, 1_000, false, Pair::Vanish);
            let (passes, cooking) = (Arc::clone(&fixture.passes), fixture.store.join(COOKING));
            let cooks = std::sync::atomic::AtomicU32::new(0);
            Self {
                workers: 2,
                cook: Arc::new(move |_, _| {
                    if cooks.fetch_add(1, Ordering::Relaxed) > 0 {
                        return Ok(());
                    }
                    fs::write(&cooking, "").unwrap();
                    // The market's token is the only one left once the lamps'
                    // worker has gone.
                    for _ in 0..400 {
                        if passes.lock().unwrap().len() == 1 {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(25));
                    }
                    Err(CookFailed::Broken("unknown id lamps.lamp".into()))
                }),
                ..fixture
            }
        }

        fn with(line: &str, used: u64, lose: bool, pair: Pair) -> Self {
            use std::os::unix::fs::PermissionsExt;
            let project = TempTree::new();
            project.write("assets/app.jsonl", APP);
            let store = TempTree::new();
            // Where its agents work.
            let folder = project.path().canonicalize().unwrap().join("assets");
            store.write(
                "work/agent.sh",
                agent(&folder, store.path(), line, used, lose, pair),
            );
            let program = store.join("work/agent.sh");
            fs::set_permissions(&program, fs::Permissions::from_mode(0o755)).unwrap();
            Self {
                project,
                store,
                folder,
                token_limit: Some(100_000),
                workers: 1,
                passes: Arc::default(),
                cook: Arc::new(|_, _| Ok(())),
                stop_when: None,
                claim: None,
                provider: "claude",
                app: None,
                started: None,
                polish: false,
            }
        }

        // As `new`, with a stand-in for Codex's app server in both roles,
        // whose worker writes the market's index.
        fn codex() -> Self {
            use std::os::unix::fs::PermissionsExt;
            let fixture = Self::new("");
            fixture.store.write(
                "work/agent.sh",
                codex(&fixture.folder, fixture.store.path()),
            );
            let program = fixture.store.join("work/agent.sh");
            fs::set_permissions(&program, fs::Permissions::from_mode(0o755)).unwrap();
            Self {
                provider: "codex",
                ..fixture
            }
        }

        // What the stand-in noted in `file`, or nothing.
        fn noted(&self, file: &str) -> String {
            fs::read_to_string(self.store.join(file)).unwrap_or_default()
        }

        // Run a prompt whose coordinator plans `tasks`, each a new area.
        fn run(&self, tasks: &[&str]) -> RunView {
            self.run_after(tasks, Vec::new())
        }

        // As `run`, with each task waiting for the tasks `after` names.
        fn run_waiting(&self, tasks: &[(&str, &[usize])]) -> RunView {
            self.run_plan(tasks, Vec::new())
        }

        // As `run`, with `first` told to the prompt after the plan.
        fn run_after(&self, tasks: &[&str], first: Vec<RunEvent>) -> RunView {
            let tasks: Vec<(&str, &[usize])> = tasks.iter().map(|t| (*t, &[][..])).collect();
            self.run_plan(&tasks, first)
        }

        fn run_plan(&self, tasks: &[(&str, &[usize])], first: Vec<RunEvent>) -> RunView {
            let claims = Arc::new(Claims::default());
            let folder = self.folder.clone();
            // The fixture's assets folder is directly in its project's.
            let project = folder.parent().unwrap().to_path_buf();
            let scope = Scope::of(&folder);
            let grant: Grant = {
                let (claims, folder, scope) = (Arc::clone(&claims), folder.clone(), scope.clone());
                let (project, app) = (project.clone(), self.app.clone());
                let store = self.store.path().to_path_buf();
                Box::new(move |task: &str, ask: &Ask| {
                    drop(fs::write(store.join(OPENING), open_records(&store)));
                    claims.grant(&project, &folder, app.as_deref(), task, ask, &scope)
                })
            };
            let context = Context {
                program: self.store.join("work/agent.sh"),
                provider: provider::provider(self.provider).unwrap(),
                project,
                folder,
                app: self.app.clone(),
                started: self.started.clone(),
                scope,
                tools_url: "http://127.0.0.1:1/agent".into(),
                passes: Arc::clone(&self.passes),
                token_limit: self.token_limit,
                model: None,
                effort: None,
                workers: self.workers,
                undo_keep_days: 0,
                coordinator_system: Box::new(String::new),
                worker_system: "WORKER".to_string(),
                journal: Journal::at(self.store.join("journal")),
                generated: Generated::of(self.folder.parent().unwrap()),
                history: History::at(self.store.join("history")),
                files: self.store.join("work/run"),
                cook: Arc::clone(&self.cook),
                grant,
                release: Box::new(move |task: &str| claims.release(task)),
                pages: |_| String::new(),
                stopping: Arc::default(),
            };
            let plan = Plan {
                tasks: tasks
                    .iter()
                    .map(|(area, after)| {
                        // An area the project has already is claimed as it
                        // is, and any other is made.
                        // `app` stands for a task that edits the
                        // application's file.
                        let had = area::exists(&self.folder, area);
                        let (new_areas, areas, files) = if *area == "app" {
                            (Vec::new(), Vec::new(), vec!["app.jsonl".to_string()])
                        } else if had {
                            (Vec::new(), vec![area.to_string()], Vec::new())
                        } else {
                            (vec![area.to_string()], Vec::new(), Vec::new())
                        };
                        Task {
                            title: area.to_string(),
                            brief: format!("build the {area}"),
                            new_areas,
                            areas,
                            files,
                            after: after.to_vec(),
                            ..Task::default()
                        }
                    })
                    .collect(),
                answer: None,
                polish: self.polish,
                ..Plan::default()
            };
            let (sender, events) = channel();
            sender
                .send(RunEvent::Told(COORDINATOR, Told::Planned(plan)))
                .unwrap();
            for event in first {
                sender.send(event).unwrap();
            }
            if let Some(when) = self.stop_when {
                let (sender, folder) = (sender.clone(), self.store.path().to_path_buf());
                std::thread::spawn(move || {
                    for _ in 0..400 {
                        if when(&folder) {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(25));
                    }
                    drop(sender.send(RunEvent::Stop));
                });
            }
            if let Some((when, agent, ask)) = self.claim.clone() {
                let sender = sender.clone();
                let (store, folder) = (self.store.path().to_path_buf(), self.folder.clone());
                std::thread::spawn(move || {
                    for _ in 0..400 {
                        if when(&store, &folder) {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(25));
                    }
                    let (reply, answer) = channel();
                    drop(sender.send(RunEvent::Claim { agent, ask, reply }));
                    let answered = answer.recv_timeout(Duration::from_secs(10));
                    drop(fs::write(store.join(OPENED), open_records(&store)));
                    drop(fs::write(store.join(CLAIMED), format!("{answered:?}")));
                });
            }
            let prompt = Prompt::new("1".into(), String::new(), "a market".into(), 1);
            drive(prompt, context, &events, &sender, &|_| {})
        }

        // Whether the project is as it began.
        fn untouched(&self) -> bool {
            fs::read_to_string(self.folder.join("app.jsonl")).unwrap() == APP
                && !self.folder.join("areas").exists()
        }
    }

    #[cfg(unix)]
    fn paths(files: &[FileChange]) -> Vec<String> {
        files.iter().map(|file| file.path.clone()).collect()
    }

    #[cfg(unix)]
    fn states(view: &RunView) -> Vec<State> {
        view.tasks.iter().map(|t| t.state).collect()
    }

    #[cfg(unix)]
    #[test]
    fn a_prompt_in_a_new_project_starts_its_application_and_undoes_it() {
        let fixture = Fixture {
            workers: 2,
            ..Fixture::new(r#"["PointLight",{"$id":"AREA.lamp"}]"#)
        };
        let app = fixture.folder.join("app.jsonl");
        fs::remove_file(&app).unwrap();
        let view = fixture.run(&["market", "lamps"]);
        assert_eq!(view.state, State::Done, "{:?}", view.error);
        let text = fs::read_to_string(&app).unwrap();
        assert!(text.starts_with("[\"AppConfig\""), "{text}");
        for area in ["market", "lamps"] {
            assert!(text.contains(&area::index_of(area)), "{text}");
        }
        let added = view.files.iter().find(|f| f.path == "app.jsonl").unwrap();
        assert_eq!(added.change, crate::api::agent::run::Change::Added);
        Journal::at(fixture.store.join("journal"))
            .undo("1", &fixture.folder)
            .unwrap();
        assert!(!app.exists() && !fixture.folder.join("areas").exists());
    }

    #[cfg(unix)]
    #[test]
    fn a_new_area_joins_the_application_the_prompt_is_about_and_leaves_it_when_it_fails() {
        const BENCH: &str = "[\"AppConfig\",{\"name\":\"bench\"}]\n";
        let about = |line: &str| {
            let fixture = Fixture {
                app: Some("bench.jsonl".into()),
                ..Fixture::new(line)
            };
            fixture.project.write("assets/bench.jsonl", BENCH);
            fixture
        };
        let fixture = about(r#"["PointLight",{"$id":"AREA.lamp"}]"#);
        let view = fixture.run(&["market"]);
        assert_eq!(view.state, State::Done, "{:?}", view.error);
        assert_eq!(
            paths(&view.files),
            ["areas/market/market.jsonl", "bench.jsonl"]
        );
        // The application's own file is not one an agent made.
        let made = |fixture: &Fixture| Generated::of(fixture.project.path()).files().unwrap();
        let listed: Vec<_> = made(&fixture)
            .into_iter()
            .map(|(path, made)| (path, made.app))
            .collect();
        let market = "areas/market/market.jsonl".to_string();
        assert_eq!(listed, [(market, Some("bench.jsonl".to_string()))]);
        let bench = fs::read_to_string(fixture.folder.join("bench.jsonl")).unwrap();
        assert_eq!(
            bench,
            format!("{BENCH}[\"Include\",{{\"path\":\"areas/market/market.jsonl\"}}]\n")
        );
        assert_eq!(
            fs::read_to_string(fixture.folder.join("app.jsonl")).unwrap(),
            APP
        );
        let fixture = about(r#"["NotARealAssetType",{}]"#);
        let view = fixture.run(&["market"]);
        assert_eq!(states(&view), [State::Failed]);
        assert!(fixture.untouched());
        assert!(made(&fixture).is_empty());
        assert_eq!(
            fs::read_to_string(fixture.folder.join("bench.jsonl")).unwrap(),
            BENCH
        );
    }

    #[cfg(unix)]
    #[test]
    fn an_application_started_for_a_prompt_goes_when_the_prompt_keeps_nothing() {
        let started = |line: &str| {
            let mut fixture = Fixture::new(line);
            fixture.app = Some("app-2.jsonl".into());
            let app = "[\"AppConfig\",{\"name\":\"bench\"}]\n";
            fixture.started = Some(app.to_string());
            fixture.project.write("assets/app-2.jsonl", app);
            fixture
        };
        let fixture = started(r#"["NotARealAssetType",{}]"#);
        let view = fixture.run(&["market"]);
        assert_eq!(view.state, State::Failed);
        assert!(!view.undoable);
        assert!(!fixture.folder.join("app-2.jsonl").exists());
        assert!(fixture.folder.join("app.jsonl").exists());
        let fixture = started(r#"["PointLight",{"$id":"AREA.lamp"}]"#);
        let view = fixture.run(&["market"]);
        assert_eq!(view.state, State::Done, "{:?}", view.error);
        assert!(view.undoable && fixture.folder.join("app-2.jsonl").exists());
    }

    #[cfg(unix)]
    #[test]
    fn a_coordinator_that_plans_nothing_fails_the_prompt_with_what_it_said() {
        let fixture = Fixture::new(r#"["NotARealAssetType",{}]"#);
        let program = fixture.store.join("work/agent.sh");
        let said = r#"{"type":"assistant","message":{"content":[{"type":"text","text":"Pick a style first."}]}}"#;
        let script = fs::read_to_string(&program).unwrap().replacen(
            "while read message; do",
            &format!("while read message; do\n    echo '{said}'"),
            1,
        );
        fs::write(&program, script).unwrap();
        let view = fixture.run(&["market"]);
        assert_eq!(view.state, State::Failed);
        assert_eq!(view.error.as_deref(), Some("Pick a style first."));
    }

    #[cfg(unix)]
    #[test]
    fn a_prompt_runs_its_planned_tasks_in_turn_and_undoes_as_one() {
        let fixture = Fixture::new(r#"["PointLight",{"$id":"AREA.lamp"}]"#);
        let view = fixture.run(&["market", "lamps"]);
        assert_eq!(view.state, State::Done, "{:?}", view.error);
        let tasks: Vec<(String, State)> =
            view.tasks.iter().map(|t| (t.id.clone(), t.state)).collect();
        assert_eq!(
            tasks,
            [
                ("1.1".to_string(), State::Done),
                ("1.2".to_string(), State::Done)
            ]
        );
        assert_eq!(
            paths(&view.tasks[1].files),
            ["app.jsonl", "areas/lamps/lamps.jsonl"]
        );
        assert_eq!(
            paths(&view.files),
            [
                "app.jsonl",
                "areas/market/market.jsonl",
                "areas/lamps/lamps.jsonl"
            ]
        );
        assert!(view.undoable);
        // One coordinator, which planned and was never woken.
        assert_eq!(fixture.noted(COORDINATORS).lines().count(), 1);
        assert_eq!(fixture.noted(WOKEN).lines().count(), 1);
        Journal::at(fixture.store.join("journal"))
            .undo("1", &fixture.folder)
            .unwrap();
        assert!(fixture.untouched());
    }

    #[cfg(unix)]
    #[test]
    fn a_plan_that_asks_for_it_ends_with_a_polish_task_holding_the_others_areas() {
        let fixture = Fixture {
            polish: true,
            ..Fixture::new(r#"["PointLight",{"$id":"AREA.lamp"}]"#)
        };
        let view = fixture.run(&["market", "lamps"]);
        assert_eq!(view.state, State::Done, "{:?}", view.error);
        assert_eq!(states(&view), [State::Done; 3]);
        let polish = &view.tasks[2];
        assert_eq!(
            (polish.id.as_str(), polish.title.as_str()),
            ("1.3", "Polish")
        );
        assert!(polish.polish);
        let held: Vec<&str> = polish.claim.areas.iter().map(String::as_str).collect();
        assert_eq!(held, ["lamps", "market"]);
        // It ran once the others had ended, and wrote where they had.
        assert_eq!(
            fixture.noted(ORDER).lines().collect::<Vec<_>>()[4..],
            ["start market", "end market"]
        );
        assert_eq!(fixture.noted(COORDINATORS).lines().count(), 1);
        Journal::at(fixture.store.join("journal"))
            .undo("1", &fixture.folder)
            .unwrap();
        assert!(fixture.untouched());
    }

    #[cfg(unix)]
    #[test]
    fn a_file_changed_between_two_tasks_that_wrote_it_is_not_undone() {
        let fixture = Fixture {
            polish: true,
            ..Fixture::new(r#"["PointLight",{"$id":"AREA.lamp"}]"#)
        };
        // Each worker that starts once the market is written adds a line to
        // it, as the user saving it would, which the polish task writes over.
        let program = fixture.store.join("work/agent.sh");
        let mine = r#"["PointLight",{"$id":"market.mine"}]"#;
        let script = fs::read_to_string(&program).unwrap().replacen(
            "read brief\n",
            &format!(
                "read brief\n[ -s areas/market/market.jsonl ] && echo '{mine}' >> areas/market/market.jsonl\n"
            ),
            1,
        );
        fs::write(&program, script).unwrap();
        let view = fixture.run(&["market", "lamps"]);
        assert_eq!(view.state, State::Done, "{:?}", view.error);
        assert_eq!(states(&view), [State::Done; 3]);
        let journal = Journal::at(fixture.store.join("journal"));
        let market = "areas/market/market.jsonl".to_string();
        assert_eq!(
            journal.undo("1", &fixture.folder),
            Err(UndoError::Changed(vec![market]))
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_polish_task_that_fails_or_runs_out_of_tokens_leaves_the_prompt_done() {
        // Its cook fails, and each cook after it.
        let cooks = std::sync::atomic::AtomicU32::new(0);
        let fixture = Fixture {
            polish: true,
            cook: Arc::new(move |_, _| {
                if cooks.fetch_add(1, Ordering::Relaxed) < 2 {
                    Ok(())
                } else {
                    Err(CookFailed::Broken("the polish broke it".into()))
                }
            }),
            ..Fixture::new(r#"["PointLight",{"$id":"AREA.lamp"}]"#)
        };
        let view = fixture.run(&["market", "lamps"]);
        assert_eq!(view.state, State::Done, "{:?}", view.error);
        assert_eq!(states(&view), [State::Done, State::Done, State::Failed]);
        let why = view.tasks[2].error.as_deref().unwrap_or_default();
        assert!(why.contains("the polish broke it"), "{why}");
        assert!(
            view.summary
                .is_some_and(|summary| !summary.contains("Polish"))
        );
        // No coordinator planned around it.
        assert_eq!(fixture.noted(COORDINATORS).lines().count(), 1);

        // Too few tokens are left to start one: the prompt is done without it.
        let fixture = Fixture {
            polish: true,
            token_limit: Some(11_000),
            ..Fixture::new(r#"["PointLight",{"$id":"AREA.lamp"}]"#)
        };
        let view = fixture.run(&["market"]);
        assert_eq!(view.state, State::Done, "{:?}", view.error);
        assert_eq!(states(&view), [State::Done]);

        // The limit is reached while it runs: it alone ends.
        let fixture = Fixture {
            polish: true,
            token_limit: Some(22_500),
            ..Fixture::spending(r#"["PointLight",{"$id":"AREA.lamp"}]"#, 11_000)
        };
        let view = fixture.run(&["market"]);
        assert_eq!(view.state, State::Done, "{:?}", view.error);
        assert_eq!(states(&view), [State::Done, State::Failed]);
        assert_eq!(view.tasks[1].error.as_deref(), Some(BUDGET));
        // What the prompt says of the project is from the task a check ran on.
        assert!(view.tasks[0].checked && !view.tasks[1].checked);
    }

    #[cfg(unix)]
    #[test]
    fn each_agent_has_a_token_of_its_own_which_goes_when_it_ends() {
        let fixture = Fixture::new(r#"["PointLight",{"$id":"AREA.lamp"}]"#);
        let view = fixture.run(&["market", "lamps"]);
        assert_eq!(view.state, State::Done, "{:?}", view.error);
        let tokens: BTreeSet<String> = fixture.noted(TOKENS).lines().map(String::from).collect();
        assert_eq!(tokens.len(), 3, "{tokens:?}");
        let passes = fixture.passes.lock().unwrap();
        assert!(tokens.iter().all(|token| {
            let token = token.trim_start_matches("Bearer ");
            passes.admits(token).is_none()
        }));
    }

    #[cfg(unix)]
    #[test]
    fn the_prompt_is_kept_after_each_task_and_reads_back_cut_short() {
        let fixture = Fixture::new(r#"["PointLight",{"$id":"AREA.lamp"}]"#);
        let view = fixture.run(&["market", "lamps"]);
        assert_eq!(view.state, State::Done, "{:?}", view.error);
        // The second worker found the first task kept, and its own begun.
        let kept: Vec<RunView> = serde_json::from_str(&fixture.noted(KEPT)).unwrap();
        let kept = kept.into_iter().next().unwrap();
        assert_eq!(kept.state, State::Working);
        assert_eq!(kept.tasks[0].state, State::Done);
        assert!(kept.undoable);
        let read = kept.cut_short();
        assert_eq!(read.state, State::Failed);
        assert_eq!(states(&read), [State::Done, State::Failed]);
        assert!(read.undoable);
    }

    #[cfg(unix)]
    #[test]
    fn a_failed_task_is_put_back_before_a_coordinator_plans_again() {
        let fixture = Fixture::new(r#"["NotARealAssetType",{}]"#);
        let asked = Question {
            question: "Which style?".into(),
            choices: Vec::new(),
        };
        let view = fixture.run_after(
            &["market", "lamps"],
            vec![
                RunEvent::Told(COORDINATOR, Told::Asked(asked)),
                RunEvent::Answer {
                    to: None,
                    text: "Gothic".into(),
                },
            ],
        );
        assert_eq!(view.state, State::Failed);
        assert_eq!(
            view.error.as_deref(),
            Some("the coordinator ended its turn without a plan")
        );
        assert_eq!(states(&view), [State::Failed, State::Skipped]);
        let error = view.tasks[0].error.as_deref().unwrap();
        assert!(error.ends_with("; its changes were put back"), "{error}");
        let woken = fixture.noted(WOKEN);
        // The second coordinator is told the request, the answer the first
        // was given, what failed, and the task not run with what it writes.
        let replan = woken.lines().last().unwrap();
        for told in [
            "a market",
            "- Which style? Gothic",
            "- market: the check",
            "- lamps: build the lamps",
            "Writes: areas/lamps (new).",
        ] {
            assert!(replan.contains(told), "{told} in {replan}");
        }
        assert!(fixture.untouched());
        assert!(view.files.is_empty());
        assert!(!view.undoable);
    }

    #[cfg(unix)]
    #[test]
    fn a_failed_task_whose_changes_stay_names_them_to_the_next_coordinator() {
        let fixture = Fixture::losing(r#"["NotARealAssetType",{}]"#);
        // An area there already, whose index the task changes; a new area's
        // files go whatever is lost.
        let market = fixture.folder.join("areas/market");
        fs::create_dir_all(&market).unwrap();
        fs::write(market.join("market.jsonl"), "[]\n").unwrap();
        let view = fixture.run(&["market"]);
        assert_eq!(view.state, State::Failed);
        let error = view.tasks[0].error.as_deref().unwrap();
        assert!(error.contains("; its changes stay, as "), "{error}");
        let replan = fixture.noted(WOKEN);
        let replan = replan.lines().last().unwrap();
        for told in [
            "- market: the check still fails",
            "Its changes stay, as they could not be put back: areas/market/market.jsonl.",
        ] {
            assert!(replan.contains(told), "{told} in {replan}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn without_a_token_limit_no_spend_ends_a_prompt() {
        let fixture = Fixture {
            token_limit: None,
            ..Fixture::spending(r#"["PointLight",{"$id":"AREA.lamp"}]"#, 200_000)
        };
        let view = fixture.run(&["market", "lamps"]);
        assert_eq!(view.state, State::Done);
        assert_eq!(states(&view), [State::Done, State::Done]);
    }

    #[cfg(unix)]
    #[test]
    fn a_task_that_reaches_the_token_limit_is_put_back_and_the_prompt_fails_unplanned() {
        let fixture = Fixture::spending(r#"["PointLight",{"$id":"AREA.lamp"}]"#, 200_000);
        let view = fixture.run(&["market", "lamps"]);
        assert_eq!(view.state, State::Failed);
        assert_eq!(view.error.as_deref(), Some(BUDGET));
        assert_eq!(states(&view), [State::Failed, State::Skipped]);
        assert_eq!(fixture.noted(COORDINATORS).lines().count(), 1);
        assert!(fixture.untouched());
        assert!(!view.undoable);
    }

    #[cfg(unix)]
    #[test]
    fn a_task_whose_project_cannot_be_noted_ends_and_is_planned_again() {
        use std::os::unix::fs::PermissionsExt;
        let fixture = Fixture::new(r#"["PointLight",{"$id":"AREA.lamp"}]"#);
        fixture.project.write("assets/locked.jsonl", "");
        let locked = fixture.folder.join("locked.jsonl");
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
        let view = fixture.run(&["market"]);
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o644)).unwrap();
        assert_eq!(view.state, State::Failed);
        assert_eq!(states(&view), [State::Failed]);
        let error = view.tasks[0].error.as_deref().unwrap();
        assert!(
            error.starts_with("the project could not be noted"),
            "{error}"
        );
        assert_eq!(fixture.noted(COORDINATORS).lines().count(), 2);
        assert!(fixture.untouched());
    }

    #[cfg(unix)]
    #[test]
    fn tasks_with_nothing_between_them_run_at_once_and_one_that_waits_starts_after() {
        let fixture = Fixture::meeting(r#"["PointLight",{"$id":"AREA.lamp"}]"#);
        let view = fixture.run_waiting(&[("market", &[]), ("lamps", &[]), ("stalls", &[1])]);
        assert_eq!(view.state, State::Done, "{:?}", view.error);
        assert_eq!(states(&view), [State::Done; 3]);
        let order = fixture.noted(ORDER);
        let at = |line: &str| order.lines().position(|l| l == line).expect(line);
        // The lamps started before the market ended, and the stalls only after.
        assert!(at("start lamps") < at("end market"), "{order}");
        assert!(at("end market") < at("start stalls"), "{order}");
        // Each wrote its own, and the prompt undoes as one.
        assert_eq!(
            paths(&view.files)
                .into_iter()
                .filter(|p| p.starts_with("areas/"))
                .count(),
            3
        );
        Journal::at(fixture.store.join("journal"))
            .undo("1", &fixture.folder)
            .unwrap();
        assert!(fixture.untouched());
    }

    #[cfg(unix)]
    #[test]
    fn a_failed_task_takes_only_its_own_areas_out_of_the_applications_file() {
        let fixture =
            Fixture::failing_market(r#"["PointLight",{"$id":"AREA.lamp"}]"#, Pair::Outlast);
        let view = fixture.run(&["market", "app"]);
        // The market's cook kept failing, so it was put back, while the other
        // task edited the application's file beside it and held it until
        // then.
        assert_eq!(
            states(&view),
            [State::Failed, State::Done],
            "{:?}",
            view.tasks
        );
        let app = fs::read_to_string(fixture.folder.join("app.jsonl")).unwrap();
        assert!(!app.contains("areas/market/"), "{app}");
        assert!(
            app.contains("app.lamp"),
            "the other task's edit stays: {app}"
        );
        assert!(!fixture.folder.join("areas/market").exists());
        // Its record keeps each cook that failed: the first and its retries.
        let kept = &view.tasks[0].failed_checks;
        assert_eq!(kept.len(), 3, "{kept:?}");
        assert!(kept[0].starts_with("The cook failed: "), "{kept:?}");
        // What the market's task changed as it ended was noted beside the
        // one still running, for a server that stops before that one ends.
        let beside = fixture.noted(BESIDE);
        for path in ["app.jsonl", "areas/market/market.jsonl"] {
            assert!(beside.contains(&format!("{path:?}")), "{beside}");
        }
        // Taking its lines out is the prompt's too, which still undoes.
        Journal::at(fixture.store.join("journal"))
            .undo("1", &fixture.folder)
            .unwrap();
        assert!(fixture.untouched());
    }

    #[cfg(unix)]
    #[test]
    fn a_failed_tasks_area_leaves_an_applications_file_changed_while_it_ran() {
        let fixture = Fixture::new(r#"["NotARealAssetType",{}]"#);
        // The worker adds a line to the application's file as it starts, as
        // the user saving it would.
        let program = fixture.store.join("work/agent.sh");
        let mine = r#"["PointLight",{"$id":"mine"}]"#;
        let script = fs::read_to_string(&program).unwrap().replacen(
            "read brief\n",
            &format!("read brief\necho '{mine}' >> app.jsonl\n"),
            1,
        );
        fs::write(&program, script).unwrap();
        let view = fixture.run(&["market"]);
        assert_eq!(states(&view), [State::Failed]);
        let error = view.tasks[0].error.as_deref().unwrap();
        assert!(error.ends_with("; its changes were put back"), "{error}");
        assert_eq!(
            fs::read_to_string(fixture.folder.join("app.jsonl")).unwrap(),
            format!("{APP}{mine}\n")
        );
        assert!(!fixture.folder.join("areas/market").exists());
    }

    #[cfg(unix)]
    #[test]
    fn an_area_being_taken_away_cannot_be_claimed() {
        let fixture = Fixture {
            // While the market's area waits to go, the other task claims it.
            claim: Some((
                |store, folder| {
                    fs::read_to_string(store.join(ORDER)).is_ok_and(|o| o.contains("end market"))
                        && fs::metadata(folder.join("areas/market/market.jsonl"))
                            .is_ok_and(|m| m.len() == 0)
                },
                3,
                Ask {
                    areas: vec!["market".to_string()],
                    ..Ask::default()
                },
            )),
            ..Fixture::failing_market(r#"["PointLight",{"$id":"AREA.lamp"}]"#, Pair::Claimed)
        };
        let view = fixture.run(&["market", "app"]);
        assert_eq!(
            states(&view),
            [State::Failed, State::Done],
            "{:?}",
            view.tasks
        );
        let claimed = fixture.noted(CLAIMED);
        assert!(claimed.contains("being taken away"), "{claimed}");
        assert!(!fixture.folder.join("areas/market").exists());
        Journal::at(fixture.store.join("journal"))
            .undo("1", &fixture.folder)
            .unwrap();
        assert!(fixture.untouched());
    }

    #[cfg(unix)]
    #[test]
    fn a_task_that_claims_the_applications_file_after_a_failed_area_went_undoes_without_it() {
        let fixture = Fixture {
            // Once the market's area is gone, the stalls' task, which began
            // while it was there, claims the application's file and edits it.
            claim: Some((
                |store, folder| {
                    fs::read_to_string(store.join(ORDER)).is_ok_and(|o| o.contains("end market"))
                        && !folder.join("areas/market").exists()
                },
                3,
                Ask {
                    files: vec!["app.jsonl".to_string()],
                    ..Ask::default()
                },
            )),
            ..Fixture::failing_market(r#"["PointLight",{"$id":"AREA.lamp"}]"#, Pair::Claimed)
        };
        // The stalls are there already, so that task leaves the
        // application's file alone until it claims it.
        let joined = format!("{APP}[\"Include\",{{\"path\":\"areas/stalls/stalls.jsonl\"}}]\n");
        fixture.project.write("assets/app.jsonl", &joined);
        fixture
            .project
            .write("assets/areas/stalls/stalls.jsonl", "");
        let view = fixture.run(&["market", "stalls"]);
        assert_eq!(
            states(&view),
            [State::Failed, State::Done],
            "{:?}",
            view.tasks
        );
        let claimed = fixture.noted(CLAIMED);
        assert!(claimed.starts_with("Ok(Ok("), "{claimed}");
        let app = fs::read_to_string(fixture.folder.join("app.jsonl")).unwrap();
        assert!(
            app.contains("app.lamp") && !app.contains("areas/market/"),
            "{app}"
        );
        // The undo puts the file back as the prompt found it, without the
        // market's line that the stalls' task began with.
        Journal::at(fixture.store.join("journal"))
            .undo("1", &fixture.folder)
            .unwrap();
        let app = fs::read_to_string(fixture.folder.join("app.jsonl")).unwrap();
        assert_eq!(app, joined);
        assert!(!fixture.folder.join("areas/market").exists());
    }

    #[cfg(unix)]
    #[test]
    fn a_prompt_whose_first_new_area_failed_undoes_with_the_other_kept() {
        let fixture = Fixture::failing_market(r#"["PointLight",{"$id":"AREA.lamp"}]"#, Pair::Apart);
        let view = fixture.run(&["market", "lamps"]);
        assert_eq!(
            states(&view),
            [State::Failed, State::Done],
            "{:?}",
            view.tasks
        );
        let app = fs::read_to_string(fixture.folder.join("app.jsonl")).unwrap();
        assert!(!app.contains("areas/market/"), "{app}");
        assert!(app.contains("areas/lamps/"), "{app}");
        // The undo takes the lamps away too, and joins no area that is gone.
        Journal::at(fixture.store.join("journal"))
            .undo("1", &fixture.folder)
            .unwrap();
        assert!(fixture.untouched());
    }

    #[cfg(unix)]
    #[test]
    fn a_claim_partway_through_a_task_is_kept_with_its_open_record() {
        let fixture = Fixture {
            // The market's task asks for a second area once it has started,
            // and is stopped once that was answered.
            claim: Some((
                |store, _| {
                    fs::read_to_string(store.join(ORDER)).is_ok_and(|o| o.contains("start market"))
                },
                2,
                Ask {
                    new_areas: vec!["yard".to_string()],
                    ..Ask::default()
                },
            )),
            stop_when: Some(|store| store.join(CLAIMED).exists()),
            ..Fixture::with(
                r#"["PointLight",{"$id":"AREA.lamp"}]"#,
                1_000,
                false,
                Pair::Hold,
            )
        };
        let view = fixture.run(&["market"]);
        assert_eq!(view.state, State::Stopped);
        let claimed = fixture.noted(CLAIMED);
        assert!(claimed.starts_with("Ok(Ok("), "{claimed}");
        // Before the grant made the area, the record said it would be made.
        let opening: Open = serde_json::from_str(&fixture.noted(OPENING)).unwrap();
        assert_eq!(opening.made, ["market", "yard"]);
        assert!(!opening.wrote.iter().any(|path| path.contains("yard")));
        // After it, what the grant wrote for it as well.
        let opened: Open = serde_json::from_str(&fixture.noted(OPENED)).unwrap();
        assert_eq!(opened.made, ["market", "yard"]);
        let yard = area::index_of("yard");
        assert!(opened.wrote.contains(&yard), "{:?}", opened.wrote);
        Journal::at(fixture.store.join("journal"))
            .undo("1", &fixture.folder)
            .unwrap();
        assert!(fixture.untouched());
    }

    #[cfg(unix)]
    #[test]
    fn a_claim_that_is_refused_leaves_the_open_record_as_it_was() {
        let fixture = Fixture {
            // The market's task asks for its own area as a new one, which is
            // there already.
            claim: Some((
                |store, _| {
                    fs::read_to_string(store.join(ORDER)).is_ok_and(|o| o.contains("start market"))
                },
                2,
                Ask {
                    new_areas: vec!["market".to_string()],
                    ..Ask::default()
                },
            )),
            stop_when: Some(|store| store.join(CLAIMED).exists()),
            ..Fixture::with(
                r#"["PointLight",{"$id":"AREA.lamp"}]"#,
                1_000,
                false,
                Pair::Hold,
            )
        };
        fixture.run(&["market"]);
        let claimed = fixture.noted(CLAIMED);
        assert!(claimed.starts_with("Ok(Err("), "{claimed}");
        let opened: Open = serde_json::from_str(&fixture.noted(OPENED)).unwrap();
        assert_eq!(opened.made, ["market"]);
    }

    #[cfg(unix)]
    #[test]
    fn a_stop_with_two_tasks_running_ends_both_and_leaves_no_agent() {
        let fixture = Fixture {
            // Once both have started; neither ends before it is stopped.
            stop_when: Some(|store| {
                let order = fs::read_to_string(store.join(ORDER)).unwrap_or_default();
                order.contains("start market") && order.contains("start lamps")
            }),
            workers: 2,
            ..Fixture::with(
                r#"["PointLight",{"$id":"AREA.lamp"}]"#,
                1_000,
                false,
                Pair::Hold,
            )
        };
        let view = fixture.run(&["market", "lamps"]);
        assert_eq!(view.state, State::Stopped);
        assert_eq!(states(&view), [State::Stopped; 2], "{:?}", view.tasks);
        // Neither got as far as its end, and no agent keeps a token.
        assert!(!fixture.noted(ORDER).contains("end "));
        assert_eq!(fixture.passes.lock().unwrap().len(), 0);
        // What both wrote is the prompt's, and undoes as one.
        Journal::at(fixture.store.join("journal"))
            .undo("1", &fixture.folder)
            .unwrap();
        assert!(fixture.untouched());
    }

    #[cfg(unix)]
    #[test]
    fn a_codex_task_runs_end_to_end_over_its_app_server() {
        let fixture = Fixture::codex();
        let view = fixture.run(&["market"]);
        assert_eq!(view.state, State::Done, "{:?}", view.tasks);
        assert_eq!(view.tasks[0].summary.as_deref(), Some("Built it."));
        // Its tokens are counted.
        assert!(view.tasks[0].spend.tokens > 0, "{:?}", view.tasks[0].spend);
        // Each agent's thread reached the server with its own token, in the
        // thread's settings, with the user's own servers turned off.
        let threads = fixture.noted(THREADS);
        assert_eq!(threads.lines().count(), 2, "{threads}");
        for thread in threads.lines() {
            let start: serde_json::Value = serde_json::from_str(thread).unwrap();
            let servers = &start["params"]["config"]["mcp_servers"];
            let bearer = servers["concinnity"]["http_headers"]["Authorization"]
                .as_str()
                .unwrap();
            assert!(bearer.starts_with("Bearer "), "{bearer}");
            assert_eq!(servers["mine"]["enabled"], false);
        }
        assert_eq!(fixture.passes.lock().unwrap().len(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn problems_already_in_two_running_tasks_areas_make_neither_wait() {
        let fixture = Fixture::meeting(r#"["PointLight",{"$id":"AREA.lamp"}]"#);
        let mut app = fs::read_to_string(fixture.folder.join("app.jsonl")).unwrap();
        for area in ["market", "lamps"] {
            let dir = fixture.folder.join(format!("areas/{area}"));
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join(format!("{area}.jsonl")), "").unwrap();
            app = format!("{app}[\"Include\",{{\"path\":\"areas/{area}/old.jsonl\"}}]\n");
            fs::write(dir.join("old.jsonl"), "[\"NoSuchType\",{}]\n").unwrap();
        }
        fs::write(fixture.folder.join("app.jsonl"), app).unwrap();
        let view = fixture.run(&["market", "lamps"]);
        // Each check finds the other's old problem; neither waits on it, and
        // neither is cooked while it is there.
        assert_eq!(states(&view), [State::Done; 2], "{:?}", view.tasks);
        assert_eq!(view.state, State::Done);
        assert!(
            view.tasks.iter().all(|t| t.elsewhere_count > 0),
            "{:?}",
            view.tasks
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_task_that_leaves_its_new_area_empty_is_not_done() {
        let fixture = Fixture::new("");
        let view = fixture.run(&["market"]);
        assert_eq!(view.state, State::Failed);
        let error = view.tasks[0].error.as_deref().unwrap();
        assert!(
            error.contains("still empty: areas/market/market.jsonl"),
            "{error}"
        );
        assert!(fixture.untouched());
    }

    #[cfg(unix)]
    #[test]
    fn a_check_waiting_on_a_task_that_ended_meanwhile_is_checked_again() {
        let fixture = Fixture::vanishing(r#"["PointLight",{"$id":"AREA.lamp"}]"#);
        let view = fixture.run(&["market", "lamps"]);
        // The market's cook failed on the lamps' id while the lamps' worker
        // exited; it was checked again rather than left waiting, and passed.
        assert_eq!(states(&view), [State::Done, State::Failed]);
        assert_eq!(view.state, State::Failed);
        assert_eq!(fixture.noted(COORDINATORS).lines().count(), 2);
    }

    #[test]
    fn a_runs_files_go_when_it_ends_and_a_left_one_goes_before_it_starts() {
        let store = TempTree::new();
        store.write("run/mcp.json", "stale");
        let dir = store.join("run");
        let files = RunFiles::at(&dir);
        assert!(!dir.exists());
        store.write("run/mcp.json", "{}");
        drop(files);
        assert!(!dir.exists());
    }
}
