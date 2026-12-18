//! One prompt on a thread of its own: start the coordinator with the prompt,
//! run the tasks it plans one at a time, each with a worker of its own whose
//! writes are answered from its task's claim, check and cook each task's
//! work, put back a task that failed and start a coordinator to plan again,
//! and keep what it changed after each task and once it has ended.
//!
//! Each agent is a program of its own, started with what is left of the
//! budget as its cap and a token of its own, which goes when it ends: the
//! coordinator ends once its plan is in, so a later one is capped by what the
//! workers left, and what an agent that ended still sends reaches no one.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use serde_json::Value;

use super::adapter::{Activity, Adapter, Brief};
use super::brief;
use super::check::{CookFailed, Problem, Verdict, check, verify};
use super::claim::{Ask, Claim, Granted, permitted};
use super::history::History;
use super::journal::{Journal, Snapshot, UndoError, folders};
use super::plan::{self, Plan, Task};
use super::process::{Agent, Output};
use super::prompt::{Prompt, RunView};
use super::run::{AfterCheck, State, TurnEnd};
use super::scope::Scope;
use super::tools::{Role, Told};
use crate::api::feed::now;
use crate::api::router::token::Token;

// How often a prompt looks at the clock while nothing happens.
const TICK: Duration = Duration::from_millis(250);

// How long an agent whose input closed has to end before it is killed.
const GRACE: Duration = Duration::from_secs(5);

// The least budget left that a new agent is started with.
const LEAST_USD: f64 = 0.05;

// Why a prompt that spent its budget ended.
const BUDGET: &str = "the prompt reached its budget";

/// What a prompt is told.
pub(super) enum RunEvent {
    /// What one of its agents wrote: its role, and its number among the
    /// agents the prompt started.
    Output(Role, u32, Output),
    /// What one of its agents said through the server's tools.
    Told(Role, Told),
    /// The running task's worker asks to hold more: the answer goes back on
    /// `reply`, all its task holds, or why nothing was granted.
    Claim {
        ask: Ask,
        reply: Sender<Result<Claim, String>>,
    },
    /// The worker's own check asks whose each problem is: the answer goes back
    /// on `reply`.
    Routing { reply: Sender<Routing> },
    /// The user's answer to the question waiting.
    Answer(String),
    /// The user stopped it.
    Stop,
}

/// What one prompt needs beside its events.
pub(super) struct Context {
    pub(super) program: PathBuf,
    /// The adapter for one agent working in a folder.
    pub(super) adapter: fn(&Path) -> Box<dyn Adapter>,
    pub(super) folder: PathBuf,
    /// What its workers may write.
    pub(super) scope: Scope,
    /// Where its agents reach their tools, and the token each live one
    /// presents.
    pub(super) tools_url: String,
    pub(super) passes: Arc<Mutex<Passes>>,
    /// What all its agents may spend together.
    pub(super) budget_usd: f64,
    pub(super) model: Option<String>,
    /// The coordinator's instructions, written as each one starts so they
    /// show the project as it is then, and a worker's.
    pub(super) coordinator_system: Box<dyn Fn() -> String + Send>,
    pub(super) worker_system: String,
    pub(super) journal: Journal,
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

/// The token each live agent of the prompt presents for its tools: one made
/// for each agent as it starts, and gone once it ends.
#[derive(Default)]
pub(in crate::api) struct Passes {
    coordinator: Option<Token>,
    worker: Option<Token>,
}

impl Passes {
    /// Whose `token` is: the live coordinator's or the live worker's.
    pub(in crate::api) fn admits(&self, token: &str) -> Option<Role> {
        if self.coordinator.as_ref().is_some_and(|t| t.matches(token)) {
            Some(Role::Coordinator)
        } else if self.worker.as_ref().is_some_and(|t| t.matches(token)) {
            Some(Role::Worker)
        } else {
            None
        }
    }

    fn of(&mut self, role: Role) -> &mut Option<Token> {
        match role {
            Role::Coordinator => &mut self.coordinator,
            Role::Worker => &mut self.worker,
        }
    }
}

/// Cooks the project at a folder until the flag is set: nothing, or why it
/// failed.
pub(super) type Cook = Box<dyn Fn(&Path, &AtomicBool) -> Result<(), CookFailed> + Send>;

/// Grants task `task` what it asks to hold, making any new areas: all it now
/// holds and the files written for it, or why nothing was granted.
pub(super) type Grant = Box<dyn Fn(&str, &Ask) -> Result<Granted, String> + Send>;

/// What a task's problems are told apart by: the files it wrote, and the
/// problems there before it began.
pub(in crate::api) struct Routing {
    pub(super) wrote: BTreeSet<String>,
    pub(super) before: Vec<Problem>,
}

// The project before a task: its files and folders, and the problems its
// check found.
struct Before {
    files: Snapshot,
    folders: BTreeSet<String>,
    problems: Vec<Problem>,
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
        context,
        sender: sender.clone(),
        publish,
        coordinator: None,
        worker: None,
        started: 0,
    };
    publish(&drive.last);
    let text = drive.prompt.text().to_string();
    drive.start_coordinator(&text);
    drive.show();
    loop {
        if drive.prompt.is_over() && drive.coordinator.is_none() && drive.worker_live().is_none() {
            break;
        }
        match events.recv_timeout(TICK) {
            Ok(event) => drive.take(event),
            Err(RecvTimeoutError::Timeout) => drive.expire(),
            Err(RecvTimeoutError::Disconnected) => break,
        }
        drive.show();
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
}

// The running task's worker: its program while it runs, and the project
// before it began.
struct Worker {
    live: Option<Live>,
    before: Before,
}

struct Drive<'a> {
    prompt: Prompt,
    context: Context,
    sender: Sender<RunEvent>,
    publish: &'a dyn Fn(&RunView),
    // The view last published.
    last: RunView,
    coordinator: Option<Live>,
    worker: Option<Worker>,
    // How many agents it has started.
    started: u32,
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

    fn worker_live(&self) -> Option<&Live> {
        self.worker.as_ref()?.live.as_ref()
    }

    // The live agent of `role`, if it is agent `number`.
    fn live(&mut self, role: Role, number: u32) -> Option<&mut Live> {
        match role {
            Role::Coordinator => self.coordinator.as_mut(),
            Role::Worker => self.worker.as_mut().and_then(|w| w.live.as_mut()),
        }
        .filter(|live| live.number == number)
    }

    // Agent `role` has ended or is ending: its token reaches nothing now.
    fn retire(&self, role: Role) {
        let mut passes = self
            .context
            .passes
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *passes.of(role) = None;
    }

    fn take(&mut self, event: RunEvent) {
        match event {
            // What an agent that has gone still wrote reaches no one.
            RunEvent::Output(role, number, _) if self.live(role, number).is_none() => {}
            RunEvent::Output(role, _, Output::Line(line)) => self.read(role, &line),
            RunEvent::Output(role, _, Output::Exited { exit, stderr }) => {
                let last = stderr
                    .last()
                    .map_or_else(String::new, |line| format!(": {line}"));
                let why = format!("{}{last}", exit.reason());
                match role {
                    Role::Coordinator => self.coordinator_exited(&why),
                    Role::Worker => self.worker_exited(&why),
                }
            }
            RunEvent::Told(Role::Coordinator, Told::Planned(plan)) => self.prompt.planned(plan),
            RunEvent::Told(Role::Coordinator, Told::Asked(question)) => {
                self.prompt.coordinator.ask(question);
            }
            RunEvent::Told(Role::Worker, Told::Asked(question)) => {
                if let Some(run) = self.prompt.worker() {
                    run.ask(question);
                }
            }
            RunEvent::Told(Role::Worker, Told::Done { summary, decisions }) => {
                if let Some(run) = self.prompt.worker() {
                    run.done(summary, decisions);
                }
            }
            // A role is offered only its own tools.
            RunEvent::Told(..) => {}
            // The claim is granted here, between the prompt's other events, so
            // a stop never leaves an area made that the task did not note.
            RunEvent::Claim { ask, reply } => drop(reply.send(self.widen(&ask))),
            RunEvent::Routing { reply } => {
                let routing = self.worker.as_ref().map(|worker| Routing {
                    wrote: self
                        .prompt
                        .worker()
                        .map_or_default(|run| run.wrote().clone()),
                    before: worker.before.problems.clone(),
                });
                if let Some(routing) = routing {
                    drop(reply.send(routing));
                }
            }
            RunEvent::Answer(text) => self.answer(&text),
            // Closing their input would let the agents finish their turns,
            // edits and all, so a stop ends them at once.
            RunEvent::Stop => {
                self.context.stopping.store(true, Ordering::Relaxed);
                self.prompt.stop();
                self.kill();
            }
        }
    }

    // One line `role`'s agent wrote.
    fn read(&mut self, role: Role, line: &str) {
        let live = match role {
            Role::Coordinator => self.coordinator.as_mut(),
            Role::Worker => self.worker.as_mut().and_then(|w| w.live.as_mut()),
        };
        let Some(live) = live else {
            return;
        };
        for activity in live.adapter.read(line) {
            let spend = matches!(activity, Activity::Spend { .. });
            match (role, activity) {
                (
                    _,
                    Activity::Permit {
                        request,
                        tool,
                        input,
                    },
                ) => {
                    self.permit(role, &request, &tool, &input);
                }
                (Role::Coordinator, activity) => {
                    if let Some(turn) = self.prompt.coordinator.fold(activity) {
                        self.coordinator_turn(turn);
                    }
                }
                (Role::Worker, activity) => {
                    let turn = self.prompt.worker().and_then(|run| run.fold(activity));
                    if let Some(turn) = turn {
                        self.worker_turn(turn);
                    }
                }
            }
            if spend {
                self.budget();
            }
        }
    }

    // Answer `role`'s agent's `request` to run `tool` with `input`: a write
    // the task's claim holds is allowed, and is the task's from then on;
    // anything else is refused with why. The coordinator writes nothing.
    fn permit(&mut self, role: Role, request: &str, tool: &str, input: &Value) {
        let (folder, scope) = (&self.context.folder, &self.context.scope);
        let answer = match role {
            Role::Coordinator => {
                let why = permitted(tool, input, folder, &Claim::default(), scope).map_or_else(
                    |why| why,
                    |_| "the coordinator writes nothing; plan the work instead".to_string(),
                );
                self.prompt
                    .coordinator
                    .fold(Activity::Step(format!("Refused: {why}")));
                Some(why)
            }
            Role::Worker => match self.prompt.worker() {
                None => Some("no task is running".to_string()),
                Some(run) => match permitted(tool, input, folder, run.claim(), scope) {
                    Ok(path) => {
                        run.fold(Activity::Wrote(path));
                        None
                    }
                    Err(why) => {
                        run.fold(Activity::Step(format!("Refused: {why}")));
                        Some(why)
                    }
                },
            },
        };
        let live = match role {
            Role::Coordinator => self.coordinator.as_mut(),
            Role::Worker => self.worker.as_mut().and_then(|w| w.live.as_mut()),
        };
        if let Some(live) = live {
            let line = live.adapter.permit(request, input, answer.as_deref());
            if let Err(e) = live.agent.send(&line) {
                live.close();
                self.lost(role, &format!("the agent did not take an answer: {e}"));
            }
        }
    }

    // `role`'s agent could not be told something, for `why`.
    fn lost(&mut self, role: Role, why: &str) {
        match role {
            Role::Coordinator => {
                self.prompt.coordinator.exited(why.to_string());
                self.prompt.fail(format!("the coordinator stopped: {why}"));
            }
            Role::Worker => {
                if let Some(run) = self.prompt.worker() {
                    run.exited(why.to_string());
                }
            }
        }
    }

    // The worker asks to hold more: granted unless a later task of the prompt
    // writes part of it, or another live task holds it.
    fn widen(&mut self, ask: &Ask) -> Result<Claim, String> {
        if let Some(title) = plan::owner(self.prompt.later(), ask) {
            return Err(format!(
                "the task '{title}' comes after you and writes that; leave it to that task, \
                 and say in your summary what it needs"
            ));
        }
        let grant = &self.context.grant;
        let run = self.prompt.worker().ok_or("no task is running")?;
        if run.state().is_over() {
            return Err("the task has ended".to_string());
        }
        let Granted { claim, wrote } = grant(&run.view().id, ask)?;
        run.claimed(claim.clone(), wrote);
        run.note_preview(&self.context.folder);
        Ok(claim)
    }

    // The user answered the question waiting, the coordinator's or the
    // worker's, which the prompt keeps for any coordinator that plans again.
    fn answer(&mut self, text: &str) {
        if self.prompt.coordinator.state() == State::Asking {
            let question = self.prompt.coordinator.view().asked.clone();
            if let Some(live) = self.coordinator.as_mut() {
                match live.agent.send(&live.adapter.message(text)) {
                    Ok(()) => {
                        self.prompt.coordinator.answered();
                        if let Some(asked) = question {
                            self.prompt.heard(asked.question, text.to_string());
                        }
                    }
                    Err(e) => self.lost(
                        Role::Coordinator,
                        &format!("the agent did not take the answer: {e}"),
                    ),
                }
            }
            return;
        }
        let asked = self
            .prompt
            .worker()
            .filter(|run| run.state() == State::Asking)
            .and_then(|run| run.view().asked.clone());
        let live = self.worker.as_mut().and_then(|w| w.live.as_mut());
        if let (Some(asked), Some(live)) = (asked, live) {
            let sent = live.agent.send(&live.adapter.message(text));
            match sent {
                Ok(()) => {
                    if let Some(run) = self.prompt.worker() {
                        run.answered();
                    }
                    self.prompt.heard(asked.question, text.to_string());
                }
                Err(e) => self.lost(
                    Role::Worker,
                    &format!("the agent did not take the answer: {e}"),
                ),
            }
        }
    }

    // End the prompt for having spent its budget.
    fn budget(&mut self) {
        if !self.prompt.is_over() && self.prompt.spent() >= self.context.budget_usd {
            self.context.stopping.store(true, Ordering::Relaxed);
            self.prompt.fail(BUDGET.to_string());
            self.kill();
        }
    }

    fn kill(&self) {
        if let Some(live) = &self.coordinator {
            live.agent.kill();
        }
        if let Some(live) = self.worker_live() {
            live.agent.kill();
        }
    }

    fn expire(&self) {
        if let Some(live) = &self.coordinator {
            live.expire();
        }
        if let Some(live) = self.worker_live() {
            live.expire();
        }
    }

    fn close_coordinator(&mut self) {
        if let Some(live) = self.coordinator.as_mut() {
            live.close();
        }
        self.retire(Role::Coordinator);
    }

    // What the budget leaves for a new agent.
    fn left(&self) -> f64 {
        self.context.budget_usd - self.prompt.spent()
    }

    // Start `role`'s agent with `system`, and send it `message`. It is capped
    // at what the budget leaves, and refused when that is too little to start
    // an agent with.
    fn launch(&mut self, role: Role, system: String, message: &str) -> Result<Live, String> {
        let left = self.left();
        if left < LEAST_USD {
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
            budget_usd: left,
            model: self.context.model.clone(),
        };
        let context = &self.context;
        // A folder each, so one ending never takes the next one's files.
        let files = RunFiles::at(&context.files.join(format!("{}-{number}", role.name())));
        let adapter = (context.adapter)(&context.folder);
        let args = adapter
            .args(&brief, &files.0)
            .map_err(|e| format!("the agent's files could not be written: {e}"))?;
        *context
            .passes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .of(role) = Some(token);
        let agent = Agent::launch(
            &context.program,
            &args,
            &context.folder,
            self.sender.clone(),
            move |output| RunEvent::Output(role, number, output),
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
                self.retire(role);
                return Err(format!("the agent did not start: {e}"));
            }
        };
        if let Err(e) = live.agent.send(&live.adapter.message(message)) {
            live.close();
            self.retire(role);
            return Err(format!("the agent did not take its brief: {e}"));
        }
        Ok(live)
    }

    // Start a coordinator and send it `message`: the prompt, or why a task
    // failed. An earlier one has ended, or is ending, and is killed.
    fn start_coordinator(&mut self, message: &str) {
        let system = (self.context.coordinator_system)();
        match self.launch(Role::Coordinator, system, message) {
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
                self.close_coordinator();
            }
            TurnEnd::Check => {
                if let Some(plan) = self.prompt.take_plan() {
                    self.follow(plan);
                } else {
                    self.prompt
                        .fail("the coordinator ended its turn without a plan".to_string());
                    self.close_coordinator();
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
            self.close_coordinator();
            return;
        }
        self.prompt.take_tasks(plan.tasks);
        // Its work is done until a task fails, when a new one, capped by what
        // the workers left, plans again.
        self.close_coordinator();
        self.next_task();
    }

    // Start the next task, or end the prompt when none is left.
    fn next_task(&mut self) {
        if self.prompt.is_over() {
            self.close_coordinator();
            return;
        }
        if self.prompt.later().next().is_none() {
            self.prompt.finished();
            self.close_coordinator();
            return;
        }
        if self.left() < LEAST_USD {
            self.prompt.fail(BUDGET.to_string());
            self.close_coordinator();
            return;
        }
        let Some((id, task)) = self.prompt.next_task() else {
            return;
        };
        // A task whose worker never started ends here, as a failed one does:
        // what was made for it is put back, and a new plan is asked for.
        if let Err(why) = self.start_worker(&id, &task) {
            if let Some(run) = self.prompt.worker() {
                run.exited(why);
            }
            if self.worker.as_ref().is_none_or(|w| w.live.is_none()) {
                self.task_over();
            }
        }
    }

    // Note the project, grant the task its claim, and start its worker.
    fn start_worker(&mut self, id: &str, task: &Task) -> Result<(), String> {
        let folder = self.context.folder.clone();
        let files = self
            .context
            .journal
            .snapshot(&folder, &self.context.scope)
            .and_then(|files| Ok((files, folders(&folder)?)))
            .map_err(|e| format!("the project could not be noted: {e}"))?;
        self.worker = Some(Worker {
            live: None,
            before: Before {
                files: files.0,
                folders: files.1,
                problems: check(&folder).problems,
            },
        });
        let Granted { claim, wrote } = (self.context.grant)(id, &task.ask())
            .map_err(|why| format!("its claim was refused: {why}"))?;
        if let Some(run) = self.prompt.worker() {
            run.claimed(claim.clone(), wrote);
            run.note_preview(&folder);
        }
        let message = brief::task(
            self.prompt.text(),
            task,
            &claim,
            &self.prompt.earlier(),
            &(self.context.pages)(&task.docs),
        );
        let live = self.launch(Role::Worker, self.context.worker_system.clone(), &message)?;
        if let Some(worker) = self.worker.as_mut() {
            worker.live = Some(live);
        }
        if let Some(run) = self.prompt.worker() {
            run.sent();
        }
        Ok(())
    }

    // What follows the end of one of the worker's turns.
    fn worker_turn(&mut self, turn: TurnEnd) {
        match turn {
            TurnEnd::Pending | TurnEnd::AwaitAnswer => {}
            TurnEnd::Over => self.close_worker(),
            TurnEnd::Check => {
                let Some(run) = self.prompt.worker() else {
                    return;
                };
                run.checking();
                self.show();
                let folder = self.context.folder.clone();
                let stopping = Arc::clone(&self.context.stopping);
                let before = self
                    .worker
                    .as_ref()
                    .map_or_default(|w| w.before.problems.clone());
                let wrote = self
                    .prompt
                    .worker()
                    .map_or_default(|run| run.wrote().clone());
                let cook_with = &self.context.cook;
                let cook = |root: &Path| cook_with(root, &stopping);
                let (verdict, routed) = verify(&folder, &wrote, &before, &cook);
                // The stop on its way ends the prompt; the agent is told
                // nothing.
                if self.context.stopping.load(Ordering::Relaxed) {
                    return;
                }
                let Some(run) = self.prompt.worker() else {
                    return;
                };
                run.found_elsewhere(&routed.elsewhere());
                let after = match verdict {
                    Verdict::Fail(why) => {
                        run.failed(why);
                        AfterCheck::Over
                    }
                    Verdict::Fix(problems) => run.checked(Err(problems)),
                    Verdict::Clean if !routed.appeared.is_empty() => {
                        run.checked_elsewhere(&routed.appeared)
                    }
                    Verdict::Clean => run.checked(Ok(())),
                };
                match after {
                    AfterCheck::Retry(message) => {
                        let live = self.worker.as_mut().and_then(|w| w.live.as_mut());
                        if let Some(live) = live
                            && let Err(e) = live.agent.send(&live.adapter.message(&message))
                        {
                            live.close();
                            self.lost(
                                Role::Worker,
                                &format!("the agent did not take the check: {e}"),
                            );
                        }
                    }
                    AfterCheck::Over => self.close_worker(),
                }
            }
        }
    }

    fn close_worker(&mut self) {
        if let Some(live) = self.worker.as_mut().and_then(|w| w.live.as_mut()) {
            live.close();
        }
        self.retire(Role::Worker);
    }

    fn coordinator_exited(&mut self, why: &str) {
        self.coordinator = None;
        self.retire(Role::Coordinator);
        // Ended between tasks, it cannot plan again; ended mid-turn, the
        // prompt cannot go on.
        if !self.prompt.is_over() && !self.prompt.coordinator.state().is_over() {
            self.prompt
                .coordinator
                .exited(format!("the coordinator {why}"));
            self.prompt.fail(format!("the coordinator {why}"));
            if let Some(live) = self.worker_live() {
                live.agent.kill();
            }
        }
    }

    fn worker_exited(&mut self, why: &str) {
        if let Some(worker) = self.worker.as_mut() {
            worker.live = None;
        }
        self.retire(Role::Worker);
        if let Some(run) = self.prompt.worker() {
            run.exited(format!("the agent {why}"));
        }
        self.task_over();
    }

    // The running task is over: note what it changed, keep that in the
    // prompt's record, or put it back if the task failed, keep the prompt as
    // it stands, then go on.
    fn task_over(&mut self) {
        let worker = self.worker.take();
        let context = &self.context;
        let folder = &context.folder;
        let Some(run) = self.prompt.worker() else {
            return;
        };
        let id = run.view().id.clone();
        // Only what the agent was let write is its doing: a file the user
        // saved meanwhile is reported, neither blamed on it nor undone. A task
        // whose project could not be noted before it began changed nothing.
        let noted = worker.map(|worker| {
            context
                .journal
                .snapshot(folder, &context.scope)
                .map(|after| {
                    Journal::task(
                        &worker.before.files,
                        &after,
                        &worker.before.folders,
                        |path| run.wrote().contains(path),
                        &context.scope,
                    )
                })
        });
        let (record, recorded) = match noted {
            Some(Ok(noted)) => noted,
            Some(Err(e)) => {
                run.exited(format!("what the task changed could not be noted: {e}"));
                Default::default()
            }
            None => Default::default(),
        };
        let outside = context
            .scope
            .outside(recorded.agent.iter().map(|file| file.path.as_str()));
        run.finish(recorded.agent, &outside);
        (context.release)(&id);
        let state = run.state();
        if state == State::Failed && !record.is_empty() {
            match context.journal.put_back(&record, folder) {
                Ok(_) => {
                    run.put_back(None);
                    run.note_preview(folder);
                }
                Err(UndoError::Changed(paths)) => {
                    run.put_back(Some(format!("these changed since: {}", paths.join(", "))));
                    keep(&context.journal, self.prompt.id(), record);
                }
                Err(e) => {
                    run.put_back(Some(e.to_string()));
                    keep(&context.journal, self.prompt.id(), record);
                }
            }
        } else {
            keep(&context.journal, self.prompt.id(), record);
        }
        let why = self
            .prompt
            .worker()
            .and_then(|run| run.view().error.clone())
            .unwrap_or_default();
        let title = self
            .prompt
            .worker()
            .map_or_default(|run| run.view().title.clone());
        self.prompt.task_over(recorded.others);
        self.keep_so_far();
        if self.prompt.is_over() {
            self.close_coordinator();
            return;
        }
        if state == State::Done {
            self.next_task();
            return;
        }
        if !self.prompt.may_replan() {
            self.prompt
                .fail(format!("the task '{title}' failed: {why}"));
            self.close_coordinator();
            return;
        }
        let pending: Vec<Task> = self.prompt.later().cloned().collect();
        let message = brief::failed(&brief::Replan {
            request: self.prompt.text(),
            heard: self.prompt.answers(),
            earlier: &self.prompt.earlier(),
            failures: self.prompt.failures(),
            pending: &pending,
        });
        self.start_coordinator(&message);
    }

    // Keep the prompt as it stands, so a server that ends before it does
    // keeps what its finished tasks did.
    fn keep_so_far(&mut self) {
        self.show();
        let view = RunView {
            undoable: self.context.journal.has(self.prompt.id()),
            ..self.last.clone()
        };
        if let Err(e) = self.context.history.save(&view, &self.context.folder) {
            tracing::warn!("the prompt could not be kept: {e}");
        }
    }

    // The prompt is over: keep it, and tell `publish`.
    fn end(mut self) -> RunView {
        let id = self.prompt.id().to_string();
        let undoable = self.context.journal.has(&id);
        self.prompt.close(now(), undoable);
        self.show();
        if let Err(e) = self.context.history.save(&self.last, &self.context.folder) {
            tracing::warn!("the prompt could not be kept: {e}");
        }
        self.last
    }
}

// Add `record` to prompt `prompt`'s, so its undo puts it back.
fn keep(journal: &Journal, prompt: &str, record: super::journal::TaskRecord) {
    if let Err(e) = journal.keep(prompt, record) {
        tracing::warn!("what a task changed could not be kept: {e}");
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
    use crate::api::agent::adapter::Claude;
    #[cfg(unix)]
    use crate::api::agent::claim::Claims;
    #[cfg(unix)]
    use crate::api::agent::run::{FileChange, Question};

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

    // A stand-in for Claude Code in both roles, which notes each token it is
    // given. As the coordinator, which is given only the reading tools, it
    // notes how it was started and each message, and ends each turn. As a
    // worker, it first copies the prompt's kept record, then asks to write
    // its area's index file and writes `line` there once allowed, then ends
    // each turn it is given, reporting `usd` spent, until its input closes.
    // With `lose`, it then deletes the journal's copies, so what it wrote
    // cannot be put back.
    #[cfg(unix)]
    fn agent(project: &Path, store: &Path, line: &str, usd: f64, lose: bool) -> String {
        let ask = |area: &str| {
            let file = project.join(format!("areas/{area}/{area}.jsonl"));
            let input = serde_json::json!({ "file_path": file, "content": "" });
            serde_json::json!({
                "type": "control_request",
                "request_id": "r1",
                "request": { "subtype": "can_use_tool", "tool_name": "Write", "input": input },
            })
            .to_string()
        };
        let result = |usd: f64| {
            format!(
                r#"{{"type":"result","subtype":"success","is_error":false,"total_cost_usd":{usd}}}"#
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
*areas/market/*) area=market; echo '{market}';;
*) area=lamps; echo '{lamps}';;
esac
read answer
case "$answer" in *'"allow"'*) printf '%s\n' '{line}' | sed "s/AREA/$area/" > areas/$area/$area.jsonl;; esac
{lose}
echo '{worker}'
while read more; do echo '{worker}'; done
"#,
            market = ask("market"),
            lamps = ask("lamps"),
            coordinator = result(0.01),
            worker = result(usd),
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

    #[cfg(unix)]
    struct Fixture {
        project: TempTree,
        store: TempTree,
        folder: PathBuf,
        budget_usd: f64,
        passes: Arc<Mutex<Passes>>,
    }

    #[cfg(unix)]
    impl Fixture {
        // A project whose stand-in worker writes `line`, with `AREA` for its
        // area's name, and spends a cent a turn.
        fn new(line: &str) -> Self {
            Self::spending(line, 0.01)
        }

        // As `new`, with a worker that spends `usd` a turn.
        fn spending(line: &str, usd: f64) -> Self {
            Self::with(line, usd, false)
        }

        // As `new`, with a worker that leaves nothing to put its changes
        // back from.
        fn losing(line: &str) -> Self {
            Self::with(line, 0.01, true)
        }

        fn with(line: &str, usd: f64, lose: bool) -> Self {
            use std::os::unix::fs::PermissionsExt;
            let project = TempTree::new();
            project.write("app.jsonl", APP);
            let store = TempTree::new();
            let folder = project.path().canonicalize().unwrap();
            store.write(
                "work/agent.sh",
                agent(&folder, store.path(), line, usd, lose),
            );
            let program = store.join("work/agent.sh");
            fs::set_permissions(&program, fs::Permissions::from_mode(0o755)).unwrap();
            Self {
                project,
                store,
                folder,
                budget_usd: 1.0,
                passes: Arc::default(),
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

        // As `run`, with `first` told to the prompt after the plan.
        fn run_after(&self, tasks: &[&str], first: Vec<RunEvent>) -> RunView {
            let claims = Arc::new(Claims::default());
            let folder = self.folder.clone();
            let scope = Scope::of(&folder);
            let grant: Grant = {
                let (claims, folder, scope) = (Arc::clone(&claims), folder.clone(), scope.clone());
                Box::new(move |task: &str, ask: &Ask| claims.grant(&folder, task, ask, &scope))
            };
            let context = Context {
                program: self.store.join("work/agent.sh"),
                adapter: |folder| -> Box<dyn Adapter> { Box::new(Claude::new(folder)) },
                folder,
                scope,
                tools_url: "http://127.0.0.1:1/agent".into(),
                passes: Arc::clone(&self.passes),
                budget_usd: self.budget_usd,
                model: None,
                coordinator_system: Box::new(String::new),
                worker_system: String::new(),
                journal: Journal::at(self.store.join("journal")),
                history: History::at(self.store.join("history")),
                files: self.store.join("work/run"),
                cook: Box::new(|_, _| Ok(())),
                grant,
                release: Box::new(move |task: &str| claims.release(task)),
                pages: |_| String::new(),
                stopping: Arc::default(),
            };
            let plan = Plan {
                tasks: tasks
                    .iter()
                    .map(|area| Task {
                        title: area.to_string(),
                        brief: format!("build the {area}"),
                        new_areas: vec![area.to_string()],
                        ..Task::default()
                    })
                    .collect(),
                answer: None,
            };
            let (sender, events) = channel();
            sender
                .send(RunEvent::Told(Role::Coordinator, Told::Planned(plan)))
                .unwrap();
            for event in first {
                sender.send(event).unwrap();
            }
            let prompt = Prompt::new("1".into(), String::new(), "a market".into(), 1);
            drive(prompt, context, &events, &sender, &|_| {})
        }

        // Whether the project is as it began.
        fn untouched(&self) -> bool {
            fs::read_to_string(self.project.join("app.jsonl")).unwrap() == APP
                && !self.project.join("areas").exists()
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
        // The second worker found the first task kept.
        let kept: Vec<RunView> = serde_json::from_str(&fixture.noted(KEPT)).unwrap();
        let kept = kept.into_iter().next().unwrap();
        assert_eq!(kept.state, State::Working);
        assert_eq!(kept.tasks[0].state, State::Done);
        assert!(kept.undoable);
        let read = kept.cut_short();
        assert_eq!(read.state, State::Failed);
        assert_eq!(states(&read), [State::Done, State::Skipped]);
        assert!(read.undoable);
    }

    #[cfg(unix)]
    #[test]
    fn a_failed_task_is_put_back_before_a_coordinator_capped_by_what_is_left_plans_again() {
        let fixture = Fixture::new(r#"["NotARealAssetType",{}]"#);
        let asked = Question {
            question: "Which style?".into(),
            choices: Vec::new(),
        };
        let view = fixture.run_after(
            &["market", "lamps"],
            vec![
                RunEvent::Told(Role::Coordinator, Told::Asked(asked)),
                RunEvent::Answer("Gothic".into()),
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
        // The first coordinator was capped by the whole budget, the second by
        // what the first and the worker left of it.
        let caps: Vec<String> = fixture
            .noted(COORDINATORS)
            .lines()
            .map(|args| args.rsplit("--max-budget-usd ").next().unwrap().to_string())
            .collect();
        assert_eq!(caps, ["1.00", "0.98"]);
        assert!(fixture.untouched());
        assert!(view.files.is_empty());
        assert!(!view.undoable);
    }

    #[cfg(unix)]
    #[test]
    fn a_failed_task_whose_changes_stay_names_them_to_the_next_coordinator() {
        let fixture = Fixture::losing(r#"["NotARealAssetType",{}]"#);
        let view = fixture.run(&["market"]);
        assert_eq!(view.state, State::Failed);
        let error = view.tasks[0].error.as_deref().unwrap();
        assert!(error.contains("; its changes stay, as "), "{error}");
        let replan = fixture.noted(WOKEN);
        let replan = replan.lines().last().unwrap();
        for told in [
            "- market: the check still fails",
            "Its changes stay, as they could not be put back: app.jsonl, areas/market/market.jsonl.",
        ] {
            assert!(replan.contains(told), "{told} in {replan}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_task_that_spends_the_budget_is_put_back_and_the_prompt_fails_unplanned() {
        let fixture = Fixture::spending(r#"["PointLight",{"$id":"AREA.lamp"}]"#, 2.0);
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
        fixture.project.write("locked.jsonl", "");
        let locked = fixture.project.join("locked.jsonl");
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
