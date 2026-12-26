//! One prompt: its coordinator, its planner, its tasks, and how it ended. The
//! coordinator answers, sends a small fix to one worker, or passes the request
//! to the planner, which plans the tasks; the server runs each once the tasks
//! it waits for are done, several at once, and starts the planner again only
//! when one fails. A plan that asks for it is followed by a polish task of the
//! server's own, which holds what the others wrote.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};

use super::area;
use super::brief;
use super::claim::Claim;
use super::plan::{Plan, Route, Task};
use super::run::{FileChange, Fix, Question, Run, Spend, State, TaskView};
use crate::project::Layout;

/// How many times one prompt is planned again after a task fails.
pub(super) const REPLANS: u32 = 2;

// What the user sees of the polish task.
const POLISH: &str = "Polish";

// Why a plan or a choice is refused that was made without the user's answer.
const UNANSWERED: &str = "you asked the user, and have not read their answer yet: end your \
                          turn, and plan once it has come as a message";

// Why the first plan of a new application is refused that gives it no name.
const UNTITLED: &str = "the plan needs a `title`, the new application's name: a few words that \
                        fit the request, such as `Island Hop`; send the whole plan again with one";

// Why a prompt kept while it ran never ended.
pub(super) const CUT_SHORT: &str = "the server stopped before the prompt ended";

/// A prompt as the page shows it. Each change raises `rev`, so an older copy
/// never replaces a newer one.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(in crate::api) struct RunView {
    pub(super) id: String,
    pub(super) folder: String,
    /// The file of the application it is about, as the project names it, when
    /// it names one: one that asks for a new application has none until its
    /// first plan names it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) app: Option<String>,
    /// Whether it asks for a new application.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(super) new: bool,
    /// What that application's file was started with, when it was started for
    /// the prompt, which asked for a new one: its Undo takes the application
    /// away when the file reads so again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) new_app: Option<String>,
    pub(super) prompt: String,
    pub(super) state: State,
    pub(super) rev: u64,
    pub(super) started: u64,
    pub(super) ended: Option<u64>,
    /// The agent that reads the request first. A record kept before there was
    /// one has none.
    #[serde(default)]
    pub(super) coordinator: Option<TaskView>,
    /// The agent that plans the tasks, once the coordinator passed the request
    /// on or a task failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) planner: Option<TaskView>,
    /// The look its plans gave every task, which later prompts about the
    /// application start from; none when they kept the one it had.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) direction: Option<String>,
    /// Its tasks in the order they run.
    #[serde(default)]
    pub(super) tasks: Vec<TaskView>,
    /// The agent whose question the user is shown, by its number: of those
    /// waiting for an answer, the one that asked first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) asker: Option<String>,
    /// What all its agents have used.
    pub(super) spend: Spend,
    pub(super) summary: Option<String>,
    /// What its agents noted for later prompts.
    pub(super) decisions: Vec<String>,
    /// The questions its agents asked and the user's answers, which its later
    /// agents and later prompts' are told.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) answers: Vec<Heard>,
    /// The files its agents changed, which an undo puts back.
    pub(super) files: Vec<FileChange>,
    /// The files something else changed while it ran, which no undo touches.
    #[serde(default)]
    pub(super) others: Vec<FileChange>,
    pub(super) error: Option<String>,
    /// Whether its changes can be put back.
    pub(super) undoable: bool,
    /// The files it changed that changed again since, so its undo would be
    /// refused: read as the page lists it, and never kept.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) changed_since: Vec<String>,
    /// Whether the user closed its line once it ended, so the page does not
    /// show it again.
    #[serde(default)]
    pub(super) dismissed: bool,
    /// What the last check found that its tasks did not break: the first 50,
    /// then how many more. While any is left, the application is not cooked.
    #[serde(default)]
    pub(super) elsewhere: Vec<String>,
    /// How many problems that is in all.
    #[serde(default)]
    pub(super) elsewhere_count: usize,
    /// The areas and files the last check found no application uses: the
    /// first 50, then how many more.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) unused: Vec<String>,
}

impl RunView {
    /// This prompt as kept while it ran, read once that run is gone: it
    /// failed there, and what its finished tasks changed can be put back.
    pub(super) fn cut_short(mut self) -> Self {
        if self.state.is_over() {
            return self;
        }
        let end = |agent: &mut TaskView| {
            agent.state = match agent.state {
                State::Pending => State::Skipped,
                state if state.is_over() => state,
                _ => {
                    agent.error = Some(CUT_SHORT.to_string());
                    State::Failed
                }
            };
        };
        self.coordinator.iter_mut().for_each(end);
        self.planner.iter_mut().for_each(end);
        self.tasks.iter_mut().for_each(end);
        self.state = State::Failed;
        self.error = Some(CUT_SHORT.to_string());
        self.undoable = true;
        self
    }

    /// This prompt, with its changes put back.
    pub(super) fn undone(&self) -> Self {
        Self {
            state: State::Undone,
            undoable: false,
            rev: self.rev + 1,
            ..self.clone()
        }
    }

    /// This prompt, ended and seen by the user.
    pub(super) fn dismissed(&self) -> Self {
        Self {
            dismissed: true,
            rev: self.rev + 1,
            ..self.clone()
        }
    }
}

/// What an earlier task of the prompt did, which later tasks are told.
pub(super) struct Earlier {
    pub(super) title: String,
    pub(super) summary: String,
    pub(super) files: Vec<String>,
    /// What it decided, for an agent whose work rests on it.
    pub(super) decisions: Vec<String>,
    /// The problems it saw and left.
    pub(super) unsolved: Vec<String>,
}

/// Another task of the prompt that has not finished, which a worker is told.
pub(super) struct Beside {
    pub(super) title: String,
    pub(super) writes: Vec<String>,
    pub(super) running: bool,
}

/// A task of the prompt that failed: why, and the files whose changes stayed
/// because they could not be put back.
pub(super) struct Failure {
    pub(super) title: String,
    pub(super) why: String,
    pub(super) stayed: Vec<String>,
}

/// A task not run yet: its number, the task, and the numbers of the tasks it
/// waits for.
struct Waiting {
    id: String,
    task: Task,
    after: Vec<String>,
}

/// Which agent of the prompt something is from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Who {
    Coordinator,
    Planner,
    /// The worker of the task by this number.
    Worker(String),
}

/// A question one of the prompt's agents asked, and the user's answer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::api) struct Heard {
    /// The title of the task whose worker asked it; none for the coordinator
    /// or the planner.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) task: Option<String>,
    pub(super) question: String,
    pub(super) answer: String,
}

// Whether a prompt asks for a new application, and how far that one is named.
#[derive(Clone, Copy, PartialEq, Eq)]
enum NewApp {
    No,
    Asked,
    // A plan that gave it no title was sent back once: the next is taken.
    SentBack,
    Named,
}

/// One prompt, folded from its agents and what the server does for it.
pub(super) struct Prompt {
    id: String,
    folder: String,
    app: Option<String>,
    new: NewApp,
    new_app: Option<String>,
    text: String,
    started: u64,
    ended: Option<u64>,
    rev: u64,
    // How it ended, once it has.
    end: Option<State>,
    error: Option<String>,
    summary: Option<String>,
    undoable: bool,
    pub(super) coordinator: Run,
    // The planner, once it starts.
    pub(super) planner: Option<Run>,
    // What the coordinator sent for the request, read once its turn ends.
    route: Option<Route>,
    // The number of the small fix the coordinator sent, once it is taken.
    fix: Option<String>,
    // Its tasks that ran or never will, in order.
    past: Vec<TaskView>,
    // The tasks running now, in the order they started.
    working: Vec<Run>,
    // The tasks not run yet, in plan order.
    pending: VecDeque<Waiting>,
    // What each task's worker is told to build, by the task's number.
    briefs: BTreeMap<String, String>,
    // The plan its planner sent, read once its turn ends.
    plan: Option<Plan>,
    plans: u32,
    tasks: usize,
    others: Vec<FileChange>,
    // The agents that asked the user something, by number, in the order they
    // last asked.
    asked: Vec<String>,
    // The questions its agents asked and the user's answers, in order.
    heard: Vec<Heard>,
    // Its tasks that failed, in order.
    failures: Vec<Failure>,
    // The look its application had before it.
    look: Option<String>,
    // The look its plans gave every task, the latest that gave one.
    direction: Option<String>,
    // Whether a plan asked for a polish task, and that task's number once it
    // is added.
    polish: bool,
    polished: Option<String>,
}

impl Prompt {
    pub(super) fn new(id: String, folder: String, text: String, now: u64) -> Self {
        Self {
            coordinator: Run::new(id.clone(), "Coordinator".to_string(), 0),
            planner: None,
            route: None,
            fix: None,
            id,
            folder,
            app: None,
            new: NewApp::No,
            new_app: None,
            text,
            started: now,
            ended: None,
            rev: 1,
            end: None,
            error: None,
            summary: None,
            undoable: false,
            past: Vec::new(),
            working: Vec::new(),
            pending: VecDeque::new(),
            briefs: BTreeMap::new(),
            plan: None,
            plans: 0,
            tasks: 0,
            others: Vec::new(),
            asked: Vec::new(),
            heard: Vec::new(),
            failures: Vec::new(),
            look: None,
            direction: None,
            polish: false,
            polished: None,
        }
    }

    /// This prompt, about the application in the file `app`, as the project
    /// names it, when it names one.
    pub(super) fn about(mut self, app: Option<String>) -> Self {
        self.app = app;
        self
    }

    /// This prompt, which asks for a new application when `new`.
    pub(super) fn for_new(mut self, new: bool) -> Self {
        self.new = if new { NewApp::Asked } else { NewApp::No };
        self
    }

    /// The application it asks for was started in the file `app`, as the
    /// project names it, with the text `new_app`.
    pub(super) fn named(&mut self, app: String, new_app: String) {
        self.new = NewApp::Named;
        self.app = Some(app);
        self.new_app = Some(new_app);
    }

    /// This prompt, whose application was given `look` before it, if any.
    pub(super) fn looking(mut self, look: Option<String>) -> Self {
        self.look = look;
        self
    }

    pub(super) fn id(&self) -> &str {
        &self.id
    }

    pub(super) fn text(&self) -> &str {
        &self.text
    }

    /// Whether it has ended.
    pub(super) fn is_over(&self) -> bool {
        self.end.is_some()
    }

    /// The prompt as the page shows it now.
    pub(super) fn view(&self) -> RunView {
        let mut tasks = self.past.clone();
        tasks.extend(self.working.iter().map(|run| run.view().clone()));
        tasks.extend(self.pending.iter().map(|waiting| {
            TaskView::pending(waiting.id.clone(), waiting.task.title.clone(), self.plans)
                .polishing(self.is_polish(&waiting.id))
                .fixing(self.is_fix(&waiting.id))
        }));
        // A task skipped while another ran joined the past before it did.
        tasks.sort_by_key(|task| number(&task.id));
        let decisions = decided(&tasks);
        let mut files: Vec<FileChange> = Vec::new();
        for file in tasks.iter().flat_map(|t| &t.files) {
            if !files.iter().any(|f| f.path == file.path) {
                files.push(file.clone());
            }
        }
        let planner = self.planner.as_ref().map(Run::view);
        let spend = std::iter::once(self.coordinator.view())
            .chain(planner)
            .chain(&tasks)
            .fold(Spend::default(), |all, agent| Spend {
                tokens: all.tokens + agent.spend.tokens,
            });
        // A task that ended before its check, as one out of tokens does, says
        // nothing of the project.
        let checked = tasks.iter().rev().find(|t| t.checked);
        RunView {
            id: self.id.clone(),
            folder: self.folder.clone(),
            app: self.app.clone(),
            new: self.new != NewApp::No,
            new_app: self.new_app.clone(),
            prompt: self.text.clone(),
            state: self.state(),
            rev: self.rev,
            started: self.started,
            ended: self.ended,
            coordinator: Some(self.coordinator.view().clone()),
            planner: planner.cloned(),
            direction: self.direction.clone(),
            asker: self.asking(),
            spend,
            summary: self.summary.clone(),
            decisions,
            answers: self.heard.clone(),
            files,
            others: self.others.clone(),
            error: self.error.clone(),
            undoable: self.undoable,
            changed_since: Vec::new(),
            dismissed: false,
            elsewhere: checked.map_or_default(|t| t.elsewhere.clone()),
            elsewhere_count: checked.map_or(0, |t| t.elsewhere_count),
            unused: checked.map_or_default(|t| t.unused.clone()),
            tasks,
        }
    }

    /// The brief of each of its tasks, by the task's number: for its record,
    /// and never shown to the user.
    pub(super) fn briefs(&self) -> &BTreeMap<String, String> {
        &self.briefs
    }

    /// Raise the revision, as the page has a newer copy to see.
    pub(super) fn raise(&mut self) {
        self.rev += 1;
    }

    // Where it stands: how it ended, else what its agents are doing.
    fn state(&self) -> State {
        if let Some(end) = self.end {
            return end;
        }
        let workers = || self.working.iter().map(Run::state);
        let leads = || {
            std::iter::once(&self.coordinator)
                .chain(&self.planner)
                .map(Run::state)
        };
        if leads().chain(workers()).any(|s| s == State::Asking) {
            return State::Asking;
        }
        if leads().any(|s| s == State::Working) {
            return State::Planning;
        }
        if workers().any(|s| s != State::Checking) {
            return State::Working;
        }
        if workers().next().is_some() {
            return State::Checking;
        }
        match self.coordinator.state() {
            State::Starting => State::Starting,
            // Between one task and the next.
            _ if !self.past.is_empty() => State::Working,
            _ => State::Planning,
        }
    }

    /// The tokens all its agents have used so far.
    pub(super) fn spent(&self) -> u64 {
        let working = self.working.iter().map(Run::view);
        std::iter::once(self.coordinator.view())
            .chain(self.planner.as_ref().map(Run::view))
            .chain(&self.past)
            .chain(working)
            .map(|agent| agent.spend.tokens)
            .sum()
    }

    /// Whether a task of the prompt other than `id` wrote the project's file
    /// at `path`.
    pub(super) fn wrote_beside(&self, id: &str, path: &str) -> bool {
        self.past
            .iter()
            .any(|task| task.files.iter().any(|file| file.path == path))
            || self
                .working
                .iter()
                .any(|run| run.view().id != id && run.wrote().contains(path))
    }

    /// The project's files its tasks that ended changed.
    pub(super) fn wrote_before(&self) -> BTreeSet<String> {
        self.past
            .iter()
            .flat_map(|task| task.files.iter().map(|file| file.path.clone()))
            .collect()
    }

    /// The coordinator sent `route` for the request, which is read once its
    /// turn ends.
    ///
    /// # Errors
    ///
    /// It raised an issue that waits for its answer, or has an answer of the
    /// user's still to read.
    pub(super) fn routed(&mut self, route: Route) -> Result<(), String> {
        if self.coordinator.raises_issue() || self.coordinator.has_unread() {
            return Err(UNANSWERED.to_string());
        }
        self.route = Some(route);
        Ok(())
    }

    /// What the coordinator sent this turn, if anything.
    pub(super) fn take_route(&mut self) -> Option<Route> {
        self.route.take()
    }

    /// The planner, once it starts.
    pub(super) fn planner(&mut self) -> Option<&mut Run> {
        self.planner.as_mut()
    }

    /// The planner starts, or a new one carries it on, to plan again: what
    /// that one uses adds to what this one has.
    pub(super) fn planning(&mut self) {
        let planner = self
            .planner
            .get_or_insert_with(|| Run::new(format!("{}.plan", self.id), "Planner".into(), 0));
        planner.restarted();
        planner.sent();
    }

    /// The planner's number, once it has started.
    pub(super) fn planner_id(&self) -> Option<&str> {
        self.planner.as_ref().map(|run| run.view().id.as_str())
    }

    /// The planner sent `plan`, which is read once its turn ends.
    ///
    /// # Errors
    ///
    /// No planner runs, it raised an issue that waits for its answer, or has
    /// an answer of the user's still to read, or, once, when it names no
    /// title for the new application its tasks build.
    pub(super) fn planned(&mut self, plan: Plan) -> Result<(), String> {
        let planner = self.planner.as_ref().ok_or("no planner is running")?;
        if planner.raises_issue() || planner.has_unread() {
            return Err(UNANSWERED.to_string());
        }
        if self.new == NewApp::Asked && !plan.tasks.is_empty() && plan.title().is_none() {
            self.new = NewApp::SentBack;
            return Err(UNTITLED.to_string());
        }
        self.plan = Some(plan);
        Ok(())
    }

    /// Whether an issue one of its agents raised waits for the user's answer.
    pub(super) fn issue_open(&self) -> bool {
        std::iter::once(&self.coordinator)
            .chain(&self.planner)
            .chain(&self.working)
            .any(Run::raises_issue)
    }

    /// The plan its planner sent this turn, if any.
    pub(super) fn take_plan(&mut self) -> Option<Plan> {
        self.plan.take()
    }

    /// Whether nothing has been planned or sent as a fix yet.
    pub(super) fn first_plan(&self) -> bool {
        self.plans == 0
    }

    // The planner's plans are counted on from the prompt's, with one rule: a
    // small fix its worker handed to the planner is not one of them, as the
    // request then simply went to the planner. Any other fix, failed on its
    // own, counts as the prompt's first plan, and the planner after it plans
    // again like any.

    /// Whether the planner has planned nothing yet.
    pub(super) fn planner_first(&self) -> bool {
        self.plans == self.handed()
    }

    /// Whether a failed task may be planned again.
    pub(super) fn may_replan(&self) -> bool {
        self.plans <= REPLANS + self.handed() && !self.is_over()
    }

    // How many of its plans the rule leaves out: the small fix, when its
    // worker handed it to the planner.
    fn handed(&self) -> u32 {
        let Some(id) = self.fix.as_deref() else {
            return 0;
        };
        let views = self.working.iter().map(Run::view).chain(&self.past);
        let handed = views
            .filter(|view| view.id == id)
            .any(|view| view.fix == Some(Fix::Handed));
        u32::from(handed)
    }

    /// The latest plan gave every task `direction` to keep to, when it gave
    /// one, and asked for a polish task, when `polish` says so. Either holds
    /// for the plans after it too.
    pub(super) fn directed(&mut self, direction: Option<String>, polish: bool) {
        let direction = direction.filter(|direction| !direction.trim().is_empty());
        if direction.is_some() {
            self.direction = direction;
        }
        self.polish |= polish;
    }

    /// The look every task keeps to: the one a plan gave, else the one the
    /// application had.
    pub(super) fn direction(&self) -> Option<&str> {
        self.direction.as_deref().or(self.look.as_deref())
    }

    /// Whether a plan of its own gave the look.
    pub(super) fn redirected(&self) -> bool {
        self.direction.is_some()
    }

    /// Whether a plan asked for a polish task that has not been added yet.
    pub(super) fn polish_wanted(&self) -> bool {
        self.polish && self.polished.is_none()
    }

    /// Whether task `id` is the polish task.
    pub(super) fn is_polish(&self, id: &str) -> bool {
        self.polished.as_deref() == Some(id)
    }

    /// The polish task while it runs.
    pub(super) fn polishing(&mut self) -> Option<&mut Run> {
        let id = self.polished.clone()?;
        self.worker(&id)
    }

    /// With every planned task done, add the polish task a plan asked for,
    /// once: it holds the areas the finished tasks held that `there` says are
    /// still there, and their loose files. False when none is added, as when
    /// no task changed anything.
    pub(super) fn add_polish(&mut self, there: impl Fn(&str) -> bool) -> bool {
        if !self.polish_wanted() || self.is_over() {
            return false;
        }
        let done = || self.past.iter().filter(|task| task.state == State::Done);
        if done().all(|task| task.files.is_empty()) {
            return false;
        }
        let areas: BTreeSet<&str> = done()
            .flat_map(|task| &task.claim.areas)
            .map(|area| area::name_of(area))
            .filter(|name| there(name))
            .collect();
        let files: BTreeSet<&String> = done().flat_map(|task| &task.claim.files).collect();
        if areas.is_empty() && files.is_empty() {
            return false;
        }
        let task = Task {
            title: POLISH.to_string(),
            brief: brief::POLISH.to_string(),
            areas: areas.into_iter().map(str::to_string).collect(),
            files: files.into_iter().cloned().collect(),
            ..Task::default()
        };
        let after = done().map(|task| task.id.clone()).collect();
        self.tasks += 1;
        let id = format!("{}.{}", self.id, self.tasks);
        self.polished = Some(id.clone());
        self.briefs.insert(id.clone(), task.brief.clone());
        self.pending.push_back(Waiting { id, task, after });
        true
    }

    /// Run the small fix `task`, the prompt's only task until it is done or
    /// handed to the planner.
    pub(super) fn take_fix(&mut self, task: Task) {
        self.take_tasks(vec![task]);
        self.fix = Some(format!("{}.{}", self.id, self.tasks));
    }

    /// Whether task `id` is the small fix the coordinator sent.
    pub(super) fn is_fix(&self, id: &str) -> bool {
        self.fix.as_deref() == Some(id)
    }

    /// Run `tasks` next, in place of those not run yet, which are skipped.
    /// Each is numbered on from the prompt's last, and the plan's `after`
    /// numbers become those.
    pub(super) fn take_tasks(&mut self, tasks: Vec<Task>) {
        self.skip_pending();
        self.plans += 1;
        let first = self.tasks;
        for task in tasks {
            self.tasks += 1;
            let id = format!("{}.{}", self.id, self.tasks);
            self.briefs.insert(id.clone(), task.brief.clone());
            let after = task
                .after
                .iter()
                .map(|n| format!("{}.{}", self.id, first + n))
                .collect();
            self.pending.push_back(Waiting { id, task, after });
        }
    }

    /// Start the first task not run yet whose tasks it waits for are done and
    /// which `may` start now: its number and the task, `None` when no task is
    /// ready.
    pub(super) fn next_task(&mut self, may: impl Fn(&Task) -> bool) -> Option<(String, Task)> {
        let done = |id: &String| {
            self.past
                .iter()
                .any(|t| &t.id == id && t.state == State::Done)
        };
        let ready = self
            .pending
            .iter()
            .position(|waiting| waiting.after.iter().all(done) && may(&waiting.task))?;
        let Waiting { id, task, after } = self.pending.remove(ready)?;
        let mut run = Run::new(id.clone(), task.title.clone(), self.plans).after(after);
        if self.is_polish(&id) {
            run.polishes();
        }
        if self.is_fix(&id) {
            run.fixes();
        }
        self.working.push(run);
        Some((id, task))
    }

    /// Task `id`, while it runs.
    pub(super) fn worker(&mut self, id: &str) -> Option<&mut Run> {
        self.working.iter_mut().find(|run| run.view().id == id)
    }

    /// The run of agent `who`, a task's while it runs.
    pub(super) fn run_of(&mut self, who: &Who) -> Option<&mut Run> {
        match who {
            Who::Coordinator => Some(&mut self.coordinator),
            Who::Planner => self.planner.as_mut(),
            Who::Worker(id) => self.worker(id),
        }
    }

    /// The tasks running now.
    pub(super) fn workers(&mut self) -> impl Iterator<Item = &mut Run> {
        self.working.iter_mut()
    }

    /// The title of task `id`, running or past.
    pub(super) fn title(&self, id: &str) -> Option<String> {
        self.working
            .iter()
            .map(Run::view)
            .chain(&self.past)
            .find(|task| task.id == id)
            .map(|task| task.title.clone())
    }

    /// What the tasks running now hold.
    pub(super) fn claims(&self) -> impl Iterator<Item = &Claim> {
        self.working.iter().map(|run| &run.view().claim)
    }

    /// What each running task but `id` holds.
    pub(super) fn claims_but(&self, id: &str) -> impl Iterator<Item = &Claim> {
        self.working
            .iter()
            .filter(move |run| run.view().id != id)
            .map(|run| &run.view().claim)
    }

    /// Agent `who` asked the user `question`. An issue the coordinator or the
    /// planner raises drops what it sent before it.
    pub(super) fn ask(&mut self, who: &Who, question: Question) {
        if question.issue {
            match who {
                Who::Coordinator => self.route = None,
                Who::Planner => self.plan = None,
                Who::Worker(_) => {}
            }
        }
        let Some(run) = self.run_of(who) else {
            return;
        };
        let waiting = run.state() == State::Asking;
        run.ask(question);
        // One that asks again before its answer keeps its place.
        if !waiting {
            let id = run.view().id.clone();
            self.asked.retain(|asked| *asked != id);
            self.asked.push(id);
        }
    }

    /// The agent whose question has waited longest, by its number; the
    /// coordinator's is the prompt's own. A later question never takes the
    /// place of one the user may be answering.
    pub(super) fn asking(&self) -> Option<String> {
        let waits = |id: &String| {
            std::iter::once(&self.coordinator)
                .chain(&self.planner)
                .chain(&self.working)
                .any(|run| run.view().id == *id && run.state() == State::Asking)
        };
        self.asked.iter().find(|id| waits(id)).cloned()
    }

    /// The tasks not run yet.
    pub(super) fn later(&self) -> impl Iterator<Item = &Task> {
        self.pending.iter().map(|waiting| &waiting.task)
    }

    /// Task `id` is over: it joins the past, and `others` are the files
    /// something else changed while it ran. A polish task that failed is not
    /// planned around, so it is no failure of the prompt's.
    pub(super) fn task_over(&mut self, id: &str, others: Vec<FileChange>) {
        let at = self.working.iter().position(|run| run.view().id == id);
        if let Some(run) = at.map(|at| self.working.remove(at)) {
            let view = run.view();
            if view.state == State::Failed && !view.polish {
                self.failures.push(Failure {
                    title: view.title.clone(),
                    why: run.cause().unwrap_or_default().to_string(),
                    stayed: view.files.iter().map(|f| f.path.clone()).collect(),
                });
            }
            self.past.push(view.clone());
        }
        for file in others {
            if !self.others.iter().any(|f| f.path == file.path) {
                self.others.push(file);
            }
        }
    }

    /// Task `id`, which is over, had its changes put back but for `stayed`,
    /// for `why`: the page and the next planner are told.
    pub(super) fn left_behind(&mut self, id: &str, why: &str, stayed: &[String]) {
        let Some(view) = self.past.iter_mut().rev().find(|view| view.id == id) else {
            return;
        };
        if let Some(error) = &mut view.error {
            error.push_str(", but ");
            error.push_str(why);
        }
        view.rev += 1;
        if let Some(failure) = self
            .failures
            .iter_mut()
            .rev()
            .find(|failure| failure.title == view.title)
        {
            failure.stayed.extend(stayed.iter().cloned());
        }
        self.raise();
    }

    /// The user answered the `question` of agent `who` with `answer`.
    pub(super) fn heard(&mut self, who: &Who, question: String, answer: String) {
        let task = match who {
            Who::Coordinator | Who::Planner => None,
            Who::Worker(id) => self.title(id),
        };
        self.heard.push(Heard {
            task,
            question,
            answer,
        });
    }

    /// The questions asked so far and the user's answers.
    pub(super) fn answers(&self) -> &[Heard] {
        &self.heard
    }

    /// Each task that failed so far, in every plan, and why.
    pub(super) fn failures(&self) -> &[Failure] {
        &self.failures
    }

    /// What each task that finished so far did and decided.
    pub(super) fn earlier(&self) -> Vec<Earlier> {
        self.told_of(|_| true)
    }

    /// What each task that finished so far did, and what those decided that
    /// running task `id` waited for or that an earlier plan ran, which its own
    /// plan was built on and cannot name.
    pub(super) fn earlier_for(&self, id: &str) -> Vec<Earlier> {
        let run = self.working.iter().find(|run| run.view().id == id);
        self.told_of(|task| {
            run.is_some_and(|run| {
                task.plan < run.view().plan || run.waited_for().contains(&task.id)
            })
        })
    }

    // What each task that finished did, with the decisions of those that
    // `count` says matter.
    fn told_of(&self, count: impl Fn(&TaskView) -> bool) -> Vec<Earlier> {
        self.past
            .iter()
            .filter(|t| t.state == State::Done)
            .map(|t| Earlier {
                title: t.title.clone(),
                summary: t.summary.clone().unwrap_or_default(),
                files: t.files.iter().map(|f| f.path.clone()).collect(),
                decisions: if count(t) {
                    t.decisions.clone()
                } else {
                    Vec::new()
                },
                unsolved: t.unsolved.clone(),
            })
            .collect()
    }

    /// The tasks other than `id` that are running or still to run, in the
    /// project at `at`.
    pub(super) fn beside(&self, id: &str, at: &Layout) -> Vec<Beside> {
        let running = self.working.iter().map(Run::view);
        running
            .filter(|task| task.id != id)
            .map(|task| Beside {
                title: task.title.clone(),
                writes: task.claim.parts(),
                running: true,
            })
            .chain(self.later().map(|task| Beside {
                title: task.title.clone(),
                writes: task.writes(at),
                running: false,
            }))
            .collect()
    }

    /// The request needed no change: `answer` is the reply.
    pub(super) fn answered(&mut self, answer: String) {
        self.summary = Some(answer);
        self.end = Some(State::Done);
    }

    /// Every task is done.
    pub(super) fn finished(&mut self) {
        let done: Vec<&TaskView> = self
            .past
            .iter()
            .filter(|t| t.state == State::Done)
            .collect();
        self.summary = match done.as_slice() {
            [one] => one.summary.clone(),
            many => {
                let lines: Vec<String> = many
                    .iter()
                    .map(|t| match &t.summary {
                        Some(summary) => format!("{}: {}", t.title, summary.trim()),
                        None => t.title.clone(),
                    })
                    .collect();
                (!lines.is_empty()).then(|| lines.join("\n"))
            }
        };
        self.end = Some(State::Done);
    }

    /// It cannot go on, for `why`.
    pub(super) fn fail(&mut self, why: String) {
        if self.is_over() {
            return;
        }
        for run in self.workers() {
            run.failed(why.clone());
        }
        self.coordinator.failed(why.clone());
        if let Some(planner) = &mut self.planner {
            planner.failed(why.clone());
        }
        self.skip_pending();
        self.error = Some(why);
        self.end = Some(State::Failed);
    }

    /// The user stopped it.
    pub(super) fn stop(&mut self) {
        if self.is_over() {
            return;
        }
        self.coordinator.stopped();
        if let Some(planner) = &mut self.planner {
            planner.stopped();
        }
        for run in self.workers() {
            run.stopped();
        }
        self.skip_pending();
        self.end = Some(State::Stopped);
    }

    /// It is over, and noted at `now`; `undoable` says whether its changes can
    /// be put back.
    pub(super) fn close(&mut self, now: u64, undoable: bool) {
        if !self.is_over() {
            self.fail("the prompt ended without finishing".to_string());
        }
        self.ended = Some(now);
        self.undoable = undoable;
    }

    fn skip_pending(&mut self) {
        for Waiting { id, task, .. } in self.pending.drain(..) {
            let polish = self.polished.as_deref() == Some(id.as_str());
            let fix = self.fix.as_deref() == Some(id.as_str());
            let view = TaskView::pending(id, task.title, self.plans)
                .polishing(polish)
                .fixing(fix);
            self.past.push(view.skipped());
        }
    }
}

// What the tasks of `tasks` that are done noted for later, each once.
fn decided(tasks: &[TaskView]) -> Vec<String> {
    let mut decisions: Vec<String> = Vec::new();
    let done = tasks.iter().filter(|task| task.state == State::Done);
    for decision in done.flat_map(|task| &task.decisions) {
        if !decisions.contains(decision) {
            decisions.push(decision.clone());
        }
    }
    decisions
}

// The number of task `id` within its prompt, `PROMPT.N`.
fn number(id: &str) -> usize {
    id.rsplit_once('.')
        .and_then(|(_, n)| n.parse().ok())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::agent::provider::Activity;
    use crate::api::agent::run::{Change, Report};

    fn task(title: &str) -> Task {
        Task {
            title: title.into(),
            brief: "build it".into(),
            new_areas: vec![title.to_lowercase()],
            ..Task::default()
        }
    }

    fn prompt() -> Prompt {
        let mut prompt = Prompt::new("7".into(), "/p".into(), "a market".into(), 1);
        prompt.coordinator.sent();
        prompt
    }

    // The numbers of the tasks running now.
    fn running(prompt: &mut Prompt) -> Vec<String> {
        prompt.workers().map(|run| run.view().id.clone()).collect()
    }

    // Run the next task to `state`, having changed `file`.
    fn run_next(prompt: &mut Prompt, state: State, file: &str) {
        let (id, _) = prompt.next_task(|_| true).unwrap();
        let run = prompt.worker(&id).unwrap();
        run.sent();
        run.done(Report {
            summary: format!("made {file}"),
            decisions: vec!["warm light".into()],
            unsolved: vec![format!("{file} is dim")],
        });
        match state {
            State::Done => {
                run.fold(Activity::TurnEnded { error: None });
                run.checked(Ok(()));
            }
            State::Failed => run.failed("the check still fails".into()),
            _ => run.stopped(),
        }
        let file = FileChange {
            path: file.into(),
            change: Change::Added,
        };
        run.finish(vec![file], &[]);
        prompt.task_over(&id, Vec::new());
    }

    #[test]
    fn the_first_plan_of_a_new_application_is_sent_back_once_for_a_title() {
        let asked = || {
            let mut prompt = Prompt::new("1".into(), String::new(), "pong".into(), 1).for_new(true);
            prompt.planning();
            prompt
        };
        let plan = |title: Option<&str>| Plan {
            tasks: vec![Task::default()],
            title: title.map(str::to_string),
            ..Plan::default()
        };
        for untitled in [None, Some(" "), Some("!")] {
            let mut prompt = asked();
            let refused = prompt.planned(plan(untitled)).unwrap_err();
            assert!(refused.contains("`title`"), "{refused}");
            assert_eq!(prompt.planned(plan(None)), Ok(()));
        }
        assert_eq!(asked().planned(plan(Some("Pong"))), Ok(()));
        // One with no task makes nothing to name, and one made has its name.
        assert_eq!(asked().planned(Plan::default()), Ok(()));
        let mut named = asked();
        named.named("pong.jsonl".into(), String::new());
        assert_eq!(named.planned(plan(None)), Ok(()));
        let view = named.view();
        assert!(view.new && view.app.as_deref() == Some("pong.jsonl"));
    }

    #[test]
    fn it_plans_then_runs_its_tasks_in_order_and_sums_them_up() {
        let mut prompt = prompt();
        assert_eq!(prompt.view().state, State::Planning);
        prompt.take_tasks(vec![task("Market"), task("Lamps")]);
        prompt.coordinator.idle();
        let view = prompt.view();
        assert_eq!(view.tasks.len(), 2);
        assert!(view.tasks.iter().all(|t| t.state == State::Pending));
        assert_eq!(view.tasks[1].id, "7.2");
        run_next(&mut prompt, State::Done, "assets/areas/market/market.jsonl");
        assert_eq!(prompt.earlier()[0].title, "Market");
        let later: Vec<&str> = prompt.later().map(|t| t.title.as_str()).collect();
        assert_eq!(later, ["Lamps"]);
        run_next(&mut prompt, State::Done, "assets/areas/lamps/lamps.jsonl");
        prompt.finished();
        prompt.close(9, true);
        let view = prompt.view();
        assert_eq!(view.state, State::Done);
        assert_eq!(
            view.summary.as_deref(),
            Some(
                "Market: made assets/areas/market/market.jsonl\nLamps: made assets/areas/lamps/lamps.jsonl"
            )
        );
        assert_eq!(view.decisions, ["warm light"]);
        assert_eq!(view.files.len(), 2);
        assert!(view.undoable);
    }

    #[test]
    fn tasks_with_nothing_between_them_run_at_once_and_others_wait() {
        let mut prompt = prompt();
        let mut road = task("Road");
        road.after = vec![1];
        prompt.take_tasks(vec![task("Market"), task("Lamps"), road]);
        prompt.coordinator.idle();
        assert_eq!(prompt.next_task(|_| true).unwrap().0, "7.1");
        assert_eq!(prompt.next_task(|_| true).unwrap().0, "7.2");
        assert!(
            prompt.next_task(|_| true).is_none(),
            "the road waits for the market"
        );
        assert_eq!(running(&mut prompt), ["7.1", "7.2"]);
        for id in ["7.1", "7.2"] {
            prompt.worker(id).unwrap().sent();
        }
        prompt.worker("7.2").unwrap().checking();
        assert_eq!(prompt.view().state, State::Working, "one still works");
        let run = prompt.worker("7.1").unwrap();
        run.done(Report::default());
        run.fold(Activity::TurnEnded { error: None });
        run.checked(Ok(()));
        run.finish(Vec::new(), &[]);
        prompt.task_over("7.1", Vec::new());
        assert_eq!(prompt.view().state, State::Checking);
        assert_eq!(prompt.next_task(|_| true).unwrap().0, "7.3");
        assert_eq!(running(&mut prompt), ["7.2", "7.3"]);
    }

    #[test]
    fn a_task_is_told_what_those_it_waited_for_decided_and_who_works_beside_it() {
        let mut prompt = prompt();
        let mut road = task("Road");
        road.after = vec![2];
        let mut gate = task("Gate");
        gate.after = vec![3];
        gate.files = vec!["app.jsonl".into()];
        prompt.take_tasks(vec![task("Market"), task("Lamps"), road, gate]);
        run_next(&mut prompt, State::Done, "a.jsonl");
        run_next(&mut prompt, State::Done, "b.jsonl");
        let (id, _) = prompt.next_task(|_| true).unwrap();
        let earlier = prompt.earlier_for(&id);
        assert!(earlier[0].decisions.is_empty(), "it waited for the lamps");
        assert_eq!(earlier[1].decisions, ["warm light"]);
        assert_eq!(earlier[0].unsolved, ["a.jsonl is dim"]);
        let tree = concinnity_testing::TempTree::new();
        let at = Layout::of(tree.path()).unwrap();
        let beside = |id: &str| -> Vec<(String, Vec<String>, bool)> {
            let tasks = prompt.beside(id, &at).into_iter();
            tasks.map(|b| (b.title, b.writes, b.running)).collect()
        };
        let gate = (
            "Gate".to_string(),
            vec![
                "assets/areas/gate (new)".to_string(),
                "app.jsonl".to_string(),
            ],
            false,
        );
        assert_eq!(beside(&id), [gate]);
        assert_eq!(beside("7.4")[0], ("Road".to_string(), Vec::new(), true));
    }

    #[test]
    fn a_task_planned_again_is_told_what_the_earlier_plans_tasks_decided() {
        let mut prompt = prompt();
        prompt.take_tasks(vec![task("Market"), task("Lamps")]);
        run_next(&mut prompt, State::Done, "a.jsonl");
        run_next(&mut prompt, State::Failed, "b.jsonl");
        prompt.take_tasks(vec![task("Lamps"), task("Road")]);
        run_next(&mut prompt, State::Done, "c.jsonl");
        let (id, _) = prompt.next_task(|_| true).unwrap();
        let earlier = prompt.earlier_for(&id);
        assert_eq!(earlier.len(), 2, "the failed task is left out");
        assert_eq!(earlier[0].decisions, ["warm light"]);
        assert!(earlier[1].decisions.is_empty(), "its own plan's, unnamed");
        assert_eq!(prompt.briefs().len(), 4, "a replaced task's is kept too");
    }

    #[test]
    fn only_a_look_its_own_plan_gave_is_kept_with_it() {
        let mut prompt = prompt().looking(Some("Noon.".into()));
        prompt.directed(None, false);
        assert_eq!(prompt.direction(), Some("Noon."));
        assert!(!prompt.redirected());
        assert_eq!(prompt.view().direction, None, "it is another prompt's");
        prompt.directed(Some("Night.".into()), false);
        assert_eq!(prompt.direction(), Some("Night."));
        assert!(prompt.redirected());
        assert_eq!(prompt.view().direction.as_deref(), Some("Night."));
    }

    #[test]
    fn a_task_waiting_for_a_failed_one_never_starts() {
        let mut prompt = prompt();
        let mut road = task("Road");
        road.after = vec![1];
        prompt.take_tasks(vec![task("Market"), road]);
        run_next(&mut prompt, State::Failed, "a.jsonl");
        assert!(prompt.next_task(|_| true).is_none());
        let later: Vec<&str> = prompt.later().map(|task| task.title.as_str()).collect();
        assert_eq!(later, ["Road"]);
    }

    #[test]
    fn a_polish_task_follows_the_plans_tasks_holding_what_they_held() {
        let mut prompt = prompt();
        prompt.directed(Some("Warm dusk.".into()), true);
        prompt.take_tasks(vec![task("Market"), task("Lamps")]);
        assert!(!prompt.view().tasks.iter().any(|task| task.polish));
        for area in ["market", "lamps"] {
            let (id, task) = prompt.next_task(|_| true).unwrap();
            let run = prompt.worker(&id).unwrap();
            let claim = Claim {
                areas: task.new_areas.iter().cloned().collect(),
                files: ["app.jsonl".to_string()].into(),
            };
            run.claimed(claim, Vec::new(), &[]);
            run.sent();
            run.done(Report {
                summary: format!("made the {area}"),
                decisions: vec![format!("{area} is warm")],
                ..Report::default()
            });
            run.fold(Activity::TurnEnded { error: None });
            run.checked(Ok(()));
            let file = FileChange {
                path: format!("assets/areas/{area}/{area}.jsonl"),
                change: Change::Added,
            };
            run.finish(vec![file], &[]);
            prompt.task_over(&id, Vec::new());
        }
        // The lamps' area has gone since.
        assert!(prompt.add_polish(|area| area == "market"));
        assert!(!prompt.add_polish(|_| true), "added once");
        assert_eq!(prompt.direction(), Some("Warm dusk."));
        let view = prompt.view();
        assert_eq!(
            (view.tasks[2].id.as_str(), view.tasks[2].polish),
            ("7.3", true)
        );
        let (id, task) = prompt.next_task(|_| true).unwrap();
        assert_eq!(task.title, "Polish");
        assert_eq!(
            (task.areas, task.files),
            (vec!["market".to_string()], vec!["app.jsonl".to_string()])
        );
        assert!(task.new_areas.is_empty());
        let decided: Vec<String> = prompt
            .earlier_for(&id)
            .into_iter()
            .flat_map(|task| task.decisions)
            .collect();
        assert_eq!(decided, ["market is warm", "lamps is warm"]);
        // One that fails is no failure of the prompt's.
        assert!(prompt.polishing().is_some());
        prompt
            .worker(&id)
            .unwrap()
            .failed("the check still fails".into());
        prompt.task_over(&id, Vec::new());
        assert!(prompt.failures().is_empty());
        prompt.finished();
        let view = prompt.view();
        assert_eq!(view.state, State::Done);
        assert_eq!(view.tasks[2].state, State::Failed);
        assert_eq!(
            view.summary.as_deref(),
            Some("Market: made the market\nLamps: made the lamps")
        );
    }

    #[test]
    fn no_polish_task_is_added_unasked_or_when_nothing_changed() {
        let mut prompt = prompt();
        prompt.take_tasks(vec![task("Market")]);
        run_next(&mut prompt, State::Done, "a.jsonl");
        assert!(!prompt.add_polish(|_| true), "the plan asked for none");
        // A later plan's silence leaves what an earlier one asked for.
        prompt.directed(Some("Warm dusk.".into()), true);
        prompt.directed(Some(" ".into()), false);
        assert_eq!(prompt.direction(), Some("Warm dusk."));
        assert!(prompt.polish_wanted());
        assert!(!prompt.add_polish(|_| true), "the task held nothing");
        let mut idle = self::prompt();
        idle.directed(None, true);
        idle.take_tasks(vec![task("Market")]);
        let (id, _) = idle.next_task(|_| true).unwrap();
        let run = idle.worker(&id).unwrap();
        run.claimed(
            Claim {
                areas: ["market".to_string()].into(),
                ..Claim::default()
            },
            Vec::new(),
            &[],
        );
        run.sent();
        run.fold(Activity::TurnEnded { error: None });
        run.checked(Ok(()));
        run.finish(Vec::new(), &[]);
        idle.task_over(&id, Vec::new());
        assert!(!idle.add_polish(|_| true), "no task changed a file");
    }

    #[test]
    fn one_task_keeps_its_own_summary() {
        let mut prompt = prompt();
        prompt.take_tasks(vec![task("Market")]);
        run_next(&mut prompt, State::Done, "a.jsonl");
        prompt.finished();
        assert_eq!(prompt.view().summary.as_deref(), Some("made a.jsonl"));
    }

    // How many plans the planner may make after a small fix that ended as
    // `ends` does: none when the fix finished, was stopped or cut short, as no
    // planner starts then; and whether its first is its first plan.
    fn after_fix(ends: &str) -> (u32, bool) {
        let mut prompt = prompt();
        prompt.take_fix(task("Brighter"));
        // Until it is handed back, it is the prompt's first plan.
        assert!(!prompt.first_plan() && !prompt.planner_first());
        let (id, _) = prompt.next_task(|_| true).unwrap();
        let run = prompt.worker(&id).unwrap();
        run.sent();
        match ends {
            "handed" => assert!(run.hand_back("a new area")),
            "failed" => run.failed("the check still fails".into()),
            "done" => {
                run.fold(Activity::TurnEnded { error: None });
                run.checked(Ok(()));
            }
            "stopped" => prompt.stop(),
            _ => {
                let view = prompt.view().cut_short();
                assert_eq!(view.state, State::Failed);
                assert!(view.tasks[0].fix == Some(Fix::Sent) && view.planner.is_none());
                return (0, false);
            }
        }
        prompt.task_over(&id, Vec::new());
        if !prompt.may_replan() || prompt.view().tasks[0].state != State::Failed {
            return (0, false);
        }
        let first = prompt.planner_first();
        let mut plans = 0;
        while prompt.may_replan() {
            prompt.take_tasks(vec![task("Lamps")]);
            assert!(!prompt.planner_first());
            plans += 1;
        }
        (plans, first)
    }

    // Only a fix its worker handed back is left out of the planner's plans;
    // one that failed on its own is the prompt's first plan, as any is.
    #[test]
    fn only_a_handed_fix_is_left_out_of_the_planners_plans() {
        assert_eq!(after_fix("handed"), (1 + REPLANS, true));
        assert_eq!(after_fix("failed"), (REPLANS, false));
        for ends in ["done", "stopped", "cut short"] {
            assert_eq!(after_fix(ends), (0, false), "{ends}");
        }
    }

    #[test]
    fn a_new_plan_skips_the_tasks_it_replaces_and_replans_run_out() {
        let mut prompt = prompt();
        prompt.take_tasks(vec![task("Market"), task("Lamps")]);
        run_next(&mut prompt, State::Failed, "a.jsonl");
        assert!(prompt.may_replan());
        assert!(prompt.earlier().is_empty(), "a failed task is not built on");
        prompt.take_tasks(vec![task("Stalls")]);
        let states: Vec<(String, State)> = prompt
            .view()
            .tasks
            .into_iter()
            .map(|t| (t.title, t.state))
            .collect();
        assert_eq!(
            states,
            [
                ("Market".to_string(), State::Failed),
                ("Lamps".to_string(), State::Skipped),
                ("Stalls".to_string(), State::Pending)
            ]
        );
        assert_eq!(prompt.view().tasks[2].id, "7.3");
        let plans: Vec<u32> = prompt.view().tasks.iter().map(|t| t.plan).collect();
        assert_eq!(
            plans,
            [1, 1, 2],
            "a skipped task keeps the plan it came from"
        );
        run_next(&mut prompt, State::Failed, "b.jsonl");
        let failed: Vec<&str> = prompt.failures().iter().map(|f| f.title.as_str()).collect();
        assert_eq!(failed, ["Market", "Stalls"], "failures of every plan");
        prompt.take_tasks(vec![task("Again")]);
        assert!(!prompt.may_replan(), "two replans at most");
    }

    #[test]
    fn a_question_from_either_agent_is_the_prompts() {
        let mut prompt = prompt();
        let question = || Question {
            question: "Which?".into(),
            choices: Vec::new(),
            issue: false,
        };
        prompt.ask(&Who::Coordinator, question());
        assert_eq!(prompt.view().state, State::Asking);
        assert!(prompt.coordinator.answered());
        prompt.coordinator.idle();
        prompt.take_tasks(vec![task("Market")]);
        prompt.next_task(|_| true);
        prompt.worker("7.1").unwrap().sent();
        assert_eq!(prompt.view().state, State::Working);
        prompt.ask(&Who::Worker("7.1".into()), question());
        assert_eq!(prompt.view().state, State::Asking);
        assert_eq!(prompt.asking().as_deref(), Some("7.1"));
    }

    #[test]
    fn a_plan_waits_for_the_answer_to_an_issue_its_planner_raised() {
        let mut prompt = prompt();
        prompt.planning();
        let question = |issue| Question {
            question: "Which?".into(),
            choices: Vec::new(),
            issue,
        };
        let end = |prompt: &mut Prompt| {
            let planner = prompt.planner().unwrap();
            planner.fold(Activity::TurnEnded { error: None });
        };
        prompt.ask(&Who::Planner, question(false));
        assert!(!prompt.issue_open());
        assert_eq!(prompt.planned(Plan::default()), Ok(()));
        prompt.ask(&Who::Planner, question(true));
        assert!(prompt.take_plan().is_none(), "made before the issue");
        // Asked again without the mark, it is still the issue.
        prompt.ask(&Who::Planner, question(false));
        assert!(prompt.issue_open());
        assert!(prompt.planned(Plan::default()).is_err());
        // Answered while the turn that raised it goes on, which has not read
        // the answer.
        assert!(prompt.planner().unwrap().answered());
        assert!(!prompt.issue_open());
        assert!(prompt.planned(Plan::default()).is_err());
        end(&mut prompt);
        assert_eq!(prompt.planned(Plan::default()), Ok(()));
    }

    // A plain question and an issue, both answered in the turn that asked
    // them: the next turn reads only the first answer.
    #[test]
    fn a_plan_waits_until_every_answer_is_read() {
        let mut prompt = prompt();
        prompt.planning();
        for issue in [false, true] {
            let question = Question {
                question: "Which?".into(),
                choices: Vec::new(),
                issue,
            };
            prompt.ask(&Who::Planner, question);
            assert!(prompt.planner().unwrap().answered());
        }
        for _ in 0..2 {
            assert!(prompt.planned(Plan::default()).is_err());
            let planner = prompt.planner().unwrap();
            planner.fold(Activity::TurnEnded { error: None });
        }
        assert_eq!(prompt.planned(Plan::default()), Ok(()));
    }

    // The coordinator's choice waits for its answers as a plan does, and
    // the planner is no one until the prompt is passed to it.
    #[test]
    fn the_coordinator_sends_the_prompt_on_once_its_answers_are_read() {
        let mut prompt = prompt();
        assert_eq!(
            prompt.planned(Plan::default()),
            Err("no planner is running".into())
        );
        prompt.ask(
            &Who::Coordinator,
            Question {
                question: "Which?".into(),
                choices: Vec::new(),
                issue: false,
            },
        );
        assert!(prompt.coordinator.answered());
        assert!(prompt.routed(Route::Planner(None)).is_err());
        prompt.coordinator.fold(Activity::TurnEnded { error: None });
        assert_eq!(prompt.routed(Route::Reply("Hi.".into())), Ok(()));
        assert!(matches!(prompt.take_route(), Some(Route::Reply(text)) if text == "Hi."));
        assert!(prompt.take_route().is_none());
        prompt.planning();
        assert_eq!(prompt.planner_id(), Some("7.plan"));
        assert_eq!(prompt.view().planner.unwrap().title, "Planner");
    }

    #[test]
    fn the_question_that_waited_longest_is_shown_until_it_is_answered() {
        let mut prompt = prompt();
        let question = || Question {
            question: "Which?".into(),
            choices: Vec::new(),
            issue: false,
        };
        let worker = |id: &str| Who::Worker(id.into());
        prompt.take_tasks(vec![task("Lamps"), task("Stalls")]);
        for id in ["7.1", "7.2"] {
            prompt.next_task(|_| true);
            prompt.worker(id).unwrap().sent();
        }
        prompt.ask(&worker("7.2"), question());
        // Neither a task listed before it nor the coordinator takes its place.
        prompt.ask(&worker("7.1"), question());
        prompt.ask(&Who::Coordinator, question());
        prompt.ask(&worker("7.2"), question());
        assert_eq!(prompt.view().asker.as_deref(), Some("7.2"));
        assert!(prompt.worker("7.2").unwrap().answered());
        assert_eq!(prompt.view().asker.as_deref(), Some("7.1"));
        // One that asks again waits behind the others.
        prompt.ask(&worker("7.2"), question());
        prompt.worker("7.1").unwrap().stopped();
        assert_eq!(prompt.view().asker.as_deref(), Some("7"));
        assert!(prompt.coordinator.answered());
        assert_eq!(prompt.view().asker.as_deref(), Some("7.2"));
    }

    #[test]
    fn a_stop_skips_what_is_left_and_keeps_what_ran() {
        let mut prompt = prompt();
        prompt.take_tasks(vec![task("Market"), task("Lamps"), task("Road")]);
        run_next(&mut prompt, State::Done, "a.jsonl");
        prompt.next_task(|_| true);
        prompt.stop();
        assert_eq!(prompt.worker("7.2").unwrap().state(), State::Stopped);
        prompt.task_over("7.2", Vec::new());
        prompt.close(3, true);
        let view = prompt.view();
        assert_eq!(view.state, State::Stopped);
        let states: Vec<State> = view.tasks.iter().map(|t| t.state).collect();
        assert_eq!(states, [State::Done, State::Stopped, State::Skipped]);
        assert_eq!(view.files.len(), 1);
    }

    #[test]
    fn a_failed_prompt_fails_its_running_task_and_skips_the_rest() {
        let mut prompt = prompt();
        prompt.take_tasks(vec![task("Market"), task("Lamps")]);
        prompt.next_task(|_| true);
        prompt.fail("the prompt reached its token limit".into());
        let view = prompt.view();
        assert_eq!(view.state, State::Failed);
        assert_eq!(view.tasks[0].state, State::Failed);
        assert_eq!(view.tasks[1].state, State::Skipped);
        assert!(!prompt.may_replan());
    }

    #[test]
    fn its_spend_adds_up_every_agent() {
        let mut prompt = prompt();
        prompt.coordinator.fold(Activity::Spend { tokens: 250 });
        prompt.take_tasks(vec![task("Market")]);
        prompt.next_task(|_| true);
        prompt
            .worker("7.1")
            .unwrap()
            .fold(Activity::Spend { tokens: 500 });
        assert_eq!(prompt.view().spend.tokens, 750);
        assert_eq!(prompt.spent(), 750);
    }

    #[test]
    fn an_older_record_without_tasks_still_reads() {
        let old = r#"{"id":"3","folder":"/p","prompt":"add","state":"done","rev":4,"started":1,
            "ended":2,"steps":["Writing a.jsonl"],"said":null,"asked":null,
            "spend":{"tokens":100},"summary":"Added.","decisions":[],
            "files":[],"error":null,"undoable":true,"claim":{"areas":[],"files":[]}}"#;
        let view: RunView = serde_json::from_str(old).unwrap();
        assert!(view.coordinator.is_none() && view.tasks.is_empty());
        assert_eq!(view.summary.as_deref(), Some("Added."));
    }
}
