//! The page's prompt: one at a time, run in a project folder the server
//! knows, from the prompt to its end. A coordinator agent plans the prompt's
//! tasks; the server runs them one at a time, each with a worker agent of its
//! own, and starts a coordinator again only when a task fails. The agents
//! are programs the server starts, feeds and stops, and each reaches the
//! server's tools for its role alone. The user sees each task, its steps, the
//! questions, the spend and how it ended, and can stop the prompt or undo what
//! it changed.
//!
//! A task holds the areas and files its plan gives it, granted as it starts;
//! the server answers each write from that claim.
//!
//!   adapter  the agent program's protocol
//!   area     the folders of the world a task writes
//!   plan     the coordinator's plan, checked whole
//!   claim    what each live task holds
//!   check    the server's check and cook, and who each problem goes to
//!   look     a worker's pictures of its own work
//!   sessions the host's sessions, as a look and a preview reach them
//!   locate   finding the program and whether it is signed in
//!   process  the running program
//!   prompt   a prompt's state, as the page sees it
//!   run      one agent's state
//!   runner   a prompt on its own thread
//!   brief    what each agent is told
//!   outline  the project as the coordinator is first shown it
//!   scope    what an agent may write
//!   stage    the small world a task is previewed on
//!   journal  undo, by the files' contents
//!   history  a project's past prompts and decisions
//!   tools    the tools each role is offered

mod adapter;
mod area;
mod brief;
mod check;
mod claim;
mod history;
mod journal;
mod locate;
mod look;
mod outline;
mod plan;
mod process;
pub(in crate::api) mod prompt;
mod run;
mod runner;
mod scope;
pub(in crate::api) mod sessions;
mod stage;
pub(crate) mod tools;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use serde::Deserialize;
use serde_json::{Value, json};

use super::console::config::LiveConfig;
use super::feed::{Event, Feed, now};
use super::host::projects::Projects;
use super::transport::server::Server;
use crate::command::WebRole;
use adapter::{Adapter, Claude};
use claim::{Ask, Claim, Claims};
use history::{History, project_dir};
use journal::Journal;
use look::{Look, Looker, Looks, View};
use prompt::{Prompt, RunView};
use run::{State, TaskView};
use runner::{Context, Passes, Routing, RunEvent};
use scope::Scope;
use sessions::Sessions;
use tools::{AgentCalls, Role, Runs, Told};

/// The path the agent reaches its tools at.
pub(in crate::api) const AGENT_PATH: &str = "/agent";

// How many past runs the page is shown.
const LISTED: usize = 20;

// Why a prompt or an undo waits while files are uploaded.
const UPLOADING: &str = "files are being added to a project; try again once they are in";

// The folder, in a project's, of the files the live run's agent started with.
const RUN_FILES: &str = "run";

// How long a claim waits for its run to grant it, which a cook can hold up.
const CLAIM_WAIT: Duration = Duration::from_mins(20);

/// The page's prompt: the live run, and the projects' past ones.
#[derive(Clone)]
pub(in crate::api) struct Agents(Arc<Shared>);

struct Shared {
    feed: Feed,
    config: Arc<LiveConfig>,
    projects: Projects,
    // Where the agent reaches its tools.
    tools_url: String,
    // Where each project's runs are kept, `None` when this machine has no
    // per-user folder.
    store: Option<PathBuf>,
    finder: Finder,
    live: Mutex<Option<Live>>,
    claims: Claims,
    // Whether an upload is landing now. Changed and read with `live` held, so
    // an upload never overlaps a run, an undo or another upload.
    upload: AtomicBool,
    last_id: AtomicU64,
    sessions: Sessions,
    looks: Looks,
    // The live run's cook, ended with the server.
    cooking: Arc<check::Cooking>,
}

// How the agent program is found and asked whether it is signed in.
#[derive(Clone, Copy)]
struct Finder {
    find: fn(Option<&Path>) -> Option<locate::Found>,
    login: fn(&Path) -> locate::Login,
}

impl Finder {
    const REAL: Self = Self {
        find: |configured| {
            let home = std::env::home_dir();
            locate::first(
                locate::candidates(configured, home.as_deref()),
                locate::version,
            )
        },
        login: locate::login,
    };
}

// The prompt going on now.
struct Live {
    id: String,
    folder: PathBuf,
    // Set when the user stops it, which a cook it is waiting on reads.
    stopping: Arc<AtomicBool>,
    // What its live agents present: a token for each, made as it starts and
    // gone once it ends.
    passes: Arc<Mutex<Passes>>,
    events: Sender<RunEvent>,
    view: Arc<Mutex<RunView>>,
}

impl Agents {
    /// Runs in `projects`, telling `feed`, whose agents reach their tools on
    /// the server's `port`, are kept in `store` and are seen in `sessions`.
    pub(in crate::api) fn new(
        feed: Feed,
        config: Arc<LiveConfig>,
        projects: Projects,
        port: u16,
        store: Option<PathBuf>,
        sessions: Sessions,
    ) -> Self {
        Self(Arc::new(Shared {
            feed,
            config,
            projects,
            tools_url: format!("http://127.0.0.1:{port}{AGENT_PATH}"),
            store,
            finder: Finder::REAL,
            live: Mutex::new(None),
            claims: Claims::default(),
            upload: AtomicBool::new(false),
            last_id: AtomicU64::new(0),
            sessions,
            looks: Looks::default(),
            cooking: Arc::default(),
        }))
    }

    /// The server is stopping: stop the live run, and end its cook now, which
    /// would outlive the server otherwise. The agent's own process ends with
    /// the server, as its guard has it.
    pub(in crate::api) fn end(&self) {
        if let Some(live) = self.live().as_ref() {
            live.stopping.store(true, Ordering::Relaxed);
        }
        self.0.cooking.end();
    }

    /// The server the live prompt's agent of `role` reaches its tools
    /// through.
    pub(in crate::api) fn tools(&self, role: Role) -> Server<AgentCalls<Self>> {
        Server::new(
            tools::list(role),
            AgentCalls {
                runs: self.clone(),
                role,
            },
        )
    }

    /// Whose `token` is: the live prompt's coordinator's or its worker's,
    /// while that agent runs.
    pub(in crate::api) fn admits(&self, token: &str) -> Option<Role> {
        let live = self.live();
        lock(&live.as_ref()?.passes).admits(token)
    }

    /// Let an upload land, unless a prompt's run or another upload is going
    /// on, which it would race on the application's file; while the returned
    /// guard lives, no run starts, no undo runs and no other upload lands.
    ///
    /// # Errors
    ///
    /// Why the upload must wait.
    pub(in crate::api) fn uploading(&self) -> Result<Uploading, &'static str> {
        let live = self.live();
        if live.is_some() {
            return Err("a prompt is running; upload once it ends");
        }
        if self.uploads_landing() {
            return Err("another file is being added; try again once it is in");
        }
        self.0.upload.store(true, Ordering::Relaxed);
        drop(live);
        Ok(Uploading(self.clone()))
    }

    // Whether an upload is landing now; read with `live` held.
    fn uploads_landing(&self) -> bool {
        self.0.upload.load(Ordering::Relaxed)
    }

    /// The page's `agent/` methods.
    pub(in crate::api) fn answer(
        &self,
        method: &str,
        params: &Value,
    ) -> Option<Result<Value, String>> {
        Some(match method {
            "agent/status" => self.status(params),
            "agent/prompt" => self.prompt(params),
            "agent/answer" => self.reply(params),
            "agent/stop" => self.stop(params),
            "agent/undo" => self.undo(params),
            "agent/preview" => self.preview(params),
            _ => return None,
        })
    }

    fn status(&self, params: &Value) -> Result<Value, String> {
        #[derive(Deserialize)]
        struct Asked {
            folder: Option<String>,
        }
        let asked: Asked = parse(params)?;
        let config = self.0.config.current();
        let found = (self.0.finder.find)(config.claude_path.as_deref());
        let login = found
            .as_ref()
            .map(|found| (self.0.finder.login)(&found.path));
        let folder = asked.folder.map(|folder| canonical(Path::new(&folder)));
        let live = self.live().as_ref().map(|live| lock(&live.view).clone());
        let runs = match (&folder, &self.0.store) {
            (Some(folder), Some(store)) => listed(store, folder, live.as_ref()),
            _ => Vec::new(),
        };
        Ok(json!({
            "agent": { "found": found, "login": login },
            "folder": folder,
            "live": live,
            "runs": runs,
        }))
    }

    fn prompt(&self, params: &Value) -> Result<Value, String> {
        #[derive(Deserialize)]
        struct Asked {
            folder: String,
            text: String,
        }
        let Asked { folder, text } = parse(params)?;
        let text = text.trim();
        if text.is_empty() {
            return Err("the prompt is empty".to_string());
        }
        let folder = self.project(&folder)?;
        if self.uploads_landing() {
            return Err(UPLOADING.to_string());
        }
        let store = self
            .0
            .store
            .clone()
            .ok_or("this machine has no per-user folder to keep runs in")?;
        let mut config = self.0.config.current();
        config.check_agent()?;
        let found = (self.0.finder.find)(config.claude_path.as_deref())
            .ok_or("Claude Code was not found: install it, or set where it is in Settings")?;
        match (self.0.finder.login)(&found.path) {
            locate::Login::In { .. } => {}
            locate::Login::Out => {
                return Err("Claude Code is not signed in: run `claude auth login`".to_string());
            }
            locate::Login::Unknown { why } => {
                return Err(format!("Claude Code's sign-in could not be read: {why}"));
            }
        }
        let mut live = self.live();
        if live.is_some() {
            return Err("a prompt is already running; stop it first".to_string());
        }
        if self.uploads_landing() {
            return Err(UPLOADING.to_string());
        }
        let dir = project_dir(&store, &folder);
        let history = History::at(dir.clone());
        let passes = Arc::new(Mutex::new(Passes::default()));
        let id = self.next_id().to_string();
        let decisions = history.decisions();
        let scope = Scope::of(&folder);
        let stopping = Arc::new(AtomicBool::new(false));
        let grant = {
            let agents = self.clone();
            let (folder, scope) = (folder.clone(), scope.clone());
            Box::new(move |task: &str, ask: &Ask| agents.0.claims.grant(&folder, task, ask, &scope))
        };
        let release = {
            let agents = self.clone();
            Box::new(move |task: &str| {
                agents.0.claims.release(task);
                agents.0.looks.release(task, &agents.0.sessions);
            })
        };
        let cn = std::env::current_exe().map_err(|e| format!("cn could not find itself: {e}"))?;
        let context = Context {
            program: found.path,
            adapter: |folder| -> Box<dyn Adapter> { Box::new(Claude::new(folder)) },
            folder: folder.clone(),
            scope,
            tools_url: self.0.tools_url.clone(),
            passes: Arc::clone(&passes),
            budget_usd: config.agent_budget_usd,
            model: config.agent_model,
            coordinator_system: {
                let skill = crate::command::web_skill(WebRole::Coordinator);
                let (decisions, recent) = (decisions.clone(), history.recent(brief::RECENT));
                let folder = folder.clone();
                Box::new(move || {
                    brief::coordinator(&skill, &decisions, &recent, &outline::outline(&folder))
                })
            },
            worker_system: brief::system(
                &crate::command::web_skill(WebRole::Worker),
                &decisions,
                &[],
            ),
            files: dir.join(RUN_FILES),
            journal: Journal::at(dir),
            history,
            cook: {
                let cooking = Arc::clone(&self.0.cooking);
                Box::new(move |root: &Path, stop: &AtomicBool| {
                    check::cook(&cn, root, stop, &cooking)
                })
            },
            grant,
            release,
            pages: tools::pages,
            stopping: Arc::clone(&stopping),
        };
        let run = Prompt::new(
            id.clone(),
            folder.to_string_lossy().into_owned(),
            text.to_string(),
            now(),
        );
        let view = Arc::new(Mutex::new(run.view()));
        let (events, received) = channel();
        let sender = events.clone();
        let agents = self.clone();
        let shared = Arc::clone(&view);
        let ended = id.clone();
        std::thread::Builder::new()
            .name("agent-run".to_string())
            .spawn(move || {
                let publish = |view: &RunView| {
                    *lock(&shared) = view.clone();
                    agents.0.feed.publish(&Event::Agent(view));
                };
                runner::drive(run, context, &received, &sender, &publish);
                agents.ended(&ended);
            })
            .map_err(|e| format!("the run could not start: {e}"))?;
        *live = Some(Live {
            id: id.clone(),
            folder,
            stopping,
            passes,
            events,
            view,
        });
        Ok(json!({ "run": id }))
    }

    fn reply(&self, params: &Value) -> Result<Value, String> {
        #[derive(Deserialize)]
        struct Asked {
            run: String,
            text: String,
        }
        let Asked { run, text } = parse(params)?;
        if text.trim().is_empty() {
            return Err("the answer is empty".to_string());
        }
        self.send(&run, RunEvent::Answer(text))?;
        Ok(json!({ "run": run }))
    }

    fn stop(&self, params: &Value) -> Result<Value, String> {
        #[derive(Deserialize)]
        struct Asked {
            run: String,
        }
        let Asked { run } = parse(params)?;
        if let Some(live) = self.live().as_ref().filter(|live| live.id == run) {
            live.stopping.store(true, Ordering::Relaxed);
        }
        self.send(&run, RunEvent::Stop)?;
        Ok(json!({ "run": run }))
    }

    fn undo(&self, params: &Value) -> Result<Value, String> {
        #[derive(Deserialize)]
        struct Asked {
            folder: String,
            run: String,
        }
        let Asked { folder, run } = parse(params)?;
        let folder = self.project(&folder)?;
        let store = self
            .0
            .store
            .as_ref()
            .ok_or("no runs are kept on this machine")?;
        // Held while undoing, so no run starts in the meantime.
        let live = self.live();
        if live.as_ref().is_some_and(|live| live.folder == folder) {
            return Err("a prompt is running in this project; stop it first".to_string());
        }
        if self.uploads_landing() {
            return Err(UPLOADING.to_string());
        }
        let dir = project_dir(store, &folder);
        let history = History::at(dir.clone());
        let kept = history.find(&run).ok_or("no such run")?;
        let restored = Journal::at(dir)
            .undo(&run, &folder)
            .map_err(|e| e.to_string())?;
        let mut undone = kept.undone();
        undone.note_previews(&folder);
        history.save(&undone, &folder).map_err(|e| e.to_string())?;
        self.0.feed.publish(&Event::Agent(&undone));
        drop(live);
        Ok(json!({ "run": run, "restored": restored }))
    }

    // Open the stage of one of a prompt's tasks for the user to fly around,
    // framed on what the task placed.
    fn preview(&self, params: &Value) -> Result<Value, String> {
        #[derive(Deserialize)]
        struct Asked {
            folder: String,
            prompt: String,
            task: String,
        }
        let Asked {
            folder,
            prompt,
            task,
        } = parse(params)?;
        let folder = self.project(&folder)?;
        let claim = self
            .run(&folder, &prompt)
            .and_then(|run| run.tasks.into_iter().find(|t| t.id == task))
            .ok_or("no such task")?
            .claim;
        let stage = stage::prepare(&folder, &claim)?;
        // What a worker looks through is the server's own to close.
        self.0.looks.give_way(&self.0.sessions)?;
        self.0.sessions.ask(
            "session-open",
            json!({ "project": folder, "file": stage.file, "play": true }),
        )?;
        if stage.alone {
            let framing = json!({ "names": stage.names, "yaw": 0.75, "pitch": -0.35 });
            if let Err(e) = self.0.sessions.ask("camera-frame", framing) {
                tracing::debug!("the preview keeps its own camera: {e}");
            }
        }
        Ok(json!({ "file": stage.file }))
    }

    // Prompt `id` of the project at `folder`, live or kept.
    fn run(&self, folder: &Path, id: &str) -> Option<RunView> {
        let live = self
            .live()
            .as_ref()
            .filter(|live| live.id == id && live.folder == folder)
            .map(|live| lock(&live.view).clone());
        live.or_else(|| History::at(project_dir(self.0.store.as_ref()?, folder)).find(id))
    }

    // The folder the page names, one the server knows.
    fn project(&self, folder: &str) -> Result<PathBuf, String> {
        let folder = Path::new(folder);
        if self.0.projects.admits(folder) {
            Ok(canonical(folder))
        } else {
            Err(format!(
                "{} is not a project the server knows",
                folder.display()
            ))
        }
    }

    // The task running now: its project, its view, and the flag a stop sets.
    fn running(&self) -> Option<(PathBuf, TaskView, Arc<AtomicBool>)> {
        let live = self.live();
        let live = live.as_ref()?;
        let view = lock(&live.view);
        let task = view
            .tasks
            .iter()
            .find(|t| t.state != State::Pending && !t.state.is_over())?;
        Some((
            live.folder.clone(),
            task.clone(),
            Arc::clone(&live.stopping),
        ))
    }

    fn send(&self, run: &str, event: RunEvent) -> Result<(), String> {
        let live = self.live();
        let live = live
            .as_ref()
            .filter(|live| live.id == run)
            .ok_or("that run is not running")?;
        live.events
            .send(event)
            .map_err(|_| "that run has ended".to_string())
    }

    // Prompt `id` ended: it is no longer live, and its tasks let go of their
    // claims.
    fn ended(&self, id: &str) {
        let mut live = self.live();
        self.0.claims.release_prompt(id);
        if live.as_ref().is_some_and(|live| live.id == id) {
            *live = None;
        }
    }

    // A run number after the last, from the clock so numbers grow across
    // server starts.
    fn next_id(&self) -> u64 {
        let now = now();
        let mut last = self.0.last_id.load(Ordering::Relaxed);
        loop {
            let next = now.max(last + 1);
            match self
                .0
                .last_id
                .compare_exchange(last, next, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => return next,
                Err(seen) => last = seen,
            }
        }
    }

    fn live(&self) -> MutexGuard<'_, Option<Live>> {
        lock(&self.0.live)
    }
}

/// An upload landing: no prompt's run starts and no undo runs until it is
/// dropped.
pub(in crate::api) struct Uploading(Agents);

impl Drop for Uploading {
    fn drop(&mut self) {
        let live = self.0.live();
        self.0.0.upload.store(false, Ordering::Relaxed);
        drop(live);
    }
}

impl Runs for Agents {
    fn folder(&self) -> Option<PathBuf> {
        self.live().as_ref().map(|live| live.folder.clone())
    }

    fn tell(&self, role: Role, told: Told) -> bool {
        self.live()
            .as_ref()
            .is_some_and(|live| live.events.send(RunEvent::Told(role, told)).is_ok())
    }

    fn routing(&self) -> Option<Routing> {
        let (reply, answer) = channel();
        let events = self.live().as_ref().map(|live| live.events.clone())?;
        events.send(RunEvent::Routing { reply }).ok()?;
        answer.recv_timeout(CLAIM_WAIT).ok()
    }

    fn checked(&self) {
        if let Some((folder, task, _)) = self.running()
            && let Err(e) = stage::refresh(&folder, &task.claim)
        {
            tracing::warn!("the preview could not be brought up to date: {e}");
        }
    }

    fn look(&self, views: &[View]) -> Result<Look, String> {
        let (folder, task, stopping) = self.running().ok_or("no task is running")?;
        Looker {
            sessions: &self.0.sessions,
            looks: &self.0.looks,
            root: &folder,
            task: &task.id,
            stopping: &stopping,
            wait: look::WAIT,
        }
        .look(&task.claim, views)
    }

    // The prompt grants it, between its other events, and so hears of it
    // before the agent does: the writes the agent makes next are answered
    // from it.
    fn claim(&self, ask: &Ask) -> Result<Claim, String> {
        let (reply, answer) = channel();
        let events = self
            .live()
            .as_ref()
            .map(|live| live.events.clone())
            .ok_or("no run is live")?;
        events
            .send(RunEvent::Claim {
                ask: ask.clone(),
                reply,
            })
            .map_err(|_| "that run has ended".to_string())?;
        answer
            .recv_timeout(CLAIM_WAIT)
            .map_err(|_| "the run did not answer the claim".to_string())?
    }
}

// The latest runs of the project at `folder` kept in `store`, but for the
// `live` one, each undoable while its record is kept.
fn listed(store: &Path, folder: &Path, live: Option<&RunView>) -> Vec<RunView> {
    let dir = project_dir(store, folder);
    let journal = Journal::at(dir.clone());
    History::at(dir)
        .recent(LISTED)
        .into_iter()
        // The live prompt, kept as it goes, is shown as it is now instead.
        .filter(|run| live.is_none_or(|live| live.id != run.id))
        .map(|mut run| {
            run.undoable = run.undoable && journal.has(&run.id);
            run.note_previews(folder);
            run
        })
        .collect()
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn canonical(folder: &Path) -> PathBuf {
    folder
        .canonicalize()
        .unwrap_or_else(|_| folder.to_path_buf())
}

fn parse<T: serde::de::DeserializeOwned>(params: &Value) -> Result<T, String> {
    serde_json::from_value(params.clone()).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use concinnity_testing::TempTree;

    use super::look::tests::FakeHost;
    use super::*;
    use crate::config::ToolConfig;

    struct Fixture {
        agents: Agents,
        project: TempTree,
        store: TempTree,
        feed: Feed,
        host: FakeHost,
    }

    // No agent program, so nothing is run.
    const NOWHERE: Finder = Finder {
        find: |_| None,
        login: |_| locate::Login::Out,
    };

    fn fixture() -> Fixture {
        let project = TempTree::new();
        let store = TempTree::new();
        let host = FakeHost::default();
        let feed = Feed::default();
        let projects = Projects::new([project.path().to_path_buf()]);
        let config = Arc::new(LiveConfig::new(ToolConfig::default(), None));
        let agents = Agents::new(
            feed.clone(),
            config,
            projects,
            8777,
            Some(store.path().to_path_buf()),
            host.sessions(),
        );
        let agents = Agents(Arc::new(Shared {
            finder: NOWHERE,
            ..Arc::into_inner(agents.0).unwrap()
        }));
        Fixture {
            agents,
            project,
            store,
            feed,
            host,
        }
    }

    fn call(agents: &Agents, method: &str, params: &Value) -> Result<Value, String> {
        agents.answer(method, params).expect(method)
    }

    // A finished run of the fixture's project that added `scene.jsonl`.
    fn ran(fixture: &Fixture) -> RunView {
        let folder = canonical(fixture.project.path());
        let dir = project_dir(fixture.store.path(), &folder);
        let journal = Journal::at(dir.clone());
        let scope = Scope::default();
        let before = journal.snapshot(&folder, &scope).unwrap();
        fixture.project.write("scene.jsonl", "[]\n");
        let after = journal.snapshot(&folder, &scope).unwrap();
        journal
            .record("7", &before, &after, &BTreeSet::new(), |_| true, &scope)
            .unwrap();
        let mut run = Prompt::new("7".into(), folder.to_string_lossy().into(), "add".into(), 1);
        run.answered("Added a scene.".into());
        run.close(2, true);
        History::at(dir).save(&run.view(), &folder).unwrap();
        run.view()
    }

    #[test]
    fn a_kept_run_is_listed_and_its_undo_puts_the_project_back() {
        let fixture = fixture();
        let folder = fixture.project.path().to_string_lossy().into_owned();
        ran(&fixture);
        let status = call(
            &fixture.agents,
            "agent/status",
            &json!({ "folder": folder }),
        )
        .unwrap();
        assert_eq!(status["runs"][0]["id"], "7");
        assert_eq!(status["runs"][0]["undoable"], true);
        assert!(status["live"].is_null());
        let subscription = fixture.feed.subscribe();
        let undone = call(
            &fixture.agents,
            "agent/undo",
            &json!({ "folder": folder, "run": "7" }),
        )
        .unwrap();
        assert_eq!(undone["restored"], json!(["scene.jsonl"]));
        assert!(!fixture.project.join("scene.jsonl").exists());
        let told: Value = serde_json::from_str(&subscription.events.try_recv().unwrap()).unwrap();
        assert_eq!(
            (told["kind"].clone(), told["state"].clone()),
            (json!("agent"), json!("undone"))
        );
        let status = call(
            &fixture.agents,
            "agent/status",
            &json!({ "folder": folder }),
        )
        .unwrap();
        assert_eq!(status["runs"][0]["state"], "undone");
        assert_eq!(status["runs"][0]["undoable"], false);
    }

    #[test]
    fn a_prompt_needs_text_and_a_project_the_server_knows() {
        let fixture = fixture();
        let folder = fixture.project.path().to_string_lossy().into_owned();
        let empty = call(
            &fixture.agents,
            "agent/prompt",
            &json!({ "folder": folder, "text": " " }),
        );
        assert_eq!(empty.unwrap_err(), "the prompt is empty");
        let elsewhere = TempTree::new();
        let unknown = call(
            &fixture.agents,
            "agent/prompt",
            &json!({ "folder": elsewhere.path(), "text": "add a lamp" }),
        );
        assert!(unknown.unwrap_err().contains("not a project"));
        let undo = call(
            &fixture.agents,
            "agent/undo",
            &json!({ "folder": elsewhere.path(), "run": "7" }),
        );
        assert!(undo.unwrap_err().contains("not a project"));
    }

    #[test]
    fn a_prompt_with_no_agent_program_says_where_to_set_it() {
        let fixture = fixture();
        let folder = fixture.project.path().to_string_lossy().into_owned();
        let refused = call(
            &fixture.agents,
            "agent/prompt",
            &json!({ "folder": folder, "text": "add a lamp" }),
        );
        assert!(refused.unwrap_err().contains("Settings"));
        let status = call(&fixture.agents, "agent/status", &json!({})).unwrap();
        assert!(status["agent"]["found"].is_null());
        assert!(status["runs"].as_array().unwrap().is_empty());
    }

    #[test]
    fn only_the_live_run_is_answered_stopped_or_admitted() {
        let fixture = fixture();
        let stop = call(&fixture.agents, "agent/stop", &json!({ "run": "7" }));
        assert_eq!(stop.unwrap_err(), "that run is not running");
        let answer = call(
            &fixture.agents,
            "agent/answer",
            &json!({ "run": "7", "text": "red" }),
        );
        assert_eq!(answer.unwrap_err(), "that run is not running");
        assert!(fixture.agents.admits("anything").is_none());
        assert!(fixture.agents.folder().is_none());
        assert!(fixture.agents.answer("agent/unknown", &json!({})).is_none());
    }

    #[test]
    fn a_prompt_or_an_undo_waits_while_an_upload_lands() {
        let fixture = fixture();
        let folder = fixture.project.path().to_string_lossy().into_owned();
        ran(&fixture);
        let upload = fixture.agents.uploading().unwrap();
        let prompt = call(
            &fixture.agents,
            "agent/prompt",
            &json!({ "folder": folder, "text": "add a lamp" }),
        );
        assert_eq!(prompt.unwrap_err(), UPLOADING);
        let undo = call(
            &fixture.agents,
            "agent/undo",
            &json!({ "folder": folder, "run": "7" }),
        );
        assert_eq!(undo.unwrap_err(), UPLOADING);
        assert_eq!(
            fixture.agents.uploading().err(),
            Some("another file is being added; try again once it is in")
        );
        drop(upload);
        let (events, _received) = channel();
        *fixture.agents.live() = Some(Live {
            id: "8".into(),
            folder: PathBuf::new(),
            stopping: Arc::default(),
            passes: Arc::default(),
            events,
            view: Arc::new(Mutex::new(
                Prompt::new("8".into(), String::new(), "add".into(), 1).view(),
            )),
        });
        assert!(fixture.agents.uploading().is_err());
        *fixture.agents.live() = None;
        let upload = fixture.agents.uploading().unwrap();
        assert!(fixture.agents.uploads_landing());
        drop(upload);
        assert!(!fixture.agents.uploads_landing());
        let undo = call(
            &fixture.agents,
            "agent/undo",
            &json!({ "folder": folder, "run": "7" }),
        );
        assert!(undo.is_ok(), "{undo:?}");
    }

    #[test]
    fn run_numbers_only_grow() {
        let fixture = fixture();
        let first = fixture.agents.next_id();
        let second = fixture.agents.next_id();
        assert!(second > first);
    }

    // Opens `task` of prompt `7` as the page does.
    fn open(fixture: &Fixture, task: &str) -> Result<Value, String> {
        let asked = json!({ "folder": fixture.project.path(), "prompt": "7", "task": task });
        call(&fixture.agents, "agent/preview", &asked)
    }

    #[test]
    fn a_kept_task_previews_its_area_until_the_area_is_gone() {
        let fixture = fixture();
        let folder = canonical(fixture.project.path());
        fixture.project.write(
            "areas/lamps/lamps.jsonl",
            "[\"Prop\",{\"$id\":\"lamps.post\"}]\n",
        );
        let mut run = ran(&fixture);
        let mut task = TaskView::pending("7.1".into(), "Lamps".into(), 1);
        task.claim.areas = BTreeSet::from(["lamps".to_string()]);
        task.claim.files = BTreeSet::from(["app.jsonl".to_string()]);
        run.tasks = vec![task, TaskView::pending("7.2".into(), "Sky".into(), 1)];
        let history = History::at(project_dir(fixture.store.path(), &folder));
        history.save(&run, &folder).unwrap();
        let shown = || -> Vec<bool> {
            let runs = listed(fixture.store.path(), &folder, None);
            runs[0].tasks.iter().map(|task| task.preview).collect()
        };
        assert_eq!(shown(), [true, false]);

        assert_eq!(
            open(&fixture, "7.1").unwrap()["file"],
            ".concinnity/preview/lamps.jsonl"
        );
        assert_eq!(fixture.host.take_calls(), ["session-open", "camera-frame"]);
        let taken = open(&fixture, "7.1").unwrap_err();
        assert!(taken.contains("already open"), "{taken}");
        assert!(fixture.host.is_open(), "the user's session is never closed");
        assert!(open(&fixture, "7.2").unwrap_err().contains("nothing"));
        assert_eq!(open(&fixture, "7.3").unwrap_err(), "no such task");

        std::fs::remove_dir_all(fixture.project.join("areas/lamps")).unwrap();
        assert_eq!(shown(), [false, false]);
        fixture
            .project
            .write("app.jsonl", "[\"AppConfig\",{\"name\":\"arena\"}]\n");
        assert!(open(&fixture, "7.1").unwrap_err().contains("nothing"));
    }

    // A stand-in for the agent program: it notes the token its tools take, and
    // as the coordinator ends its turn once its plan is in.
    #[cfg(unix)]
    const STAND_IN: &str = r#"#!/bin/sh
for arg in "$@"; do
  [ "$prev" = --mcp-config ] && config="$arg"
  prev="$arg"
done
case "$*" in *Read,Glob,Grep*) role=coordinator;; *) role=worker;; esac
grep -o 'Bearer [0-9a-f]*' "$config" | cut -c8- > STORE/token.part
mv STORE/token.part STORE/$role
read message
if [ $role = coordinator ]; then
  while [ ! -f STORE/planned ]; do sleep 0.05; done
  echo '{"type":"result","subtype":"success","is_error":false,"total_cost_usd":0.01}'
fi
while read more; do :; done
"#;

    #[cfg(unix)]
    #[test]
    fn a_worker_sees_its_work_and_the_session_closes_with_its_task() {
        use crate::api::transport::server::{Executor, Reply};
        use concinnity_testing::eventually;
        use std::os::unix::fs::PermissionsExt;

        let fixture = fixture();
        fixture
            .project
            .write("app.jsonl", "[\"AppConfig\",{\"name\":\"arena\"}]\n");
        let store = fixture.store.path().to_string_lossy().into_owned();
        let program = fixture
            .store
            .write("agent.sh", STAND_IN.replace("STORE", &store));
        std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
        let config = ToolConfig {
            claude_path: Some(program),
            ..ToolConfig::default()
        };
        let agents = Agents(Arc::new(Shared {
            config: Arc::new(LiveConfig::new(config, None)),
            finder: Finder {
                find: |path| {
                    Some(locate::Found {
                        path: path?.to_path_buf(),
                        version: "1".into(),
                    })
                },
                login: |_| locate::Login::In {
                    method: "test".into(),
                },
            },
            ..Arc::into_inner(fixture.agents.0).unwrap()
        }));
        // What `role`'s program calls with the token it was given.
        let called = |role: Role, tool: &str, arguments: Value| -> Value {
            let noted = fixture.store.join(role.name());
            eventually("the agent notes its token", || noted.exists().then_some(()));
            let token = std::fs::read_to_string(noted).unwrap();
            assert_eq!(agents.admits(token.trim()), Some(role));
            let (sender, answer) = channel();
            AgentCalls {
                runs: agents.clone(),
                role,
            }
            .call(
                tool,
                arguments.as_object().cloned().unwrap(),
                Reply::new(move |result| sender.send(result).unwrap()),
            );
            answer.recv().unwrap()
        };

        let asked = json!({ "folder": fixture.project.path(), "text": "lamps" });
        let run = call(&agents, "agent/prompt", &asked).unwrap()["run"].clone();
        let task = json!({ "title": "Lamps", "brief": "some", "new_areas": ["lamps"] });
        let planned = called(Role::Coordinator, "plan", json!({ "tasks": [task] }));
        assert_eq!(planned["isError"], false, "{planned}");
        fixture.store.write("planned", "");

        let look = called(Role::Worker, "look", json!({ "views": ["top"] }));
        assert_eq!(look["isError"], false, "{look}");
        assert_eq!(look["content"][0]["type"], "text");
        assert_eq!(look["content"][1]["mimeType"], "image/png");
        assert!(fixture.host.is_open());

        call(&agents, "agent/stop", &json!({ "run": run })).unwrap();
        eventually("the prompt ends", || {
            agents.folder().is_none().then_some(())
        });
        assert!(!fixture.host.is_open());
    }
}
