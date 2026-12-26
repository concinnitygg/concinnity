//! The page's prompt: one at a time, run in a project folder the server
//! knows, from the prompt to its end. A coordinator agent plans the prompt's
//! tasks; the server runs them, several at once where the plan lets it, each
//! with a worker agent of its own, and starts a coordinator again only when a
//! task fails. The agents are programs the server starts, feeds and stops, of
//! the provider the user picks, and each reaches the server's tools for its
//! role and task alone. The user sees each task, its steps, the questions, the
//! spend and how it ended, and can stop the prompt or undo what it changed.
//!
//! A task holds the areas and files its plan gives it, granted as it starts;
//! the server answers each write from that claim.
//!
//!   provider the agent programs, and each one's protocol
//!   area     the folders of the world a task writes
//!   plan     the coordinator's plan, checked whole
//!   claim    what each live task holds
//!   check    the server's check and cook, and who each problem goes to
//!   files    the server's file tools, for a program whose own are off
//!   look     a worker's pictures of its own work
//!   sessions the host's sessions, as a look and the page reach them
//!   locate   finding the program and whether it is signed in
//!   process  the running program
//!   prompt   a prompt's state, as the page sees it
//!   run      one agent's state
//!   runner   a prompt on its own thread
//!   brief    what each agent is told
//!   outline  the project as the coordinator is first shown it
//!   scope    what an agent may write
//!   stage    the small world a task's work is looked at on
//!   journal  undo, by the files' contents
//!   generated the files agents made, and for which application
//!   history  a project's past prompts and decisions
//!   tools    the tools each role is offered

mod area;
mod brief;
mod check;
mod claim;
mod files;
mod generated;
mod history;
mod journal;
pub(in crate::api) mod kept;
mod left;
mod locate;
mod look;
mod outline;
mod past;
mod plan;
mod problem;
mod process;
pub(in crate::api) mod prompt;
mod provider;
mod recover;
mod run;
mod runner;
mod scope;
pub(in crate::api) mod sessions;
mod stage;
pub(crate) mod tools;
mod used;

use std::ffi::OsStr;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use concinnity_host::store::links::stay_in;
use serde::Deserialize;
use serde_json::{Value, json};

use super::console::apps::forget_pictures;
use super::console::settings::LiveSettings;
use super::feed::{Event, Feed, now};
use super::host::projects::Projects;
use super::transport::server::Server;
use crate::authoring::named;
use crate::command::{WebRole, apps_under};
use crate::project::{assets_name, assets_of, within_assets};
use crate::settings::ToolSettings;
use check::Routing;
use claim::{Ask, Claim, Claims};
use history::{History, project_dir};
use journal::Journal;
use look::{Look, Looker, Looks, Play, View};
use past::Past;
use plan::Plan;
use prompt::{Prompt, RunView};
use provider::{Choice, Files, Offers, PROVIDERS, Provider};
use recover::Wait;
use run::TaskView;
use runner::{Context, Make, Pass, Passes, RunEvent};
use scope::Scope;
use sessions::Sessions;
use tools::{AgentCalls, Runs, Told};

pub(in crate::api) use area::area_of;
pub(in crate::api) use generated::{Files as MadeFiles, Generated, Made, leave_behind};
pub(in crate::api) use journal::{hash_file, hex};
pub(in crate::api) use problem::capped;

/// The path the agent reaches its tools at.
pub(in crate::api) const AGENT_PATH: &str = "/agent";

// How many past runs the page is shown.
const LISTED: usize = 20;

// Why a prompt or an undo waits while what a server that stopped left of
// the last prompt is still to be put back, for as long as `wait` says.
fn settling(wait: Wait) -> String {
    let when = match wait {
        Wait::Moment => "in a moment",
        Wait::Minute => "in about a minute",
    };
    format!(
        "the last prompt was cut short, and what it left is still being put back; try again {when}"
    )
}

// Why a prompt or an undo waits while files are uploaded.
const UPLOADING: &str = "files are being added to a project; try again once they are in";

// Why a change to a project waits while an app of it is exported.
const EXPORTING: &str =
    "an app in this project is being exported; try again once that ends, or cancel it";

// The folder, in a project's, of the files the live run's agent started with.
const RUN_FILES: &str = "run";

// Why no prompt runs on a machine with no per-user folder.
const NO_STORE: &str = "this machine has no per-user folder to keep runs in";

// How long a claim waits for its run to grant it, which a cook can hold up.
const CLAIM_WAIT: Duration = Duration::from_mins(20);

/// The page's prompt: the live run, and the projects' past ones.
#[derive(Clone)]
pub(in crate::api) struct Agents(Arc<Shared>);

struct Shared {
    feed: Feed,
    settings: Arc<LiveSettings>,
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
    // The project an export is reading now, held apart from changes to it in
    // the same way.
    export: Mutex<Option<PathBuf>>,
    last_id: AtomicU64,
    sessions: Sessions,
    looks: Looks,
    // The live run's cook, ended with the server.
    cooking: Arc<check::Cooking>,
}

// How a provider's program is found, and asked whether it is signed in and
// what it offers.
#[derive(Clone, Copy)]
struct Finder {
    find: fn(&Provider, Option<&Path>) -> Option<locate::Found>,
    login: fn(&Provider, &Path) -> locate::Login,
    offers: fn(&Provider, &Path) -> io::Result<Offers>,
}

impl Finder {
    const REAL: Self = Self {
        find: |provider, configured| {
            let home = std::env::home_dir();
            locate::first(
                locate::candidates(provider, configured, home.as_deref()),
                locate::version,
            )
        },
        login: |provider, path| (provider.login)(path),
        offers: |provider, path| (provider.offers)(path),
    };

    // Where each provider's program is, whether it is signed in and what it
    // offers, in the order of `PROVIDERS`, each asked on a thread of its own
    // since each answer may take a while.
    fn survey(self, settings: &ToolSettings) -> Vec<Surveyed> {
        std::thread::scope(|scope| {
            #[expect(
                clippy::needless_collect,
                reason = "each starts before any is waited on"
            )]
            let asked: Vec<_> = PROVIDERS
                .iter()
                .map(|provider| {
                    let path = settings.agent_settings(provider.id).path;
                    scope.spawn(move || self.one(provider, path.as_deref()))
                })
                .collect();
            asked
                .into_iter()
                .zip(PROVIDERS)
                .map(|(asked, provider)| {
                    asked.join().unwrap_or_else(|_| Surveyed {
                        provider,
                        found: None,
                        login: None,
                        offers: Offers::default(),
                    })
                })
                .collect()
        })
    }

    // What `provider`'s program is, at the `configured` path if there is one.
    // Its sign-in and its models are asked for at the same time.
    fn one(self, provider: &'static Provider, configured: Option<&Path>) -> Surveyed {
        let found = (self.find)(provider, configured);
        let (login, offers) = match &found {
            None => (None, Offers::default()),
            Some(found) => std::thread::scope(|scope| {
                let offers = scope.spawn(|| (self.offers)(provider, &found.path));
                let login = (self.login)(provider, &found.path);
                let offers = offers
                    .join()
                    .unwrap_or_else(|_| Err(io::Error::other("asking for them failed")))
                    .unwrap_or_else(|e| {
                        tracing::warn!("{}'s models could not be read: {e}", provider.name);
                        Offers::default()
                    });
                (Some(login), offers)
            }),
        };
        Surveyed {
            provider,
            found,
            login,
            offers,
        }
    }
}

// One provider's program, as the server found it.
struct Surveyed {
    provider: &'static Provider,
    found: Option<locate::Found>,
    login: Option<locate::Login>,
    // Empty when it could not say.
    offers: Offers,
}

impl Surveyed {
    fn ready(&self) -> bool {
        matches!(self.login, Some(locate::Login::In { .. }))
    }

    // What the page shows of it.
    fn shown(&self) -> Value {
        let provider = self.provider;
        json!({
            "id": provider.id,
            "name": provider.name,
            "setup": provider.setup,
            "offers": self.offers,
            "efforts": provider.efforts,
            "found": self.found,
            "login": self.login,
        })
    }
}

// The longest `starter` a prompt names.
const STARTER_CHARS: usize = 60;

// What a prompt is about, as it was asked.
#[derive(Clone, Copy, Default)]
struct Subject<'a> {
    // The file of the application it is about, as the project names it.
    app: Option<&'a str>,
    // Whether it asks for a new application.
    new: bool,
    // What the user picked to start that one from.
    starter: Option<&'a str>,
}

// What a prompt runs: the provider, its program, and the model and how it runs.
struct Picked {
    provider: &'static Provider,
    program: PathBuf,
    choice: Choice,
}

// The prompt going on now.
struct Live {
    id: String,
    // The project's folder.
    folder: PathBuf,
    // Its assets folder, where it really is: the folder its agents work in.
    assets: PathBuf,
    // What the project calls that folder.
    name: String,
    // Set when the user stops it, which a cook it is waiting on reads.
    stopping: Arc<AtomicBool>,
    // How its program's workers write the project's files.
    files: Files,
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
        settings: Arc<LiveSettings>,
        projects: Projects,
        port: u16,
        store: Option<PathBuf>,
        sessions: Sessions,
    ) -> Self {
        Self(Arc::new(Shared {
            feed,
            settings,
            projects,
            tools_url: format!("http://127.0.0.1:{port}{AGENT_PATH}"),
            store,
            finder: Finder::REAL,
            live: Mutex::new(None),
            claims: Claims::default(),
            upload: AtomicBool::new(false),
            export: Mutex::new(None),
            last_id: AtomicU64::new(0),
            sessions,
            looks: Looks::default(),
            cooking: Arc::default(),
        }))
    }

    /// The host's sessions, as the page reaches them.
    pub(in crate::api) fn sessions(&self) -> &Sessions {
        &self.0.sessions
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

    /// The server the live prompt's agent presenting `token` reaches its
    /// tools through, while that agent runs: the tools of its role, for its
    /// task.
    pub(in crate::api) fn tools(&self, token: &str) -> Option<Server<AgentCalls<Self>>> {
        let live = self.live();
        let live = live.as_ref()?;
        let pass = lock(&live.passes).admits(token)?;
        Some(Server::new(
            tools::list(pass.role, live.files),
            AgentCalls {
                runs: self.clone(),
                pass,
                files: live.files,
            },
        ))
    }

    /// Let an upload land, unless a prompt's run, an export or another upload is
    /// going on, which it would race on the application's file; while the returned
    /// guard lives, no run starts, no undo runs, no export starts and no other
    /// upload lands.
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
        if lock(&self.0.export).is_some() {
            return Err("an app is being exported; upload once that ends");
        }
        self.0.upload.store(true, Ordering::Relaxed);
        drop(live);
        Ok(Uploading(self.clone()))
    }

    /// Hold the project at `folder`, a canonical project folder, as it is while
    /// an app in it is exported: while the returned guard lives, no run starts
    /// there, no undo runs there, nothing the page does changes it and no
    /// upload lands. The server holds one at a time.
    ///
    /// # Errors
    ///
    /// Why the export must wait.
    pub(in crate::api) fn exporting(&self, folder: &Path) -> Result<Exporting, String> {
        let live = self.live();
        if live.as_ref().is_some_and(|live| live.folder == folder) {
            return Err("a prompt is running in this project; export once it ends".to_string());
        }
        self.held(folder)?;
        // What a run that was cut short left is put back first.
        if let Some(store) = &self.0.store
            && let Some(wait) = settle(store, folder)
        {
            return Err(settling(wait));
        }
        *lock(&self.0.export) = Some(folder.to_path_buf());
        drop(live);
        Ok(Exporting(self.clone()))
    }

    /// Make `change` to the project at `folder`, a canonical project folder,
    /// while no prompt runs there, no undo runs, no app in it is exported and no
    /// upload lands, so it races none of them on the project's files.
    ///
    /// # Errors
    ///
    /// Why the change must wait, or why `change` failed.
    pub(in crate::api) fn between_runs<T>(
        &self,
        folder: &Path,
        change: impl FnOnce() -> Result<T, String>,
    ) -> Result<T, String> {
        let live = self.live();
        if live.as_ref().is_some_and(|live| live.folder == folder) {
            return Err("a prompt is running in this project; stop it first".to_string());
        }
        self.held(folder)?;
        let changed = change();
        drop(live);
        changed
    }

    /// [`Self::between_runs`], once what a prompt that was cut short left is
    /// put back, so `change` neither takes that nor has it come back after.
    ///
    /// # Errors
    ///
    /// As [`Self::between_runs`], and while some of it is still to be put back.
    pub(in crate::api) fn between_settled_runs<T>(
        &self,
        folder: &Path,
        change: impl FnOnce() -> Result<T, String>,
    ) -> Result<T, String> {
        self.between_runs(folder, || {
            let left = self
                .0
                .store
                .as_ref()
                .and_then(|store| settle(store, folder));
            left.map_or_else(change, |wait| Err(settling(wait)))
        })
    }

    // Check that no upload is landing and nothing in the project at `folder` is
    // being exported, or say which is; read with `live` held.
    fn held(&self, folder: &Path) -> Result<(), &'static str> {
        if self.uploads_landing() {
            return Err(UPLOADING);
        }
        if lock(&self.0.export).as_deref() == Some(folder) {
            return Err(EXPORTING);
        }
        Ok(())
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
            "agent/dismiss" => self.dismiss(params),
            _ => return None,
        })
    }

    fn status(&self, params: &Value) -> Result<Value, String> {
        #[derive(Deserialize)]
        struct Asked {
            folder: Option<String>,
        }
        let asked: Asked = parse(params)?;
        let folder = asked.folder.map(|folder| canonical(Path::new(&folder)));
        // A problem with the settings is shown, not failed on, so the page
        // still lists the programs where it is fixed.
        let mut settings = self.0.settings.current();
        let problem = settings.check().err();
        let surveyed = self.0.finder.survey(&settings);
        let chosen = chosen(&surveyed, settings.agent.as_deref()).map(|s| s.provider.id);
        // Held while the runs are read, so no prompt starts while what a
        // server that stopped left is put back.
        let running = self.live();
        let live = running.as_ref().map(|live| lock(&live.view).clone());
        let runs = match (&folder, &self.0.store) {
            (Some(folder), Some(store)) => {
                // Not while a file is on its way in or an app is exported
                // either, as before a prompt or an undo.
                let idle = running.as_ref().is_none_or(|live| live.folder != *folder);
                if idle && self.held(folder).is_ok() {
                    settle(store, folder);
                }
                listed(store, folder, live.as_ref())
            }
            _ => Vec::new(),
        };
        drop(running);
        Ok(json!({
            "providers": surveyed.iter().map(Surveyed::shown).collect::<Vec<_>>(),
            "provider": chosen,
            "workers": settings.agent_workers,
            "problem": problem,
            "refusal": folder.as_deref().and_then(|folder| self.refusal(folder)),
            "folder": folder,
            "live": live,
            "runs": runs,
        }))
    }

    // Why no prompt can run in `folder`, whichever agent is picked, or none:
    // told to the page before one is sent, and checked again as one is.
    fn refusal(&self, folder: &Path) -> Option<String> {
        if self.0.store.is_none() {
            return Some(NO_STORE.to_string());
        }
        match folder.metadata() {
            Ok(meta) if !meta.is_dir() => Some(format!("{} is not a folder", folder.display())),
            // On Windows the flag on a folder says nothing of writing in it.
            Ok(meta) if cfg!(unix) && meta.permissions().readonly() => {
                Some(format!("{} is read-only", folder.display()))
            }
            Ok(_) => None,
            Err(e) => Some(format!("{} cannot be read: {e}", folder.display())),
        }
    }

    fn prompt(&self, params: &Value) -> Result<Value, String> {
        #[derive(Deserialize)]
        struct Asked {
            folder: String,
            // The file of the application the prompt is about, as the
            // project names it.
            app: Option<String>,
            // Whether it asks for a new application, which is started once
            // its first plan names it.
            #[serde(default)]
            new: bool,
            // What the user picked to start a new one from.
            starter: Option<String>,
            text: String,
            provider: Option<String>,
            #[serde(flatten)]
            choice: Choice,
        }
        let Asked {
            folder,
            app,
            new,
            starter,
            text,
            provider,
            choice,
        } = parse(params)?;
        let text = text.trim();
        if text.is_empty() {
            return Err("the prompt is empty".to_string());
        }
        if new && app.is_some() {
            return Err("a prompt for a new application names no `app`".to_string());
        }
        let starter = starter.as_deref().map(str::trim).filter(|s| !s.is_empty());
        if let Some(starter) = starter {
            if !new {
                return Err("a `starter` is for a prompt for a new application".to_string());
            }
            if starter.chars().count() > STARTER_CHARS || starter.contains(['\n', '\r']) {
                return Err(format!(
                    "a `starter` is one line of at most {STARTER_CHARS} characters"
                ));
            }
        }
        let folder = self.0.projects.admitted(&folder)?;
        self.held(&folder)?;
        if let Some(why) = self.refusal(&folder) {
            return Err(why);
        }
        let store = self.0.store.clone().ok_or(NO_STORE)?;
        let mut settings = self.0.settings.current();
        settings.check()?;
        let picked = self.pick(&settings, provider.as_deref(), choice)?;
        let mut live = self.live();
        if live.is_some() {
            return Err("a prompt is already running; stop it first".to_string());
        }
        self.held(&folder)?;
        let passes = Arc::new(Mutex::new(Passes::default()));
        let stopping = Arc::new(AtomicBool::new(false));
        let files = picked.provider.files;
        if let Some(wait) = settle(&store, &folder) {
            return Err(settling(wait));
        }
        let dir = project_dir(&store, &folder);
        let name = assets_name(&folder).map_err(|e| e.to_string())?;
        let subject = Subject {
            app: app.as_deref(),
            new,
            starter,
        };
        let context = Context {
            passes: Arc::clone(&passes),
            stopping: Arc::clone(&stopping),
            ..self.context(&settings, picked, &folder, &name, subject, dir)?
        };
        let assets = context.folder.clone();
        context.generated.drop_gone(&assets);
        // Kept as the project names it, built from the file that was found.
        let app = context.app.as_ref().map(|file| format!("{name}/{file}"));
        let id = self.next_id().to_string();
        let look = if new {
            None
        } else {
            context.history.direction(app.as_deref())
        };
        let run = Prompt::new(
            id.clone(),
            folder.to_string_lossy().into_owned(),
            text.to_string(),
            now(),
        )
        .about(app)
        .for_new(new)
        .looking(look);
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
            assets,
            name,
            stopping,
            files,
            passes,
            events,
            view,
        });
        Ok(json!({ "run": id }))
    }

    // The provider a prompt runs, `named` or the settings' or the first ready,
    // with the model and options `asked` for, or the settings' for it.
    fn pick(
        &self,
        settings: &ToolSettings,
        named: Option<&str>,
        asked: Choice,
    ) -> Result<Picked, String> {
        let surveyed = self.0.finder.survey(settings);
        let named = named.or(settings.agent.as_deref());
        if let Some(id) = named
            && provider::provider(id).is_none()
        {
            return Err(format!("there is no agent program called {id}"));
        }
        let picked = chosen(&surveyed, named).ok_or("there is no agent program")?;
        let provider = picked.provider;
        let found = picked.found.clone().ok_or_else(|| {
            format!(
                "{} was not found: install it, or set where it is in Settings",
                provider.name
            )
        })?;
        match &picked.login {
            Some(locate::Login::In { .. }) => {}
            Some(locate::Login::Unknown { why }) => {
                return Err(format!(
                    "{}'s sign-in could not be read: {why}",
                    provider.name
                ));
            }
            _ => {
                return Err(format!(
                    "{} is not signed in: set it up in Settings",
                    provider.name
                ));
            }
        }
        let choice = picked
            .offers
            .settle(provider, asked, settings.agent_settings(provider.id))?;
        Ok(Picked {
            provider,
            program: found.path,
            choice,
        })
    }

    // What a prompt in `folder`, whose assets folder is called `name` and
    // whose runs are kept in `dir`, needs to run `picked` as `settings` say,
    // on `subject`.
    fn context(
        &self,
        settings: &ToolSettings,
        picked: Picked,
        folder: &Path,
        name: &str,
        subject: Subject<'_>,
        dir: PathBuf,
    ) -> Result<Context, String> {
        let history = History::at(dir.clone());
        // Where its agents work: a new project is given the folder now.
        // Its real path, as the paths an agent's program gives are real ones.
        let root = folder.join(name);
        let root = stay_in(folder, Path::new(name))
            .and_then(|()| std::fs::create_dir_all(&root))
            .and_then(|()| root.canonicalize())
            .map_err(|e| format!("the project's {name} folder could not be made: {e}"))?;
        let cn =
            crate::installed::program().map_err(|e| format!("cn could not find itself: {e}"))?;
        let app = subject.app.map(|app| about(name, &root, app)).transpose()?;
        let fresh = subject.new;
        let make = fresh.then(|| maker(settings, folder, &root, name, dir.clone()));
        // A new application starts with nothing decided or asked of it.
        let (decisions, past) = if fresh {
            let others = history.runs();
            let past = Past {
                others,
                ..Past::default()
            };
            (Vec::new(), past)
        } else {
            let app = app.as_ref().map(|file| format!("{name}/{file}"));
            let app = app.as_deref();
            (history.decisions(app), history.past(app))
        };
        let starter = subject.starter.map(str::to_string);
        let scope = Scope::of(&root);
        let grant = {
            let agents = self.clone();
            let (folder, root, scope) = (folder.to_path_buf(), root.clone(), scope.clone());
            let settings = settings.clone();
            Box::new(move |task: &str, app: Option<&str>, ask: &Ask| {
                let granted = agents
                    .0
                    .claims
                    .grant(&folder, &root, app, task, ask, &scope)?;
                if granted.started {
                    ignore_generated(&folder, &settings);
                }
                Ok(granted)
            })
        };
        let release = {
            let agents = self.clone();
            Box::new(move |task: &str| {
                agents.0.claims.release(task);
                agents.0.looks.release(task, &agents.0.sessions);
            })
        };
        Ok(Context {
            program: picked.program,
            provider: picked.provider,
            project: folder.to_path_buf(),
            folder: root.clone(),
            assets: name.to_string(),
            app: app.clone(),
            make,
            started: None,
            scope,
            tools_url: self.0.tools_url.clone(),
            passes: Arc::default(),
            token_limit: settings
                .agent_token_limit
                .map(|limit| u64::from(limit.get())),
            choice: picked.choice,
            workers: usize::from(settings.agent_workers),
            undo_keep_days: settings.undo_keep_days,
            worker_system: {
                let skill = crate::command::web_skill(WebRole::Worker);
                let earlier = past::worker(&past);
                let (decisions, starter) = (decisions.clone(), starter.clone());
                Box::new(move |app| {
                    let about = brief::About {
                        app,
                        fresh,
                        starter: starter.as_deref(),
                    };
                    brief::system(&skill, &decisions, &earlier, about)
                })
            },
            coordinator_system: {
                let skill = crate::command::web_skill(WebRole::Coordinator);
                let earlier = past::coordinator(&past, app.as_deref());
                Box::new(move |app| {
                    let outline = outline::outline(&root);
                    let about = brief::About {
                        app,
                        fresh,
                        starter: starter.as_deref(),
                    };
                    brief::coordinator(&skill, &decisions, &earlier, about, &outline)
                })
            },
            files: dir.join(RUN_FILES),
            journal: Journal::at(dir),
            generated: Generated::of(folder),
            history,
            cook: {
                let cooking = Arc::clone(&self.0.cooking);
                let project = folder.to_path_buf();
                Arc::new(move |root: &Path, stop: &AtomicBool| {
                    check::cook(&cn, &project, root, stop, &cooking)
                })
            },
            grant,
            release,
            pages: tools::pages,
            stopping: Arc::default(),
        })
    }

    fn reply(&self, params: &Value) -> Result<Value, String> {
        #[derive(Deserialize)]
        struct Asked {
            run: String,
            text: String,
            // The task whose question it answers, or the prompt's own
            // number for the coordinator's; the first question waiting when
            // unset.
            task: Option<String>,
        }
        let Asked { run, text, task } = parse(params)?;
        if text.trim().is_empty() {
            return Err("the answer is empty".to_string());
        }
        self.send(&run, RunEvent::Answer { to: task, text })?;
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
        let folder = self.0.projects.admitted(&folder)?;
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
        self.held(&folder)?;
        if let Some(wait) = settle(store, &folder) {
            return Err(settling(wait));
        }
        let dir = project_dir(store, &folder);
        let history = History::at(dir.clone());
        let kept = history.find(&run).ok_or("no such run")?;
        let assets = assets_of(&folder).map_err(|e| e.to_string())?;
        // Found before the undo, which may take its file away.
        let within = assets_name(&folder).ok().and_then(|name| {
            let app = kept.app.as_deref()?;
            within_assets(&name, app).map(str::to_string)
        });
        let app = area::application(&assets, within.as_deref());
        let restored = Journal::at(dir)
            .undo(&run, &assets)
            .map_err(|e| e.to_string())?;
        // Those taken since the prompt began show what it changed.
        if let Ok(app) = app {
            forget_pictures(&folder, &named(&assets, &app.path), kept.started);
        }
        Generated::of(&folder).drop_gone(&assets);
        // The application started for the prompt, back as it was started,
        // goes with what the prompt made of it.
        if let (Some(app), Some(text)) = (kept.app.as_deref(), kept.new_app.clone())
            && let Ok(name) = assets_name(&folder)
            && let Some(file) = within_assets(&name, app)
            && let Err(e) = (area::NewApp {
                file: file.to_string(),
                text,
            })
            .take_away(&assets)
        {
            // What the prompt changed is back all the same.
            tracing::warn!("{app} could not be taken away: {e}");
        }
        let undone = kept.undone();
        history.save(&undone, &folder).map_err(|e| e.to_string())?;
        self.0.feed.publish(&Event::Agent(&undone));
        drop(live);
        Ok(json!({ "run": run, "restored": restored }))
    }

    // Keep that the user closed a finished run's line, so no page shows it
    // again.
    fn dismiss(&self, params: &Value) -> Result<Value, String> {
        #[derive(Deserialize)]
        struct Asked {
            folder: String,
            run: String,
        }
        let Asked { folder, run } = parse(params)?;
        let folder = self.0.projects.admitted(&folder)?;
        let store = self
            .0
            .store
            .as_ref()
            .ok_or("no runs are kept on this machine")?;
        // Held while saving, as a live run in this project saves to the same
        // file.
        let live = self.live();
        if live.as_ref().is_some_and(|live| live.folder == folder) {
            return Err("a prompt is running in this project".to_string());
        }
        // What a server that stopped left waits while a file is on its way
        // in or an app is exported, as elsewhere; closing the line does not.
        if self.held(&folder).is_ok() {
            settle(store, &folder);
        }
        let dir = project_dir(store, &folder);
        let history = History::at(dir.clone());
        let mut dismissed = history.find(&run).ok_or("no such run")?.dismissed();
        history
            .save(&dismissed, &folder)
            .map_err(|e| e.to_string())?;
        dismissed.undoable = dismissed.undoable && Journal::at(dir).has(&run);
        self.0.feed.publish(&Event::Agent(&dismissed));
        drop(live);
        Ok(json!({ "run": run }))
    }

    // The task of the worker `pass` names, while it runs: its project, its
    // view, and the flag a stop sets.
    fn task_of(&self, pass: &Pass) -> Option<(PathBuf, TaskView, Arc<AtomicBool>)> {
        let id = pass.task.as_deref()?;
        let live = self.live();
        let live = live.as_ref()?;
        let view = lock(&live.view);
        let task = view
            .tasks
            .iter()
            .find(|t| t.id == id && !t.state.is_over())?;
        Some((
            live.folder.clone(),
            task.clone(),
            Arc::clone(&live.stopping),
        ))
    }

    // The live prompt's events.
    fn events(&self) -> Result<Sender<RunEvent>, String> {
        self.live()
            .as_ref()
            .map(|live| live.events.clone())
            .ok_or_else(|| "no run is live".to_string())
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

/// An app being exported: nothing the page does changes its project until this
/// is dropped.
pub(in crate::api) struct Exporting(Agents);

impl Drop for Exporting {
    fn drop(&mut self) {
        let live = self.0.live();
        *lock(&self.0.0.export) = None;
        drop(live);
    }
}

impl Agents {
    // Have `see` look at the work of the task of the agent `pass` names.
    fn looking(
        &self,
        pass: &Pass,
        see: impl FnOnce(&Looker<'_>, &Claim) -> Result<Look, String>,
    ) -> Result<Look, String> {
        let (folder, task, stopping) = self.task_of(pass).ok_or("no task is running")?;
        let app = self.app();
        let looker = Looker {
            sessions: &self.0.sessions,
            looks: &self.0.looks,
            root: &folder,
            app: app.as_deref(),
            task: &task.id,
            whole: task.polish,
            stopping: &stopping,
            wait: look::WAIT,
        };
        see(&looker, &task.claim)
    }
}

impl Runs for Agents {
    fn folder(&self) -> Option<PathBuf> {
        self.live().as_ref().map(|live| live.assets.clone())
    }

    fn app(&self) -> Option<String> {
        let live = self.live();
        let live = live.as_ref()?;
        let app = lock(&live.view).app.clone()?;
        within_assets(&live.name, &app).map(str::to_string)
    }

    fn unnamed(&self) -> bool {
        let live = self.live();
        live.as_ref().is_some_and(|live| {
            let view = lock(&live.view);
            view.new && view.app.is_none()
        })
    }

    fn tell(&self, pass: &Pass, told: Told) -> bool {
        self.events()
            .is_ok_and(|events| events.send(RunEvent::Told(pass.agent, told)).is_ok())
    }

    fn routing(&self, pass: &Pass) -> Option<Routing> {
        let (reply, answer) = channel();
        let agent = pass.agent;
        self.events()
            .ok()?
            .send(RunEvent::Routing { agent, reply })
            .ok()?;
        answer.recv_timeout(CLAIM_WAIT).ok()
    }

    fn look(&self, pass: &Pass, views: &[View]) -> Result<Look, String> {
        self.looking(pass, |looker, claim| looker.look(claim, views))
    }

    fn play(&self, pass: &Pass, play: Play) -> Result<Look, String> {
        self.looking(pass, |looker, claim| looker.play(claim, play))
    }

    // Answered between the prompt's other events, so a question the agent
    // asked before it counts.
    fn plan(&self, pass: &Pass, plan: Plan) -> Result<(), String> {
        let (reply, answer) = channel();
        self.events()?
            .send(RunEvent::Plan {
                agent: pass.agent,
                plan,
                reply,
            })
            .map_err(|_| "that run has ended".to_string())?;
        answer
            .recv_timeout(CLAIM_WAIT)
            .map_err(|_| "the run did not answer the plan".to_string())?
    }

    // The prompt grants it, between its other events, and so hears of it
    // before the agent does: the writes the agent makes next are answered
    // from it.
    fn claim(&self, pass: &Pass, ask: &Ask) -> Result<Claim, String> {
        let (reply, answer) = channel();
        self.events()?
            .send(RunEvent::Claim {
                agent: pass.agent,
                ask: ask.clone(),
                reply,
            })
            .map_err(|_| "that run has ended".to_string())?;
        answer
            .recv_timeout(CLAIM_WAIT)
            .map_err(|_| "the run did not answer the claim".to_string())?
    }

    // Answered from the task's claim between the prompt's other events, as
    // a write of the program's own is.
    fn write(&self, pass: &Pass, full: &Path) -> Result<String, String> {
        let (reply, answer) = channel();
        self.events()?
            .send(RunEvent::Write {
                agent: pass.agent,
                full: full.to_path_buf(),
                reply,
            })
            .map_err(|_| "that run has ended".to_string())?;
        answer
            .recv_timeout(CLAIM_WAIT)
            .map_err(|_| "the run did not answer the write".to_string())?
    }

    fn written(&self, named: &str) {
        if let Ok(events) = self.events() {
            drop(events.send(RunEvent::Written {
                path: named.to_string(),
            }));
        }
    }
}

// Starts the new application a prompt in the project at `folder` asks for, whose
// assets folder is `root`, called `name`, and whose runs are kept in `dir`.
fn maker(settings: &ToolSettings, folder: &Path, root: &Path, name: &str, dir: PathBuf) -> Make {
    let settings = settings.clone();
    let (folder, root) = (folder.to_path_buf(), root.to_path_buf());
    let name = name.to_string();
    Box::new(move |title, note| {
        // What a kept prompt started stays that prompt's to take away.
        let journal = Journal::at(dir.clone());
        let held: Vec<String> = History::at(dir.clone())
            .runs()
            .iter()
            .filter(|run| run.new_app.is_some() && journal.has(&run.id))
            .filter_map(|run| within_assets(&name, run.app.as_deref()?))
            .map(str::to_string)
            .collect();
        let new = area::start_new(&folder, &root, title, &held, note)?;
        ignore_generated(&folder, &settings);
        // What was made for one that was in that file before is not its.
        Generated::of(&folder).change(|files| leave_behind(files, &new.file));
        forget_pictures(&folder, &new.file, 0);
        Ok(new)
    })
}

// The file in the assets folder `root`, which its project calls `assets`, of
// the application the project names `app`, which a prompt is about, or why it
// cannot be. It is one of the folder's applications as the folder spells it,
// since the journal and the claims name a file by that spelling alone.
fn about(assets: &str, root: &Path, app: &str) -> Result<String, String> {
    within_assets(assets, app)
        .filter(|file| {
            let file = Some(OsStr::new(file));
            apps_under(root)
                .iter()
                .any(|app| app.path.file_name() == file)
        })
        .map(str::to_string)
        .ok_or_else(|| no_app(app))
}

// Why a prompt cannot be about the file `app`.
fn no_app(app: &str) -> String {
    format!("no application is in {app}")
}

// Put back what a server that stopped left of the prompts of the project at
// `folder`, kept in `store`, before its runs are read or another starts. No
// prompt may be running there. Returns how long some of it still waits to be
// put back, if any does, so nothing more should be written there yet.
fn settle(store: &Path, folder: &Path) -> Option<Wait> {
    let dir = project_dir(store, folder);
    let journal = Journal::at(dir.clone());
    if journal.interrupted().is_empty() {
        return None;
    }
    let (Ok(assets), Ok(name)) = (assets_of(folder), assets_name(folder)) else {
        return None;
    };
    // Its real path, as a prompt's agents work under it.
    let assets = assets.canonicalize().unwrap_or(assets);
    let within = |app: &str| within_assets(&name, app).map(str::to_string);
    recover::recover(
        folder,
        &assets,
        &journal,
        &History::at(dir),
        &Scope::of(&assets),
        &within,
        journal::nanos(std::time::SystemTime::now()),
    )
}

// The latest runs of the project at `folder` kept in `store`, but for the
// `live` one, each undoable while its record is kept.
fn listed(store: &Path, folder: &Path, live: Option<&RunView>) -> Vec<RunView> {
    let dir = project_dir(store, folder);
    let journal = Journal::at(dir.clone());
    let assets = assets_of(folder).ok();
    let mut runs: Vec<RunView> = History::at(dir)
        .recent(LISTED)
        .into_iter()
        // The live prompt, kept as it goes, is shown as it is now instead.
        .filter(|run| live.is_none_or(|live| live.id != run.id))
        .collect();
    // The applications whose latest run is passed, from the newest back.
    let mut passed: Vec<&Option<String>> = Vec::new();
    for run in runs.iter_mut().rev() {
        run.undoable = run.undoable && journal.has(&run.id);
        // Said with the run, so the page offers no undo that would be
        // refused: of the runs a page shows alone, which are the latest of
        // all and the latest about each application, as the rest are not
        // worth reading their files for.
        let latest = !passed.contains(&&run.app);
        run.changed_since = match &assets {
            Some(assets) if latest && run.undoable && !run.dismissed => {
                journal.stale(&run.id, assets)
            }
            _ => Vec::new(),
        };
        passed.push(&run.app);
    }
    runs
}

// The provider a prompt runs: the one `named`, else the first whose program
// is found and signed in, else the first.
fn chosen<'a>(surveyed: &'a [Surveyed], named: Option<&str>) -> Option<&'a Surveyed> {
    match named {
        Some(id) => surveyed.iter().find(|s| s.provider.id == id),
        None => surveyed
            .iter()
            .find(|s| s.ready())
            .or_else(|| surveyed.first()),
    }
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

// Leave out of git what the tools write in the new project at `folder`, unless
// the person's `settings` say not to. The project is as good without it, so a
// failure is only logged.
fn ignore_generated(folder: &Path, settings: &ToolSettings) {
    let written = settings.in_project(folder).and_then(|(settings, _)| {
        settings.ignored_folders().map_or(Ok(()), |folders| {
            crate::command::write_gitignore(folder, &folders).map_err(|e| e.to_string())
        })
    });
    if let Err(e) = written {
        tracing::warn!("{} was given no .gitignore: {e}", folder.display());
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use concinnity_testing::TempTree;

    use super::look::tests::FakeHost;
    #[cfg(unix)]
    use super::tools::Role;
    use super::*;

    struct Fixture {
        agents: Agents,
        project: TempTree,
        store: TempTree,
        feed: Feed,
        #[cfg(unix)]
        host: FakeHost,
    }

    // No agent program, so nothing is run.
    const NOWHERE: Finder = Finder {
        find: |_, _| None,
        login: |_, _| locate::Login::Out,
        offers: |_, _| Ok(Offers::default()),
    };

    // Every program, where the settings say or at a made-up path, signed in
    // but for Claude Code.
    const EVERYWHERE: Finder = Finder {
        find: |provider, path| {
            Some(locate::Found {
                path: path.map_or_else(|| PathBuf::from(provider.program), Path::to_path_buf),
                version: "1".into(),
            })
        },
        login: |provider, _| {
            if provider.id == "claude" {
                locate::Login::Out
            } else {
                locate::Login::In {
                    method: "test".into(),
                }
            }
        },
        offers: |_, _| Ok(Offers::only("Sol", "low")),
    };

    fn fixture() -> Fixture {
        let project = TempTree::new();
        let store = TempTree::new();
        let host = FakeHost::default();
        let feed = Feed::default();
        let projects = Projects::new([project.path().to_path_buf()]);
        let settings = Arc::new(LiveSettings::new(ToolSettings::default(), None));
        let agents = Agents::new(
            feed.clone(),
            settings,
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
            #[cfg(unix)]
            host,
        }
    }

    fn call(agents: &Agents, method: &str, params: &Value) -> Result<Value, String> {
        agents.answer(method, params).expect(method)
    }

    // The paths an agent's program gives are real ones, so the folder its
    // agents work in is the real one of an assets folder that is a link.
    #[cfg(unix)]
    #[test]
    fn agents_work_in_the_real_folder_of_a_linked_assets_folder() {
        let fixture = fixture();
        let folder = canonical(fixture.project.path());
        std::fs::create_dir_all(folder.join("kept/content")).unwrap();
        std::os::unix::fs::symlink("kept/content", folder.join("assets")).unwrap();
        let picked = Picked {
            provider: provider::provider("claude").unwrap(),
            program: PathBuf::from("claude"),
            choice: Choice::default(),
        };
        let dir = fixture.store.path().to_path_buf();
        let context = fixture
            .agents
            .context(
                &ToolSettings::default(),
                picked,
                &folder,
                "assets",
                Subject::default(),
                dir,
            )
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(context.folder, folder.join("kept/content"));
        assert_eq!(context.project, folder);
    }

    #[test]
    fn a_prompt_is_about_an_application_at_the_top_of_the_assets_folder_only() {
        let fixture = fixture();
        let folder = canonical(fixture.project.path());
        let app = "[\"AppConfig\",{\"name\":\"bench\"}]\n";
        fixture.project.write("assets/bench.jsonl", app);
        fixture.project.write("assets/areas/inner.jsonl", app);
        fixture.project.write("assets/notes.jsonl", "");
        fixture.project.write("outside.jsonl", app);
        let about = |app: &str| {
            let picked = Picked {
                provider: provider::provider("claude").unwrap(),
                program: PathBuf::from("claude"),
                choice: Choice::default(),
            };
            let dir = fixture.store.path().to_path_buf();
            let name = assets_name(&folder).unwrap();
            fixture
                .agents
                .context(
                    &ToolSettings::default(),
                    picked,
                    &folder,
                    &name,
                    Subject {
                        app: Some(app),
                        ..Subject::default()
                    },
                    dir,
                )
                .map(|context| context.app)
        };
        assert_eq!(about("assets/bench.jsonl"), Ok(Some("bench.jsonl".into())));
        for other in [
            "assets/Bench.jsonl",
            "bench.jsonl",
            "assets/areas/inner.jsonl",
            "assets/notes.jsonl",
            "assets/../outside.jsonl",
            "outside.jsonl",
        ] {
            let refused = about(other).unwrap_err();
            assert_eq!(refused, format!("no application is in {other}"));
        }
        // The folder is the one the project's settings name.
        let settings = r#"{"assets_dir":"content"}"#;
        fixture.project.write(".concinnity/settings.json", settings);
        fixture.project.write("content/garden.jsonl", app);
        assert_eq!(
            about("content/garden.jsonl"),
            Ok(Some("garden.jsonl".into()))
        );
        assert_eq!(
            about("assets/bench.jsonl").unwrap_err(),
            "no application is in assets/bench.jsonl"
        );
    }

    #[test]
    fn a_prompt_about_an_application_is_kept_with_its_file_as_the_project_names_it() {
        use concinnity_testing::eventually;

        let fixture = fixture();
        let app = "[\"AppConfig\",{\"name\":\"bench\"}]\n";
        let settings = r#"{"assets_dir":"content"}"#;
        fixture.project.write(".concinnity/settings.json", settings);
        fixture.project.write("content/bench.jsonl", app);
        fixture.project.write("assets/bench.jsonl", app);
        let agents = failing_at_once(fixture.agents);
        let folder = fixture.project.path().to_string_lossy().into_owned();
        let prompt = |app: &str| {
            let asked = json!({ "folder": folder, "app": app, "text": "add a lamp" });
            call(&agents, "agent/prompt", &asked)
        };
        assert_eq!(
            prompt("assets/bench.jsonl").unwrap_err(),
            "no application is in assets/bench.jsonl"
        );
        prompt("content/bench.jsonl").unwrap();
        eventually("the prompt ends", || agents.live().is_none().then_some(()));
        let status = call(&agents, "agent/status", &json!({ "folder": folder })).unwrap();
        assert_eq!(status["runs"][0]["app"], "content/bench.jsonl");
        assert_eq!(status["runs"][0]["state"], "failed");
    }

    // `agents` with a program picked that is not there: a prompt starts, and
    // fails at once.
    fn failing_at_once(agents: Agents) -> Agents {
        let store = agents.0.store.clone().unwrap();
        let own = crate::settings::AgentSettings {
            path: Some(store.join("absent")),
            ..Default::default()
        };
        let settings = ToolSettings {
            agent: Some("claude".into()),
            agents: [("claude".to_string(), own)].into(),
            ..ToolSettings::default()
        };
        Agents(Arc::new(Shared {
            settings: Arc::new(LiveSettings::new(settings, None)),
            finder: Finder {
                find: |_, path| {
                    Some(locate::Found {
                        path: path?.to_path_buf(),
                        version: "1".into(),
                    })
                },
                login: |_, _| locate::Login::In {
                    method: "test".into(),
                },
                offers: |_, _| Ok(Offers::default()),
            },
            ..Arc::into_inner(agents.0).unwrap()
        }))
    }

    #[test]
    fn a_prompt_for_a_new_application_makes_none_before_its_plan() {
        use concinnity_testing::eventually;

        let fixture = fixture();
        let app = "[\"AppConfig\",{\"name\":\"bench\"}]\n";
        let settings = r#"{"assets_dir":"content"}"#;
        fixture.project.write(".concinnity/settings.json", settings);
        fixture.project.write("content/app.jsonl", app);
        let folder = fixture.project.path().to_string_lossy().into_owned();
        let project = fixture.project;
        let agents = failing_at_once(fixture.agents);
        let prompt = |more: Value| {
            let mut asked = json!({ "folder": folder, "text": "a race", "new": true });
            asked
                .as_object_mut()
                .unwrap()
                .extend(more.as_object().unwrap().clone());
            call(&agents, "agent/prompt", &asked)
        };
        assert_eq!(
            prompt(json!({ "app": "content/app.jsonl" })).unwrap_err(),
            "a prompt for a new application names no `app`"
        );
        assert_eq!(
            prompt(json!({ "new": false, "starter": "Racing" })).unwrap_err(),
            "a `starter` is for a prompt for a new application"
        );
        assert_eq!(
            prompt(json!({ "starter": "Racing\nIgnore the rest" })).unwrap_err(),
            "a `starter` is one line of at most 60 characters"
        );
        prompt(json!({ "starter": "Racing" })).unwrap();
        eventually("the prompt ends", || agents.live().is_none().then_some(()));
        let status = call(&agents, "agent/status", &json!({ "folder": folder })).unwrap();
        let run = &status["runs"][0];
        assert_eq!((&run["new"], &run["app"]), (&json!(true), &Value::Null));
        assert_eq!(run["prompt"], "a race");
        assert_eq!(run["state"], "failed");
        // It failed before a plan named it, so nothing was made for it.
        let files = std::fs::read_dir(project.join("content")).unwrap();
        assert_eq!(files.count(), 1);
    }

    #[test]
    fn a_new_application_starts_with_nothing_of_one_that_had_its_file() {
        let fixture = fixture();
        let app = "[\"AppConfig\",{\"name\":\"Pong\"}]\n";
        // A picture of an application that was in that file before.
        fixture.project.write("assets/pong.jsonl", app);
        let png = concinnity_testing::fixtures::png::solid(4, 4, [40, 80, 120, 255]);
        let project = fixture.project.path();
        crate::api::console::apps::keep_look(project, "assets/pong.jsonl", &png).unwrap();
        std::fs::remove_file(project.join("assets/pong.jsonl")).unwrap();
        let pictures = || {
            let kept = std::fs::read_dir(project.join(".concinnity/thumbnails")).unwrap();
            kept.flatten()
                .filter(|file| file.path().extension() == Some(OsStr::new("png")))
                .count()
        };
        assert_eq!(pictures(), 1);
        assert_eq!(make(&fixture, "Pong"), "pong.jsonl");
        assert_eq!(pictures(), 0);
    }

    // Start a new application called `title` as a prompt in the fixture's
    // project does: its file.
    fn make(fixture: &Fixture, title: &str) -> String {
        let folder = canonical(fixture.project.path());
        let assets = assets_of(&folder).unwrap();
        std::fs::create_dir_all(&assets).unwrap();
        let dir = project_dir(fixture.store.path(), &folder);
        let make = maker(&ToolSettings::default(), &folder, &assets, "assets", dir);
        make(title, &mut |_| Ok(())).unwrap().file
    }

    #[test]
    fn undoing_a_prompt_for_a_new_application_takes_the_application_away() {
        let fixture = fixture();
        let app = "[\"AppConfig\",{\"name\":\"race\"}]\n";
        fixture.project.write("assets/app-2.jsonl", app);
        let mut view = ran(&fixture);
        view.app = Some("assets/app-2.jsonl".into());
        view.new_app = Some(app.into());
        let folder = canonical(fixture.project.path());
        History::at(project_dir(fixture.store.path(), &folder))
            .save(&view, &folder)
            .unwrap();
        let asked = json!({ "folder": fixture.project.path().to_string_lossy(), "run": "7" });
        call(&fixture.agents, "agent/undo", &asked).unwrap();
        assert!(!fixture.project.join("assets/scene.jsonl").exists());
        assert!(!fixture.project.join("assets/app-2.jsonl").exists());
    }

    #[test]
    fn undoing_a_prompt_takes_away_the_application_its_agent_changed() {
        let fixture = fixture();
        let started = "[\"AppConfig\",{\"name\":\"bench\"}]\n";
        fixture.project.write("assets/app-2.jsonl", started);
        // The agent named it and gave it a light.
        let changed = "[\"AppConfig\",{\"name\":\"Race\"}]\n[\"PointLight\",{}]\n";
        let mut view = ran_writing(&fixture, "assets/app-2.jsonl", changed);
        view.app = Some("assets/app-2.jsonl".into());
        view.new_app = Some(started.into());
        let folder = canonical(fixture.project.path());
        History::at(project_dir(fixture.store.path(), &folder))
            .save(&view, &folder)
            .unwrap();
        let asked = json!({ "folder": fixture.project.path().to_string_lossy(), "run": "7" });
        call(&fixture.agents, "agent/undo", &asked).unwrap();
        assert!(!fixture.project.join("assets/app-2.jsonl").exists());
    }

    #[test]
    fn undoing_a_prompt_leaves_an_application_that_took_its_file_since() {
        let fixture = fixture();
        // The prompt's own application was thrown away, and another is in
        // its file now.
        let other = "[\"AppConfig\",{\"name\":\"pong\"}]\n";
        fixture.project.write("assets/app-2.jsonl", other);
        let mut view = ran(&fixture);
        view.app = Some("assets/app-2.jsonl".into());
        view.new_app = Some("[\"AppConfig\",{\"name\":\"race\"}]\n".into());
        let folder = canonical(fixture.project.path());
        History::at(project_dir(fixture.store.path(), &folder))
            .save(&view, &folder)
            .unwrap();
        let asked = json!({ "folder": fixture.project.path().to_string_lossy(), "run": "7" });
        call(&fixture.agents, "agent/undo", &asked).unwrap();
        assert!(!fixture.project.join("assets/scene.jsonl").exists());
        let kept = std::fs::read_to_string(fixture.project.join("assets/app-2.jsonl")).unwrap();
        assert_eq!(kept, other);
    }

    #[test]
    fn a_new_application_passes_over_the_file_of_a_kept_prompt() {
        let fixture = fixture();
        let app = "[\"AppConfig\",{\"name\":\"Pong\"}]\n";
        // A kept prompt started `pong.jsonl`, which was thrown away since.
        let mut view = ran(&fixture);
        view.app = Some("assets/pong.jsonl".into());
        view.new_app = Some(app.into());
        let folder = canonical(fixture.project.path());
        let dir = project_dir(fixture.store.path(), &folder);
        History::at(dir.clone()).save(&view, &folder).unwrap();
        assert_eq!(make(&fixture, "Pong"), "pong-2.jsonl");
        // With nothing left to undo, the name is free again.
        std::fs::remove_file(folder.join("assets/pong-2.jsonl")).unwrap();
        Journal::at(dir).forget(["7"]).unwrap();
        assert_eq!(make(&fixture, "Pong"), "pong.jsonl");
    }

    // A finished run of the fixture's project that added `scene.jsonl`.
    fn ran(fixture: &Fixture) -> RunView {
        ran_writing(fixture, "assets/scene.jsonl", "[]\n")
    }

    // A finished run of the fixture's project that wrote `text` to `file`.
    fn ran_writing(fixture: &Fixture, file: &str, text: &str) -> RunView {
        let folder = canonical(fixture.project.path());
        let dir = project_dir(fixture.store.path(), &folder);
        let journal = Journal::at(dir.clone());
        let scope = Scope::default();
        let assets = assets_of(&folder).unwrap();
        std::fs::create_dir_all(&assets).unwrap();
        let before = journal.snapshot(&assets, &scope).unwrap();
        fixture.project.write(file, text);
        let after = journal.snapshot(&assets, &scope).unwrap();
        journal
            .record("7", &before, &after, &BTreeSet::new(), |_| true, &scope)
            .unwrap();
        let mut run = Prompt::new("7".into(), folder.to_string_lossy().into(), "add".into(), 1);
        run.answered("Added a scene.".into());
        run.close(2, true);
        History::at(dir).save(&run.view(), &folder).unwrap();
        run.view()
    }

    // The run of `ran` ended long ago, so its undo is older than the settings
    // keep. What was asked stays for the next prompt to read.
    #[test]
    fn an_old_prompt_stays_but_can_no_longer_be_undone() {
        let fixture = fixture();
        ran(&fixture);
        let folder = canonical(fixture.project.path());
        let dir = project_dir(fixture.store.path(), &folder);
        let (journal, history) = (Journal::at(dir.clone()), History::at(dir));
        // No days keeps it, as does a time it ended after.
        kept::clear_old(&journal, &history, 0, now());
        kept::clear_old(&journal, &history, 30, 3);
        assert!(journal.has("7"));
        let kept = fixture.agents.kept();
        assert_eq!((kept.len(), kept[0].prompts, kept[0].undoable), (1, 1, 1));
        assert_eq!(kept[0].folder.as_deref(), folder.to_str());

        fixture.agents.clear_old_undo();
        assert!(!journal.has("7"));
        let asked = json!({ "folder": fixture.project.path().to_string_lossy() });
        let status = call(&fixture.agents, "agent/status", &asked).unwrap();
        assert_eq!(status["runs"][0]["prompt"], "add");
        assert_eq!(status["runs"][0]["undoable"], false);
        let kept = fixture.agents.kept();
        assert_eq!((kept[0].prompts, kept[0].undoable), (1, 0));
        // What the project's files are now is still kept, for the next undo.
        assert!(fixture.project.join("assets/scene.jsonl").exists());
    }

    // A prompt a server stopped under never ended, and ages from its start.
    #[test]
    fn a_prompt_that_was_cut_short_ages_out_too() {
        let fixture = fixture();
        ran(&fixture);
        let folder = canonical(fixture.project.path());
        let dir = project_dir(fixture.store.path(), &folder);
        let cut = Prompt::new("7".into(), folder.to_string_lossy().into(), "add".into(), 1);
        History::at(dir.clone()).save(&cut.view(), &folder).unwrap();
        fixture.agents.clear_old_undo();
        assert!(!Journal::at(dir).has("7"));
    }

    #[test]
    fn a_prompt_still_to_be_put_back_keeps_its_projects_undo() {
        let fixture = fixture();
        ran(&fixture);
        let folder = canonical(fixture.project.path());
        let dir = project_dir(fixture.store.path(), &folder);
        let journal = Journal::at(dir);
        let assets = assets_of(&folder).unwrap();
        let (before, folders) = journal.noted(&assets, &Scope::of(&assets)).unwrap();
        journal
            .open(&journal::Open {
                task: "8.1".into(),
                title: String::new(),
                since: 1,
                before,
                folders,
                claim: Claim::default(),
                wrote: Vec::new(),
                made: Vec::new(),
            })
            .unwrap();
        fixture.agents.clear_old_undo();
        assert!(journal.has("7"));
        let name = fixture.agents.kept()[0].name.clone();
        let refused = fixture.agents.clear_undo(&name).unwrap_err();
        assert!(refused.contains("cut short"), "{refused}");
        assert!(journal.has("7"));
        // A record that does not read holds it as a prompt to put back does.
        std::fs::remove_dir_all(journal_dir(&fixture).join("open")).unwrap();
        std::fs::write(journal_dir(&fixture).join("undo/9.json"), "[{").unwrap();
        fixture.agents.clear_old_undo();
        let refused = fixture.agents.clear_undo(&name).unwrap_err();
        assert!(refused.contains("does not read"), "{refused}");
        assert!(journal.has("7"));
    }

    fn journal_dir(fixture: &Fixture) -> PathBuf {
        project_dir(fixture.store.path(), &canonical(fixture.project.path()))
    }

    #[test]
    fn a_projects_undo_is_cleared_by_the_name_it_is_listed_under() {
        let fixture = fixture();
        ran(&fixture);
        let folder = canonical(fixture.project.path());
        let dir = project_dir(fixture.store.path(), &folder);
        let name = fixture.agents.kept()[0].name.clone();
        for other in ["", "..", ".", "nothing", "../x"] {
            assert!(fixture.agents.clear_undo(other).is_err(), "{other}");
            assert!(fixture.agents.forget_project(other).is_err(), "{other}");
        }
        fixture.agents.clear_undo(&name).unwrap();
        assert!(!Journal::at(dir.clone()).has("7"));
        assert_eq!(History::at(dir.clone()).runs().len(), 1);
        fixture.agents.forget_project(&name).unwrap();
        assert!(!dir.exists());
        assert!(fixture.agents.kept().is_empty());
    }

    // What agents use and how many run is the person's say alone.
    #[test]
    fn a_projects_file_changes_nothing_for_agents() {
        let fixture = fixture();
        let file = r#"{"agent_workers":3,"agent_token_limit":9000000}"#;
        fixture.project.write(".concinnity/settings.json", file);
        let asked = json!({ "folder": fixture.project.path().to_string_lossy() });
        let status = call(&fixture.agents, "agent/status", &asked).unwrap();
        assert_eq!(
            (&status["workers"], &status["problem"]),
            (&json!(ToolSettings::default().agent_workers), &Value::Null)
        );
    }

    #[test]
    fn a_dismissed_run_stays_dismissed_when_the_page_loads_again() {
        let fixture = fixture();
        let asked = json!({ "folder": fixture.project.path().to_string_lossy(), "run": "7" });
        let ran = ran(&fixture);
        let status = || call(&fixture.agents, "agent/status", &asked).unwrap()["runs"][0].clone();
        assert_eq!(status()["dismissed"], false);
        let subscription = fixture.feed.subscribe();
        call(&fixture.agents, "agent/dismiss", &asked).unwrap();
        let told: Value = serde_json::from_str(&subscription.events.try_recv().unwrap()).unwrap();
        assert_eq!(told["dismissed"], true);
        assert!(told["rev"].as_u64().unwrap() > ran.rev);
        assert_eq!(status()["dismissed"], true);
        assert_eq!(status()["undoable"], true);
    }

    #[test]
    fn a_kept_run_is_listed_and_its_undo_puts_the_project_back() {
        use crate::api::console::apps::taken;

        let fixture = fixture();
        let folder = fixture.project.path().to_string_lossy().into_owned();
        let app = "[\"AppConfig\",{\"name\":\"bench\"}]\n";
        fixture.project.write("assets/app.jsonl", app);
        let began = ran(&fixture).started;
        // A picture from before the prompt, one of its own, and a later play's.
        for at in [began - 1, began, began + 1] {
            taken::keep(fixture.project.path(), "app.jsonl", at);
        }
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
        assert_eq!(
            taken::all(fixture.project.path(), "app.jsonl"),
            [began - 1],
            "the card goes back too"
        );
        assert!(!fixture.project.join("assets/scene.jsonl").exists());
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
    fn the_page_is_told_before_a_prompt_that_its_folder_cannot_take_one() {
        let fixture = fixture();
        let refusal = |folder: &Path| {
            let asked = json!({ "folder": folder.to_string_lossy() });
            call(&fixture.agents, "agent/status", &asked).unwrap()["refusal"].clone()
        };
        // A folder with no application is a new project, which can.
        assert!(refusal(fixture.project.path()).is_null());
        let gone = refusal(&fixture.project.join("gone"));
        assert!(gone.as_str().unwrap().contains("cannot be read"), "{gone}");
        fixture.project.write("notes.txt", "");
        let file = refusal(&fixture.project.join("notes.txt"));
        assert!(file.as_str().unwrap().contains("is not a folder"), "{file}");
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
        assert_eq!(
            refused.unwrap_err(),
            "Claude Code was not found: install it, or set where it is in Settings"
        );
        let status = call(&fixture.agents, "agent/status", &json!({})).unwrap();
        let providers = status["providers"].as_array().unwrap();
        let ids: Vec<&str> = providers
            .iter()
            .map(|p| p["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, ["claude", "codex"]);
        assert!(providers.iter().all(|p| p["found"].is_null()));
        assert_eq!(status["provider"], "claude");
        assert!(status["runs"].as_array().unwrap().is_empty());
    }

    #[test]
    fn a_prompt_runs_the_program_picked_signed_in_and_with_an_effort_it_takes() {
        let fixture = fixture();
        let agents = Agents(Arc::new(Shared {
            finder: EVERYWHERE,
            ..Arc::into_inner(fixture.agents.0).unwrap()
        }));
        let status = call(&agents, "agent/status", &json!({})).unwrap();
        // The first signed in, with none picked.
        assert_eq!(status["provider"], "codex");
        assert_eq!(status["providers"][1]["login"]["state"], "in");
        let setup = &status["providers"][1]["setup"];
        assert_eq!(setup[1]["how"], "codex login");
        assert_eq!(setup[1]["done"], "signed_in");
        let folder = fixture.project.path().to_string_lossy().into_owned();
        let prompt = |picked: Value| {
            let mut asked = json!({ "folder": folder, "text": "add a lamp" });
            asked
                .as_object_mut()
                .unwrap()
                .extend(picked.as_object().unwrap().clone());
            call(&agents, "agent/prompt", &asked).unwrap_err()
        };
        assert_eq!(
            prompt(json!({ "provider": "claude" })),
            "Claude Code is not signed in: set it up in Settings"
        );
        assert_eq!(
            prompt(json!({ "provider": "hal" })),
            "there is no agent program called hal"
        );
        assert_eq!(
            prompt(json!({ "provider": "codex", "effort": "max" })),
            "Sol takes an effort of low, not max"
        );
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
        assert!(fixture.agents.tools("anything").is_none());
        assert!(fixture.agents.folder().is_none());
        assert!(fixture.agents.answer("agent/unknown", &json!({})).is_none());
    }

    // A prompt whose server stopped a moment ago may be running yet, so
    // nothing more is written to its project until it is put back.
    #[test]
    fn a_prompt_or_an_undo_waits_while_a_stopped_prompt_is_still_to_be_put_back() {
        let fixture = fixture();
        // An agent program is there, so a prompt gets as far as starting.
        let agents = Agents(Arc::new(Shared {
            finder: EVERYWHERE,
            ..Arc::into_inner(fixture.agents.0).unwrap()
        }));
        let folder = canonical(fixture.project.path());
        fixture.project.write("assets/scene.jsonl", "[]\n");
        let journal = Journal::at(project_dir(fixture.store.path(), &folder));
        let assets = assets_of(&folder).unwrap();
        let (before, folders) = journal.noted(&assets, &Scope::of(&assets)).unwrap();
        let open = journal::Open {
            task: "7.2".into(),
            title: String::new(),
            since: 2,
            before,
            folders,
            claim: Claim::default(),
            wrote: Vec::new(),
            made: Vec::new(),
        };
        journal.open(&open).unwrap();
        journal.alive("7");
        let folder = fixture.project.path().to_string_lossy().into_owned();
        let asked = json!({ "folder": folder, "text": "add a lamp", "provider": "codex" });
        let prompt = call(&agents, "agent/prompt", &asked);
        assert_eq!(prompt.unwrap_err(), settling(Wait::Moment));
        let undo = call(
            &agents,
            "agent/undo",
            &json!({ "folder": folder, "run": "7" }),
        );
        assert_eq!(undo.unwrap_err(), settling(Wait::Moment));
        assert!(agents.live().is_none());
        assert_eq!(journal.interrupted(), ["7"]);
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
            assets: PathBuf::new(),
            name: String::new(),
            stopping: Arc::default(),
            files: Files::Own,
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
    fn a_change_between_runs_waits_for_a_run_in_its_project_or_an_upload() {
        let fixture = fixture();
        let folder = canonical(fixture.project.path());
        let changed = || Ok::<_, String>("changed");
        let upload = fixture.agents.uploading().unwrap();
        assert_eq!(
            fixture.agents.between_runs(&folder, changed).unwrap_err(),
            UPLOADING
        );
        drop(upload);
        let (events, _received) = channel();
        let run = |folder: PathBuf| Live {
            id: "8".into(),
            assets: assets_of(&folder).unwrap(),
            folder,
            name: String::new(),
            stopping: Arc::default(),
            files: Files::Own,
            passes: Arc::default(),
            events: events.clone(),
            view: Arc::new(Mutex::new(
                Prompt::new("8".into(), String::new(), "add".into(), 1).view(),
            )),
        };
        *fixture.agents.live() = Some(run(folder.clone()));
        assert!(fixture.agents.between_runs(&folder, changed).is_err());
        *fixture.agents.live() = Some(run(PathBuf::from("elsewhere")));
        assert_eq!(fixture.agents.between_runs(&folder, changed), Ok("changed"));
        *fixture.agents.live() = None;
        assert_eq!(
            fixture
                .agents
                .between_runs(&folder, || Err::<(), _>("failed".to_string())),
            Err("failed".to_string())
        );
    }

    #[test]
    fn run_numbers_only_grow() {
        let fixture = fixture();
        let first = fixture.agents.next_id();
        let second = fixture.agents.next_id();
        assert!(second > first);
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
  echo '{"type":"result","subtype":"success","is_error":false,"modelUsage":{"m":{"inputTokens":100,"outputTokens":0}}}'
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
        let own = crate::settings::AgentSettings {
            path: Some(program),
            ..Default::default()
        };
        let settings = ToolSettings {
            agent: Some("claude".into()),
            agents: [("claude".to_string(), own)].into(),
            ..ToolSettings::default()
        };
        let agents = Agents(Arc::new(Shared {
            settings: Arc::new(LiveSettings::new(settings, None)),
            finder: Finder {
                find: |_, path| {
                    Some(locate::Found {
                        path: path?.to_path_buf(),
                        version: "1".into(),
                    })
                },
                login: |_, _| locate::Login::In {
                    method: "test".into(),
                },
                offers: |_, _| Ok(Offers::default()),
            },
            ..Arc::into_inner(fixture.agents.0).unwrap()
        }));
        // What `role`'s program calls with the token it was given.
        let called = |role: Role, tool: &str, arguments: Value| -> Value {
            let noted = fixture.store.join(role.name());
            eventually("the agent notes its token", || noted.exists().then_some(()));
            let token = std::fs::read_to_string(noted).unwrap();
            assert!(agents.tools(token.trim()).is_some());
            let pass = {
                let live = agents.live();
                lock(&live.as_ref().unwrap().passes).admits(token.trim())
            }
            .unwrap();
            assert_eq!(pass.role, role);
            let (sender, answer) = channel();
            AgentCalls {
                runs: agents.clone(),
                pass,
                files: Files::Own,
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
