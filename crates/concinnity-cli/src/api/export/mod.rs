//! Exporting an application from the page: one export at a time, each in a
//! process of its own, into a new folder in the project's export folder. While
//! it runs its folder is labeled unfinished; one that fails or is canceled is
//! removed, and no earlier export is ever touched.
//!
//!   child    the export's side, `cn export --control stdio`
//!   process  running that process and reading what it tells
//!   folder   the folder an export writes to, and the name it ends with

mod child;
mod folder;
mod process;
// The exports they run are shell scripts.
#[cfg(test)]
#[cfg(unix)]
mod tests;

use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use concinnity_core::platform::Platform;
use serde::Serialize;
use serde_json::{Value, json};

use super::agent::{Agents, Exporting};
use super::console::apps;
use super::console::settings::LiveSettings;
use super::feed::{Event, Feed};
use super::host::projects::Projects;
use super::opener;
use crate::command::export::{BundleFormat, slug};
use crate::command::{App, stays_under};
use crate::status::{Reporter, State as Stands};
use crate::vendor::{MissingTool, Vendoring};

pub(crate) use child::control;

// How long a stopping server waits for the export going on to be cleared away.
const END_WAIT: Duration = Duration::from_secs(5);

/// The export going on or the last one, as the page shows it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(in crate::api) struct View {
    /// The run of status lines it reports its progress under.
    run: u64,
    folder: String,
    file: String,
    name: String,
    state: Stands,
    /// The folder it made, once done.
    path: Option<String>,
    /// Why it failed.
    error: Option<String>,
}

// Why an export did not finish.
#[derive(Debug, PartialEq, Eq)]
enum Cut {
    Canceled,
    Failed(String),
}

/// The page's exports.
#[derive(Clone)]
pub(in crate::api) struct Exports(Arc<Shared>);

struct Shared {
    feed: Feed,
    settings: Arc<LiveSettings>,
    projects: Projects,
    agents: Agents,
    system: System,
    state: Mutex<State>,
    // Told when an export is over.
    over: Condvar,
}

// What exports need of this machine.
struct System {
    // The program that exports, `None` when it could not be found.
    program: Option<PathBuf>,
    // Whether the shader tools an export compiles with are installed.
    tools: fn() -> Result<(), MissingTool>,
    // Show a folder to the person.
    show: fn(&Path) -> io::Result<()>,
}

impl System {
    fn real() -> Self {
        Self {
            program: crate::installed::program().ok(),
            tools: || {
                let webgpu = crate::cook_targets().contains(Platform::WebGpu);
                Vendoring::here().ensure_shader_tools(webgpu, false, &Reporter::none())
            },
            show: opener::show_folder,
        }
    }
}

#[derive(Default)]
struct State {
    view: Option<View>,
    // The folder the export in `view` made, once done.
    made: Option<PathBuf>,
    // Set to end the export going on, while there is one.
    stop: Option<Arc<AtomicBool>>,
}

// One export to run.
struct Job {
    root: PathBuf,
    app: App,
    // The project's export folder.
    out: PathBuf,
    format: BundleFormat,
    stop: Arc<AtomicBool>,
    status: Reporter,
}

impl Exports {
    /// Exports of the apps in `projects`, telling `feed`, each held apart from
    /// what `agents` change.
    pub(in crate::api) fn new(
        feed: Feed,
        settings: Arc<LiveSettings>,
        projects: Projects,
        agents: Agents,
    ) -> Self {
        Self::on(System::real(), feed, settings, projects, agents)
    }

    fn on(
        system: System,
        feed: Feed,
        settings: Arc<LiveSettings>,
        projects: Projects,
        agents: Agents,
    ) -> Self {
        Self(Arc::new(Shared {
            feed,
            settings,
            projects,
            agents,
            system,
            state: Mutex::default(),
            over: Condvar::new(),
        }))
    }

    /// The page's `export/` methods.
    pub(in crate::api) fn answer(
        &self,
        method: &str,
        params: &Value,
    ) -> Option<Result<Value, String>> {
        Some(match method {
            "export/options" => self.options(params),
            "export/start" => self.start(params),
            "export/status" => Ok(json!(self.0.lock().view)),
            "export/cancel" => self.cancel(),
            "export/reveal" => self.reveal(),
            "export/dismiss" => self.dismiss(),
            _ => return None,
        })
    }

    /// The server is stopping: end the export going on, and wait for what it
    /// wrote to be removed.
    pub(in crate::api) fn end(&self) {
        let state = self.0.lock();
        if let Some(stop) = &state.stop {
            stop.store(true, Ordering::Relaxed);
        }
        let ended = self
            .0
            .over
            .wait_timeout_while(state, END_WAIT, |state| state.stop.is_some());
        drop(ended);
    }

    // What an export of the application `params` name would make, and where.
    fn options(&self, params: &Value) -> Result<Value, String> {
        let (root, _) = apps::asked(&self.0.projects, params)?;
        let (out, _) = self.0.output_of(&root)?;
        Ok(json!({
            "target": std::env::consts::OS,
            "folder": opener::plain(&out).to_string_lossy(),
        }))
    }

    // Start exporting the application `params` name. Answers with the export,
    // or with the tool it is missing.
    fn start(&self, params: &Value) -> Result<Value, String> {
        let shared = &self.0;
        let (root, app) = apps::asked(&shared.projects, params)?;
        let file = crate::authoring::named(&root, &app.path);
        stays_under(&root, &app.path).map_err(|e| format!("{file} is not exported: {e}"))?;
        let (out, format) = shared.output_of(&root)?;
        if let Err(missing) = (shared.system.tools)() {
            return Ok(json!({ "missing": missing.component }));
        }
        let mut state = shared.lock();
        if state.stop.is_some() {
            return Err("an export is going on; start this one once it ends".to_string());
        }
        let held = shared.agents.exporting(&root)?;
        let (run, status) = shared.feed.numbered_reporter();
        let view = View {
            run,
            folder: root.to_string_lossy().into_owned(),
            file,
            name: app.name.clone(),
            state: Stands::Running,
            path: None,
            error: None,
        };
        let stop = Arc::new(AtomicBool::new(false));
        let job = Job {
            root,
            app,
            out,
            format,
            stop: Arc::clone(&stop),
            status,
        };
        let running = Arc::clone(shared);
        std::thread::Builder::new()
            .name("export".to_string())
            .spawn(move || running.run(&job, held))
            .map_err(|e| format!("the export could not start: {e}"))?;
        *state = State {
            view: Some(view.clone()),
            made: None,
            stop: Some(stop),
        };
        shared.tell(&state);
        Ok(json!(view))
    }

    // End the export going on. One that finished first stays.
    fn cancel(&self) -> Result<Value, String> {
        let state = self.0.lock();
        let stop = state.stop.as_ref().ok_or("no export is going on")?;
        stop.store(true, Ordering::Relaxed);
        Ok(Value::Null)
    }

    // Show the person the folder the last export made.
    fn reveal(&self) -> Result<Value, String> {
        let made = self.0.lock().made.clone();
        let made = made.ok_or("there is no finished export to show")?;
        let shown = opener::plain(&made);
        if !made.is_dir() {
            return Err(format!("{} is no longer there", shown.display()));
        }
        (self.0.system.show)(&made)
            .map_err(|e| format!("{} could not be shown: {e}", shown.display()))?;
        Ok(Value::Null)
    }

    // Forget how the last export ended.
    fn dismiss(&self) -> Result<Value, String> {
        let mut state = self.0.lock();
        if state.stop.is_some() {
            return Err("the export is still going on".to_string());
        }
        *state = State::default();
        self.0.tell(&state);
        Ok(Value::Null)
    }
}

impl Shared {
    // The folder exports of the project at `root` go to, and how each is
    // written there.
    fn output_of(&self, root: &Path) -> Result<(PathBuf, BundleFormat), String> {
        let settings = self.settings.in_project(root)?;
        let mut out = root.to_path_buf();
        // Part by part, as a resolved Windows path takes no `/`.
        out.extend(Path::new(&settings.export_folder(root)?).components());
        Ok((out, settings.export_format))
    }

    // Run `job`, with the project's files `held`, and tell how it ended.
    fn run(&self, job: &Job, held: Exporting) {
        let ended = self.export(job);
        // Let go of first, so a page told it ended may prompt.
        drop(held);
        let name = &job.app.name;
        let mut state = self.lock();
        state.stop = None;
        match ended {
            Ok(made) => {
                job.status.done(&format!("Exported {name}"));
                state.end(Stands::Done, |view| {
                    view.path = Some(opener::plain(&made).to_string_lossy().into_owned());
                });
                state.made = Some(made);
            }
            Err(Cut::Canceled) => {
                job.status.done(&format!("Canceled the export of {name}"));
                state.view = None;
            }
            Err(Cut::Failed(why)) => {
                job.status.failed(&format!("Could not export {name}"));
                state.end(Stands::Failed, |view| view.error = Some(why));
            }
        }
        self.tell(&state);
        self.over.notify_all();
    }

    // Export `job` to a new folder and return it, leaving nothing behind when
    // it does not finish.
    fn export(&self, job: &Job) -> Result<PathBuf, Cut> {
        let out = opener::plain(&job.out);
        let unfinished = folder::begin(&job.out, &slug(&job.app.name))
            .map_err(|e| Cut::Failed(format!("{} cannot be written to: {e}", out.display())))?;
        let cut = match self.build(job, &unfinished) {
            Ok(made) => return Ok(made),
            Err(cut) => cut,
        };
        let Err(e) = folder::discard(&unfinished) else {
            return Err(cut);
        };
        let why = match cut {
            Cut::Canceled => "The export was canceled.".to_string(),
            Cut::Failed(why) => why,
        };
        Err(Cut::Failed(format!(
            "{why}\nWhat it had written could not be removed ({e}) and is in {}",
            opener::plain(&unfinished).display()
        )))
    }

    // Export `job` into the folder `unfinished`, then give that its name.
    fn build(&self, job: &Job, unfinished: &Path) -> Result<PathBuf, Cut> {
        let program = self.system.program.as_ref();
        let program =
            program.ok_or_else(|| Cut::Failed("cn could not find its own program".to_string()))?;
        let mut command = Command::new(program);
        command
            .arg("export")
            .arg("-f")
            .arg(&job.app.path)
            .args(["--control", "stdio", "--format", job.format.key(), "--out"])
            .arg(unfinished)
            .current_dir(&job.root);
        let name = process::run(command, &job.stop, &job.status)?;
        let named = folder::retried(|| {
            // Held, so a cancel comes before the export is done or finds it so.
            let _state = self.lock();
            if job.stop.load(Ordering::Relaxed) {
                return Ok(None);
            }
            folder::finish(&job.out, unfinished, &name).map(Some)
        });
        match named {
            Ok(Some(made)) => Ok(made),
            Ok(None) => Err(Cut::Canceled),
            Err(e) => Err(Cut::Failed(format!(
                "the finished export could not be renamed: {e}"
            ))),
        }
    }

    // Tell the page where the export in `state` stands. Told with the state
    // held, so the page hears of changes in order.
    fn tell(&self, state: &State) {
        self.feed.publish(&Event::Export {
            export: state.view.as_ref(),
        });
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl State {
    // The export in view ended as `state`, which `with` says more of.
    fn end(&mut self, state: Stands, with: impl FnOnce(&mut View)) {
        if let Some(view) = &mut self.view {
            view.state = state;
            with(view);
        }
    }
}
