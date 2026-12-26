//! The folder one scenario plays in: a project, a home directory for its
//! server, and the marks by which the test and the stand-in agents wait for
//! each other.

use std::collections::BTreeMap;
use std::fmt::Display;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use concinnity_testing::write_into;
use serde_json::json;

use super::scenario::{Edit, Event, Scenario, start};
use super::scenarios;

/// How long anything a scenario waits for may take. It is only ever reached
/// when something is wrong.
const LIMIT: Duration = Duration::from_mins(2);
const PAUSE: Duration = Duration::from_millis(50);

const PROJECT: &str = "project";
const HOME: &str = "home";
// Where the tools keep files of their own, in the project as in the home.
const TOOLS: &str = ".concinnity";
const MARKS: &str = "marks";
// The name of the scenario, which the agents read.
const NAME: &str = "scenario";
const SERVER_LOG: &str = "server.log";

/// The project by path, without what the tools keep in it, each file with its
/// text, and each folder that holds nothing as itself with a `/`.
pub(crate) type Tree = BTreeMap<String, String>;

/// Where a scenario plays.
pub(crate) struct Stage {
    root: PathBuf,
    project: PathBuf,
}

impl Stage {
    /// Set `scenario` up in the empty folder `root`, with `agent` the program
    /// its server runs.
    pub(crate) fn set(root: &Path, scenario: &Scenario, agent: &Path) -> Self {
        let project = root.join(PROJECT);
        for (path, text) in start() {
            write_into(&project, &path, text);
        }
        write_into(root, NAME, scenario.name);
        fs::create_dir(root.join(MARKS)).expect("the marks' folder is made");
        // Any other agent program of this machine's is not looked for.
        let settings = json!({
            "agent": "claude",
            "agent_workers": scenario.tasks.len(),
            "agents": {
                "claude": { "path": agent },
                "codex": { "path": root.join("no-such-program") },
            },
        });
        let kept = root.join(HOME).join(TOOLS);
        write_into(&kept, "settings.json", settings.to_string());
        Self {
            root: root.to_path_buf(),
            project,
        }
    }

    /// The stage that `path` is somewhere in.
    pub(crate) fn around(path: &Path) -> Self {
        let root = path
            .ancestors()
            .find(|folder| folder.join(NAME).is_file())
            .expect("a stage around it");
        Self {
            root: root.to_path_buf(),
            project: root.join(PROJECT),
        }
    }

    /// The scenario it is set for.
    pub(crate) fn scenario(&self) -> Scenario {
        let name = fs::read_to_string(self.root.join(NAME)).expect("the scenario's name");
        scenarios::all()
            .into_iter()
            .find(|scenario| scenario.name == name)
            .expect("the scenario")
    }

    pub(crate) fn project(&self) -> &Path {
        &self.project
    }

    pub(crate) fn home(&self) -> PathBuf {
        self.root.join(HOME)
    }

    /// A file for a server's stderr, after what an earlier one wrote.
    pub(crate) fn server_log(&self) -> io::Result<fs::File> {
        let mut log = fs::OpenOptions::new();
        log.create(true)
            .append(true)
            .open(self.root.join(SERVER_LOG))
    }

    /// What its servers wrote to stderr.
    pub(crate) fn logged(&self) -> String {
        fs::read_to_string(self.root.join(SERVER_LOG)).unwrap_or_default()
    }

    /// Say that `event` happened.
    pub(crate) fn mark(&self, event: Event) {
        write_into(&self.root.join(MARKS), &event.mark(), "");
    }

    /// Whether `event` happened.
    pub(crate) fn has(&self, event: Event) -> bool {
        self.root.join(MARKS).join(event.mark()).exists()
    }

    /// Wait in an agent for `event`, ending with the stage when that goes
    /// first.
    pub(crate) fn wait_for(&self, event: Event) {
        let what = format!("waiting for {}", event.mark());
        let happened = until(what, || {
            if self.has(event) {
                Ok(Look::Is(()))
            } else if self.root.join(MARKS).exists() {
                Ok(Look::NotYet("it did not happen".to_string()))
            } else {
                Err("the stage is gone".to_string())
            }
        });
        happened.expect("it happens");
    }

    /// Make the user's `edit`.
    pub(crate) fn edit(&self, edit: &Edit) {
        let file = self.project.join(edit.file);
        let text = fs::read_to_string(&file).expect("the file to edit reads");
        fs::write(file, text + &edit.line).expect("the edit is written");
        self.mark(Event::Edited);
    }

    /// The project as it is.
    pub(crate) fn tree(&self) -> Tree {
        let mut tree = Tree::new();
        for (path, is_dir) in walk(&self.project) {
            let name = path
                .strip_prefix(&self.project)
                .expect("under the project")
                .to_string_lossy()
                .replace('\\', "/");
            if name.starts_with(TOOLS) {
                continue;
            }
            if !is_dir {
                tree.insert(name, fs::read_to_string(&path).expect("the file reads"));
            } else if fs::read_dir(&path).is_ok_and(|mut held| held.next().is_none()) {
                tree.insert(name + "/", String::new());
            }
        }
        tree
    }

    /// When the prompt `run` last noted that its server runs, in nanoseconds
    /// since the Unix epoch. A server that starts tells by it what changed
    /// after the last one stopped.
    pub(crate) fn last_alive(&self, run: &str) -> Option<u128> {
        let name = format!("{run}.alive");
        let (path, _) = walk(&self.home())
            .into_iter()
            .find(|(path, _)| path.ends_with(&name))?;
        fs::read_to_string(path).ok()?.parse().ok()
    }
}

// Every file and folder under `dir`, and whether it is a folder. What goes
// while it is read is left out.
fn walk(dir: &Path) -> Vec<(PathBuf, bool)> {
    let mut found = Vec::new();
    let mut folders = vec![dir.to_path_buf()];
    while let Some(folder) = folders.pop() {
        for entry in fs::read_dir(folder).into_iter().flatten().flatten() {
            let is_dir = entry.file_type().is_ok_and(|kind| kind.is_dir());
            if is_dir {
                folders.push(entry.path());
            }
            found.push((entry.path(), is_dir));
        }
    }
    found
}

/// What one look at something waited for found.
pub(crate) enum Look<T> {
    /// What was waited for.
    Is(T),
    /// Not that yet, and how things stand instead.
    NotYet(String),
}

/// Call `look` until it finds what is waited for, and return that.
///
/// # Errors
///
/// When `look` fails, or finds it not for longer than anything should take.
pub(crate) fn until<T>(
    what: impl Display,
    mut look: impl FnMut() -> Result<Look<T>, String>,
) -> Result<T, String> {
    let deadline = Instant::now() + LIMIT;
    loop {
        match look() {
            Ok(Look::Is(value)) => return Ok(value),
            Ok(Look::NotYet(_)) if Instant::now() < deadline => std::thread::sleep(PAUSE),
            Ok(Look::NotYet(stands)) => {
                let limit = LIMIT.as_secs();
                return Err(format!("{what}: gave up after {limit} s: {stands}"));
            }
            Err(why) => return Err(format!("{what}: {why}")),
        }
    }
}
