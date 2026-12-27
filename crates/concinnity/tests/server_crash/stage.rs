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

use super::scenario::{Edit, Event, Files, PICTURE, PNG, Scenario, Sight};
use super::scenarios;

/// How long anything a scenario waits for may take. It is only ever reached
/// when something is wrong.
pub(crate) const LIMIT: Duration = Duration::from_mins(2);
const PAUSE: Duration = Duration::from_millis(50);

const PROJECT: &str = "project";
const HOME: &str = "home";
// Where the tools keep files of their own, in the project as in the home.
const TOOLS: &str = ".concinnity";
const MARKS: &str = "marks";
// What the planner was last told.
const TOLD: &str = "told";
// The name of the scenario, which the agents read.
const NAME: &str = "scenario";
const SERVER_LOG: &str = "server.log";
// The process id of the command an agent left running.
const SPAWNED: &str = "spawned";

/// The end of the name of a file not in place yet, beside the one it will be.
pub(crate) const PARTIAL: &str = ".cn-partial";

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
        for (path, text) in &scenario.start {
            if text == PICTURE {
                write_into(&project, path, PNG);
                continue;
            }
            write_into(&project, path, text);
        }
        write_into(root, NAME, scenario.name);
        fs::create_dir(root.join(MARKS)).expect("the marks' folder is made");
        // Any other agent program of this machine's is not looked for.
        let mut settings = json!({
            "agent": "claude",
            "agent_workers": scenario.tasks.len().max(1),
            "agents": {
                "claude": { "path": agent },
                "codex": { "path": root.join("no-such-program") },
            },
        });
        if !scenario.sandboxed {
            settings["agent_sandbox"] = json!(false);
        }
        if let Some(limit) = scenario.token_limit {
            settings["agent_token_limit"] = json!(limit);
        }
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

    /// The stage's own folder, beside the project.
    pub(crate) fn root(&self) -> &Path {
        &self.root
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

    /// Say that an agent left the command `pid` running.
    pub(crate) fn spawned(&self, pid: u32) {
        write_into(&self.root, SPAWNED, pid.to_string());
    }

    /// The process id of the command an agent left running, once it said it.
    pub(crate) fn spawned_pid(&self) -> Option<u32> {
        fs::read_to_string(self.root.join(SPAWNED))
            .ok()?
            .parse()
            .ok()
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

    /// The project's file at `path`, as it is.
    pub(crate) fn text(&self, path: &str) -> String {
        fs::read_to_string(self.project.join(path)).unwrap_or_default()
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
            // A new application's project is given a `.gitignore`, for the tools.
            if name.starts_with(TOOLS) || name == ".gitignore" {
                continue;
            }
            if !is_dir {
                let bytes = fs::read(&path).expect("the file reads");
                let text = if bytes == PNG {
                    PICTURE.to_string()
                } else {
                    String::from_utf8(bytes).expect("the file is text")
                };
                tree.insert(name, text);
            } else if fs::read_dir(&path).is_ok_and(|mut held| held.next().is_none()) {
                tree.insert(name + "/", String::new());
            }
        }
        tree
    }

    /// Whether `sight` is on the disk.
    pub(crate) fn sees(&self, sight: Sight, start: &Files) -> bool {
        let kept_in = |folder: &str| {
            let mut kept = walk(&self.home()).into_iter();
            kept.any(|(path, is_dir)| {
                !is_dir && path.parent().is_some_and(|within| within.ends_with(folder))
            })
        };
        match sight {
            Sight::Kept => kept_in("blobs"),
            Sight::Noted => kept_in("records"),
            Sight::Partial(file) => {
                let file = self.project.join(file);
                let name = file.file_name().expect("a name").to_string_lossy();
                file.with_file_name(format!(".{name}{PARTIAL}")).exists()
            }
            Sight::Gone(file) => !self.project.join(file).exists(),
            Sight::Written(file) => {
                let had = start.iter().find(|(path, _)| path == file);
                let had = had.map(|(_, text)| text.len() as u64);
                let now = fs::metadata(self.project.join(file)).ok();
                now.is_some_and(|now| Some(now.len()) != had)
            }
        }
    }

    /// Keep what the planner was told.
    pub(crate) fn tell(&self, told: &str) {
        write_into(&self.root, TOLD, told);
    }

    /// What the planner was last told.
    pub(crate) fn told(&self) -> String {
        fs::read_to_string(self.root.join(TOLD)).unwrap_or_default()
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
