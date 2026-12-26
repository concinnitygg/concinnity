//! The agent programs a prompt can run, and the boundary between a prompt and
//! the program it drives: where the program is, whether it is signed in, what
//! to start, how to tell it something, and what each line it writes means.
//! Each program is a provider here, and nothing outside this module knows its
//! name, its command line or its protocol. Adding one is a module and an entry
//! in `PROVIDERS`.
//!
//!   claude  Claude Code, driven through its streamed JSON
//!   codex   Codex, driven through its app server's JSON-RPC

mod claude;
mod codex;
mod offers;

use std::ffi::OsString;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use serde::Serialize;
use serde_json::Value;

use super::locate::Login;
use super::tools::Role;
use crate::authoring::slashed;

pub(super) use offers::{Choice, Offers};

/// The name the agent knows the server's tools under.
pub(super) const SERVER_NAME: &str = "concinnity";

// How long a program waits for one of the server's tools. Each has an end of its
// own, so this is well past a long one: a play that waits and then draws slowly.
// Both programs give up after a minute unless told.
const TOOL_TIME: Duration = Duration::from_hours(1);

/// Every agent program a prompt can run, the default first.
pub(super) const PROVIDERS: &[Provider] = &[claude::PROVIDER, codex::PROVIDER];

/// The provider named `id`.
pub(super) fn provider(id: &str) -> Option<&'static Provider> {
    PROVIDERS.iter().find(|provider| provider.id == id)
}

/// How a program's workers write the project's files.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Files {
    /// With the program's own file tools, each write asked of the server
    /// before it is made.
    Own,
    /// With the server's file tools, the program's own shell and file tools
    /// being off.
    Server,
}

/// An agent program: what the page shows of it, where it is looked for, and
/// how a prompt drives it.
pub(super) struct Provider {
    /// Its name in the settings and the page's methods, such as `claude`.
    pub(super) id: &'static str,
    /// What the page calls it.
    pub(super) name: &'static str,
    /// Its program's file name, without the `.exe` Windows adds.
    pub(super) program: &'static str,
    /// Where its installers put it, in a home folder, by its program's file
    /// name on this system, after `PATH`.
    pub(super) installed: fn(&Path, &str) -> Vec<PathBuf>,
    /// Whether the program at a path is signed in.
    pub(super) login: fn(&Path) -> Login,
    /// What the user does to set it up, in order, which Settings walks
    /// them through. The server keeps none of its secrets: signing in is the
    /// user's, with the program's own command.
    pub(super) setup: &'static [Setup],
    /// The environment variables its own sign-in may read, which are kept
    /// from every other provider's agents.
    pub(super) keys: &'static [&'static str],
    /// What the program at a path offers to run, asked of the program itself.
    pub(super) offers: fn(&Path) -> io::Result<Offers>,
    /// The efforts a model it does not list may take, least first.
    pub(super) efforts: &'static [&'static str],
    pub(super) files: Files,
    /// The adapter for one agent working in a folder.
    pub(super) adapter: fn(&Path) -> Box<dyn Adapter>,
}

/// One step of setting a provider up.
#[derive(Debug, Serialize)]
pub(super) struct Setup {
    /// What the step is, such as `Install Codex`.
    pub(super) title: &'static str,
    /// The one command the user runs for it on this machine, which the page
    /// offers to copy.
    pub(super) how: &'static str,
    /// What shows it done.
    pub(super) done: Done,
}

/// What shows a setup step done, as the page reads it from the provider's
/// standing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Done {
    /// The program is found.
    Found,
    /// The program is signed in.
    SignedIn,
}

/// The environment variables an agent of `id`'s is not given: every other
/// provider's keys.
pub(super) fn others_keys(id: &str) -> Vec<&'static str> {
    PROVIDERS
        .iter()
        .filter(|provider| provider.id != id)
        .flat_map(|provider| provider.keys.iter().copied())
        .collect()
}

/// What one agent of a prompt is started with.
pub(super) struct Brief {
    /// Which agent it is, which says the tools it is given.
    pub(super) role: Role,
    /// Its instructions, after the agent's own.
    pub(super) system: String,
    /// Where it reaches the server's tools, and the token it presents there.
    pub(super) tools_url: String,
    pub(super) token: String,
    /// The model it runs, and how.
    pub(super) choice: Choice,
    /// The project it works in.
    pub(super) folder: PathBuf,
}

/// How to start an agent: its arguments and the lines to write to it before
/// its first message. No secret goes on its command line or in its
/// environment, where what it runs could read it.
#[derive(Debug, Default)]
pub(super) struct Launch {
    pub(super) args: Vec<OsString>,
    pub(super) lines: Vec<String>,
}

/// What one line the agent wrote means: what it did, the lines to write back
/// to it at once, and what it asks leave to do.
#[derive(Debug, Default, PartialEq)]
pub(super) struct Read {
    pub(super) activities: Vec<Activity>,
    pub(super) replies: Vec<String>,
    pub(super) permits: Vec<Permit>,
    /// The requests under which it was let write a file, whose writes are
    /// now done.
    pub(super) done: Vec<String>,
}

impl From<Vec<Activity>> for Read {
    fn from(activities: Vec<Activity>) -> Self {
        Self {
            activities,
            ..Self::default()
        }
    }
}

/// Something the agent did, as a run folds it in.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Activity {
    /// A step, in a few words: a tool and what it works on.
    Step(String),
    /// Text the agent said.
    Said(String),
    /// The tokens its program has used so far, from its start: those read
    /// afresh and those written, without input read back from its cache.
    Spend { tokens: u64 },
    /// A turn ended, with `error` when it failed.
    TurnEnded { error: Option<String> },
    /// It was let write the project's file at this path, as the project names
    /// it.
    Wrote(String),
}

/// The agent asks whether it may do what it `wants`; the answer goes back
/// under `request`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Permit {
    pub(super) request: String,
    pub(super) wants: Wants,
}

/// What an agent asks to do with its program's own tools, in the server's
/// terms, whatever the program calls them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Wants {
    /// To read or search outside the project, which only asks there.
    Read,
    /// To write the file at a full path, or a write that names none.
    Write(Option<String>),
    /// To run a tool no task may, named as the program names it.
    Other(String),
}

/// An agent program's protocol, for one agent.
pub(super) trait Adapter: Send {
    /// How it is started for `brief`, writing any files that names in `dir`,
    /// which only this user reads and which goes when the agent ends.
    ///
    /// # Errors
    ///
    /// When a file cannot be written.
    fn start(&mut self, brief: &Brief, dir: &Path) -> io::Result<Launch>;
    /// The lines that tell it `text`, as the user: none yet when it is not
    /// ready, and then with a later read's replies.
    fn message(&mut self, text: &str) -> Vec<String>;
    /// What one line it wrote means.
    fn read(&mut self, line: &str) -> Read;
    /// The lines that answer its `request`: allowed, or refused for
    /// `refusal`.
    fn permit(&mut self, request: &str, refusal: Option<&str>) -> Vec<String>;
    /// The lines that end the turn going on, for a program that has such a
    /// line, sent before it is killed.
    fn interrupt(&mut self) -> Vec<String>;
}

/// What a step does to a file, in the words the page shows.
#[derive(Clone, Copy)]
pub(super) enum FileStep {
    Reading,
    Writing,
    Editing,
}

/// The step of doing `what` to the file at `path`, with `folder` left off
/// it. A provider whose own tools work on files names their steps with this.
pub(super) fn file_step(what: FileStep, path: Option<&str>, folder: &Path) -> String {
    let verb = match what {
        FileStep::Reading => "Reading",
        FileStep::Writing => "Writing",
        FileStep::Editing => "Editing",
    };
    let path = path.map_or_else(String::new, |path| relative(path, folder));
    format!("{verb} {path}")
}

/// The step of searching the project.
pub(super) const SEARCHING: &str = "Searching the project";

/// The step a call of the server's `tool` with `input` is, in a few words,
/// or of another tool by its name. `folder` is left off the paths it names.
pub(super) fn step(tool: &str, input: &Value, folder: &Path) -> String {
    let path = input["path"].as_str();
    match tool {
        "find" | "search" => SEARCHING.to_string(),
        "docs" => match input["topics"].as_array() {
            Some(topics) if !topics.is_empty() => {
                let names: Vec<&str> = topics.iter().filter_map(Value::as_str).collect();
                format!("Reading the docs for {}", names.join(", "))
            }
            _ => "Reading the docs".to_string(),
        },
        "read" => file_step(FileStep::Reading, path, folder),
        "write" => file_step(FileStep::Writing, path, folder),
        "edit" => file_step(FileStep::Editing, path, folder),
        "check" => "Checking the project".to_string(),
        "look" => "Looking at the result".to_string(),
        "play" => "Playing the app".to_string(),
        "plan" => "Planning the work".to_string(),
        "claim" => "Claiming more".to_string(),
        "ask" => "Asking you".to_string(),
        "done" => "Wrapping up".to_string(),
        other => format!("Using {other}"),
    }
}

// `path` as the project names it, when it is in `folder`.
fn relative(path: &str, folder: &Path) -> String {
    Path::new(path)
        .strip_prefix(folder)
        .map_or_else(|_| path.to_string(), slashed)
}

/// The file at `path` as the project in `folder` names it, as the journal
/// does: where it really lands, through any link on the way, as a temporary
/// folder often is one, or a link to what is not there yet. A file or
/// folders not there yet are found by the nearest folder above them that
/// is. A path that cannot be followed is named as `..` and the path, which is
/// never a project file.
pub(super) fn project_path(path: &str, folder: &Path) -> String {
    let Some(real) = real_path(Path::new(path)) else {
        return format!("../{path}");
    };
    real.strip_prefix(folder)
        .map_or_else(|_| real.to_string_lossy().into_owned(), slashed)
}

/// Whether `path`, relative to a project, stays in it: it neither climbs out
/// nor starts at a root, as [`project_path`] names what is outside.
pub(super) fn in_project(path: &Path) -> bool {
    path.components()
        .all(|part| matches!(part, Component::Normal(_)))
}

// How many links one path may pass through, as systems allow.
const LINKS: usize = 40;

// `path` with the nearest part of it that is there resolved, links and all,
// and the rest joined on. A link to what is not there is followed to it.
// `None` when the rest climbs with `..` or the links go round.
fn real_path(path: &Path) -> Option<PathBuf> {
    let mut rest = Vec::new();
    let mut at = path.to_path_buf();
    let mut links = 0;
    loop {
        if let Ok(mut real) = at.canonicalize() {
            real.extend(rest.iter().rev());
            return Some(real);
        }
        if at.is_symlink() {
            links += 1;
            if links > LINKS {
                return None;
            }
            let target = std::fs::read_link(&at).ok()?;
            at = at.parent()?.join(target);
            continue;
        }
        rest.push(at.file_name()?.to_owned());
        at = at.parent()?.to_path_buf();
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn an_agent_is_given_no_other_providers_keys() {
        let kept = others_keys("codex");
        assert!(kept.contains(&"ANTHROPIC_API_KEY"));
        assert!(!kept.contains(&"OPENAI_API_KEY"));
        // Each provider shows how to find it and to sign in.
        for provider in PROVIDERS {
            let done: Vec<Done> = provider.setup.iter().map(|step| step.done).collect();
            assert_eq!(done, [Done::Found, Done::SignedIn], "{}", provider.id);
        }
    }

    #[test]
    fn a_step_names_the_file_as_the_project_does() {
        let folder = Path::new("/work/arena");
        let input = json!({ "path": "/work/arena/scenes/hall.jsonl" });
        assert_eq!(step("write", &input, folder), "Writing scenes/hall.jsonl");
        let elsewhere = json!({ "path": "/etc/hosts" });
        assert_eq!(step("read", &elsewhere, folder), "Reading /etc/hosts");
    }

    #[test]
    fn a_written_file_is_named_as_the_journal_names_it() {
        let tree = concinnity_testing::TempTree::new();
        tree.write("scenes/hall.jsonl", "[]\n");
        let folder = tree.path().canonicalize().unwrap();
        let named = |path: &Path| project_path(path.to_str().unwrap(), &folder);
        assert_eq!(named(&tree.join("scenes/hall.jsonl")), "scenes/hall.jsonl");
        assert_eq!(named(&tree.join("scenes/new.jsonl")), "scenes/new.jsonl");
        assert_eq!(named(&folder.join("app.jsonl")), "app.jsonl");
        let elsewhere = concinnity_testing::TempTree::new();
        elsewhere.write("x.jsonl", "[]\n");
        assert!(Path::new(&named(&elsewhere.join("x.jsonl"))).is_absolute());
    }

    #[test]
    fn a_step_names_the_pages_and_the_servers_tools() {
        let folder = Path::new("/p");
        let topics = json!({ "topics": ["PointLight", "Prop"] });
        assert_eq!(
            step("docs", &topics, folder),
            "Reading the docs for PointLight, Prop"
        );
        assert_eq!(step("docs", &json!({}), folder), "Reading the docs");
        assert_eq!(step("check", &json!({}), folder), "Checking the project");
        assert_eq!(step("search", &json!({}), folder), "Searching the project");
        assert_eq!(step("Lookup", &json!({}), folder), "Using Lookup");
    }

    #[cfg(unix)]
    #[test]
    fn a_new_file_through_a_link_is_named_where_it_lands() {
        let tree = concinnity_testing::TempTree::new();
        tree.write("scenes/hall.jsonl", "");
        tree.write("areas/market/market.jsonl", "");
        std::os::unix::fs::symlink("../../scenes", tree.join("areas/market/link")).unwrap();
        let folder = tree.path().canonicalize().unwrap();
        let through = folder.join("areas/market/link/new/x.jsonl");
        assert_eq!(
            project_path(&through.to_string_lossy(), &folder),
            "scenes/new/x.jsonl"
        );
        let climbing = folder.join("areas/new/../../x.jsonl");
        assert!(project_path(&climbing.to_string_lossy(), &folder).contains(".."));
    }

    // A link to a file not there yet is judged by where a write through it
    // lands, not by its own name.
    #[cfg(unix)]
    #[test]
    fn a_link_to_nothing_is_named_where_it_points() {
        let tree = concinnity_testing::TempTree::new();
        let outside = concinnity_testing::TempTree::new();
        tree.write("areas/market/market.jsonl", "");
        let folder = tree.path().canonicalize().unwrap();
        let link = folder.join("areas/market/stall.jsonl");
        std::os::unix::fs::symlink(outside.join("gone/x.jsonl"), &link).unwrap();
        let named = project_path(&link.to_string_lossy(), &folder);
        assert!(Path::new(&named).is_absolute(), "{named}");
        assert!(named.ends_with("gone/x.jsonl"), "{named}");
        // One inside the project is named as its target.
        let inside = folder.join("areas/market/inside.jsonl");
        std::os::unix::fs::symlink("../../scenes/new.jsonl", &inside).unwrap();
        tree.write("scenes/hall.jsonl", "");
        assert_eq!(
            project_path(&inside.to_string_lossy(), &folder),
            "scenes/new.jsonl"
        );
        // Links that go round are never followed into the project.
        let round = folder.join("areas/market/round.jsonl");
        std::os::unix::fs::symlink("round.jsonl", &round).unwrap();
        assert!(
            project_path(&round.to_string_lossy(), &folder).starts_with("../"),
            "never a project file"
        );
        assert!(project_path("round.jsonl", &folder).starts_with("../"));
    }
}
