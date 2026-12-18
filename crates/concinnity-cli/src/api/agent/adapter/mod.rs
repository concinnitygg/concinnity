//! The boundary between a run and the agent program it drives: what to start,
//! how to tell it something, and what each line it writes means. Each agent
//! program has an adapter; nothing else knows its protocol.
//!
//!   claude  Claude Code, driven through its streamed JSON

mod claude;

use std::ffi::OsString;
use std::io;
use std::path::{Path, PathBuf};

use serde_json::Value;

pub(super) use claude::Claude;

use super::tools::Role;

/// The name the agent knows the server's tools under.
pub(super) const SERVER_NAME: &str = "concinnity";

/// What one agent of a prompt is started with.
pub(super) struct Brief {
    /// Which agent it is, which says the tools it is given.
    pub(super) role: Role,
    /// Its instructions, after the agent's own.
    pub(super) system: String,
    /// Where it reaches the server's tools, and the token it presents there.
    pub(super) tools_url: String,
    pub(super) token: String,
    pub(super) budget_usd: f64,
    pub(super) model: Option<String>,
}

/// Something the agent did, as a run folds it in.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Activity {
    /// A step, in a few words: a tool and what it works on.
    Step(String),
    /// Text the agent said.
    Said(String),
    /// What the run has cost so far.
    Spend { usd: f64, estimate: bool },
    /// A turn ended, with `error` when it failed.
    TurnEnded { error: Option<String> },
    /// It was let write the project's file at this path, as the project names
    /// it.
    Wrote(String),
    /// It asks whether it may run `tool` with `input`; the answer goes back
    /// under `request`.
    Permit {
        request: String,
        tool: String,
        input: Value,
    },
}

/// An agent program's protocol.
pub(super) trait Adapter: Send {
    /// The arguments it is started with for `brief`, writing any files they
    /// name in `dir`, which only this user reads and which goes when the run
    /// ends.
    ///
    /// # Errors
    ///
    /// When a file cannot be written.
    fn args(&self, brief: &Brief, dir: &Path) -> io::Result<Vec<OsString>>;
    /// The line that tells it `text`, as the user.
    fn message(&self, text: &str) -> String;
    /// What one line it wrote means.
    fn read(&mut self, line: &str) -> Vec<Activity>;
    /// The line that answers its `request` to run a tool with `input`: allowed,
    /// or refused for `refusal`.
    fn permit(&self, request: &str, input: &Value, refusal: Option<&str>) -> String;
}

/// The tools that write the file their input's `file_path` names.
pub(super) const WRITERS: [&str; 2] = ["Write", "Edit"];

/// The step a call of `tool` with `input` is, in a few words. `folder` is
/// left off the paths it names.
pub(super) fn step(tool: &str, input: &Value, folder: &Path) -> String {
    let file = || {
        input["file_path"]
            .as_str()
            .map_or_else(String::new, |path| relative(path, folder))
    };
    match tool {
        "Read" => format!("Reading {}", file()),
        "Write" => format!("Writing {}", file()),
        "Edit" => format!("Editing {}", file()),
        "Glob" | "Grep" => "Searching the project".to_string(),
        "docs" => match input["topics"].as_array() {
            Some(topics) if !topics.is_empty() => {
                let names: Vec<&str> = topics.iter().filter_map(Value::as_str).collect();
                format!("Reading the docs for {}", names.join(", "))
            }
            _ => "Reading the docs".to_string(),
        },
        "check" => "Checking the project".to_string(),
        "look" => "Looking at the result".to_string(),
        "plan" => "Planning the work".to_string(),
        "claim" => "Claiming more".to_string(),
        "ask" => "Asking you".to_string(),
        "done" => "Wrapping up".to_string(),
        other => format!("Using {other}"),
    }
}

// `path` as the project names it, when it is in `folder`.
fn relative(path: &str, folder: &Path) -> String {
    Path::new(path).strip_prefix(folder).map_or_else(
        |_| path.to_string(),
        |rest| rest.to_string_lossy().replace('\\', "/"),
    )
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
    real.strip_prefix(folder).map_or_else(
        |_| real.to_string_lossy().into_owned(),
        crate::authoring::slashed,
    )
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
    fn a_step_names_the_file_as_the_project_does() {
        let folder = Path::new("/work/arena");
        let input = json!({ "file_path": "/work/arena/scenes/hall.jsonl" });
        assert_eq!(step("Write", &input, folder), "Writing scenes/hall.jsonl");
        let elsewhere = json!({ "file_path": "/etc/hosts" });
        assert_eq!(step("Read", &elsewhere, folder), "Reading /etc/hosts");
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
        assert_eq!(step("Grep", &json!({}), folder), "Searching the project");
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
