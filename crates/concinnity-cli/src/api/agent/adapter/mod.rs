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

use super::scope::Scope;

/// The name the agent knows the server's tools under.
pub(super) const SERVER_NAME: &str = "concinnity";

/// What one run's agent is started with.
pub(super) struct Brief {
    /// The project folder it works in.
    pub(super) folder: PathBuf,
    /// Its instructions, after the agent's own.
    pub(super) system: String,
    /// Where it reaches the server's tools, and the token it presents there.
    pub(super) tools_url: String,
    pub(super) token: String,
    pub(super) budget_usd: f64,
    pub(super) model: Option<String>,
    /// What it may write.
    pub(super) scope: Scope,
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
    /// It set out to write the file at this path, named as the project names
    /// it when it is in the project.
    Wrote(String),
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
}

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
/// does, also when `path` names the folder through a link, as a temporary
/// folder's often is. A file that is not there yet is found by its parent.
pub(super) fn project_path(path: &str, folder: &Path) -> String {
    let path = Path::new(path);
    let real = path.canonicalize().ok().or_else(|| {
        let parent = path.parent()?.canonicalize().ok()?;
        Some(parent.join(path.file_name()?))
    });
    let named = real.as_deref().unwrap_or(path);
    named.strip_prefix(folder).map_or_else(
        |_| named.to_string_lossy().into_owned(),
        crate::authoring::slashed,
    )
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
}
