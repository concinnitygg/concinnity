// The app a capture or a comparison runs, and the `cn` that runs it.

use std::ffi::OsStr;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use serde_json::Value;

// The world a run without a file of its own uses: the only one in the
// repository, which brings a benchmark and needs no other files.
const DEFAULT_FILE: &str = "crates/concinnity/examples/planet/planet.jsonl";

/// What the commands that run an app take.
#[derive(clap::Args)]
pub(crate) struct RunArgs {
    /// The .jsonl file to run [default: the planet example, or for `noise` a
    /// still room]
    file: Option<PathBuf>,
    /// Seconds into the run, on the simulation clock, to save the frame at
    #[arg(long, value_name = "SECONDS", default_value = "4", value_parser = seconds)]
    pub(crate) at: f32,
    /// Build with optimizations a debug build leaves out, and without its checks
    #[arg(long)]
    pub(crate) release: bool,
    /// Stop a run that has not ended after this many seconds
    #[arg(long, value_name = "SECONDS", default_value = "900")]
    timeout: u64,
    /// Open each run's window in front with focus, as a run of your own does,
    /// and as a `cn` from before it took `--background` must
    #[arg(long)]
    pub(crate) foreground: bool,
    /// More flags for `cn bench`, after `--`
    #[arg(last = true, value_name = "FLAGS")]
    flags: Vec<String>,
}

/// A moment of a run, as a command line gives it.
pub(crate) fn seconds(value: &str) -> Result<f32, String> {
    value
        .parse()
        .ok()
        .filter(|s: &f32| s.is_finite() && *s >= 0.0)
        .ok_or_else(|| "not a number of seconds".to_string())
}

impl RunArgs {
    pub(crate) fn app(&self, root: &Path) -> io::Result<App> {
        self.app_or(root, DEFAULT_FILE)
    }

    /// The app to run, `default` in the checkout when none is named.
    pub(crate) fn app_or(&self, root: &Path, default: &str) -> io::Result<App> {
        App::at(self.file.as_deref().unwrap_or(&root.join(default)), root)
    }

    /// The flags each run takes: the person's, and the one that keeps its
    /// window in the background unless they asked for it in front.
    pub(crate) fn flags(&self) -> Vec<String> {
        let mut flags = self.flags.clone();
        if !self.foreground {
            flags.push("--background".to_string());
        }
        flags
    }

    pub(crate) fn timeout(&self) -> Duration {
        Duration::from_secs(self.timeout)
    }
}

/// A `.jsonl` file and the folder of the project it is in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct App {
    pub(crate) file: PathBuf,
    pub(crate) project: PathBuf,
}

impl App {
    fn at(file: &Path, root: &Path) -> io::Result<Self> {
        let file = std::path::absolute(file)?;
        if !file.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("there is no file {}", file.display()),
            ));
        }
        Ok(Self {
            project: project_of(root, &file),
            file,
        })
    }

    /// The same app in `tree`, a copy of the checkout at `root` as another
    /// commit has it. An app outside the checkout, or one that commit does not
    /// have, is the same files for both.
    pub(crate) fn in_tree(&self, root: &Path, tree: &Path) -> Self {
        let moved = |path: &Path| path.strip_prefix(root).ok().map(|path| tree.join(path));
        match (moved(&self.file), moved(&self.project)) {
            (Some(file), Some(project)) if file.is_file() => Self { file, project },
            _ => self.clone(),
        }
    }
}

// The project `file` is in: the folder that holds the assets folder it is
// under, else the checkout for a file in it, else the file's own folder.
fn project_of(root: &Path, file: &Path) -> PathBuf {
    let own = file.parent().unwrap_or(root);
    let outer = if file.starts_with(root) { root } else { own };
    own.ancestors()
        .find(|dir| dir.file_name() == Some(OsStr::new("assets")))
        .and_then(Path::parent)
        .unwrap_or(outer)
        .to_path_buf()
}

/// Build `cn` from the checkout or copy of it at `tree` and return where it
/// is. It builds into `target`, or where the checkout's builds go.
pub(crate) fn build_cn(tree: &Path, target: Option<&Path>, release: bool) -> io::Result<PathBuf> {
    let mut command = Command::new("cargo");
    // The features the checks build with, so a checked tree is built already.
    command.args(["build", "--locked", "--all-features", "-p", "concinnity"]);
    command.args(["--bin", "cn"]);
    if release {
        command.arg("--release");
    }
    println!("building cn in {}", tree.display());
    command.arg("--message-format=json-render-diagnostics");
    if let Some(target) = target {
        command.arg("--target-dir").arg(target);
    }
    let out = command
        .current_dir(tree)
        .stderr(Stdio::inherit())
        .output()
        .map_err(|e| io::Error::new(e.kind(), format!("could not run `cargo`: {e}")))?;
    if !out.status.success() {
        return Err(io::Error::other(format!(
            "cn does not build in {}",
            tree.display()
        )));
    }
    executable(&String::from_utf8_lossy(&out.stdout))
        .ok_or_else(|| io::Error::other("cargo did not say where it built cn"))
}

// Where cargo's `messages` say it built `cn`.
fn executable(messages: &str) -> Option<PathBuf> {
    messages.lines().find_map(|line| {
        let message: Value = serde_json::from_str(line).ok()?;
        let built = message["target"]["name"] == "cn";
        built
            .then(|| message["executable"].as_str().map(PathBuf::from))
            .flatten()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_testing::TempTree;

    #[test]
    fn a_files_project_is_the_folder_its_paths_start_from() {
        let root = Path::new("/repo");
        let project = |file: &str| project_of(root, Path::new(file));
        assert_eq!(
            project("/apps/arena/assets/props/a.jsonl"),
            Path::new("/apps/arena")
        );
        assert_eq!(project("/repo/crates/x/planet.jsonl"), root);
        assert_eq!(project("/tmp/a.jsonl"), Path::new("/tmp"));
    }

    // The other side of a comparison runs its own copy of what the change may
    // have edited, and the one copy there is of anything else.
    #[test]
    fn an_app_moves_to_a_tree_that_has_it() {
        let dir = TempTree::new();
        for file in [
            "repo/worlds/a.jsonl",
            "repo/worlds/new.jsonl",
            "copy/worlds/a.jsonl",
            "else/a.jsonl",
        ] {
            dir.write(file, "");
        }
        let (root, copy) = (dir.join("repo"), dir.join("copy"));
        let app = |file: &str| App::at(&dir.join(file), &root).unwrap();
        assert_eq!(
            app("repo/worlds/a.jsonl").in_tree(&root, &copy),
            App {
                file: copy.join("worlds/a.jsonl"),
                project: copy.clone()
            }
        );
        for file in ["repo/worlds/new.jsonl", "else/a.jsonl"] {
            assert_eq!(app(file).in_tree(&root, &copy), app(file));
        }
        assert!(App::at(&dir.join("gone.jsonl"), &root).is_err());
    }

    #[test]
    fn the_built_binary_is_the_one_cargo_names() {
        let messages = r#"{"reason":"compiler-artifact","target":{"name":"concinnity"},"executable":null}
{"reason":"compiler-artifact","target":{"name":"cn"},"executable":"/t/debug/cn"}
{"reason":"build-finished","success":true}"#;
        assert_eq!(executable(messages), Some("/t/debug/cn".into()));
        assert_eq!(executable("{}"), None);
    }
}
