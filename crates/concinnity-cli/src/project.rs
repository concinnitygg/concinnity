//! The project a dev session works on.
//!
//! It is the one state tree its builds, runs, and sessions address, opened by
//! the binary at startup.
//!
//! Every tier below this one takes its paths as arguments: the cook is handed
//! the tree it builds into, the engine's `Runtime` carries the one it runs against,
//! and the two content-addressed caches are told which files they are. What
//! remains is that a dev session works on exactly one project for the length of
//! a process, and that the hot-reload passes and the background workers all
//! reach for it from places with no caller to thread it
//! down from.
//!
//! So the session holds it, and the `cn` binary [`open`]s it once at
//! startup from whatever directory it decided the project lives in.
//! [`tree_for`] is the one place a project folder becomes a tree: its content
//! root is that folder, which every path in its files is read from, and its
//! builds and runs write to a folder of the project's own in the tool's
//! per-user folder.
//!
//! The folder may hold anything else beside the project, a whole repository
//! among them, so content is looked for in two places only: the `.jsonl` files
//! at its top that declare an `AppConfig`, one for each application, and the
//! assets folder ([`assets_of`]), which holds everything they are made of.

use concinnity_host::store::paths::StateTree;
use concinnity_host::store::source::{LIBRARY_MARKER, Root, TOOL_ARCHIVE_DIR};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

mod layout;
mod outputs;
mod saves;

pub(crate) use layout::Layout;
pub(crate) use outputs::{
    REBUILT, RECORD, clear_build_apart, kept_as, projects_in, recorded, tree_building_apart,
    tree_kept_in,
};
pub use outputs::{tree_apart, tree_for};
pub(crate) use saves::{kept as saves_kept, tree_running};

/// The name of the folder of a project that holds what its applications are
/// made of, the `.jsonl` files they include and the files those name, unless
/// the project's settings name another.
pub const ASSETS_DIR: &str = crate::settings::DEFAULT_ASSETS_DIR;

/// The name of the assets folder of the project in `folder`: the one its
/// `assets_dir` setting names, else [`ASSETS_DIR`].
///
/// # Errors
///
/// When the project's settings file cannot be read or used: nothing is read
/// from a folder the project may not mean.
pub fn assets_name(folder: &Path) -> std::io::Result<String> {
    // The home directory's `.concinnity` is the tool's own, and no project's.
    if is_home(folder) {
        return Ok(ASSETS_DIR.to_string());
    }
    crate::settings::assets_dir_in(folder)
}

/// The assets folder of the project in `folder`.
///
/// # Errors
///
/// As [`assets_name`].
pub fn assets_of(folder: &Path) -> std::io::Result<PathBuf> {
    Ok(folder.join(assets_name(folder)?))
}

/// The folder of the project in `folder` that its archived applications are in.
pub(crate) fn archive_dir(folder: &Path) -> PathBuf {
    folder.join(LIBRARY_MARKER).join(TOOL_ARCHIVE_DIR)
}

/// The folder among a project's outputs that the worlds previewing an agent's
/// work are written to.
pub(crate) const PREVIEW_DIR: &str = "preview";

/// The folder the worlds that preview an agent's work are written to, for the
/// project in `folder`: one among what the tools write for it.
pub(crate) fn previews_of(folder: &Path) -> PathBuf {
    outputs::outputs_of(folder).join(PREVIEW_DIR)
}

/// The file `name` that the tools keep about the project in `folder`, apart
/// from it: beside its outputs.
pub(crate) fn kept_apart(folder: &Path, name: &str) -> PathBuf {
    outputs::outputs_of(folder).join(name)
}

/// Check that no link leads the preview folder `previews` of the project in
/// `folder` out of it, for a machine with no per-user folder, where the tools
/// keep it in the project. One kept elsewhere is the tools' own and passes.
///
/// # Errors
///
/// When a link on its way leads out of the project or cannot be read.
pub(crate) fn previews_stay(folder: &Path, previews: &Path) -> std::io::Result<()> {
    match previews.strip_prefix(folder) {
        Ok(within) => concinnity_host::store::links::stay_in(folder, within),
        Err(_) => Ok(()),
    }
}

// The open project's tree.
fn opened() -> &'static Mutex<Option<StateTree>> {
    static OPENED: OnceLock<Mutex<Option<StateTree>>> = OnceLock::new();
    OPENED.get_or_init(|| Mutex::new(None))
}

/// Open `tree` as this session's project and point the build cache at the
/// segment it names, unless a link leads what it generates elsewhere: a command
/// that only reads the project then goes without, and one that builds or runs it
/// refuses. Until a host calls this the session has no project: every
/// build resolves no path, has nowhere to write blobs, and warms nothing.
pub fn open(tree: StateTree) {
    match tree.check_generated() {
        Ok(()) => concinnity_cook::cache::anchor(&tree.build_cache_path()),
        Err(e) => {
            tracing::warn!("build cache: not used, since {e}");
            concinnity_cook::cache::clear_anchor();
        }
    }
    *opened()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(tree);
}

/// [`open`] the project in `folder` with the tree [`tree_for`] gives it.
#[cfg(test)]
pub(crate) fn open_at(folder: &Path) {
    open(tree_for(folder).expect("the project's settings"));
}

/// Check a project's `tree` and make it ready, before a build or a run writes
/// under it:
/// that no link leads what is written out of the root it is written under, and
/// that the folder a project's outputs go to is there and holds what an earlier
/// version kept in the project.
///
/// # Errors
///
/// When a link leads out or cannot be read, or the folder cannot be written.
pub(crate) fn prepare(tree: &StateTree) -> std::io::Result<()> {
    tree.check_generated()?;
    outputs::settle(tree)
}

/// [`prepare`] the open project.
///
/// # Errors
///
/// As [`prepare`], and when the session has no project.
pub(crate) fn prepare_open() -> std::io::Result<StateTree> {
    let tree = require_open()?;
    prepare(&tree)?;
    Ok(tree)
}

/// Whether `folder` is the person's home directory, which is no project: its
/// `.concinnity` folder is the tool's own. The binary opens no project there,
/// so nothing is built, cached or reported into it.
pub fn is_home(folder: &Path) -> bool {
    crate::per_user::is_home(folder)
}

/// Close the session's project, leaving it with none.
pub fn close() {
    concinnity_cook::cache::clear_anchor();
    *opened()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
}

/// The session's project, or `None` when nothing opened one.
pub fn tree() -> Option<StateTree> {
    opened()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// The folder of the session's project, which is its content root: what every
/// path in its files is read from.
pub(crate) fn folder() -> Option<PathBuf> {
    tree().map(|tree| tree.content_root().to_path_buf())
}

/// [`folder`], or the working directory for a session with no project.
pub(crate) fn folder_or_cwd() -> PathBuf {
    folder().unwrap_or_else(|| PathBuf::from("."))
}

// The open project, or the error a command reports when the session has none:
// every build writes into a tree, so there is nothing sensible to do without
// one.
fn require_open() -> std::io::Result<StateTree> {
    tree().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "no project state directory to build into",
        )
    })
}

/// The `data/` a build writes its blobs into, and a run reads them from.
pub(crate) fn data_dir() -> Option<PathBuf> {
    tree().map(|tree| tree.data_dir())
}

/// The tree of the project in `folder` for what an agent has built, checked or
/// played: [`tree_for`], reading only what `Layout::seen` names.
///
/// # Errors
///
/// As [`tree_for`] and `Layout::of`.
pub fn tree_seen(folder: &Path) -> std::io::Result<StateTree> {
    Ok(tree_for(folder)?.only(Layout::of(folder)?.seen()))
}

/// The tree of the project in `folder` for a session a server opens, which an
/// agent may look at and play: [`tree_seen`], but for the demo, which no agent
/// writes and which reads the whole of its own folder.
///
/// # Errors
///
/// As [`tree_seen`].
pub(crate) fn tree_served(folder: &Path) -> std::io::Result<StateTree> {
    if crate::demo::is_at(folder) {
        tree_for(folder)
    } else {
        tree_seen(folder)
    }
}

/// What a build of the session's project reads its files from.
pub(crate) fn root() -> Option<Root> {
    tree().map(|tree| tree.root().clone())
}

/// What a build of the project in `folder` reads its files from: the session's
/// project's when it is that one, else the folder, with presets found by name in
/// its assets folder, so nothing else in it is walked.
pub(crate) fn root_of(folder: &Path) -> Root {
    match tree().filter(|tree| tree.content_root() == folder) {
        Some(tree) => tree.root().clone(),
        None => Root::at(folder)
            .with_presets(assets_of(folder).unwrap_or_else(|_| folder.join(ASSETS_DIR))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn a_preview_folder_in_the_project_may_not_be_a_link_out() {
        let dir = concinnity_testing::TempTree::new();
        dir.write("arena/app.jsonl", "");
        dir.write("outside/kept", "");
        let project = dir.join("arena");
        let previews = project.join("preview");
        assert!(previews_stay(&project, &previews).is_ok());
        assert!(previews_stay(&project, &dir.join("tools/preview")).is_ok());
        std::os::unix::fs::symlink(dir.join("outside"), &previews).unwrap();
        assert!(previews_stay(&project, &previews).is_err());
    }

    // The tree a server's session and an agent's cook open reads only what an
    // agent sees of the project; a person's own reads the whole of it.
    #[test]
    fn a_tree_for_an_agents_work_reads_only_what_an_agent_sees() {
        let dir = concinnity_testing::TempTree::new();
        dir.write("app.jsonl", "[\"AppConfig\",{\"name\":\"arena\"}]\n");
        dir.write("assets/areas/a.jsonl", "");
        dir.write("assets/.kept/a.jsonl", "");
        dir.write("src/a.jsonl", "");
        let reads = |tree: &StateTree, path: &str| tree.root().find(path, path).is_ok();
        let (own, seen) = (
            tree_for(dir.path()).unwrap(),
            tree_seen(dir.path()).unwrap(),
        );
        for path in ["app.jsonl", "assets/areas/a.jsonl"] {
            assert!(reads(&own, path) && reads(&seen, path), "{path}");
        }
        for path in ["src/a.jsonl", "assets/.kept/a.jsonl"] {
            assert!(reads(&own, path) && !reads(&seen, path), "{path}");
        }
        assert!(!reads(&own, "../a.jsonl"));
        // A run keeps the limit of the tree it is a run of.
        let running = tree_running(&seen, Some(&dir.path().join("app.jsonl")));
        assert!(!reads(&running, "src/a.jsonl"));
    }

    // The demo is laid out as its repository is, with the picture its
    // `AppConfig` names beside its application, and a server's session opens it
    // so: held to its own folder, and not to what an agent sees.
    #[test]
    fn a_servers_session_reads_the_whole_of_the_demo() {
        let demo = crate::per_user::folder().unwrap().join("demo");
        std::fs::create_dir_all(&demo).unwrap();
        let app = "[\"AppConfig\",{\"name\":\"Demo\",\"preview\":\"preview.png\"}]\n";
        std::fs::write(demo.join("app.jsonl"), app).unwrap();
        std::fs::write(demo.join("preview.png"), "").unwrap();
        let checks = |tree: &StateTree| {
            crate::authoring::validate(&demo.join("app.jsonl"), Some(tree.root()))
                .unwrap()
                .is_ok()
        };
        assert!(checks(&tree_served(&demo).unwrap()));
        assert!(
            !checks(&tree_seen(&demo).unwrap()),
            "an agent's own is held"
        );
        let served = tree_served(&demo).unwrap();
        assert!(
            served
                .root()
                .find("../outside.png", "../outside.png")
                .is_err()
        );

        // A copy of it anywhere else is a project like any other.
        let copy = concinnity_testing::TempTree::new();
        copy.write("app.jsonl", app);
        copy.write("preview.png", "");
        let held = tree_served(copy.path()).unwrap();
        assert!(held.root().find("preview.png", "").is_err());
    }

    // Opening hands the session a tree and nothing else resolves one: the
    // directories below are the open project's, and closing leaves the session
    // with none rather than with a guess.
    #[test]
    fn opening_a_project_is_what_gives_the_session_its_directories() {
        crate::test_support::own_process();
        let dir = concinnity_testing::TempTree::new();

        close();
        assert_eq!(tree(), None);
        assert_eq!(data_dir(), None);
        assert_eq!(
            require_open().unwrap_err().kind(),
            std::io::ErrorKind::NotFound,
            "a build with no project reports it rather than writing somewhere"
        );

        assert_eq!(folder(), None);

        open(StateTree::at(dir.path()).with_build(dir.join("out")));
        assert_eq!(folder().as_deref(), Some(dir.path()));
        assert_eq!(data_dir(), Some(dir.join("out/data")));
        assert!(require_open().is_ok());
    }
}
