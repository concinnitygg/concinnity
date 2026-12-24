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
//! root is the folder's assets folder ([`assets_of`]), the only place authored content is
//! looked for, and its builds and runs write to a folder of the project's own
//! in the tool's per-user folder. What belongs to the project rather than its
//! content (its `.concinnity/`, its `.gitignore`, its screenshots and exports)
//! stays at the top of the project folder, which the tree names.

use concinnity_host::store::paths::StateTree;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

mod outputs;

pub(crate) use outputs::{clear_build_apart, tree_building_apart, tree_kept_in};
pub use outputs::{tree_apart, tree_for};

/// The name of the folder of a project that holds what a person authors,
/// its `.jsonl` files and the files they name, unless the project's settings
/// name another. Nothing outside that folder is content.
pub const ASSETS_DIR: &str = crate::settings::DEFAULT_ASSETS_DIR;

/// The name of the assets folder of the project in `folder`: the one its
/// `assets_dir` setting names, else [`ASSETS_DIR`]. Every path into a
/// project's content starts from here.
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

/// The assets folder of the project in `folder`: its content root.
///
/// # Errors
///
/// As [`assets_name`].
pub fn assets_of(folder: &Path) -> std::io::Result<PathBuf> {
    Ok(folder.join(assets_name(folder)?))
}

/// `file`, as a project names it, as its folder called `assets` does: what
/// follows that folder's name.
pub(crate) fn within_assets<'a>(assets: &str, file: &'a str) -> Option<&'a str> {
    Path::new(file).strip_prefix(assets).ok()?.to_str()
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

// The open project's tree, which names its folder.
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

/// The folder of the session's project, which holds its assets folder and
/// what is the project's rather than its content.
pub(crate) fn folder() -> Option<PathBuf> {
    tree().map(|tree| tree.project_dir().to_path_buf())
}

/// [`folder`], or the working directory for a session with no project.
pub(crate) fn folder_or_cwd() -> PathBuf {
    folder().unwrap_or_else(|| PathBuf::from("."))
}

/// A runtime that reads and writes under the open project: its blobs, settings,
/// saves and the caches it warms. Without a project it still runs a world, and
/// everything it would persist does nothing.
pub(crate) fn runtime() -> concinnity_runtime::Runtime {
    let runtime = concinnity_runtime::Runtime::new();
    match tree() {
        Some(tree) => runtime.in_project(tree),
        None => runtime,
    }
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

/// The open project's content root: its assets folder, which holds its
/// `.jsonl` files and what their paths resolve against.
pub(crate) fn content_root() -> Option<PathBuf> {
    tree().map(|tree| tree.content_root().to_path_buf())
}

/// The open project's content root, or the working directory's assets folder
/// for a session with no project.
pub(crate) fn root_or_cwd() -> PathBuf {
    content_root().unwrap_or_else(|| PathBuf::from(ASSETS_DIR))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn a_preview_folder_in_the_project_may_not_be_a_link_out() {
        let dir = concinnity_testing::TempTree::new();
        dir.write("arena/assets/app.jsonl", "");
        dir.write("outside/kept", "");
        let project = dir.join("arena");
        let previews = project.join("preview");
        assert!(previews_stay(&project, &previews).is_ok());
        assert!(previews_stay(&project, &dir.join("tools/preview")).is_ok());
        std::os::unix::fs::symlink(dir.join("outside"), &previews).unwrap();
        assert!(previews_stay(&project, &previews).is_err());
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
        assert_eq!(content_root(), None);
        assert_eq!(
            require_open().unwrap_err().kind(),
            std::io::ErrorKind::NotFound,
            "a build with no project reports it rather than writing somewhere"
        );

        assert_eq!(folder(), None);

        let assets = assets_of(dir.path()).unwrap();
        open(
            StateTree::at(&assets)
                .with_project(dir.path())
                .with_build(dir.path()),
        );
        assert_eq!(folder().as_deref(), Some(dir.path()));
        assert_eq!(data_dir(), Some(dir.path().join("data")));
        assert_eq!(content_root(), Some(assets));
        assert!(require_open().is_ok());

        // An app built for the session runs against that same tree.
        assert_eq!(runtime().state_tree(), tree().as_ref());
    }
}
