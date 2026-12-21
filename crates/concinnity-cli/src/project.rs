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
//! root is the folder, and its builds and runs write to a folder of the
//! project's own in the tool's per-user folder.

use concinnity_host::store::paths::StateTree;
use std::sync::{Mutex, OnceLock};

mod outputs;

pub use outputs::tree_for;

fn opened() -> &'static Mutex<Option<StateTree>> {
    static OPENED: OnceLock<Mutex<Option<StateTree>>> = OnceLock::new();
    OPENED.get_or_init(|| Mutex::new(None))
}

/// Open `tree` as this session's project, and point the build cache at the
/// segment it names, unless a link leads what it generates elsewhere: a command
/// that only reads the project then goes without, and one that builds or runs it
/// refuses. Until a host calls this the session has no project: every
/// build resolves no `assets/`, has nowhere to write blobs, and warms nothing.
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

/// Check `tree` and make it ready, before a build or a run writes under it:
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

/// Whether the entry called `name` at the top of the project in `folder` is
/// what an earlier version built or ran there, which nothing reads now.
pub(crate) fn is_leftover(folder: &std::path::Path, name: &str) -> bool {
    outputs::is_leftover(folder, name)
}

/// Whether `tree` is rooted at the person's home directory, which is no
/// project: its `.concinnity` folder is the tool's own. The binary opens no
/// project there, so nothing is built, cached or reported into it.
pub fn is_home(tree: &StateTree) -> bool {
    crate::per_user::is_home(tree.content_root())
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

/// The open project, or the error a command reports when the session has none:
/// every build writes into a tree, so there is nothing sensible to do without
/// one.
pub(crate) fn require() -> std::io::Result<StateTree> {
    tree().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "no project state directory to build into",
        )
    })
}

/// The `data/` a build writes its blobs into, and a run reads them from.
pub(crate) fn data_dir() -> Option<std::path::PathBuf> {
    tree().map(|tree| tree.data_dir())
}

/// The project root authored content sits directly under: its .jsonl files, with
/// `assets/` beside them, and what a world's relative `Include` paths resolve
/// against.
pub(crate) fn content_root() -> Option<std::path::PathBuf> {
    tree().map(|tree| tree.content_root().to_path_buf())
}

/// The open project's content root, or the working directory for a session
/// with no project.
pub(crate) fn root_or_cwd() -> std::path::PathBuf {
    content_root().unwrap_or_else(|| std::path::PathBuf::from("."))
}

#[cfg(test)]
mod tests {
    use super::*;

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
            require().unwrap_err().kind(),
            std::io::ErrorKind::NotFound,
            "a build with no project reports it rather than writing somewhere"
        );

        open(StateTree::at(dir.path()));
        assert_eq!(
            tree().as_ref().map(StateTree::content_root),
            Some(dir.path())
        );
        assert_eq!(data_dir(), Some(dir.path().join("data")));
        assert_eq!(content_root(), Some(dir.path().to_path_buf()));
        assert!(require().is_ok());

        // An app built for the session runs against that same tree.
        assert_eq!(runtime().state_tree(), tree().as_ref());
    }
}
