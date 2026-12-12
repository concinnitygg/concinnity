//! The project folders a session may open, so a client of the server cannot
//! open any folder on this machine: the one the server started in, the ones the
//! person listed in the tool's config, and the folder each `concinnity mcp`
//! that joined the server was started in.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

/// The folders a session may open, each canonical, shared by everything that
/// adds one or asks.
#[derive(Clone, Debug, Default)]
pub(in crate::api) struct Projects(Arc<Mutex<Vec<PathBuf>>>);

impl Projects {
    /// The folders in `folders` that exist. One that does not is left out with
    /// a warning, since it can hold no project to open.
    pub(in crate::api) fn new(folders: impl IntoIterator<Item = PathBuf>) -> Self {
        let projects = Self::default();
        for folder in folders {
            if let Err(e) = projects.add(&folder) {
                tracing::warn!("{} is not a project folder: {e}", folder.display());
            }
        }
        projects
    }

    /// Let sessions open `folder`, and say whether they could not before.
    ///
    /// # Errors
    ///
    /// When `folder` is not a folder.
    pub(in crate::api) fn add(&self, folder: &Path) -> io::Result<bool> {
        let folder = folder.canonicalize()?;
        if !folder.is_dir() {
            return Err(io::Error::new(io::ErrorKind::NotADirectory, "not a folder"));
        }
        let mut known = self.lock();
        let new = !known.contains(&folder);
        if new {
            known.push(folder);
        }
        Ok(new)
    }

    /// Every folder a session may open, in the order each was added.
    pub(in crate::api) fn folders(&self) -> Vec<PathBuf> {
        self.lock().clone()
    }

    /// Whether a session may open `folder`: it is one of these, not a folder
    /// inside one.
    pub(in crate::api) fn admits(&self, folder: &Path) -> bool {
        folder
            .canonicalize()
            .is_ok_and(|folder| self.lock().contains(&folder))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<PathBuf>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;

    #[test]
    fn a_known_folder_is_admitted_however_it_is_spelled() {
        let dir = TempTree::new();
        dir.write("arena/app.jsonl", b"");
        let projects = Projects::new([dir.join("arena")]);
        assert!(projects.admits(&dir.join("arena")));
        assert!(projects.admits(&dir.join("arena/../arena")));
    }

    #[test]
    fn a_folder_beside_inside_or_above_a_known_one_is_not() {
        let dir = TempTree::new();
        dir.write("arena/levels/a.jsonl", b"");
        dir.write("other/app.jsonl", b"");
        let projects = Projects::new([dir.join("arena")]);
        for folder in ["other", "arena/levels", ".", "missing"] {
            assert!(!projects.admits(&dir.join(folder)), "{folder}");
        }
    }

    #[test]
    fn an_added_folder_is_admitted_by_every_copy() {
        let dir = TempTree::new();
        dir.write("arena/app.jsonl", b"");
        let projects = Projects::new([dir.join("missing")]);
        let shared = projects.clone();
        assert!(shared.add(&dir.join("arena")).unwrap());
        assert!(
            !shared.add(&dir.join("arena/../arena")).unwrap(),
            "known already"
        );
        assert!(projects.admits(&dir.join("arena")));
        assert_eq!(
            projects.folders(),
            [dir.join("arena").canonicalize().unwrap()]
        );
        assert!(shared.add(&dir.join("arena/app.jsonl")).is_err());
        assert!(shared.add(&dir.join("missing")).is_err());
    }
}
