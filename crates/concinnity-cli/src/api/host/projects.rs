//! The project folders a session may open, so a client of the server cannot
//! open any folder on this machine: the one the server started in, the ones the
//! person listed in the tool's settings, and the folder each `cn mcp`
//! that joined the server was started in.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// Why sessions may open a folder. A folder stays while anything grants it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::api) enum Grant {
    /// The server started in it.
    Start,
    /// The tool's settings list it.
    Settings,
    /// A client that joined the server named it.
    Client,
}

impl Grant {
    fn bit(self) -> u8 {
        match self {
            Self::Start => 1,
            Self::Settings => 2,
            Self::Client => 4,
        }
    }
}

#[derive(Debug)]
struct Known {
    folder: PathBuf,
    // The grants' bits.
    grants: u8,
}

/// The folders a session may open, each canonical, shared by everything that
/// adds one or asks.
#[derive(Clone, Debug, Default)]
pub(in crate::api) struct Projects(Arc<Mutex<Vec<Known>>>);

impl Projects {
    /// The folders in `folders` that exist, granted as the server's start. One
    /// that does not is left out with a warning, since it can hold no project
    /// to open.
    pub(in crate::api) fn new(folders: impl IntoIterator<Item = PathBuf>) -> Self {
        let projects = Self::default();
        for folder in folders {
            projects.grant_or_warn(&folder, Grant::Start);
        }
        projects
    }

    /// Let sessions open `folder` for `grant`, and say whether they could not
    /// before.
    ///
    /// # Errors
    ///
    /// When `folder` is not a folder.
    pub(in crate::api) fn add(&self, folder: &Path, grant: Grant) -> io::Result<bool> {
        let folder = folder.canonicalize()?;
        if !folder.is_dir() {
            return Err(io::Error::new(io::ErrorKind::NotADirectory, "not a folder"));
        }
        let mut known = self.lock();
        if let Some(entry) = known.iter_mut().find(|entry| entry.folder == folder) {
            entry.grants |= grant.bit();
            return Ok(false);
        }
        known.push(Known {
            folder,
            grants: grant.bit(),
        });
        Ok(true)
    }

    /// Grant exactly `folders` as the settings', and say whether that changed
    /// the folders sessions may open. One that does not exist is left out with
    /// a warning.
    pub(in crate::api) fn configure(&self, folders: &[PathBuf]) -> bool {
        let before = self.folders();
        let settings = Grant::Settings.bit();
        for entry in self.lock().iter_mut() {
            entry.grants &= !settings;
        }
        for folder in folders {
            self.grant_or_warn(folder, Grant::Settings);
        }
        self.lock().retain(|entry| entry.grants != 0);
        self.folders() != before
    }

    /// Every folder a session may open, in the order each was added.
    pub(in crate::api) fn folders(&self) -> Vec<PathBuf> {
        self.lock()
            .iter()
            .map(|entry| entry.folder.clone())
            .collect()
    }

    /// Hand `publish` the folders while no other change can come between, so
    /// what each caller publishes follows the order of the changes.
    pub(in crate::api) fn publish_with(&self, publish: impl FnOnce(&[&Path])) {
        let known = self.lock();
        let folders: Vec<&Path> = known.iter().map(|entry| entry.folder.as_path()).collect();
        publish(&folders);
    }

    /// Whether a session may open `folder`: it is one of these, not a folder
    /// inside one.
    pub(in crate::api) fn admits(&self, folder: &Path) -> bool {
        self.known(folder).is_some()
    }

    /// The folder a page names as `folder`, where it really is.
    ///
    /// # Errors
    ///
    /// When a session may not open it.
    pub(in crate::api) fn admitted(&self, folder: &str) -> Result<PathBuf, String> {
        self.known(Path::new(folder))
            .ok_or_else(|| format!("{folder} is not a project the server knows"))
    }

    // `folder` where it really is, when it is one of these.
    fn known(&self, folder: &Path) -> Option<PathBuf> {
        let folder = folder.canonicalize().ok()?;
        let known = self.lock().iter().any(|entry| entry.folder == folder);
        known.then_some(folder)
    }

    fn grant_or_warn(&self, folder: &Path, grant: Grant) {
        if let Err(e) = self.add(folder, grant) {
            tracing::warn!("{} is not a project folder: {e}", folder.display());
        }
    }

    fn lock(&self) -> MutexGuard<'_, Vec<Known>> {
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
        assert!(shared.add(&dir.join("arena"), Grant::Client).unwrap());
        assert!(
            !shared
                .add(&dir.join("arena/../arena"), Grant::Client)
                .unwrap(),
            "known already"
        );
        assert!(projects.admits(&dir.join("arena")));
        assert_eq!(
            projects.folders(),
            [dir.join("arena").canonicalize().unwrap()]
        );
        assert!(
            shared
                .add(&dir.join("arena/app.jsonl"), Grant::Client)
                .is_err()
        );
        assert!(shared.add(&dir.join("missing"), Grant::Client).is_err());
    }

    // A folder the settings no longer list goes, unless something else grants
    // it too.
    #[test]
    fn the_settings_folders_follow_the_settings() {
        let dir = TempTree::new();
        for folder in ["home", "arena", "joined"] {
            dir.write(&format!("{folder}/app.jsonl"), b"");
        }
        let projects = Projects::new([dir.join("home")]);
        projects.add(&dir.join("joined"), Grant::Client).unwrap();
        let listed = [dir.join("home"), dir.join("arena"), dir.join("joined")];
        assert!(projects.configure(&listed));
        assert!(!projects.configure(&listed), "nothing changed");
        assert!(projects.admits(&dir.join("arena")));

        assert!(projects.configure(&[dir.join("missing")]));
        assert!(!projects.admits(&dir.join("arena")));
        assert!(projects.admits(&dir.join("home")));
        assert!(projects.admits(&dir.join("joined")));
        assert_eq!(projects.folders().len(), 2);
    }
}
