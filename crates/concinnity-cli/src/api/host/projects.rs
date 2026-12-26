//! The project folders a session may open, so a client of the server cannot
//! open any folder on this machine: the one the server started in, the ones the
//! person listed in the tool's settings, and the folder each `cn mcp`
//! that joined the server was started in. Each has an id made from its path,
//! which the page keys it by.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use serde::Serialize;

use crate::download::sha256_hex;

// How many hex digits of the path's digest make a folder's id.
const ID_DIGITS: usize = 12;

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

impl Known {
    fn has(&self, grant: Grant) -> bool {
        self.grants & grant.bit() != 0
    }

    fn listed(&self) -> Listed {
        let text =
            |path: Option<&Path>| path.map_or(String::new(), |p| p.to_string_lossy().into_owned());
        Listed {
            id: id(&self.folder),
            path: text(Some(&self.folder)),
            name: text(self.folder.file_name().map(Path::new)),
            parent: text(self.folder.parent()),
            started: self.has(Grant::Start),
            removable: self.grants == Grant::Settings.bit(),
        }
    }
}

/// A folder as the page lists it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(in crate::api) struct Listed {
    /// The same for as long as the folder's path is, so the page keys the
    /// folder by it and not by where it is.
    pub(in crate::api) id: String,
    pub(in crate::api) path: String,
    pub(in crate::api) name: String,
    /// The folder it is in, empty for a drive's top folder.
    pub(in crate::api) parent: String,
    /// The server started in it.
    pub(in crate::api) started: bool,
    /// Taking it out of the settings takes it off the list, as nothing else
    /// grants it.
    pub(in crate::api) removable: bool,
}

/// The id of the canonical `folder`.
pub(in crate::api) fn id(folder: &Path) -> String {
    let mut digest = sha256_hex(folder.as_os_str().as_encoded_bytes());
    digest.truncate(ID_DIGITS);
    digest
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
    /// When `folder` is not a folder, or is the person's home directory or in
    /// the tool's own folder.
    pub(in crate::api) fn add(&self, folder: &Path, grant: Grant) -> io::Result<bool> {
        let folder = folder.canonicalize()?;
        if !folder.is_dir() {
            return Err(io::Error::new(io::ErrorKind::NotADirectory, "not a folder"));
        }
        crate::per_user::refuse_as_project(&folder)?;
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

    /// Every folder as the page lists it, in the order each was added.
    pub(in crate::api) fn listed(&self) -> Vec<Listed> {
        self.lock().iter().map(Known::listed).collect()
    }

    /// Hand `publish` the folders as the page lists them while no other change
    /// can come between, so what each caller publishes follows the order of
    /// the changes.
    pub(in crate::api) fn publish_with(&self, publish: impl FnOnce(&[Listed])) {
        let known = self.lock();
        let listed: Vec<Listed> = known.iter().map(Known::listed).collect();
        publish(&listed);
    }

    /// Whether the server started in `folder`, which then stays listed.
    pub(in crate::api) fn started_in(&self, folder: &Path) -> bool {
        let Ok(folder) = folder.canonicalize() else {
            return false;
        };
        self.lock()
            .iter()
            .any(|entry| entry.folder == folder && entry.has(Grant::Start))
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

    // The demo is kept in the tool's own folder, and is opened as the demo
    // only: as a project an agent could rewrite it.
    #[test]
    fn the_demos_folder_is_no_project() {
        let demo = crate::per_user::folder().unwrap().join("demo/nested");
        std::fs::create_dir_all(&demo).unwrap();
        let projects = Projects::new([demo.clone()]);
        for folder in [&demo, &demo.join("..")] {
            assert!(projects.add(folder, Grant::Client).is_err());
            assert!(!projects.admits(folder));
        }
        assert!(projects.folders().is_empty());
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

    #[test]
    fn a_folder_is_listed_with_an_id_that_follows_its_path() {
        let dir = TempTree::new();
        for folder in ["home", "arena", "joined"] {
            dir.write(&format!("{folder}/app.jsonl"), b"");
        }
        let projects = Projects::new([dir.join("home")]);
        projects.add(&dir.join("arena"), Grant::Settings).unwrap();
        projects.add(&dir.join("joined"), Grant::Client).unwrap();
        projects.add(&dir.join("joined"), Grant::Settings).unwrap();
        let listed = projects.listed();
        let home = dir.join("home").canonicalize().unwrap();
        assert_eq!(listed[0].name, "home");
        assert_eq!(listed[0].path, home.to_string_lossy());
        assert_eq!(listed[0].parent, home.parent().unwrap().to_string_lossy());
        let flags: Vec<_> = listed.iter().map(|f| (f.started, f.removable)).collect();
        assert_eq!(flags, [(true, false), (false, true), (false, false)]);
        assert!(projects.started_in(&dir.join("home")));
        assert!(!projects.started_in(&dir.join("arena")));

        assert_eq!(listed[0].id, id(&home), "the same path, the same id");
        assert_ne!(listed[0].id, listed[1].id);
        assert_eq!(listed[0].id.len(), ID_DIGITS);
    }
}
