//! The files agents made in a project, each with the application it was made
//! for, so the page can delete an application's with it and never one a person
//! added. Kept in the project's own folder in the tool's, apart from the runs,
//! which are only the last few. A project that moved has none listed, and its
//! files are then taken for a person's.

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};

use concinnity_host::store::atomic::replace_durable;
use serde::{Deserialize, Serialize};

use super::journal::TaskRecord;
use crate::project::kept_apart;

const LIST: &str = "generated.json";

// How many versions of a file agents left are told from a person's: as many as
// there are runs to undo.
const VERSIONS: usize = 20;

/// One file an agent made.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::api) struct Made {
    /// The application it was made for, by its file in the assets folder:
    /// `None` when the prompt named none, or once that application is deleted.
    pub(in crate::api) app: Option<String>,
    // The hashes of what agents left in it, the latest last. An undo brings
    // back an earlier one.
    left: Vec<String>,
}

impl Made {
    /// Whether someone other than an agent wrote what hashes to `hash`.
    pub(in crate::api) fn edited(&self, hash: &str) -> bool {
        !self.left.iter().any(|left| left == hash)
    }

    fn leave(&mut self, hash: &str) {
        self.left.retain(|left| left != hash);
        self.left.push(hash.to_string());
        let excess = self.left.len().saturating_sub(VERSIONS);
        self.left.drain(..excess);
    }
}

/// The files agents made, by their paths in the assets folder.
pub(in crate::api) type Files = BTreeMap<String, Made>;

/// Where the files agents made in one project are listed.
pub(in crate::api) struct Generated {
    file: PathBuf,
}

impl Generated {
    /// The list of the project in `folder`.
    pub(in crate::api) fn of(folder: &Path) -> Self {
        Self {
            file: kept_apart(folder, LIST),
        }
    }

    /// The files listed, none when no agent made any.
    ///
    /// # Errors
    ///
    /// When the list is there and cannot be read.
    pub(in crate::api) fn files(&self) -> io::Result<Files> {
        let failed = |e: io::Error| {
            io::Error::new(
                e.kind(),
                format!("{} cannot be read: {e}", self.file.display()),
            )
        };
        match std::fs::read(&self.file) {
            Ok(text) => serde_json::from_slice(&text).map_err(|e| failed(e.into())),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Files::new()),
            Err(e) => Err(failed(e)),
        }
    }

    /// Make `change` to the files listed. One that cannot be kept is only
    /// logged: a file the list lacks is left alone, and one it has too many is
    /// not there or shows as edited.
    pub(in crate::api) fn change(&self, change: impl FnOnce(&mut Files)) {
        let changed = self.files().and_then(|before| {
            let mut files = before.clone();
            change(&mut files);
            if files == before {
                return Ok(());
            }
            replace_durable(&self.file, &serde_json::to_vec(&files)?)
        });
        if let Err(e) = changed {
            tracing::warn!("the list of files agents made was not kept: {e}");
        }
    }

    /// List what `task`, of a prompt about `app`, made, and what it left in
    /// the files listed already.
    pub(super) fn note(&self, app: Option<&str>, task: &TaskRecord) {
        if task.is_empty() {
            return;
        }
        self.change(|files| {
            for (path, made, hash) in task.outcomes() {
                let Some(hash) = hash else {
                    files.remove(path);
                    continue;
                };
                if made {
                    let app = app.map(str::to_string);
                    files.entry(path.to_string()).or_default().app = app;
                }
                if let Some(file) = files.get_mut(path) {
                    file.leave(hash);
                }
            }
        });
    }

    /// Take the files that are no longer in the assets folder `assets` off
    /// the list, so one a person puts in the place of one is theirs.
    pub(super) fn drop_gone(&self, assets: &Path) {
        self.change(|files| files.retain(|path, _| is_there(&assets.join(path))));
    }
}

/// `app` is deleted, or another starts in its file: what of `files` was made
/// for it is no application's, until one that uses it is deleted.
pub(in crate::api) fn leave_behind(files: &mut Files, app: &str) {
    for file in files.values_mut() {
        if file.app.as_deref() == Some(app) {
            file.app = None;
        }
    }
}

// Whether a file may be at `path`: one that cannot be looked at may.
fn is_there(path: &Path) -> bool {
    !matches!(path.symlink_metadata(), Err(e) if e.kind() == io::ErrorKind::NotFound)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use concinnity_testing::TempTree;

    use super::super::journal::{Journal, hash_file};
    use super::super::scope::Scope;
    use super::*;

    struct Fixture {
        project: TempTree,
        journal: TempTree,
    }

    impl Fixture {
        fn list(&self) -> Generated {
            Generated::of(self.project.path())
        }

        fn files(&self) -> Files {
            self.list().files().unwrap()
        }

        // Note a task of a prompt about `app` that did `work` by its agent.
        fn task(&self, app: &str, work: impl FnOnce(&TempTree)) {
            let journal = Journal::at(self.journal.path().to_path_buf());
            let root = self.project.join("assets");
            let scope = Scope::of(&root);
            let before = journal.snapshot(&root, &scope).unwrap();
            work(&self.project);
            let after = journal.snapshot(&root, &scope).unwrap();
            let folders = BTreeSet::new();
            let (task, _) = Journal::task(&before, &after, &folders, |_| true, &scope);
            self.list().note(Some(app), &task);
        }

        fn edited(&self, path: &str) -> bool {
            let hash = hash_file(&self.project.join("assets").join(path)).unwrap();
            self.files()[path].edited(&hash)
        }
    }

    #[test]
    fn only_files_agents_make_are_listed_and_a_persons_change_shows() {
        let fixture = Fixture {
            project: TempTree::new(),
            journal: TempTree::new(),
        };
        let kit = "assets/kit.jsonl";
        fixture.project.write("assets/mine.jsonl", "");
        fixture.task("arena.jsonl", |project| {
            project.write(kit, "// 1\n");
            project.write("assets/mine.jsonl", "// changed\n");
        });
        assert_eq!(fixture.files().keys().collect::<Vec<_>>(), ["kit.jsonl"]);
        fixture.task("market.jsonl", |project| {
            project.write(kit, "// 2, longer\n");
        });
        let made_for = |fixture: &Fixture| fixture.files()["kit.jsonl"].app.clone();
        assert_eq!(made_for(&fixture).as_deref(), Some("arena.jsonl"));
        assert!(!fixture.edited("kit.jsonl"));
        // What an undo brings back is an agent's still.
        fixture.project.write(kit, "// 1\n");
        assert!(!fixture.edited("kit.jsonl"));
        fixture.project.write(kit, "// by hand\n");
        assert!(fixture.edited("kit.jsonl"));

        fixture
            .list()
            .change(|files| leave_behind(files, "arena.jsonl"));
        assert_eq!(made_for(&fixture), None);
        std::fs::remove_file(fixture.project.join(kit)).unwrap();
        fixture.list().drop_gone(&fixture.project.join("assets"));
        assert!(fixture.files().is_empty());
    }
}
