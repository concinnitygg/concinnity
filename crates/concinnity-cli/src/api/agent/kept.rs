//! What past prompts keep so they can be undone, as the page's storage lists
//! it, and letting go of it: by age, as the settings say, or all of one
//! project's when the person asks. The prompts themselves stay in the
//! project's history, where the next prompt's agents read what was asked and
//! decided.

use std::fs;
use std::path::Path;

use super::history::{FOLDER, History};
use super::journal::Journal;
use super::{Agents, project_dir};
use crate::api::feed::now;

const DAY_MS: u64 = 86_400_000;

// Why a project's kept changes stay while a prompt works with them.
const RUNNING: &str = "a prompt is running in this project; stop it first";
const RECOVERING: &str =
    "a prompt that was cut short in this project is still to be put back; open the project first";

/// What one project's past prompts keep.
pub(in crate::api) struct Kept {
    /// The name of its folder in the store, which is how the page asks for it.
    pub(in crate::api) name: String,
    /// The project folder it was kept for, when the folder it wrote down is
    /// the one the store keeps under this name.
    pub(in crate::api) folder: Option<String>,
    /// How many prompts are remembered, and how many of them can be undone.
    pub(in crate::api) prompts: usize,
    pub(in crate::api) undoable: usize,
}

/// Let go of what an undo would put back for each prompt of `history` that
/// ended more than `days` days before `now`, a time in milliseconds. Zero days
/// keeps them all, and so does a project with a prompt still to be put back
/// after a server stopped under it.
pub(super) fn clear_old(journal: &Journal, history: &History, days: u16, now: u64) {
    let old = old(journal, history, days, now);
    if !old.is_empty() {
        forget(journal, &old);
    }
}

// The prompts of `history` that can be undone and ended more than `days` days
// before `now`.
fn old(journal: &Journal, history: &History, days: u16, now: u64) -> Vec<String> {
    if days == 0 {
        return Vec::new();
    }
    let before = now.saturating_sub(u64::from(days) * DAY_MS);
    let undoable = journal.undoable();
    history
        .runs()
        .into_iter()
        // One cut short has no end, and ages from when it began.
        .filter(|run| run.ended.unwrap_or(run.started) < before)
        .map(|run| run.id)
        .filter(|id| undoable.contains(id))
        .collect()
}

fn forget(journal: &Journal, runs: &[String]) {
    // A record that does not read may be one of a prompt still to be put back.
    if !journal.interrupted().is_empty() || !journal.reads() {
        return;
    }
    if let Err(e) = journal.forget(runs.iter().map(String::as_str)) {
        tracing::warn!("old undo history could not be cleared: {e}");
    }
}

impl Agents {
    /// What each project's past prompts keep, by the name of its folder in the
    /// store.
    pub(in crate::api) fn kept(&self) -> Vec<Kept> {
        let Some(store) = &self.0.store else {
            return Vec::new();
        };
        let mut kept: Vec<Kept> = stored(store)
            .into_iter()
            .map(|name| {
                let dir = store.join(&name);
                let history = History::at(dir.clone());
                Kept {
                    folder: history.folder().filter(|folder| {
                        !folder.is_empty() && project_dir(store, Path::new(folder)) == dir
                    }),
                    prompts: history.runs().len(),
                    undoable: Journal::at(dir).undoable().len(),
                    name,
                }
            })
            .collect();
        kept.sort_by(|a, b| a.name.cmp(&b.name));
        kept
    }

    /// Clear what is older than the settings keep, and the copies no prompt
    /// needs, in every project but one a prompt is running in.
    pub(in crate::api) fn clear_old_undo(&self) {
        let Some(store) = &self.0.store else { return };
        let days = self.0.settings.current().undo_keep_days;
        // Held throughout, so no prompt starts in a project being cleared.
        let live = self.live();
        let running = live.as_ref().map(|live| project_dir(store, &live.folder));
        for name in stored(store) {
            let dir = store.join(name);
            if running.as_ref() != Some(&dir) {
                let journal = Journal::at(dir.clone());
                // Also when none is old, which lets go of the copies a clear
                // that was cut short left.
                forget(&journal, &old(&journal, &History::at(dir), days, now()));
            }
        }
    }

    /// Let go of what every past prompt of the project kept as `name` would
    /// put back, so none of them can be undone.
    ///
    /// # Errors
    ///
    /// When the store keeps no such project, a prompt is running or still to
    /// be put back there, or the files cannot be removed.
    pub(in crate::api) fn clear_undo(&self, name: &str) -> Result<(), String> {
        self.idle_in(name, |dir| {
            let journal = Journal::at(dir.to_path_buf());
            if !journal.interrupted().is_empty() {
                return Err(RECOVERING.to_string());
            }
            if let Some(unread) = journal.unread() {
                return Err(format!(
                    "{} does not read, so nothing of this project's past prompts is cleared",
                    unread.display()
                ));
            }
            let runs = journal.undoable();
            journal
                .forget(runs.iter().map(String::as_str))
                .map_err(|e| format!("{}: {e}", dir.display()))
        })
    }

    /// Check that all that is kept of the prompts of the project kept as
    /// `name` may be removed: it is listed, and no prompt is running there.
    ///
    /// # Errors
    ///
    /// When the store keeps no such project or a prompt is running there.
    pub(in crate::api) fn may_forget(&self, name: &str) -> Result<(), String> {
        self.idle_in(name, |_| Ok(()))
    }

    /// Remove all that is kept of the prompts of the project kept as `name`,
    /// what was asked and decided included, and a prompt that was cut short
    /// with them: with the project gone there is nothing to put it back in.
    /// The note of whose it is goes last, so one cut short is still listed
    /// for that project and can be removed again.
    ///
    /// # Errors
    ///
    /// When the store keeps no such project, a prompt is running there, or
    /// the files cannot be removed.
    pub(in crate::api) fn forget_project(&self, name: &str) -> Result<(), String> {
        self.idle_in(name, |dir| crate::storage::remove_whole(dir, FOLDER))
    }

    // Run `change` on the store's folder `name` while no prompt runs in its
    // project.
    fn idle_in(
        &self,
        name: &str,
        change: impl FnOnce(&Path) -> Result<(), String>,
    ) -> Result<(), String> {
        let store = self.0.store.as_ref().ok_or(super::NO_STORE)?;
        if !stored(store).iter().any(|kept| kept == name) {
            return Err("nothing is kept under that name".to_string());
        }
        let dir = store.join(name);
        let live = self.live();
        if live
            .as_ref()
            .is_some_and(|live| project_dir(store, &live.folder) == dir)
        {
            return Err(RUNNING.to_string());
        }
        let changed = change(&dir);
        drop(live);
        changed
    }
}

/// The name the store keeps the prompts of the project at `folder` under.
#[cfg(test)]
pub(in crate::api) fn name_for(folder: &str) -> String {
    let dir = project_dir(Path::new(""), Path::new(folder));
    dir.to_string_lossy().into_owned()
}

// The names of the folders in `store` that are real folders, one for each
// project.
fn stored(store: &Path) -> Vec<String> {
    // A store that is a link is not listed: what it leads to is not the tool's.
    if !store.symlink_metadata().is_ok_and(|found| found.is_dir()) {
        return Vec::new();
    }
    let Ok(entries) = fs::read_dir(store) else {
        return Vec::new();
    };
    entries
        .filter_map(Result::ok)
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
        .filter_map(|entry| entry.file_name().into_string().ok())
        .collect()
}

#[cfg(all(test, unix))]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;

    #[test]
    fn a_store_that_is_a_link_lists_nothing() {
        let tools = TempTree::new();
        tools.write("elsewhere/aaaaaaaaaaaaaaaa/folder", "/work/arena");
        assert_eq!(stored(&tools.join("elsewhere")), ["aaaaaaaaaaaaaaaa"]);
        std::os::unix::fs::symlink(tools.join("elsewhere"), tools.join("agent")).unwrap();
        assert!(stored(&tools.join("agent")).is_empty());
        // Nor is a linked folder in it one of its projects.
        std::os::unix::fs::symlink(
            tools.join("elsewhere/aaaaaaaaaaaaaaaa"),
            tools.join("elsewhere/bbbbbbbbbbbbbbbb"),
        )
        .unwrap();
        assert_eq!(stored(&tools.join("elsewhere")), ["aaaaaaaaaaaaaaaa"]);
    }
}
