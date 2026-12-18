//! A project's past runs, kept in the per-user folder: the page lists them, and
//! each new prompt's agent is told the latest requests, how they went, and the
//! decisions noted so far.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use super::journal::{hex, read_json, write_json};
use super::prompt::RunView;
use super::run::State;

// How many runs are kept.
const KEEP: usize = 100;

const RUNS: &str = "runs.json";
const FOLDER: &str = "folder";

/// Where the runs of the project at `folder` are kept under `store`: a folder
/// named for its path, which holds the path for a person to read.
pub(super) fn project_dir(store: &Path, folder: &Path) -> PathBuf {
    let digest = Sha256::digest(folder.to_string_lossy().as_bytes());
    store.join(hex(&digest[..8]))
}

/// One project's runs, oldest first.
pub(super) struct History {
    dir: PathBuf,
}

impl History {
    pub(super) fn at(dir: PathBuf) -> Self {
        Self { dir }
    }

    /// Every run kept, oldest first. One kept while it ran reads as cut
    /// short, since the live prompt is never read from here.
    pub(super) fn runs(&self) -> Vec<RunView> {
        read_json::<Vec<RunView>>(&self.dir.join(RUNS))
            .unwrap_or_default()
            .into_iter()
            .map(RunView::cut_short)
            .collect()
    }

    /// The run numbered `id`.
    pub(super) fn find(&self, id: &str) -> Option<RunView> {
        self.runs().into_iter().find(|run| run.id == id)
    }

    /// Keep `run`, in place of an older copy of it, for the project at `folder`.
    pub(super) fn save(&self, run: &RunView, folder: &Path) -> io::Result<()> {
        let mut runs = self.runs();
        match runs.iter_mut().find(|kept| kept.id == run.id) {
            Some(kept) => *kept = run.clone(),
            None => runs.push(run.clone()),
        }
        let excess = runs.len().saturating_sub(KEEP);
        runs.drain(..excess);
        fs::create_dir_all(&self.dir)?;
        fs::write(self.dir.join(FOLDER), folder.to_string_lossy().as_bytes())?;
        write_json(&self.dir.join(RUNS), &runs)
    }

    /// The decisions of the runs that stand, oldest first.
    pub(super) fn decisions(&self) -> Vec<String> {
        self.runs()
            .into_iter()
            .filter(|run| run.state == State::Done)
            .flat_map(|run| run.decisions)
            .collect()
    }

    /// The latest `count` runs, oldest first.
    pub(super) fn recent(&self, count: usize) -> Vec<RunView> {
        let runs = self.runs();
        let skip = runs.len().saturating_sub(count);
        runs.into_iter().skip(skip).collect()
    }
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::super::plan::Task;
    use super::super::prompt::Prompt;
    use super::*;

    fn done(id: &str, decisions: &[&str]) -> RunView {
        let mut prompt = Prompt::new(id.into(), "/p".into(), format!("prompt {id}"), 1);
        prompt.take_tasks(vec![Task {
            title: "Lamp".into(),
            ..Task::default()
        }]);
        let (task, _) = prompt.next_task(|_| true).unwrap();
        let run = prompt.worker(&task).unwrap();
        run.sent();
        run.done(
            "ok".into(),
            decisions.iter().map(|d| (*d).to_string()).collect(),
        );
        run.fold(super::super::provider::Activity::TurnEnded { error: None });
        run.checked(Ok(()));
        run.finish(Vec::new(), &[]);
        prompt.task_over(&task, Vec::new());
        prompt.finished();
        prompt.close(2, false);
        prompt.view()
    }

    #[test]
    fn a_saved_run_replaces_its_older_copy() {
        let store = TempTree::new();
        let history = History::at(store.join("p"));
        let run = done("1", &[]);
        history.save(&run, Path::new("/p")).unwrap();
        history.save(&run.undone(), Path::new("/p")).unwrap();
        let runs = history.runs();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].state, State::Undone);
        assert_eq!(history.find("1").unwrap().state, State::Undone);
        assert_eq!(
            fs::read_to_string(store.join("p").join(FOLDER)).unwrap(),
            "/p"
        );
    }

    #[test]
    fn only_runs_that_stand_count_their_decisions() {
        let store = TempTree::new();
        let history = History::at(store.join("p"));
        history
            .save(&done("1", &["warm lights"]), Path::new("/p"))
            .unwrap();
        history
            .save(&done("2", &["the hero is Ada"]).undone(), Path::new("/p"))
            .unwrap();
        history
            .save(&done("3", &["low poly"]), Path::new("/p"))
            .unwrap();
        assert_eq!(history.decisions(), ["warm lights", "low poly"]);
        let recent: Vec<String> = history.recent(2).into_iter().map(|r| r.id).collect();
        assert_eq!(recent, ["2", "3"]);
    }

    #[test]
    fn each_project_has_a_folder_of_its_own() {
        let store = Path::new("/store");
        let a = project_dir(store, Path::new("/work/a"));
        assert_eq!(a, project_dir(store, Path::new("/work/a")));
        assert_ne!(a, project_dir(store, Path::new("/work/b")));
        assert_eq!(a.parent(), Some(store));
    }
}
