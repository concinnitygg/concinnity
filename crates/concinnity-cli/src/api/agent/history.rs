//! A project's past runs, kept in the per-user folder: the page lists them, and
//! each new prompt's agents are told the earlier requests, the decisions and the
//! look so far of the application it is about.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::journal::{hex, read_json, write_json};
use super::past::Past;
use super::prompt::RunView;
use super::run::State;

// How many runs are kept.
const KEEP: usize = 100;

const RUNS: &str = "runs.json";
pub(super) const FOLDER: &str = "folder";

/// Where the runs of the project at `folder` are kept under `store`: a folder
/// named for its path, which holds the path for a person to read.
pub(super) fn project_dir(store: &Path, folder: &Path) -> PathBuf {
    let digest = Sha256::digest(folder.to_string_lossy().as_bytes());
    store.join(hex(&digest[..8]))
}

// A run as it is kept: beside what the page is shown, each task's brief by the
// task's number, which it is not.
#[derive(Serialize, Deserialize)]
struct Kept {
    #[serde(flatten)]
    run: RunView,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    briefs: BTreeMap<String, String>,
}

/// One project's runs, oldest first.
pub(super) struct History {
    dir: PathBuf,
}

impl History {
    pub(super) fn at(dir: PathBuf) -> Self {
        Self { dir }
    }

    /// The project folder the runs were kept for, as it was last written.
    pub(super) fn folder(&self) -> Option<String> {
        fs::read_to_string(self.dir.join(FOLDER)).ok()
    }

    /// Every run kept, oldest first. One kept while it ran reads as cut
    /// short, since the live prompt is never read from here.
    pub(super) fn runs(&self) -> Vec<RunView> {
        let kept = self.kept().into_iter();
        kept.map(|kept| kept.run.cut_short()).collect()
    }

    /// The runs a server that stopped left unended, each as cut short.
    pub(super) fn unended(&self) -> Vec<RunView> {
        let kept = self.kept().into_iter().map(|kept| kept.run);
        kept.filter(|run| !run.state.is_over())
            .map(RunView::cut_short)
            .collect()
    }

    fn kept(&self) -> Vec<Kept> {
        read_json(&self.dir.join(RUNS)).unwrap_or_default()
    }

    /// The run numbered `id`.
    pub(super) fn find(&self, id: &str) -> Option<RunView> {
        self.runs().into_iter().find(|run| run.id == id)
    }

    /// Keep `run`, in place of an older copy of it but with the briefs kept
    /// with that, for the project at `folder`.
    pub(super) fn save(&self, run: &RunView, folder: &Path) -> io::Result<()> {
        self.save_with(run, &BTreeMap::new(), folder)
    }

    /// Keep `run` as [`save`](Self::save) does, and `briefs`, its tasks', with
    /// it.
    pub(super) fn save_with(
        &self,
        run: &RunView,
        briefs: &BTreeMap<String, String>,
        folder: &Path,
    ) -> io::Result<()> {
        let mut runs = self.kept();
        let at = runs.iter().position(|kept| kept.run.id == run.id);
        let at = at.unwrap_or_else(|| {
            runs.push(Kept {
                run: run.clone(),
                briefs: BTreeMap::new(),
            });
            runs.len() - 1
        });
        runs[at].run = run.clone();
        runs[at].briefs.extend(briefs.clone());
        let excess = runs.len().saturating_sub(KEEP);
        runs.drain(..excess);
        fs::create_dir_all(&self.dir)?;
        fs::write(self.dir.join(FOLDER), folder.to_string_lossy().as_bytes())?;
        write_json(&self.dir.join(RUNS), &runs)
    }

    /// The decisions for the application in the file `app`, as the project
    /// names it, or for the project's only one: those of the runs about it
    /// whose changes stand, oldest first.
    pub(super) fn decisions(&self, app: Option<&str>) -> Vec<String> {
        self.standing(app).flat_map(|run| run.decisions).collect()
    }

    /// The look the application in the file `app` was last given, if any.
    pub(super) fn direction(&self, app: Option<&str>) -> Option<String> {
        self.standing(app).filter_map(|run| run.direction).last()
    }

    // The runs whose changes stand, those that failed or were stopped once they
    // had changed a file among them, and are about the application in the file `app`.
    fn standing(&self, app: Option<&str>) -> impl Iterator<Item = RunView> {
        self.past(app).own.into_iter().filter(stands)
    }

    /// The runs about the application in the file `app`, or that may be, as
    /// when either names none, and those about others. A file may have held
    /// another application before one was started in it.
    pub(super) fn past(&self, app: Option<&str>) -> Past {
        let runs = self.runs();
        let started = app.and_then(|app| {
            runs.iter()
                .rposition(|run| run.new_app.is_some() && run.app.as_deref() == Some(app))
        });
        let (mut own, mut others) = (Vec::new(), Vec::new());
        for (n, run) in runs.into_iter().enumerate() {
            // One that asked for an application it never got is about none.
            let any = run.app.is_none() && !run.new;
            let its = app.is_none() || any || run.app.as_deref() == app;
            if its && n >= started.unwrap_or(0) {
                own.push(run);
            } else {
                others.push(run);
            }
        }
        Past { own, others }
    }

    /// The latest `count` runs, oldest first.
    pub(super) fn recent(&self, count: usize) -> Vec<RunView> {
        let runs = self.runs();
        let skip = runs.len().saturating_sub(count);
        runs.into_iter().skip(skip).collect()
    }
}

// Whether `run` left something of what it made.
fn stands(run: &RunView) -> bool {
    match run.state {
        State::Done => true,
        State::Failed | State::Stopped => {
            !run.files.is_empty() || run.tasks.iter().any(|task| task.state == State::Done)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::super::plan::Task;
    use super::super::prompt::Prompt;
    use super::super::run::Report;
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
        run.done(Report {
            summary: "ok".into(),
            decisions: decisions.iter().map(|d| (*d).to_string()).collect(),
            ..Report::default()
        });
        run.fold(super::super::provider::Activity::TurnEnded { error: None });
        run.checked(Ok(()));
        run.finish(Vec::new());
        prompt.task_over(&task);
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
        assert_eq!(history.decisions(None), ["warm lights", "low poly"]);
        let recent: Vec<String> = history.recent(2).into_iter().map(|r| r.id).collect();
        assert_eq!(recent, ["2", "3"]);
    }

    #[test]
    fn a_run_cut_off_after_a_task_was_done_counts_its_decisions() {
        let store = TempTree::new();
        let history = History::at(store.join("p"));
        for (id, state) in [("1", State::Failed), ("2", State::Stopped)] {
            let run = RunView {
                state,
                direction: Some(format!("look {id}")),
                ..done(id, &[id])
            };
            history.save(&run, Path::new("/p")).unwrap();
        }
        let nothing = RunView {
            state: State::Failed,
            direction: Some("never built".into()),
            tasks: Vec::new(),
            ..done("3", &[])
        };
        history.save(&nothing, Path::new("/p")).unwrap();
        assert_eq!(history.decisions(None), ["1", "2"]);
        assert_eq!(history.direction(None).as_deref(), Some("look 2"));
        let undone = history.find("2").unwrap().undone();
        history.save(&undone, Path::new("/p")).unwrap();
        assert_eq!(history.direction(None).as_deref(), Some("look 1"));
    }

    #[test]
    fn briefs_stay_in_the_record_and_out_of_what_is_read_for_the_page() {
        let store = TempTree::new();
        let history = History::at(store.join("p"));
        let run = done("1", &[]);
        let briefs = BTreeMap::from([("1.1".to_string(), "line the road".to_string())]);
        history.save_with(&run, &briefs, Path::new("/p")).unwrap();
        history.save(&run.undone(), Path::new("/p")).unwrap();
        assert_eq!(history.kept()[0].briefs, briefs);
        let shown = serde_json::to_string(&history.runs()).unwrap();
        assert!(!shown.contains("line the road"), "{shown}");
    }

    #[test]
    fn an_application_keeps_its_own_decisions_and_look() {
        let store = TempTree::new();
        let history = History::at(store.join("p"));
        let about = |id: &str, app: Option<&str>, new: bool, said: &str| {
            let run = RunView {
                app: app.map(str::to_string),
                new_app: new.then(String::new),
                direction: Some(format!("{said} look")),
                ..done(id, &[said])
            };
            history.save(&run, Path::new("/p")).unwrap();
        };
        let (a, b) = (Some("assets/a.jsonl"), Some("assets/b.jsonl"));
        // Another application was in the file before.
        about("1", a, false, "gone");
        about("2", None, false, "early");
        about("3", a, true, "first");
        about("4", b, true, "racing");
        about("5", None, false, "any");
        about("6", a, false, "last");
        // One that asked for an application it never got is about none.
        let run = RunView {
            new: true,
            ..done("7", &["never made"])
        };
        history.save(&run, Path::new("/p")).unwrap();
        assert_eq!(history.decisions(a), ["first", "any", "last"]);
        assert_eq!(history.direction(a).as_deref(), Some("last look"));
        assert_eq!(history.decisions(b), ["racing", "any"]);
        assert_eq!(history.decisions(None).len(), 7);
        let past = history.past(a);
        let ids = |runs: Vec<RunView>| runs.into_iter().map(|run| run.id).collect::<Vec<_>>();
        assert_eq!(ids(past.own), ["3", "5", "6"]);
        assert_eq!(ids(past.others), ["1", "2", "4", "7"]);
        assert_eq!(History::at(store.join("q")).direction(a), None);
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
