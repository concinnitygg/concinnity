//! Putting back what a failed task changed, or keeping it for the prompt's undo.

use std::fs;

use super::{Context, Worker};
use crate::api::agent::area;
use crate::api::agent::generated::Generated;
use crate::api::agent::journal::{Journal, Snapshot, TaskRecord, UndoError};
use crate::api::agent::run::Run;
use crate::api::console::apps::forget_pictures;
use crate::authoring::named;
use crate::project::Layout;

// What became of a failed task's areas as it was put back: those to take
// away once no running task holds the application's file, with what the task
// changed in it and their index files, and those that stay, and why.
#[derive(Default)]
pub(in crate::api::agent) struct PutBack {
    pub(super) later: Option<(Vec<String>, TaskRecord)>,
    pub(in crate::api::agent) stayed: Option<(String, Vec<String>)>,
}

// How a task that is put back ended.
#[derive(Clone, Copy)]
pub(in crate::api::agent) enum Ended {
    // It failed in a running prompt: what cannot go back is kept for the
    // prompt's undo.
    Failed,
    // A server stopped under it: what cannot go back stays, and none of it
    // is the undo's. `wrote_app` says whether its agent was let write the
    // application's file itself.
    Halted { wrote_app: bool },
}

// Where a prompt's tasks' changes are kept: the journal, the prompt, and
// what the tasks still running began with, which they may yet put back.
pub(in crate::api::agent) struct Kept<'a> {
    // The project they are made in.
    pub(in crate::api::agent) at: &'a Layout,
    // The file of the application the prompt is about, when it names one.
    pub(in crate::api::agent) app: Option<&'a str>,
    pub(in crate::api::agent) journal: &'a Journal,
    pub(in crate::api::agent) generated: &'a Generated,
    pub(in crate::api::agent) prompt: &'a str,
    pub(in crate::api::agent) live: Vec<&'a Snapshot>,
}

impl<'a> Kept<'a> {
    // Where the changes of prompt `prompt`, whose tasks `workers` still run,
    // are kept.
    pub(super) fn of(context: &'a Context, prompt: &'a str, workers: &'a [Worker]) -> Self {
        Self {
            at: context.scope.layout(),
            app: context.app.as_deref(),
            journal: &context.journal,
            generated: &context.generated,
            prompt,
            live: workers.iter().map(|w| &w.before.files).collect(),
        }
    }

    // Put back what failed task `run` changed, as `record` holds, or keep it
    // in the prompt's record when a file changed since, saying so on the run.
    // The areas it made joined the application's file, which another task may
    // have changed since, so that file is never put back whole: the areas are
    // taken away, their lines and all, with the folders `above`
    // them that were made for them, and the prompt's record keeps that file as
    // it is then. While `app_held` says another running task holds
    // that file, whose agent may be writing it, each area's index stays,
    // empty, and the areas to take away later are returned, with what the
    // task changed in those files. Areas that could not be taken away or
    // emptied are returned too, to be said on the task once it is over.
    pub(in crate::api::agent) fn put_back(
        &self,
        mut record: TaskRecord,
        run: &mut Run,
        app_held: bool,
        above: &[String],
        ended: Ended,
    ) -> PutBack {
        let (at, folder) = (self.at, self.at.root());
        let made = run.made().to_vec();
        let halted = matches!(ended, Ended::Halted { .. });
        let joined = area::application(folder, self.app).ok().and_then(|app| {
            let app_name = named(folder, &app.path);
            // A task that held the file itself, or whose agent was let
            // write it under a server that stopped, is put back whole.
            let whole = match ended {
                Ended::Failed => run.claim().covers(&app_name),
                Ended::Halted { wrote_app } => wrote_app,
            };
            (!made.is_empty() && !whole).then(|| {
                let taken = record.take(&app_name);
                let mut indexes = TaskRecord::default();
                for name in &made {
                    indexes.join(record.take(&area::index_of(at, name)));
                }
                // With a task a server stopped under, whoever else wrote the
                // file while it ran cannot be told from the task: the
                // prompt's record takes the file as it is once the lines are
                // out only where it held the file just as it is now.
                let ours = !halted || self.journal.kept_as_now(self.prompt, &app_name, folder);
                (taken, indexes, app.path, ours)
            })
        });
        // Nothing is written unless all of it can be: each file to put back
        // and each index to take away is as the task left it, and the areas'
        // lines come out of the application's file first, so a write of it
        // that fails leaves everything in place.
        let ready = Journal::unchanged(&record, folder).and_then(|()| match &joined {
            Some((_, indexes, app, _)) => {
                Journal::unchanged(indexes, folder)?;
                if app_held {
                    return Ok(());
                }
                area::unjoin(at, app, &made).map_err(|e| {
                    UndoError::Io(format!(
                        "its areas could not be taken out of the application's file: {e}"
                    ))
                })
            }
            None => Ok(()),
        });
        // The pictures go first, so a server that stops meanwhile leaves none
        // of what is put back.
        let back = ready.and_then(|()| {
            self.forget_pictures(&run.view().id);
            self.journal.put_back(&record, folder)
        });
        match back {
            Ok(_) => {
                let mut back = PutBack::default();
                if let Some((mut taken, indexes, app, ours)) = joined {
                    if !ours {
                        taken = TaskRecord::default();
                    }
                    taken.join(indexes);
                    if app_held {
                        for name in &made {
                            if let Err(e) = fs::write(folder.join(area::index_of(at, name)), "") {
                                back.stayed = Some((
                                    format!("its areas could not be emptied: {e}"),
                                    made.clone(),
                                ));
                            }
                        }
                        // Kept now as well, so the contents it began with
                        // are kept meanwhile, and an undo takes the areas
                        // away should the server end before they go.
                        self.keep_now(taken.clone());
                        back.later = Some((made, taken));
                    } else {
                        if let Err(e) = area::unmake(at, &app, &made, above) {
                            back.stayed =
                                Some((format!("its areas could not be taken away: {e}"), made));
                        }
                        self.keep_now(taken);
                    }
                }
                run.put_back(None);
                back
            }
            // In doubt, a task a server stopped under stays as it is, and
            // none of it goes to the prompt's undo.
            Err(e) if halted => {
                run.put_back(Some(why_kept(e)));
                PutBack::default()
            }
            Err(e) => {
                if let Some((taken, indexes, ..)) = joined {
                    record.join(taken);
                    record.join(indexes);
                }
                self.kept_back(record, run, e);
                PutBack::default()
            }
        }
    }

    // Remove the pictures taken of the application since task `task` began,
    // which show what is put back with it.
    fn forget_pictures(&self, task: &str) {
        let folder = self.at.root();
        if let Some(began) = self.journal.began(task)
            && let Ok(app) = area::application(folder, self.app)
        {
            forget_pictures(folder, &named(folder, &app.path), began);
        }
    }

    // Keep `record`, which could not be put back for `e`, saying so on `run`.
    pub(super) fn kept_back(&self, record: TaskRecord, run: &mut Run, e: UndoError) {
        run.put_back(Some(why_kept(e)));
        self.keep(record);
    }

    // Add `record` to the prompt's, each file's after as it is now.
    pub(super) fn keep_now(&self, record: TaskRecord) {
        match self.journal.noted_now(record, self.at.root()) {
            Ok(record) => self.keep(record),
            Err(e) => tracing::warn!("what a task changed could not be noted: {e}"),
        }
    }

    // Add `record` to the prompt's, so its undo puts it back, and what it
    // made to the files agents made.
    pub(super) fn keep(&self, record: TaskRecord) {
        self.generated.note(self.app, &record);
        if let Err(e) = self.journal.keep(self.prompt, record, &self.live) {
            tracing::warn!("what a task changed could not be kept: {e}");
        }
    }
}

// Why what a task changed could not be put back, for `e`.
fn why_kept(e: UndoError) -> String {
    match e {
        UndoError::Changed(paths) => format!("these changed since: {}", paths.join(", ")),
        e => e.to_string(),
    }
}
