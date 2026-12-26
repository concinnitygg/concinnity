//! What a task's end leaves: what it changed is kept or put back, the areas
//! it made may go, and the prompt is kept as it stands.

use std::collections::BTreeSet;
use std::fs;

use super::put_back::{Ended, Kept, PutBack};
use super::{Context, Drive, Unmade, Worker};
use crate::api::agent::area;
use crate::api::agent::journal::{Journal, Recorded, TaskRecord, UndoError};
use crate::api::agent::kept;
use crate::api::agent::prompt::{RunView, Who};
use crate::api::agent::run::{Run, State};
use crate::api::feed::now;

impl Drive<'_> {
    // Take away the areas of failed tasks left joined to the application's
    // file, once no running task holds it, and keep that in the prompt's
    // record. What could not be taken away is said on its task.
    fn unmake(&mut self) {
        if self.unmade.is_empty()
            || self
                .app_name()
                .is_some_and(|app| self.prompt.claims().any(|claim| claim.covers(&app)))
        {
            return;
        }
        let prompt_id = self.prompt.id().to_string();
        let folder = &self.context.folder;
        let kept = Kept::of(&self.context, &prompt_id, &self.workers);
        let mut left = Vec::new();
        for unmade in std::mem::take(&mut self.unmade) {
            // An index written since is not this task's to take away; one
            // gone already is.
            let (stayed, gone): (Vec<String>, Vec<String>) =
                unmade.names.into_iter().partition(|name| {
                    fs::metadata(folder.join(area::index_of(name))).is_ok_and(|m| m.len() > 0)
                });
            let taken = area::application(folder, self.context.app.as_deref())
                .and_then(|app| area::unmake(folder, &app.path, &gone, unmade.all));
            kept.keep_now(unmade.taken, folder);
            match taken {
                Err(e) => left.push((
                    unmade.id,
                    format!("its areas could not be taken away: {e}"),
                    gone.into_iter().chain(stayed).collect(),
                )),
                Ok(()) if !stayed.is_empty() => left.push((
                    unmade.id,
                    "another task wrote in its areas meanwhile".to_string(),
                    stayed,
                )),
                Ok(()) => {}
            }
        }
        for (id, why, names) in left {
            self.left_behind(&id, &why, &names);
        }
    }

    // Say on task `id`, which is over, that areas `names` it made stay, for
    // `why`.
    fn left_behind(&mut self, id: &str, why: &str, names: &[String]) {
        let files: Vec<String> = names.iter().map(|name| area::index_of(name)).collect();
        self.prompt
            .left_behind(id, &format!("{why}: {}", files.join(", ")), &files);
    }

    // Task `id` is over: note what it changed, keep that in the prompt's
    // record, or put it back if the task failed, keep the prompt as it stands,
    // then go on.
    pub(super) fn task_over(&mut self, id: &str) {
        // What its agent last wrote is as it left it, unless something else
        // changed that since.
        self.left.over(id);
        self.note_strayed();
        let at = self.workers.iter().position(|w| w.id == id);
        let worker = at.map(|at| self.workers.remove(at));
        self.checks.queue.retain(|queued| queued != id);
        let strayed = worker
            .as_ref()
            .map_or_else(BTreeSet::new, |w| w.strayed.clone());
        // Whether the folder of areas was made while the task ran.
        let areas_made = worker
            .as_ref()
            .is_some_and(|w| !w.before.folders.contains(area::AREAS));
        let prompt_id = self.prompt.id().to_string();
        let app = self.app_name();
        let Some(run) = self.prompt.worker(id) else {
            return;
        };
        let (record, mut recorded) = note(&self.context, worker, run);
        let outside = self
            .context
            .scope
            .outside(recorded.agent.iter().map(|file| file.path.as_str()));
        run.finish(recorded.agent, &outside);
        (self.context.release)(id);
        let state = run.state();
        let puts_back = state == State::Failed && !record.is_empty();
        // Putting a file back would lose what something else changed in it
        // while the task ran, so the task's changes stay. The application's
        // file is put back whole only for a task that held it: otherwise
        // only the lines of the task's areas come out of it, and what else
        // changed in it stays.
        let whole_app = app.as_ref().is_some_and(|app| run.claim().covers(app));
        let edited: Vec<String> = record
            .paths()
            .filter(|path| strayed.contains(*path))
            .filter(|path| whole_app || Some(*path) != app.as_deref())
            .map(str::to_string)
            .collect();
        let app_held = puts_back && self.app_held_beside(id);
        // What the prompt's other tasks wrote is theirs, not something else's.
        recorded
            .others
            .retain(|file| !self.prompt.wrote_beside(id, &file.path));
        // Noted beside each task still running, before any of it is put
        // back: a server that stops must not put one of those back onto
        // what it began with where this task changed it since.
        for worker in &self.workers {
            self.context.journal.beside(&worker.id, record.paths());
        }
        let kept = Kept::of(&self.context, &prompt_id, &self.workers);
        let back = match self.prompt.worker(id) {
            Some(run) if puts_back && !edited.is_empty() => {
                kept.kept_back(record, run, UndoError::Changed(edited));
                PutBack::default()
            }
            Some(run) if puts_back => kept.put_back(
                record,
                run,
                &self.context.folder,
                app_held,
                areas_made,
                Ended::Failed,
            ),
            _ => {
                kept.keep(record);
                PutBack::default()
            }
        };
        if let Some((names, taken)) = back.later {
            self.unmade.push(Unmade {
                id: id.to_string(),
                names,
                all: areas_made,
                taken,
            });
        }
        self.context.journal.shut(id);
        self.prompt.task_over(id, recorded.others);
        if let Some((why, names)) = back.stayed {
            self.left_behind(id, &why, &names);
        }
        self.unmake();
        self.left.settle([]);
        // With no task running, a file back as it was leaves the record.
        if self.workers.is_empty()
            && let Err(e) = self
                .context
                .journal
                .keep(&prompt_id, TaskRecord::default(), &[])
        {
            tracing::warn!("the prompt's record could not be settled: {e}");
        }
        self.keep_so_far();
        if self.prompt.is_over() {
            self.close(&Who::Coordinator);
            return;
        }
        // A polish task that failed is put back and left at that.
        if state != State::Done && !self.prompt.is_polish(id) {
            self.replan = true;
        }
        // Another task's check may have waited on this one.
        self.recheck_waiting();
        self.pump();
        self.go_on();
    }

    // Keep the prompt as it stands, so a server that ends before it does
    // keeps what its finished tasks did.
    pub(super) fn keep_so_far(&mut self) {
        self.show();
        let view = RunView {
            undoable: self.context.journal.has(self.prompt.id()),
            ..self.last.clone()
        };
        if let Err(e) = self.keep(&view) {
            tracing::warn!("the prompt could not be kept: {e}");
        }
    }

    // Keep `view` of the prompt, with its tasks' briefs.
    pub(super) fn keep(&self, view: &RunView) -> std::io::Result<()> {
        let context = &self.context;
        context
            .history
            .save_with(view, self.prompt.briefs(), &context.project)
    }

    // The prompt is over: keep it, and tell `publish`.
    pub(super) fn end(mut self) -> RunView {
        let id = self.prompt.id().to_string();
        let undoable = self.context.journal.has(&id);
        self.drop_unused_app(undoable);
        self.context.journal.over(&id);
        self.prompt.close(now(), undoable);
        self.show();
        if let Err(e) = self.keep(&self.last) {
            tracing::warn!("the prompt could not be kept: {e}");
        }
        kept::clear_old(
            &self.context.journal,
            &self.context.history,
            self.context.undo_keep_days,
            now(),
        );
        self.last
    }

    // Take away the application started for the prompt when it ends with
    // none of its changes `kept`, so a prompt that failed or was stopped
    // before a task finished leaves no empty application. Kept changes are
    // the Undo's to take away, the application with them.
    fn drop_unused_app(&self, kept: bool) {
        if kept {
            return;
        }
        if let Some(started) = &self.context.started
            && let Err(e) = started.take_away(&self.context.folder)
        {
            let app = &started.file;
            tracing::warn!("the unused application in {app} could not be taken away: {e}");
        }
    }
}

// Note on `run` what its task, which `worker` ran, changed: the record of it,
// and the files. Only what the agent was let write is its doing: a file the
// user saved meanwhile is reported, neither blamed on it nor undone. A task
// whose project could not be noted before it began changed nothing.
fn note(context: &Context, worker: Option<Worker>, run: &mut Run) -> (TaskRecord, Recorded) {
    let Some(Worker { before, since, .. }) = worker else {
        return Default::default();
    };
    let scope = &context.scope;
    match context.journal.snapshot(&context.folder, scope) {
        Ok(after) => {
            let wrote = |path: &str| run.wrote().contains(path);
            let (record, recorded) =
                Journal::task(&before.files, &after, &before.folders, wrote, scope);
            (record.since(since), recorded)
        }
        Err(e) => {
            run.exited(format!("what the task changed could not be noted: {e}"));
            Default::default()
        }
    }
}
