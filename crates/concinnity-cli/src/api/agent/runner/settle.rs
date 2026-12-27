//! What a task's end leaves: its changes stay, however it ended, and the prompt
//! is kept as it stands.

use super::Drive;
use crate::api::agent::journal::Wrote;
use crate::api::agent::kept;
use crate::api::agent::prompt::RunView;
use crate::api::agent::run::State;
use crate::api::feed::now;

impl Drive<'_> {
    // Task `id` is over: note what it changed, keep the prompt as it stands,
    // then go on.
    pub(super) fn task_over(&mut self, id: &str) {
        self.workers.retain(|worker| worker.id != id);
        self.checks.queue.retain(|queued| queued != id);
        let wrote = self.context.writes.wrote(id);
        let Some(run) = self.prompt.worker(id) else {
            return;
        };
        self.context
            .generated
            .note(self.context.app.as_deref(), &wrote);
        run.finish(wrote.into_iter().map(Wrote::into).collect());
        let state = run.state();
        self.context.writes.over(id);
        (self.context.release)(id);
        self.prompt.task_over(id);
        self.keep_so_far();
        if self.prompt.is_over() {
            self.close_leads();
            return;
        }
        // The polish is extra, so one that failed is left at that.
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
            undoable: self.undoable(),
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
            .save_with(view, self.prompt.briefs(), context.root())
    }

    // The prompt is over: keep it, and tell `publish`.
    pub(super) fn end(mut self) -> RunView {
        self.drop_unused_app();
        self.prompt.close(now(), self.undoable());
        self.show();
        if let Err(e) = self.keep(&self.last) {
            tracing::warn!("the prompt could not be kept: {e}");
        }
        if let Err(e) = self.context.writes.journal().prune() {
            tracing::warn!("old undo history could not be cleared: {e}");
        }
        kept::clear_old(
            self.context.writes.journal(),
            &self.context.history,
            self.context.undo_keep_days,
            now(),
        );
        self.last
    }

    // Whether something of the prompt is kept to undo.
    fn undoable(&self) -> bool {
        self.context.writes.journal().has(self.prompt.id())
    }

    // Take away the application started for the prompt when nobody wrote to it
    // since and the prompt wrote nothing else, so one that failed or was
    // stopped before a task began leaves no empty application.
    fn drop_unused_app(&self) {
        let writes = &self.context.writes;
        let Some(started) = &self.context.started else {
            return;
        };
        if !writes.only(&started.file) {
            return;
        }
        let gone = started.take_away(self.context.root());
        if let Err(e) = gone.and_then(|gone| {
            if gone {
                writes.journal().drop_run(self.prompt.id())?;
            }
            Ok(())
        }) {
            let app = &started.file;
            tracing::warn!("the unused application in {app} could not be taken away: {e}");
        }
    }
}
