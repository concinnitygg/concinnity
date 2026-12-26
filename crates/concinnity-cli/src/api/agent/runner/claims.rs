//! What a task's worker may write: each write answered from its claim, a
//! claim made wider, and the files something else changed meanwhile.

use super::Drive;
use crate::api::agent::area;
use crate::api::agent::claim::{Ask, Claim, Granted, permitted};
use crate::api::agent::journal::Open;
use crate::api::agent::plan;
use crate::api::agent::prompt::Who;
use crate::api::agent::provider::{Activity, Wants};

impl Drive<'_> {
    // Answer agent `who`'s `request` for what it `wants`: a write the task's
    // claim holds is allowed, and is the task's from then on; anything else
    // is refused with why. The coordinator writes nothing.
    pub(super) fn permit(&mut self, who: &Who, request: &str, wants: &Wants) {
        let answer = self.allow(who, request, wants).err();
        self.say(who, "an answer", |adapter| {
            adapter.permit(request, answer.as_deref())
        });
    }

    // Whether agent `who` may do what it `wants`: the project's file it
    // writes, now the task's, or why not, which shows as its step. The
    // coordinator holds nothing, so it may write nothing. A file something
    // else changed since the prompt left it is noted, as the write is over
    // that change. A write of the agent's own is let under `request`.
    pub(super) fn allow(
        &mut self,
        who: &Who,
        request: &str,
        wants: &Wants,
    ) -> Result<String, String> {
        let (folder, scope) = (&self.context.folder, &self.context.scope);
        let run = self.prompt.run_of(who).ok_or("no task is running")?;
        let allowed = permitted(wants, folder, run.claim(), scope);
        // Kept with the open task too, so a server that stops knows what
        // was the agent's to put back.
        if let (Ok(path), Who::Worker(id)) = (&allowed, who) {
            self.context.journal.let_write(id, path);
            let began = self
                .workers
                .iter()
                .find(|w| w.id == *id)
                .and_then(|w| w.before.files.get(path))
                .map(|entry| entry.hash().to_string());
            if self.left.let_write(path, id, request, began.as_deref()) {
                self.strayed(path);
            }
        }
        let run = self.prompt.run_of(who).ok_or("no task is running")?;
        run.fold(match &allowed {
            Ok(path) => Activity::Wrote(path.clone()),
            Err(why) => Activity::Step(format!("Refused: {why}")),
        });
        allowed
    }

    // Task `id`'s worker asks to hold more: granted unless a task of the
    // prompt not run yet writes part of it, or another live task holds it.
    pub(super) fn widen(&mut self, id: &str, ask: &Ask) -> Result<Claim, String> {
        if let Some(title) = plan::owner(self.prompt.later(), ask) {
            return Err(format!(
                "the task '{title}' comes after you and writes that; leave it to that task, \
                 and say in `unsolved` what it needs"
            ));
        }
        if let Some(name) = self.unmaking(ask) {
            return Err(format!(
                "the area {name} is being taken away, as the task that made it failed; \
                 claim something else, or ask the user"
            ));
        }
        let run = self.prompt.worker(id).ok_or("no task is running")?;
        if run.state().is_over() {
            return Err("the task has ended".to_string());
        }
        // Kept before the grant makes them, as when the task began, so a
        // server that stops from here on takes the new areas away too.
        if !ask.new_areas.is_empty() {
            self.reopen(id, &ask.new_areas)
                .map_err(|e| format!("the project could not be noted: {e}"))?;
        }
        self.note_strayed();
        let granted = (self.context.grant)(id, self.context.app.as_deref(), ask);
        self.left.settle(
            granted
                .iter()
                .flat_map(|g| g.wrote.iter().map(String::as_str)),
        );
        if granted.is_err()
            && let Err(e) = self.reopen(id, &[])
        {
            tracing::warn!("what the task holds could not be kept: {e}");
        }
        let Granted { claim, wrote, .. } = granted?;
        let run = self.prompt.worker(id).ok_or("no task is running")?;
        run.claimed(claim.clone(), wrote, &ask.new_areas);
        if let Err(e) = self.reopen(id, &[]) {
            tracing::warn!("what the task holds could not be kept: {e}");
        }
        Ok(claim)
    }

    // Keep running task `id`'s open record again, as the task stands now,
    // with the areas `more` about to be made for it.
    fn reopen(&mut self, id: &str, more: &[String]) -> std::io::Result<()> {
        let Some(run) = self.prompt.worker(id) else {
            return Ok(());
        };
        let (title, claim) = (run.view().title.clone(), run.claim().clone());
        let wrote = run.wrote().iter().cloned().collect();
        // Only a name nothing is under: an area that is there is not the
        // task's, and the grant refuses it.
        let free = more
            .iter()
            .filter(|name| area::is_free(&self.context.folder, name));
        let made = run.made().iter().chain(free).cloned().collect();
        let Some(worker) = self.workers.iter().find(|w| w.id == id) else {
            return Ok(());
        };
        self.context.journal.open(&Open {
            task: id.to_string(),
            title,
            since: worker.since,
            before: worker.before.files.clone(),
            folders: worker.before.folders.clone(),
            claim,
            wrote,
            made,
        })
    }

    // The area of `ask` that a failed task made and is to be taken away.
    fn unmaking(&self, ask: &Ask) -> Option<String> {
        ask.parts().into_iter().find_map(|part| {
            let name = area::in_areas(&part)?.split('/').next()?;
            self.unmade
                .iter()
                .flat_map(|unmade| &unmade.names)
                .find(|unmade| unmade.eq_ignore_ascii_case(name))
                .cloned()
        })
    }

    // Note each file something else changed since the prompt left it, before
    // the server writes for the prompt again.
    pub(super) fn note_strayed(&mut self) {
        for path in self.left.strayed() {
            self.strayed(&path);
        }
    }

    // Something else changed the file at `path` since the prompt left it:
    // noted for the prompt's undo, and for each task running, which is not
    // put back over it should it fail.
    fn strayed(&mut self, path: &str) {
        self.context.journal.stray(self.prompt.id(), path);
        for worker in &mut self.workers {
            worker.strayed.insert(path.to_string());
        }
    }
}
