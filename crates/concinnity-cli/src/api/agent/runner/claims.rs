//! What a task's worker may write: each write answered from its claim, a
//! claim made wider, and the files something else changed meanwhile.

use super::Drive;
use crate::api::agent::area;
use crate::api::agent::claim::{Ask, Claim, Granted, writable};
use crate::api::agent::journal::Open;
use crate::api::agent::plan;
use crate::api::agent::prompt::Who;
use crate::api::agent::provider::Activity;

impl Drive<'_> {
    // Whether agent `who` may write the file at `path`: the project's name of
    // it, now the task's, or why not, which shows as its step. The
    // coordinator holds nothing, so it may write nothing. A file something
    // else changed since the prompt left it is noted, as the write is over
    // that change.
    pub(super) fn allow(&mut self, who: &Who, path: &str) -> Result<String, String> {
        let run = self.prompt.run_of(who).ok_or("no task is running")?;
        let allowed = writable(path, run.claim(), &self.context.scope);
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
            if self.left.let_write(path, id, began.as_deref()) {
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
        // A small fix makes no new part: its worker stops, and the planner
        // plans the request once what it changed is put back.
        if self.prompt.is_fix(id) && !ask.new_areas.is_empty() {
            let why = format!("it asked for the new area {}", ask.new_areas.join(", "));
            if let Some(run) = self.prompt.worker(id) {
                run.hand_back(&why);
            }
            self.close(&Who::Worker(id.to_string()));
            return Err(
                "a small fix makes no new area, so the planner plans the request; end your \
                 turn now"
                    .to_string(),
            );
        }
        if let Some(title) = plan::owner(self.prompt.later(), ask, self.context.scope.layout()) {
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
        let granted = self.grant(id, ask);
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

    // Grant task `id` what it asks to hold. A file directly in the project's
    // folder written for it is the application's, which its agents may see from
    // then on.
    pub(super) fn grant(&mut self, id: &str, ask: &Ask) -> Result<Granted, String> {
        let context = &mut self.context;
        let granted = (context.grant)(id, context.app.as_deref(), ask, &context.scope);
        let wrote = granted.iter().flat_map(|granted| &granted.wrote);
        for file in wrote.clone().filter(|path| !path.contains('/')) {
            context.scope.add_app(file);
        }
        self.left.settle(wrote.map(String::as_str));
        granted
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
        let at = self.context.scope.layout();
        let free = more.iter().filter(|name| area::is_free(at, name));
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
        let at = self.context.scope.layout();
        ask.parts(at).into_iter().find_map(|part| {
            let name = area::in_areas(at, &part)?.split('/').next()?;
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
