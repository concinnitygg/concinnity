//! What a task's worker may write: each write made from its claim, and a claim
//! made wider.

use std::path::Path;

use super::Drive;
use crate::api::agent::claim::{Ask, Claim, Granted, writable};
use crate::api::agent::plan;
use crate::api::agent::prompt::Who;
use crate::api::agent::provider::Activity;
use crate::api::agent::writes::{Change, Written};

impl Drive<'_> {
    // Make `change` to the file at `full` for agent `agent`, the worker of task
    // `id`, when its claim holds it: the file is then the task's. Why not shows
    // as its step.
    pub(super) fn write(
        &mut self,
        agent: u32,
        id: &str,
        full: &Path,
        change: Change,
    ) -> Result<Written, String> {
        let run = self.prompt.worker(id).ok_or("no task is running")?;
        if run.state().is_over() {
            return Err("the task has ended".to_string());
        }
        let path = writable(&full.to_string_lossy(), run.claim(), &self.context.scope);
        let written = path.and_then(|path| self.context.writes.change(agent, id, &path, change));
        run.fold(match &written {
            Ok(written) => Activity::Wrote(written.path.clone()),
            Err(why) => Activity::Step(format!("Refused: {why}")),
        });
        written
    }

    // Task `id`'s worker asks to hold more: granted unless a task of the
    // prompt not run yet writes part of it, or another live task holds it.
    pub(super) fn widen(&mut self, id: &str, ask: &Ask) -> Result<Claim, String> {
        // A small fix makes no new part: its worker stops, and the planner
        // plans the request.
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
        let run = self.prompt.worker(id).ok_or("no task is running")?;
        if run.state().is_over() {
            return Err("the task has ended".to_string());
        }
        let Granted { claim, wrote, .. } = self.grant(id, ask)?;
        let run = self.prompt.worker(id).ok_or("no task is running")?;
        run.claimed(claim.clone(), wrote, &ask.new_areas);
        Ok(claim)
    }

    // Grant task `id` what it asks to hold. A file directly in the project's
    // folder written for it is the application's, which its agents may see from
    // then on.
    pub(super) fn grant(&mut self, id: &str, ask: &Ask) -> Result<Granted, String> {
        let context = &mut self.context;
        let app = context.app.as_deref();
        let granted = (context.grant)(id, app, ask, &context.scope, &mut context.writes)?;
        for file in granted.wrote.iter().filter(|path| !path.contains('/')) {
            context.scope.add_app(file);
        }
        Ok(granted)
    }
}
