//! The server's check and cook of each task's work, one task at a time, and
//! the tasks whose check waits on another.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use super::{Drive, RunEvent};
use crate::api::agent::area;
use crate::api::agent::check::{Routed, Routing, Verdict, verify};
use crate::api::agent::files;
use crate::api::agent::problem::Problem;
use crate::api::agent::prompt::{Found, Who};
use crate::api::agent::provider::Activity;
use crate::api::agent::run::{AfterCheck, Run, State, TurnEnd};
use crate::api::agent::scope::{Scope, same};
use crate::api::agent::used;

impl Drive<'_> {
    // What task `id`'s problems are told apart by.
    pub(super) fn routing(&mut self, id: &str) -> Option<Routing> {
        let writes = &self.context.writes;
        let (wrote, standing) = (writes.files_of(id), writes.standing(id));
        let changed = self.commanded(id);
        // While a failed task waits to be planned again, what it changed is the
        // next plan's to see to.
        let later = if self.replan {
            let failed = self.prompt.failures().iter();
            failed.flat_map(|task| task.files.clone()).collect()
        } else {
            BTreeSet::new()
        };
        Some(Routing {
            task: id.to_string(),
            wrote,
            earlier: self.prompt.wrote_before(),
            done: self.prompt.done_tasks(),
            before: self.worker(id)?.before.clone(),
            outset: self.outset.clone().unwrap_or_default(),
            standing,
            later,
            changed,
        })
    }

    // The files an application may build from that changed since task `id`
    // began, when its worker runs commands, other than by the server's writes,
    // any task's: what a command made, changed or took away, or the user did.
    // No one can be shown to have made these, so they have the task checked
    // and are no one's.
    fn commanded(&mut self, id: &str) -> BTreeSet<String> {
        let at = self.context.layout.clone();
        let Some((named, before)) = self.worker(id).and_then(|w| w.stamps.as_ref()) else {
            return BTreeSet::new();
        };
        let now = files::stamps(&Scope::of(at), named);
        let mut changed = files::restamped(before, &now);
        changed.retain(|file| !self.context.writes.holds_own(file));
        changed
    }

    // What follows the end of one of task `id`'s worker's turns.
    pub(super) fn worker_turn(&mut self, id: &str, turn: TurnEnd) {
        match turn {
            TurnEnd::Pending | TurnEnd::AwaitAnswer => {}
            TurnEnd::Over => self.close(&Who::Worker(id.to_string())),
            TurnEnd::Check => {
                if let Some(run) = self.prompt.worker(id) {
                    run.checking();
                }
                if !self.checks.queue.iter().any(|queued| queued == id) {
                    self.checks.queue.push_back(id.to_string());
                }
                self.pump();
            }
        }
    }

    // Check the next task waiting for it, on a thread of its own, unless one
    // is being checked.
    pub(super) fn pump(&mut self) {
        if self.checks.busy.is_some() || self.context.stopping.load(Ordering::Relaxed) {
            return;
        }
        while let Some(id) = self.checks.queue.pop_front() {
            let checking = self
                .prompt
                .worker(&id)
                .is_some_and(|run| run.state() == State::Checking);
            if !checking {
                continue;
            }
            let Some(routing) = self.routing(&id) else {
                continue;
            };
            let changes = [&routing.wrote, &routing.earlier, &routing.changed];
            if !changes.into_iter().any(|files| self.builds(files)) {
                self.unchecked(&id);
                continue;
            }
            match self.verify(&id, routing) {
                Ok(()) => return,
                Err(why) => {
                    if let Some(run) = self.prompt.worker(&id) {
                        run.failed(why);
                    }
                    self.close(&Who::Worker(id));
                }
            }
        }
    }

    // Check the project, and cook it, on a thread of its own, for the task or
    // the prompt numbered `id`.
    fn verify(&mut self, id: &str, routing: Routing) -> Result<(), String> {
        let at = self.context.layout.clone();
        let cook = Arc::clone(&self.context.cook);
        let stopping = Arc::clone(&self.context.stopping);
        let writes = Arc::clone(&self.context.writes);
        let sender = self.sender.clone();
        let task = id.to_string();
        std::thread::Builder::new()
            .name("agent-check".to_string())
            .spawn(move || {
                let cook = |root: &Path| cook(root, &stopping);
                let standing = || writes.standing(&task);
                let (verdict, routed) = verify(&at, routing, &standing, &cook);
                drop(sender.send(RunEvent::Verified {
                    task,
                    verdict,
                    routed,
                }));
            })
            .map_err(|e| format!("the check could not start: {e}"))?;
        self.checks.busy = Some(id.to_string());
        self.checks.began = self.context.writes.made();
        Ok(())
    }

    // Whether a task changed what an application builds and no check that
    // passed one has seen the project as the prompt left it.
    pub(super) fn is_unlooked(&self) -> bool {
        !self.context.stopping.load(Ordering::Relaxed)
            && self.checks.looked != Some(self.context.writes.made())
            && self.builds(&self.prompt.wrote_before())
    }

    // Whether any of `files` may change what an application builds: an asset
    // or `.jsonl` file, or one an application used or named when a task of the
    // prompt began or names now.
    fn builds(&self, files: &BTreeSet<String>) -> bool {
        let at = &self.context.layout;
        if files.iter().any(|file| area::builds(at, file)) {
            return true;
        }
        let named = |sources: &BTreeSet<String>| {
            files
                .iter()
                .any(|file| sources.iter().any(|source| same(source, file)))
        };
        !files.is_empty() && (named(&self.checks.named) || named(&used::sources(at)))
    }

    // Task `id`, and the prompt's tasks before it, changed nothing an
    // application builds, so it passes with no check and no cook.
    fn unchecked(&mut self, id: &str) {
        let Some(run) = self.prompt.worker(id) else {
            return;
        };
        match run.checked(Ok(())) {
            AfterCheck::Retry(message) => self.tell(id, &message),
            AfterCheck::Over => self.close(&Who::Worker(id.to_string())),
        }
    }

    // The prompt is over and its agents are gone: check the project once more
    // when no check has seen it as it now is, so what the prompt shows is never
    // what an earlier check found. Whether that is still to end; a stop ends it.
    pub(super) fn looks_last(&mut self) -> bool {
        if self.context.stopping.load(Ordering::Relaxed) {
            if self.checks.looked != Some(self.context.writes.made()) {
                self.prompt.found = Found::default();
            }
            return false;
        }
        if !self.is_unlooked() {
            return false;
        }
        if self.checks.busy.is_none() {
            let id = self.prompt.id().to_string();
            // Every problem is only shown, as no task is left to fix one.
            let routing = Routing {
                earlier: self.prompt.wrote_before(),
                ..Routing::default()
            };
            if let Err(why) = self.verify(&id, routing) {
                self.checks.began = self.context.writes.made();
                self.looked_last(Verdict::Fail(why), &Routed::default());
                return false;
            }
        }
        true
    }

    // The last look at the project ended with `verdict`.
    fn looked_last(&mut self, verdict: Verdict, routed: &Routed) {
        let mut problems = routed.elsewhere();
        if let Verdict::Fix(why) | Verdict::Fail(why) = verdict {
            problems.push(Problem::unplaced(why));
        }
        self.checks.looked = Some(self.checks.began);
        self.prompt.found = Found {
            problems,
            unused: routed.unused.clone(),
        };
    }

    // The server's check of task `id` ended with `verdict`.
    pub(super) fn verified(&mut self, id: &str, verdict: Verdict, routed: &Routed) {
        if self.checks.busy.as_deref() == Some(id) {
            self.checks.busy = None;
        }
        // The stop on its way ends the prompt; the agent is told nothing.
        if self.context.stopping.load(Ordering::Relaxed) {
            return;
        }
        if self.prompt.is_over() {
            // One of a task that ended meanwhile says nothing of the project
            // as it was left.
            if id == self.prompt.id() {
                self.looked_last(verdict, routed);
            }
            return;
        }
        // The running task this one's cook waits on, if any.
        let waits_on = match &verdict {
            Verdict::Wait(other) | Verdict::Theirs { id: other, .. } => Some(other.clone()),
            _ => None,
        };
        let waited = waits_on.as_deref().map(|other| {
            self.prompt
                .title(other)
                .unwrap_or_else(|| other.to_string())
        });
        let mut found = None;
        let after = match self.prompt.worker(id) {
            Some(run) if run.state() == State::Checking => {
                found = Some(Found {
                    problems: routed.elsewhere(),
                    unused: routed.unused.clone(),
                });
                run.found_elsewhere(&routed.elsewhere(), &routed.unused);
                match verdict {
                    Verdict::Fail(why) => {
                        run.failed(why);
                        Some(AfterCheck::Over)
                    }
                    Verdict::Fix(problems) => Some(run.checked(Err(problems))),
                    Verdict::Clean => {
                        Some(run.checked_elsewhere(&routed.appeared, &routed.dropped))
                    }
                    Verdict::Wait(_) => None,
                    Verdict::Theirs { id: other, why } => {
                        self.tell_cook_failed(&other, &why);
                        None
                    }
                }
            }
            _ => None,
        };
        if let Some(found) = found {
            self.prompt.found = found;
        }
        let done = |run: &mut Run| run.state() == State::Done;
        let passed = self.prompt.worker(id).is_some_and(done);
        self.checks.looked = passed.then_some(self.checks.began);
        if let (Some(other), Some(title)) = (&waits_on, &waited) {
            if let Some(run) = self.prompt.worker(id) {
                run.fold(Activity::Step(format!("Waiting for '{title}' to cook")));
            }
            // A task that ended while this check ran will not check again,
            // so this one is checked again now rather than left waiting.
            if self.workers.iter().any(|w| &w.id == other) {
                if let Some(worker) = self.worker(id) {
                    worker.waiting = true;
                }
            } else if !self.checks.queue.iter().any(|queued| queued == id) {
                self.checks.queue.push_back(id.to_string());
            }
            self.end_waits();
        }
        match after {
            Some(AfterCheck::Retry(message)) => self.tell(id, &message),
            Some(AfterCheck::Over) => self.close(&Who::Worker(id.to_string())),
            None => {}
        }
        // A check that ended other than waiting may let a waiting one cook.
        if waits_on.is_none() {
            self.recheck_waiting();
        }
        self.pump();
    }

    // The cook failed on an asset running task `other` wrote, for
    // `why`: tell its worker, as a new turn. One whose turn had ended is told as
    // its own check tells it, within the same retries, so two tasks that undo
    // each other's work never send each other back for ever.
    fn tell_cook_failed(&mut self, other: &str, why: &str) {
        let Some(run) = self.prompt.worker(other) else {
            return;
        };
        if run.state().is_over() || run.state() == State::Asking {
            return;
        }
        let why = format!("The cook failed: {why}");
        let message = if run.state() == State::Checking {
            run.checked(Err(why))
        } else {
            run.check_failed(&why);
            run.sent();
            AfterCheck::Retry(format!(
                "The cook of the application failed on an asset you wrote. Fix it, \
                 then call done again.\n\n{why}"
            ))
        };
        if let Some(worker) = self.worker(other) {
            worker.waiting = false;
        }
        self.checks.queue.retain(|queued| queued != other);
        match message {
            AfterCheck::Retry(message) => self.tell(other, &message),
            AfterCheck::Over => self.close(&Who::Worker(other.to_string())),
        }
    }

    // Send task `id`'s worker `message` as its next turn.
    fn tell(&mut self, id: &str, message: &str) {
        self.say(&Who::Worker(id.to_string()), "the check", |adapter| {
            adapter.message(message)
        });
    }

    // When nothing is left to check and every running task waits on another,
    // none of them can cook: each ends as clean without a cook, as one with a
    // problem elsewhere does, so they never wait on each other for ever.
    fn end_waits(&mut self) {
        let stuck = self.checks.busy.is_none()
            && self.checks.queue.is_empty()
            && !self.workers.is_empty()
            && self.workers.iter().all(|w| w.waiting);
        if !stuck {
            return;
        }
        let waiting: Vec<String> = self
            .workers
            .iter_mut()
            .map(|w| {
                w.waiting = false;
                w.id.clone()
            })
            .collect();
        for id in waiting {
            let over = self
                .prompt
                .worker(&id)
                .filter(|run| run.state() == State::Checking)
                .map(|run| run.checked(Ok(())));
            if over == Some(AfterCheck::Over) {
                self.close(&Who::Worker(id));
            }
        }
    }

    // Check again each task whose check waits on another.
    pub(super) fn recheck_waiting(&mut self) {
        let waiting: Vec<String> = self
            .workers
            .iter_mut()
            .filter_map(|w| std::mem::take(&mut w.waiting).then(|| w.id.clone()))
            .collect();
        for id in waiting {
            if !self.checks.queue.contains(&id) {
                self.checks.queue.push_back(id);
            }
        }
    }
}
