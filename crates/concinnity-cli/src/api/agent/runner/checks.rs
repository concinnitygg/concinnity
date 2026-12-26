//! The server's check and cook of each task's work, one task at a time, and
//! the tasks whose check waits on another.

use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use super::{Drive, RunEvent};
use crate::api::agent::area;
use crate::api::agent::check::{Other, Routed, Routing, Verdict, verify};
use crate::api::agent::prompt::Who;
use crate::api::agent::provider::Activity;
use crate::api::agent::run::{AfterCheck, State, TurnEnd};

impl Drive<'_> {
    // What task `id`'s problems are told apart by.
    pub(super) fn routing(&mut self, id: &str) -> Option<Routing> {
        let others = self.others(id);
        let before = self.worker(id)?.before.known.clone();
        let wrote = self.prompt.worker(id)?.wrote().clone();
        Some(Routing {
            wrote,
            earlier: self.prompt.wrote_before(),
            before,
            others,
        })
    }

    // The prompt's running tasks other than `id`, and what each holds. A task
    // whose run is over still counts until its worker is gone: what it wrote
    // stays in the project until then, and is not another's to fix.
    fn others(&mut self, id: &str) -> Vec<Other> {
        let workers = &self.workers;
        self.prompt
            .workers()
            .filter(|run| {
                let other = &run.view().id;
                other != id && (!run.state().is_over() || workers.iter().any(|w| &w.id == other))
            })
            .map(|run| Other {
                id: run.view().id.clone(),
                title: run.view().title.clone(),
                claim: run.claim().clone(),
            })
            .collect()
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

    // The index files of the areas made for task `id` that hold nothing.
    fn left_empty(&mut self, id: &str) -> Vec<String> {
        let made = self
            .prompt
            .worker(id)
            .map_or_else(Vec::new, |run| run.made().to_vec());
        let at = self.context.scope.layout();
        made.iter()
            .map(|name| area::index_of(at, name))
            .filter(|index| {
                fs::read_to_string(at.root().join(index)).is_ok_and(|text| text.trim().is_empty())
            })
            .collect()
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
            let at = self.context.scope.layout().clone();
            let cook = Arc::clone(&self.context.cook);
            let stopping = Arc::clone(&self.context.stopping);
            let sender = self.sender.clone();
            let task = id.clone();
            let spawned = std::thread::Builder::new()
                .name("agent-check".to_string())
                .spawn(move || {
                    let cook = |root: &Path| cook(root, &stopping);
                    let (verdict, routed) = verify(&at, &routing, &cook);
                    drop(sender.send(RunEvent::Verified {
                        task,
                        verdict,
                        routed,
                    }));
                });
            match spawned {
                Ok(_) => {
                    self.checks.busy = Some(id);
                    return;
                }
                Err(e) => {
                    if let Some(run) = self.prompt.worker(&id) {
                        run.failed(format!("the check could not start: {e}"));
                    }
                    self.close(&Who::Worker(id));
                }
            }
        }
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
        // A task is not done while an area made for it holds nothing: the
        // agent is told, as of any problem of its own.
        let empty = self.left_empty(id);
        let verdict = match verdict {
            Verdict::Clean if !empty.is_empty() => Verdict::Fix(format!(
                "These areas were made for the task and their index files are still empty: {}. Write each area's assets in its index file.",
                empty.join(", ")
            )),
            verdict => verdict,
        };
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
        let after = match self.prompt.worker(id) {
            Some(run) if run.state() == State::Checking => {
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

    // The cook failed on an id in running task `other`'s area, for `why`: tell
    // its worker, as a new turn.
    fn tell_cook_failed(&mut self, other: &str, why: &str) {
        let Some(run) = self.prompt.worker(other) else {
            return;
        };
        if run.state().is_over() || run.state() == State::Asking {
            return;
        }
        run.check_failed(&format!("The cook failed: {why}"));
        run.sent();
        if let Some(worker) = self.worker(other) {
            worker.waiting = false;
        }
        self.checks.queue.retain(|queued| queued != other);
        self.tell(
            other,
            &format!(
                "The cook of the application failed on an id in your area. Fix it, then \
                 call done again.\n\n{why}"
            ),
        );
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
