//! What runs next: what the coordinator sends the request to, the planner's
//! plan, each task's worker once the tasks it waits for are done, and a new
//! plan once a task has failed.

use std::collections::BTreeSet;
use std::time::Instant;

use super::agents::BUDGET;
use super::{Before, Drive, Worker};
use crate::api::agent::area;
use crate::api::agent::brief;
use crate::api::agent::check::check;
use crate::api::agent::claim::{Claim, Granted};
use crate::api::agent::journal::Open;
use crate::api::agent::plan::{Plan, Route, Task};
use crate::api::agent::prompt::{RunView, Who};
use crate::api::agent::run::{State, TurnEnd};
use crate::api::agent::tools::Role;
use crate::authoring::named;
use crate::command::title_from;

// Why a prompt failed whose planner planned nothing and said nothing.
const NO_PLAN: &str = "the planner ended its turn without a plan";

// Why a prompt failed whose coordinator sent it nowhere and said nothing.
const NO_ROUTE: &str = "the coordinator ended its turn without a reply, a fix or the planner";

impl Drive<'_> {
    // The user answered a question waiting: that of `to`, or the one shown.
    // The prompt keeps it for any planner that plans again.
    pub(super) fn answer(&mut self, to: Option<String>, text: &str) {
        let Some(asking) = self.prompt.asking() else {
            return;
        };
        let target = to.unwrap_or(asking);
        let who = if target == self.prompt.id() {
            Who::Coordinator
        } else if self.prompt.planner_id() == Some(target.as_str()) {
            Who::Planner
        } else {
            Who::Worker(target)
        };
        let asked = self
            .prompt
            .run_of(&who)
            .filter(|run| run.state() == State::Asking)
            .and_then(|run| run.view().asked.clone());
        let Some(asked) = asked else {
            return;
        };
        if self.say(&who, "the answer", |adapter| adapter.message(text)) {
            if let Some(run) = self.prompt.run_of(&who) {
                run.answered();
            }
            self.prompt.heard(&who, asked.question, text.to_string());
            // One with no plan yet has changed nothing, and is not kept.
            if !self.prompt.first_plan() {
                self.keep_so_far();
            }
            // An issue a worker raised held back the tasks that were ready.
            if asked.issue && matches!(who, Who::Worker(_)) {
                self.go_on();
            }
        }
    }

    // What follows the end of one of the coordinator's turns.
    pub(super) fn coordinator_turn(&mut self, turn: TurnEnd) {
        match turn {
            TurnEnd::Pending | TurnEnd::AwaitAnswer => {}
            TurnEnd::Over => {
                let why = self
                    .prompt
                    .coordinator
                    .view()
                    .error
                    .clone()
                    .unwrap_or_else(|| "the coordinator ended".to_string());
                self.prompt.fail(why);
                self.close_leads();
            }
            TurnEnd::Check => {
                if let Some(route) = self.prompt.take_route() {
                    self.send_on(route);
                } else {
                    // What it said instead is why, as far as it knows.
                    let said = self.prompt.coordinator.view().said.as_deref();
                    let why = said.map(str::trim).filter(|said| !said.is_empty());
                    let why = why.unwrap_or(NO_ROUTE).to_string();
                    self.prompt.fail(why);
                    self.close_leads();
                }
            }
        }
    }

    // End the prompt with the coordinator's reply, run its small fix, or
    // start the planner.
    fn send_on(&mut self, route: Route) {
        self.prompt.coordinator.idle();
        self.close_leads();
        match route {
            Route::Reply(text) => self.prompt.answered(text),
            Route::Fix(task) => {
                self.prompt.take_fix(task);
                self.fill();
            }
            Route::Planner(note) => {
                let message =
                    brief::planned(self.prompt.text(), self.prompt.direction(), note.as_deref());
                self.start_planner(&message);
            }
        }
    }

    // What follows the end of one of the planner's turns.
    pub(super) fn planner_turn(&mut self, turn: TurnEnd) {
        match turn {
            TurnEnd::Pending | TurnEnd::AwaitAnswer => {}
            TurnEnd::Over => {
                let why = self
                    .prompt
                    .planner()
                    .and_then(|run| run.view().error.clone())
                    .unwrap_or_else(|| "the planner ended".to_string());
                self.prompt.fail(why);
                self.close_leads();
            }
            TurnEnd::Check => {
                if let Some(plan) = self.prompt.take_plan() {
                    self.follow(plan);
                } else {
                    // What it said instead is why, as far as it knows.
                    let said = self
                        .prompt
                        .planner()
                        .and_then(|run| run.view().said.clone());
                    let why = said
                        .as_deref()
                        .map(str::trim)
                        .filter(|said| !said.is_empty());
                    let why = why.unwrap_or(NO_PLAN).to_string();
                    self.prompt.fail(why);
                    self.close_leads();
                }
            }
        }
    }

    // Run the tasks of `plan`, or end the prompt with its answer.
    fn follow(&mut self, plan: Plan) {
        let first = self.prompt.planner_first();
        if let Some(planner) = self.prompt.planner() {
            planner.idle();
        }
        if plan.tasks.is_empty() {
            let answer = plan.answer.unwrap_or_default();
            if first {
                self.prompt.answered(answer);
            } else {
                self.prompt.fail(answer);
            }
            self.close_leads();
            return;
        }
        if let Err(why) = self.start_app(plan.title()) {
            self.prompt.fail(why);
            self.close_leads();
            return;
        }
        self.prompt.directed(plan.direction, plan.polish);
        self.prompt.take_tasks(plan.tasks);
        // Its work is done until a task fails, when a new one, capped by what
        // the workers left, plans again.
        self.close_leads();
        self.fill();
    }

    // Start the new application the prompt asks for, if it does and has none
    // yet, called `title` or by the request's own words. The prompt is kept,
    // and each file noted, before that file is made, so a server that stops
    // from there on takes it away again.
    fn start_app(&mut self, title: Option<&str>) -> Result<(), String> {
        if self.prompt.is_over() {
            return Ok(());
        }
        let Some(make) = self.context.make.take() else {
            return Ok(());
        };
        let title = title.map_or_else(|| title_from(self.prompt.text()), str::to_string);
        let id = self.prompt.id().to_string();
        let started = make(&title, &mut |new| {
            self.context.journal.alive(&id);
            let view = RunView {
                app: Some(new.file.clone()),
                new_app: Some(new.text.clone()),
                ..self.prompt.view()
            };
            if let Err(e) = self.keep(&view) {
                tracing::warn!("the prompt could not be kept: {e}");
            }
            self.context
                .journal
                .starting(&id, new)
                .map_err(|e| format!("the new application could not be noted: {e}"))
        })?;
        self.prompt
            .named(started.file.clone(), started.text.clone());
        self.context.scope.add_app(&started.file);
        self.context.app = Some(started.file.clone());
        self.context.started = Some(started);
        self.alive = Instant::now();
        self.show();
        Ok(())
    }

    // Start every task that is ready, while a worker is free and no issue is
    // open, or end the prompt when none is left.
    fn fill(&mut self) {
        // Found once, as starting a task never moves it.
        let mut app = None;
        loop {
            if self.prompt.is_over() {
                self.close_leads();
                return;
            }
            if self.replan || self.prompt.issue_open() || self.workers.len() >= self.context.workers
            {
                return;
            }
            if self.prompt.later().next().is_none() {
                if self.workers.is_empty() {
                    // The polish is extra, so it is left out sooner than it
                    // ends the prompt for its tokens.
                    let at = self.context.scope.layout();
                    if !self.short_of_tokens()
                        && self.prompt.add_polish(|name| area::exists(at, name))
                    {
                        continue;
                    }
                    self.prompt.finished();
                    self.close_leads();
                }
                return;
            }
            if self.short_of_tokens() {
                if self.workers.is_empty() {
                    self.prompt.fail(BUDGET.to_string());
                    self.close_leads();
                }
                return;
            }
            // A task that makes an area, or that names the application's
            // file, waits while another task holds that file.
            let app = app.get_or_insert_with(|| self.app_name()).as_deref();
            let held = app.filter(|app| self.prompt.claims().any(|claim| claim.covers(app)));
            let Some((id, task)) = self.prompt.next_task(|task| {
                held.is_none_or(|app| {
                    task.new_areas.is_empty()
                        && !task
                            .files
                            .iter()
                            .any(|file| file.trim_start_matches("./") == app)
                })
            }) else {
                // Each waits for a task still running, or for one that will
                // never be done, which only a failure leaves and a replan
                // takes up.
                if self.workers.is_empty() {
                    self.prompt
                        .fail("the tasks left wait for tasks that did not finish".to_string());
                    self.close_leads();
                }
                return;
            };
            // A task whose worker never started ends here, as a failed one
            // does: what was made for it is put back, and a new plan is asked
            // for.
            if let Err(why) = self.start_worker(&id, &task) {
                if let Some(run) = self.prompt.worker(&id) {
                    run.exited(why);
                }
                if self.worker(&id).is_none_or(|w| w.live.is_none()) {
                    self.task_over(&id);
                }
                return;
            }
        }
    }

    // The application's file as the project names it, none while the project
    // has several and the prompt is about none. Finding it may walk the whole
    // project.
    pub(super) fn app_name(&self) -> Option<String> {
        let folder = self.context.root();
        let app = area::app_file(folder, self.context.app.as_deref()).ok()?;
        Some(named(folder, &app))
    }

    // Whether a running task other than `id` holds the application's file,
    // which its agent may be writing.
    pub(super) fn app_held_beside(&self, id: &str) -> bool {
        self.prompt.claims_but(id).next().is_some()
            && self
                .app_name()
                .is_some_and(|app| self.prompt.claims_but(id).any(|claim| claim.covers(&app)))
    }

    // Note the project, grant the task its claim, and start its worker.
    fn start_worker(&mut self, id: &str, task: &Task) -> Result<(), String> {
        let at = self.context.scope.layout().clone();
        // Noted afresh for each task: the one started just before has made its
        // areas, and its agent may be writing.
        let (files, folders) = self
            .context
            .journal
            .noted(&self.context.scope)
            .map_err(|e| format!("the project could not be noted: {e}"))?;
        self.noted += 1;
        // Kept before anything is written for the task, so a server that
        // stops from here on can still put it back.
        let mut open = Open {
            task: id.to_string(),
            title: task.title.clone(),
            since: self.noted,
            before: files.clone(),
            folders: folders.clone(),
            claim: Claim::default(),
            wrote: Vec::new(),
            // Only a name nothing is under, as for a later claim.
            made: task
                .new_areas
                .iter()
                .filter(|name| area::is_free(&at, name))
                .cloned()
                .collect(),
        };
        self.context.journal.alive(self.prompt.id());
        self.alive = Instant::now();
        self.context
            .journal
            .open(&open)
            .map_err(|e| format!("the project could not be noted: {e}"))?;
        // The prompt is kept before the first write for its first task too,
        // so a server that stops from here on finds it.
        self.keep_so_far();
        self.workers.push(Worker {
            id: id.to_string(),
            since: self.noted,
            live: None,
            before: Before {
                files,
                folders,
                known: check(&at).known(),
            },
            strayed: BTreeSet::new(),
            waiting: false,
        });
        self.note_strayed();
        let granted = self.grant(id, &task.ask());
        let Granted { claim, wrote, .. } =
            granted.map_err(|why| format!("its claim was refused: {why}"))?;
        open.claim = claim.clone();
        open.wrote.clone_from(&wrote);
        if let Err(e) = self.context.journal.open(&open) {
            tracing::warn!("what the task holds could not be kept: {e}");
        }
        if let Some(run) = self.prompt.worker(id) {
            run.claimed(claim.clone(), wrote, &task.new_areas);
        }
        // Kept with the task begun, so a server that stops shows it so.
        self.keep_so_far();
        let message = brief::task(&brief::Work {
            request: self.prompt.text(),
            heard: self.prompt.answers(),
            direction: self.prompt.direction(),
            redirected: self.prompt.redirected(),
            task,
            claim: &claim,
            earlier: &self.prompt.earlier_for(id),
            beside: &self.prompt.beside(id, &at),
            pages: &(self.context.pages)(&task.docs),
            fix: self.prompt.is_fix(id),
        });
        let system = (self.context.worker_system)(self.context.app.as_deref());
        let role = if self.prompt.is_fix(id) {
            Role::Fixer
        } else {
            Role::Worker
        };
        let live = self.launch(role, Some(id.to_string()), system, &message)?;
        if let Some(worker) = self.worker(id) {
            worker.live = Some(live);
        }
        if let Some(run) = self.prompt.worker(id) {
            run.sent();
        }
        Ok(())
    }

    // After a task: start what is ready, or, once a task has failed and the
    // running ones have ended, plan again.
    pub(super) fn go_on(&mut self) {
        if !self.replan {
            self.fill();
            return;
        }
        if !self.workers.is_empty() {
            return;
        }
        self.replan = false;
        if !self.prompt.may_replan() {
            let why = self.prompt.failures().last().map_or_else(String::new, |f| {
                format!("the task '{}' failed: {}", f.title, f.why)
            });
            self.prompt.fail(why);
            self.close_leads();
            return;
        }
        let pending: Vec<Task> = self.prompt.later().cloned().collect();
        let message = brief::failed(&brief::Replan {
            request: self.prompt.text(),
            direction: self.prompt.direction(),
            polish: self.prompt.polish_wanted(),
            heard: self.prompt.answers(),
            earlier: &self.prompt.earlier(),
            failures: self.prompt.failures(),
            pending: &pending,
            at: self.context.scope.layout(),
        });
        self.start_planner(&message);
    }
}
