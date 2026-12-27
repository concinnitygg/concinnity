//! The prompt's agents: each one's program, its token and its files, from
//! its start to its end, and the tokens they use.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::PoisonError;
use std::time::{Duration, Instant};

use super::{Drive, RunEvent};
use crate::api::agent::process::Agent;
use crate::api::agent::prompt::Who;
use crate::api::agent::provider::{Activity, Adapter, Brief, Read, others_keys};
use crate::api::agent::tools::Role;
use crate::api::router::token::Token;

// How long an agent whose input closed has to end before it is killed.
const GRACE: Duration = Duration::from_secs(5);

// The fewest tokens left that a new agent is started with.
const LEAST_TOKENS: u64 = 10_000;

// Why a prompt that used its tokens ended.
pub(super) const BUDGET: &str = "the prompt reached its token limit";

/// Who presents a token: the role, the agent's number among the prompt's
/// agents, and a worker's task.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::api) struct Pass {
    pub(in crate::api) role: Role,
    pub(in crate::api::agent) agent: u32,
    pub(in crate::api::agent) task: Option<String>,
}

/// The token each live agent of the prompt presents for its tools: one made
/// for each agent as it starts, and gone once it ends.
#[derive(Default)]
pub(in crate::api) struct Passes(Vec<(Token, Pass)>);

impl Passes {
    /// Whose `token` is, while that agent runs.
    pub(in crate::api) fn admits(&self, token: &str) -> Option<Pass> {
        self.0
            .iter()
            .find(|(held, _)| held.matches(token))
            .map(|(_, pass)| pass.clone())
    }

    fn give(&mut self, token: Token, pass: Pass) {
        self.0.push((token, pass));
    }

    fn retire(&mut self, agent: u32) {
        self.0.retain(|(_, pass)| pass.agent != agent);
    }

    /// How many agents hold a token now.
    #[cfg(all(test, unix))]
    pub(super) fn len(&self) -> usize {
        self.0.len()
    }
}

// An agent of the prompt that is running: its program, its protocol, and
// when it must have ended once its input closed.
pub(super) struct Live {
    // Its number among the agents the prompt started.
    pub(super) number: u32,
    agent: Agent,
    adapter: Box<dyn Adapter>,
    closing: Option<Instant>,
    _files: RunFiles,
}

impl Live {
    // Close its input, and give it a moment to end.
    fn close(&mut self) {
        self.agent.close_input();
        self.closing.get_or_insert_with(|| Instant::now() + GRACE);
    }

    // Kill it if it has not ended in its moment.
    fn expire(&self) {
        if self
            .closing
            .is_some_and(|deadline| Instant::now() >= deadline)
        {
            self.agent.kill();
        }
    }

    // Tell it `lines`, in order.
    fn send(&self, lines: &[String]) -> std::io::Result<()> {
        lines.iter().try_for_each(|line| self.agent.send(line))
    }
}

// The folder of files an agent is started with, such as its token: made
// empty for it, and taken away when it ends, however it ends.
pub(super) struct RunFiles(PathBuf);

impl RunFiles {
    pub(super) fn at(dir: &Path) -> Self {
        drop(fs::remove_dir_all(dir));
        Self(dir.to_path_buf())
    }
}

impl Drop for RunFiles {
    fn drop(&mut self) {
        if let Err(e) = fs::remove_dir_all(&self.0)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            tracing::warn!("the run's files could not be removed: {e}");
        }
    }
}

impl Drive<'_> {
    // Agent `number` has ended or is ending: its token reaches nothing now, and
    // it writes nothing more.
    fn retire(&self, number: u32) {
        self.context.writes.dismiss(number);
        self.context
            .passes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retire(number);
    }

    // One line the agent `who` wrote.
    pub(super) fn read(&mut self, who: &Who, line: &str) {
        let Some(live) = self.live(who) else {
            return;
        };
        let Read {
            activities,
            replies,
        } = live.adapter.read(line);
        if !replies.is_empty() && !self.say(who, "a reply", |_| replies) {
            return;
        }
        for activity in activities {
            let spend = matches!(activity, Activity::Spend { .. });
            let turn = self.prompt.run_of(who).and_then(|run| run.fold(activity));
            if let Some(turn) = turn {
                match who {
                    Who::Coordinator => self.coordinator_turn(turn),
                    Who::Planner => self.planner_turn(turn),
                    Who::Worker(id) => self.worker_turn(id, turn),
                }
            }
            if spend {
                self.budget();
            }
        }
    }

    // Tell agent `who` the lines its adapter makes, which are `what`: whether
    // it took them. One that did not is closed, and its run goes no further.
    pub(super) fn say(
        &mut self,
        who: &Who,
        what: &str,
        lines: impl FnOnce(&mut dyn Adapter) -> Vec<String>,
    ) -> bool {
        let Some(live) = self.live(who) else {
            return false;
        };
        let lines = lines(live.adapter.as_mut());
        let Err(e) = live.send(&lines) else {
            return true;
        };
        live.close();
        let number = live.number;
        self.retire(number);
        self.lost(who, &format!("the agent did not take {what}: {e}"));
        false
    }

    // Close the coordinator's input and the planner's, once neither has
    // anything more to do.
    pub(super) fn close_leads(&mut self) {
        self.close(&Who::Coordinator);
        self.close(&Who::Planner);
    }

    // Close agent `who`'s input, and let its token reach nothing more.
    pub(super) fn close(&mut self, who: &Who) {
        if let Some(live) = self.live(who) {
            live.close();
            let number = live.number;
            self.retire(number);
        }
    }

    // Agent `who` could not be told something, for `why`.
    fn lost(&mut self, who: &Who, why: &str) {
        if let Some(run) = self.prompt.run_of(who) {
            run.exited(why.to_string());
        }
        match who {
            Who::Coordinator => self.prompt.fail(format!("the coordinator stopped: {why}")),
            Who::Planner => self.prompt.fail(format!("the planner stopped: {why}")),
            Who::Worker(_) => {}
        }
    }

    // End the prompt for having used its tokens, or only the polish task
    // when that is all that runs: what the plan's tasks did is done.
    fn budget(&mut self) {
        let limit = self.context.token_limit;
        if self.prompt.is_over() || limit.is_none_or(|limit| self.prompt.spent() < limit) {
            return;
        }
        if let Some(run) = self.prompt.polishing() {
            run.failed(BUDGET.to_string());
            self.kill();
            return;
        }
        self.prompt.fail(BUDGET.to_string());
        self.kill();
    }

    // End every agent at once, after the line that ends a turn in progress
    // for a program that has one.
    pub(super) fn kill(&mut self) {
        let lives = self
            .coordinator
            .iter_mut()
            .chain(self.planner.iter_mut())
            .chain(self.workers.iter_mut().filter_map(|w| w.live.as_mut()));
        let mut ended = Vec::new();
        for live in lives {
            let lines = live.adapter.interrupt();
            drop(live.send(&lines));
            live.agent.kill();
            ended.push(live.number);
        }
        for number in ended {
            self.retire(number);
        }
    }

    pub(super) fn expire(&self) {
        for live in self.coordinator.iter().chain(&self.planner) {
            live.expire();
        }
        for live in self.workers.iter().filter_map(|w| w.live.as_ref()) {
            live.expire();
        }
    }

    // Whether the limit, if there is one, leaves too few tokens to start an
    // agent with.
    pub(super) fn short_of_tokens(&self) -> bool {
        self.context
            .token_limit
            .is_some_and(|limit| limit.saturating_sub(self.prompt.spent()) < LEAST_TOKENS)
    }

    // Start agent `role`, for task `task` when it is a worker, with `system`,
    // and send it `message`. It is refused when the limit leaves too few
    // tokens to start an agent with.
    pub(super) fn launch(
        &mut self,
        role: Role,
        task: Option<String>,
        system: String,
        message: &str,
    ) -> Result<Live, String> {
        if self.short_of_tokens() {
            return Err(BUDGET.to_string());
        }
        self.started += 1;
        let number = self.started;
        let token = Token::generate().map_err(|e| format!("the agent's token: {e}"))?;
        let brief = Brief {
            role,
            system,
            tools_url: self.context.tools_url.clone(),
            token: token.as_str().to_string(),
            choice: if role == Role::Coordinator {
                self.context.coordinator_choice.clone()
            } else {
                self.context.choice.clone()
            },
            folder: self.context.root().to_path_buf(),
            commands: self
                .context
                .commands
                .clone()
                .filter(|_| role.runs_commands()),
        };
        let context = &self.context;
        if let Some(task) = &task {
            context.writes.admit(number, task);
        }
        // A folder each, so one ending never takes the next one's files.
        let files = RunFiles::at(&context.files.join(format!("{}-{number}", role.name())));
        let mut adapter = (context.provider.adapter)(context.root());
        let launch = adapter.start(&brief, &files.0).map_err(|e| {
            self.retire(number);
            format!("the agent's files could not be written: {e}")
        })?;
        context
            .passes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .give(
                token,
                Pass {
                    role,
                    agent: number,
                    task,
                },
            );
        let agent = Agent::launch(
            &context.program,
            &launch,
            &others_keys(context.provider.id),
            // Only an agent that runs commands leaves any running.
            context
                .watcher
                .as_deref()
                .filter(|_| brief.commands.is_some()),
            context.root(),
            self.sender.clone(),
            move |output| RunEvent::Output(number, output),
        );
        let mut live = match agent {
            Ok(agent) => Live {
                number,
                agent,
                adapter,
                closing: None,
                _files: files,
            },
            Err(e) => {
                self.retire(number);
                return Err(format!("the agent did not start: {e}"));
            }
        };
        let mut lines = launch.lines;
        lines.extend(live.adapter.message(message));
        if let Err(e) = live.send(&lines) {
            live.close();
            self.retire(number);
            return Err(format!("the agent did not take its brief: {e}"));
        }
        Ok(live)
    }

    // Start the coordinator and send it `message`, the prompt.
    pub(super) fn start_coordinator(&mut self, message: &str) {
        let system = (self.context.coordinator_system)(self.context.app.as_deref());
        match self.launch(Role::Coordinator, None, system, message) {
            Ok(live) => {
                self.coordinator = Some(live);
                self.prompt.coordinator.sent();
            }
            Err(why) => {
                self.prompt.coordinator.exited(why.clone());
                self.prompt.fail(why);
            }
        }
    }

    // Start a planner and send it `message`: the prompt, or why a task failed.
    // An earlier one has ended, or is ending, and is killed.
    pub(super) fn start_planner(&mut self, message: &str) {
        let system = (self.context.planner_system)(self.context.app.as_deref());
        match self.launch(Role::Planner, None, system, message) {
            Ok(live) => {
                if let Some(old) = self.planner.replace(live) {
                    old.agent.kill();
                }
                self.prompt.planning();
            }
            Err(why) => {
                self.prompt.planning();
                if let Some(planner) = self.prompt.planner() {
                    planner.exited(why.clone());
                }
                self.prompt.fail(why);
            }
        }
    }

    // Agent `who`'s program ended, for `why`.
    pub(super) fn exited(&mut self, who: &Who, why: &str) {
        let live = match who {
            Who::Coordinator => self.coordinator.take(),
            Who::Planner => self.planner.take(),
            Who::Worker(id) => self.worker(id).and_then(|w| w.live.take()),
        };
        if let Some(live) = live {
            self.retire(live.number);
        }
        match who {
            // Ended once it sent the prompt on, it is not needed; ended
            // mid-turn, the prompt cannot go on.
            Who::Coordinator => {
                if !self.prompt.is_over() && !self.prompt.coordinator.state().is_over() {
                    let why = format!("the coordinator {why}");
                    self.prompt.coordinator.exited(why.clone());
                    self.prompt.fail(why);
                    self.kill();
                }
            }
            Who::Planner => {
                let planning = self
                    .prompt
                    .planner()
                    .is_some_and(|run| !run.state().is_over());
                if !self.prompt.is_over() && planning {
                    let why = format!("the planner {why}");
                    if let Some(run) = self.prompt.planner() {
                        run.exited(why.clone());
                    }
                    self.prompt.fail(why);
                    self.kill();
                }
            }
            Who::Worker(id) => {
                if let Some(run) = self.prompt.worker(id) {
                    run.exited(format!("the agent {why}"));
                }
                self.task_over(id);
            }
        }
    }
}
