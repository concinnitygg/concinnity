//! One run on a thread of its own: note the project, start the agent with the
//! prompt, fold in what it does and what the user and server say, check its
//! work, and once it has ended, note what it changed.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

use super::adapter::{Adapter, Brief};
use super::history::History;
use super::journal::{Journal, Recorded};
use super::process::{Agent, Output};
use super::run::{AfterCheck, Run, RunView, TurnEnd};
use super::tools::{Told, check};
use crate::api::feed::now;

// How often a run looks at the clock while nothing happens.
const TICK: Duration = Duration::from_millis(250);

// How long an agent whose input closed has to end before it is killed.
const GRACE: Duration = Duration::from_secs(5);

/// What a run is told.
pub(super) enum RunEvent {
    /// What its agent wrote.
    Output(Output),
    /// What its agent said through the server's tools.
    Told(Told),
    /// The user's answer to its question.
    Answer(String),
    /// The user stopped it.
    Stop,
}

/// What one run needs beside its events.
pub(super) struct Context {
    pub(super) program: PathBuf,
    pub(super) adapter: Box<dyn Adapter>,
    pub(super) brief: Brief,
    pub(super) prompt: String,
    pub(super) journal: Journal,
    pub(super) history: History,
    /// The folder of files the agent is started with, gone when the run ends.
    pub(super) files: PathBuf,
}

/// Drive `run` to its end, telling `publish` each change. `events` is the
/// run's, and `sender` its other end, which the agent's output is sent on.
pub(super) fn drive(
    mut run: Run,
    mut context: Context,
    events: &Receiver<RunEvent>,
    sender: &Sender<RunEvent>,
    publish: &dyn Fn(&RunView),
) -> RunView {
    publish(run.view());
    let folder = context.brief.folder.clone();
    let before = match context.journal.snapshot(&folder, &context.brief.scope) {
        Ok(before) => before,
        Err(e) => {
            run.exited(format!("the project could not be noted: {e}"));
            return end(run, &context, None, publish);
        }
    };
    let files = RunFiles::at(&context.files);
    let args = match context.adapter.args(&context.brief, &files.0) {
        Ok(args) => args,
        Err(e) => {
            run.exited(format!("the agent's files could not be written: {e}"));
            return end(run, &context, Some(&before), publish);
        }
    };
    let agent = match Agent::launch(
        &context.program,
        &args,
        &folder,
        sender.clone(),
        RunEvent::Output,
    ) {
        Ok(agent) => agent,
        Err(e) => {
            run.exited(format!("the agent did not start: {e}"));
            return end(run, &context, Some(&before), publish);
        }
    };
    let mut driver = Driver {
        agent,
        closing: None,
    };
    match driver.agent.send(&context.adapter.message(&context.prompt)) {
        Ok(()) => run.sent_prompt(),
        Err(e) => {
            run.exited(format!("the agent did not take the prompt: {e}"));
            driver.close();
        }
    }
    publish(run.view());
    loop {
        let rev = run.view().rev;
        match events.recv_timeout(TICK) {
            Ok(RunEvent::Output(Output::Line(line))) => {
                for activity in context.adapter.read(&line) {
                    if let Some(turn) = run.fold(activity) {
                        driver.turn_ended(turn, &mut run, &context, publish);
                    }
                }
            }
            Ok(RunEvent::Output(Output::Exited { exit, stderr })) => {
                let last = stderr
                    .last()
                    .map_or_else(String::new, |line| format!(": {line}"));
                run.exited(format!("the agent {}{last}", exit.reason()));
                break;
            }
            Ok(RunEvent::Told(Told::Asked(question))) => run.ask(question),
            Ok(RunEvent::Told(Told::Done { summary, decisions })) => run.done(summary, decisions),
            Ok(RunEvent::Answer(text)) => {
                if run.state() == super::run::State::Asking {
                    match driver.agent.send(&context.adapter.message(&text)) {
                        Ok(()) => {
                            run.answered();
                        }
                        Err(e) => run.exited(format!("the agent did not take the answer: {e}")),
                    }
                }
            }
            // Closing its input would let the agent finish its turn, edits
            // and all, so a stop ends it at once.
            Ok(RunEvent::Stop) => {
                run.stopped();
                driver.agent.kill();
            }
            Err(RecvTimeoutError::Timeout) => driver.expire(),
            Err(RecvTimeoutError::Disconnected) => break,
        }
        if run.view().rev != rev {
            publish(run.view());
        }
    }
    end(run, &context, Some(&before), publish)
}

// The folder of files a run's agent is started with, such as its token: made
// empty for the run, and taken away when it ends, however it ends.
struct RunFiles(PathBuf);

impl RunFiles {
    fn at(dir: &Path) -> Self {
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

// The run's agent, and when it must have ended once its input closed.
struct Driver {
    agent: Agent,
    closing: Option<Instant>,
}

impl Driver {
    // What follows a turn that ended.
    fn turn_ended(
        &mut self,
        turn: TurnEnd,
        run: &mut Run,
        context: &Context,
        publish: &dyn Fn(&RunView),
    ) {
        match turn {
            TurnEnd::Pending | TurnEnd::AwaitAnswer => {}
            TurnEnd::Over => self.close(),
            TurnEnd::Check => {
                publish(run.view());
                let checked = check(&context.brief.folder)
                    .map(|_| ())
                    .map_err(|problems| problems.join("\n"));
                match run.checked(checked) {
                    AfterCheck::Retry(message) => {
                        if let Err(e) = self.agent.send(&context.adapter.message(&message)) {
                            run.exited(format!("the agent did not take the check: {e}"));
                            self.close();
                        }
                    }
                    AfterCheck::Over => self.close(),
                }
            }
        }
    }

    // Close the agent's input, and give it a moment to end.
    fn close(&mut self) {
        self.agent.close_input();
        self.closing.get_or_insert_with(|| Instant::now() + GRACE);
    }

    // Kill an agent that has not ended in its moment.
    fn expire(&self) {
        if self
            .closing
            .is_some_and(|deadline| Instant::now() >= deadline)
        {
            self.agent.kill();
        }
    }
}

// The run is over: note what it changed since `before`, keep it, and tell
// `publish`.
fn end(
    mut run: Run,
    context: &Context,
    before: Option<&super::journal::Snapshot>,
    publish: &dyn Fn(&RunView),
) -> RunView {
    let folder = &context.brief.folder;
    let id = run.view().id.clone();
    // Only what the agent set out to write is its doing: a file the user
    // saved meanwhile is reported, neither blamed on it nor undone.
    let recorded = before.map(|before| {
        let scope = &context.brief.scope;
        context.journal.snapshot(folder, scope).and_then(|after| {
            context
                .journal
                .record(&id, before, &after, |path| run.wrote(path), scope)
        })
    });
    let changed = match recorded {
        Some(Ok(changed)) => changed,
        Some(Err(e)) => {
            run.exited(format!("what the run changed could not be noted: {e}"));
            Recorded::default()
        }
        None => Recorded::default(),
    };
    let outside = context
        .brief
        .scope
        .outside(changed.agent.iter().map(|file| file.path.as_str()));
    run.finish(changed, &outside, now());
    if let Err(e) = context.history.save(run.view(), folder) {
        tracing::warn!("the run could not be kept: {e}");
    }
    publish(run.view());
    run.view().clone()
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;

    #[test]
    fn a_runs_files_go_when_it_ends_and_a_left_one_goes_before_it_starts() {
        let store = TempTree::new();
        store.write("run/mcp.json", "stale");
        let dir = store.join("run");
        let files = RunFiles::at(&dir);
        assert!(!dir.exists());
        store.write("run/mcp.json", "{}");
        drop(files);
        assert!(!dir.exists());
    }
}
