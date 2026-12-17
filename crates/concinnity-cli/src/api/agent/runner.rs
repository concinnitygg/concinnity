//! One run on a thread of its own: note the project, start the agent with the
//! prompt, fold in what it does and what the user and server say, answer each
//! write it asks to make from its task's claim, grant its claims, check and
//! cook its work, and once it has ended, note what it changed.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

use serde_json::Value;

use super::adapter::{Activity, Adapter, Brief};
use super::check::{CookFailed, Problem, Verdict, check, verify};
use super::claim::{Ask, Claim, Granted, permitted};
use super::history::History;
use super::journal::{Journal, Recorded, Snapshot, folders};
use super::process::{Agent, Output};
use super::run::{AfterCheck, Run, RunView, TurnEnd};
use super::tools::Told;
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
    /// Its agent asks its task to hold more: the answer goes back on `reply`,
    /// all its task holds, or why nothing was granted.
    Claim {
        ask: Ask,
        reply: Sender<Result<Claim, String>>,
    },
    /// Its agent's own check asks whose each problem is: the answer goes back
    /// on `reply`.
    Routing { reply: Sender<Routing> },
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
    /// Cooks the project at a folder once its check is clean.
    pub(super) cook: Cook,
    /// Grants its task what it asks to hold.
    pub(super) grant: Grant,
    /// Set once the user stops the run, ahead of the stop itself, so a cook
    /// that holds the run up ends.
    pub(super) stopping: Arc<AtomicBool>,
}

/// Cooks the project at a folder until the flag is set: nothing, or why it
/// failed.
pub(super) type Cook = Box<dyn Fn(&Path, &AtomicBool) -> Result<(), CookFailed> + Send>;

/// Grants a run's task what it asks to hold, making any new areas: all it now
/// holds and the files written for it, or why nothing was granted.
pub(super) type Grant = Box<dyn Fn(&Ask) -> Result<Granted, String> + Send>;

/// What a run's problems are told apart by: the files it wrote, and the
/// problems there before it began.
pub(in crate::api) struct Routing {
    pub(super) wrote: BTreeSet<String>,
    pub(super) before: Vec<Problem>,
}

// The project before the run: its files and folders, and the problems its
// check found.
struct Before {
    files: Snapshot,
    folders: BTreeSet<String>,
    problems: Vec<Problem>,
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
    let noted = context
        .journal
        .snapshot(&folder, &context.brief.scope)
        .and_then(|files| Ok((files, folders(&folder)?)));
    let before = match noted {
        Ok((files, folders)) => Before {
            files,
            folders,
            problems: check(&folder).problems,
        },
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
                    if let Activity::Permit {
                        request,
                        tool,
                        input,
                    } = &activity
                    {
                        driver.permit(request, tool, input, &mut run, &context);
                    } else if let Some(turn) = run.fold(activity) {
                        driver.turn_ended(turn, &mut run, &context, &before, publish);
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
            // The claim is granted here, between the run's other events, so a
            // stop never leaves an area made that the run did not note.
            Ok(RunEvent::Claim { ask, reply }) => {
                let answer = if run.state().is_over() {
                    Err("the run has ended".to_string())
                } else {
                    (context.grant)(&ask).map(|Granted { claim, wrote }| {
                        run.claimed(claim.clone(), wrote);
                        claim
                    })
                };
                drop(reply.send(answer));
            }
            Ok(RunEvent::Routing { reply }) => drop(reply.send(Routing {
                wrote: run.wrote().clone(),
                before: before.problems.clone(),
            })),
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
                context.stopping.store(true, Ordering::Relaxed);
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
    // Answer the agent's `request` to run `tool` with `input`: a write the
    // task's claim holds is allowed, and is the run's from then on; anything
    // else is refused with why.
    fn permit(
        &mut self,
        request: &str,
        tool: &str,
        input: &Value,
        run: &mut Run,
        context: &Context,
    ) {
        let folder = &context.brief.folder;
        let answer = match permitted(tool, input, folder, run.claim(), &context.brief.scope) {
            Ok(path) => {
                run.fold(Activity::Wrote(path));
                context.adapter.permit(request, input, None)
            }
            Err(why) => {
                run.fold(Activity::Step(format!("Refused: {why}")));
                context.adapter.permit(request, input, Some(&why))
            }
        };
        if let Err(e) = self.agent.send(&answer) {
            run.exited(format!("the agent did not take an answer: {e}"));
            self.close();
        }
    }

    // What follows a turn that ended.
    fn turn_ended(
        &mut self,
        turn: TurnEnd,
        run: &mut Run,
        context: &Context,
        before: &Before,
        publish: &dyn Fn(&RunView),
    ) {
        match turn {
            TurnEnd::Pending | TurnEnd::AwaitAnswer => {}
            TurnEnd::Over => self.close(),
            TurnEnd::Check => {
                publish(run.view());
                let folder = &context.brief.folder;
                let cook = |root: &Path| (context.cook)(root, &context.stopping);
                let (verdict, routed) = verify(folder, run.wrote(), &before.problems, &cook);
                // The stop on its way ends the run; the agent is told nothing.
                if context.stopping.load(Ordering::Relaxed) {
                    return;
                }
                run.found_elsewhere(&routed.elsewhere());
                let after = match verdict {
                    Verdict::Fail(why) => {
                        run.failed(why);
                        AfterCheck::Over
                    }
                    Verdict::Fix(problems) => run.checked(Err(problems)),
                    Verdict::Clean if !routed.appeared.is_empty() => {
                        run.checked_elsewhere(&routed.appeared)
                    }
                    Verdict::Clean => run.checked(Ok(())),
                };
                match after {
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
    before: Option<&Before>,
    publish: &dyn Fn(&RunView),
) -> RunView {
    let folder = &context.brief.folder;
    let id = run.view().id.clone();
    // Only what the agent was let write is its doing: a file the user saved
    // meanwhile is reported, neither blamed on it nor undone.
    let recorded = before.map(|before| {
        let scope = &context.brief.scope;
        context.journal.snapshot(folder, scope).and_then(|after| {
            context.journal.record(
                &id,
                &before.files,
                &after,
                &before.folders,
                |path| run.wrote().contains(path),
                scope,
            )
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
    // A guard: every write the run counts was allowed, and so in scope.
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
    #[cfg(unix)]
    use std::sync::mpsc::channel;

    use concinnity_testing::TempTree;

    use super::*;
    #[cfg(unix)]
    use crate::api::agent::adapter::Claude;
    #[cfg(unix)]
    use crate::api::agent::claim::Claims;
    #[cfg(unix)]
    use crate::api::agent::run::{FileChange, State};
    #[cfg(unix)]
    use crate::api::agent::scope::Scope;

    // A stand-in for Claude Code: it takes the prompt, asks to write the area's
    // file and writes it once allowed, asks to write the hall and is refused,
    // then the user saves the hall while the turn ends.
    #[cfg(unix)]
    fn agent(project: &Path) -> String {
        let ask = |id: &str, file: &str| {
            let input = serde_json::json!({ "file_path": project.join(file), "content": "" });
            serde_json::json!({
                "type": "control_request",
                "request_id": id,
                "request": { "subtype": "can_use_tool", "tool_name": "Write", "input": input },
            })
            .to_string()
        };
        format!(
            r#"#!/bin/sh
read prompt
echo '{market}'
read answer
case "$answer" in *'"allow"'*) echo '["PointLight",{{"$id":"market.lamp"}}]' > areas/market/market.jsonl;; esac
echo '{hall}'
read answer
case "$answer" in *'"allow"'*) echo 'agent' > scenes/hall.jsonl;; esac
echo '["PointLight",{{"$id":"users"}}]' >> scenes/hall.jsonl
echo '{{"type":"result","subtype":"success","is_error":false,"total_cost_usd":0.01}}'
read closed
"#,
            market = ask("r1", "areas/market/market.jsonl"),
            hall = ask("r2", "scenes/hall.jsonl"),
        )
    }

    #[cfg(unix)]
    #[test]
    fn a_run_answers_each_write_from_its_claim_and_keeps_only_what_it_let_through() {
        use std::os::unix::fs::PermissionsExt;
        let project = TempTree::new();
        project.write("app.jsonl", "[\"AppConfig\",{\"name\":\"arena\"}]\n");
        project.write("scenes/hall.jsonl", "");
        let store = TempTree::new();
        let folder = project.path().canonicalize().unwrap();
        store.write("agent.sh", agent(&folder));
        let program = store.join("agent.sh");
        fs::set_permissions(&program, fs::Permissions::from_mode(0o755)).unwrap();
        let claims = Arc::new(Claims::default());
        let scope = Scope::of(&folder);
        let grant: Grant = {
            let (claims, folder, scope) = (Arc::clone(&claims), folder.clone(), scope.clone());
            Box::new(move |ask: &Ask| claims.grant(&folder, "1", ask, &scope))
        };
        let context = Context {
            program,
            adapter: Box::new(Claude::new(&folder)),
            brief: Brief {
                folder: folder.clone(),
                system: String::new(),
                tools_url: "http://127.0.0.1:1/agent".into(),
                token: "t".into(),
                budget_usd: 0.1,
                model: None,
                scope,
            },
            prompt: "add a market".into(),
            journal: Journal::at(store.join("journal")),
            history: History::at(store.join("history")),
            files: store.join("run"),
            cook: Box::new(|_, _| Ok(())),
            grant,
            stopping: Arc::default(),
        };
        let (sender, events) = channel();
        let (reply, answer) = channel();
        let ask: Ask =
            serde_json::from_value(serde_json::json!({ "new_areas": ["market"] })).unwrap();
        sender.send(RunEvent::Claim { ask, reply }).unwrap();
        let run = Run::new("1".into(), String::new(), "add a market".into(), 1);
        let view = drive(run, context, &events, &sender, &|_| {});
        assert!(answer.recv().unwrap().is_ok());
        assert_eq!(view.state, State::Done, "{:?}", view.error);
        let paths = |files: &[FileChange]| -> Vec<String> {
            files.iter().map(|file| file.path.clone()).collect()
        };
        assert_eq!(
            paths(&view.files),
            ["app.jsonl", "areas/market/market.jsonl"]
        );
        assert_eq!(paths(&view.others), ["scenes/hall.jsonl"]);
        assert!(
            view.steps
                .iter()
                .any(|step| step.starts_with("Refused: scenes/hall.jsonl"))
        );
        let hall = "[\"PointLight\",{\"$id\":\"users\"}]\n";
        assert_eq!(
            fs::read_to_string(project.join("scenes/hall.jsonl")).unwrap(),
            hall
        );
        Journal::at(store.join("journal"))
            .undo("1", &folder)
            .unwrap();
        assert_eq!(
            fs::read_to_string(project.join("scenes/hall.jsonl")).unwrap(),
            hall
        );
        assert!(!project.join("areas").exists());
    }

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
