//! End to end: a `cn serve` killed partway through a prompt. For each scenario
//! a real server runs a prompt with a stand-in agent, is killed while tasks of
//! it run, and is started again. What the prompt's interrupted tasks did must
//! then be put back, or left whole when that is not safe, the project must
//! load, and the prompt's Undo must do what the page offers.
//!
//! The scenarios wait on what the servers and the agents did, never for a time
//! that should be enough. Each takes a few seconds, most of it the time a
//! server that starts leaves a prompt that may still be running alone, so they
//! run at once, each in a folder and a home directory of its own.
//!
//!   scenario   what a scenario is made of
//!   scenarios  the scenarios
//!   stage      the folder a scenario plays in
//!   server     the server, started, called and killed
//!   agent      the stand-in agent, which is this binary run by the server

mod agent;
mod scenario;
mod scenarios;
mod server;
#[path = "../server_support/mod.rs"]
mod server_support;
mod stage;

use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use concinnity_testing::TempTree;
use concinnity_testing::suite::{self, Report, Suite};
use serde_json::{Value, json};

use scenario::{End, Event, Files, Scenario, Undo};
use server::{Server, cn};
use stage::{Look, Stage, Tree, until};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if agent::play(&args) {
        return ExitCode::SUCCESS;
    }
    suite::harness(run)
}

fn run() -> Report {
    let mut cases = Suite::new();
    for scenario in scenarios::all() {
        cases.read(scenario.name, move |()| play(&scenario));
    }
    cases.run(&())
}

fn play(scenario: &Scenario) -> Result<(), String> {
    let folder = TempTree::new();
    let this = std::env::current_exe().map_err(|e| format!("the agent's program: {e}"))?;
    let stage = Stage::set(folder.path(), scenario, &this);
    interrupt(scenario, &stage)
        .and_then(|run| recover(scenario, &stage, &run))
        .map_err(|why| format!("{why}\nthe servers' log:\n{}", stage.logged()))
}

// Run the prompt until the server can be killed under it, and kill it. Returns
// the prompt's id.
fn interrupt(scenario: &Scenario, stage: &Stage) -> Result<String, String> {
    let server = Server::start(stage)?;
    let sent = server.call("agent/prompt", json!({ "text": "build it" }))?;
    let run = sent["run"].as_str().ok_or("the prompt has no id")?;
    until("running the prompt", || {
        let (prompt, live) = server.prompt(run)?;
        for task in tasks(&prompt) {
            // Its files are listed once the server has kept what it changed.
            let kept = task["files"]
                .as_array()
                .is_some_and(|files| !files.is_empty());
            if task["state"] == "done" && kept {
                stage.mark(Event::Over(title_in(scenario, task)?));
            }
            if task["state"] == "failed" {
                return Err(format!("a task failed: {task:#}"));
            }
        }
        if !live {
            return Err(format!("it ended: {prompt:#}"));
        }
        if let Some(edit) = &scenario.edit
            && stage.has(edit.once)
            && !stage.has(Event::Edited)
        {
            stage.edit(edit);
        }
        // The mark an edit waits for may come after the look for it above.
        let edited = scenario.edit.is_none() || stage.has(Event::Edited);
        let played = scenario.tasks.iter().all(|task| {
            stage.has(if task.interrupted() {
                Event::Holding(task.title)
            } else {
                Event::Over(task.title)
            })
        });
        Ok(if edited && played {
            Look::Is(())
        } else {
            Look::NotYet(format!("{prompt:#}"))
        })
    })?;
    // The server notes each second that it runs. One killed before it could,
    // on a slow host, would make the agents' last writes look like a later
    // change of the user's.
    let written = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_nanos();
    until("the server's note that it runs", || {
        Ok(match stage.last_alive(run) {
            Some(at) if at >= written => Look::Is(()),
            at => Look::NotYet(format!("the last is of {at:?}, before {written}")),
        })
    })?;
    server.kill();
    Ok(run.to_string())
}

// Start a server again, and check what it makes of the prompt `run`.
fn recover(scenario: &Scenario, stage: &Stage, run: &str) -> Result<(), String> {
    let server = Server::start(stage)?;
    let prompt = until("recovering the prompt", || {
        let (prompt, _) = server.prompt(run)?;
        Ok(if settled(scenario, &prompt) {
            Look::Is(prompt)
        } else {
            Look::NotYet(format!("{prompt:#}"))
        })
    })?;
    ended(scenario, &prompt)?;
    let recovered = tree_of(&scenario.recovered);
    same("the recovered project", &stage.tree(), &recovered)?;
    loads(stage)?;

    offers(scenario.undo, &prompt)?;
    let undone = server.call("agent/undo", json!({ "run": run }));
    let left = match (scenario.undo, undone) {
        (Undo::Restores, Ok(_)) => tree_of(&scenario::start()),
        (Undo::Nothing, Err(why)) if why.contains("can no longer be undone") => recovered,
        // Every file it names is after the colon.
        (Undo::Refused(file), Err(why)) if why.ends_with(&format!("not undone: {file}")) => {
            recovered
        }
        (_, answer) => return Err(format!("the Undo answered {answer:?}")),
    };
    same("the project after the Undo", &stage.tree(), &left)?;
    loads(stage)
}

fn tasks(prompt: &Value) -> impl Iterator<Item = &Value> {
    prompt["tasks"].as_array().into_iter().flatten()
}

// The scenario's own title for the prompt's `task`.
fn title_in(scenario: &Scenario, task: &Value) -> Result<&'static str, String> {
    scenario
        .tasks
        .iter()
        .find(|planned| task["title"] == planned.title)
        .map(|planned| planned.title)
        .ok_or_else(|| format!("a task no one planned: {task:#}"))
}

// Whether each interrupted task says what became of its changes, which it does
// once they are dealt with.
fn settled(scenario: &Scenario, prompt: &Value) -> bool {
    let interrupted = scenario.tasks.iter().filter(|task| task.interrupted());
    let told = tasks(prompt).filter(|task| {
        task["error"]
            .as_str()
            .is_some_and(|error| error.contains("; its changes "))
    });
    told.count() == interrupted.count()
}

// Each task ended as the scenario says.
fn ended(scenario: &Scenario, prompt: &Value) -> Result<(), String> {
    for planned in &scenario.tasks {
        let shown = tasks(prompt).find(|task| task["title"] == planned.title);
        let error = shown.and_then(|task| task["error"].as_str());
        let as_planned = match planned.end {
            End::Done => shown.is_some_and(|task| task["state"] == "done"),
            End::PutBack => error.is_some_and(|e| e.ends_with("; its changes were put back")),
            End::Stays(why) => {
                error.is_some_and(|e| e.ends_with(&format!("; its changes stay, as {why}")))
            }
        };
        if !as_planned {
            return Err(format!("{} ended otherwise: {prompt:#}", planned.title));
        }
    }
    Ok(())
}

// The page is told of an Undo only what the Undo then does.
fn offers(undo: Undo, prompt: &Value) -> Result<(), String> {
    let changed = match undo {
        Undo::Nothing | Undo::Restores => Value::Null,
        Undo::Refused(file) => json!([file]),
    };
    let undoable = !matches!(undo, Undo::Nothing);
    if prompt["undoable"] == undoable && prompt["changed_since"] == changed {
        Ok(())
    } else {
        Err(format!(
            "the page is told otherwise of the Undo: {prompt:#}"
        ))
    }
}

fn tree_of(files: &Files) -> Tree {
    files.iter().cloned().collect()
}

fn same(what: &str, is: &Tree, should_be: &Tree) -> Result<(), String> {
    if is == should_be {
        Ok(())
    } else {
        Err(format!("{what} is {is:#?}\nand should be {should_be:#?}"))
    }
}

// The project loads: every file in it validates, with all it includes there.
fn loads(stage: &Stage) -> Result<(), String> {
    let checked = cn(stage)
        .arg("check")
        .output()
        .map_err(|e| format!("cn check did not start: {e}"))?;
    if checked.status.success() {
        Ok(())
    } else {
        let why = String::from_utf8_lossy(&checked.stderr);
        Err(format!("the project does not load: {why}"))
    }
}
