//! End to end: a `cn serve` killed partway through a prompt, or once one with a
//! failed task has ended. For each scenario a real server runs a prompt with a
//! stand-in agent, is killed, and is started again. The next one must leave
//! every file of the project as it is, none half written, show the prompt as
//! cut short with the files it changed, and do by its Undo what the page
//! offers.
//!
//! The scenarios wait on what the servers and the agents did, never for a time
//! that should be enough. They run at once, each in a folder and a home
//! directory of its own.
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
use std::time::{Duration, Instant};

use concinnity_testing::TempTree;
use concinnity_testing::suite::{self, Report, Suite};
use serde_json::{Value, json};

use scenario::{Edit, End, Event, Files, Kill, Raced, Scenario, Sight, Step, Undo};
use server::{Server, cn};
use stage::{LIMIT, Look, PARTIAL, Stage, Tree, until};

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
        .and_then(|run| left(scenario, &stage, &run))
        .map_err(|why| format!("{why}\nthe servers' log:\n{}", stage.logged()))
}

// Run the prompt until the server is to be killed, and kill it. Returns the
// prompt's id.
fn interrupt(scenario: &Scenario, stage: &Stage) -> Result<String, String> {
    let server = Server::start(stage)?;
    let mut asked = json!({ "text": "build it" });
    if scenario.title.is_some() {
        asked["new"] = json!(true);
    }
    let sent = server.call("agent/prompt", asked)?;
    let run = sent["run"].as_str().ok_or("the prompt has no id")?;
    match scenario.kill {
        Kill::Played | Kill::Ended => plays(scenario, stage, &server, run)?,
        Kill::Seen(sight) => sees(scenario, stage, sight)?,
        Kill::After(sight, ms) => {
            sees(scenario, stage, sight)?;
            std::thread::sleep(Duration::from_millis(ms));
        }
        Kill::Stopped => stops(scenario, stage, &server, run)?,
    }
    server.kill();
    stage.mark(Event::Killed);
    edits(scenario, stage);
    Ok(run.to_string())
}

// Play the prompt `run`, stop it, and wait for it to end and for what its agent
// left running to end with it, while the server runs on.
fn stops(scenario: &Scenario, stage: &Stage, server: &Server, run: &str) -> Result<(), String> {
    plays(scenario, stage, server, run)?;
    server.call("agent/stop", json!({ "run": run }))?;
    until("the prompt to end once stopped", || {
        let (prompt, live) = server.prompt(run)?;
        Ok(if live {
            Look::NotYet(format!("{prompt:#}"))
        } else {
            Look::Is(())
        })
    })?;
    gone(stage, "the agent's command to end once the prompt stopped")
}

// Wait for the command an agent left running to end, which `waits` names.
fn gone(stage: &Stage, waits: &str) -> Result<(), String> {
    let pid = stage
        .spawned_pid()
        .ok_or("the agent never said its command's id")?;
    until(waits, || {
        Ok(if running(pid) {
            Look::NotYet(format!("process {pid} runs on, {}", parent(pid)))
        } else {
            Look::Is(())
        })
    })
}

// Wait for `sight`, looking too often to miss a moment of a write.
fn sees(scenario: &Scenario, stage: &Stage, sight: Sight) -> Result<(), String> {
    let deadline = Instant::now() + LIMIT;
    while !stage.sees(sight, &scenario.start) {
        if Instant::now() > deadline {
            return Err("what the server is killed at was never seen".to_string());
        }
        std::thread::sleep(Duration::from_micros(100));
    }
    Ok(())
}

// Make the user's edit once what it waits for has happened. Returns whether
// none is left to make.
fn edits(scenario: &Scenario, stage: &Stage) -> bool {
    let Some(edit) = &scenario.edit else {
        return true;
    };
    if stage.has(edit.once) && !stage.has(Event::Edited) {
        stage.edit(edit);
    }
    edit.once == Event::Killed || stage.has(Event::Edited)
}

// Wait until the prompt `run` has ended, or its tasks have done their part.
fn plays(scenario: &Scenario, stage: &Stage, server: &Server, run: &str) -> Result<(), String> {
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
        }
        for task in tasks(&prompt) {
            let steps = task["steps"].as_array().into_iter().flatten();
            let waits = |step: &Value| {
                let step = step.as_str();
                step.is_some_and(|step| {
                    step.starts_with("Waiting for") && step.ends_with("to cook")
                })
            };
            if steps.into_iter().any(waits) {
                stage.mark(Event::Waits(title_in(scenario, task)?));
            }
        }
        let edited = edits(scenario, stage);
        if matches!(scenario.kill, Kill::Ended) {
            return Ok(if live {
                Look::NotYet(format!("{prompt:#}"))
            } else {
                Look::Is(())
            });
        }
        if !live {
            return Err(format!("it ended: {prompt:#}"));
        }
        let played = scenario.all().all(|task| {
            stage.has(if task.end == End::Cut {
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
    })
}

// Start a server again, and check what it makes of the project and of the
// prompt `run`.
fn left(scenario: &Scenario, stage: &Stage, run: &str) -> Result<(), String> {
    // A command an agent left running must end once the server is killed.
    let spawns = scenario.all().any(|task| {
        task.steps
            .iter()
            .any(|step| matches!(step, Step::Spawns(_)))
    });
    if spawns {
        gone(stage, "the agent's command to end with the server")?;
    }
    let mut killed = stage.tree();
    // What was not in place yet goes, with a folder that held nothing else.
    killed.retain(|path, _| !path.ends_with(PARTIAL));
    let mut settled = killed.clone();
    if let Some(raced) = scenario.raced {
        unraced(scenario, raced, &mut settled)?;
    }
    if !scenario.left.iter().any(|left| tree_of(left) == settled) {
        return Err(format!("the server left {}", shown(&settled)));
    }
    let server = Server::start(stage)?;
    let (prompt, live) = server.prompt(run)?;
    if live {
        return Err(format!("the prompt runs again: {prompt:#}"));
    }
    // A folder that holds nothing may go with what was not in place in it.
    let files = |tree: &Tree| {
        let mut files = tree.clone();
        files.retain(|path, _| !path.ends_with('/'));
        files
    };
    same(
        "the project after the restart",
        &files(&stage.tree()),
        &files(&killed),
    )?;
    ended(scenario, &prompt)?;
    // What it shows is what a cook of the project says, when it checked.
    if matches!(scenario.kill, Kill::Ended) && scenario.checks {
        let cooked = runs(stage, &["cook", "-f", scenario::APP]);
        match (scenario.shows, cooked) {
            (None, Ok(())) => {}
            (Some(what), Err(why)) if why.contains(what) => {}
            (shows, cooked) => {
                return Err(format!("it shows {shows:?}, and the cook says {cooked:?}"));
            }
        }
    }
    let start = tree_of(&scenario.start);
    lists(&prompt, &start, &killed, &scenario.commanded)?;
    let told = stage.told();
    if let Some(missing) = scenario.told.iter().find(|part| !told.contains(*part)) {
        return Err(format!("the planner was not told {missing:?}: {told}"));
    }

    offers(scenario.undo, &prompt, killed != start)?;
    let undo = || server.call("agent/undo", json!({ "run": run }));
    if let Undo::Overtaken(first, last) = scenario.undo {
        return overtaken(stage, &undo, [first, last], &start, &killed);
    }
    let undone = undo();
    let after = match (scenario.undo, undone) {
        (Undo::Restores, Ok(_)) => start,
        (Undo::RestoresTo(files), Ok(_)) => tree_of(&files()),
        (Undo::Restores, Err(why))
            if killed == start && why.contains("can no longer be undone") =>
        {
            start
        }
        // Every file it names is after the colon.
        (Undo::Refused(file), Err(why)) if why.ends_with(&format!("not undone: {file}")) => killed,
        (_, answer) => return Err(format!("the Undo answered {answer:?}")),
    };
    same("the project after the Undo", &stage.tree(), &after)?;
    // One that had an error before the prompt has it again.
    // So does a project with no application, which has nothing to load.
    let errors = [scenarios::BROKEN, scenarios::UNREAD];
    if !after.contains_key(scenario::APP)
        || after
            .values()
            .any(|text| errors.iter().any(|error| text.contains(error)))
    {
        return Ok(());
    }
    loads(stage)
}

// Take the lines its tasks added to the file they `raced` on out of `tree`: each
// task's are whole and in order, with none missing.
fn unraced(scenario: &Scenario, raced: Raced, tree: &mut Tree) -> Result<(), String> {
    let text = tree
        .get_mut(raced.file)
        .ok_or("the file raced on is gone")?;
    let mut added = vec![0; scenario.tasks.len()];
    let mut rest = String::new();
    for line in text.split_inclusive('\n') {
        let by = scenario
            .tasks
            .iter()
            .zip(&mut added)
            .find(|(task, n)| line == scenario::raced(task.title, **n));
        match by {
            Some((_, n)) => *n += 1,
            None => rest.push_str(line),
        }
    }
    if raced
        .lines
        .is_some_and(|lines| added.iter().any(|n| *n != lines))
    {
        return Err(format!("the tasks' lines in the file: {added:?}"));
    }
    *text = rest;
    Ok(())
}

// Press Undo, and once it put `first` back, have the user edit `last`, which it
// has not come to.
fn overtaken(
    stage: &Stage,
    undo: &(dyn Fn() -> Result<Value, String> + Sync),
    [first, last]: [&'static str; 2],
    start: &Tree,
    killed: &Tree,
) -> Result<(), String> {
    let edit = Edit {
        once: Event::Killed,
        file: last,
        line: scenario::light("mine"),
    };
    let stopped = std::thread::scope(|threads| {
        let undoing = threads.spawn(undo);
        let deadline = Instant::now() + LIMIT;
        while stage.text(first) != start[first] && Instant::now() < deadline {
            std::thread::sleep(Duration::from_micros(100));
        }
        stage.edit(&edit);
        undoing.join().map_err(|_| "the Undo panicked".to_string())
    })?;
    let mut after = start.clone();
    after.insert(last.to_string(), killed[last].clone() + &edit.line);
    for (undone, why) in [
        (stopped, format!("{last} changed while")),
        (undo(), format!("not undone: {last}")),
    ] {
        if !undone.as_ref().is_err_and(|said| said.contains(&why)) {
            return Err(format!("the Undo answered {undone:?}, not {why:?}"));
        }
        same("the project after the Undo", &stage.tree(), &after)?;
    }
    loads(stage)
}

fn tasks(prompt: &Value) -> impl Iterator<Item = &Value> {
    prompt["tasks"].as_array().into_iter().flatten()
}

// The scenario's own title for the prompt's `task`.
fn title_in(scenario: &Scenario, task: &Value) -> Result<&'static str, String> {
    scenario
        .all()
        .find(|planned| task["title"] == planned.title)
        .map(|planned| planned.title)
        .ok_or_else(|| format!("a task no one planned: {task:#}"))
}

// Each task the prompt got to ended as the scenario says, and the prompt with
// them.
fn ended(scenario: &Scenario, prompt: &Value) -> Result<(), String> {
    const CUT_SHORT: &str = "the server stopped before the prompt ended";
    let done = matches!(scenario.kill, Kill::Ended);
    let stopped = matches!(scenario.kill, Kill::Stopped);
    let as_planned = scenario.all().all(|planned| {
        let shown = tasks(prompt).find(|task| task["title"] == planned.title);
        let Some(shown) = shown else {
            // Killed before its plan was kept.
            return matches!(scenario.kill, Kill::Seen(_));
        };
        let failed = |why: &str| {
            shown["state"] == "failed" && shown["error"].as_str().is_some_and(|e| e.contains(why))
        };
        match planned.end {
            End::Done => shown["state"] == "done",
            End::Fails(why) | End::HandsBack(why) => failed(why),
            // One whose line another wrote over is left with nothing to mend.
            End::Breaks(_, _, why) => failed(why) || shown["state"] == "done",
            End::Dies => failed(""),
            End::Cut if stopped => shown["state"] == "stopped",
            End::Cut => failed(CUT_SHORT) || shown["state"] == "skipped",
        }
    });
    let over = if stopped {
        prompt["state"] == "stopped"
    } else if done {
        prompt["state"] == if scenario.fails { "failed" } else { "done" }
    } else {
        prompt["state"] == "failed" && prompt["error"] == CUT_SHORT
    };
    // The last to end was cooked when nothing was left wrong, which the prompt
    // shows otherwise.
    let shows = match scenario.shows {
        // A cook error from before the kill would say nothing of it now.
        None => prompt["elsewhere_count"] == 0,
        Some(what) => {
            let shown = prompt["elsewhere"][0].as_str();
            prompt["elsewhere_count"] == 1 && shown.is_some_and(|shown| shown.contains(what))
        }
    };
    if as_planned && over && shows {
        Ok(())
    } else {
        Err(format!("it ended otherwise: {prompt:#}"))
    }
}

// The prompt lists the files that are not as they were before it, but for
// those only commands changed.
fn lists(prompt: &Value, start: &Tree, now: &Tree, commanded: &[&str]) -> Result<(), String> {
    let mut listed: Vec<&str> = prompt["files"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|file| file["path"].as_str())
        .collect();
    listed.sort_unstable();
    // A file that is gone is listed too, and a folder never is.
    let gone = start.keys().filter(|path| !now.contains_key(*path));
    let changed = now
        .iter()
        .filter(|(path, text)| start.get(*path) != Some(*text))
        .map(|(path, _)| path)
        .chain(gone)
        .filter(|path| !path.ends_with('/') && !commanded.contains(&path.as_str()));
    let mut changed: Vec<&str> = changed.map(String::as_str).collect();
    changed.sort_unstable();
    if listed == changed {
        Ok(())
    } else {
        Err(format!("it changed {changed:?} and lists {listed:?}"))
    }
}

// The page is told of an Undo only what the Undo then does. One of a project
// that is not `changed` may be offered or not.
fn offers(undo: Undo, prompt: &Value, changed: bool) -> Result<(), String> {
    let since = match undo {
        Undo::Restores | Undo::RestoresTo(_) | Undo::Overtaken(..) => Value::Null,
        Undo::Refused(file) => json!([file]),
    };
    if (prompt["undoable"] == true || !changed) && prompt["changed_since"] == since {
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
        let (is, should_be) = (shown(is), shown(should_be));
        Err(format!("{what} is {is}\nand should be {should_be}"))
    }
}

// `tree` with no more than the start of each file.
fn shown(tree: &Tree) -> String {
    let files = tree.iter().map(|(path, text)| {
        let start: String = text.chars().take(200).collect();
        format!("\n  {path} ({} bytes): {start:?}", text.len())
    });
    files.collect()
}

// What `ps` says of the process `pid`, its parent and the system's first
// process, which takes in orphans.
fn parent(pid: u32) -> String {
    let ps = |args: &[&str]| {
        std::process::Command::new("ps")
            .args(args)
            .output()
            .map_or_else(
                |e| format!("ps: {e}"),
                |ran| String::from_utf8_lossy(&ran.stdout).trim().to_string(),
            )
    };
    let it = ps(&["-o", "ppid=,pgid=,stat=,command=", "-p", &pid.to_string()]);
    let ppid = it.split_whitespace().next().unwrap_or("1").to_string();
    let up = ps(&["-o", "pid=,stat=,command=", "-p", &ppid]);
    format!(
        "it: {it}; its parent: {up}; process 1: {}",
        ps(&["-o", "command=", "-p", "1"])
    )
}

// Whether the process `pid` still runs.
fn running(pid: u32) -> bool {
    std::process::Command::new("kill")
        .args(["-0", &pid.to_string()])
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

// The project loads: every file in it validates, with all it includes there.
fn loads(stage: &Stage) -> Result<(), String> {
    runs(stage, &["check"]).map_err(|why| format!("the project does not load: {why}"))
}

// Run `cn` with `args` in the project: nothing, or what it said when it failed.
fn runs(stage: &Stage, args: &[&str]) -> Result<(), String> {
    let ran = cn(stage)
        .args(args)
        .output()
        .map_err(|e| format!("cn did not start: {e}"))?;
    if ran.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&ran.stderr).into_owned())
    }
}
