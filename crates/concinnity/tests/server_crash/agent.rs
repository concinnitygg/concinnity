//! The stand-in agent: this binary again, which the server's settings name as
//! the Claude Code program. It speaks that program's side of the protocol and
//! carries out the steps the scenario gives its task.

use std::fmt::Display;
use std::fs;
use std::io::{self, Lines, StdinLock};
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use super::scenario::{End, Event, Left, Scenario, Step, Task, raced};
use super::server_support::post;
use super::stage::Stage;

/// Play the agent when `args` are ones the server starts it with, which no test
/// runner passes. Returns whether they were.
pub(crate) fn play(args: &[String]) -> bool {
    match args.first().map(String::as_str) {
        Some("--version") => println!("2.1.347 (Claude Code)"),
        Some("auth") => println!(r#"{{"loggedIn":true,"authMethod":"claude.ai"}}"#),
        // Asked what models it has, which it does not say.
        Some("-p") if !args.iter().any(|arg| arg == "--mcp-config") => {}
        Some("-p") => Agent::start(args).run(),
        _ => return false,
    }
    true
}

struct Agent {
    stage: Stage,
    scenario: Scenario,
    lines: Lines<StdinLock<'static>>,
    // Whether it passes the prompt to the planner, or plans its tasks,
    // rather than carrying one out.
    coordinates: bool,
    plans: bool,
    // Its instructions.
    system: String,
    // Whether it was given its shell, and the settings it was started with.
    shell: bool,
    settings: Value,
    // Where the server's tools are, and the header that admits it to them.
    address: String,
    path: String,
    admits: String,
}

impl Agent {
    fn start(args: &[String]) -> Self {
        let value = |flag: &str| {
            let at = args.iter().position(|arg| arg == flag).expect(flag);
            args[at + 1].as_str()
        };
        // Its files are kept in the stage's home folder.
        let stage = Stage::around(Path::new(value("--mcp-config")));
        let settings = fs::read_to_string(value("--settings")).expect("its settings");
        let tools = value("--tools").to_string();
        let system =
            fs::read_to_string(value("--append-system-prompt-file")).expect("its instructions");
        let config = fs::read(value("--mcp-config")).expect("the tools' configuration");
        let config: Value = serde_json::from_slice(&config).expect("the configuration is JSON");
        let servers = config["mcpServers"].as_object().expect("the servers");
        let server = servers.values().next().expect("the server");
        let url = server["url"].as_str().expect("its address");
        let (address, path) = url
            .strip_prefix("http://")
            .and_then(|rest| rest.split_once('/'))
            .expect("an address and a path");
        let bearer = server["headers"]["Authorization"]
            .as_str()
            .expect("a token");
        let coordinates = settings.contains("__to_planner");
        let plans = settings.contains("__plan");
        let given = [
            "",
            "Bash",
            "Bash,WebSearch,WebFetch",
            "Bash,PowerShell,WebSearch,WebFetch",
        ];
        assert!(
            given.contains(&tools.as_str()),
            "it was given the tools {tools}"
        );
        let shell = !tools.is_empty();
        // Only a worker runs commands.
        assert!(
            !shell || !(coordinates || plans),
            "a lead was given a shell"
        );
        Self {
            scenario: stage.scenario(),
            stage,
            lines: io::stdin().lines(),
            coordinates,
            plans,
            system,
            shell,
            settings: serde_json::from_str(&settings).expect("its settings are JSON"),
            address: address.to_string(),
            path: format!("/{path}"),
            admits: format!("Authorization: {bearer}\r\nContent-Type: application/json\r\n"),
        }
    }

    fn run(mut self) {
        let brief = self.lines.next().expect("a brief").expect("it reads");
        if self.coordinates {
            match &self.scenario.fix {
                Some(fix) => self.tool("fix", &fix.fix()),
                None => self.tool("to_planner", &json!({})),
            };
            ends_turn();
        } else if self.plans {
            self.stage.tell(&brief);
            // The first plan is over once a task of it is.
            let first = &self.scenario.tasks;
            let again = first.iter().any(|t| self.stage.has(Event::Began(t.title)));
            let tasks = if again { &self.scenario.again } else { first };
            let tasks: Vec<Value> = tasks.iter().map(Task::planned).collect();
            let mut plan = json!({ "tasks": tasks, "polish": self.scenario.polish.is_some() });
            if let Some(title) = self.scenario.title {
                plan["title"] = json!(title);
            }
            self.tool("plan", &plan);
            ends_turn();
        } else {
            self.work(&brief);
        }
        // The server closes the input once the agent is no longer needed, and a
        // killed server's closes by itself.
        while let Some(Ok(_)) = self.lines.next() {}
    }

    fn work(&mut self, brief: &str) {
        let scenario = self.stage.scenario();
        // The server briefs the polish itself, with what the others were told.
        let polish = brief.contains("Yours is the last: see the whole application");
        let polish = scenario.polish.as_ref().filter(|_| polish);
        let task = polish
            .or_else(|| scenario.all().find(|task| brief.contains(&task.brief())))
            .expect("a task of the scenario");
        self.stage.mark(Event::Began(task.title));
        let done = json!({ "summary": format!("built {}", task.title) });
        for step in &task.steps {
            self.step(task.title, step);
        }
        match task.end {
            End::Done => {
                self.tool("done", &done);
                ends_turn();
            }
            End::Fails(_) => {
                self.tool("done", &done);
                ends_turn();
                while let Some(Ok(_)) = self.lines.next() {
                    self.tool("done", &done);
                    ends_turn();
                }
            }
            End::Breaks(path, text, _) => {
                self.tool("done", &done);
                ends_turn();
                while let Some(Ok(_)) = self.lines.next() {
                    self.change(path, |_| text.to_string());
                    self.tool("done", &done);
                    ends_turn();
                }
            }
            End::HandsBack(why) => {
                self.tool("hand_back", &json!({ "why": why }));
                ends_turn();
            }
            End::Dies => std::process::exit(1),
            End::Cut => self.stage.mark(Event::Holding(task.title)),
        }
    }

    fn step(&mut self, title: &str, step: &Step) {
        match step {
            Step::Read(path) => self.read(path),
            Step::Write(path, text) => self.write(path, text),
            Step::Refused(path, text, why) => {
                let whole = json!({ "path": path, "content": text });
                let answer = self.call("write", &whole);
                assert!(answer.contains(r#""isError":true"#), "{answer}");
                assert!(answer.contains(why), "{answer}");
            }
            Step::Append(path, line) => {
                self.read(path);
                let text = fs::read_to_string(self.file(path)).expect("the file reads");
                self.write(path, &(text + line));
            }
            Step::Rewrite(path, text) => {
                self.read(path);
                self.write(path, text);
            }
            Step::Edit(path, old, new) => {
                let part = json!({ "path": path, "old": old, "new": new });
                self.tool("edit", &part);
            }
            Step::EditRefused(path, old, new, why) => {
                let part = json!({ "path": path, "old": old, "new": new });
                let answer = self.call("edit", &part);
                assert!(answer.contains(r#""isError":true"#), "{answer}");
                assert!(answer.contains(why), "{answer}");
            }
            Step::Delete(path) => {
                self.read(path);
                self.tool("delete", &json!({ "path": path }));
            }
            Step::DeleteRefused(path, why) => {
                self.refused("delete", &json!({ "path": path }), why);
            }
            Step::Move(path, to) => {
                self.read(path);
                self.tool("move", &json!({ "path": path, "to": to }));
            }
            Step::MoveRefused(path, to, why) => {
                self.refused("move", &json!({ "path": path, "to": to }), why);
            }
            Step::RefusedThrough(link, target, why) => {
                let at = self.file(link);
                if symlink(&self.file(target), &at, true) {
                    let through = format!("{link}/new.txt");
                    let whole = json!({ "path": through, "content": "x" });
                    self.refused("write", &whole, why);
                    unlink(&at, true);
                }
            }
            Step::LinkRefused(link, target) => {
                let at = self.file(link);
                if symlink(&self.file(target), &at, false) {
                    self.read(link);
                    self.refused("delete", &json!({ "path": link }), "is a link");
                    let to = json!({ "path": link, "to": "moved.txt" });
                    self.refused("move", &to, "is a link");
                    unlink(&at, false);
                }
            }
            Step::Glimpse(path) => {
                self.call("read", &json!({ "path": path }));
            }
            Step::Removes(path) => {
                self.tool("delete", &json!({ "path": path }));
            }
            Step::Moves(path, to) => {
                self.tool("move", &json!({ "path": path, "to": to }));
            }
            Step::Finds(pattern, files) => {
                let found = self.answer("find", &json!({ "pattern": pattern }));
                assert_eq!(found["files"], json!(files), "{pattern}");
            }
            Step::Searches(text, files) => {
                let found = self.answer("search", &json!({ "text": text }));
                let lines = found["found"].as_array().expect("lines found");
                let mut found: Vec<&str> = lines
                    .iter()
                    .filter_map(|line| line.as_str()?.split(':').next())
                    .collect();
                found.dedup();
                assert_eq!(found, *files, "{text}");
            }
            Step::Knows(what) => assert!(self.system.contains(what), "{what}"),
            Step::Lacks(what) => assert!(!self.system.contains(what), "{what}"),
            Step::Told(what) => {
                self.tool("done", &json!({ "summary": "done, or so it seems" }));
                ends_turn();
                let told = self.lines.next().expect("a problem").expect("it reads");
                assert!(told.contains(what), "{told}");
            }
            Step::Spend(tokens) => says(&json!({
                "type": "assistant",
                "message": {
                    "id": "spent",
                    "role": "assistant",
                    "content": [],
                    "usage": { "input_tokens": tokens, "output_tokens": 1 },
                },
            })),
            Step::Swap(path, one, two) => {
                // Far more than are made before the server is killed.
                for _ in 0..100_000 {
                    self.write(path, one);
                    self.write(path, two);
                }
            }
            Step::Add(path, line) => self.change(path, |text| text + line),
            Step::Drop(path, line) => self.change(path, |text| text.replace(line, "")),
            Step::Checks(what) => {
                let answer = self.tool("check", &json!({}));
                assert!(answer.contains(r#"\"problems\":[]"#), "{answer}");
                assert!(answer.contains(what), "{answer}");
            }
            Step::Race(path, lines) => {
                for n in 0..*lines {
                    self.change(path, |text| text + &raced(title, n));
                }
            }
            Step::Shell(path, text) => {
                assert!(self.shell, "it was given no shell");
                let file = self.file(path);
                fs::create_dir_all(file.parent().expect("a folder")).expect("its folder");
                fs::write(file, text).expect("the command writes");
            }
            Step::Spawns(left) => {
                assert!(self.shell, "it was given no shell");
                self.stage.spawned(spawn(*left));
                // As a command that has run a moment: its watcher looks for
                // what an agent started every 100 ms.
                std::thread::sleep(std::time::Duration::from_millis(300));
            }
            Step::Runs(shell) => assert_eq!(self.shell, *shell, "whether it runs commands"),
            Step::Sandboxed(sandboxed) => {
                assert_eq!(
                    self.settings["sandbox"]["enabled"], *sandboxed,
                    "its sandbox"
                );
                let tools = &self.settings["permissions"]["allow"];
                let web = tools
                    .as_array()
                    .is_some_and(|t| t.contains(&json!("WebFetch")));
                assert_eq!(web, !sandboxed, "whether it has the web: {tools}");
            }
            Step::ShellOutside(name, text) => {
                assert!(self.shell, "it was given no shell");
                fs::write(self.stage.root().join(name), text).expect("the command writes");
            }
            Step::Mark(event) => self.stage.mark(*event),
            Step::Await(event) => self.stage.wait_for(*event),
        }
    }

    // Call the server's tool `name`, which is refused in words that hold `why`.
    fn refused(&self, name: &str, arguments: &Value, why: &str) {
        let answer = self.call(name, arguments);
        assert!(answer.contains(r#""isError":true"#), "{answer}");
        assert!(answer.contains(why), "{answer}");
    }

    // Call the server's tool `name`, which must succeed, and return what it
    // answered, read.
    fn answer(&self, name: &str, arguments: &Value) -> Value {
        let answer = self.tool(name, arguments);
        let (_, body) = answer.split_once("\r\n\r\n").expect("a body");
        let answer: Value = serde_json::from_str(body).expect("JSON");
        let text = answer["result"]["content"][0]["text"]
            .as_str()
            .expect("a text answer");
        serde_json::from_str(text).expect("the answer is JSON")
    }

    fn read(&self, path: &str) {
        self.tool("read", &json!({ "path": path }));
    }

    // Write what `with` makes of the file at `path`, which others may be
    // changing: read it again each time the write is refused as it has changed.
    fn change(&self, path: &str, with: impl Fn(String) -> String) {
        loop {
            self.read(path);
            // As it is now or was since that read: a write of what is older than
            // the file is refused all the same.
            let text = fs::read_to_string(self.file(path)).expect("the file reads");
            let whole = json!({ "path": path, "content": with(text) });
            let answer = self.call("write", &whole);
            if answer.contains(r#""isError":false"#) {
                return;
            }
            assert!(answer.contains("read it again"), "{answer}");
        }
    }

    // Have the server write the project's file at `path`.
    fn write(&self, path: &str, text: &str) {
        self.tool("write", &json!({ "path": path, "content": text }));
    }

    // The project's file at the `/`-separated `path`, in full.
    fn file(&self, path: &str) -> PathBuf {
        let project: &Path = self.stage.project();
        path.split('/')
            .fold(project.to_path_buf(), |at, part| at.join(part))
    }

    // Call the server's tool `name`, which must succeed, and return its answer.
    fn tool(&self, name: &str, arguments: &Value) -> String {
        let answer = self.call(name, arguments);
        assert!(answer.contains(r#""isError":false"#), "{name}: {answer}");
        answer
    }

    // Call the server's tool `name`, and return its answer. A server that was
    // killed gives none, which ends the agent.
    fn call(&self, name: &str, arguments: &Value) -> String {
        let call = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": { "name": name, "arguments": arguments },
        });
        match post(&self.address, &self.path, &self.admits, &call.to_string()) {
            Ok(answer) if !answer.is_empty() => answer,
            _ => std::process::exit(0),
        }
    }
}

// Write one line of the protocol. Its reader is the server, which may be gone.
fn says(line: &impl Display) {
    println!("{line}");
}

fn ends_turn() {
    says(&json!({
        "type": "result",
        "subtype": "success",
        "is_error": false,
        "modelUsage": { "stand-in": { "inputTokens": 1, "outputTokens": 1 } },
    }));
}

// Start a command that leaves a process running as `left` says, and return the
// process's id. Its output goes nowhere, as the agent's own is the server's.
fn spawn(left: Left) -> u32 {
    use std::process::{Command, Stdio};
    let script = match left {
        Left::Grouped => None,
        Left::Forked => Some("(sleep 600 >/dev/null 2>&1 & echo $!)"),
        Left::Backgrounded => Some("sleep 600 >/dev/null 2>&1 & echo $!"),
    };
    let shell = script.is_some();
    let mut command = Command::new(if shell { "sh" } else { "sleep" });
    match script {
        Some(script) => command.args(["-c", script]),
        None => command.arg("600"),
    };
    command.stdin(Stdio::null()).stderr(Stdio::null());
    command.stdout(if shell { Stdio::piped() } else { Stdio::null() });
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        if left == Left::Backgrounded {
            let setsid = || {
                // SAFETY: `setsid` takes nothing, and the child leads no group
                // yet.
                unsafe { libc::setsid() };
                Ok(())
            };
            // SAFETY: the closure runs in the child between fork and exec and
            // calls only `setsid`, which is async-signal-safe.
            unsafe {
                command.pre_exec(setsid);
            }
        } else {
            command.process_group(0);
        }
    }
    if !shell {
        return command.spawn().expect("the command starts").id();
    }
    let ran = command.output().expect("the shell runs");
    let said = String::from_utf8_lossy(&ran.stdout);
    said.trim()
        .parse()
        .expect("the shell says its command's id")
}

// Make a link at `at` to `target`, a folder or a file, and say whether it was
// made. Windows makes one only for a user with the right to, which a test
// machine may not give: there it is not made.
fn symlink(target: &Path, at: &Path, folder: bool) -> bool {
    #[cfg(unix)]
    let linked = {
        let _ = folder;
        std::os::unix::fs::symlink(target, at)
    };
    #[cfg(windows)]
    let linked = if folder {
        std::os::windows::fs::symlink_dir(target, at)
    } else {
        std::os::windows::fs::symlink_file(target, at)
    };
    // ERROR_PRIVILEGE_NOT_HELD
    if cfg!(windows) && linked.as_ref().err().and_then(io::Error::raw_os_error) == Some(1314) {
        return false;
    }
    linked.expect("the link is made");
    true
}

// Take away the link at `at` to a folder or a file.
fn unlink(at: &Path, folder: bool) {
    let gone = if cfg!(windows) && folder {
        fs::remove_dir(at)
    } else {
        fs::remove_file(at)
    };
    gone.expect("the link goes");
}
