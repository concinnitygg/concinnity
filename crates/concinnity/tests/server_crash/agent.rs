//! The stand-in agent: this binary again, which the server's settings name as
//! the Claude Code program. It speaks that program's side of the protocol and
//! carries out the steps the scenario gives its task.

use std::fmt::Display;
use std::fs;
use std::io::{self, Lines, StdinLock};
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use super::scenario::{End, Event, Scenario, Step, Task};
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
    // Whether it plans the prompt's tasks, rather than carrying one out.
    plans: bool,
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
        // It is started in the project's assets folder.
        let stage = Stage::around(&std::env::current_dir().expect("a working directory"));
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
        Self {
            scenario: stage.scenario(),
            stage,
            lines: io::stdin().lines(),
            plans: !value("--tools").contains("Write"),
            address: address.to_string(),
            path: format!("/{path}"),
            admits: format!("Authorization: {bearer}\r\nContent-Type: application/json\r\n"),
        }
    }

    fn run(mut self) {
        let brief = self.lines.next().expect("a brief").expect("it reads");
        if self.plans {
            let tasks: Vec<Value> = self.scenario.tasks.iter().map(Task::planned).collect();
            self.tool("plan", &json!({ "tasks": tasks }));
            ends_turn();
        } else {
            self.work(&brief);
        }
        // The server closes the input once the agent is no longer needed, and a
        // killed server's closes by itself.
        while let Some(Ok(_)) = self.lines.next() {}
    }

    fn work(&mut self, brief: &str) {
        let tasks = std::mem::take(&mut self.scenario.tasks);
        let task = tasks
            .iter()
            .find(|task| brief.contains(&task.brief()))
            .expect("a task of the scenario");
        self.stage.mark(Event::Began(task.title));
        for step in &task.steps {
            self.step(task, step);
        }
        if task.end == End::Done {
            self.tool(
                "done",
                &json!({ "summary": format!("built {}", task.title) }),
            );
            ends_turn();
        } else {
            self.stage.mark(Event::Holding(task.title));
        }
    }

    fn step(&mut self, task: &Task, step: &Step) {
        match step {
            Step::Write(path, text) => self.write(task, path, text),
            Step::Append(path, line) => {
                let text = fs::read_to_string(self.file(path)).expect("the file reads");
                self.write(task, path, &(text + line));
            }
            Step::Claim(ask) => self.tool("claim", ask),
            Step::Await(event) => self.stage.wait_for(*event),
        }
    }

    // Ask the server to let it write the project's file at `path`, and write it.
    fn write(&mut self, task: &Task, path: &str, text: &str) {
        let file = self.file(path);
        says(&json!({
            "type": "control_request",
            "request_id": path,
            "request": {
                "subtype": "can_use_tool",
                "tool_name": "Write",
                "input": { "file_path": file, "content": text },
            },
        }));
        let answer = self.lines.next().expect("an answer").expect("it reads");
        let answer: Value = serde_json::from_str(&answer).expect("the answer is JSON");
        let allowed = answer["response"]["response"]["behavior"] == "allow";
        assert!(allowed, "{}: {path} was refused: {answer}", task.title);
        fs::create_dir_all(file.parent().expect("a folder")).expect("the folder is made");
        fs::write(&file, text).expect("the file is written");
    }

    // The project's file at the `/`-separated `path`, in full.
    fn file(&self, path: &str) -> PathBuf {
        let assets: &Path = self.stage.assets();
        path.split('/')
            .fold(assets.to_path_buf(), |at, part| at.join(part))
    }

    // Call the server's tool `name`, which must succeed.
    fn tool(&self, name: &str, arguments: &Value) {
        let call = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": { "name": name, "arguments": arguments },
        });
        let answer = post(&self.address, &self.path, &self.admits, &call.to_string())
            .expect("the tools answer");
        assert!(answer.contains(r#""isError":false"#), "{name}: {answer}");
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
