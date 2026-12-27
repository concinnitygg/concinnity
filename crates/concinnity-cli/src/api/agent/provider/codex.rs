//! Codex, driven through `codex app-server`: JSON-RPC as JSON lines both
//! ways. The adapter shakes hands, reads the user's config to turn off their
//! own MCP servers, starts a thread with everything but the server's tools
//! turned off, then sends each user message as a turn of that thread. A
//! message sent while a turn goes on waits for it to end, so each message is
//! one turn, as with every provider.
//!
//! It reads and writes files with the server's tools. A worker and a fixer
//! also have its shell, but not on Windows, in a permission profile of cn's
//! own: its commands write in the project and the system's temporary folders,
//! never its history nor cn's folders, and reach no network. Every other agent
//! runs with its shell off and its sandbox read-only. It asks for no approval,
//! and declines to run what its sandbox cannot hold; any approval it asks for
//! anyway is declined. The thread it starts says what sandbox it runs, and a
//! thread that runs another fails. It has no switch for its own tool that
//! changes files, which works in the same sandbox, so a turn that uses it is
//! interrupted and fails: files are changed with the server's tools.
//!
//! It reports the tokens its thread has used as a turn goes on. A prompt at
//! its token limit interrupts the turn before killing it.

use std::collections::VecDeque;
use std::io;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use super::super::sandbox::{self, Commands};
use super::offers::{Level, Model, Offers};
use super::{
    Activity, Adapter, Brief, Done, Launch, Provider, Read, SERVER_NAME, Setup, TOOL_TIME, step,
};
use crate::api::agent::locate::{self, Login};

// What installs it on this machine.
#[cfg(target_os = "macos")]
const INSTALL: &str = "brew install --cask codex";
#[cfg(not(target_os = "macos"))]
const INSTALL: &str = "npm install -g @openai/codex";

/// Codex.
pub(super) const PROVIDER: Provider = Provider {
    id: "codex",
    name: "Codex",
    program: "codex",
    installed: |home, program| {
        vec![
            home.join(".local").join("bin").join(program),
            home.join(".codex").join("bin").join(program),
        ]
    },
    login,
    setup: &[
        Setup {
            title: "Install Codex",
            how: INSTALL,
            done: Done::Found,
        },
        Setup {
            title: "Sign in",
            how: "codex login",
            done: Done::SignedIn,
        },
    ],
    keys: &["OPENAI_API_KEY", "CODEX_API_KEY"],
    offers,
    efforts: &["low", "medium", "high", "xhigh"],
    sandboxed,
    adapter: |folder| Box::new(Codex::new(folder)),
};

// The requests the adapter sends, by their ids.
const INITIALIZE: u64 = 1;
const CONFIG: u64 = 2;
const THREAD: u64 = 3;
const MODELS: u64 = 4;
// Turns, and anything after, count on from here.
const FIRST_TURN: u64 = 10;

// The permission profile an agent's commands run in.
const PROFILE: &str = "cn";

// Why a turn that changed files with its own tool failed.
const OWN_CHANGE: &str = "Codex changed files with its own tool, which agents of cn do not use: \
                          files are changed with the server's write, edit, delete and move";

// Its features that reach past the server's tools: the shell, file views,
// the web, other apps and agents, and what it keeps between runs. An agent that
// runs commands has the shell, as one call each, with nothing left running.
const SHELL: &str = "shell_tool";
const OFF: &[&str] = &[
    SHELL,
    "unified_exec",
    "view_image",
    "apps",
    "plugins",
    "browser_use",
    "computer_use",
    "image_generation",
    "multi_agent",
    "multi_agent_v2",
    "memories",
    "goals",
    "hooks",
];

// Whether the `codex` at `path` is signed in, and how. It says so on its
// errors, and fails when it is not.
fn login(path: &Path) -> Login {
    match locate::ask(path, &["login", "status"]) {
        Ok(answer) => parse_login(answer.ok, &format!("{}{}", answer.out, answer.err)),
        Err(e) => Login::Unknown { why: e.to_string() },
    }
}

fn parse_login(ok: bool, text: &str) -> Login {
    if !ok {
        return Login::Out;
    }
    let method = if text.contains("ChatGPT") {
        "subscription"
    } else if text.contains("API key") {
        "api_key"
    } else {
        "unknown"
    };
    Login::In {
        method: method.to_string(),
    }
}

// The efforts it lists that are not offered to pick: they differ from `max` by
// handing work to agents of its own, which are off here, and by working on past
// the end of a turn, which the server waits for.
const LEFT_OUT: &[&str] = &["ultra", "persistent"];

// What the `codex` at `path` offers, which its app server lists without
// starting a thread, so nothing is spent.
fn offers(path: &Path) -> io::Result<Offers> {
    let asks = [
        hello(),
        json!({ "method": "initialized" }).to_string(),
        request(CONFIG, "config/read", &json!({ "includeLayers": false })),
        request(MODELS, "model/list", &json!({ "limit": 100 })),
    ];
    let mut config = None;
    let mut models = None;
    locate::converse(path, &["app-server"], &asks, |line| {
        answered(line, &mut config, &mut models)
    })
}

// What it offers, once `line` or those before it answered both requests. An
// answer without what was asked for counts as an empty one.
fn answered(line: &str, config: &mut Option<Value>, models: &mut Option<Value>) -> Option<Offers> {
    let mut line: Value = serde_json::from_str(line).ok()?;
    let id = line["id"].as_u64();
    let mut part = |at: &str| line.pointer_mut(at).map_or(Value::Null, Value::take);
    match id {
        Some(CONFIG) => *config = Some(part("/result/config")),
        Some(MODELS) => *models = Some(part("/result/data")),
        _ => {}
    }
    Some(parse_offers(config.as_ref()?, models.as_ref()?))
}

// The models it lists, with the defaults the user's `config` sets.
fn parse_offers(config: &Value, models: &Value) -> Offers {
    let listed = models.as_array().map_or(&[][..], Vec::as_slice);
    let own = listed.iter().find(|model| model["isDefault"] == true);
    let default = config["model"]
        .as_str()
        .or_else(|| own.and_then(|model| model["model"].as_str()));
    Offers {
        models: listed
            .iter()
            .filter(|model| model["hidden"] != true)
            .filter_map(|model| parse_model(model, config))
            .collect(),
        default_model: default.map(str::to_string),
    }
}

fn parse_model(model: &Value, config: &Value) -> Option<Model> {
    let text = |value: &Value| value.as_str().map(str::to_string);
    let levels = |field: &str, id: &str| -> Vec<Level> {
        let listed = model[field].as_array().into_iter().flatten();
        listed
            .filter_map(|level| {
                Some(Level {
                    id: text(&level[id])?,
                    name: text(&level["name"]),
                    about: text(&level["description"]),
                })
            })
            .filter(|level| !LEFT_OUT.contains(&level.id.as_str()))
            .collect()
    };
    let id = text(&model["model"])?;
    let efforts = levels("supportedReasoningEfforts", "reasoningEffort");
    let speeds = levels("serviceTiers", "id");
    // The speed the user's config sets, by either of its names, else the
    // model's own; none, for the standard one, when the model lacks it.
    let speed = match config["service_tier"].as_str() {
        Some("fast") => Some("priority"),
        Some(set) => Some(set),
        None => model["defaultServiceTier"].as_str(),
    }
    .filter(|id| speeds.iter().any(|speed| speed.id == *id))
    .map(str::to_string);
    Some(Model {
        name: text(&model["displayName"]).unwrap_or_else(|| id.clone()),
        about: text(&model["description"]).unwrap_or_default(),
        older: model["upgrade"].is_string(),
        // It runs what the user's config sets with any model, even an effort
        // that is not offered here.
        effort: text(&config["model_reasoning_effort"])
            .or_else(|| text(&model["defaultReasoningEffort"])),
        speed,
        efforts,
        speeds,
        id,
        ..Model::default()
    })
}

/// Codex's adapter, for an agent working in `folder`.
pub(in crate::api::agent) struct Codex {
    folder: PathBuf,
    // The thread's settings, sent once the user's config is read.
    start: Option<Value>,
    thread: Option<String>,
    // The turn going on, which an interrupt names.
    turn: Option<String>,
    // Whether a turn has been asked for and has not ended.
    busy: bool,
    // The turns asked for and not yet answered, by their requests' ids.
    starting: Vec<u64>,
    // Messages waiting for the thread or for the turn going on, in order.
    held: VecDeque<String>,
    next_id: u64,
    // What its commands may reach, when it runs any.
    commands: Option<Commands>,
    // Whether the turn going on changed files with its own tool.
    changed: bool,
}

impl Codex {
    pub(in crate::api::agent) fn new(folder: &Path) -> Self {
        Self {
            folder: folder.to_path_buf(),
            start: None,
            thread: None,
            turn: None,
            busy: false,
            starting: Vec::new(),
            held: VecDeque::new(),
            next_id: FIRST_TURN,
            commands: None,
            changed: false,
        }
    }

    fn id(&mut self) -> u64 {
        self.next_id += 1;
        self.next_id
    }

    // The line that starts a turn of the thread with `text`.
    fn turn(&mut self, thread: &str, text: &str) -> String {
        let id = self.id();
        self.busy = true;
        self.starting.push(id);
        request(
            id,
            "turn/start",
            &json!({
                "threadId": thread,
                "input": [{ "type": "text", "text": text, "text_elements": [] }],
            }),
        )
    }

    // The answer to one of its requests, `id`, with `result`.
    fn answered(&mut self, id: u64, result: &Value, error: &Value) -> Read {
        match id {
            INITIALIZE => Read {
                replies: vec![
                    json!({ "method": "initialized" }).to_string(),
                    request(
                        CONFIG,
                        "config/read",
                        &json!({ "includeLayers": false, "cwd": self.folder }),
                    ),
                ],
                ..Read::default()
            },
            CONFIG => {
                let Some(mut start) = self.start.take() else {
                    return Read::default();
                };
                // The user's own servers are turned off; only the server's
                // tools are offered.
                let theirs = result["config"]["mcp_servers"].as_object();
                let servers = &mut start["config"]["mcp_servers"];
                for name in theirs.into_iter().flat_map(Map::keys) {
                    if name != SERVER_NAME {
                        servers[name] = json!({ "enabled": false });
                    }
                }
                Read {
                    replies: vec![request(THREAD, "thread/start", &start)],
                    ..Read::default()
                }
            }
            THREAD => {
                let Some(thread) = result["thread"]["id"].as_str() else {
                    return turn_failed(&format!("Codex did not start: {}", message(error)));
                };
                if let Some(commands) = &self.commands
                    && let Err(why) = confined(result, commands)
                {
                    return turn_failed(&format!(
                        "Codex did not start in the sandbox its commands run in: {why}"
                    ));
                }
                let thread = thread.to_string();
                self.thread = Some(thread);
                Read {
                    replies: self.next_turn(),
                    ..Read::default()
                }
            }
            _ => match self.starting.iter().position(|asked| *asked == id) {
                // A turn it could not start ends as a failed one, and the
                // next message's turn starts.
                Some(at) if !error.is_null() => {
                    self.starting.swap_remove(at);
                    self.busy = false;
                    Read {
                        activities: vec![Activity::TurnEnded {
                            error: Some(message(error)),
                        }],
                        replies: self.next_turn(),
                    }
                }
                Some(at) => {
                    self.starting.swap_remove(at);
                    Read::default()
                }
                // An interrupt's answer, which its turn's end follows.
                None => Read::default(),
            },
        }
    }

    // The line that starts the next held message's turn, when there is a
    // thread and no turn going on.
    fn next_turn(&mut self) -> Vec<String> {
        let Some(thread) = self.thread.clone() else {
            return Vec::new();
        };
        if self.busy {
            return Vec::new();
        }
        self.held
            .pop_front()
            .map(|text| self.turn(&thread, &text))
            .into_iter()
            .collect()
    }

    // What one of its notifications says.
    fn notified(&mut self, method: &str, params: &Value) -> Read {
        if method == "turn/completed" {
            self.turn = None;
            self.busy = false;
            let turn = &params["turn"];
            let error = match turn["status"].as_str() {
                _ if std::mem::take(&mut self.changed) => Some(OWN_CHANGE.to_string()),
                Some("completed") => None,
                Some("interrupted") => Some("the turn was interrupted".to_string()),
                _ => Some(message(&turn["error"])),
            };
            return Read {
                activities: vec![Activity::TurnEnded { error }],
                replies: self.next_turn(),
            };
        }
        // Its own change of files, which only a sandbox that writes lets
        // through, ends the turn.
        let item = &params["item"];
        if method == "item/started" && item["type"] == "fileChange" && self.commands.is_some() {
            self.changed = true;
            return Read {
                activities: vec![Activity::Step("Refused a change of its own".to_string())],
                replies: self.interrupt(),
            };
        }
        self.activities(method, params).into()
    }

    // What one of its other notifications says it did.
    fn activities(&mut self, method: &str, params: &Value) -> Vec<Activity> {
        match method {
            "turn/started" => {
                self.turn = params["turn"]["id"].as_str().map(str::to_string);
                Vec::new()
            }
            "item/started" => self.started(&params["item"]),
            "item/completed" => match params["item"]["type"].as_str() {
                Some("agentMessage") => {
                    let text = params["item"]["text"].as_str().unwrap_or_default().trim();
                    if text.is_empty() {
                        Vec::new()
                    } else {
                        vec![Activity::Said(text.to_string())]
                    }
                }
                _ => Vec::new(),
            },
            "thread/tokenUsage/updated" => {
                vec![Activity::Spend {
                    tokens: used(&params["tokenUsage"]["total"]),
                }]
            }
            "error" if params["willRetry"] != true => {
                vec![Activity::Step(format!(
                    "Error: {}",
                    message(&params["error"])
                ))]
            }
            "account/rateLimits/updated"
                if params["rateLimits"]["rateLimitReachedType"].is_string() =>
            {
                vec![Activity::Step("Usage limit reached".to_string())]
            }
            _ => Vec::new(),
        }
    }

    // The step an item that started is.
    fn started(&self, item: &Value) -> Vec<Activity> {
        let step = match item["type"].as_str() {
            Some("mcpToolCall") if item["server"] == SERVER_NAME => {
                let tool = item["tool"].as_str().unwrap_or_default();
                step(tool, &item["arguments"], &self.folder)
            }
            Some("mcpToolCall") => format!("Using {}", item["tool"].as_str().unwrap_or("a tool")),
            Some("commandExecution") => "Running a command".to_string(),
            Some("fileChange") => "Changing files".to_string(),
            Some("webSearch") => "Searching the web".to_string(),
            _ => return Vec::new(),
        };
        vec![Activity::Step(step)]
    }
}

impl Adapter for Codex {
    fn start(&mut self, brief: &Brief, _dir: &Path) -> io::Result<Launch> {
        self.commands.clone_from(&brief.commands);
        let mut features = Map::new();
        for feature in OFF {
            features.insert((*feature).to_string(), json!(false));
        }
        if brief.commands.is_some() {
            features.insert(SHELL.to_string(), json!(true));
        }
        let web = brief.commands.as_ref().is_some_and(|c| !c.sandboxed);
        let mut config = json!({
            "web_search": if web { "live" } else { "disabled" },
            "history": { "persistence": "none" },
            "project_doc_max_bytes": 0,
            "features": features,
            // Some models are given agents of their own whatever the features
            // say; this takes the tools that start them away.
            "agents": { "enabled": false },
            "skills": { "bundled": { "enabled": false }, "include_instructions": false },
            "mcp_servers": {
                SERVER_NAME: {
                    "url": brief.tools_url,
                    // The token goes with the thread's settings, over its
                    // input, so it is in no file, argument or environment.
                    "http_headers": { "Authorization": format!("Bearer {}", brief.token) },
                    "required": true,
                    "tool_timeout_sec": TOOL_TIME.as_secs(),
                    // It asks for no approval, and without this refuses
                    // every call to a tool that would need one.
                    "default_tools_approval_mode": "approve",
                },
            },
        });
        if let Some(effort) = &brief.choice.effort {
            config["model_reasoning_effort"] = json!(effort);
        }
        // A profile of its own, which a setting of the user's does not widen.
        if let Some(commands) = brief.commands.as_ref().filter(|c| c.sandboxed) {
            config["default_permissions"] = json!(PROFILE);
            config["permissions"] = json!({ PROFILE: profile(commands) });
        }
        let mut start = json!({
            "cwd": commands_root(brief),
            "approvalPolicy": "never",
            "ephemeral": true,
            "developerInstructions": brief.system,
            "config": config,
        });
        match &brief.commands {
            None => start["sandbox"] = json!("read-only"),
            Some(commands) if !commands.sandboxed => start["sandbox"] = json!("danger-full-access"),
            Some(_) => {}
        }
        if let Some(model) = &brief.choice.model {
            start["model"] = json!(model);
        }
        if let Some(speed) = &brief.choice.speed {
            start["serviceTier"] = json!(speed);
        }
        // Sent once the user's config is read.
        self.start = Some(start);
        Ok(Launch {
            args: vec!["app-server".into()],
            lines: vec![hello()],
            ..Launch::default()
        })
    }

    fn message(&mut self, text: &str) -> Vec<String> {
        self.held.push_back(text.to_string());
        self.next_turn()
    }

    fn read(&mut self, line: &str) -> Read {
        let Ok(line) = serde_json::from_str::<Value>(line) else {
            return Read::default();
        };
        let method = line["method"].as_str();
        match (method, line.get("id")) {
            // A request of its own, which the server declines.
            (Some(method), Some(id)) => Read {
                activities: vec![Activity::Step(format!("Refused {}", asked(method)))],
                replies: vec![decline(id, method)],
            },
            (Some(method), None) => self.notified(method, &line["params"]),
            (None, Some(id)) => match id.as_u64() {
                Some(id) => self.answered(id, &line["result"], &line["error"]),
                None => Read::default(),
            },
            (None, None) => Read::default(),
        }
    }

    fn interrupt(&mut self) -> Vec<String> {
        let (Some(thread), Some(turn)) = (self.thread.clone(), self.turn.clone()) else {
            return Vec::new();
        };
        let id = self.id();
        vec![request(
            id,
            "turn/interrupt",
            &json!({ "threadId": thread, "turnId": turn }),
        )]
    }
}

// Where the thread works: the project's folder, with its links resolved when
// it runs commands, as its sandbox names it.
fn commands_root(brief: &Brief) -> &Path {
    brief
        .commands
        .as_ref()
        .map_or(&brief.folder, |commands| &commands.root)
}

// The permission profile its commands run in: its own for a workspace, which
// writes in the folder it works in and the temporary folders and keeps the
// history from writes, with cn's folders kept too.
fn profile(commands: &Commands) -> Value {
    let kept: Map<String, Value> = commands
        .kept
        .iter()
        .map(|folder| (folder.clone(), json!("read")))
        .collect();
    json!({
        "extends": ":workspace",
        "filesystem": { ":workspace_roots": kept },
        "network": { "enabled": false },
    })
}

// Whether the thread it started, as `result` says, runs commands in cn's
// profile: writing in the folder it works in alone and offline, or in none, as
// `commands` ask.
fn confined(result: &Value, commands: &Commands) -> Result<(), String> {
    let sandbox = &result["sandbox"];
    if !commands.sandboxed {
        return match sandbox["type"].as_str() {
            Some("dangerFullAccess") => Ok(()),
            _ => Err(format!("its sandbox is {}, not none", sandbox["type"])),
        };
    }
    let profile = result["activePermissionProfile"]["id"].as_str();
    if profile != Some(PROFILE) {
        return Err(format!(
            "it runs the profile {}",
            profile.unwrap_or("of its own")
        ));
    }
    if sandbox["type"] != "workspaceWrite" {
        return Err(format!("its sandbox is {}", sandbox["type"]));
    }
    if sandbox["networkAccess"] != false {
        return Err("it reaches the network".to_string());
    }
    if sandbox["writableRoots"]
        .as_array()
        .is_some_and(|roots| !roots.is_empty())
    {
        return Err("it writes outside the project".to_string());
    }
    Ok(())
}

// Whether its sandbox starts here, as the `codex` at `program` runs it: never
// on Windows, where cn has not seen it hold, and on Linux only where it starts,
// which it may not where namespaces are limited.
fn sandboxed(program: &Path) -> bool {
    if cfg!(windows) {
        false
    } else if cfg!(target_os = "linux") {
        sandbox::runs(program, &["sandbox", "-P", ":workspace", "--", "true"])
    } else {
        true
    }
}

// The line that shakes hands with it, before any other.
fn hello() -> String {
    request(
        INITIALIZE,
        "initialize",
        &json!({
            "clientInfo": {
                "name": "concinnity",
                "title": "Concinnity",
                "version": env!("CARGO_PKG_VERSION"),
            },
            "capabilities": null,
        }),
    )
}

// A request line.
fn request(id: u64, method: &str, params: &Value) -> String {
    json!({ "id": id, "method": method, "params": params }).to_string()
}

// The answer that declines its request `id`, a `method` it asks the client.
fn decline(id: &Value, method: &str) -> String {
    let result = match method {
        "item/commandExecution/requestApproval" | "item/fileChange/requestApproval" => {
            json!({ "decision": "decline" })
        }
        "applyPatchApproval" | "execCommandApproval" => json!({ "decision": "denied" }),
        "mcpServer/elicitation/request" => {
            json!({ "action": "decline", "content": null, "_meta": null })
        }
        "item/tool/requestUserInput" => json!({ "answers": {} }),
        _ => {
            return json!({
                "id": id,
                "error": { "code": -32601, "message": format!("{method} is not offered") },
            })
            .to_string();
        }
    };
    json!({ "id": id, "result": result }).to_string()
}

// What its request `method` asks to do, in a few words.
fn asked(method: &str) -> &'static str {
    match method {
        "item/commandExecution/requestApproval" | "execCommandApproval" => "a command",
        "item/fileChange/requestApproval" | "applyPatchApproval" => "a change of its own",
        _ => "a request",
    }
}

// An error's message.
fn message(error: &Value) -> String {
    error["message"]
        .as_str()
        .map_or_else(|| "Codex reported an error".to_string(), str::to_string)
}

// A turn that ended before it began, for `why`.
fn turn_failed(why: &str) -> Read {
    vec![Activity::TurnEnded {
        error: Some(why.to_string()),
    }]
    .into()
}

// The tokens a thread's `total` says it used: its input but for what was
// read back from the cache, and its output.
fn used(total: &Value) -> u64 {
    let count = |field: &str| total[field].as_u64().unwrap_or_default();
    count("inputTokens").saturating_sub(count("cachedInputTokens")) + count("outputTokens")
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::super::Choice;
    use super::*;
    use crate::api::agent::tools::Role;

    fn brief() -> Brief {
        Brief {
            role: Role::Worker,
            system: "be brief".into(),
            tools_url: "http://127.0.0.1:8777/agent".into(),
            token: "t0k".into(),
            choice: Choice {
                model: Some("gpt-6.2-sol".into()),
                effort: Some("high".into()),
                speed: Some("priority".into()),
                thinking: None,
            },
            folder: PathBuf::from("/p"),
            commands: None,
        }
    }

    fn commands(root: &Path) -> Commands {
        Commands {
            root: root.to_path_buf(),
            kept: vec![".git".into(), ".concinnity/archive".into()],
            sandboxed: true,
        }
    }

    // An adapter for a worker that runs commands in `root`, with the thread's
    // settings it sent, before its thread is answered.
    fn commanding(root: &Path) -> (Codex, Value) {
        let mut codex = Codex::new(Path::new("/p"));
        let mut brief = brief();
        brief.commands = Some(commands(root));
        let dir = TempTree::new();
        codex.start(&brief, dir.path()).unwrap();
        codex.read(r#"{"id":1,"result":{}}"#);
        let config = json!({ "id": 2, "result": { "config": {} } });
        let sent = codex.read(&config.to_string()).replies;
        (codex, parsed(&sent[0])["params"].take())
    }

    // As Codex 0.180.0 answers a thread started in cn's profile.
    fn confined_thread() -> Value {
        json!({ "id": 3, "result": {
            "thread": { "id": "th1" },
            "sandbox": { "type": "workspaceWrite", "writableRoots": [], "networkAccess": false,
                         "excludeTmpdirEnvVar": false, "excludeSlashTmp": false },
            "activePermissionProfile": { "id": "cn", "extends": ":workspace" },
        } })
    }

    #[test]
    fn a_worker_that_runs_commands_has_its_shell_in_cns_profile() {
        let (_, params) = commanding(Path::new("/work/p"));
        assert!(params["sandbox"].is_null(), "{params:#}");
        assert_eq!(params["cwd"], "/work/p");
        assert_eq!(params["approvalPolicy"], "never");
        let config = &params["config"];
        assert_eq!(config["features"]["shell_tool"], true);
        assert_eq!(config["features"]["unified_exec"], false);
        assert_eq!(config["default_permissions"], "cn");
        assert_eq!(
            config["permissions"]["cn"],
            json!({
                "extends": ":workspace",
                "filesystem": { ":workspace_roots": { ".git": "read", ".concinnity/archive": "read" } },
                "network": { "enabled": false },
            })
        );
        // Any other agent has no shell, and a read-only sandbox.
        let (_, lead) = started("gpt-6.2-sol");
        let params = &lead["params"];
        assert_eq!(params["sandbox"], "read-only");
        assert!(params["config"]["permissions"].is_null());
    }

    // With the sandbox turned off: full access, no profile, and the web.
    #[test]
    fn a_worker_whose_commands_are_not_sandboxed_has_full_access_and_the_web() {
        let mut codex = Codex::new(Path::new("/p"));
        let mut brief = brief();
        brief.commands = Some(Commands {
            sandboxed: false,
            ..commands(Path::new("/work/p"))
        });
        let dir = TempTree::new();
        codex.start(&brief, dir.path()).unwrap();
        codex.read(r#"{"id":1,"result":{}}"#);
        let sent = codex.read(r#"{"id":2,"result":{"config":{}}}"#).replies;
        let params = &parsed(&sent[0])["params"];
        assert_eq!(params["sandbox"], "danger-full-access");
        assert_eq!(params["approvalPolicy"], "never");
        assert_eq!(params["cwd"], "/work/p");
        let config = &params["config"];
        assert_eq!(config["web_search"], "live");
        assert_eq!(config["features"]["shell_tool"], true);
        assert!(config["permissions"].is_null() && config["default_permissions"].is_null());
        // It must run so, and the sandboxed one in no other.
        codex.message("go");
        let mut thread = confined_thread();
        let read = codex.read(&thread.to_string());
        assert!(
            matches!(&read.activities[..], [Activity::TurnEnded { error: Some(e) }] if e.contains("not none")),
            "{read:?}"
        );
        let mut open = Codex::new(Path::new("/p"));
        open.start(&brief, dir.path()).unwrap();
        open.read(r#"{"id":1,"result":{}}"#);
        open.read(r#"{"id":2,"result":{"config":{}}}"#);
        open.message("go");
        thread["result"]["sandbox"] = json!({ "type": "dangerFullAccess" });
        let started = open.read(&thread.to_string());
        assert!(started.activities.is_empty(), "{started:?}");
        assert_eq!(parsed(&started.replies[0])["method"], "turn/start");
    }

    #[test]
    fn a_thread_in_any_other_sandbox_fails() {
        let (mut codex, _) = commanding(Path::new("/work/p"));
        let started = codex.read(&confined_thread().to_string());
        assert!(started.activities.is_empty(), "{started:?}");
        for (at, value, why) in [
            (
                "/result/sandbox",
                json!({ "type": "dangerFullAccess" }),
                "dangerFullAccess",
            ),
            ("/result/sandbox/networkAccess", json!(true), "network"),
            (
                "/result/sandbox/writableRoots",
                json!(["/"]),
                "outside the project",
            ),
            (
                "/result/activePermissionProfile/id",
                json!(":workspace"),
                ":workspace",
            ),
        ] {
            let (mut codex, _) = commanding(Path::new("/work/p"));
            codex.message("go");
            let mut thread = confined_thread();
            *thread.pointer_mut(at).unwrap() = value;
            let read = codex.read(&thread.to_string());
            let [Activity::TurnEnded { error: Some(error) }] = &read.activities[..] else {
                panic!("{at}: {read:?}");
            };
            assert!(error.contains(why), "{at}: {error}");
            assert!(read.replies.is_empty(), "{at}: no turn starts");
        }
    }

    #[test]
    fn a_change_of_its_own_is_interrupted_and_fails_the_turn() {
        let (mut codex, _) = commanding(Path::new("/work/p"));
        codex.message("go");
        codex.read(&confined_thread().to_string());
        codex.read(r#"{"method":"turn/started","params":{"turn":{"id":"tu1"}}}"#);
        let change = codex.read(
            r#"{"method":"item/started","params":{"item":{"type":"fileChange","changes":[]}}}"#,
        );
        assert_eq!(
            change.activities,
            [Activity::Step("Refused a change of its own".into())]
        );
        assert_eq!(parsed(&change.replies[0])["method"], "turn/interrupt");
        let ended =
            codex.read(r#"{"method":"turn/completed","params":{"turn":{"status":"interrupted"}}}"#);
        assert_eq!(
            ended.activities,
            [Activity::TurnEnded {
                error: Some(OWN_CHANGE.into())
            }]
        );
        // The next turn is judged on its own.
        codex.message("again");
        let next =
            codex.read(r#"{"method":"turn/completed","params":{"turn":{"status":"completed"}}}"#);
        assert_eq!(next.activities, [Activity::TurnEnded { error: None }]);
    }

    #[test]
    fn a_malformed_answer_offers_nothing() {
        let hear = |lines: &[&str]| {
            let (mut config, mut models) = (None, None);
            lines
                .iter()
                .find_map(|line| answered(line, &mut config, &mut models))
        };
        for result in [
            "\"text\"",
            "7",
            "[1]",
            "null",
            r#"{"config":"a","data":"b"}"#,
        ] {
            let answer = |id: u64| format!(r#"{{"id":{id},"result":{result}}}"#);
            assert!(hear(&[&answer(CONFIG)]).is_none(), "{result}");
            let offers = hear(&[&answer(CONFIG), &answer(MODELS)]).unwrap();
            assert!(offers.models.is_empty() && offers.default_model.is_none());
        }
        assert!(hear(&["[]", "3", "\"id\"", "not json", "{}"]).is_none());
        let good = [
            format!(r#"{{"id":{MODELS},"result":{{"data":[{{"model":"astra"}}]}}}}"#),
            format!(r#"{{"id":{CONFIG},"error":{{"message":"no"}}}}"#),
        ];
        assert_eq!(hear(&[&good[0], &good[1]]).unwrap().models[0].id, "astra");
    }

    // As Codex 0.179.0 answers, cut to three models.
    #[test]
    fn it_offers_the_models_it_lists_and_what_each_takes() {
        let effort = |id: &str| json!({ "reasoningEffort": id, "description": "How hard" });
        let fast = json!([{ "id": "priority", "name": "Fast", "description": "2x speed" }]);
        let models = json!([
            { "model": "astra", "displayName": "Astra", "description": "Capable",
              "hidden": false, "upgrade": null, "isDefault": true,
              "supportedReasoningEfforts": [effort("low"), effort("max"), effort("ultra")],
              "defaultReasoningEffort": "low", "serviceTiers": fast },
            { "model": "old", "displayName": "Old", "upgrade": "astra", "isDefault": false,
              "supportedReasoningEfforts": [effort("low")], "defaultReasoningEffort": "low",
              "serviceTiers": fast, "defaultServiceTier": "priority" },
            { "model": "inner", "hidden": true },
        ]);
        let offers = parse_offers(&json!({}), &models);
        assert_eq!(offers.default_model.as_deref(), Some("astra"));
        let [astra, old] = &offers.models[..] else {
            panic!("{offers:?}");
        };
        let efforts: Vec<&str> = astra.efforts.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(efforts, ["low", "max"]);
        assert_eq!(astra.effort.as_deref(), Some("low"));
        assert_eq!(astra.speeds[0].name.as_deref(), Some("Fast"));
        assert!(!astra.older && astra.speed.is_none());
        assert!(old.older);
        assert_eq!(old.speed.as_deref(), Some("priority"));

        // The user's own config sets the defaults, as Codex runs them: an
        // effort whatever the model, and a speed by its other name.
        let config = json!({
            "model": "old", "model_reasoning_effort": "ultra", "service_tier": "fast",
        });
        let offers = parse_offers(&config, &models);
        assert_eq!(offers.default_model.as_deref(), Some("old"));
        for model in &offers.models {
            assert_eq!(model.effort.as_deref(), Some("ultra"));
            assert_eq!(model.speed.as_deref(), Some("priority"));
        }
        let standard = parse_offers(&json!({ "service_tier": "default" }), &models);
        assert!(standard.models[1].speed.is_none());
    }

    fn parsed(line: &str) -> Value {
        serde_json::from_str(line).unwrap()
    }

    // An adapter whose thread `th1` has started on `model`, and the thread's
    // settings it sent.
    fn started(model: &str) -> (Codex, Value) {
        let mut codex = Codex::new(Path::new("/p"));
        let dir = TempTree::new();
        codex.start(&brief(), dir.path()).unwrap();
        codex.read(r#"{"id":1,"result":{}}"#);
        let config = json!({ "id": 2, "result": { "config": { "mcp_servers": { "docs": {} } } } });
        let sent = codex.read(&config.to_string()).replies;
        let thread = json!({ "id": 3, "result": { "thread": { "id": "th1" }, "model": model } });
        codex.read(&thread.to_string());
        (codex, parsed(&sent[0]))
    }

    #[test]
    fn it_shakes_hands_then_starts_a_thread_with_only_the_servers_tools() {
        let mut codex = Codex::new(Path::new("/p"));
        let dir = TempTree::new();
        let launch = codex.start(&brief(), dir.path()).unwrap();
        assert_eq!(launch.args, ["app-server"]);
        // The token is on no command line.
        assert!(!format!("{:?}", launch.args).contains("t0k"));
        assert_eq!(parsed(&launch.lines[0])["method"], "initialize");
        // A message before the thread waits for it.
        assert!(codex.message("go").is_empty());

        let replies = codex.read(r#"{"id":1,"result":{}}"#).replies;
        assert_eq!(parsed(&replies[0])["method"], "initialized");
        assert_eq!(parsed(&replies[1])["method"], "config/read");

        let config = json!({ "id": 2, "result": { "config": { "mcp_servers": { "docs": {} } } } });
        let replies = codex.read(&config.to_string()).replies;
        let start = parsed(&replies[0]);
        assert_eq!(start["method"], "thread/start");
        let params = &start["params"];
        assert_eq!(params["sandbox"], "read-only");
        assert_eq!(params["approvalPolicy"], "never");
        assert_eq!(params["developerInstructions"], "be brief");
        assert_eq!(params["model"], "gpt-6.2-sol");
        assert_eq!(params["serviceTier"], "priority");
        let config = &params["config"];
        assert_eq!(config["model_reasoning_effort"], "high");
        assert_eq!(config["features"]["shell_tool"], false);
        assert_eq!(config["agents"]["enabled"], false);
        assert_eq!(config["web_search"], "disabled");
        let servers = &config["mcp_servers"];
        assert_eq!(servers["docs"]["enabled"], false);
        assert_eq!(servers[SERVER_NAME]["url"], "http://127.0.0.1:8777/agent");
        assert_eq!(
            servers[SERVER_NAME]["http_headers"]["Authorization"],
            "Bearer t0k"
        );
        assert_eq!(servers[SERVER_NAME]["tool_timeout_sec"], 3600);
        assert_eq!(
            servers[SERVER_NAME]["default_tools_approval_mode"],
            "approve"
        );

        let thread = json!({ "id": 3, "result": { "thread": { "id": "th1" } } });
        let replies = codex.read(&thread.to_string()).replies;
        let turn = parsed(&replies[0]);
        assert_eq!(turn["method"], "turn/start");
        assert_eq!(turn["params"]["threadId"], "th1");
        assert_eq!(turn["params"]["input"][0]["text"], "go");
        // A message during a turn waits for it to end.
        assert!(codex.message("more").is_empty());
        let ended =
            codex.read(r#"{"method":"turn/completed","params":{"turn":{"status":"completed"}}}"#);
        assert_eq!(ended.activities, [Activity::TurnEnded { error: None }]);
        let next = parsed(&ended.replies[0]);
        assert_eq!(next["params"]["input"][0]["text"], "more");
        // A turn it will not start ends as failed, and the next one starts.
        assert!(codex.message("again").is_empty());
        let refused = json!({ "id": next["id"], "error": { "message": "busy" } });
        let failed = codex.read(&refused.to_string());
        assert_eq!(
            failed.activities,
            [Activity::TurnEnded {
                error: Some("busy".into())
            }]
        );
        assert_eq!(
            parsed(&failed.replies[0])["params"]["input"][0]["text"],
            "again"
        );
        // Its answer to anything else is not a turn's end.
        assert!(
            codex
                .read(r#"{"id":99,"error":{"message":"no"}}"#)
                .activities
                .is_empty()
        );
    }

    #[test]
    fn a_turn_reads_as_steps_text_spend_and_its_end() {
        let (mut codex, _) = started("gpt-6.2-sol");
        let lines = [
            json!({ "method": "turn/started", "params": { "turn": { "id": "tu1" } } }),
            json!({ "method": "item/started", "params": { "item": {
                "type": "mcpToolCall", "server": SERVER_NAME, "tool": "write",
                "arguments": { "path": "assets/areas/lamps/lamps.jsonl" } } } }),
            json!({ "method": "item/completed", "params": { "item": {
                "type": "agentMessage", "text": "Added a lamp.\n" } } }),
            json!({ "method": "thread/tokenUsage/updated", "params": { "tokenUsage": { "total": {
                "inputTokens": 1_000_000, "cachedInputTokens": 500_000, "outputTokens": 100_000 } } } }),
            json!({ "method": "turn/completed", "params": { "turn": { "status": "completed" } } }),
        ];
        let read: Vec<Activity> = lines
            .iter()
            .flat_map(|line| codex.read(&line.to_string()).activities)
            .collect();
        assert_eq!(
            read,
            [
                Activity::Step("Writing assets/areas/lamps/lamps.jsonl".into()),
                Activity::Said("Added a lamp.".into()),
                // 0.5M read afresh and 0.1M written.
                Activity::Spend { tokens: 600_000 },
                Activity::TurnEnded { error: None },
            ]
        );
    }

    #[test]
    fn an_interrupt_names_the_turn_going_on_and_ends_it_as_interrupted() {
        let (mut codex, _) = started("gpt-6.2-sol");
        assert!(codex.interrupt().is_empty());
        codex.read(r#"{"method":"turn/started","params":{"turn":{"id":"tu1"}}}"#);
        let interrupt = parsed(&codex.interrupt()[0]);
        assert_eq!(interrupt["method"], "turn/interrupt");
        assert_eq!(interrupt["params"]["turnId"], "tu1");
        // Each interrupt is a request of its own.
        assert_ne!(interrupt["id"], parsed(&codex.interrupt()[0])["id"]);
        let ended = codex
            .read(r#"{"method":"turn/completed","params":{"turn":{"status":"interrupted"}}}"#)
            .activities;
        assert_eq!(
            ended,
            [Activity::TurnEnded {
                error: Some("the turn was interrupted".into())
            }]
        );
    }

    #[test]
    fn its_own_approvals_are_declined_and_a_thread_that_fails_ends_the_turn() {
        let (mut codex, _) = started("gpt-6.2-sol");
        let asked = codex
            .read(r#"{"id":"a1","method":"item/commandExecution/requestApproval","params":{}}"#);
        assert_eq!(
            asked.activities,
            [Activity::Step("Refused a command".into())]
        );
        let reply = parsed(&asked.replies[0]);
        assert_eq!(
            (reply["id"].clone(), reply["result"]["decision"].clone()),
            (json!("a1"), json!("decline"))
        );
        let unknown = parsed(
            &codex
                .read(r#"{"id":7,"method":"something/new","params":{}}"#)
                .replies[0],
        );
        assert_eq!(unknown["error"]["code"], -32601);

        let mut failing = Codex::new(Path::new("/p"));
        let dir = TempTree::new();
        failing.start(&brief(), dir.path()).unwrap();
        let ended = failing
            .read(r#"{"id":3,"error":{"message":"model not found"}}"#)
            .activities;
        assert_eq!(
            ended,
            [Activity::TurnEnded {
                error: Some("Codex did not start: model not found".into())
            }]
        );
    }

    #[test]
    fn its_sign_in_is_read_from_its_status() {
        assert_eq!(parse_login(false, "Not logged in"), Login::Out);
        for (text, method) in [
            ("Logged in using ChatGPT", "subscription"),
            ("Logged in using an API key - sk-***", "api_key"),
        ] {
            assert_eq!(
                parse_login(true, text),
                Login::In {
                    method: method.into()
                }
            );
        }
    }
}
