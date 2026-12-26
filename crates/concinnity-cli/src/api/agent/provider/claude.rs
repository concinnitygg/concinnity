//! Claude Code, driven with `-p` and JSON lines both ways: user messages in, its
//! events out. It runs with its file tools alone, confined to the project, no
//! permission prompts, none of the user's settings, plugins or MCP servers,
//! and only the server's tools beside its own.
//!
//! What it is told at its start goes in files in the run's folder, not on its
//! command line: the token there would show in a process list, and the brief
//! and the rules are too long for one on Windows.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::io;
use std::path::{Path, PathBuf};

use concinnity_core::math::SaturatingFrom;
use serde_json::{Value, json};

use super::offers::{Level, Model, Offers};
use super::{
    Activity, Adapter, Brief, Done, FileStep, Files, Launch, Permit, Provider, Read, SEARCHING,
    SERVER_NAME, Setup, TOOL_TIME, Wants, file_step, step,
};
use crate::api::agent::locate::{self, Login};
use crate::api::agent::tools::Role;

// What installs it on this machine.
#[cfg(windows)]
const INSTALL: &str = "irm https://claude.ai/install.ps1 | iex";
#[cfg(not(windows))]
const INSTALL: &str = "curl -fsSL https://claude.ai/install.sh | bash";

/// Claude Code.
pub(super) const PROVIDER: Provider = Provider {
    id: "claude",
    name: "Claude Code",
    program: "claude",
    installed: |home, program| {
        vec![
            home.join(".local").join("bin").join(program),
            home.join(".claude").join("local").join(program),
        ]
    },
    login,
    setup: &[
        Setup {
            title: "Install Claude Code",
            how: INSTALL,
            done: Done::Found,
        },
        Setup {
            title: "Sign in",
            how: "claude auth login",
            done: Done::SignedIn,
        },
    ],
    keys: &[
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "CLAUDE_CODE_OAUTH_TOKEN",
    ],
    offers,
    efforts: &["low", "medium", "high", "xhigh", "max"],
    files: Files::Own,
    adapter: |folder| Box::new(Claude::new(folder)),
};

// Whether the `claude` at `path` is signed in, and how.
fn login(path: &Path) -> Login {
    match locate::ask(path, &["auth", "status", "--json"]) {
        Ok(answer) => parse_login(&answer.out),
        Err(e) => Login::Unknown { why: e.to_string() },
    }
}

fn parse_login(text: &str) -> Login {
    let Ok(status) = serde_json::from_str::<Value>(text) else {
        return Login::Unknown {
            why: "its sign-in status could not be read".to_string(),
        };
    };
    if status["loggedIn"] != true {
        return Login::Out;
    }
    let method = match status["authMethod"].as_str() {
        Some("claude.ai") => "subscription".to_string(),
        Some(other) => other.to_string(),
        None => "unknown".to_string(),
    };
    Login::In { method }
}

// How it answers the page's questions: as a run's agent, but with no tools.
// Fast mode is asked for so that it says when the account cannot have it.
const ASKED: &[&str] = &[
    "-p",
    "--input-format",
    "stream-json",
    "--output-format",
    "stream-json",
    "--verbose",
    "--restricted",
    "--disable-slash-commands",
    "--no-session-persistence",
    "--strict-mcp-config",
    "--tools",
    "",
    "--settings",
    r#"{"fastMode":true}"#,
];

// What its settings call its faster speed, as the page's id for it.
const FAST: &str = "fast";

// What the `claude` at `path` offers. It says so as a session starts, before
// any message, so nothing is spent.
fn offers(path: &Path) -> io::Result<Offers> {
    let ask = json!({
        "type": "control_request",
        "request_id": "offers",
        "request": { "subtype": "initialize" },
    });
    locate::converse(path, ASKED, &[ask.to_string()], |line| {
        let line: Value = serde_json::from_str(line).ok()?;
        (line["type"] == "control_response").then(|| parse_offers(&line["response"]["response"]))
    })
}

fn parse_offers(answer: &Value) -> Offers {
    let listed = answer["models"].as_array().map_or(&[][..], Vec::as_slice);
    // Its first entry stands for whichever model is its default.
    let (default, listed): (Vec<_>, Vec<_>) =
        listed.iter().partition(|model| model["value"] == "default");
    let fast = answer["fast_mode_disabled_reason"].is_null();
    let models: Vec<Model> = listed
        .into_iter()
        .filter_map(|model| parse_model(model, fast))
        .collect();
    let resolved = default
        .first()
        .and_then(|model| model["resolvedModel"].as_str());
    Offers {
        default_model: models
            .iter()
            .find(|model| resolved.is_some() && model.full.as_deref() == resolved)
            .map(|model| model.id.clone()),
        models,
    }
}

// One model as it lists it. `fast` is whether the account may use fast mode.
fn parse_model(model: &Value, fast: bool) -> Option<Model> {
    let text = |field: &str| model[field].as_str().map(str::to_string);
    let id = text("value")?;
    let efforts = model["supportedEffortLevels"].as_array();
    let fast = fast && model["supportsFastMode"] == true;
    Some(Model {
        full: text("resolvedModel"),
        name: text("displayName").unwrap_or_else(|| id.clone()),
        about: text("description").unwrap_or_default(),
        older: model["overflow"] == true,
        efforts: efforts
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(|id| Level {
                id: id.to_string(),
                name: None,
                about: None,
            })
            .collect(),
        speeds: fast
            .then(|| Level {
                id: FAST.to_string(),
                name: Some("Fast".to_string()),
                about: Some("Costs more, paid from usage credits".to_string()),
            })
            .into_iter()
            .collect(),
        thinking: model["supportsThinkingOff"] == true,
        id,
        ..Model::default()
    })
}

// The file tools of its own each role is given: the coordinator only reads.
fn builtins(role: Role) -> &'static [&'static str] {
    match role {
        Role::Coordinator => &["Read", "Glob", "Grep"],
        Role::Worker => &["Read", "Write", "Edit", "Glob", "Grep"],
    }
}

// The result subtype of a turn that went as it should.
const SUCCESS: &str = "success";

// The files a run's agent is started with, in the run's folder.
const MCP_CONFIG: &str = "mcp.json";
const SYSTEM: &str = "system.md";
const SETTINGS: &str = "settings.json";

/// Claude Code's adapter, for a run in `folder`.
pub(in crate::api::agent) struct Claude {
    folder: PathBuf,
    // The tokens it used in the turns that have ended, as each turn's result
    // says, and in the turn going on, from each message as it comes. A
    // message tells its output short while it is still being written, so the
    // result's count is the one kept.
    settled: u64,
    turn: u64,
    // The last message counted: one comes as several lines, each with all it
    // used.
    counted: Option<String>,
    // The input of each tool it asks to run, by its request, which an
    // allowed answer sends back.
    asking: Vec<(String, Value)>,
    // Each write it asked leave for whose result has not come: the tool
    // use, and the request.
    writing: Vec<(String, String)>,
    // Whether a turn has been started and has not ended.
    busy: bool,
    // Messages waiting for the turn going on to end, in order.
    held: VecDeque<String>,
}

impl Claude {
    pub(in crate::api::agent) fn new(folder: &Path) -> Self {
        Self {
            folder: folder.to_path_buf(),
            settled: 0,
            turn: 0,
            counted: None,
            asking: Vec::new(),
            writing: Vec::new(),
            busy: false,
            held: VecDeque::new(),
        }
    }

    // What an `assistant` message's content says and does.
    fn content(&self, content: &[Value]) -> Vec<Activity> {
        let mut read = Vec::new();
        for block in content {
            match block["type"].as_str() {
                Some("text") => {
                    let text = block["text"].as_str().unwrap_or_default().trim();
                    if !text.is_empty() {
                        read.push(Activity::Said(text.to_string()));
                    }
                }
                Some("tool_use") => {
                    let name = block["name"].as_str().unwrap_or_default();
                    read.push(Activity::Step(self.step(name, &block["input"])));
                }
                _ => {}
            }
        }
        read
    }

    // What an `assistant` line adds to the tokens used, when it is the first
    // line of its message.
    fn used(&mut self, message: &Value) -> Option<Activity> {
        let id = message["id"].as_str()?;
        if self.counted.as_deref() == Some(id) {
            return None;
        }
        self.counted = Some(id.to_string());
        let usage = &message["usage"];
        self.turn += [
            "input_tokens",
            "cache_creation_input_tokens",
            "output_tokens",
        ]
        .iter()
        .filter_map(|field| usage[*field].as_u64())
        .sum::<u64>();
        Some(Activity::Spend {
            tokens: self.settled + self.turn,
        })
    }

    // A turn's `result` line: what the program has used since it started, by
    // each model it ran, and how the turn ended.
    fn result(&mut self, line: &Value) -> Vec<Activity> {
        let mut read = Vec::new();
        if let Some(models) = line["modelUsage"].as_object() {
            let all: u64 = models
                .values()
                .flat_map(|model| {
                    ["inputTokens", "cacheCreationInputTokens", "outputTokens"]
                        .iter()
                        .filter_map(|field| model[*field].as_u64())
                })
                .sum();
            self.settled = all.max(self.settled + self.turn);
            self.turn = 0;
            read.push(Activity::Spend {
                tokens: self.settled,
            });
        }
        let subtype = line["subtype"].as_str().unwrap_or_default();
        let error = if line["is_error"] == true || subtype != SUCCESS {
            Some(turn_error(subtype, line))
        } else {
            None
        };
        read.push(Activity::TurnEnded { error });
        read
    }
}

impl Adapter for Claude {
    fn start(&mut self, brief: &Brief, dir: &Path) -> io::Result<Launch> {
        let mcp = dir.join(MCP_CONFIG);
        write_private(&mcp, &mcp_config(&brief.tools_url, &brief.token))?;
        let system = dir.join(SYSTEM);
        write_private(&system, &brief.system)?;
        let settings = dir.join(SETTINGS);
        write_private(&settings, &settings_file(brief))?;
        let mut args: Vec<OsString> = [
            "-p",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--restricted",
            "--disable-slash-commands",
            "--no-session-persistence",
            // Each write no rule allows comes to the server, which answers it
            // from the task's claim.
            "--permission-prompts",
            "host",
            "--permission-prompt-tool",
            "stdio",
            "--strict-mcp-config",
            "--tools",
        ]
        .map(OsString::from)
        .into();
        args.push(builtins(brief.role).join(",").into());
        // `--restricted` ignores the user's settings, not these.
        for (flag, file) in [
            ("--mcp-config", mcp),
            ("--append-system-prompt-file", system),
            ("--settings", settings),
        ] {
            args.push(flag.into());
            args.push(file.into());
        }
        if let Some(model) = &brief.choice.model {
            args.push("--model".into());
            args.push(model.into());
        }
        if let Some(effort) = &brief.choice.effort {
            args.push("--effort".into());
            args.push(effort.into());
        }
        Ok(Launch {
            args,
            ..Launch::default()
        })
    }

    // One sent during a turn would join that turn, which would then end once
    // for both, so each waits to start a turn of its own.
    fn message(&mut self, text: &str) -> Vec<String> {
        self.held.push_back(text.to_string());
        self.next_turn()
    }

    // It has no line that ends a turn: a stop kills it.
    fn interrupt(&mut self) -> Vec<String> {
        Vec::new()
    }

    fn permit(&mut self, request: &str, refusal: Option<&str>) -> Vec<String> {
        let at = self.asking.iter().position(|(id, _)| id == request);
        let input = at.map_or(Value::Null, |at| self.asking.swap_remove(at).1);
        let answer = match refusal {
            None => json!({ "behavior": "allow", "updatedInput": input }),
            Some(why) => json!({ "behavior": "deny", "message": why }),
        };
        vec![
            json!({
                "type": "control_response",
                "response": { "subtype": "success", "request_id": request, "response": answer },
            })
            .to_string(),
        ]
    }

    fn read(&mut self, line: &str) -> Read {
        let Ok(line) = serde_json::from_str::<Value>(line) else {
            return Read::default();
        };
        if line["type"] == "control_request" {
            return Read {
                permits: self.asked(line).into_iter().collect(),
                ..Read::default()
            };
        }
        let activities = self.activities(&line);
        let replies = if line["type"] == "result" {
            self.busy = false;
            self.next_turn()
        } else {
            Vec::new()
        };
        Read {
            done: self.done(&line),
            replies,
            ..activities.into()
        }
    }
}

impl Claude {
    // The line that starts a turn with the next held message, when no turn is
    // going on.
    fn next_turn(&mut self) -> Vec<String> {
        if self.busy {
            return Vec::new();
        }
        let Some(text) = self.held.pop_front() else {
            return Vec::new();
        };
        self.busy = true;
        vec![
            json!({
                "type": "user",
                "message": { "role": "user", "content": text },
            })
            .to_string(),
        ]
    }

    // What its request `line` asks leave to do, its input kept for the answer.
    fn asked(&mut self, mut line: Value) -> Option<Permit> {
        let id = line["request_id"].as_str()?.to_string();
        let request = &mut line["request"];
        if request["subtype"] != "can_use_tool" {
            return None;
        }
        let input = request["input"].take();
        let wants = wants(request["tool_name"].as_str().unwrap_or_default(), &input);
        if let (Wants::Write(_), Some(tool_use)) = (&wants, request["tool_use_id"].as_str()) {
            self.writing.push((tool_use.to_string(), id.clone()));
        }
        // It waits on each answer, so only the last ask can be open.
        self.asking.clear();
        self.asking.push((id.clone(), input));
        Some(Permit { request: id, wants })
    }

    // The requests of the writes whose results `line` brings: each has run,
    // whether or not it wrote.
    fn done(&mut self, line: &Value) -> Vec<String> {
        if line["type"] != "user" {
            return Vec::new();
        }
        let results = line["message"]["content"].as_array();
        let mut done = Vec::new();
        for block in results.into_iter().flatten() {
            let tool_use = block["tool_use_id"].as_str();
            let at = self.writing.iter().position(|(id, _)| {
                block["type"] == "tool_result" && Some(id.as_str()) == tool_use
            });
            if let Some(at) = at {
                done.push(self.writing.swap_remove(at).1);
            }
        }
        done
    }

    // What any other line it wrote says it did.
    fn activities(&mut self, line: &Value) -> Vec<Activity> {
        match (line["type"].as_str(), line["subtype"].as_str()) {
            (Some("system"), Some("permission_denied")) => {
                vec![Activity::Step(refused(line["tool_name"].as_str()))]
            }
            (Some("assistant"), _) => {
                let message = &line["message"];
                let mut read: Vec<Activity> = self.used(message).into_iter().collect();
                if let Some(content) = message["content"].as_array() {
                    read.extend(self.content(content));
                }
                read
            }
            (Some("result"), _) => self.result(line),
            (Some("rate_limit_event"), _) => match line["rate_limit_info"]["status"].as_str() {
                Some("allowed") | None => Vec::new(),
                Some(_) => vec![Activity::Step("Usage limit reached".to_string())],
            },
            _ => Vec::new(),
        }
    }
}

// What running its own `tool` with `input` asks, in the server's terms.
fn wants(tool: &str, input: &Value) -> Wants {
    match tool {
        "Read" | "Glob" | "Grep" => Wants::Read,
        "Write" | "Edit" => Wants::Write(input["file_path"].as_str().map(str::to_string)),
        other => Wants::Other(other.to_string()),
    }
}

impl Claude {
    // The step a call of its tool `name` with `input` is.
    fn step(&self, name: &str, input: &Value) -> String {
        let file = input["file_path"].as_str();
        match name {
            "Read" => file_step(FileStep::Reading, file, &self.folder),
            "Write" => file_step(FileStep::Writing, file, &self.folder),
            "Edit" => file_step(FileStep::Editing, file, &self.folder),
            "Glob" | "Grep" => SEARCHING.to_string(),
            name => step(server_tool(name).unwrap_or(name), input, &self.folder),
        }
    }
}

// The step a refused call of its `tool` is. It may read anything in the folder it
// works in, so a read is only ever refused outside it, which does no harm.
fn refused(tool: Option<&str>) -> String {
    match tool {
        Some("Glob" | "Grep") => "Skipped a search outside the app".to_string(),
        Some("Read") => "Skipped a file outside the app".to_string(),
        tool => format!("Refused {}", tool.unwrap_or("a tool")),
    }
}

// The server's tool `name` names, without Claude's prefix for it.
fn server_tool(name: &str) -> Option<&str> {
    name.strip_prefix("mcp__")?
        .strip_prefix(SERVER_NAME)?
        .strip_prefix("__")
}

// The one MCP server the agent loads: the server's tools for its run.
fn mcp_config(url: &str, token: &str) -> String {
    json!({
        "mcpServers": {
            SERVER_NAME: {
                "type": "http",
                "url": url,
                "headers": { "Authorization": format!("Bearer {token}") },
                "timeout": u64::saturating_from(TOOL_TIME.as_millis()),
            }
        }
    })
    .to_string()
}

// Write `text` where only this user can read it.
fn write_private(path: &Path, text: &str) -> io::Result<()> {
    crate::per_user::write_private(path, text.as_bytes())
}

// The settings that hold what it may run and write, given the server's
// `tools`.
fn settings_file(brief: &Brief) -> String {
    let tools = brief.role.tools(Files::Own);
    let mut settings = json!({
        "permissions": { "allow": allowed(&tools), "deny": denied() },
    });
    if let Some(speed) = &brief.choice.speed {
        settings["fastMode"] = json!(speed == FAST);
    }
    if let Some(thinking) = brief.choice.thinking {
        settings["alwaysThinkingEnabled"] = json!(thinking);
    }
    settings.to_string()
}

// The tools the agent runs without asking: the server's. No rule allows a
// write, so each one asks the server, which allows it where the task's claim
// holds the file.
fn allowed(tools: &[&str]) -> Vec<String> {
    tools
        .iter()
        .map(|tool| format!("mcp__{SERVER_NAME}__{tool}"))
        .collect()
}

// Writes refused whatever else allows them: hidden entries, which the journal
// does not note. Claude Code 2.1.347 refused each of these, `Write` included,
// in a probe. It also refused a write through a symlink that leads out of the
// folder it runs in, which the journal does not follow either.
fn denied() -> Vec<String> {
    ["**/.*", "**/.*/**"]
        .into_iter()
        .flat_map(|path| [format!("Edit({path})"), format!("Write({path})")])
        .collect()
}

// Why a turn whose result is `subtype` failed.
fn turn_error(subtype: &str, line: &Value) -> String {
    match subtype {
        "error_max_turns" => "the agent took too many turns".to_string(),
        _ => line["result"]
            .as_str()
            .filter(|text| !text.trim().is_empty())
            .map_or_else(|| format!("the agent failed ({subtype})"), str::to_string),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_sign_in_names_its_method() {
        let subscription = r#"{"loggedIn":true,"authMethod":"claude.ai","subscriptionType":"max"}"#;
        assert_eq!(
            parse_login(subscription),
            Login::In {
                method: "subscription".into()
            }
        );
        let key = r#"{"loggedIn":true,"authMethod":"api_key"}"#;
        assert_eq!(
            parse_login(key),
            Login::In {
                method: "api_key".into()
            }
        );
        assert_eq!(parse_login(r#"{"loggedIn":false}"#), Login::Out);
        assert!(matches!(
            parse_login("Not logged in"),
            Login::Unknown { .. }
        ));
    }

    use std::fs;

    use concinnity_testing::TempTree;

    use super::super::Choice;
    use super::*;
    use crate::api::agent::tools::Role;

    // Lines as Claude Code 2.1.347 wrote them, trimmed to the fields read.
    const INIT: &str = r#"{"type":"system","subtype":"init","tools":["Edit","Glob","Grep","Read","Write"],"apiKeySource":"none","permissionMode":"default"}"#;
    const WRITE: &str = r#"{"type":"assistant","message":{"id":"m1","role":"assistant","content":[{"type":"thinking","thinking":""},{"type":"tool_use","id":"t1","name":"Write","input":{"file_path":"/p/hi.jsonl","content":"[]"}}],"usage":{"input_tokens":2,"cache_creation_input_tokens":4620,"cache_read_input_tokens":4534,"output_tokens":17}}}"#;
    const SAID: &str = r#"{"type":"assistant","message":{"id":"m3","role":"assistant","content":[{"type":"text","text":"Added a lamp.\n"}],"usage":{"input_tokens":2,"cache_creation_input_tokens":148,"cache_read_input_tokens":9154,"output_tokens":4}}}"#;
    const DOCS: &str = r#"{"type":"assistant","message":{"id":"m1","role":"assistant","usage":{"input_tokens":2,"cache_creation_input_tokens":4620,"cache_read_input_tokens":4534,"output_tokens":17},"content":[{"type":"tool_use","id":"t2","name":"mcp__concinnity__docs","input":{"topics":["PointLight"]}}]}}"#;
    const DENIED: &str = r#"{"type":"system","subtype":"permission_denied","tool_name":"Write","tool_use_id":"t3","decision_reason":"no approval surface"}"#;
    const RESULT: &str = r#"{"type":"result","subtype":"success","is_error":false,"num_turns":2,"result":"done","modelUsage":{"claude-haiku-5-5":{"inputTokens":4,"outputTokens":83,"cacheReadInputTokens":13688,"cacheCreationInputTokens":4768}}}"#;
    const LIMITED: &str = r#"{"type":"rate_limit_event","rate_limit_info":{"status":"rejected"}}"#;
    const ALLOWED: &str = r#"{"type":"rate_limit_event","rate_limit_info":{"status":"allowed"}}"#;
    const ASKS: &str = r#"{"type":"control_request","request_id":"r1","request":{"subtype":"can_use_tool","tool_name":"Write","input":{"file_path":"/p/a.jsonl","content":"[]\n"},"tool_use_id":"t4"}}"#;

    fn claude() -> Claude {
        Claude::new(Path::new("/p"))
    }

    fn brief() -> Brief {
        Brief {
            role: Role::Worker,
            system: "be brief".into(),
            tools_url: "http://127.0.0.1:8777/agent".into(),
            token: "t0k".into(),
            choice: Choice {
                model: Some("haiku".into()),
                effort: Some("high".into()),
                ..Choice::default()
            },
            folder: PathBuf::from("/p"),
        }
    }

    #[test]
    fn a_turn_reads_as_steps_text_spend_and_its_end() {
        let mut claude = claude();
        let read: Vec<Activity> = [INIT, WRITE, DOCS, SAID, RESULT]
            .iter()
            .flat_map(|line| claude.read(line).activities)
            .collect();
        assert_eq!(
            read,
            [
                // Each message is counted once, at its first line, without
                // what it read back from the cache.
                Activity::Spend { tokens: 4639 },
                Activity::Step("Writing hi.jsonl".into()),
                Activity::Step("Reading the docs for PointLight".into()),
                Activity::Spend { tokens: 4793 },
                Activity::Said("Added a lamp.".into()),
                // The result has the output the messages told short.
                Activity::Spend { tokens: 4855 },
                Activity::TurnEnded { error: None },
            ]
        );
        // A later turn's messages add to what the result settled.
        let next = SAID.replace("m3", "m4");
        assert_eq!(
            claude.read(&next).activities[0],
            Activity::Spend { tokens: 5009 }
        );
    }

    #[test]
    fn a_refusal_and_a_usage_limit_are_steps_and_the_rest_is_quiet() {
        let mut claude = claude();
        assert_eq!(
            claude.read(DENIED).activities,
            [Activity::Step("Refused Write".into())]
        );
        for (tool, step) in [
            ("Grep", "Skipped a search outside the app"),
            ("Read", "Skipped a file outside the app"),
        ] {
            assert_eq!(
                claude.read(&DENIED.replace("Write", tool)).activities,
                [Activity::Step(step.into())]
            );
        }
        assert_eq!(
            claude.read(LIMITED).activities,
            [Activity::Step("Usage limit reached".into())]
        );
        assert!(claude.read(ALLOWED).activities.is_empty());
        assert!(claude.read("not json").activities.is_empty());
        assert!(claude.read(r#"{"type":"user"}"#).activities.is_empty());
    }

    #[test]
    fn a_write_no_rule_allows_is_asked_and_answered() {
        let mut asked = claude();
        let read = asked.read(ASKS).permits;
        let input = json!({ "file_path": "/p/a.jsonl", "content": "[]\n" });
        assert_eq!(
            read,
            [Permit {
                request: "r1".into(),
                wants: Wants::Write(Some("/p/a.jsonl".into())),
            }]
        );
        let allowed: Value = serde_json::from_str(&asked.permit("r1", None)[0]).unwrap();
        assert_eq!(allowed["type"], "control_response");
        assert_eq!(allowed["response"]["request_id"], "r1");
        assert_eq!(allowed["response"]["response"]["behavior"], "allow");
        assert_eq!(allowed["response"]["response"]["updatedInput"], input);
        let denied: Value =
            serde_json::from_str(&claude().permit("r1", Some("not yours"))[0]).unwrap();
        assert_eq!(denied["response"]["response"]["behavior"], "deny");
        assert_eq!(denied["response"]["response"]["message"], "not yours");
        let other =
            r#"{"type":"control_request","request_id":"r2","request":{"subtype":"interrupt"}}"#;
        assert_eq!(claude().read(other), Read::default());
    }

    #[test]
    fn the_result_of_a_write_it_asked_leave_for_says_the_write_is_done() {
        let mut claude = claude();
        claude.read(ASKS);
        let result = |tool_use: &str| {
            let block = json!({ "type": "tool_result", "tool_use_id": tool_use });
            json!({ "type": "user", "message": { "content": [block] } }).to_string()
        };
        // Another tool's result says nothing of it.
        assert_eq!(claude.read(&result("t9")), Read::default());
        assert_eq!(claude.read(&result("t4")).done, ["r1"]);
        // Said once.
        assert_eq!(claude.read(&result("t4")), Read::default());
    }

    #[test]
    fn a_message_is_a_user_line() {
        let line: Value = serde_json::from_str(&claude().message("go")[0]).unwrap();
        assert_eq!(line["type"], "user");
        assert_eq!(line["message"]["content"], "go");
    }

    #[test]
    fn a_message_sent_during_a_turn_waits_for_a_turn_of_its_own() {
        let mut claude = claude();
        assert_eq!(claude.message("go").len(), 1);
        assert!(claude.message("first").is_empty());
        assert!(claude.message("second").is_empty());
        assert!(claude.read(SAID).replies.is_empty());
        for text in ["first", "second"] {
            let replies = claude.read(RESULT).replies;
            assert_eq!(replies.len(), 1, "{replies:?}");
            assert!(replies[0].contains(text), "{replies:?}");
        }
        assert!(claude.read(RESULT).replies.is_empty());
        assert_eq!(claude.message("later").len(), 1);
    }

    fn after<'a>(args: &'a [String], flag: &str) -> Vec<&'a str> {
        let start = args.iter().position(|a| a == flag).expect(flag) + 1;
        args[start..]
            .iter()
            .take_while(|a| !a.starts_with("--"))
            .map(String::as_str)
            .collect()
    }

    // The arguments for `brief`, with the files they name in `dir`.
    fn args(brief: &Brief, dir: &TempTree) -> Vec<String> {
        claude()
            .start(brief, dir.path())
            .unwrap()
            .args
            .into_iter()
            .map(|a| a.into_string().unwrap())
            .collect()
    }

    fn json_at(path: &str) -> Value {
        serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
    }

    #[test]
    fn it_runs_restricted_with_its_file_tools_and_the_servers_alone() {
        let dir = TempTree::new();
        let args = args(&brief(), &dir);
        for flag in [
            "--restricted",
            "--strict-mcp-config",
            "--disable-slash-commands",
        ] {
            assert!(args.iter().any(|a| a == flag), "{flag}");
        }
        assert_eq!(after(&args, "--permission-prompts"), ["host"]);
        assert_eq!(after(&args, "--permission-prompt-tool"), ["stdio"]);
        assert_eq!(after(&args, "--tools"), ["Read,Write,Edit,Glob,Grep"]);
        assert_eq!(after(&args, "--model"), ["haiku"]);
        assert_eq!(after(&args, "--effort"), ["high"]);
        let settings = json_at(after(&args, "--settings")[0]);
        let rules = |list: &str| -> Vec<String> {
            serde_json::from_value(settings["permissions"][list].clone()).unwrap()
        };
        let allowed = rules("allow");
        assert!(allowed.contains(&"mcp__concinnity__ask".into()));
        assert!(allowed.contains(&"mcp__concinnity__claim".into()));
        // Every write asks the server.
        assert!(
            allowed.iter().all(|rule| rule.starts_with("mcp__")),
            "{allowed:?}"
        );
        let denied = rules("deny");
        for rule in [
            "Edit(**/.*)",
            "Edit(**/.*/**)",
            "Write(**/.*)",
            "Write(**/.*/**)",
        ] {
            assert!(denied.contains(&rule.into()), "{rule}");
        }
        let system = after(&args, "--append-system-prompt-file")[0];
        assert_eq!(fs::read_to_string(system).unwrap(), "be brief");
        let config = json_at(after(&args, "--mcp-config")[0]);
        let server = &config["mcpServers"][SERVER_NAME];
        assert_eq!(server["url"], "http://127.0.0.1:8777/agent");
        assert_eq!(server["headers"]["Authorization"], "Bearer t0k");
        assert_eq!(server["timeout"], 3_600_000);
    }

    #[test]
    fn the_coordinator_only_reads_and_plans() {
        let dir = TempTree::new();
        let mut brief = brief();
        brief.role = Role::Coordinator;
        let args = args(&brief, &dir);
        assert_eq!(after(&args, "--tools"), ["Read,Glob,Grep"]);
        let settings = json_at(after(&args, "--settings")[0]);
        let allowed: Vec<String> =
            serde_json::from_value(settings["permissions"]["allow"].clone()).unwrap();
        assert_eq!(
            allowed,
            [
                "mcp__concinnity__docs",
                "mcp__concinnity__plan",
                "mcp__concinnity__ask"
            ]
        );
    }

    #[test]
    fn the_token_and_the_brief_stay_off_the_command_line() {
        let dir = TempTree::new();
        let mut brief = brief();
        brief.system = "x".repeat(40_000);
        let args = args(&brief, &dir);
        assert!(!args.iter().any(|a| a.contains("t0k") || a.contains("xxxx")));
        assert!(args.iter().map(String::len).sum::<usize>() < 4096);
        let config = after(&args, "--mcp-config")[0];
        assert!(Path::new(config).starts_with(dir.path()));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(config).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
    }

    #[test]
    fn its_speed_and_thinking_go_in_its_settings() {
        let dir = TempTree::new();
        let mut brief = brief();
        let settings = |brief: &Brief| json_at(after(&args(brief, &dir), "--settings")[0]);
        let unset = settings(&brief);
        assert!(unset["fastMode"].is_null() && unset["alwaysThinkingEnabled"].is_null());
        brief.choice.speed = Some("fast".into());
        brief.choice.thinking = Some(false);
        let set = settings(&brief);
        assert_eq!(set["fastMode"], true);
        assert_eq!(set["alwaysThinkingEnabled"], false);
        brief.choice.speed = Some("default".into());
        assert_eq!(settings(&brief)["fastMode"], false);
    }

    // As Claude Code 2.1.355 answers, cut to three models.
    #[test]
    fn it_offers_the_models_it_lists_and_what_each_takes() {
        let answer = json!({ "models": [
            { "value": "default", "resolvedModel": "claude-opus-5-6",
              "displayName": "Default (recommended)", "supportedEffortLevels": ["low"] },
            { "value": "opus", "resolvedModel": "claude-opus-5-6", "displayName": "Opus 5.6",
              "description": "For complex work", "supportedEffortLevels": ["low", "max"],
              "supportsThinkingOff": false },
            { "value": "claude-opus-5", "resolvedModel": "claude-opus-5",
              "displayName": "Opus 5", "overflow": true, "supportsFastMode": true,
              "supportsThinkingOff": true },
        ] });
        let offers = parse_offers(&answer);
        assert_eq!(offers.default_model.as_deref(), Some("opus"));
        let [opus, older] = &offers.models[..] else {
            panic!("{offers:?}");
        };
        assert_eq!(
            (&*opus.name, &*opus.about),
            ("Opus 5.6", "For complex work")
        );
        let efforts: Vec<&str> = opus.efforts.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(efforts, ["low", "max"]);
        assert!(!opus.older && !opus.thinking && opus.speeds.is_empty());
        assert!(older.older && older.thinking && older.efforts.is_empty());
        assert_eq!(older.speeds[0].id, "fast");

        // An account that cannot use fast mode is offered none.
        let mut barred = answer;
        barred["fast_mode_disabled_reason"] = json!("extra_usage_disabled");
        assert!(parse_offers(&barred).models[1].speeds.is_empty());
        assert_eq!(parse_offers(&Value::Null), Offers::default());
    }

    #[test]
    fn no_model_leaves_the_agents_own() {
        let mut brief = brief();
        brief.choice = Choice::default();
        let dir = TempTree::new();
        let args = args(&brief, &dir);
        assert!(!args.iter().any(|a| a == "--model" || a == "--effort"));
    }
}
