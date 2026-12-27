//! Claude Code, driven with `-p` and JSON lines both ways: user messages in, its
//! events out. It runs with the server's tools, and none of the user's
//! settings, plugins or MCP servers. Of its own tools a worker and a fixer have
//! its shell alone, in its sandbox, where the sandbox runs: on macOS, and on
//! Linux with `bubblewrap` and `socat`, never on Windows. The sandbox writes in
//! the project, which is added as a folder it works in, and the system's
//! temporary folders; it reaches no network, and a command it cannot run
//! inside is refused, never run outside. Any other agent has none of its tools.
//!
//! It is started in an empty folder, not in the project, and attaches no files
//! to a message. It would otherwise add to its first request the file an `@`
//! and a path name, and what git says of the folder it is in, neither of which
//! the server could refuse.
//!
//! What it is told at its start goes in files in the run's folder, not on its
//! command line: the token there would show in a process list, and the brief
//! and the rules are too long for one on Windows.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use concinnity_core::math::SaturatingFrom;
use serde_json::{Value, json};

use super::offers::{Level, Model, Offers};
use super::{
    Activity, Adapter, Brief, Done, Launch, Provider, Read, SERVER_NAME, Setup, TOOL_TIME, step,
};
use crate::api::agent::locate::{self, Login};
use crate::api::agent::sandbox::{self, Commands};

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
    sandboxed,
    adapter: |folder| Box::new(Claude::new(folder)),
};

// Whether its sandbox starts here: not on Windows, where it has none, and on
// Linux only where the two tools it runs on do, `bwrap` with no network.
fn sandboxed(_program: &Path) -> bool {
    if cfg!(windows) {
        false
    } else if cfg!(target_os = "linux") {
        let bwrap = [
            "--ro-bind",
            "/",
            "/",
            "--dev",
            "/dev",
            "--unshare-net",
            "true",
        ];
        sandbox::runs(Path::new("bwrap"), &bwrap) && sandbox::runs(Path::new("socat"), &["-V"])
    } else {
        true
    }
}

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

// The result subtype of a turn that went as it should.
const SUCCESS: &str = "success";

// The files a run's agent is started with, in the run's folder.
const MCP_CONFIG: &str = "mcp.json";
const SYSTEM: &str = "system.md";
const SETTINGS: &str = "settings.json";
// The empty folder it is started in.
const EMPTY: &str = "empty";

// Keeps it from adding the files a message names with `@` to its request.
const NO_ATTACHMENTS: (&str, &str) = ("CLAUDE_CODE_DISABLE_ATTACHMENTS", "1");

// Keeps its commands from running on after the call that ran them.
const NO_BACKGROUND: (&str, &str) = ("CLAUDE_CODE_DISABLE_BACKGROUND_TASKS", "1");

// Its shell, the one tool of its own an agent that runs commands has, and on
// Windows, where its sandbox never runs, the other.
const BASH: &str = "Bash";
const POWERSHELL: &str = "PowerShell";

// What it reads the web with, which an agent whose commands are not sandboxed
// has too.
const WEB: [&str; 2] = ["WebSearch", "WebFetch"];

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
                    let name = if name == BASH {
                        "command"
                    } else {
                        server_tool(name).unwrap_or(name)
                    };
                    read.push(Activity::Step(step(name, &block["input"], &self.folder)));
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
        let empty = dir.join(EMPTY);
        fs::create_dir_all(&empty)?;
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
            "--strict-mcp-config",
            // None of its own but those of an agent that runs commands.
            "--tools",
        ]
        .map(OsString::from)
        .into();
        args.push(own_tools(brief.commands.as_ref()).join(",").into());
        // Where its commands write, as one of its own folders, though it
        // starts in another.
        if let Some(commands) = &brief.commands {
            args.push("--add-dir".into());
            args.push(commands.root.clone().into());
        }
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
            env: if brief.commands.is_some() {
                &[NO_ATTACHMENTS, NO_BACKGROUND]
            } else {
                &[NO_ATTACHMENTS]
            },
            folder: Some(empty),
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

    fn read(&mut self, line: &str) -> Read {
        let Ok(line) = serde_json::from_str::<Value>(line) else {
            return Read::default();
        };
        let activities = self.activities(&line);
        let replies = if line["type"] == "result" {
            self.busy = false;
            self.next_turn()
        } else {
            Vec::new()
        };
        Read {
            activities,
            replies,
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

    // What a line it wrote says it did.
    fn activities(&mut self, line: &Value) -> Vec<Activity> {
        match (line["type"].as_str(), line["subtype"].as_str()) {
            (Some("system"), Some("permission_denied")) => {
                let tool = line["tool_name"].as_str().unwrap_or("a tool");
                vec![Activity::Step(format!("Refused {tool}"))]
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

// Its own tools an agent has, as `commands` say: none for one that runs none,
// its shell, and the web when they are not sandboxed.
fn own_tools(commands: Option<&Commands>) -> Vec<&'static str> {
    let Some(commands) = commands else {
        return Vec::new();
    };
    let mut tools = vec![BASH];
    if !commands.sandboxed {
        if cfg!(windows) {
            tools.push(POWERSHELL);
        }
        tools.extend(WEB);
    }
    tools
}

// The settings that hold what it may run, and its sandbox.
fn settings_file(brief: &Brief) -> String {
    let mut allow = allowed(brief.role.tools());
    allow.extend(
        own_tools(brief.commands.as_ref())
            .iter()
            .map(ToString::to_string),
    );
    let mut settings = json!({});
    if brief.commands.as_ref().is_some_and(|c| !c.sandboxed) {
        // Nothing is asked of anyone: its tools are allowed, the rest refused.
        settings["permissions"] = json!({ "defaultMode": "dontAsk" });
        settings["sandbox"] = json!({ "enabled": false });
    }
    if let Some(commands) = brief.commands.as_ref().filter(|c| c.sandboxed) {
        let root = &commands.root;
        let kept: Vec<PathBuf> = commands
            .kept
            .iter()
            .map(|folder| root.join(folder))
            .collect();
        // Nothing is asked of anyone: what is not allowed is refused, a host
        // off the list among it.
        settings["permissions"] = json!({ "defaultMode": "dontAsk" });
        settings["sandbox"] = json!({
            "enabled": true,
            // It ends at its start when the sandbox cannot run, rather than
            // run commands outside it, and never retries one outside.
            "failIfUnavailable": true,
            "allowUnsandboxedCommands": false,
            "autoAllowBashIfSandboxed": true,
            // The project is where it works already; it is named here too,
            // so its writes do not hang on that.
            "filesystem": { "allowWrite": [root], "denyWrite": kept },
            "network": { "allowedDomains": [] },
        });
    }
    settings["permissions"]["allow"] = json!(allow);
    if let Some(speed) = &brief.choice.speed {
        settings["fastMode"] = json!(speed == FAST);
    }
    if let Some(thinking) = brief.choice.thinking {
        settings["alwaysThinkingEnabled"] = json!(thinking);
    }
    settings.to_string()
}

// The server's `tools`, which it runs without asking.
fn allowed(tools: &[&str]) -> Vec<String> {
    tools
        .iter()
        .map(|tool| format!("mcp__{SERVER_NAME}__{tool}"))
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
    const INIT: &str = r#"{"type":"system","subtype":"init","tools":["mcp__concinnity__read"],"apiKeySource":"none","permissionMode":"default"}"#;
    const WRITE: &str = r#"{"type":"assistant","message":{"id":"m1","role":"assistant","content":[{"type":"thinking","thinking":""},{"type":"tool_use","id":"t1","name":"mcp__concinnity__write","input":{"path":"/p/hi.jsonl","content":"[]"}}],"usage":{"input_tokens":2,"cache_creation_input_tokens":4620,"cache_read_input_tokens":4534,"output_tokens":17}}}"#;
    const SAID: &str = r#"{"type":"assistant","message":{"id":"m3","role":"assistant","content":[{"type":"text","text":"Added a lamp.\n"}],"usage":{"input_tokens":2,"cache_creation_input_tokens":148,"cache_read_input_tokens":9154,"output_tokens":4}}}"#;
    const DOCS: &str = r#"{"type":"assistant","message":{"id":"m1","role":"assistant","usage":{"input_tokens":2,"cache_creation_input_tokens":4620,"cache_read_input_tokens":4534,"output_tokens":17},"content":[{"type":"tool_use","id":"t2","name":"mcp__concinnity__docs","input":{"topics":["PointLight"]}}]}}"#;
    const DENIED: &str = r#"{"type":"system","subtype":"permission_denied","tool_name":"Write","tool_use_id":"t3","decision_reason":"no approval surface"}"#;
    const RESULT: &str = r#"{"type":"result","subtype":"success","is_error":false,"num_turns":2,"result":"done","modelUsage":{"claude-haiku-5-5":{"inputTokens":4,"outputTokens":83,"cacheReadInputTokens":13688,"cacheCreationInputTokens":4768}}}"#;
    const LIMITED: &str = r#"{"type":"rate_limit_event","rate_limit_info":{"status":"rejected"}}"#;
    const ALLOWED: &str = r#"{"type":"rate_limit_event","rate_limit_info":{"status":"allowed"}}"#;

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
            commands: None,
        }
    }

    fn commands() -> Commands {
        Commands {
            root: PathBuf::from("/work/p"),
            kept: vec![".git".into(), ".concinnity/archive".into()],
            sandboxed: true,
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
        assert_eq!(
            claude.read(LIMITED).activities,
            [Activity::Step("Usage limit reached".into())]
        );
        assert!(claude.read(ALLOWED).activities.is_empty());
        assert!(claude.read("not json").activities.is_empty());
        assert!(claude.read(r#"{"type":"user"}"#).activities.is_empty());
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
    fn it_runs_restricted_with_the_servers_tools_alone() {
        let dir = TempTree::new();
        let args = args(&brief(), &dir);
        for flag in [
            "--restricted",
            "--strict-mcp-config",
            "--disable-slash-commands",
        ] {
            assert!(args.iter().any(|a| a == flag), "{flag}");
        }
        assert_eq!(after(&args, "--tools"), [""]);
        assert_eq!(after(&args, "--model"), ["haiku"]);
        assert_eq!(after(&args, "--effort"), ["high"]);
        let settings = json_at(after(&args, "--settings")[0]);
        let allowed: Vec<String> =
            serde_json::from_value(settings["permissions"]["allow"].clone()).unwrap();
        assert!(allowed.contains(&"mcp__concinnity__check".into()));
        assert!(
            allowed.iter().all(|rule| rule.starts_with("mcp__")),
            "{allowed:?}"
        );
        // A worker that runs no commands has no sandbox, as it needs none.
        assert!(settings["sandbox"].is_null() && !args.iter().any(|a| a == "--add-dir"));
        let system = after(&args, "--append-system-prompt-file")[0];
        assert_eq!(fs::read_to_string(system).unwrap(), "be brief");
        let config = json_at(after(&args, "--mcp-config")[0]);
        let server = &config["mcpServers"][SERVER_NAME];
        assert_eq!(server["url"], "http://127.0.0.1:8777/agent");
        assert_eq!(server["headers"]["Authorization"], "Bearer t0k");
        assert_eq!(server["timeout"], 3_600_000);
    }

    // A message naming a file with `@` would otherwise show it to the agent.
    #[test]
    fn it_starts_in_an_empty_folder_and_attaches_no_files() {
        let dir = TempTree::new();
        let launch = claude().start(&brief(), dir.path()).unwrap();
        let folder = launch.folder.unwrap();
        assert!(folder.starts_with(dir.path()));
        assert_eq!(fs::read_dir(folder).unwrap().count(), 0);
        assert_eq!(launch.env, [("CLAUDE_CODE_DISABLE_ATTACHMENTS", "1")]);
    }

    #[test]
    fn the_coordinator_and_the_planner_only_read_and_send_on() {
        let dir = TempTree::new();
        let allowed = |role| -> Vec<String> {
            let mut brief = brief();
            brief.role = role;
            let args = args(&brief, &dir);
            let settings = json_at(after(&args, "--settings")[0]);
            serde_json::from_value(settings["permissions"]["allow"].clone()).unwrap()
        };
        let tools = |names: &[&str]| -> Vec<String> {
            names
                .iter()
                .map(|name| format!("mcp__concinnity__{name}"))
                .collect()
        };
        assert_eq!(
            allowed(Role::Planner),
            tools(&["docs", "plan", "ask", "read", "find", "search"])
        );
        assert_eq!(
            allowed(Role::Coordinator),
            tools(&[
                "docs",
                "reply",
                "fix",
                "to_planner",
                "ask",
                "read",
                "find",
                "search"
            ])
        );
    }

    // Its shell, in a sandbox that writes in the project and refuses all else
    // without asking: no host, no write outside, no command outside it.
    #[test]
    fn a_worker_that_runs_commands_has_its_shell_in_its_sandbox() {
        let dir = TempTree::new();
        let mut brief = brief();
        brief.commands = Some(commands());
        let launch = claude().start(&brief, dir.path()).unwrap();
        assert_eq!(launch.env, [NO_ATTACHMENTS, NO_BACKGROUND]);
        let args = args(&brief, &dir);
        assert_eq!(after(&args, "--tools"), ["Bash"]);
        assert_eq!(after(&args, "--add-dir"), ["/work/p"]);
        let settings = json_at(after(&args, "--settings")[0]);
        assert_eq!(settings["permissions"]["defaultMode"], "dontAsk");
        let allowed = settings["permissions"]["allow"].as_array().unwrap();
        assert!(
            allowed.contains(&json!("Bash")) && allowed.contains(&json!("mcp__concinnity__write"))
        );
        assert_eq!(
            settings["sandbox"],
            json!({
                "enabled": true,
                "failIfUnavailable": true,
                "allowUnsandboxedCommands": false,
                "autoAllowBashIfSandboxed": true,
                "filesystem": {
                    "allowWrite": ["/work/p"],
                    "denyWrite": [
                        Path::new("/work/p").join(".git"),
                        Path::new("/work/p").join(".concinnity/archive"),
                    ],
                },
                "network": { "allowedDomains": [] },
            })
        );
    }

    // With the sandbox turned off: its shell, on Windows its other, and the
    // web, none asked about, and its sandbox off whatever else would say.
    #[test]
    fn a_worker_whose_commands_are_not_sandboxed_has_the_web_and_no_sandbox() {
        let dir = TempTree::new();
        let mut brief = brief();
        brief.commands = Some(Commands {
            sandboxed: false,
            ..commands()
        });
        let args = args(&brief, &dir);
        let tools: &[&str] = if cfg!(windows) {
            &["Bash,PowerShell,WebSearch,WebFetch"]
        } else {
            &["Bash,WebSearch,WebFetch"]
        };
        assert_eq!(after(&args, "--tools"), tools);
        let settings = json_at(after(&args, "--settings")[0]);
        assert_eq!(settings["permissions"]["defaultMode"], "dontAsk");
        assert_eq!(settings["sandbox"], json!({ "enabled": false }));
        let allowed = settings["permissions"]["allow"].as_array().unwrap();
        for tool in tools[0].split(',').chain(["mcp__concinnity__write"]) {
            assert!(allowed.contains(&json!(tool)), "{tool}: {allowed:?}");
        }
    }

    #[test]
    fn its_sandbox_is_never_looked_for_on_windows() {
        if cfg!(windows) {
            assert!(!sandboxed(Path::new("claude")));
        }
        if cfg!(target_os = "macos") {
            assert!(sandboxed(Path::new("claude")));
        }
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
