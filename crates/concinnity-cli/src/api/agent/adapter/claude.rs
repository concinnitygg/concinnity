//! Claude Code, driven with `-p` and JSON lines both ways: user messages in, its
//! events out. It runs with its file tools alone, confined to the project, no
//! permission prompts, none of the user's settings, plugins or MCP servers,
//! and only the server's tools beside its own.
//!
//! What it is told at its start goes in files in the run's folder, not on its
//! command line: the token there would show in a process list, and the brief
//! and the rules are too long for one on Windows.

use std::ffi::OsString;
use std::io;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use super::{Activity, Adapter, Brief, SERVER_NAME, step};
use crate::api::agent::scope::PROTECTED;

// The result subtype of a turn that went as it should.
const SUCCESS: &str = "success";

// The files a run's agent is started with, in the run's folder.
const MCP_CONFIG: &str = "mcp.json";
const SYSTEM: &str = "system.md";
const SETTINGS: &str = "settings.json";

/// Claude Code's adapter, for a run in `folder`.
pub(in crate::api::agent) struct Claude {
    folder: PathBuf,
    // Whether its spend is an estimate, as under a subscription login.
    estimate: bool,
}

impl Claude {
    pub(in crate::api::agent) fn new(folder: &Path) -> Self {
        Self {
            folder: folder.to_path_buf(),
            estimate: false,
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
                    let tool = server_tool(name).unwrap_or(name);
                    let input = &block["input"];
                    // A write is the run's once the server lets it be made.
                    read.push(Activity::Step(step(tool, input, &self.folder)));
                }
                _ => {}
            }
        }
        read
    }

    // A turn's `result` line: what it cost, and how it ended.
    fn result(&self, line: &Value) -> Vec<Activity> {
        let mut read = Vec::new();
        if let Some(usd) = line["total_cost_usd"].as_f64() {
            read.push(Activity::Spend {
                usd,
                estimate: self.estimate,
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
    fn args(&self, brief: &Brief, dir: &Path) -> io::Result<Vec<OsString>> {
        let mcp = dir.join(MCP_CONFIG);
        write_private(&mcp, &mcp_config(&brief.tools_url, &brief.token))?;
        let system = dir.join(SYSTEM);
        write_private(&system, &brief.system)?;
        let settings = dir.join(SETTINGS);
        write_private(&settings, &permissions(brief.role.tools()))?;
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
        args.push(brief.role.builtins().join(",").into());
        // `--restricted` ignores the user's settings, not these.
        for (flag, file) in [
            ("--mcp-config", mcp),
            ("--append-system-prompt-file", system),
            ("--settings", settings),
        ] {
            args.push(flag.into());
            args.push(file.into());
        }
        args.push("--max-budget-usd".into());
        // In whole cents, rounded down, so the cap never passes what is left.
        args.push(format!("{:.2}", (brief.budget_usd * 100.0).floor() / 100.0).into());
        if let Some(model) = &brief.model {
            args.push("--model".into());
            args.push(model.into());
        }
        Ok(args)
    }

    fn message(&self, text: &str) -> String {
        json!({
            "type": "user",
            "message": { "role": "user", "content": text },
        })
        .to_string()
    }

    fn permit(&self, request: &str, input: &Value, refusal: Option<&str>) -> String {
        let answer = match refusal {
            None => json!({ "behavior": "allow", "updatedInput": input }),
            Some(why) => json!({ "behavior": "deny", "message": why }),
        };
        json!({
            "type": "control_response",
            "response": { "subtype": "success", "request_id": request, "response": answer },
        })
        .to_string()
    }

    fn read(&mut self, line: &str) -> Vec<Activity> {
        let Ok(line) = serde_json::from_str::<Value>(line) else {
            return Vec::new();
        };
        match (line["type"].as_str(), line["subtype"].as_str()) {
            (Some("control_request"), _) => {
                let request = &line["request"];
                match (request["subtype"].as_str(), line["request_id"].as_str()) {
                    (Some("can_use_tool"), Some(id)) => vec![Activity::Permit {
                        request: id.to_string(),
                        tool: request["tool_name"]
                            .as_str()
                            .unwrap_or_default()
                            .to_string(),
                        input: request["input"].clone(),
                    }],
                    _ => Vec::new(),
                }
            }
            (Some("system"), Some("init")) => {
                self.estimate = line["apiKeySource"] == "none";
                Vec::new()
            }
            (Some("system"), Some("permission_denied")) => {
                let tool = line["tool_name"].as_str().unwrap_or("a tool");
                vec![Activity::Step(format!("Refused {tool}"))]
            }
            (Some("assistant"), _) => line["message"]["content"]
                .as_array()
                .map_or_else(Vec::new, |content| self.content(content)),
            (Some("result"), _) => self.result(&line),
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
fn permissions(tools: &[&str]) -> String {
    json!({ "permissions": { "allow": allowed(tools), "deny": denied() } }).to_string()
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

// Writes refused whatever else allows them: what the cook and a run write,
// and hidden entries, such as `.git` and the tools' own folders, which the
// journal does not note. Claude Code 2.1.347 refused each of these, `Write`
// included, in a probe. It also refused a write through a symlink that leads
// out of the project, which the journal does not follow either.
fn denied() -> Vec<String> {
    let hidden = ["**/.*", "**/.*/**"].map(str::to_string);
    let protected = PROTECTED
        .iter()
        .flat_map(|name| [(*name).to_string(), format!("{name}/**")]);
    hidden
        .into_iter()
        .chain(protected)
        .flat_map(|path| [format!("Edit({path})"), format!("Write({path})")])
        .collect()
}

// Why a turn whose result is `subtype` failed.
fn turn_error(subtype: &str, line: &Value) -> String {
    match subtype {
        "error_max_budget_usd" => "the prompt reached its budget".to_string(),
        "error_max_turns" => "the agent took too many turns".to_string(),
        _ => line["result"]
            .as_str()
            .filter(|text| !text.trim().is_empty())
            .map_or_else(|| format!("the agent failed ({subtype})"), str::to_string),
    }
}

#[cfg(test)]
mod tests {

    use std::fs;

    use concinnity_testing::TempTree;

    use super::*;
    use crate::api::agent::tools::Role;

    // Lines as Claude Code 2.1.347 wrote them, trimmed to the fields read.
    const INIT: &str = r#"{"type":"system","subtype":"init","tools":["Edit","Glob","Grep","Read","Write"],"apiKeySource":"none","permissionMode":"default"}"#;
    const WRITE: &str = r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"thinking","thinking":""},{"type":"tool_use","id":"t1","name":"Write","input":{"file_path":"/p/hi.jsonl","content":"[]"}}]}}"#;
    const SAID: &str = r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"Added a lamp.\n"}]}}"#;
    const DOCS: &str = r#"{"type":"assistant","message":{"role":"assistant","content":[{"type":"tool_use","id":"t2","name":"mcp__concinnity__docs","input":{"topics":["PointLight"]}}]}}"#;
    const DENIED: &str = r#"{"type":"system","subtype":"permission_denied","tool_name":"Write","tool_use_id":"t3","decision_reason":"no approval surface"}"#;
    const RESULT: &str = r#"{"type":"result","subtype":"success","is_error":false,"total_cost_usd":0.0008883,"num_turns":2,"result":"done"}"#;
    const BUDGET: &str = r#"{"type":"result","subtype":"error_max_budget_usd","is_error":true,"total_cost_usd":0.21}"#;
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
            budget_usd: 0.5,
            model: Some("haiku".into()),
        }
    }

    #[test]
    fn a_turn_reads_as_steps_text_spend_and_its_end() {
        let mut claude = claude();
        let read: Vec<Activity> = [INIT, WRITE, DOCS, SAID, RESULT]
            .iter()
            .flat_map(|line| claude.read(line))
            .collect();
        assert_eq!(
            read,
            [
                Activity::Step("Writing hi.jsonl".into()),
                Activity::Step("Reading the docs for PointLight".into()),
                Activity::Said("Added a lamp.".into()),
                Activity::Spend {
                    usd: 0.000_888_3,
                    estimate: true
                },
                Activity::TurnEnded { error: None },
            ]
        );
    }

    #[test]
    fn a_turn_over_budget_ends_with_why() {
        let read = claude().read(BUDGET);
        assert_eq!(
            read.last(),
            Some(&Activity::TurnEnded {
                error: Some("the prompt reached its budget".into())
            })
        );
    }

    #[test]
    fn a_refusal_and_a_usage_limit_are_steps_and_the_rest_is_quiet() {
        let mut claude = claude();
        assert_eq!(
            claude.read(DENIED),
            [Activity::Step("Refused Write".into())]
        );
        assert_eq!(
            claude.read(LIMITED),
            [Activity::Step("Usage limit reached".into())]
        );
        assert!(claude.read(ALLOWED).is_empty());
        assert!(claude.read("not json").is_empty());
        assert!(claude.read(r#"{"type":"user"}"#).is_empty());
    }

    #[test]
    fn a_write_no_rule_allows_is_asked_and_answered() {
        let read = claude().read(ASKS);
        let input = json!({ "file_path": "/p/a.jsonl", "content": "[]\n" });
        assert_eq!(
            read,
            [Activity::Permit {
                request: "r1".into(),
                tool: "Write".into(),
                input: input.clone(),
            }]
        );
        let allowed: Value = serde_json::from_str(&claude().permit("r1", &input, None)).unwrap();
        assert_eq!(allowed["type"], "control_response");
        assert_eq!(allowed["response"]["request_id"], "r1");
        assert_eq!(allowed["response"]["response"]["behavior"], "allow");
        assert_eq!(allowed["response"]["response"]["updatedInput"], input);
        let denied: Value =
            serde_json::from_str(&claude().permit("r1", &input, Some("not yours"))).unwrap();
        assert_eq!(denied["response"]["response"]["behavior"], "deny");
        assert_eq!(denied["response"]["response"]["message"], "not yours");
        let other =
            r#"{"type":"control_request","request_id":"r2","request":{"subtype":"interrupt"}}"#;
        assert!(claude().read(other).is_empty());
    }

    #[test]
    fn a_message_is_a_user_line() {
        let line: Value = serde_json::from_str(&claude().message("go")).unwrap();
        assert_eq!(line["type"], "user");
        assert_eq!(line["message"]["content"], "go");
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
            .args(brief, dir.path())
            .unwrap()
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
        assert_eq!(after(&args, "--max-budget-usd"), ["0.50"]);
        assert_eq!(after(&args, "--model"), ["haiku"]);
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
            "Edit(data/**)",
            "Write(data/**)",
            "Edit(cook-lock.json)",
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
    fn no_model_leaves_the_agents_own() {
        let mut brief = brief();
        brief.model = None;
        let dir = TempTree::new();
        assert!(!args(&brief, &dir).iter().any(|a| a == "--model"));
    }
}
