//! A spawned `cn mcp --standalone`, driven over its pipes. It reads
//! settings of its own and is given the suite's home directory, so the person's
//! leave it alone and it leaves theirs, and it shares the GPU lock in that home
//! with this process.

use std::io::{BufRead, BufReader, Lines, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use concinnity_testing::TempTree;
use serde_json::{Value, json};

const BIN: &str = env!("CARGO_BIN_EXE_cn");

/// Open a session in `project`, have it log, and close it, holding every line
/// the server prints to being the reply to the last call. `home` is the
/// server's home directory.
pub(crate) fn drive(project: &Path, home: &Path) -> Result<(), String> {
    // The settings are bound, so they live as long as the server that reads it.
    let Spawned {
        mut child,
        mut client,
        _settings,
    } = Spawned::start(project, home)?;
    let driven = client.session();
    let rest = client.hang_up();
    let status = child.wait().map_err(|e| e.to_string())?;
    driven?;
    if !rest.is_empty() {
        return Err(format!("stdout carried more than replies: {rest:?}"));
    }
    if !status.success() {
        return Err(format!("the server ended with {status}"));
    }
    Ok(())
}

/// A server and its one client.
pub(crate) struct Spawned {
    child: Child,
    client: Client,
    // Holds the server's settings.
    _settings: TempTree,
}

impl Spawned {
    pub(crate) fn start(project: &Path, home: &Path) -> Result<Self, String> {
        let settings = TempTree::new();
        settings.write("settings.json", b"{}");
        let mut child = Command::new(BIN)
            .args(["mcp", "--standalone", "--background", "--settings"])
            .arg(settings.join("settings.json"))
            // Every variable `cn` finds its own folder by, on any platform.
            .envs(["HOME", "USERPROFILE", "XDG_DATA_HOME"].map(|key| (key, home)))
            .current_dir(project)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("cn mcp did not start: {e}"))?;
        let (Some(input), Some(output)) = (child.stdin.take(), child.stdout.take()) else {
            return Err("the server has no pipes".to_string());
        };
        let client = Client {
            input,
            output: BufReader::new(output).lines(),
            sent: 0,
        };
        Ok(Self {
            child,
            client,
            _settings: settings,
        })
    }

    pub(crate) fn open(&mut self) -> Result<(), String> {
        self.client.open()
    }

    /// End the server at once, whatever it has open.
    pub(crate) fn kill(mut self) -> Result<(), String> {
        let killed = self.child.kill().and_then(|()| self.child.wait());
        killed.map(drop).map_err(|e| e.to_string())
    }
}

struct Client {
    input: ChildStdin,
    output: Lines<BufReader<ChildStdout>>,
    sent: u64,
}

impl Client {
    fn session(&mut self) -> Result<(), String> {
        for _ in 0..2 {
            self.open()?;
            self.call("reload-shaders", &json!({}))?;
            self.call("session-step", &json!({ "frames": 5 }))?;
            let closed = self.call("session-close", &json!({}))?;
            if closed["errors"] != json!([]) {
                return Err(format!("the session logged errors: {closed}"));
            }
        }
        Ok(())
    }

    fn open(&mut self) -> Result<(), String> {
        self.call("session-open", &json!({ "file": "assets/app.jsonl" }))
            .map(drop)
    }

    fn call(&mut self, name: &str, arguments: &Value) -> Result<Value, String> {
        self.sent += 1;
        let message = json!({
            "jsonrpc": "2.0",
            "id": self.sent,
            "method": "tools/call",
            "params": { "name": name, "arguments": arguments },
        });
        writeln!(self.input, "{message}").map_err(|e| format!("{name}: {e}"))?;
        let line = match self.output.next() {
            Some(Ok(line)) => line,
            Some(Err(e)) => return Err(format!("{name}: {e}")),
            None => return Err(format!("{name}: the server went away")),
        };
        let reply: Value =
            serde_json::from_str(&line).map_err(|e| format!("{name}: not JSON: {e}: {line}"))?;
        if reply["id"] != self.sent || reply["result"]["isError"] == true {
            return Err(format!("{name}: {reply}"));
        }
        let text = reply["result"]["content"][0]["text"].as_str();
        serde_json::from_str(text.unwrap_or_default()).map_err(|e| format!("{name}: {e}"))
    }

    // Close the server's stdin, and return what it still prints.
    fn hang_up(self) -> Vec<String> {
        drop(self.input);
        self.output.map_while(Result::ok).collect()
    }
}
