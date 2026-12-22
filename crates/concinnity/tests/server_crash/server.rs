//! A real `cn serve` in a scenario's project, called as its page calls it.

use std::io::{BufRead, BufReader, Lines};
use std::process::{Child, ChildStdout, Command, Stdio};

use serde_json::{Value, json};

use super::server_support::{homed, post, served};
use super::stage::Stage;

/// A `cn` to run in the stage's project, with the stage's home directory for
/// its own.
pub(crate) fn cn(stage: &Stage) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_cn"));
    command
        .envs(homed(&stage.home()))
        .current_dir(stage.project());
    command
}

/// A running server.
pub(crate) struct Server {
    process: Killed,
    address: String,
    // The header that admits its page.
    admits: String,
    // The project's folder.
    folder: String,
    // Kept open, as the server may print more.
    _printed: Lines<BufReader<ChildStdout>>,
}

// The server's process, killed when it is dropped: `SIGKILL` on Unix and
// `TerminateProcess` on Windows, either of which ends it where it stands, with
// nothing of its own run. The agents it started end with it, by its own guard
// or as their input closes.
struct Killed(Child);

impl Drop for Killed {
    fn drop(&mut self) {
        self.0.kill().expect("the server is killed");
        self.0.wait().expect("the server ended");
    }
}

impl Server {
    /// Start one on any free port.
    pub(crate) fn start(stage: &Stage) -> Result<Self, String> {
        let log = stage.server_log().map_err(|e| format!("its log: {e}"))?;
        let mut child = cn(stage)
            .args(["serve", "--port", "0"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(log)
            .spawn()
            .map_err(|e| format!("cn serve did not start: {e}"))?;
        let output = child.stdout.take();
        let process = Killed(child);
        let mut printed = BufReader::new(output.ok_or("the server has no output")?).lines();
        let (address, token) = served(printed.by_ref().map_while(Result::ok))?;
        Ok(Self {
            process,
            address,
            admits: format!("Authorization: Bearer {token}\r\nContent-Type: application/json\r\n"),
            folder: stage.project().to_string_lossy().into_owned(),
            _printed: printed,
        })
    }

    /// End it at once, in the middle of whatever it does, and wait until it is
    /// gone.
    pub(crate) fn kill(self) {
        drop(self.process);
    }

    /// Call the page's `method` about the project, with `params` beside it.
    ///
    /// # Errors
    ///
    /// What the server refused it with, or why it did not answer.
    pub(crate) fn call(&self, method: &str, mut params: Value) -> Result<Value, String> {
        params["folder"] = json!(self.folder);
        let call = json!({ "jsonrpc": "2.0", "id": 1, "method": method, "params": params });
        let answer = post(&self.address, "/api", &self.admits, &call.to_string())
            .map_err(|e| format!("{method}: {e}"))?;
        let (_, body) = answer.split_once("\r\n\r\n").unwrap_or_default();
        let mut body: Value =
            serde_json::from_str(body).map_err(|e| format!("{method}: {e}: {answer}"))?;
        match body["error"]["message"].as_str() {
            Some(why) => Err(why.to_string()),
            None => Ok(body["result"].take()),
        }
    }

    /// The prompt `run` as the page is shown it, and whether it still runs.
    pub(crate) fn prompt(&self, run: &str) -> Result<(Value, bool), String> {
        let mut status = self.call("agent/status", json!({}))?;
        if status["live"]["id"] == run {
            return Ok((status["live"].take(), true));
        }
        let kept = status["runs"].as_array_mut().into_iter().flatten();
        kept.into_iter()
            .find(|kept| kept["id"] == run)
            .map(|kept| (kept.take(), false))
            .ok_or_else(|| "the prompt is not listed".to_string())
    }
}
