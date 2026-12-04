//! The editor running in its own process, and the debug verbs it answers.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};

const BIN: &str = env!("CARGO_BIN_EXE_concinnity");
const LAYER_PATH: &str = "VK_ADD_LAYER_PATH";

// Ports the debug server may take. They sit below every platform's ephemeral
// range, so no `bind(:0)` elsewhere is handed one.
const PORT_CANDIDATES: [u16; 4] = [28480, 28481, 28482, 28483];
// How long the app may take to cook the world and draw, and to exit once told.
const STARTUP: Duration = Duration::from_secs(600);
const EXIT: Duration = Duration::from_secs(60);
// How long a few frames may take to draw after a step that rebuilds passes.
const STEP: Duration = Duration::from_secs(120);
const POLL: Duration = Duration::from_millis(200);
// Time a single verb may take to answer.
const REPLY: Duration = Duration::from_secs(120);
// How much of the app's output a failure carries.
const LOG_TAIL: usize = 8 * 1024;
// What the app prints when this host has no window platform or no usable GPU,
// the two reasons the test skips rather than fails.
const NO_RENDERER: [&str; 2] = ["no window platform", "no usable GPU was found"];
// The level an error is logged at, and how the app tags a message from the
// Vulkan validation layer, on in a debug build.
const ERROR_LEVEL: &str = "ERROR ";
const VULKAN_MESSAGE: &str = "[Vulkan] ";

/// A verb's answer: its reply object, or the refusal text.
pub(crate) type Reply = Result<Value, String>;

/// How the app stopped before drawing.
pub(crate) enum Startup {
    /// It could not open a window or a renderer on this host.
    NoRenderer(String),
    /// It failed for any other reason.
    Failed(String),
}

/// The editor over one world, killed if the test leaves without shutting it
/// down.
pub(crate) struct App {
    child: Child,
    port: u16,
    log: Log,
}

// What the app writes to stdout, where it logs, and to stderr, line by line
// as it is written so a full pipe never blocks the app.
struct Log {
    text: Arc<Mutex<String>>,
    readers: Vec<JoinHandle<()>>,
}

impl Log {
    fn capture(child: &mut Child) -> Self {
        let text = Arc::new(Mutex::new(String::new()));
        let stdout = child.stdout.take().map(|pipe| read_lines(pipe, &text));
        let stderr = child.stderr.take().map(|pipe| read_lines(pipe, &text));
        Self {
            text,
            readers: stdout.into_iter().chain(stderr).collect(),
        }
    }

    // Everything written, once the app has exited and the pipes closed.
    fn finish(&mut self) -> String {
        for reader in self.readers.drain(..) {
            // A reader that panicked has already kept what it read.
            reader.join().ok();
        }
        self.text
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

// Append each whole line `pipe` carries to `text` until it closes, so lines
// from two pipes never interleave mid-line.
fn read_lines(pipe: impl Read + Send + 'static, text: &Arc<Mutex<String>>) -> JoinHandle<()> {
    let text = Arc::clone(text);
    std::thread::spawn(move || {
        let mut pipe = BufReader::new(pipe);
        let mut line = Vec::new();
        while let Ok(1..) = pipe.read_until(b'\n', &mut line) {
            let mut text = text.lock().unwrap_or_else(PoisonError::into_inner);
            text.push_str(&String::from_utf8_lossy(&line));
            line.clear();
        }
    })
}

// How one launch on one port went.
enum Launch {
    Up(App),
    // Something else holds the port, so the app could not serve on it.
    PortTaken,
}

impl App {
    /// Start the editor on `world` in `project` with its debug server on, and
    /// return once it has drawn `frames` frames and answers as the app whose
    /// world declares the asset `marker`.
    pub(crate) fn start(
        project: &Path,
        world: &str,
        frames: u64,
        marker: &str,
    ) -> Result<Self, Startup> {
        for port in PORT_CANDIDATES {
            if TcpListener::bind((Ipv4Addr::LOCALHOST, port)).is_err() {
                continue;
            }
            if let Launch::Up(app) = Self::launch(project, world, port, frames, marker)? {
                return Ok(app);
            }
        }
        Err(Startup::Failed("no free debug port".into()))
    }

    fn launch(
        project: &Path,
        world: &str,
        port: u16,
        frames: u64,
        marker: &str,
    ) -> Result<Launch, Startup> {
        let mut command = Command::new(BIN);
        command
            .args(["edit", "-f", world, "--debug-port", &port.to_string()])
            .current_dir(project);
        // The project sits outside the checkout, so name the checkout's vendored layer.
        let vendor = concinnity_testing::vendor_dir();
        #[expect(
            clippy::disallowed_methods,
            reason = "the Vulkan loader reads its layer search path only from the environment"
        )]
        let existing = std::env::var_os(LAYER_PATH);
        if let Some(path) = concinnity::dev::vendored_layer_path(&vendor, existing.as_deref()) {
            command.env(LAYER_PATH, path);
        }
        let mut child = command
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| Startup::Failed(format!("spawn {BIN}: {e}")))?;
        let log = Log::capture(&mut child);
        let mut app = Self { child, port, log };
        let deadline = Instant::now() + STARTUP;
        while Instant::now() < deadline {
            if let Some(status) = app
                .child
                .try_wait()
                .map_err(|e| Startup::Failed(e.to_string()))?
            {
                return app.stopped_before_drawing(status);
            }
            if app.frame().is_ok_and(|frame| frame >= frames) && app.declares(marker) {
                return Ok(Launch::Up(app));
            }
            std::thread::sleep(POLL);
        }
        Err(Startup::Failed(
            app.with_log(&format!("drew no frames within {STARTUP:?}")),
        ))
    }

    // Whether the app answering on this port runs the world declaring `marker`.
    fn declares(&self, marker: &str) -> bool {
        self.call("names", &json!({})).is_ok_and(|reply| {
            reply["names"]
                .as_array()
                .is_some_and(|names| names.iter().any(|name| name == marker))
        })
    }

    // An app that stopped before drawing lost its port to another listener,
    // found no window platform or GPU on this host, or failed.
    fn stopped_before_drawing(&mut self, status: ExitStatus) -> Result<Launch, Startup> {
        if self.call("ping", &json!({})).is_ok() {
            return Ok(Launch::PortTaken);
        }
        let output = self.log.finish();
        let message = format!("exited with {status} before drawing:\n{output}");
        if NO_RENDERER.iter().any(|reason| output.contains(reason)) {
            Err(Startup::NoRenderer(message))
        } else {
            Err(Startup::Failed(message))
        }
    }

    /// `message`, followed by the end of what the app wrote.
    pub(crate) fn with_log(&self, message: &str) -> String {
        let text = self.log.text.lock().unwrap_or_else(PoisonError::into_inner);
        let start = text.len().saturating_sub(LOG_TAIL);
        let start = (start..text.len())
            .find(|&i| text.is_char_boundary(i))
            .unwrap_or(text.len());
        format!("{message}\n--- app output (tail) ---\n{}", &text[start..])
    }

    /// The frame the app last reported.
    pub(crate) fn frame(&self) -> Result<u64, String> {
        self.call("state", &json!({})).map(|s| frame_of(&s))
    }

    /// Let `count` more frames draw, failing when the app stops answering or
    /// stops drawing.
    pub(crate) fn settle(&self, count: u64) -> Result<(), String> {
        let target = self.frame()? + count;
        let deadline = Instant::now() + STEP;
        while self.frame()? < target {
            if Instant::now() >= deadline {
                return Err(format!("frames stopped short of {target} for {STEP:?}"));
            }
            std::thread::sleep(POLL);
        }
        Ok(())
    }

    /// Wait until no requested reload is still to land.
    pub(crate) fn until_reloaded(&self) -> Result<(), String> {
        let deadline = Instant::now() + STEP;
        while self.call("state", &json!({}))?["reloading"] != false {
            if Instant::now() >= deadline {
                return Err(format!("a reload was still landing after {STEP:?}"));
            }
            std::thread::sleep(POLL);
        }
        Ok(())
    }

    /// Every verb the app serves, from its own `tools/list`.
    pub(crate) fn verbs(&self) -> Result<Vec<Value>, String> {
        let reply = self.rpc("tools/list", &json!({}))?;
        reply["result"]["tools"]
            .as_array()
            .filter(|tools| !tools.is_empty())
            .cloned()
            .ok_or_else(|| format!("tools/list listed no verbs: {reply}"))
    }

    /// Call verb `name` with `arguments`.
    pub(crate) fn call(&self, name: &str, arguments: &Value) -> Reply {
        let reply = self.rpc("tools/call", &json!({"name": name, "arguments": arguments}))?;
        let result = &reply["result"];
        let text = result["content"][0]["text"].as_str().unwrap_or_default();
        if result["isError"].as_bool().unwrap_or(false) {
            return Err(format!("{name} {arguments}: {text}"));
        }
        serde_json::from_str(text).map_err(|e| format!("{name}: unreadable reply {text}: {e}"))
    }

    fn rpc(&self, method: &str, params: &Value) -> Reply {
        let body =
            json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
        let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, self.port));
        let mut stream = TcpStream::connect_timeout(&addr, POLL)
            .map_err(|e| format!("{method}: connect: {e}"))?;
        stream
            .set_read_timeout(Some(REPLY))
            .map_err(|e| e.to_string())?;
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .map_err(|e| format!("{method}: send: {e}"))?;
        let mut response = String::new();
        stream
            .read_to_string(&mut response)
            .map_err(|e| format!("{method}: reply: {e}"))?;
        let (_, body) = response
            .split_once("\r\n\r\n")
            .ok_or_else(|| format!("{method}: no header block"))?;
        serde_json::from_str(body).map_err(|e| format!("{method}: {e}"))
    }

    /// Ask the app to shut down, and fail unless it exits cleanly in time.
    /// Returns everything it wrote.
    pub(crate) fn shut_down(mut self) -> Result<String, String> {
        // An app that stopped by itself, as after a device loss, has no
        // server left to ask, so a failed call is reported as that exit.
        let exited = match self.exited_by_itself() {
            Some(early) => Err(early),
            None => match self.call("shutdown", &json!({})) {
                Ok(_) => self.wait_for_exit(),
                Err(e) => Err(self.exited_by_itself().unwrap_or(e)),
            },
        };
        match exited {
            Ok(status) if status.success() => Ok(self.log.finish()),
            Ok(status) => Err(self.with_log(&format!("the app exited with {status}"))),
            Err(e) => Err(self.with_log(&e)),
        }
    }

    fn exited_by_itself(&mut self) -> Option<String> {
        let status = self.child.try_wait().ok()??;
        Some(format!("the app had already exited with {status}"))
    }

    fn wait_for_exit(&mut self) -> Result<ExitStatus, String> {
        let deadline = Instant::now() + EXIT;
        loop {
            if let Some(status) = self.child.try_wait().map_err(|e| e.to_string())? {
                return Ok(status);
            }
            if Instant::now() >= deadline {
                return Err(format!("still running {EXIT:?} after shutdown"));
            }
            std::thread::sleep(POLL);
        }
    }
}

impl Drop for App {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(None)) {
            // Best effort: an app that cannot be killed has already exited.
            self.child.kill().ok();
            self.child.wait().ok();
        }
    }
}

/// The names of `verb`'s choices for `param`, from its schema.
pub(crate) fn choices(verb: &Value, param: &str) -> Vec<String> {
    verb["inputSchema"]["properties"][param]["enum"]
        .as_array()
        .map_or_else(Vec::new, |values| {
            values
                .iter()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect()
        })
}

/// The errors the app logged in `log`, one per distinct message in the order
/// first seen. A Vulkan validation message counts by its message id.
pub(crate) fn logged_errors(log: &str) -> Vec<LoggedError> {
    let mut errors: Vec<LoggedError> = Vec::new();
    for line in log.lines() {
        let line = without_color(line);
        let Some(message) = error_message(&line) else {
            continue;
        };
        let (key, message) = message
            .strip_prefix(VULKAN_MESSAGE)
            .and_then(|tagged| tagged.strip_prefix('['))
            .and_then(|tagged| tagged.split_once("] "))
            .unwrap_or((message, message));
        match errors.iter_mut().find(|e| e.key == key) {
            Some(seen) => seen.count += 1,
            None => errors.push(LoggedError {
                key: key.to_owned(),
                message: message.to_owned(),
                count: 1,
            }),
        }
    }
    errors
}

// The message of a line logged at the error level, past its target. The level
// comes first, or after the timestamp.
fn error_message(line: &str) -> Option<&str> {
    let at = line.find(ERROR_LEVEL)?;
    let before = &line[..at];
    if !(before.is_empty() || (before.ends_with(' ') && !before.trim_end().contains(' '))) {
        return None;
    }
    let rest = &line[at + ERROR_LEVEL.len()..];
    Some(rest.split_once(": ").map_or(rest, |(_, message)| message))
}

// `line` without the terminal color escapes the log may carry.
fn without_color(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            chars.by_ref().find(|&c| c == 'm');
        } else {
            out.push(c);
        }
    }
    out
}

/// One distinct error the app logged.
#[derive(Debug, PartialEq)]
pub(crate) struct LoggedError {
    /// The validation message id, or the message itself.
    pub key: String,
    pub message: String,
    pub count: usize,
}

/// Whether `verb` can be called with no arguments.
pub(crate) fn takes_no_arguments(verb: &Value) -> bool {
    verb["inputSchema"]["required"]
        .as_array()
        .is_none_or(Vec::is_empty)
}

fn frame_of(state: &Value) -> u64 {
    state["frame"].as_u64().unwrap_or(0)
}

/// A JSON object of `pairs`.
pub(crate) fn args(pairs: &[(&str, &str)]) -> Value {
    Value::Object(
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), Value::String((*v).to_owned())))
            .collect::<Map<_, _>>(),
    )
}

#[cfg(test)]
mod tests {
    use super::{LoggedError, logged_errors};

    #[test]
    fn logged_errors_group_by_message_in_first_seen_order() {
        let log = "\
INFO bootstrap: vulkan validation layer: enabled
ERROR bootstrap: [Vulkan] [VUID-update] set 0x1 is in use
The Vulkan spec states: a set in use must not be updated
WARN bootstrap: [Vulkan] [BestPractices-draw] slow path
2026-12-02T23:41:04Z \u{1b}[31mERROR\u{1b}[0m stages: D3D12 resize failed: out of slots
ERROR bootstrap: [Vulkan] [VUID-update] set 0x2 is in use
INFO stages: a pass named ERROR_RECOVERY: idle
INFO stages: the ERROR count is 0
ERROR stages: D3D12 resize failed: out of slots
";
        let error = |key: &str, message: &str, count| LoggedError {
            key: key.to_owned(),
            message: message.to_owned(),
            count,
        };
        assert_eq!(
            logged_errors(log),
            [
                error("VUID-update", "set 0x1 is in use", 2),
                error(
                    "D3D12 resize failed: out of slots",
                    "D3D12 resize failed: out of slots",
                    2
                ),
            ]
        );
    }
}
