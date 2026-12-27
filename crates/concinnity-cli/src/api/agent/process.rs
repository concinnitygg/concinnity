//! The agent program a run drives: started with the guard a session's child
//! has, so it never outlives the server, its lines handed to the run as they
//! come, and ended by closing its input or by killing it.

use std::collections::VecDeque;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::Command;
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex, PoisonError};

use super::provider::Launch;
use crate::api::host::{Exit, Process, start};

// How many of the last lines it wrote to stderr are kept.
const STDERR_LINES: usize = 20;

/// What the program says, as the run reads it.
pub(super) enum Output {
    /// One line it wrote to stdout.
    Line(String),
    /// It exited, with the last lines it wrote to stderr.
    Exited { exit: Exit, stderr: Vec<String> },
}

/// A running agent program.
pub(super) struct Agent {
    input: Mutex<Option<Box<dyn Write + Send>>>,
    process: Arc<dyn Process>,
    // Whether its watcher is its parent, which a Stop asks to end it.
    watched: bool,
}

impl Agent {
    /// Start `program` as `launch` says, in `folder` unless that names another,
    /// with the server's own environment but for the variables `unset` names,
    /// handing what it writes to `output` as `wrap` makes it into the run's
    /// events. With `watcher`, the `cn` that starts it and watches it, what it
    /// started is ended once it ends, is stopped or the server is gone; on
    /// Windows its job does that, and there is no watcher.
    pub(super) fn launch<E: Send + 'static>(
        program: &Path,
        launch: &Launch,
        unset: &[&str],
        watcher: Option<&Path>,
        folder: &Path,
        output: Sender<E>,
        wrap: impl Fn(Output) -> E + Send + 'static,
    ) -> io::Result<Self> {
        let (mut command, watched) = watched(program, watcher);
        command
            .args(&launch.args)
            .current_dir(launch.folder.as_deref().unwrap_or(folder))
            .envs(launch.env.iter().copied());
        for name in unset {
            command.env_remove(name);
        }
        let spawned = start(command, |_| Ok(()))?;
        let process: Arc<dyn Process> = Arc::from(spawned.process);
        let stderr = Arc::new(Mutex::new(VecDeque::new()));
        let errors = {
            let stderr = Arc::clone(&stderr);
            let reader = spawned.errors;
            std::thread::Builder::new()
                .name("agent-stderr".to_string())
                .spawn(move || keep_tail(reader, &stderr))?
        };
        let waited = Arc::clone(&process);
        std::thread::Builder::new()
            .name("agent-stdout".to_string())
            .spawn(move || {
                for line in BufReader::new(spawned.output).lines() {
                    let Ok(line) = line else { break };
                    if output.send(wrap(Output::Line(line))).is_err() {
                        break;
                    }
                }
                let exit = waited.wait();
                drop(errors.join());
                let stderr = stderr
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .iter()
                    .cloned()
                    .collect();
                drop(output.send(wrap(Output::Exited { exit, stderr })));
            })?;
        Ok(Self {
            input: Mutex::new(Some(spawned.input)),
            process,
            watched,
        })
    }

    /// Write `line` to its input.
    ///
    /// # Errors
    ///
    /// When its input is closed or it is gone.
    pub(super) fn send(&self, line: &str) -> io::Result<()> {
        let mut input = self.input.lock().unwrap_or_else(PoisonError::into_inner);
        let input = input
            .as_mut()
            .ok_or_else(|| io::Error::from(io::ErrorKind::BrokenPipe))?;
        writeln!(input, "{line}")?;
        input.flush()
    }

    /// Close its input, which ends it once its turn is over.
    pub(super) fn close_input(&self) {
        self.input
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
    }

    /// End it now, and what it started: its watcher, asked to, holds them all
    /// still and kills them, the agent too.
    pub(super) fn kill(&self) {
        if self.watched {
            self.process.end();
        } else {
            self.process.kill();
        }
    }
}

// The command that starts `program`, by its watcher `cn` when there is one, and
// whether it does.
#[cfg(unix)]
fn watched(program: &Path, cn: Option<&Path>) -> (Command, bool) {
    cn.map_or_else(
        || (Command::new(program), false),
        |cn| (super::watch::command(cn, program), true),
    )
}

#[cfg(not(unix))]
fn watched(program: &Path, _cn: Option<&Path>) -> (Command, bool) {
    (Command::new(program), false)
}

// Keep the last lines `reader` gives in `tail`.
fn keep_tail(reader: Box<dyn Read + Send>, tail: &Mutex<VecDeque<String>>) {
    for line in BufReader::new(reader).lines() {
        let Ok(line) = line else { break };
        let mut tail = tail.lock().unwrap_or_else(PoisonError::into_inner);
        if tail.len() == STDERR_LINES {
            tail.pop_front();
        }
        tail.push_back(line);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_last_lines_of_stderr_are_kept() {
        let text = (0..30)
            .map(|n| format!("line {n}"))
            .collect::<Vec<_>>()
            .join("\n");
        let tail = Mutex::new(VecDeque::new());
        keep_tail(Box::new(io::Cursor::new(text.into_bytes())), &tail);
        let tail = tail.into_inner().unwrap();
        assert_eq!(tail.len(), STDERR_LINES);
        assert_eq!(tail.front().map(String::as_str), Some("line 10"));
    }
}
