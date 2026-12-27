//! A session in a child process of the server: `cn run --control stdio`.
//!
//! The child does nothing until the server's first line says to start, and
//! ends at once when its stdin ends before that. The app runs on the main
//! thread. A reader thread takes the server's calls
//! off stdin and queues them for the thread driving the session, which answers
//! on stdout. The child tells the server how its open goes, that it is alive,
//! what it logs and how its session ended. Nothing else is written to stdout.
//! Once stdin ends, however the server went, the child shuts its app down and
//! ends itself if that takes too long.
//!
//!   watchdog  ending the child once the server is gone

#[cfg(test)]
pub(super) mod fake;
mod watchdog;

use std::io::{self, BufRead, BufReader, Write};
use std::sync::mpsc::{RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use concinnity_engine::launch::LaunchRequest;
use concinnity_host::thread::{ThreadRole, set_current_thread_role};
use serde_json::{Map, Value};

use super::running::{Done, Running};
use super::tools;
use super::wire::{self, LogLine, Notice};
use super::{Call, Caller, Event, Opened, Pace, closed, ended};
use crate::api::feed::now;
use crate::api::transport::server::{Executor, Reply, Server};
use crate::api::transport::{stdio, stdout};
use crate::session::{Session, SessionSpec};
use crate::status::Reporter;
use watchdog::Watchdog;

// How often the child says it is alive.
pub(super) const HEARTBEAT: Duration = Duration::from_secs(1);

/// Run the session `spec` asks for, driven by the server over stdin and
/// stdout, until it ends or the server is gone. Call it from the main thread,
/// before the process starts another.
///
/// # Errors
///
/// When stdout cannot be kept for the protocol. A session that does not open is
/// reported to the server.
pub(crate) fn control(spec: SessionSpec) -> io::Result<()> {
    let output = Arc::new(Mutex::new(stdout::claim()?));
    crate::log::install(spec.launch.quiet);
    let logs = Arc::clone(&output);
    let _watching = crate::log::watch(move |line| {
        tell(
            &logs,
            &Notice::Log(LogLine {
                level: line.level.as_str().to_string(),
                target: line.target.to_string(),
                message: line.message.to_string(),
                at: now(),
            }),
        );
    });
    serve(
        spec,
        Session::open_reporting,
        BufReader::new(io::stdin()),
        &output,
        &Watchdog::ending_the_process(),
    );
    Ok(())
}

// Once `input` says to start, open the session with `open` and drive it from
// `input`, answering and telling the server on `output`, until it ends or
// `input` does.
fn serve<R, W>(
    spec: SessionSpec,
    open: impl FnOnce(SessionSpec, &Reporter) -> io::Result<Session>,
    mut input: R,
    output: &Arc<Mutex<W>>,
    watchdog: &Watchdog,
) where
    R: BufRead + Send + 'static,
    W: Write + Send + 'static,
{
    if !started(&mut input) {
        return;
    }
    let (sender, mut events) = channel();
    read(input, output, &sender, watchdog.clone());

    let told = Arc::clone(output);
    let status = Reporter::new(move |status| {
        tell(
            &told,
            &Notice::Status {
                line: status.line.to_string(),
                progress: status.progress,
                state: status.state,
            },
        );
    });
    let asked = spec.clone();
    let session = match open(spec, &status) {
        Ok(session) => session,
        Err(e) => {
            let error = format!("the session did not open: {e}");
            return tell(output, &Notice::opened(Err(error)));
        }
    };
    let opened = opened(&asked, &session);
    watchdog.watch(session.shutdown_token());

    let ran = session.run_waking(
        || {
            // A driver that is gone needs no wake.
            drop(sender.send(Event::Wake));
        },
        |driver| {
            let running = Running::new(driver, &opened, &mut events);
            let first = running.first_frame();
            let drew = first.is_ok();
            tell(output, &Notice::opened(first));
            drew.then(|| {
                std::thread::scope(|scope| {
                    let (stop, stopped) = channel::<()>();
                    scope.spawn(move || {
                        while stopped.recv_timeout(HEARTBEAT) == Err(RecvTimeoutError::Timeout) {
                            let frame = driver.frames_drawn();
                            let errors = driver.errors();
                            let capped = driver.capped();
                            tell(
                                output,
                                &Notice::Heartbeat {
                                    frame,
                                    errors,
                                    capped,
                                },
                            );
                        }
                    });
                    let done = running.serve();
                    drop(stop);
                    done
                })
            })
        },
    );
    let ran = match ran {
        Ok(ran) => ran,
        Err(e) => {
            let error = format!("the session did not start: {e}");
            return tell(output, &Notice::opened(Err(error)));
        }
    };
    // A session whose first frame failed never opened, and said so.
    let Some(done) = ran.value else { return };
    let end = ran.end.to_string();
    let report = closed(&end, &ran.errors);
    // The server hears of the end before the call it fails, so a client told
    // finds the session over.
    tell(
        output,
        &Notice::Ended {
            end: end.clone(),
            errors: ran.errors,
        },
    );
    match done {
        Done::Close(call) => call.answer(Ok(report)),
        Done::Ended(Some(call)) => call.answer(Err(ended(&end))),
        Done::Ended(None) | Done::Hangup => {}
    }
}

// What `session`, opened as `spec` asks, opened on.
fn opened(spec: &SessionSpec, session: &Session) -> Opened {
    Opened {
        world: session.world().to_path_buf(),
        project: spec.project.clone(),
        graphics_api: session.graphics_api().key().to_string(),
        graphics_validation: LaunchRequest {
            args: spec.launch.clone(),
            ..Default::default()
        }
        .resolve_validation(),
        pace: Pace::of(spec),
        demo: false,
    }
}

/// Whether the first line on `input` is the server's start line.
pub(in crate::api) fn started(input: &mut impl BufRead) -> bool {
    let mut line = String::new();
    matches!(input.read_line(&mut line), Ok(read) if read > 0) && line.trim_end() == wire::START
}

// Queue the calls on `input` for the driving thread on a thread of its own,
// answering on `output`. Once `input` ends, hang up and start the watchdog.
fn read<R, W>(input: R, output: &Arc<Mutex<W>>, events: &Sender<Event>, watchdog: Watchdog)
where
    R: BufRead + Send + 'static,
    W: Write + Send + 'static,
{
    let output = Arc::clone(output);
    let events = events.clone();
    let spawned = std::thread::Builder::new()
        .name("session-control".to_string())
        .spawn(move || {
            set_current_thread_role(ThreadRole::Background);
            let server = Server::new(tools::child(), Queue(events.clone()));
            stdio::serve(&server, input, &output);
            drop(events.send(Event::Hangup));
            watchdog.expire();
        });
    if let Err(e) = spawned {
        // Without a reader the server cannot be heard, so nothing can stop the
        // child later either.
        tracing::error!("the session's calls cannot be read: {e}");
    }
}

// Write `notice` to the server. One that is gone hears nothing more, and the
// watchdog ends the child.
fn tell<W: Write>(output: &Mutex<W>, notice: &Notice) {
    drop(stdio::write_line(output, &notice.line()));
}

// Queues each call for the driving thread.
struct Queue(Sender<Event>);

impl Executor for Queue {
    fn call(&self, name: &str, arguments: Map<String, Value>, reply: Reply) {
        // A driver that is gone leaves the call unanswered, and the server
        // fails it once the child has exited.
        drop(self.0.send(Event::Call(Call {
            name: name.to_string(),
            arguments,
            caller: Caller::Mcp,
            reply,
        })));
    }
}

#[cfg(test)]
mod tests;
