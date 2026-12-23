//! A program the server runs to its end, in a process group of its own, so that
//! ending it ends everything it started.

use std::io::{self, Read};
use std::process::{ChildStdin, Command};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::exit::Exit;
use super::{Process, Spawned, start};

// How often a running program is looked at.
const TICK: Duration = Duration::from_millis(50);

/// Why a program was ended before it finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::api) enum Cut {
    Stopped,
    TooLong,
    Unwatched,
}

/// [`start`] `command` in a group of its own.
pub(in crate::api) fn start_group(
    #[cfg_attr(not(unix), expect(unused_mut, reason = "only Unix has groups to set"))]
    mut command: Command,
    ready: impl FnOnce(&mut ChildStdin) -> io::Result<()>,
) -> io::Result<Spawned> {
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut command, 0);
    start(command, ready)
}

/// Wait for `process`, which leads the group `pid`, to exit. The group is ended
/// once `stop` is set, or once it has run for `limit`.
///
/// # Errors
///
/// Why it was ended, once it has been.
pub(in crate::api) fn wait_group(
    pid: u32,
    process: Box<dyn Process>,
    stop: &AtomicBool,
    limit: Option<Duration>,
) -> Result<Exit, Cut> {
    let process: Arc<dyn Process> = Arc::from(process);
    let (exited, exit) = channel();
    let waiter = Arc::clone(&process);
    std::thread::spawn(move || exited.send(waiter.wait()).ok());
    let started = Instant::now();
    let cut = loop {
        match exit.recv_timeout(TICK) {
            Ok(exit) => return Ok(exit),
            Err(RecvTimeoutError::Timeout) if stop.load(Ordering::Relaxed) => break Cut::Stopped,
            Err(RecvTimeoutError::Timeout)
                if limit.is_some_and(|limit| started.elapsed() >= limit) =>
            {
                break Cut::TooLong;
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break Cut::Unwatched,
        }
    };
    end_group(pid);
    process.kill();
    // Wait for it to be reaped.
    exit.recv().ok();
    Err(cut)
}

/// Read all a program writes on a thread of its own, so a full pipe never holds
/// it up.
pub(in crate::api) fn read_all(mut from: Box<dyn Read + Send>) -> JoinHandle<String> {
    std::thread::spawn(move || {
        let mut bytes = Vec::new();
        drop(from.read_to_end(&mut bytes));
        String::from_utf8_lossy(&bytes).into_owned()
    })
}

/// End every process in the group `pid` leads. On Windows the program's job
/// holds them, and killing the program ends the job.
pub(in crate::api) fn end_group(pid: u32) {
    #[cfg(unix)]
    if let Ok(group) = i32::try_from(pid) {
        // SAFETY: `killpg` takes two numbers and touches no memory. The group
        // is the one the program was started in; once all of it has ended, the
        // call fails and changes nothing.
        unsafe {
            libc::killpg(group, libc::SIGKILL);
        }
    }
    #[cfg(not(unix))]
    let _ = pid;
}
