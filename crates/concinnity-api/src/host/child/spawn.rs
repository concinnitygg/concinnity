//! Starting a child, kept from outliving the server: a session's, or any other.
//!
//! On Windows the child is in a job object that kills it once the server's
//! handle to the job closes, however the server ends. On Linux the kernel kills
//! it once the thread that started it is gone, so the host's long-lived thread
//! starts it. That reaches the child alone, so a cook has it undone
//! ([`drop_death_signal`]) and goes by its stdin. On macOS its stdin closing,
//! however the server ends, has the child end itself. So whoever starts one
//! keeps its `input` until it is done.

use std::io::{self, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Mutex, PoisonError};

use super::super::wire;
use super::exit::Exit;
use super::{Process, Spawned};
use crate::session::SessionSpec;

/// Start the child for `spec`.
pub(crate) fn spawn(spec: &SessionSpec) -> io::Result<Spawned> {
    let command = crate::child::session(&crate::installed::program()?, spec)?;
    // The child waits for the start line before it does anything, so all it
    // starts is held by the guard.
    start(command, |input| {
        writeln!(input, "{}", wire::START)?;
        input.flush()
    })
}

/// Start `command` with its pipes, kept from outliving the server, and hand its
/// stdin to `ready` once it is guarded.
pub(crate) fn start(
    mut command: Command,
    ready: impl FnOnce(&mut ChildStdin) -> io::Result<()>,
) -> io::Result<Spawned> {
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    guard::prepare(&mut command);
    let mut child = command.spawn()?;
    let started = guard::Guard::adopt(&child).and_then(|guard| {
        ready(child.stdin.as_mut().ok_or_else(unopened)?)?;
        Ok(guard)
    });
    let guard = match started {
        Ok(guard) => guard,
        Err(e) => {
            drop(child.kill());
            drop(child.wait());
            return Err(e);
        }
    };
    let (Some(input), Some(output), Some(errors)) =
        (child.stdin.take(), child.stdout.take(), child.stderr.take())
    else {
        return Err(unopened());
    };
    Ok(Spawned {
        pid: child.id(),
        input: Box::new(input),
        output: Box::new(output),
        errors: Box::new(errors),
        process: Box::new(Real {
            pid: child.id(),
            child: Mutex::new(Reaped {
                child,
                reaped: false,
            }),
            guard,
        }),
    })
}

fn unopened() -> io::Error {
    io::Error::other("the child's pipes were not opened")
}

// A real child, and whether it has been reaped: a pid is only signaled before,
// since afterwards it may be another process's.
struct Real {
    #[cfg_attr(not(unix), expect(dead_code, reason = "only Unix signals by pid"))]
    pid: u32,
    child: Mutex<Reaped>,
    #[cfg_attr(
        not(windows),
        expect(dead_code, reason = "only Windows kills through it")
    )]
    guard: guard::Guard,
}

struct Reaped {
    child: Child,
    reaped: bool,
}

impl Process for Real {
    fn wait(&self) -> Exit {
        #[cfg(unix)]
        until_exited(self.pid);
        let mut state = self.child.lock().unwrap_or_else(PoisonError::into_inner);
        let exit = state.child.wait().map_or(Exit::Code(-1), Exit::from);
        state.reaped = true;
        exit
    }

    fn kill(&self) {
        #[cfg(windows)]
        self.guard.kill();
        #[cfg(not(windows))]
        {
            self.signal(libc::SIGKILL);
        }
    }

    #[cfg(unix)]
    fn end(&self) {
        self.signal(libc::SIGTERM);
    }
}

#[cfg(unix)]
impl Real {
    // Send the child `signal` unless it is reaped.
    fn signal(&self, signal: i32) {
        let state = self.child.lock().unwrap_or_else(PoisonError::into_inner);
        if !state.reaped {
            // SAFETY: the pid is the child's, which is not yet reaped and so
            // names no other process.
            unsafe {
                libc::kill(self.pid.cast_signed(), signal);
            }
        }
    }
}

// Wait until the child has exited, leaving it to be reaped, so a kill until then
// still reaches it.
#[cfg(unix)]
fn until_exited(pid: u32) {
    loop {
        // SAFETY: `siginfo_t` is plain data that `waitid` fills in.
        let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
        // SAFETY: `info` is a valid place to write, and `WNOWAIT` leaves the
        // child for `Child::wait` to reap.
        let waited = unsafe {
            libc::waitid(
                libc::P_PID,
                pid,
                &raw mut info,
                libc::WEXITED | libc::WNOWAIT,
            )
        };
        if waited == 0 || io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
            return;
        }
    }
}

#[cfg(windows)]
mod guard {
    use std::ffi::c_void;
    use std::io;
    use std::os::windows::io::AsRawHandle;
    use std::os::windows::process::CommandExt;
    use std::process::{Child, Command};

    use windows::Win32::Foundation::{CloseHandle, HANDLE};
    use windows::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
        SetInformationJobObject, TerminateJobObject,
    };
    use windows::Win32::System::Threading::CREATE_NO_WINDOW;
    use windows::core::PCWSTR;

    // What a killed child exits with.
    const KILLED: u32 = 1;

    // No console of its own: the child's window is the app's.
    pub(super) fn prepare(command: &mut Command) {
        command.creation_flags(CREATE_NO_WINDOW.0);
    }

    /// A job holding the child alone, which kills it once closed.
    pub(super) struct Guard(HANDLE);

    // SAFETY: a job handle may be used and closed from any thread.
    unsafe impl Send for Guard {}
    // SAFETY: the job's functions are safe to call on one handle from several
    // threads at once.
    unsafe impl Sync for Guard {}

    impl Guard {
        pub(super) fn adopt(child: &Child) -> io::Result<Self> {
            // SAFETY: an unnamed job with default security; the handle is owned
            // by the returned guard, which closes it.
            let job = Self(unsafe { CreateJobObjectW(None, PCWSTR::null()) }?);
            let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
            limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let size = u32::try_from(size_of_val(&limits)).map_err(io::Error::other)?;
            // SAFETY: `limits` is the structure the class names, `size` its size,
            // and it outlives the call.
            unsafe {
                SetInformationJobObject(
                    job.0,
                    JobObjectExtendedLimitInformation,
                    (&raw const limits).cast::<c_void>(),
                    size,
                )
            }?;
            // SAFETY: the child's handle is open for as long as `child` lives,
            // which is past this call.
            unsafe { AssignProcessToJobObject(job.0, HANDLE(child.as_raw_handle())) }?;
            Ok(job)
        }

        pub(super) fn kill(&self) {
            // SAFETY: the job handle is open until the guard drops. A job whose
            // child has exited has nothing to terminate.
            drop(unsafe { TerminateJobObject(self.0, KILLED) });
        }
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            // SAFETY: the guard owns the handle, which closes once, here.
            drop(unsafe { CloseHandle(self.0) });
        }
    }
}

/// Have the kernel no longer kill this process, a child, once the server is
/// gone: for one that ends its whole group itself when its stdin closes, which
/// the kernel's kill would leave it no time for. Call it on the main thread,
/// which holds the signal, once that is watched and before starting anything.
/// Where the signal stays, it is the guard it was. Only Linux has one.
pub(crate) fn drop_death_signal() {
    #[cfg(target_os = "linux")]
    // SAFETY: `prctl` here takes only a signal number, none, and touches no
    // memory.
    unsafe {
        libc::prctl(libc::PR_SET_PDEATHSIG, 0);
    }
}

#[cfg(target_os = "linux")]
mod guard {
    use std::io;
    use std::os::unix::process::CommandExt;
    use std::process::{Child, Command};

    use super::super::exit::ORPHANED;

    // Have the kernel kill the child once the thread starting it is gone, and
    // end a child whose server went before that took hold.
    pub(super) fn prepare(command: &mut Command) {
        let parent = std::process::id().cast_signed();
        let guard = move || {
            // SAFETY: `prctl` here takes only a signal number and touches no
            // memory.
            if unsafe { libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) } != 0 {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: `getppid` only reads the parent's id.
            if unsafe { libc::getppid() } != parent {
                // SAFETY: `_exit` ends the child at once, running nothing more.
                unsafe { libc::_exit(ORPHANED) };
            }
            Ok(())
        };
        // SAFETY: the closure runs in the child between fork and exec, and calls
        // only `prctl`, `getppid` and `_exit`, which are async-signal-safe, and
        // `last_os_error`, which reads errno and allocates nothing.
        unsafe {
            command.pre_exec(guard);
        }
    }

    pub(super) struct Guard;

    impl Guard {
        #[expect(clippy::unnecessary_wraps, reason = "adopting can fail on Windows")]
        pub(super) fn adopt(_child: &Child) -> io::Result<Self> {
            Ok(Self)
        }
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod guard {
    use std::io;
    use std::process::{Child, Command};

    // The child's stdin is its guard.
    pub(super) fn prepare(_command: &mut Command) {}

    pub(super) struct Guard;

    impl Guard {
        #[expect(clippy::unnecessary_wraps, reason = "adopting can fail on Windows")]
        pub(super) fn adopt(_child: &Child) -> io::Result<Self> {
            Ok(Self)
        }
    }
}
