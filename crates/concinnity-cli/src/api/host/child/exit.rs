//! How a session's child exited, as a person reads it.

use serde_json::{Value, json};

// What a Rust process exits with when it panics.
const PANIC: i32 = 101;

/// What a child exits with when it ends itself because the server is gone.
pub(in crate::api::host) const ORPHANED: i32 = 3;

/// How a child process ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::api) enum Exit {
    /// It exited with this code. On Windows a crash is an NTSTATUS code.
    Code(i32),
    /// A signal ended it, on Unix.
    #[cfg_attr(
        not(any(unix, test)),
        expect(dead_code, reason = "only Unix ends a process by signal")
    )]
    Signal(i32),
}

impl Exit {
    /// How it ended, in a few words.
    pub(in crate::api) fn reason(self) -> String {
        match self {
            Self::Code(0) => "exited".to_string(),
            Self::Code(PANIC) => format!("exited with code {PANIC} (a panic)"),
            Self::Code(code) => match status_name(code) {
                Some(name) => format!("{name} ({})", hex(code)),
                None if code < 0 => format!("exited with code {}", hex(code)),
                None => format!("exited with code {code}"),
            },
            Self::Signal(signal) => match signal_name(signal) {
                Some(name) => format!("killed by signal {signal} ({name})"),
                None => format!("killed by signal {signal}"),
            },
        }
    }

    /// The exit as `session-status` reports it.
    pub(in crate::api::host) fn to_json(self) -> Value {
        let (code, signal) = match self {
            Self::Code(code) => (Some(code), None),
            Self::Signal(signal) => (None, Some(signal)),
        };
        json!({ "code": code, "signal": signal, "reason": self.reason() })
    }
}

impl From<std::process::ExitStatus> for Exit {
    fn from(status: std::process::ExitStatus) -> Self {
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            if let Some(signal) = status.signal() {
                return Self::Signal(signal);
            }
        }
        Self::Code(status.code().unwrap_or(-1))
    }
}

fn hex(code: i32) -> String {
    format!("0x{:08X}", code.cast_unsigned())
}

// The name of a Windows crash code, or of a graphics device loss a process
// exits with.
fn status_name(code: i32) -> Option<&'static str> {
    Some(match code.cast_unsigned() {
        0xC000_0005 => "ACCESS_VIOLATION",
        0xC000_001D => "ILLEGAL_INSTRUCTION",
        0xC000_0094 => "INTEGER_DIVIDE_BY_ZERO",
        0xC000_00FD => "STACK_OVERFLOW",
        0xC000_013A => "CONTROL_C_EXIT",
        0xC000_0374 => "HEAP_CORRUPTION",
        0xC000_0409 => "STACK_BUFFER_OVERRUN",
        0xC000_0602 => "FAIL_FAST_EXCEPTION",
        0x887A_0005 => "DXGI_ERROR_DEVICE_REMOVED",
        0x887A_0006 => "DXGI_ERROR_DEVICE_HUNG",
        0x887A_0007 => "DXGI_ERROR_DEVICE_RESET",
        _ => return None,
    })
}

fn signal_name(signal: i32) -> Option<&'static str> {
    Some(match signal {
        1 => "SIGHUP",
        2 => "SIGINT",
        4 => "SIGILL",
        6 => "SIGABRT",
        8 => "SIGFPE",
        9 => "SIGKILL",
        11 => "SIGSEGV",
        13 => "SIGPIPE",
        15 => "SIGTERM",
        _ => return None,
    })
}

/// End this process at once, running nothing more of it: an exit that ran its
/// handlers could wait forever on what the app left behind.
pub(in crate::api) fn end_now() {
    #[cfg(unix)]
    // SAFETY: `_exit` ends the process without touching its memory, and is
    // safe to call from any thread.
    unsafe {
        libc::_exit(ORPHANED)
    };
    #[cfg(windows)]
    {
        use windows::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
        // SAFETY: the pseudo-handle of the current process needs no closing.
        let process = unsafe { GetCurrentProcess() };
        // SAFETY: terminating this process touches none of its memory.
        drop(unsafe { TerminateProcess(process, ORPHANED.unsigned_abs()) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_exit_reads_as_its_code_or_signal() {
        assert_eq!(Exit::Code(0).reason(), "exited");
        assert_eq!(Exit::Code(1).reason(), "exited with code 1");
        assert_eq!(Exit::Code(101).reason(), "exited with code 101 (a panic)");
        assert_eq!(Exit::Signal(9).reason(), "killed by signal 9 (SIGKILL)");
        assert_eq!(Exit::Signal(11).reason(), "killed by signal 11 (SIGSEGV)");
        assert_eq!(Exit::Signal(40).reason(), "killed by signal 40");
    }

    #[test]
    fn a_windows_crash_is_named_by_its_status() {
        let code = |status: u32| Exit::Code(status.cast_signed()).reason();
        assert_eq!(code(0xC000_0005), "ACCESS_VIOLATION (0xC0000005)");
        assert_eq!(code(0xC000_00FD), "STACK_OVERFLOW (0xC00000FD)");
        assert_eq!(code(0xC000_0409), "STACK_BUFFER_OVERRUN (0xC0000409)");
        assert_eq!(code(0x887A_0005), "DXGI_ERROR_DEVICE_REMOVED (0x887A0005)");
        assert_eq!(code(0xC000_1234), "exited with code 0xC0001234");
    }

    #[test]
    fn an_exit_reports_its_code_signal_and_reason() {
        assert_eq!(
            Exit::Signal(9).to_json(),
            json!({ "code": null, "signal": 9, "reason": "killed by signal 9 (SIGKILL)" })
        );
        assert_eq!(Exit::Code(2).to_json()["code"], 2);
    }
}
