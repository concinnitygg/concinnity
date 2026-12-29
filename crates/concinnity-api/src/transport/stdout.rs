//! This process's stdout, kept for the protocol alone.
//!
//! A client parses every line it reads from stdout, so a stray print there, from
//! this process or a native library in it, would end its session.

use std::fs::File;
use std::io::{self, Write};

const STDOUT: i32 = 1;
const STDERR: i32 = 2;

/// Take stdout for the protocol: what is written to the returned file reaches
/// the client, and everything else written to stdout from here on goes to
/// stderr. Call it before the process starts a thread.
///
/// # Errors
///
/// When stdout cannot be duplicated or redirected.
pub fn claim() -> io::Result<File> {
    io::stdout().flush()?;
    let protocol = duplicate()?;
    // On Windows this also moves the process's standard output handle, which is
    // where Rust's own stdout writes.
    // SAFETY: `dup2` takes both descriptors by value and touches no memory of
    // this process's.
    if unsafe { libc::dup2(STDERR, STDOUT) } < 0 {
        return Err(io::Error::other(format!(
            "stdout could not be pointed at stderr: {}",
            io::Error::last_os_error()
        )));
    }
    Ok(protocol)
}

#[cfg(unix)]
fn duplicate() -> io::Result<File> {
    use std::os::fd::AsFd;
    Ok(io::stdout().as_fd().try_clone_to_owned()?.into())
}

#[cfg(windows)]
fn duplicate() -> io::Result<File> {
    use std::os::windows::io::AsHandle;
    Ok(io::stdout().as_handle().try_clone_to_owned()?.into())
}
