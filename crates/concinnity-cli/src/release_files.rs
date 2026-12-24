//! Where the files a release ships with `cn` are found: the player, the
//! browser player and dxc. They sit beside `cn` in a release zip, and in the
//! folder of `cn`'s own version when the install script put it there.

use std::io;
use std::path::PathBuf;

use crate::installed;

/// A program's file name on this system: `name`, with `.exe` on Windows.
pub(crate) fn program_file(name: &str) -> String {
    format!("{name}{}", std::env::consts::EXE_SUFFIX)
}

/// The directory holding the running `cn`, through any link to it.
///
/// # Errors
///
/// When the executable's path cannot be read.
pub(crate) fn exe_dir() -> io::Result<PathBuf> {
    let exe = std::env::current_exe()?;
    #[cfg(not(windows))]
    let exe = exe.canonicalize()?;
    exe.parent()
        .map(PathBuf::from)
        .ok_or_else(|| io::Error::other("cannot locate this executable's directory"))
}

/// The release file `name`: in the installed release this `cn` belongs to,
/// else beside `cn`, whether or not it is there.
///
/// # Errors
///
/// When the executable's path cannot be read, or `cn` is where the install
/// script puts it without the rest of its release.
pub(crate) fn find(name: &str) -> io::Result<PathBuf> {
    if let Some(release) = installed::release() {
        return Ok(release.join(name));
    }
    let beside = exe_dir()?;
    let path = beside.join(name);
    if !path.exists() && installed::is_command_dir(&beside) {
        return Err(installed::incomplete());
    }
    Ok(path)
}
