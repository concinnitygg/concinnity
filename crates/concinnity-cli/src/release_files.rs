//! Where the files a release ships with `cn` are found: the player, the
//! browser player and dxc. A release zip keeps them beside `cn`; the install
//! script puts `cn` in `~/.local/bin` and the rest in the tool's folder.

use std::io;
use std::path::{Path, PathBuf};

/// A program's file name on this system: `name`, with `.exe` on Windows.
pub(crate) fn program_file(name: &str) -> String {
    format!("{name}{}", std::env::consts::EXE_SUFFIX)
}

/// The installed release's folder in the tool's folder, `None` when this
/// machine has no home directory.
pub(crate) fn installed_dir() -> Option<PathBuf> {
    Some(crate::per_user::dir()?.join("release"))
}

/// The directory the install script puts `cn` in, `None` when this machine
/// has no home directory.
pub(crate) fn installed_bin_dir() -> Option<PathBuf> {
    Some(std::env::home_dir()?.join(".local").join("bin"))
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

/// The release file `name`: beside `cn` when it is there, else in the
/// installed release. When neither holds it, the path beside `cn`, for the
/// caller's error to name.
///
/// # Errors
///
/// When the executable's path cannot be read.
pub(crate) fn find(name: &str) -> io::Result<PathBuf> {
    Ok(pick(&exe_dir()?, installed_dir().as_deref(), name))
}

fn pick(beside: &Path, installed: Option<&Path>, name: &str) -> PathBuf {
    let near = beside.join(name);
    if near.exists() {
        return near;
    }
    installed
        .map(|dir| dir.join(name))
        .filter(|path| path.exists())
        .unwrap_or(near)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn a_file_beside_cn_wins_over_the_installed_release() {
        let dir = tempfile::tempdir().unwrap();
        let beside = dir.path().join("bin");
        let installed = dir.path().join("release");
        fs::create_dir_all(&beside).unwrap();
        fs::create_dir_all(&installed).unwrap();
        fs::write(installed.join("concinnity"), "").unwrap();
        assert_eq!(
            pick(&beside, Some(&installed), "concinnity"),
            installed.join("concinnity")
        );
        fs::write(beside.join("concinnity"), "").unwrap();
        assert_eq!(
            pick(&beside, Some(&installed), "concinnity"),
            beside.join("concinnity")
        );
    }

    #[test]
    fn a_missing_file_is_named_beside_cn() {
        let dir = tempfile::tempdir().unwrap();
        let beside = dir.path().join("bin");
        let installed = dir.path().join("release");
        assert_eq!(
            pick(&beside, Some(&installed), "web-player"),
            beside.join("web-player")
        );
        assert_eq!(pick(&beside, None, "web-player"), beside.join("web-player"));
    }
}
