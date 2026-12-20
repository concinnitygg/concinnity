//! The tool's own folder under the user's home directory,
//! `~/.local/share/concinnity`: the installed release, the GPU lock, the
//! tool's settings and the record of the running server live there.

use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};

use concinnity_host::store::atomic::replace_durable_with;

/// The tool's folder, `None` when this machine has no home directory.
pub(crate) fn dir() -> Option<PathBuf> {
    Some(data_home()?.join("concinnity"))
}

// `$XDG_DATA_HOME`, else `~/.local/share`, on Linux and the other Unixes.
#[cfg(all(unix, not(target_os = "macos")))]
#[expect(
    clippy::disallowed_methods,
    reason = "the XDG base directories are published as environment variables"
)]
fn data_home() -> Option<PathBuf> {
    std::env::var_os("XDG_DATA_HOME")
        .filter(|dir| !dir.is_empty())
        .map(PathBuf::from)
        .or_else(|| Some(std::env::home_dir()?.join(".local").join("share")))
}

// `~/.local/share` on macOS, and `%USERPROFILE%\.local\share` on Windows.
#[cfg(any(target_os = "macos", not(unix)))]
fn data_home() -> Option<PathBuf> {
    Some(std::env::home_dir()?.join(".local").join("share"))
}

/// The file called `name` in the tool's folder.
pub(crate) fn file(name: &str) -> io::Result<PathBuf> {
    folder().map(|dir| dir.join(name))
}

/// The tool's folder, or why there is none.
pub(crate) fn folder() -> io::Result<PathBuf> {
    dir().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::NotFound,
            "this machine has no per-user directory",
        )
    })
}

/// Replace `path` with `bytes`, readable by this user alone. A reader sees the
/// old file or the new one, never part of one.
pub(crate) fn write_private(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut options = File::options();
    options.write(true);
    // Elsewhere the per-user directory is the user's own.
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    replace_durable_with(path, &mut options, bytes)
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;

    #[test]
    fn a_private_file_replaces_the_old_one_whole() {
        let dir = TempTree::new();
        let path = dir.join("new/server.json");
        write_private(&path, b"first").unwrap();
        write_private(&path, b"second").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"second");
        let left: Vec<_> = std::fs::read_dir(dir.join("new")).unwrap().collect();
        assert_eq!(left.len(), 1, "the staged copy is gone");
    }

    #[cfg(unix)]
    #[test]
    fn a_private_file_is_this_users_alone() {
        use std::os::unix::fs::PermissionsExt;
        let dir = TempTree::new();
        let path = dir.join("server.json");
        write_private(&path, b"{}").unwrap();
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }
}
