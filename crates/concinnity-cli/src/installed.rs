//! The releases the install script and `cn update` keep, each whole in a
//! folder of its own: `~/.concinnity/versions/<version>/`. The command,
//! `~/.local/bin/cn`, is a link to one of them, or on Windows, where a link
//! takes special rights, a copy of its `cn.exe`.

use std::fs::{self, File, TryLockError};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::release_files::program_file;

/// This build's version, which names the folder of its release.
pub(crate) const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Where releases are installed for this person.
#[derive(Clone, Debug)]
pub(crate) struct Places {
    /// The folder of the releases' folders.
    pub(crate) versions: PathBuf,
    /// The directory of the command.
    pub(crate) bin: PathBuf,
}

impl Places {
    /// This person's, `None` when this machine has no home directory.
    pub(crate) fn here() -> Option<Self> {
        Some(Self {
            versions: crate::per_user::dir()?.join("versions"),
            bin: std::env::home_dir()?.join(".local").join("bin"),
        })
    }

    /// The command people run.
    pub(crate) fn command(&self) -> PathBuf {
        self.bin.join(program_file("cn"))
    }

    /// The folder of the release `version`.
    pub(crate) fn release(&self, version: &str) -> PathBuf {
        self.versions.join(version)
    }

    /// The file each running `cn` of the release `version` holds a shared lock
    /// on. The system lets go of it however the process ends.
    pub(crate) fn lock(&self, version: &str) -> PathBuf {
        self.versions.join(format!(".{version}.lock"))
    }

    // The folder of the release `version` when the program `exe`, of that
    // version, belongs to it. It is found by the version and not by where the
    // command leads, which an update may have changed since `exe` started.
    fn release_of(&self, exe: &Path, version: &str) -> Option<PathBuf> {
        let release = self.release(version);
        let cn = release.join(program_file("cn"));
        if !cn.is_file() {
            return None;
        }
        let exe = exe.canonicalize().ok()?;
        let dir = exe.parent()?;
        let kept = dir.parent()? == self.versions.canonicalize().ok()?;
        (kept || (cfg!(windows) && same_dir(dir, &self.bin) && same_size(&exe, &cn)))
            .then_some(release)
    }
}

fn same_size(a: &Path, b: &Path) -> bool {
    matches!((fs::metadata(a), fs::metadata(b)), (Ok(a), Ok(b)) if a.len() == b.len())
}

fn same_dir(a: &Path, b: &Path) -> bool {
    matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

/// The installed release this process runs, `None` for any other `cn`, such as
/// one from a zip, cargo or a checkout. Read once, as the process starts: an
/// update may move the running program aside later.
pub(crate) fn release() -> Option<&'static Path> {
    static RELEASE: OnceLock<Option<PathBuf>> = OnceLock::new();
    RELEASE
        .get_or_init(|| Places::here()?.release_of(&std::env::current_exe().ok()?, VERSION))
        .as_deref()
}

/// The program to start for another `cn` of this process's own version,
/// whatever release the command has been switched to since.
///
/// # Errors
///
/// When the executable's path cannot be read.
pub(crate) fn program() -> io::Result<PathBuf> {
    match release() {
        Some(release) => Ok(release.join(program_file("cn"))),
        None => std::env::current_exe(),
    }
}

/// Keep `cn update` from removing the release this process runs for as long as
/// the process lives. One that cannot be held is run all the same.
pub(crate) fn hold() {
    static HELD: OnceLock<Option<File>> = OnceLock::new();
    HELD.get_or_init(|| {
        release()?;
        let file = open_lock(&Places::here()?.lock(VERSION)).ok()?;
        file.try_lock_shared().ok()?;
        Some(file)
    });
}

/// Take the lock at `path` for this process alone, `None` when another process
/// holds it.
///
/// # Errors
///
/// When the file cannot be opened or locked.
pub(crate) fn try_alone(path: &Path) -> io::Result<Option<File>> {
    let file = open_lock(path)?;
    match file.try_lock() {
        Ok(()) => Ok(Some(file)),
        Err(TryLockError::WouldBlock) => Ok(None),
        Err(TryLockError::Error(e)) => Err(e),
    }
}

fn open_lock(path: &Path) -> io::Result<File> {
    File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path)
}

/// Whether `dir` is the directory the install script puts the command in.
pub(crate) fn is_command_dir(dir: &Path) -> bool {
    Places::here().is_some_and(|places| same_dir(dir, &places.bin))
}

/// Why a `cn` in the command's directory cannot be used: it came without the
/// rest of its release, as an update from a release up to 0.21 leaves it.
pub(crate) fn incomplete() -> io::Error {
    io::Error::new(
        io::ErrorKind::NotFound,
        format!(
            "this cn is missing the rest of release {VERSION}; run the install script again: \
             https://concinnity.gg/docs/install"
        ),
    )
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;

    fn places(dir: &TempTree) -> Places {
        Places {
            versions: dir.join("versions"),
            bin: dir.join("bin"),
        }
    }

    #[test]
    fn a_program_belongs_to_the_installed_release_of_its_version() {
        let dir = TempTree::new();
        let cn = program_file("cn");
        dir.write(&format!("versions/1.0.0/{cn}"), b"one");
        dir.write(&format!("versions/2.0.0/{cn}"), b"three");
        dir.write(&format!("checkout/{cn}"), b"one");
        let places = places(&dir);
        let first = dir.join("versions/1.0.0");
        assert_eq!(
            places.release_of(&first.join(&cn), "1.0.0"),
            Some(first.clone())
        );
        // The command was switched after the 1.0.0 program started.
        let second = dir.join("versions/2.0.0").join(&cn);
        assert_eq!(places.release_of(&second, "1.0.0"), Some(first));
        assert_eq!(places.release_of(&second, "3.0.0"), None);
        let checkout = dir.join("checkout").join(&cn);
        assert_eq!(places.release_of(&checkout, "1.0.0"), None);
    }

    // On Windows the command is a copy, told from another program of that name
    // by its size. Elsewhere a file there is no installed release's.
    #[test]
    fn a_copied_command_belongs_to_its_release_on_windows() {
        let dir = TempTree::new();
        let cn = program_file("cn");
        dir.write(&format!("versions/1.0.0/{cn}"), b"one");
        dir.write(&format!("bin/{cn}"), b"one");
        let places = places(&dir);
        let found = places.release_of(&places.command(), "1.0.0");
        assert_eq!(found, cfg!(windows).then(|| dir.join("versions/1.0.0")));
        dir.write(&format!("bin/{cn}"), b"built with cargo");
        assert_eq!(places.release_of(&places.command(), "1.0.0"), None);
    }

    #[test]
    fn a_lock_is_taken_alone_only_while_nothing_shares_it() {
        let dir = TempTree::new();
        let path = dir.join("1.0.0.lock");
        let shared = open_lock(&path).unwrap();
        shared.try_lock_shared().unwrap();
        assert!(try_alone(&path).unwrap().is_none());
        drop(shared);
        assert!(try_alone(&path).unwrap().is_some());
    }
}
