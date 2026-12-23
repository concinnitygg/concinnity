//! The folders an export writes to: one labeled unfinished while it runs, given
//! a name of its own as the last step, so nothing an earlier export left is ever
//! replaced or removed.

use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

// How many names are tried before giving up on finding a free one.
const MOST_NAMES: u32 = 10_000;

// How often, and how far apart, a step another program can hold up is tried: a
// virus scanner opens files as they are written.
const TRIES: u32 = 10;
const BETWEEN: Duration = Duration::from_millis(200);

/// Make a new folder in `out`, made too when it is not there, for an export of
/// the app called `name` to write to until it is finished.
///
/// # Errors
///
/// When a folder cannot be made.
pub(super) fn begin(out: &Path, name: &str) -> io::Result<PathBuf> {
    std::fs::create_dir_all(out)?;
    claim(out, |n| {
        if n == 1 {
            format!("{name} (unfinished)")
        } else {
            format!("{name} (unfinished {n})")
        }
    })
}

/// Give the `unfinished` folder in `out` its name: `name`, or the first of
/// `name-2`, `name-3` and so on that nothing has.
///
/// # Errors
///
/// When it cannot be renamed, which leaves it as it was.
pub(super) fn finish(out: &Path, unfinished: &Path, name: &str) -> io::Result<PathBuf> {
    let named = claim(out, |n| {
        if n == 1 {
            name.to_string()
        } else {
            format!("{name}-{n}")
        }
    })?;
    // Windows renames no folder over another, even an empty one.
    let ready = if cfg!(windows) {
        std::fs::remove_dir(&named)
    } else {
        Ok(())
    };
    match ready.and_then(|()| std::fs::rename(unfinished, &named)) {
        Ok(()) => Ok(named),
        Err(e) => {
            // Takes an empty folder alone, so only the one made here.
            drop(std::fs::remove_dir(&named));
            Err(e)
        }
    }
}

/// Remove the `unfinished` folder and all in it.
///
/// # Errors
///
/// When it cannot be removed.
pub(super) fn discard(unfinished: &Path) -> io::Result<()> {
    retried(|| match std::fs::remove_dir_all(unfinished) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        removed => removed,
    })
}

/// Do `step`, again a few times when it fails.
///
/// # Errors
///
/// How it failed the last time.
pub(super) fn retried<T>(mut step: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    for _ in 1..TRIES {
        if let Ok(done) = step() {
            return Ok(done);
        }
        std::thread::sleep(BETWEEN);
    }
    step()
}

// Make the first folder `name` gives, counting from 1, that is not in `dir`.
// Making it is what takes the name, so two exports never share one.
fn claim(dir: &Path, name: impl Fn(u32) -> String) -> io::Result<PathBuf> {
    for n in 1..=MOST_NAMES {
        let path = dir.join(name(n));
        match std::fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        format!("{} is full of earlier exports", dir.display()),
    ))
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;

    // Whatever has the name, a folder or a file, is left as it is.
    #[test]
    fn a_finished_export_takes_a_name_nothing_has() {
        let tree = TempTree::new();
        tree.write("dist/Arena-0.1.0-mac/kept", b"first");
        tree.write("dist/Arena-0.1.0-mac-2", b"a file");
        let out = tree.join("dist");
        let unfinished = begin(&out, "Arena").unwrap();
        assert_eq!(unfinished, out.join("Arena (unfinished)"));
        assert_eq!(
            begin(&out, "Arena").unwrap(),
            out.join("Arena (unfinished 2)")
        );
        std::fs::write(unfinished.join("app"), "third").unwrap();

        let named = finish(&out, &unfinished, "Arena-0.1.0-mac").unwrap();
        assert_eq!(named, out.join("Arena-0.1.0-mac-3"));
        assert_eq!(std::fs::read(named.join("app")).unwrap(), b"third");
        assert!(!unfinished.exists());
        let kept = std::fs::read(out.join("Arena-0.1.0-mac/kept")).unwrap();
        assert_eq!(kept, b"first");
        let file = std::fs::read(out.join("Arena-0.1.0-mac-2")).unwrap();
        assert_eq!(file, b"a file");
    }

    #[test]
    fn a_rename_that_fails_leaves_no_folder_behind() {
        let tree = TempTree::new();
        let out = tree.path();
        assert!(finish(out, &out.join("gone"), "Arena").is_err());
        assert!(!out.join("Arena").exists());
    }
}
