//! Replacing the release installed in a directory, entry by entry.
//!
//! A running program can be moved on every host, but on Windows the directory
//! it runs from cannot, so `cn` replaces its own install one entry at a time
//! rather than swapping the directory whole as the install scripts do.

use std::ffi::{OsStr, OsString};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

// What a release installs, or an earlier release did, so an update never
// moves a user's own files. The same list as the install scripts'.
const FILES: [&str; 4] = ["dxc", "LICENSE", "README.md", "THIRD-PARTY-NOTICES.md"];
const PROGRAMS: [&str; 3] = ["cn", "concinnity", "concinnity-player"];

// Folder metadata macOS may add, which is neither a release's nor moved.
const FOLDER_METADATA: &str = ".DS_Store";

fn is_release_entry(name: &OsStr) -> bool {
    let Some(name) = name.to_str() else {
        return false;
    };
    FILES.contains(&name) || PROGRAMS.contains(&name.strip_suffix(".exe").unwrap_or(name))
}

/// The directories beside an install that an update stages the new release
/// in and moves the old one aside to.
pub(super) struct Aside {
    pub(super) new: PathBuf,
    pub(super) old: PathBuf,
}

impl Aside {
    /// The staging directories for the install in `dir`: `<dir>.new` and
    /// `<dir>.old`, as the install scripts name theirs.
    pub(super) fn of(dir: &Path) -> Self {
        let beside = |suffix: &str| {
            let mut path = OsString::from(dir.as_os_str());
            path.push(suffix);
            PathBuf::from(path)
        };
        Self {
            new: beside(".new"),
            old: beside(".old"),
        }
    }
}

/// An entry of `dir` that no release installs, if it has one.
///
/// # Errors
///
/// When `dir` cannot be listed.
pub(super) fn foreign_entry(dir: &Path) -> io::Result<Option<OsString>> {
    Ok(names(dir)?
        .into_iter()
        .find(|name| name != FOLDER_METADATA && !is_release_entry(name)))
}

/// Remove `path` if an earlier update or install left it there.
///
/// # Errors
///
/// When `path` holds anything a release does not, or cannot be removed.
pub(super) fn clear(path: &Path) -> io::Result<()> {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return Ok(());
    };
    if !meta.is_dir() || foreign_entry(path)?.is_some() {
        return Err(io::Error::other(format!(
            "{} is in the way and holds files that are not part of a Concinnity release; \
             move it aside and try again",
            path.display()
        )));
    }
    fs::remove_dir_all(path).map_err(|e| {
        io::Error::new(
            e.kind(),
            format!(
                "could not remove {}: {e}; close any running cn or concinnity and try again",
                path.display()
            ),
        )
    })
}

/// Move the release entries of `dir` into a new `old` directory, then every
/// entry of `staged` into `dir`, with `rename`. When a move fails, the moves
/// made so far are undone.
///
/// # Errors
///
/// When `old` cannot be created or a move fails.
pub(super) fn replace(
    dir: &Path,
    staged: &Path,
    old: &Path,
    mut rename: impl FnMut(&Path, &Path) -> io::Result<()>,
) -> io::Result<()> {
    let outgoing: Vec<OsString> = names(dir)?
        .into_iter()
        .filter(|name| is_release_entry(name))
        .collect();
    let incoming = names(staged)?;
    fs::create_dir(old).map_err(|e| with_path(&e, old))?;

    let mut moved_out = Vec::new();
    let mut moved_in = Vec::new();
    let moved = move_all(&outgoing, dir, old, &mut rename, &mut moved_out)
        .and_then(|()| move_all(&incoming, staged, dir, &mut rename, &mut moved_in));
    let Err(failure) = moved else {
        return Ok(());
    };

    let mut stranded = Vec::new();
    for name in moved_in.iter().rev() {
        let _left = rename(&dir.join(name), &staged.join(name));
    }
    for name in moved_out.iter().rev() {
        if rename(&old.join(name), &dir.join(name)).is_err() {
            stranded.push(name.to_string_lossy().into_owned());
        }
    }
    if stranded.is_empty() {
        return Err(failure);
    }
    Err(io::Error::other(format!(
        "{failure}; {} could not be put back and {} in {}",
        stranded.join(", "),
        if stranded.len() == 1 { "is" } else { "are" },
        old.display()
    )))
}

fn move_all(
    names: &[OsString],
    from: &Path,
    to: &Path,
    rename: &mut impl FnMut(&Path, &Path) -> io::Result<()>,
    moved: &mut Vec<OsString>,
) -> io::Result<()> {
    for name in names {
        let source = from.join(name);
        let target = to.join(name);
        rename(&source, &target).map_err(|e| {
            io::Error::new(
                e.kind(),
                format!(
                    "could not move {} to {}: {e}",
                    source.display(),
                    target.display()
                ),
            )
        })?;
        moved.push(name.clone());
    }
    Ok(())
}

// The names in `dir`, sorted so every move happens in a fixed order.
fn names(dir: &Path) -> io::Result<Vec<OsString>> {
    let mut names = fs::read_dir(dir)
        .map_err(|e| with_path(&e, dir))?
        .map(|entry| entry.map(|entry| entry.file_name()))
        .collect::<io::Result<Vec<_>>>()
        .map_err(|e| with_path(&e, dir))?;
    names.sort();
    Ok(names)
}

fn with_path(e: &io::Error, path: &Path) -> io::Error {
    io::Error::new(e.kind(), format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tree(root: &Path, files: &[(&str, &str)]) {
        fs::create_dir_all(root).unwrap();
        for (name, body) in files {
            fs::write(root.join(name), body).unwrap();
        }
    }

    fn contents(dir: &Path) -> Vec<(String, String)> {
        names(dir)
            .unwrap()
            .into_iter()
            .map(|name| {
                let body = fs::read_to_string(dir.join(&name)).unwrap();
                (name.to_string_lossy().into_owned(), body)
            })
            .collect()
    }

    fn pairs(files: &[(&str, &str)]) -> Vec<(String, String)> {
        files
            .iter()
            .map(|(name, body)| ((*name).to_string(), (*body).to_string()))
            .collect()
    }

    #[test]
    fn staging_sits_beside_the_install() {
        let aside = Aside::of(Path::new("/home/me/.local/share/concinnity/bin"));
        assert_eq!(
            aside.new,
            Path::new("/home/me/.local/share/concinnity/bin.new")
        );
        assert_eq!(
            aside.old,
            Path::new("/home/me/.local/share/concinnity/bin.old")
        );
    }

    #[test]
    fn only_a_release_s_entries_make_a_release_install() {
        let dir = tempfile::tempdir().unwrap();
        tree(
            dir.path(),
            &[
                ("cn", ""),
                ("concinnity.exe", ""),
                ("concinnity-player", ""),
                ("LICENSE", ""),
                (".DS_Store", ""),
            ],
        );
        assert_eq!(foreign_entry(dir.path()).unwrap(), None);
        fs::write(dir.path().join("cargo"), "").unwrap();
        assert_eq!(
            foreign_entry(dir.path()).unwrap(),
            Some(OsString::from("cargo"))
        );
    }

    #[test]
    fn clearing_removes_a_leftover_release_but_not_other_files() {
        let dir = tempfile::tempdir().unwrap();
        let leftover = dir.path().join("bin.old");
        tree(&leftover, &[("cn", "old")]);
        clear(&leftover).unwrap();
        assert!(!leftover.exists());
        clear(&leftover).unwrap();

        let foreign = dir.path().join("bin.new");
        tree(&foreign, &[("notes.txt", "mine")]);
        let refused = clear(&foreign).unwrap_err();
        assert!(refused.to_string().contains("is in the way"), "{refused}");
        assert!(foreign.join("notes.txt").exists());
    }

    #[test]
    fn a_replace_moves_the_old_release_aside_and_the_new_one_in() {
        let dir = tempfile::tempdir().unwrap();
        let install = dir.path().join("bin");
        let staged = dir.path().join("bin.new");
        let old = dir.path().join("bin.old");
        tree(
            &install,
            &[
                ("cn", "cn 1"),
                ("concinnity-player", "player 1"),
                ("LICENSE", "license 1"),
                (".DS_Store", "finder"),
            ],
        );
        tree(
            &staged,
            &[
                ("cn", "cn 2"),
                ("concinnity", "player 2"),
                ("LICENSE", "license 2"),
            ],
        );

        replace(&install, &staged, &old, |from, to| fs::rename(from, to)).unwrap();

        assert_eq!(
            contents(&install),
            pairs(&[
                (".DS_Store", "finder"),
                ("LICENSE", "license 2"),
                ("cn", "cn 2"),
                ("concinnity", "player 2"),
            ])
        );
        assert_eq!(
            contents(&old),
            pairs(&[
                ("LICENSE", "license 1"),
                ("cn", "cn 1"),
                ("concinnity-player", "player 1"),
            ])
        );
        assert!(names(&staged).unwrap().is_empty());
    }

    #[test]
    fn a_failed_move_puts_the_old_release_back() {
        let dir = tempfile::tempdir().unwrap();
        let install = dir.path().join("bin");
        let staged = dir.path().join("bin.new");
        let old = dir.path().join("bin.old");
        tree(&install, &[("cn", "cn 1"), ("concinnity", "player 1")]);
        tree(&staged, &[("cn", "cn 2"), ("concinnity", "player 2")]);

        // Both old entries move out and the first new one moves in; the
        // second new one is refused.
        let mut moves = 0;
        let failed = replace(&install, &staged, &old, |from, to| {
            moves += 1;
            if moves == 4 {
                return Err(io::Error::from(io::ErrorKind::PermissionDenied));
            }
            fs::rename(from, to)
        })
        .unwrap_err();

        assert!(failed.to_string().contains("could not move"), "{failed}");
        assert_eq!(
            contents(&install),
            pairs(&[("cn", "cn 1"), ("concinnity", "player 1")])
        );
        assert_eq!(
            contents(&staged),
            pairs(&[("cn", "cn 2"), ("concinnity", "player 2")])
        );
        assert!(names(&old).unwrap().is_empty());
    }

    #[test]
    fn a_rollback_that_fails_says_where_the_old_release_is() {
        let dir = tempfile::tempdir().unwrap();
        let install = dir.path().join("bin");
        let staged = dir.path().join("bin.new");
        let old = dir.path().join("bin.old");
        tree(&install, &[("cn", "cn 1")]);
        tree(&staged, &[("cn", "cn 2")]);

        // The old `cn` moves out, then every later move is refused.
        let mut moves = 0;
        let failed = replace(&install, &staged, &old, |from, to| {
            moves += 1;
            if moves > 1 {
                return Err(io::Error::from(io::ErrorKind::PermissionDenied));
            }
            fs::rename(from, to)
        })
        .unwrap_err();

        let message = failed.to_string();
        assert!(
            message.contains("cn could not be put back and is in"),
            "{message}"
        );
        assert_eq!(contents(&old), pairs(&[("cn", "cn 1")]));
    }
}
