//! Replacing the release a zip was unpacked to, entry by entry.
//!
//! A running program can be moved on every host, but on Windows the directory
//! it runs from cannot, so `cn` replaces its own install one entry at a time
//! rather than swapping the directory whole.

use std::ffi::{OsStr, OsString};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

// What a release installs, or an earlier release did, so an update never
// moves a user's own files. The same list as the install scripts'.
const FILES: [&str; 4] = ["dxc", "LICENSE", "README.md", "THIRD-PARTY-NOTICES.md"];
const PROGRAMS: [&str; 3] = ["cn", "concinnity", "concinnity-player"];

// Folder metadata macOS may add, which is neither a release's nor moved.
pub(super) const FOLDER_METADATA: &str = ".DS_Store";

fn is_release_entry(name: &OsStr) -> bool {
    let Some(name) = name.to_str() else {
        return false;
    };
    FILES.contains(&name) || PROGRAMS.contains(&name.strip_suffix(".exe").unwrap_or(name))
}

/// The paths beside an install that an update locks, stages the new release
/// in and moves the old one aside to.
pub(super) struct Aside {
    pub(super) lock: PathBuf,
    pub(super) new: PathBuf,
    pub(super) incoming: PathBuf,
    pub(super) old: PathBuf,
}

impl Aside {
    /// The paths for the install in `dir`: `<dir>.new` and `<dir>.old`, as the
    /// install scripts name theirs, the directory the unpacker assembles
    /// `<dir>.new` in, and `<dir>.lock`.
    pub(super) fn of(dir: &Path) -> Self {
        let beside = |suffix: &str| {
            let mut path = OsString::from(dir.as_os_str());
            path.push(suffix);
            PathBuf::from(path)
        };
        let new = beside(".new");
        Self {
            lock: beside(".lock"),
            incoming: concinnity_api::vendor::staging_dir(&new),
            new,
            old: beside(".old"),
        }
    }
}

/// Hold `path` locked for as long as the returned file is open, so two
/// updates of one install never clear each other's files.
///
/// # Errors
///
/// When another update or install script holds the lock, or the file cannot be opened.
pub(super) fn lock(path: &Path) -> io::Result<fs::File> {
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path)
        .map_err(|e| with_path(&e, path))?;
    match file.try_lock() {
        Ok(()) => Ok(file),
        Err(fs::TryLockError::WouldBlock) => Err(io::Error::other(format!(
            "another install or cn update is running ({} is locked)",
            path.display()
        ))),
        Err(fs::TryLockError::Error(e)) => Err(with_path(&e, path)),
    }
}

/// The `cargo install` root whose `bin` directory `dir` is, found by the
/// records cargo keeps beside `bin`.
pub(super) fn cargo_root(dir: &Path) -> Option<&Path> {
    let root = dir.parent()?;
    let recorded = [".crates.toml", ".crates2.json"]
        .iter()
        .any(|record| root.join(record).is_file());
    (dir.file_name() == Some(OsStr::new("bin")) && recorded).then_some(root)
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
    clear_if(path, |dir| Ok(foreign_entry(dir)?.is_none()))
}

/// Remove the folder a release is unpacked in, if an interrupted update left
/// it there. It may also hold the release's own named folder.
///
/// # Errors
///
/// When `path` holds anything a release does not, or cannot be removed.
pub(super) fn clear_scratch(path: &Path) -> io::Result<()> {
    clear_if(path, |dir| {
        for name in names(dir)? {
            let entry = dir.join(&name);
            // The unpacker extracts a release's `concinnity-<version>-<host>` folder here.
            let release_folder = name.to_str().is_some_and(|n| n.starts_with("concinnity-"))
                && fs::symlink_metadata(&entry).is_ok_and(|meta| meta.is_dir())
                && foreign_entry(&entry)?.is_none();
            if name != FOLDER_METADATA && !is_release_entry(&name) && !release_folder {
                return Ok(false);
            }
        }
        Ok(true)
    })
}

// Remove the directory at `path` when `owned` says an update left it.
fn clear_if(path: &Path, owned: impl Fn(&Path) -> io::Result<bool>) -> io::Result<()> {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return Ok(());
    };
    if !meta.is_dir() || !owned(path)? {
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

/// How a file or folder is moved, a parameter so a test can stop an update at
/// any move.
pub(super) type Rename<'a> = &'a mut dyn FnMut(&Path, &Path) -> io::Result<()>;

/// Move the release entries of `install` into a new `old` directory, then every
/// entry of `staged` into `install`, with `rename`. When a move fails, the moves
/// made so far are undone, in reverse. `cn` is the last entry moved out and the
/// last moved in, so an interrupted update never leaves a new `cn` without the
/// rest of the release.
///
/// # Errors
///
/// When `old` cannot be created or a move fails.
pub(super) fn replace(
    install: &Path,
    staged: &Path,
    old: &Path,
    rename: Rename<'_>,
) -> io::Result<()> {
    let mut outgoing: Vec<OsString> = names(install)?
        .into_iter()
        .filter(|name| is_release_entry(name))
        .collect();
    outgoing.sort_by_key(|name| is_cn(name));
    let mut incoming = names(staged)?;
    incoming.sort_by_key(|name| is_cn(name));
    fs::create_dir(old).map_err(|e| with_path(&e, old))?;

    let outgoing: Vec<Move> = outgoing
        .iter()
        .map(|name| (install.join(name), old.join(name)))
        .collect();
    let incoming: Vec<Move> = incoming
        .iter()
        .map(|name| (staged.join(name), install.join(name)))
        .collect();
    let mut moved_out = 0;
    let mut moved_in = 0;
    let moved = move_all(&outgoing, rename, &mut moved_out)
        .and_then(|()| move_all(&incoming, rename, &mut moved_in));
    let Err(failure) = moved else {
        return Ok(());
    };

    let mut stranded = Vec::new();
    for (from, to) in incoming.iter().take(moved_in).rev() {
        let _left = rename(to, from);
    }
    for (from, to) in outgoing.iter().take(moved_out).rev() {
        if rename(to, from).is_err() {
            stranded.extend(
                from.file_name()
                    .map(|name| name.to_string_lossy().into_owned()),
            );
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

fn is_cn(name: &OsStr) -> bool {
    name == "cn" || name == "cn.exe"
}

// A move's source and target.
type Move = (PathBuf, PathBuf);

fn move_all(moves: &[Move], rename: Rename<'_>, moved: &mut usize) -> io::Result<()> {
    for (source, target) in moves {
        rename(source, target).map_err(|e| {
            io::Error::new(
                e.kind(),
                format!(
                    "could not move {} to {}: {e}",
                    source.display(),
                    target.display()
                ),
            )
        })?;
        *moved += 1;
    }
    Ok(())
}

// The names in `dir`, sorted so every move happens in a fixed order.
pub(super) fn names(dir: &Path) -> io::Result<Vec<OsString>> {
    let mut names = fs::read_dir(dir)
        .map_err(|e| with_path(&e, dir))?
        .map(|entry| entry.map(|entry| entry.file_name()))
        .collect::<io::Result<Vec<_>>>()
        .map_err(|e| with_path(&e, dir))?;
    names.sort();
    Ok(names)
}

pub(super) fn with_path(e: &io::Error, path: &Path) -> io::Error {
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
        let aside = Aside::of(Path::new("/home/me/.concinnity/bin"));
        assert_eq!(aside.lock, Path::new("/home/me/.concinnity/bin.lock"));
        assert_eq!(aside.new, Path::new("/home/me/.concinnity/bin.new"));
        assert_eq!(
            aside.incoming,
            Path::new("/home/me/.concinnity/.bin.new.incoming")
        );
        assert_eq!(aside.old, Path::new("/home/me/.concinnity/bin.old"));
    }

    #[test]
    fn a_second_update_of_one_install_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bin.lock");
        let held = lock(&path).unwrap();
        let refused = lock(&path).unwrap_err();
        assert!(
            refused.to_string().contains("another install or cn update"),
            "{refused}"
        );
        drop(held);
        lock(&path).unwrap();
    }

    #[test]
    fn a_cargo_install_root_is_recognized_by_its_records() {
        let dir = tempfile::tempdir().unwrap();
        let bin = dir.path().join("bin");
        tree(&bin, &[("cn", ""), ("concinnity", "")]);
        assert_eq!(cargo_root(&bin), None);
        fs::write(dir.path().join(".crates2.json"), "{}").unwrap();
        assert_eq!(cargo_root(&bin), Some(dir.path()));

        let elsewhere = dir.path().join("tools");
        tree(&elsewhere, &[("cn", "")]);
        assert_eq!(cargo_root(&elsewhere), None);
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
    fn clearing_the_scratch_folder_accepts_a_release_s_named_folder() {
        let dir = tempfile::tempdir().unwrap();
        let scratch = dir.path().join(".bin.new.incoming");
        tree(
            &scratch.join("concinnity-0.21.0-linux-x86_64"),
            &[("cn", ""), ("LICENSE", "")],
        );
        clear_scratch(&scratch).unwrap();
        assert!(!scratch.exists());

        tree(&scratch, &[("notes.txt", "mine")]);
        let refused = clear_scratch(&scratch).unwrap_err();
        assert!(refused.to_string().contains("is in the way"), "{refused}");
        assert!(scratch.join("notes.txt").exists());

        let nested = dir.path().join(".tools.new.incoming");
        tree(&nested.join("project"), &[("notes.txt", "mine")]);
        assert!(clear_scratch(&nested).is_err());
        assert!(nested.join("project").join("notes.txt").exists());

        let unnamed = dir.path().join(".apps.new.incoming");
        tree(&unnamed.join("game"), &[("README.md", "mine")]);
        assert!(clear_scratch(&unnamed).is_err());
        assert!(unnamed.join("game").join("README.md").exists());
    }

    #[test]
    fn cn_moves_last_out_and_last_in() {
        let dir = tempfile::tempdir().unwrap();
        let install = dir.path().join("bin");
        let staged = dir.path().join("bin.new");
        let old = dir.path().join("bin.old");
        tree(&install, &[("cn", ""), ("concinnity", ""), ("dxc", "")]);
        tree(&staged, &[("cn", ""), ("concinnity", ""), ("dxc", "")]);

        let mut moves = Vec::new();
        replace(&install, &staged, &old, &mut |from, to| {
            moves.push(from.file_name().unwrap().to_string_lossy().into_owned());
            fs::rename(from, to)
        })
        .unwrap();

        assert_eq!(
            moves,
            ["concinnity", "dxc", "cn", "concinnity", "dxc", "cn"]
        );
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

        replace(&install, &staged, &old, &mut |from, to| {
            fs::rename(from, to)
        })
        .unwrap();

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
        let failed = replace(&install, &staged, &old, &mut |from, to| {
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
        let failed = replace(&install, &staged, &old, &mut |from, to| {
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
