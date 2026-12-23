//! The tool's own folder in the user's home directory, `~/.concinnity`: the
//! installed release, the GPU lock, the tool's settings and the record of the
//! running server live there.

use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use concinnity_host::store::atomic::replace_durable_with;

// The folder's name in the home directory. A project keeps its own settings in
// a folder of the same name, which is why the home directory is no project.
const FOLDER: &str = ".concinnity";

// Where the tool's folder is for this process when it is not the home
// directory's: the one a host named, or the folder an earlier version kept
// while `adopt_earlier` could not move it, so this run reads and writes what
// the person already has.
static ELSEWHERE: OnceLock<PathBuf> = OnceLock::new();

/// The tool's folder, `None` when this machine has no home directory.
pub(crate) fn dir() -> Option<PathBuf> {
    match ELSEWHERE.get() {
        Some(folder) => Some(folder.clone()),
        None => in_home(),
    }
}

#[cfg(not(test))]
fn in_home() -> Option<PathBuf> {
    Some(std::env::home_dir()?.join(FOLDER))
}

// A test's is its process's own, so none reads or writes the person's.
#[cfg(test)]
#[expect(clippy::unnecessary_wraps, reason = "as the one outside tests")]
fn in_home() -> Option<PathBuf> {
    Some(concinnity_testing::shared_state_dir("concinnity-cli-tools"))
}

/// Keep the tool's folder at `folder` for the rest of the process. The first
/// call wins.
pub(crate) fn keep_in(folder: PathBuf) {
    let _first = ELSEWHERE.set(folder);
}

/// Move the folder an earlier version kept to where the tool's folder is now,
/// so its settings, installed release, demo and vendored tools carry over.
/// Where the tool's folder is there already, each entry it lacks moves into
/// it, and what it has already stays behind and is named. A folder that cannot
/// be moved at all, such as one a running program is in, stays this run's and
/// is tried again on the next. Called as the process starts, before anything
/// reads the folder.
///
/// A move is told to the person here, since it happens once. What is left
/// behind is returned as a warning for the caller to print, since every start
/// finds it again, one that starts the process over included.
pub(crate) fn adopt_earlier() -> Option<String> {
    let home = std::env::home_dir()?;
    let earlier = earlier_data_home(&home).join("concinnity");
    let now = home.join(FOLDER);
    match adopt(&earlier, &now) {
        Ok(adopted) => {
            if adopted.moved {
                eprintln!(
                    "Moved cn's files from {} to {}.\nRestart any cn that is still running: \
                     an older one keeps writing to the folder they were in.",
                    earlier.display(),
                    now.display()
                );
            }
            (!adopted.left.is_empty()).then(|| {
                format!(
                    "{} still holds {}, which cn no longer reads: {} has its own, or they \
                     could not be moved. Delete the folder once you need nothing from it.",
                    earlier.display(),
                    adopted.left.join(", "),
                    now.display()
                )
            })
        }
        Err(e) => {
            let warning = format!(
                "could not move {} to {} ({e}); cn keeps using it until it can",
                earlier.display(),
                now.display()
            );
            keep_in(earlier);
            Some(warning)
        }
    }
}

// What adopting an earlier folder did.
#[derive(Debug, Default, PartialEq, Eq)]
struct Adopted {
    // Whether anything moved.
    moved: bool,
    // The entries left in the earlier folder, by name.
    left: Vec<String>,
}

// Move `earlier` to `now` whole when `now` is not there, else each entry of
// `earlier` that `now` lacks, removing `earlier` once it is empty. Nothing in
// `now` is replaced.
fn adopt(earlier: &Path, now: &Path) -> io::Result<Adopted> {
    if !earlier.is_dir() {
        return Ok(Adopted::default());
    }
    if !present(now) {
        match carry(earlier, now) {
            Ok(()) => {
                return Ok(Adopted {
                    moved: true,
                    left: Vec::new(),
                });
            }
            // Another `cn` starting beside this one may have moved it first.
            Err(_) if !earlier.is_dir() => return Ok(Adopted::default()),
            Err(e) if !present(now) => return Err(e),
            Err(_) => {}
        }
    }
    merge(earlier, now)
}

// Move each entry of `earlier` that `now` lacks into it, and remove `earlier`
// once it is empty.
fn merge(earlier: &Path, now: &Path) -> io::Result<Adopted> {
    let entries = match std::fs::read_dir(earlier) {
        Ok(entries) => entries,
        // Another `cn` starting beside this one moved the folder whole.
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Adopted::default()),
        Err(e) => return Err(e),
    };
    let mut adopted = Adopted::default();
    for entry in entries {
        let entry = entry?;
        let name = entry.file_name();
        let to = now.join(&name);
        if !present(&to) && carry(&entry.path(), &to).is_ok() {
            adopted.moved = true;
        } else {
            adopted.left.push(name.to_string_lossy().into_owned());
        }
    }
    adopted.left.sort_unstable();
    if adopted.left.is_empty() {
        let _left_when_refilled = std::fs::remove_dir(earlier);
    }
    Ok(adopted)
}

// Whether anything is at `path`, a link that leads nowhere included.
pub(crate) fn present(path: &Path) -> bool {
    path.symlink_metadata().is_ok()
}

// Move the file or folder `from` to `to`, by a copy when they are on two
// file systems.
pub(crate) fn carry(from: &Path, to: &Path) -> io::Result<()> {
    match std::fs::rename(from, to) {
        Err(e) if e.kind() == io::ErrorKind::CrossesDevices => copy_over(from, to),
        outcome => outcome,
    }
}

// Copy `from` to `to` and remove `from` once the copy holds all of it. The
// copy is made beside `to` and moved into place whole, so one that fails
// leaves `from` as it was and nothing of its own at `to`.
//
// The copy is staged under this process's id, so of two `cn` starting at once
// each removes only what it staged. The one whose copy does not go into place
// removes `from` only when the copy that did holds all of it. A staged copy a
// process died on stays beside `to` under that name: nothing reads it, and no
// other process removes it, as it cannot tell it from one being made.
fn copy_over(from: &Path, to: &Path) -> io::Result<()> {
    let mut staged = to.as_os_str().to_owned();
    staged.push(format!(".incoming-{}", std::process::id()));
    let staged = PathBuf::from(staged);
    let placed = remove(&staged)
        .and_then(|()| copy(from, &staged))
        .and_then(|()| same(from, &staged))
        .and_then(|()| place(&staged, to));
    if let Err(e) = placed {
        let _partial = remove(&staged);
        // Another `cn` may have put its own copy there first.
        same(from, to).map_err(|_incomplete| e)?;
    }
    // What cannot be removed is named as left behind on the next start.
    let _kept = remove(from);
    Ok(())
}

// Move the staged copy `staged` to `to`, where nothing may be yet.
fn place(staged: &Path, to: &Path) -> io::Result<()> {
    if present(to) {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!("{} is there already", to.display()),
        ));
    }
    std::fs::rename(staged, to)
}

// Copy the file, link or folder `from` to `to`. A link is copied as the link
// it is, wherever it leads.
fn copy(from: &Path, to: &Path) -> io::Result<()> {
    let kind = from.symlink_metadata()?.file_type();
    if kind.is_symlink() {
        return link(from, to);
    }
    if !kind.is_dir() {
        return std::fs::copy(from, to).map(|_bytes| ());
    }
    std::fs::create_dir(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        copy(&entry.path(), &to.join(entry.file_name()))?;
    }
    Ok(())
}

// Make `to` a link to what the link `from` names.
#[cfg(unix)]
fn link(from: &Path, to: &Path) -> io::Result<()> {
    std::os::unix::fs::symlink(std::fs::read_link(from)?, to)
}

#[cfg(windows)]
fn link(from: &Path, to: &Path) -> io::Result<()> {
    let target = std::fs::read_link(from)?;
    if from.is_dir() {
        std::os::windows::fs::symlink_dir(target, to)
    } else {
        std::os::windows::fs::symlink_file(target, to)
    }
}

// Remove the file, link or folder at `path`, if one is there.
fn remove(path: &Path) -> io::Result<()> {
    let removed = match path.symlink_metadata() {
        Ok(found) if found.file_type().is_dir() => std::fs::remove_dir_all(path),
        Ok(_) => std::fs::remove_file(path),
        Err(e) => Err(e),
    };
    match removed {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        outcome => outcome,
    }
}

// Fail unless `copy` holds every file of `original`, each as long, and every
// link, each naming what the original names.
fn same(original: &Path, copy: &Path) -> io::Result<()> {
    let differs = |what: String| {
        Err(io::Error::other(format!(
            "the copy of {} {what}",
            original.display()
        )))
    };
    let (found, copied) = (original.symlink_metadata()?, copy.symlink_metadata()?);
    let kind = found.file_type();
    if kind.is_symlink() {
        return if std::fs::read_link(original)? == std::fs::read_link(copy)? {
            Ok(())
        } else {
            differs("is another link".to_string())
        };
    }
    if !kind.is_dir() {
        return if found.len() == copied.len() {
            Ok(())
        } else {
            differs(format!("is {} bytes, not {}", copied.len(), found.len()))
        };
    }
    for entry in std::fs::read_dir(original)? {
        let entry = entry?;
        same(&entry.path(), &copy.join(entry.file_name()))?;
    }
    Ok(())
}

// Where an earlier version kept the tool's folder: `$XDG_DATA_HOME`, else
// `~/.local/share`, on Linux and the other Unixes.
#[cfg(all(unix, not(target_os = "macos")))]
#[expect(
    clippy::disallowed_methods,
    reason = "the XDG base directories are published as environment variables"
)]
fn earlier_data_home(home: &Path) -> PathBuf {
    std::env::var_os("XDG_DATA_HOME")
        .filter(|dir| !dir.is_empty())
        .map_or_else(|| home.join(".local").join("share"), PathBuf::from)
}

// `~/.local/share` on macOS, and `%USERPROFILE%\.local\share` on Windows.
#[cfg(any(target_os = "macos", not(unix)))]
fn earlier_data_home(home: &Path) -> PathBuf {
    home.join(".local").join("share")
}

/// Refuse `folder` as a project when it is the person's home directory, whose
/// `.concinnity` folder is the tool's own and not a project's.
///
/// # Errors
///
/// When `folder` is the home directory.
pub(crate) fn refuse_home(folder: &Path) -> io::Result<()> {
    refuse_home_at(folder, std::env::home_dir().as_deref())
}

fn refuse_home_at(folder: &Path, home: Option<&Path>) -> io::Result<()> {
    let Some(home) = home.filter(|home| is_home_at(folder, home)) else {
        return Ok(());
    };
    // Named as the system names it, not where it really is, which on Windows
    // is a path no person writes.
    Err(io::Error::new(
        io::ErrorKind::InvalidInput,
        format!(
            "{} is your home directory, which cn does not use as a project: it keeps its \
             own files in {FOLDER} there. Make a folder for the project and run cn in it",
            home.display()
        ),
    ))
}

/// Whether `folder` is the person's home directory, which is no project.
pub(crate) fn is_home(folder: &Path) -> bool {
    std::env::home_dir().is_some_and(|home| is_home_at(folder, &home))
}

// Whether `folder` and `home` are one folder, wherever each is named from.
fn is_home_at(folder: &Path, home: &Path) -> bool {
    let real = |path: &Path| path.canonicalize().ok();
    matches!((real(folder), real(home)), (Some(folder), Some(home)) if folder == home)
}

/// `path` as a person reads it: one in their home directory starts with `~`,
/// and any other is as it was.
pub(crate) fn shown(path: &Path) -> PathBuf {
    std::env::home_dir().map_or_else(|| path.to_path_buf(), |home| shown_from(path, &home))
}

// A canonical path is under the home directory's canonical one, which on
// Windows is spelled another way.
fn shown_from(path: &Path, home: &Path) -> PathBuf {
    path.strip_prefix(home)
        .ok()
        .or_else(|| path.strip_prefix(home.canonicalize().ok()?).ok())
        .map_or_else(|| path.to_path_buf(), |rest| Path::new("~").join(rest))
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

    // An earlier version's folder is carried over whole while the new one is
    // not there. Where it is, as after a fresh install or a second start, what
    // it lacks moves in and what it has is neither replaced nor lost.
    #[test]
    fn an_earlier_folder_moves_over_and_replaces_nothing() {
        let dir = TempTree::new();
        dir.write("old/settings.json", b"kept");
        dir.write("old/release/concinnity", b"");
        let (earlier, now) = (dir.join("old"), dir.join("new"));
        let whole = adopt(&earlier, &now).unwrap();
        assert!(whole.moved && whole.left.is_empty(), "{whole:?}");
        assert!(!earlier.exists());
        assert_eq!(std::fs::read(now.join("settings.json")).unwrap(), b"kept");
        assert!(now.join("release/concinnity").exists());

        dir.write("old/settings.json", b"stale");
        dir.write("old/demo/app.jsonl", b"demo");
        let merged = adopt(&earlier, &now).unwrap();
        assert!(merged.moved);
        assert_eq!(merged.left, ["settings.json"]);
        assert_eq!(std::fs::read(now.join("settings.json")).unwrap(), b"kept");
        assert_eq!(std::fs::read(now.join("demo/app.jsonl")).unwrap(), b"demo");
        assert_eq!(
            std::fs::read(earlier.join("settings.json")).unwrap(),
            b"stale"
        );
        let settled = adopt(&earlier, &now).unwrap();
        assert!(!settled.moved, "nothing more moves on a later start");
        assert_eq!(settled.left, ["settings.json"]);

        std::fs::remove_file(earlier.join("settings.json")).unwrap();
        dir.write("old/gpu.lock", b"");
        assert!(adopt(&earlier, &now).unwrap().left.is_empty());
        assert!(!earlier.exists(), "emptied, it goes");
        let none = adopt(&dir.join("missing"), &dir.join("fresh")).unwrap();
        assert_eq!(none, Adopted::default());
        assert!(!dir.join("fresh").exists());
        // As when another `cn` moves the folder whole just before the merge.
        let gone = merge(&dir.join("missing"), &now).unwrap();
        assert_eq!(gone, Adopted::default());
    }

    // Across file systems a folder is copied, and goes only once the copy
    // holds all of it.
    #[test]
    fn a_copy_takes_the_place_of_a_move() {
        let dir = TempTree::new();
        dir.write("old/release/concinnity", b"player");
        dir.write("old/settings.json", b"{}");
        let (from, to) = (dir.join("old"), dir.join("new"));
        // A link that leads nowhere is copied as it is, not followed.
        #[cfg(unix)]
        std::os::unix::fs::symlink("gone", from.join("release/link")).unwrap();
        copy_over(&from, &to).unwrap();
        assert!(!from.exists());
        #[cfg(unix)]
        assert_eq!(
            std::fs::read_link(to.join("release/link")).unwrap(),
            Path::new("gone")
        );
        assert_eq!(
            std::fs::read(to.join("release/concinnity")).unwrap(),
            b"player"
        );
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);

        // Beaten to it by another `cn`, this one removes the original only
        // when the copy in place holds all of it, and never what it placed.
        dir.write("old/release/concinnity", b"player");
        dir.write("old/settings.json", b"{}");
        dir.write("old/demo/app.jsonl", b"later");
        let beaten = copy_over(&from, &to).unwrap_err();
        assert_eq!(beaten.kind(), io::ErrorKind::AlreadyExists);
        assert!(from.join("demo/app.jsonl").exists(), "nothing is lost");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
        std::fs::remove_dir_all(from.join("demo")).unwrap();
        copy_over(&from, &to).unwrap();
        assert!(!from.exists());
        assert!(to.join("release/concinnity").exists());

        dir.write("old/settings.json", b"{}");
        dir.write("short/settings.json", b"");
        let short = same(&from, &dir.join("short")).unwrap_err();
        assert!(short.to_string().contains("0 bytes"), "{short}");
        assert!(same(&from, &dir.join("missing")).is_err());
    }

    #[test]
    fn the_home_directory_is_refused_as_a_project() {
        let dir = TempTree::new();
        dir.write("person/games/app.jsonl", b"");
        let home = dir.join("person");
        let refused = refuse_home_at(&home.join("games/.."), Some(&home)).unwrap_err();
        let named = format!("{} is your home", home.display());
        assert!(refused.to_string().starts_with(&named), "{refused}");
        refuse_home_at(&home.join("games"), Some(&home)).unwrap();
        refuse_home_at(&home, None).unwrap();
    }

    #[test]
    fn a_path_in_the_home_directory_is_shown_from_it() {
        let dir = TempTree::new();
        dir.write("person/arena/app.jsonl", b"");
        dir.write("personal/app.jsonl", b"");
        let home = dir.join("person");
        let kept = home.join(FOLDER).join("settings.json");
        let short = Path::new("~").join(FOLDER).join("settings.json");
        assert_eq!(shown_from(&kept, &home), short);
        // As a project's folder is kept, which on Windows is a verbatim path.
        let arena = home.join("arena").canonicalize().unwrap();
        assert_eq!(shown_from(&arena, &home), Path::new("~").join("arena"));
        let outside = dir.join("personal/app.jsonl");
        assert_eq!(shown_from(&outside, &home), outside);
    }
}
