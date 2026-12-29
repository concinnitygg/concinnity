//! The tool's own folder in the user's home directory, `~/.concinnity`: the
//! installed releases, the GPU lock, the tool's settings and the record of the
//! running server live there.

use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use concinnity_host::store::atomic::replace_durable_with;

// The folder's name in the home directory. A project keeps its own settings in
// a folder of the same name, which is why the home directory is no project.
const FOLDER: &str = ".concinnity";

// Where the tool's folder is for this process when a host named another than
// the home directory's.
static ELSEWHERE: OnceLock<PathBuf> = OnceLock::new();

/// The tool's folder, `None` when this machine has no home directory.
pub fn dir() -> Option<PathBuf> {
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
    Some(concinnity_testing::shared_state_dir("concinnity-api-tools"))
}

/// Keep the tool's folder at `folder` for the rest of the process. The first
/// call wins.
pub(crate) fn keep_in(folder: PathBuf) {
    let _first = ELSEWHERE.set(folder);
}

/// Whether anything is at `path`, a link that leads nowhere included.
pub fn present(path: &Path) -> bool {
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
pub(crate) fn remove(path: &Path) -> io::Result<()> {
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

/// Refuse `folder` as a project when it is the person's home directory, whose
/// `.concinnity` folder is the tool's own and not a project's.
///
/// # Errors
///
/// When `folder` is the home directory, or what it is cannot be told.
pub(crate) fn refuse_home(folder: &Path) -> io::Result<()> {
    refuse_home_at(folder, std::env::home_dir().as_deref())
}

fn refuse_home_at(folder: &Path, home: Option<&Path>) -> io::Result<()> {
    let Some(home) = home else {
        return Ok(());
    };
    match one_folder(folder, home) {
        Some(false) => Ok(()),
        None => Err(untold(folder)),
        // Named as the system names it, not where it really is, which on
        // Windows is a path no person writes.
        Some(true) => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "{} is your home directory, which cn does not use as a project: it keeps \
                 its own files in {FOLDER} there. Make a folder for the project and run cn \
                 in it",
                home.display()
            ),
        )),
    }
}

/// Refuse `folder` as a project when it is the home directory, by
/// `refuse_home`, or is the tool's own folder or in it: what is kept there,
/// the demo included, is the tool's, and no project for a person or an agent to
/// work in.
///
/// # Errors
///
/// When `folder` is either, or what it is cannot be told.
pub fn refuse_as_project(folder: &Path) -> io::Result<()> {
    refuse_home(folder)?;
    refuse_own_at(folder, dir().as_deref())
}

fn refuse_own_at(folder: &Path, own: Option<&Path>) -> io::Result<()> {
    let Some(own) = own else {
        return Ok(());
    };
    match within(folder, own) {
        Some(false) => Ok(()),
        None => Err(untold(folder)),
        Some(true) => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "{} is in {}, where cn keeps its own files, so it is not used as a project. \
                 Make a folder for the project elsewhere and run cn in it",
                folder.display(),
                own.display()
            ),
        )),
    }
}

fn untold(folder: &Path) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!(
            "what folder {} is could not be read, so it is not used as a project",
            folder.display()
        ),
    )
}

/// Whether `folder` is one [`refuse_as_project`] refuses.
pub fn is_no_project(folder: &Path) -> bool {
    is_home(folder) || dir().is_some_and(|own| within(folder, &own) != Some(false))
}

/// Whether `folder` is the person's home directory, which is no project, or
/// may be: what it is cannot be told.
pub(crate) fn is_home(folder: &Path) -> bool {
    std::env::home_dir().is_some_and(|home| one_folder(folder, &home) != Some(false))
}

/// Whether `folder` and `other` are one folder, or `None` when that cannot be
/// told. It goes by what each is on disk and not by how its path is written,
/// since one folder has many paths: through a link, in another case, and on
/// macOS under `/System/Volumes/Data` too.
pub(crate) fn one_folder(folder: &Path, other: &Path) -> Option<bool> {
    let Some(other) = identity(other)? else {
        return Some(false);
    };
    Some(identity(folder)?.is_some_and(|folder| folder == other))
}

// Whether `folder` is `own` or in it, by what each folder on the way up from
// `folder` is, or `None` when that cannot be told.
fn within(folder: &Path, own: &Path) -> Option<bool> {
    let Some(own) = identity(own)? else {
        return Some(false);
    };
    // Where it really is, so that its parents are the folders it is in.
    let folder = folder.canonicalize().ok()?;
    for above in folder.ancestors() {
        if identity(above)?? == own {
            return Some(true);
        }
    }
    Some(false)
}

// What is at `path`, as the file system tells one file from another: `None`
// when that cannot be read, and `Some(None)` when nothing is there.
#[expect(clippy::option_option, reason = "unreadable, missing or there")]
fn identity(path: &Path) -> Option<Option<Identity>> {
    match Identity::of(path) {
        Ok(identity) => Some(Some(identity)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Some(None),
        Err(_) => None,
    }
}

#[cfg(unix)]
#[derive(PartialEq)]
struct Identity {
    device: u64,
    inode: u64,
}

#[cfg(unix)]
impl Identity {
    fn of(path: &Path) -> io::Result<Self> {
        use std::os::unix::fs::MetadataExt;

        let found = std::fs::metadata(path)?;
        Ok(Self {
            device: found.dev(),
            inode: found.ino(),
        })
    }
}

// The volume's serial number and the file's index on it.
#[cfg(windows)]
#[derive(PartialEq)]
struct Identity(same_file::Handle);

#[cfg(windows)]
impl Identity {
    fn of(path: &Path) -> io::Result<Self> {
        same_file::Handle::from_path(path).map(Self)
    }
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
///
/// # Errors
///
/// When this machine has no home directory.
pub fn file(name: &str) -> io::Result<PathBuf> {
    folder().map(|dir| dir.join(name))
}

/// The tool's folder, or why there is none.
///
/// # Errors
///
/// When this machine has no home directory.
pub fn folder() -> io::Result<PathBuf> {
    dir().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::NotFound,
            "this machine has no per-user directory",
        )
    })
}

/// Replace `path` with `bytes`, readable by this user alone. A reader sees the
/// old file or the new one, never part of one.
///
/// # Errors
///
/// When the file cannot be written or moved into place.
pub fn write_private(path: &Path, bytes: &[u8]) -> io::Result<()> {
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

    // However it is reached: itself, a folder in it such as the demo's, through
    // a link, by another case where the system folds it, and with a `..`.
    #[test]
    fn the_tools_own_folder_and_all_in_it_are_refused_as_a_project() {
        let dir = TempTree::new();
        dir.write("person/.concinnity/demo/nested/app.jsonl", b"");
        dir.write("person/games/.concinnity/demo/app.jsonl", b"");
        let own = dir.join("person/.concinnity");
        let mut refused = vec![
            own.clone(),
            own.join("demo"),
            own.join("demo/nested"),
            own.join("demo/nested/.."),
        ];
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(own.join("demo"), dir.join("link")).unwrap();
            refused.push(dir.join("link"));
            refused.push(dir.join("link/nested"));
        }
        if cfg!(any(target_os = "macos", windows)) {
            refused.push(dir.join("person/.CONCINNITY/DEMO"));
        }
        for folder in refused {
            let error = refuse_own_at(&folder, Some(&own)).expect_err("refused");
            assert!(error.to_string().contains("its own files"), "{error}");
        }
        // A project's own `.concinnity`, and a project beside the tool's folder.
        for folder in ["person/games", "person/games/.concinnity/demo", "person"] {
            refuse_own_at(&dir.join(folder), Some(&own)).unwrap();
        }
        refuse_own_at(&own, None).unwrap();
    }

    // One folder has a second path on macOS, which names another text and the
    // same folder.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_folder_is_known_by_what_it_is_and_not_by_its_path() {
        let dir = TempTree::new();
        dir.write("person/.concinnity/demo/app.jsonl", b"");
        dir.write("person/games/app.jsonl", b"");
        let real = dir.path().canonicalize().unwrap();
        let other = Path::new("/System/Volumes/Data").join(real.strip_prefix("/").unwrap());
        assert!(other.join("person").is_dir(), "the second path is there");
        let (home, own) = (real.join("person"), real.join("person/.concinnity"));
        refuse_home_at(&other.join("person"), Some(&home)).unwrap_err();
        for folder in ["person/.concinnity", "person/.concinnity/demo"] {
            refuse_own_at(&other.join(folder), Some(&own)).unwrap_err();
        }
        assert_eq!(
            one_folder(&other.join("person/.concinnity/demo"), &own.join("demo")),
            Some(true)
        );
        refuse_home_at(&other.join("person/games"), Some(&home)).unwrap();
        refuse_own_at(&other.join("person/games"), Some(&own)).unwrap();
    }

    // The same on Windows, where a drive is also reached as a share of this
    // machine. A machine that does not share its drives has no such path.
    #[cfg(windows)]
    #[test]
    fn a_folder_reached_as_a_share_is_the_same_folder() {
        let dir = TempTree::new();
        dir.write("person/.concinnity/demo/app.jsonl", b"");
        dir.write("person/games/app.jsonl", b"");
        let real = dir.path().canonicalize().unwrap();
        // `\\?\C:\rest` as `\\localhost\C$\rest`.
        let text = real.to_string_lossy();
        let Some((drive, rest)) = text.trim_start_matches(r"\\?\").split_once(':') else {
            return;
        };
        let other = PathBuf::from(format!(r"\\localhost\{drive}${rest}"));
        if !other.join("person").is_dir() {
            eprintln!("skipped: {} is not reachable", other.display());
            return;
        }
        let (home, own) = (real.join("person"), real.join("person/.concinnity"));
        refuse_home_at(&other.join("person"), Some(&home)).unwrap_err();
        for folder in ["person/.concinnity", "person/.concinnity/demo"] {
            refuse_own_at(&other.join(folder), Some(&own)).unwrap_err();
        }
        refuse_own_at(&other.join("person/games"), Some(&own)).unwrap();
        eprintln!("checked through {}", other.display());
    }

    // A folder that is not there is in nothing, and nothing is in a tool's
    // folder that is not there.
    #[test]
    fn a_missing_folder_is_told_apart_and_an_unreadable_one_is_refused() {
        let dir = TempTree::new();
        dir.write("person/games/app.jsonl", b"");
        let own = dir.join("person/.concinnity");
        assert_eq!(within(&dir.join("person/games"), &own), Some(false));
        assert_eq!(one_folder(&dir.join("person/games"), &own), Some(false));
        std::fs::create_dir(&own).unwrap();
        assert_eq!(within(&dir.join("missing"), &own), None);
        refuse_own_at(&dir.join("missing"), Some(&own)).unwrap_err();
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
