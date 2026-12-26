//! Whether a path in a folder stays in it, links and all. A project may be
//! anyone's, and a link it came with may lead anywhere, so what is written or
//! deleted in one is checked here as it is about to be.

use std::ffi::OsStr;
use std::io;
use std::path::{Component, Path, PathBuf};

/// Check that nothing on `path`, followed from the folder `root`, leads out of
/// it. What is not there yet leads nowhere, so a `root` or a `path` still to be
/// made passes, as long as its names do. An empty `root` is the working
/// directory.
///
/// # Errors
///
/// When `path` is absolute or climbs above `root`, or a part of it leads out of
/// `root`, is a link to nothing, cannot be read, or is a name Windows opens as
/// another.
pub fn stay_in(root: &Path, path: &Path) -> io::Result<()> {
    reach(root, path).map(drop)
}

/// Where `path` in the folder `root` really is in it, as [`stay_in`] checks it.
pub(super) fn reach(root: &Path, path: &Path) -> io::Result<PathBuf> {
    check_names(path)?;
    let Some(root) = real(root)? else {
        return Ok(path.to_path_buf());
    };
    let mut reached = root.clone();
    // How many of the last names in `reached` are yet to be made. None is a
    // link, so a `..` after one goes back to what it was joined to.
    let mut unmade = 0_usize;
    // Whether a name on the way so far is a link.
    let mut linked = false;
    for part in path.components() {
        if unmade > 0 {
            match part {
                Component::ParentDir => {
                    reached.pop();
                    unmade -= 1;
                }
                Component::Normal(name) => {
                    reached.push(name);
                    unmade += 1;
                }
                _ => {}
            }
            continue;
        }
        // `reached` is where it really is, which on Windows is a path that `.`
        // and `..` are plain names in, so neither is looked up.
        match part {
            Component::CurDir => continue,
            // Windows drops a `..` with the name before it without following
            // that name, so a `..` after a link would be opened along another
            // way.
            Component::ParentDir if linked => {
                return Err(refused(format!(
                    "{} goes up with `..` after a link, which is not allowed",
                    path.display()
                )));
            }
            Component::ParentDir => {
                reached.pop();
                if !reached.starts_with(&root) {
                    return Err(leads_out(path, &root, &reached));
                }
                continue;
            }
            _ => {}
        }
        let next = reached.join(part);
        linked |= next.symlink_metadata().is_ok_and(|at| at.is_symlink());
        let Some(to) = followed(&next)? else {
            reached = next;
            unmade = 1;
            continue;
        };
        if !to.starts_with(&root) {
            return Err(leads_out(path, &root, &to));
        }
        reached = to;
    }
    Ok(reached
        .strip_prefix(&root)
        .map_or_else(|_| path.to_path_buf(), Path::to_path_buf))
}

/// The folders a run's screenshots may not be led out of by a link.
#[derive(Debug, Clone)]
pub struct ShotFolders {
    project: PathBuf,
    dir: PathBuf,
}

impl ShotFolders {
    /// Those of a run in the project at `project` whose screenshots go under
    /// `dir`. An empty one is the working directory.
    pub fn new(project: impl Into<PathBuf>, dir: impl Into<PathBuf>) -> Self {
        Self {
            project: project.into(),
            dir: dir.into(),
        }
    }

    /// Check that no link leads the shot at `path` out of either folder once
    /// its path is in there, however it is spelled. One may lead from the
    /// project into the screenshots folder, which a flag may put anywhere. The
    /// file itself is not followed, so whoever writes it replaces a link there.
    /// A path that is never in either passes, and so does one that leaves by a
    /// `..`: whoever gave it chose where it goes.
    ///
    /// # Errors
    ///
    /// When a link leads it out or to nothing, or something on it cannot be
    /// read or is a name Windows opens as another.
    pub fn check(&self, path: &Path) -> io::Result<()> {
        let project = real(&self.project)?;
        let dir = real(&self.dir)?;
        let inside = |at: &Path| {
            [&dir, &project]
                .into_iter()
                .flatten()
                .find(|root| at.starts_with(root))
        };
        let file = std::path::absolute(path)?;
        let mut parts = file.components().peekable();
        let mut reached = PathBuf::new();
        // How many of the last names in `reached` are yet to be made.
        let mut unmade = 0_usize;
        let mut within = None;
        while let Some(part) = parts.next() {
            let Component::Normal(name) = part else {
                if part == Component::ParentDir {
                    reached.pop();
                    unmade = unmade.saturating_sub(1);
                } else {
                    reached.push(part);
                }
                within = inside(&reached);
                continue;
            };
            if within.is_some() && cfg!(windows) && opens_as_another(name) {
                return Err(other_name(path));
            }
            // The file is the last, and is never followed.
            if parts.peek().is_none() {
                break;
            }
            let next = reached.join(name);
            if unmade == 0 {
                match followed(&next) {
                    Ok(Some(to)) => {
                        let now = inside(&to);
                        if let Some(root) = within
                            && !to.starts_with(root)
                            && (now.is_none() || Some(root) == dir.as_ref())
                        {
                            return Err(leads_out(path, root, &to));
                        }
                        within = now;
                        reached = to;
                        continue;
                    }
                    Ok(None) => {}
                    Err(e) if within.is_some() => return Err(e),
                    Err(_) => return Ok(()),
                }
            }
            reached = next;
            unmade += 1;
        }
        Ok(())
    }
}

// The folder `root` is, links and all, or `None` while it is yet to be made. An
// empty one is the working directory.
fn real(root: &Path) -> io::Result<Option<PathBuf>> {
    let root = if root.as_os_str().is_empty() {
        Path::new(".")
    } else {
        root
    };
    match root.canonicalize() {
        Ok(root) => Ok(Some(root)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(at(root, &e)),
    }
}

// Where what is at `path` leads, or `None` when nothing is there yet. A link to
// nothing is an error.
fn followed(path: &Path) -> io::Result<Option<PathBuf>> {
    match path.symlink_metadata() {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(at(path, &e)),
        Ok(_) => match path.canonicalize() {
            Ok(to) => Ok(Some(to)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Err(io::Error::new(
                e.kind(),
                format!("{} is a link to nothing", path.display()),
            )),
            Err(e) => Err(at(path, &e)),
        },
    }
}

// Check the names on `path` alone, before anything on disk: one further down is
// refused even when what is above it is yet to be made.
fn check_names(path: &Path) -> io::Result<()> {
    let mut depth = 0_usize;
    for part in path.components() {
        match part {
            Component::CurDir => {}
            Component::Normal(name) if cfg!(windows) && opens_as_another(name) => {
                return Err(other_name(path));
            }
            Component::Normal(_) => depth += 1,
            Component::ParentDir if depth > 0 => depth -= 1,
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(refused(format!(
                    "{} leads out of its folder",
                    path.display()
                )));
            }
        }
    }
    Ok(())
}

// Whether Windows may open `name` as something other than what it spells: it
// drops dots and spaces off the end, and reads what follows a `:` as a stream.
// The check looks names up exactly, so it would miss what they open.
fn opens_as_another(name: &OsStr) -> bool {
    let name = name.to_string_lossy();
    name.ends_with(['.', ' ']) || name.contains(':')
}

fn other_name(path: &Path) -> io::Error {
    refused(format!(
        "Windows does not open {} by that name",
        path.display()
    ))
}

fn leads_out(path: &Path, root: &Path, to: &Path) -> io::Error {
    refused(format!(
        "{} leads out of {}, to {}",
        path.display(),
        root.display(),
        to.display()
    ))
}

pub(super) fn refused(why: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, why)
}

fn at(path: &Path, e: &io::Error) -> io::Error {
    io::Error::new(e.kind(), format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;

    #[test]
    fn a_path_there_or_yet_to_be_made_stays() {
        let dir = TempTree::new();
        dir.write("shots/today/a.png", "");
        for path in ["shots", "./shots/today", "shots/later/on", "dist", ".", ""] {
            assert!(stay_in(dir.path(), Path::new(path)).is_ok(), "{path}");
        }
        assert!(stay_in(&dir.join("new"), Path::new("a")).is_ok());
        assert!(stay_in(dir.path(), Path::new("shots/../dist")).is_ok());
        for path in ["../x", "new/../../x", "new/../../shots", "/new"] {
            for root in ["shots", "new"] {
                assert!(
                    stay_in(&dir.join(root), Path::new(path)).is_err(),
                    "{path} in {root}"
                );
            }
        }
    }

    #[test]
    fn a_name_windows_opens_as_another_is_known() {
        for (name, other) in [
            ("out", false),
            ("v1.2", false),
            (".hidden", false),
            ("out.", true),
            ("out ", true),
            (".. ", true),
            ("out::$INDEX_ALLOCATION", true),
        ] {
            assert_eq!(opens_as_another(OsStr::new(name)), other, "{name}");
        }
    }

    #[test]
    fn a_shot_goes_where_its_path_says() {
        let dir = TempTree::new();
        dir.write("outside/a.png", "");
        dir.write("arena/shots/a.png", "");
        let folders = ShotFolders::new(dir.join("arena"), dir.join("arena/shots"));
        for path in [
            "arena/shots/a.png",
            "arena/shots/new/on/a.png",
            "arena/elsewhere/a.png",
            "arena/a.png",
            "arena/../outside/a.png",
            "arena/new/../../outside/a.png",
            "outside/a.png",
            "missing/a.png",
        ] {
            let checked = folders.check(&dir.join(path));
            assert!(checked.is_ok(), "{path}: {checked:?}");
        }
        // Neither folder need be there yet.
        let unmade = ShotFolders::new(dir.join("new"), dir.join("new/shots"));
        assert!(unmade.check(&dir.join("new/shots/a.png")).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn a_shot_a_link_leads_out_is_refused_however_it_is_spelled() {
        use std::os::unix::fs::symlink;

        let dir = TempTree::new();
        dir.write("outside/a.png", "");
        dir.write("arena/shots/a.png", "");
        let root = dir.join("arena");
        symlink("../../outside", root.join("shots/out")).unwrap();
        symlink("../../outside/a.png", root.join("shots/link.png")).unwrap();
        symlink("../outside", root.join("pictures")).unwrap();
        symlink("../missing", root.join("gone")).unwrap();
        symlink("shots", root.join("same")).unwrap();
        symlink("arena/shots", dir.join("alias")).unwrap();
        let folders = ShotFolders::new(&root, root.join("shots"));
        let mut refused = vec![
            "arena/shots/out/a.png",
            "arena/shots/out/new/a.png",
            "arena/./shots/./out/a.png",
            "arena/new/../shots/out/a.png",
            "arena/pictures/a.png",
            "arena/gone/a.png",
            "arena/same/out/a.png",
            "alias/out/a.png",
            "outside/../arena/pictures/a.png",
        ];
        // As a file system that folds case reads it.
        if dir.join("ARENA").exists() {
            refused.extend(["arena/SHOTS/out/a.png", "ARENA/Pictures/a.png"]);
        }
        for path in refused {
            assert!(folders.check(&dir.join(path)).is_err(), "{path}");
        }
        for path in ["arena/shots/link.png", "arena/same/a.png", "alias/a.png"] {
            assert!(folders.check(&dir.join(path)).is_ok(), "{path}");
        }
    }

    // A flag may put the screenshots folder anywhere, a link to it included.
    // A `..` after a link is refused even where following the link first would
    // stay in the folder: Windows opens such a path without following it.
    #[cfg(unix)]
    #[test]
    fn a_path_that_goes_up_after_a_link_is_refused() {
        use std::os::unix::fs::symlink;

        let dir = TempTree::new();
        dir.write("arena/assets/in/a.png", "");
        dir.write("arena/assets/b.png", "");
        let root = dir.join("arena");
        symlink("in", root.join("assets/same")).unwrap();
        assert!(stay_in(&root, Path::new("assets/same/a.png")).is_ok());
        assert!(stay_in(&root, Path::new("assets/in/../b.png")).is_ok());
        let err = stay_in(&root, Path::new("assets/same/../b.png")).unwrap_err();
        assert!(err.to_string().contains("after a link"), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn a_screenshots_folder_elsewhere_is_reached_through_its_link() {
        use std::os::unix::fs::symlink;

        let dir = TempTree::new();
        dir.write("disk/shots/a.png", "");
        dir.write("disk/other/a.png", "");
        dir.write("arena/app.jsonl", "");
        symlink("../disk/shots", dir.join("arena/shots")).unwrap();
        symlink("../other", dir.join("disk/shots/out")).unwrap();
        let folders = ShotFolders::new(dir.join("arena"), dir.join("arena/shots"));
        assert!(folders.check(&dir.join("arena/shots/a.png")).is_ok());
        assert!(folders.check(&dir.join("arena/shots/out/a.png")).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn a_link_out_is_refused_and_one_inside_taken() {
        use std::os::unix::fs::symlink;

        let dir = TempTree::new();
        dir.write("outside/deep/kept", "");
        dir.write("arena/shots/a.png", "");
        let root = dir.join("arena");
        symlink("../outside", root.join("out")).unwrap();
        symlink(dir.join("outside/deep"), root.join("shots/far")).unwrap();
        symlink("../missing", root.join("gone")).unwrap();
        symlink("shots", root.join("pictures")).unwrap();
        for path in [
            "out",
            "out/new",
            "out/deep",
            "shots/far",
            "gone",
            "gone/x",
            "pictures/far",
        ] {
            assert!(stay_in(&root, Path::new(path)).is_err(), "{path}");
        }
        assert!(stay_in(&root, Path::new("pictures/new")).is_ok());
        // A folder reached by a link is still one folder.
        symlink("arena", dir.join("linked")).unwrap();
        assert!(stay_in(&dir.join("linked"), Path::new("shots")).is_ok());
    }

    // A junction, since making a symbolic link there takes a privilege.
    #[cfg(windows)]
    #[test]
    fn a_junction_out_is_refused_by_each_name_it_opens_by() {
        let dir = TempTree::new();
        dir.write("outside/kept", "");
        dir.write("arena/app.jsonl", "");
        let root = dir.join("arena");
        let made = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(root.join("out"))
            .arg(dir.join("outside"))
            .output()
            .unwrap();
        assert!(made.status.success(), "{made:?}");
        for path in [
            "out",
            "OUT",
            "out/new",
            "out.",
            "out ",
            "out./new",
            "out::$INDEX_ALLOCATION",
        ] {
            assert!(stay_in(&root, Path::new(path)).is_err(), "{path:?}");
        }
        for path in ["new/out.", "new/.. /.. /x", "new/a:b"] {
            assert!(stay_in(&root, Path::new(path)).is_err(), "{path:?}");
        }
        assert!(stay_in(&root, Path::new("packed/new")).is_ok());
        let folders = ShotFolders::new(&root, root.join("shots"));
        for path in ["out/a.png", "OUT/a.png", "out./a.png", "new/../out/a.png"] {
            assert!(folders.check(&root.join(path)).is_err(), "{path:?}");
        }
        assert!(folders.check(&root.join("new/a.png")).is_ok());
        assert!(folders.check(&dir.join("outside/a.png")).is_ok());
    }
}
