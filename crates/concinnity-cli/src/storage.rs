//! What the tool keeps in its per-user folder, measured for the page: each
//! project's builds and saves, the installed releases, the downloaded tools,
//! and the rest. Nothing here is read until it is asked for, and what it
//! removes is named by the entries it lists itself, never by a path.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use concinnity_host::store::paths::SAVES_DIR;

use crate::per_user;
use crate::project::{REBUILT, RECORD, kept_as, projects_in, recorded};

// The folders of the tool's own that hold the installed releases and the
// tools `cn vendor` downloads.
const VERSIONS: &str = "versions";
const DOWNLOADS: &str = "vendor";

// How an application file's name ends, and so its saves folder's.
const APP_SUFFIX: &str = ".jsonl";

// How deep a folder is read. Deeper files are not counted.
const DEEPEST: usize = 32;

// How deep an application's saves are looked for among a project's.
const DEEPEST_SAVES: usize = 8;

/// One project's folder in the tool's.
pub(crate) struct ProjectUse {
    /// The folder's name, which is how the page asks for it.
    pub(crate) name: String,
    /// The project folder it is for, when its record names the one this
    /// folder is kept for.
    pub(crate) folder: Option<String>,
    /// All of it, in bytes.
    pub(crate) bytes: u64,
    /// What the next build or run makes again.
    pub(crate) rebuilt: u64,
    /// Each application's saves, by its file as the project names it.
    pub(crate) saves: Vec<(String, u64)>,
}

/// The size of the file or folder at `path` in bytes, as its files are long.
/// A link counts as nothing and is not followed, and what cannot be read is
/// left out.
pub(crate) fn size(path: &Path) -> u64 {
    size_within(path, DEEPEST)
}

fn size_within(path: &Path, deeper: usize) -> u64 {
    let Ok(found) = path.symlink_metadata() else {
        return 0;
    };
    if found.is_file() {
        return found.len();
    }
    if !found.is_dir() || deeper == 0 {
        return 0;
    }
    entries(path)
        .iter()
        .map(|entry| size_within(entry, deeper - 1))
        .sum()
}

// What is in the folder at `path`, nothing when it cannot be read.
fn entries(path: &Path) -> Vec<PathBuf> {
    fs::read_dir(path).map_or_else(
        |_| Vec::new(),
        |entries| {
            entries
                .filter_map(|entry| Some(entry.ok()?.path()))
                .collect()
        },
    )
}

// The names of the real folders in the folder at `path`, itself a real folder,
// sorted.
fn folders(path: &Path) -> Vec<String> {
    // A link is not listed: what it leads to is not the tool's.
    if !is_dir(path) {
        return Vec::new();
    }
    let mut names: Vec<String> = entries(path)
        .iter()
        .filter(|entry| is_dir(entry))
        .filter_map(|entry| Some(entry.file_name()?.to_str()?.to_string()))
        .collect();
    names.sort();
    names
}

// Whether `path` is a folder and no link.
fn is_dir(path: &Path) -> bool {
    path.symlink_metadata().is_ok_and(|found| found.is_dir())
}

/// Every project's folder in the tool's folder `tools`.
pub(crate) fn projects(tools: &Path) -> Vec<ProjectUse> {
    let all = projects_in(tools);
    folders(&all)
        .into_iter()
        .map(|name| {
            let dir = all.join(&name);
            let mut saves = Vec::new();
            saves_in(&dir.join(SAVES_DIR), "", DEEPEST_SAVES, &mut saves);
            saves.sort();
            ProjectUse {
                folder: owner(&dir),
                bytes: size(&dir),
                rebuilt: REBUILT.iter().map(|name| size(&dir.join(name))).sum(),
                saves,
                name,
            }
        })
        .collect()
}

// The project the folder `dir` is kept for: the one its record names, when
// that is the project the tools would keep under the folder's name. A record
// that is empty, or was copied in from another folder, names no one.
fn owner(dir: &Path) -> Option<String> {
    let folder = recorded(dir).filter(|folder| !folder.is_empty())?;
    let name = dir.file_name()?.to_str()?;
    (kept_as(Path::new(&folder)).as_deref() == Some(name)).then_some(folder)
}

// Add to `found` each application's saves folder under `dir`, named `within`
// its project's saves, with its size.
fn saves_in(dir: &Path, within: &str, deeper: usize, found: &mut Vec<(String, u64)>) {
    if deeper == 0 {
        return;
    }
    for name in folders(dir) {
        let path = dir.join(&name);
        let within = if within.is_empty() {
            name.clone()
        } else {
            format!("{within}/{name}")
        };
        if name.ends_with(APP_SUFFIX) {
            found.push((within, size(&path)));
        } else {
            saves_in(&path, &within, deeper - 1, found);
        }
    }
}

/// The installed releases in `tools`, each with its size.
pub(crate) fn versions(tools: &Path) -> Vec<(String, u64)> {
    let all = tools.join(VERSIONS);
    folders(&all)
        .into_iter()
        .map(|name| {
            let bytes = size(&all.join(&name));
            (name, bytes)
        })
        .collect()
}

/// The size of the tools downloaded into `tools`.
pub(crate) fn downloads(tools: &Path) -> u64 {
    size(&tools.join(DOWNLOADS))
}

// The folder of the project listed as `name` in `tools`.
fn listed(tools: &Path, name: &str) -> Result<PathBuf, String> {
    let all = projects_in(tools);
    if folders(&all).iter().any(|listed| listed == name) {
        Ok(all.join(name))
    } else {
        Err("no project is kept under that name".to_string())
    }
}

/// The project the folder listed as `name` in `tools` is kept for, when its
/// record says.
///
/// # Errors
///
/// When no project is listed under that name.
pub(crate) fn folder_of(tools: &Path, name: &str) -> Result<Option<String>, String> {
    listed(tools, name).map(|dir| owner(&dir))
}

/// Remove what the next build or run makes again from the project listed as
/// `name` in `tools`.
///
/// # Errors
///
/// When no project is listed under that name, or some of it cannot be removed.
pub(crate) fn clear_rebuilt(tools: &Path, name: &str) -> Result<(), String> {
    let dir = listed(tools, name)?;
    let mut failed = Vec::new();
    for rebuilt in REBUILT {
        let path = dir.join(rebuilt);
        if let Err(e) = per_user::remove(&path) {
            failed.push(format!("{}: {e}", path.display()));
        }
    }
    if failed.is_empty() {
        Ok(())
    } else {
        Err(failed.join("; "))
    }
}

/// Remove the saves of the application `app` from the project listed as
/// `name` in `tools`.
///
/// # Errors
///
/// When no project is listed under that name, it lists no saves of `app`, or
/// they cannot be removed.
pub(crate) fn clear_saves(tools: &Path, name: &str, app: &str) -> Result<(), String> {
    let saves = listed(tools, name)?.join(SAVES_DIR);
    let mut found = Vec::new();
    saves_in(&saves, "", DEEPEST_SAVES, &mut found);
    if !found.iter().any(|(listed, _)| listed == app) {
        return Err(format!("no saves of {app} are kept"));
    }
    let of_app = app.split('/').fold(saves, |path, part| path.join(part));
    fs::remove_dir_all(&of_app).map_err(|e| format!("{}: {e}", of_app.display()))
}

/// Remove the folder of the project listed as `name` in `tools`, whole.
///
/// # Errors
///
/// When no project is listed under that name, or it cannot be removed.
pub(crate) fn remove_project(tools: &Path, name: &str) -> Result<(), String> {
    remove_whole(&listed(tools, name)?, RECORD)
}

/// Remove the folder `dir` and all in it, its file `record` last of what it
/// holds: that says whose the folder is, so while anything else is left the
/// folder is still listed as that project's and can be removed again.
///
/// # Errors
///
/// When some of it cannot be removed.
pub(crate) fn remove_whole(dir: &Path, record: &str) -> Result<(), String> {
    let failed = |path: &Path, e: io::Error| format!("{}: {e}", path.display());
    let entries = fs::read_dir(dir).map_err(|e| failed(dir, e))?;
    for entry in entries {
        let entry = entry.map_err(|e| failed(dir, e))?;
        if entry.file_name() != record {
            per_user::remove(&entry.path()).map_err(|e| failed(&entry.path(), e))?;
        }
    }
    per_user::remove(&dir.join(record)).map_err(|e| failed(&dir.join(record), e))?;
    fs::remove_dir(dir).map_err(|e| failed(dir, e))
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;

    const WORK: &str = "/work/arena";

    // The name the tools keep the project at `WORK` under.
    fn kept_name() -> String {
        kept_as(Path::new(WORK)).unwrap()
    }

    fn tools() -> TempTree {
        let tools = TempTree::new();
        let arena = kept_name();
        let write = |within: &str, contents: &[u8]| {
            tools.write(&format!("projects/{arena}/{within}"), contents);
        };
        write("project.json", br#"{"project":"/work/arena"}"#);
        write("data/0", &[0; 100]);
        write("cache/0", &[0; 20]);
        write("cook-lock.json", &[0; 3]);
        write("settings", &[0; 7]);
        write("saves/arena.jsonl/auto", &[0; 5]);
        write("saves/levels/two.jsonl/auto", &[0; 6]);
        write("saves/loose", &[0; 9]);
        tools.write("versions/1.2.3/cn", [0; 40]);
        tools.write("vendor/dxc/dxc", [0; 30]);
        tools
    }

    #[test]
    fn a_project_is_measured_by_what_it_keeps() {
        let tools = tools();
        let projects = projects(tools.path());
        assert_eq!(projects.len(), 1);
        let arena = &projects[0];
        assert_eq!(arena.name, kept_name());
        assert_eq!(arena.folder.as_deref(), Some("/work/arena"));
        assert_eq!(arena.rebuilt, 123);
        assert_eq!(
            arena.saves,
            [
                ("arena.jsonl".to_string(), 5),
                ("levels/two.jsonl".to_string(), 6)
            ]
        );
        assert_eq!(arena.bytes, 123 + 7 + 5 + 6 + 9 + 25);
        assert_eq!(versions(tools.path()), [("1.2.3".to_string(), 40)]);
        assert_eq!(downloads(tools.path()), 30);
    }

    #[test]
    fn clearing_a_build_leaves_the_saves_and_settings() {
        let tools = tools();
        clear_rebuilt(tools.path(), &kept_name()).unwrap();
        let arena = &projects(tools.path())[0];
        assert_eq!(arena.rebuilt, 0);
        assert_eq!(arena.bytes, 7 + 5 + 6 + 9 + 25);
        // Clearing what is gone already is no failure.
        clear_rebuilt(tools.path(), &kept_name()).unwrap();
    }

    #[test]
    fn only_what_is_listed_is_named() {
        let tools = tools();
        let path = tools.path();
        for name in ["", ".", "..", "../versions", "arena", "/"] {
            assert!(clear_rebuilt(path, name).is_err(), "{name}");
            assert!(remove_project(path, name).is_err(), "{name}");
            assert!(folder_of(path, name).is_err(), "{name}");
        }
        let arena = kept_name();
        for app in ["", "..", "levels", "loose", "../settings", "arena.jsonl/.."] {
            assert!(clear_saves(path, &arena, app).is_err(), "{app}");
        }
        clear_saves(path, &arena, "levels/two.jsonl").unwrap();
        let saves = tools.join("projects").join(&arena).join("saves");
        assert!(!saves.join("levels/two.jsonl").exists());
        assert!(saves.join("arena.jsonl/auto").is_file());
        assert!(saves.join("loose").is_file());
        assert_eq!(size(&tools.join("versions")), 40);
    }

    #[cfg(unix)]
    #[test]
    fn a_link_is_neither_measured_nor_listed() {
        let tools = tools();
        let elsewhere = TempTree::new();
        elsewhere.write("big/file", [0; 1000]);
        let projects_dir = tools.join("projects");
        std::os::unix::fs::symlink(
            elsewhere.join("big"),
            projects_dir.join("linked-000000000000"),
        )
        .unwrap();
        std::os::unix::fs::symlink(
            elsewhere.join("big"),
            projects_dir.join(kept_name()).join("data/big"),
        )
        .unwrap();
        let projects = projects(tools.path());
        assert_eq!(projects.len(), 1);
        assert_eq!(projects[0].rebuilt, 123);
        assert!(remove_project(tools.path(), "linked-000000000000").is_err());
        clear_rebuilt(tools.path(), &kept_name()).unwrap();
        assert_eq!(size(elsewhere.path()), 1000);
    }

    // A folder the tools made that is a link now leads to someone else's files.
    #[cfg(unix)]
    #[test]
    fn nothing_is_listed_through_a_linked_folder() {
        let tools = tools();
        let elsewhere = TempTree::new();
        elsewhere.write("theirs.jsonl/file", [0; 1000]);
        let arena = kept_name();
        let arena = arena.as_str();
        let saves = tools.join("projects").join(arena).join("saves");
        fs::remove_dir_all(&saves).unwrap();
        std::os::unix::fs::symlink(elsewhere.path(), &saves).unwrap();
        assert!(projects(tools.path())[0].saves.is_empty());
        assert!(clear_saves(tools.path(), arena, "theirs.jsonl").is_err());

        let all = tools.join("projects");
        fs::rename(&all, tools.join("aside")).unwrap();
        std::os::unix::fs::symlink(tools.join("aside"), &all).unwrap();
        assert!(projects(tools.path()).is_empty());
        assert!(clear_rebuilt(tools.path(), arena).is_err());
        assert!(remove_project(tools.path(), arena).is_err());
        assert_eq!(size(elsewhere.path()), 1000);
    }

    // A removal that stops partway leaves the record of whose the folder is,
    // so it is still that project's and a second removal finishes it.
    #[cfg(unix)]
    #[test]
    fn a_removal_cut_short_can_be_finished() {
        use std::os::unix::fs::PermissionsExt;

        let tools = tools();
        let name = kept_name();
        let dir = tools.join("projects").join(&name);
        // An entry that cannot be emptied.
        let stuck = dir.join("zz/stuck");
        fs::create_dir_all(&stuck).unwrap();
        fs::write(stuck.join("file"), "").unwrap();
        let mode = |mode| fs::set_permissions(&stuck, fs::Permissions::from_mode(mode)).unwrap();
        mode(0o555);
        let first = remove_project(tools.path(), &name);
        mode(0o755);
        // Root removes through any mode, and is done at once.
        if first.is_err() {
            assert_eq!(projects(tools.path())[0].folder.as_deref(), Some(WORK));
            remove_project(tools.path(), &name).unwrap();
        }
        assert!(!dir.exists());
    }

    #[test]
    fn a_removed_project_takes_all_of_its_folder() {
        let tools = tools();
        remove_project(tools.path(), &kept_name()).unwrap();
        assert!(projects(tools.path()).is_empty());
        assert_eq!(downloads(tools.path()), 30);
    }
}
