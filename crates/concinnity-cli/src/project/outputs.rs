//! Where a project's builds and runs write: a folder of the project's own in
//! the tool's per-user folder, so the project holds only what a person
//! authors.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use concinnity_core::fnv::Fnv1a;
use concinnity_host::store::atomic::replace;
use concinnity_host::store::paths::{SAVES_DIR, SETTINGS_FILE, StateTree};

use crate::per_user;

// The folder in the tool's own that holds one folder for each project.
const PROJECTS: &str = "projects";

// The file in a project's folder that names the project it is for, so a folder
// whose project is gone can be told from one in use.
pub(crate) const RECORD: &str = "project.json";

// The file that marks a folder as one a run was given to keep its state in,
// which a project's own folder never is.
const RUN_MARK: &str = "run-state";

// The folder in a project's own that an export a server runs builds into.
const EXPORT_DIR: &str = "export";

/// What a build or a run writes to a project's folder that the next one makes
/// again: the blobs, the build cache and its record, an export's build and
/// what a crash wrote.
pub(crate) const REBUILT: [&str; 6] = [
    "data",
    "cache",
    COOK_LOCK,
    EXPORT_DIR,
    "crash.log",
    "crash.dmp",
];

// The most of a project folder's name its own folder's name takes.
const NAME_LIMIT: usize = 40;

/// The tree of the project in `folder`: what a person authors is read from
/// its assets folder, and what a build or a run writes goes to the project's
/// own folder in the tool's. On a machine with no per-user folder that is the
/// top of the project's.
///
/// # Errors
///
/// When the project's settings file, which names its assets folder, cannot be
/// read or used.
pub fn tree_for(folder: &Path) -> io::Result<StateTree> {
    Ok(tree_at(folder, super::assets_of(folder)?))
}

/// Where a command that opens no project reads and writes when run in
/// `folder`, whose settings it does not read.
pub fn tree_apart(folder: &Path) -> StateTree {
    tree_at(folder, folder.join(super::ASSETS_DIR))
}

/// [`tree_for`], with what a build or a run writes going to `dir` and not to
/// the project's own folder in the tool's, whose settings, saves and caches are
/// then neither read nor written. `dir` is made ready here.
///
/// # Errors
///
/// As [`tree_for`], and when `dir` cannot be written or holds what no run given
/// it kept there, as a project's own folder does: a run replaces files under it
/// by name.
pub(crate) fn tree_kept_in(folder: &Path, dir: &Path) -> io::Result<StateTree> {
    let assets = super::assets_of(folder)?;
    let dir = std::path::absolute(dir)?;
    let failed = |e: io::Error| io::Error::new(e.kind(), format!("{}: {e}", dir.display()));
    std::fs::create_dir_all(&dir).map_err(failed)?;
    let mark = dir.join(RUN_MARK);
    let empty = std::fs::read_dir(&dir).map_err(failed)?.next().is_none();
    if !empty && !mark.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!(
                "{} holds files no run given it kept there; name a new or empty folder",
                dir.display()
            ),
        ));
    }
    std::fs::write(mark, "").map_err(failed)?;
    Ok(tree_writing_to(folder, assets, &dir))
}

/// [`tree_for`], building into a folder of its own among the project's outputs,
/// so an export a server runs never mixes with a build going on beside it. It
/// reuses the project's build cache. On a machine with no per-user folder it is
/// the project's own tree, as there is no other place to build.
///
/// # Errors
///
/// As [`tree_for`].
pub(crate) fn tree_building_apart(folder: &Path) -> io::Result<StateTree> {
    let tree = tree_for(folder)?;
    let outputs = tree.writable_root().to_path_buf();
    if outputs == folder {
        return Ok(tree);
    }
    Ok(tree
        .with_build(outputs.join(EXPORT_DIR))
        .with_cache(outputs))
}

/// Remove what the open project's tree, one of [`tree_building_apart`]'s, was
/// built into. What cannot be removed is replaced by the next build there.
pub(crate) fn clear_build_apart() {
    let Some(tree) = super::tree() else { return };
    let build = tree.build_root();
    if build == tree.writable_root().join(EXPORT_DIR)
        && let Err(e) = std::fs::remove_dir_all(build)
    {
        tracing::debug!("{}: {e}", build.display());
    }
}

fn tree_at(folder: &Path, assets: PathBuf) -> StateTree {
    tree_writing_to(folder, assets, &outputs_of(folder))
}

fn tree_writing_to(folder: &Path, assets: PathBuf, outputs: &Path) -> StateTree {
    StateTree::at(assets)
        .with_project(folder)
        .with_build(outputs)
        .with_writable(outputs)
}

// Where a build or a run of the project in `folder` writes.
pub(super) fn outputs_of(folder: &Path) -> PathBuf {
    per_user::dir().map_or_else(|| folder.to_path_buf(), |tools| outputs_in(&tools, folder))
}

// The folder in `tools` for the project in `folder`: the project folder's name,
// for a person to read, and a hash of where it really is, so two checkouts of
// one project each get their own.
fn outputs_in(tools: &Path, folder: &Path) -> PathBuf {
    let real = folder
        .canonicalize()
        .or_else(|_| std::path::absolute(folder))
        .unwrap_or_else(|_| folder.to_path_buf());
    let mut hash = Fnv1a::new();
    hash.write(real.as_os_str().as_encoded_bytes());
    let name: String = real
        .file_name()
        .map_or_else(Default::default, |name| name.to_string_lossy())
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '-'
            }
        })
        .take(NAME_LIMIT)
        .collect();
    let name = if name.is_empty() { "project" } else { &name };
    tools
        .join(PROJECTS)
        .join(format!("{name}-{:012x}", hash.finish() & 0xffff_ffff_ffff))
}

/// Make ready the folder `tree` writes a project's outputs to, before a build
/// or a run: the folder itself and the record of whose it is. A tree that
/// writes into the project itself needs none of it, and one kept elsewhere
/// ([`tree_kept_in`]) is ready already.
///
/// A project an earlier version built, which its cook lock shows, kept its
/// outputs in the project. The saves and settings its runs wrote move over
/// when the folder has none, here and before each later build or run while
/// they and the cook lock are there, and what else its builds and runs wrote
/// is named once as no longer used. Only what reads as written by the tools is
/// moved or named: a folder of one of these names may as well be the person's
/// own.
///
/// # Errors
///
/// When the folder or its record cannot be written.
pub(super) fn settle(tree: &StateTree) -> io::Result<()> {
    let project = tree.project_dir();
    let outputs = outputs_of(project);
    if outputs == project || outputs != tree.writable_root() {
        return Ok(());
    }
    settle_in(project, &outputs)
}

fn settle_in(project: &Path, outputs: &Path) -> io::Result<()> {
    std::fs::create_dir_all(outputs)?;
    let first = record(outputs, project)?;
    if !is_file(&project.join(COOK_LOCK)) {
        return Ok(());
    }
    let mut passed_over = Vec::new();
    for (name, failed) in carry_over(project, outputs) {
        match failed {
            // Tried again by the next build or run, so said by each process,
            // once: a command makes a tree ready more than once.
            Some(e) if !WARNED.swap(true, Ordering::Relaxed) => eprintln!(
                "Warning: could not move {name} in {} to {}, where cn now reads it ({e}).",
                project.display(),
                outputs.display()
            ),
            Some(_) => {}
            None => passed_over.push(name),
        }
    }
    if first {
        tell(project, outputs, &passed_over);
    }
    Ok(())
}

// Move the saves and settings a run wrote into `project` to `outputs`. Those
// still in the project, by name: the ones `outputs` has its own of or that do
// not read as a run's, and with why, the ones that could not be moved.
fn carry_over(project: &Path, outputs: &Path) -> Vec<(&'static str, Option<io::Error>)> {
    [SAVES_DIR, SETTINGS_FILE]
        .into_iter()
        .filter_map(|name| {
            let from = project.join(name);
            let moved = if written_by_a_run(name, &from) {
                adopt(&from, &outputs.join(name))
            } else {
                Ok(false)
            };
            match moved {
                Ok(true) => None,
                Ok(false) => per_user::present(&from).then_some((name, None)),
                Err(e) => Some((name, Some(e))),
            }
        })
        .collect()
}

// Whether this process has said that the saves or settings could not be moved.
static WARNED: AtomicBool = AtomicBool::new(false);

// The record of an earlier build, which every one wrote beside its blobs.
const COOK_LOCK: &str = "cook-lock.json";

// The names an earlier build or run wrote and nothing reads now, the saves and
// settings apart.
const UNUSED: [&str; 5] = ["data", COOK_LOCK, "cache", "crash.log", "crash.dmp"];

// Whether `path` is a file and no link.
fn is_file(path: &Path) -> bool {
    path.symlink_metadata().is_ok_and(|found| found.is_file())
}

// Whether `path` is a folder, no link, that holds files alone, each with a
// name `named` takes. An empty one holds nothing of anyone's.
fn holds_only(path: &Path, named: impl Fn(&str) -> bool) -> bool {
    if !path.symlink_metadata().is_ok_and(|found| found.is_dir()) {
        return false;
    }
    let Ok(entries) = std::fs::read_dir(path) else {
        return false;
    };
    entries.into_iter().all(|entry| {
        entry.is_ok_and(|entry| {
            is_file(&entry.path()) && entry.file_name().to_str().is_some_and(&named)
        })
    })
}

// Whether what is at `path`, called `name`, reads as a run's: the settings are
// one file, and the saves a folder of records, files whose names have no
// extension, and of what a write of one that did not finish left beside it. A
// folder of asset files is the person's.
fn written_by_a_run(name: &str, path: &Path) -> bool {
    if name == SETTINGS_FILE {
        is_file(path)
    } else {
        holds_only(path, |file| is_record(file) || is_unfinished(file))
    }
}

fn is_record(file: &str) -> bool {
    !file.is_empty() && !file.contains('.')
}

// Whether `file` is named as the file a record is written to before it takes
// the record's place: `<record>.<pid>.<n>.tmp`.
fn is_unfinished(file: &str) -> bool {
    let numbered = |part: &str| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit());
    let mut parts = file.split('.');
    let (record, pid, n, tmp) = (parts.next(), parts.next(), parts.next(), parts.next());
    parts.next().is_none()
        && record.is_some_and(is_record)
        && pid.is_some_and(numbered)
        && n.is_some_and(numbered)
        && tmp == Some("tmp")
}

// Whether what is at `path`, called `name`, reads as an earlier build's or
// run's, so that it can be called unused: the blobs are numbered files and the
// shaders an export adds, the cache its two segments, the rest one file each.
fn written_by_the_tools(name: &str, path: &Path) -> bool {
    let numbered = |file: &str| !file.is_empty() && file.bytes().all(|b| b.is_ascii_digit());
    match name {
        "data" => holds_only(path, |file| numbered(file) || file == "shaders"),
        "cache" => holds_only(path, |file| file == "0" || file == "1"),
        _ => is_file(path),
    }
}

// Write the record of the project `outputs` is for, unless it is there.
// Whether this call wrote it: of several `cn` starting at once, one does. A
// write that fails leaves no file, and a record that does not read, which a
// process that died writing it leaves, is written again.
fn record(outputs: &Path, project: &Path) -> io::Result<bool> {
    let path = outputs.join(RECORD);
    let real = project
        .canonicalize()
        .unwrap_or_else(|_| project.to_path_buf());
    let text = serde_json::json!({ PROJECT: real.to_string_lossy() }).to_string();
    let made = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path);
    match made {
        Ok(mut file) => {
            let written = io::Write::write_all(&mut file, text.as_bytes());
            if written.is_err() {
                drop(file);
                let _gone = std::fs::remove_file(&path);
            }
            written.map(|()| true)
        }
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
            if reads(&path) {
                return Ok(false);
            }
            replace(&path, |out| io::Write::write_all(out, text.as_bytes())).map(|()| true)
        }
        Err(e) => Err(e),
    }
}

// The key of the project's folder in the record.
const PROJECT: &str = "project";

/// The folder in the tool's folder `tools` that holds one folder for each
/// project.
pub(crate) fn projects_in(tools: &Path) -> PathBuf {
    tools.join(PROJECTS)
}

/// The project the folder `outputs` is for, as its record names it.
pub(crate) fn recorded(outputs: &Path) -> Option<String> {
    let bytes = std::fs::read(outputs.join(RECORD)).ok()?;
    let record: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    Some(record[PROJECT].as_str()?.to_string())
}

/// The name of the folder the tools keep for the project in `folder`.
pub(crate) fn kept_as(folder: &Path) -> Option<String> {
    let outputs = outputs_in(Path::new(""), folder);
    Some(outputs.file_name()?.to_str()?.to_string())
}

// Whether the record at `path` names a project.
fn reads(path: &Path) -> bool {
    std::fs::read(path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .is_some_and(|record| record[PROJECT].is_string())
}

// Move what an earlier version kept at `from` to `to`, unless `to` is there
// already. Whether nothing is left at `from`.
fn adopt(from: &Path, to: &Path) -> io::Result<bool> {
    if per_user::present(to) {
        return Ok(false);
    }
    match per_user::carry(from, to) {
        // Another `cn` moved it first.
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(true),
        moved => moved.map(|()| true),
    }
}

// Tell the person what an earlier version left in `project` that nothing
// reads now. `passed_over` names the saves and settings left in it untried.
fn tell(project: &Path, outputs: &Path, passed_over: &[&str]) {
    let unused: Vec<&str> = UNUSED
        .into_iter()
        .filter(|name| written_by_the_tools(name, &project.join(name)))
        .collect();
    if !unused.is_empty() {
        eprintln!(
            "cn now keeps what it builds and writes for this project in {}.\n{} in {} {} no \
             longer used and can be deleted.",
            outputs.display(),
            unused.join(", "),
            project.display(),
            if unused.len() == 1 { "is" } else { "are" },
        );
    }
    if !passed_over.is_empty() {
        eprintln!(
            "Warning: {} in {} did not move to {}, where cn now reads them: that folder has \
             its own, or they do not read as written by cn.",
            passed_over.join(", "),
            project.display(),
            outputs.display()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Each checkout of a project gets a folder of its own, named so a person
    // can tell whose it is, and safe as a file name whatever the project's is.
    #[test]
    fn each_project_folder_gets_its_own_outputs() {
        let dir = concinnity_testing::TempTree::new();
        dir.write("one/my game!/app.jsonl", "");
        dir.write("two/my game!/app.jsonl", "");
        let tools = dir.join("tools");
        let one = outputs_in(&tools, &dir.join("one/my game!"));
        let two = outputs_in(&tools, &dir.join("two/my game!"));

        assert_ne!(one, two);
        assert_eq!(one, outputs_in(&tools, &dir.join("one/../one/my game!")));
        assert_eq!(one.parent(), Some(tools.join(PROJECTS).as_path()));
        let name = one.file_name().unwrap().to_str().unwrap();
        assert!(name.starts_with("my-game--"), "{name}");
        let long = outputs_in(&tools, &dir.join(&"x".repeat(200)));
        assert_eq!(long.file_name().unwrap().len(), NAME_LIMIT + 13);
    }

    fn read(path: PathBuf) -> String {
        std::fs::read_to_string(path).unwrap()
    }

    fn names(kept: &[(&'static str, Option<io::Error>)]) -> Vec<&'static str> {
        kept.iter().map(|(name, _)| *name).collect()
    }

    // The saves and settings an earlier version kept in the project move over
    // once and replace nothing; the rest stays and the folder is recorded.
    #[test]
    fn an_earlier_projects_saves_and_settings_move_over() {
        let dir = concinnity_testing::TempTree::new();
        dir.write("arena/app.jsonl", "");
        dir.write("arena/cook-lock.json", "{}");
        dir.write("arena/saves/save1", "mine");
        dir.write("arena/settings", "old");
        dir.write("arena/data/0", "blob");
        dir.write("kept/settings", "new");
        let (project, outputs) = (dir.join("arena"), dir.join("kept"));

        settle_in(&project, &outputs).unwrap();
        settle_in(&project, &outputs).unwrap();

        assert_eq!(read(outputs.join("saves/save1")), "mine");
        assert!(!project.join("saves").exists());
        assert_eq!(read(outputs.join("settings")), "new");
        assert_eq!(read(project.join("settings")), "old");
        assert_eq!(read(project.join("data/0")), "blob");
        assert_eq!(names(&carry_over(&project, &outputs)), ["settings"]);
        let written: serde_json::Value = serde_json::from_str(&read(outputs.join(RECORD))).unwrap();
        assert_eq!(
            written[PROJECT],
            project.canonicalize().unwrap().to_str().unwrap()
        );

        // A record a process died writing is written again, once.
        std::fs::write(outputs.join(RECORD), "").unwrap();
        assert!(record(&outputs, &project).unwrap());
        assert!(!record(&outputs, &project).unwrap());
        assert!(reads(&outputs.join(RECORD)));

        // A tree that keeps its outputs in the project is left as it is.
        let flat = dir.join("flat");
        std::fs::create_dir(&flat).unwrap();
        settle(&StateTree::at(&flat)).unwrap();
        assert!(!flat.join(RECORD).exists());
    }

    // A project no earlier version built keeps every folder it has, whatever
    // its name: nothing in it is the tools'.
    #[test]
    fn a_project_never_built_keeps_what_it_holds() {
        let dir = concinnity_testing::TempTree::new();
        dir.write("arena/saves/save1", "mine");
        dir.write("arena/settings", "mine");
        let (project, outputs) = (dir.join("arena"), dir.join("kept"));

        settle_in(&project, &outputs).unwrap();

        assert_eq!(read(project.join("saves/save1")), "mine");
        assert_eq!(read(project.join("settings")), "mine");
        assert!(!outputs.join("saves").exists());
        assert!(!outputs.join("settings").exists());
    }

    // In a project an earlier version built, a folder of one of the tools'
    // names that holds the person's files is neither moved nor called unused.
    #[test]
    fn authored_files_under_a_tools_name_are_left_alone() {
        let dir = concinnity_testing::TempTree::new();
        dir.write("arena/cook-lock.json", "{}");
        dir.write("arena/saves/defaults.jsonl", "");
        dir.write("arena/settings/menu.jsonl", "");
        dir.write("arena/data/levels.jsonl", "");
        dir.write("arena/data/0", "blob");
        dir.write("arena/cache/1", "segment");
        let (project, outputs) = (dir.join("arena"), dir.join("kept"));

        settle_in(&project, &outputs).unwrap();

        assert!(project.join("saves/defaults.jsonl").exists());
        assert!(project.join("settings/menu.jsonl").exists());
        assert!(!outputs.join("saves").exists());
        assert!(!outputs.join("settings").exists());
        // Both are named to the person as still there.
        assert_eq!(
            names(&carry_over(&project, &outputs)),
            ["saves", "settings"]
        );
        let unused = |name: &str| written_by_the_tools(name, &project.join(name));
        assert!(!unused("data"));
        assert!(unused("cache"));
        assert!(unused("cook-lock.json"));
        assert!(!unused("crash.log"));
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("cache", project.join("crash.log")).unwrap();
            assert!(!unused("crash.log"), "a link is nothing to delete");
        }
    }

    // A tree kept in a folder of its own is ready as it is made, takes nothing
    // from a project an earlier version built, and is refused a folder that
    // holds anyone else's files, which it leaves as they were.
    #[test]
    fn a_tree_kept_elsewhere_takes_nothing_and_replaces_nobody_elses_files() {
        let dir = concinnity_testing::TempTree::new();
        dir.write("arena/assets/app.jsonl", "");
        dir.write("arena/cook-lock.json", "{}");
        dir.write("arena/saves/save1", "mine");
        dir.write("theirs/settings", "mine");
        let (project, kept) = (dir.join("arena"), dir.join("new/kept"));

        for _run in 0..2 {
            let tree = tree_kept_in(&project, &kept).unwrap();
            settle(&tree).unwrap();
            assert_eq!(tree.settings_path(), kept.join("settings"));
            assert_eq!(tree.build_root(), kept);
            assert_eq!(tree.project_dir(), project);
            std::fs::write(tree.settings_path(), "the run's").unwrap();
        }
        assert_eq!(read(project.join("saves/save1")), "mine");
        assert!(!kept.join("saves").exists());

        let refused = tree_kept_in(&project, &dir.join("theirs")).unwrap_err();
        assert_eq!(refused.kind(), io::ErrorKind::AlreadyExists);
        let left = std::fs::read_dir(dir.join("theirs")).unwrap().count();
        assert_eq!(
            (left, read(dir.join("theirs/settings"))),
            (1, "mine".into())
        );
    }

    // A project's own folder holds the person's saves, so no run is given it.
    #[test]
    fn a_projects_own_folder_is_no_place_for_a_runs_state() {
        let dir = concinnity_testing::TempTree::new();
        dir.write("arena/assets/app.jsonl", "");
        dir.write("own/saves/save1", "mine");
        let (project, own) = (dir.join("arena"), dir.join("own"));
        settle_in(&project, &own).unwrap();

        let refused = tree_kept_in(&project, &own).unwrap_err();
        assert_eq!(refused.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(read(own.join("saves/save1")), "mine");
    }

    // A write of a save that did not finish leaves a file beside it, which is
    // a run's too: the saves still move.
    #[test]
    fn saves_with_an_unfinished_write_beside_them_still_move() {
        let dir = concinnity_testing::TempTree::new();
        dir.write("arena/saves/save1", "mine");
        dir.write("arena/saves/save1.123.0.tmp", "half");
        let (project, outputs) = (dir.join("arena"), dir.join("kept"));
        std::fs::create_dir(&outputs).unwrap();

        assert!(carry_over(&project, &outputs).is_empty());
        assert_eq!(read(outputs.join("saves/save1")), "mine");
        for name in [
            "save1.tmp",
            "save1.x.0.tmp",
            "notes.123.0.tmp.txt",
            ".123.0.tmp",
        ] {
            assert!(!is_unfinished(name), "{name}");
        }
    }
}
