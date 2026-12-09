// The editor's per-user directory: where a project opened from the app keeps
// what it writes, and the list of projects the editor has opened.
//
// The editor takes no arguments. It opens on the recent-projects screen, and a
// project opened from there keeps its content where it is but writes its
// settings, saves, crash log, editor session and caches to a folder of its own
// under here, so the read-only bundle and the project hold none of them, and
// no two projects share any. Nothing is written anywhere else unless the person
// names the folder a new app goes in.

use std::path::{Path, PathBuf};

use concinnity_host::store::paths::{StateTree, per_user_base};

// The per-user directory's name.
const APP_DIR: &str = "Concinnity";
// The file in the per-user directory listing the projects the editor opened,
// one absolute path a line, most recent first.
const RECENT_FILE: &str = "recent-projects";
// How many projects the list keeps.
const RECENT_MAX: usize = 20;
// The folder under the per-user directory holding one folder per project.
const PROJECTS_DIR: &str = "projects";
// The folder under the per-user directory the recent-projects screen keeps its
// settings, crash log and caches in.
const PICKER_DIR: &str = "picker";
// The name the new-app dialog offers.
const NEW_APP_NAME: &str = "my-app";

// The file in the per-user directory naming the project the next launch opens:
// written by the recent-projects screen just before it restarts the process,
// and removed by the launch that reads it.
const PENDING_FILE: &str = "open-next";

// The per-user directory the editor writes to, under the platform's base.
// `None` when the platform names no base.
pub(crate) fn app_home() -> Option<PathBuf> {
    per_user_base().map(|base| base.join(APP_DIR))
}

// The tree a project opened from the app runs against: the project's content
// where it is, and everything the session writes or caches in the project's own
// folder under `home`.
pub(crate) fn per_user_tree(project: &Path, home: &Path) -> StateTree {
    let state = project_state_dir(project, home);
    StateTree::at(project)
        .with_writable(&state)
        .with_cache(&state)
}

// The tree the recent-projects screen runs against: a folder of its own under
// `home`, holding nothing but its settings, crash log and caches.
pub(crate) fn picker_tree(home: &Path) -> StateTree {
    StateTree::at(home.join(PICKER_DIR))
}

// The folder under `home` keeping `project`'s state: named for the project's
// folder and keyed by its whole path, so two projects with the same folder name
// never share one.
fn project_state_dir(project: &Path, home: &Path) -> PathBuf {
    let name = project
        .file_name()
        .map_or_else(|| "project".into(), |n| n.to_string_lossy());
    let key = concinnity_core::fnv::Fnv1a::of(project.as_os_str().as_encoded_bytes());
    home.join(PROJECTS_DIR).join(format!("{name}-{key:016x}"))
}

// The projects recorded in `home`, most recent first, leaving out any that is
// no longer a directory.
pub(crate) fn recent_projects(home: &Path) -> Vec<PathBuf> {
    recorded(home).into_iter().filter(|p| p.is_dir()).collect()
}

// Put `project` at the head of the list in `home`.
pub(crate) fn remember(home: &Path, project: &Path) -> std::io::Result<()> {
    let mut list = recorded(home);
    list.retain(|p| p != project);
    list.insert(0, project.to_path_buf());
    list.truncate(RECENT_MAX);
    write(home, &list)
}

// Take `project` off the list in `home`. The project itself is left alone.
pub(crate) fn forget(home: &Path, project: &Path) -> std::io::Result<()> {
    let mut list = recorded(home);
    let before = list.len();
    list.retain(|p| p != project);
    if list.len() == before {
        return Ok(());
    }
    write(home, &list)
}

// The project the last recent-projects screen asked for, taking the request so
// only this launch sees it. `None` when there is none, when it names no
// directory, or when it cannot be removed: a request that would outlive this
// launch is ignored, so the screen stays reachable.
pub(crate) fn take_pending_open(home: &Path) -> Option<PathBuf> {
    let file = home.join(PENDING_FILE);
    let text = std::fs::read_to_string(&file).ok()?;
    if let Err(e) = std::fs::remove_file(&file) {
        tracing::warn!("editor: could not take the project to open: {e}");
        return None;
    }
    let project = PathBuf::from(text.trim());
    (project.is_absolute() && project.is_dir()).then_some(project)
}

// What the recent-projects screen does outside the editor: the dialogs that
// pick a project and the restart that opens one. The screen takes them as a
// value so its tests can stand in for each.
#[derive(Clone, Copy)]
pub(crate) struct Ops {
    // Ask for a new app's folder and write the starter there.
    pub create: fn() -> std::io::Result<Option<PathBuf>>,
    // Ask for an existing project's folder.
    pub open: fn() -> std::io::Result<Option<PathBuf>>,
    // Restart this process on a project; returns only on failure.
    pub relaunch: fn(&Path, &Path) -> std::io::Error,
}

impl Ops {
    // The real dialogs and restart.
    pub(crate) const SYSTEM: Self = Self {
        create: create_app,
        open: open_folder,
        relaunch: relaunch_into,
    };
}

// Restart this process on `project`, named in `home` for the next launch to
// take. On Unix the process image is replaced in place, so the app keeps its
// one process; elsewhere a new process starts and this one exits. Returns only
// when the restart failed.
pub(crate) fn relaunch_into(home: &Path, project: &Path) -> std::io::Error {
    request_then(home, project, restart_self)
}

// Name `project` in `home` for the next launch, then run `restart`. A request
// left behind by a restart that failed is withdrawn, so no later launch opens
// the project unasked.
fn request_then(
    home: &Path,
    project: &Path,
    restart: impl FnOnce() -> std::io::Error,
) -> std::io::Error {
    let requested = std::fs::create_dir_all(home).and_then(|()| {
        std::fs::write(
            home.join(PENDING_FILE),
            project.to_string_lossy().as_bytes(),
        )
    });
    if let Err(e) = requested {
        return e;
    }
    let failed = restart();
    if let Err(e) = std::fs::remove_file(home.join(PENDING_FILE)) {
        tracing::warn!("editor: could not withdraw the project to open: {e}");
    }
    failed
}

// Replace this process with a fresh run of its own executable. Returns only on
// failure.
fn restart_self() -> std::io::Error {
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(e) => return e,
    };
    let mut command = std::process::Command::new(exe);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.exec()
    }
    #[cfg(not(unix))]
    {
        match command.spawn() {
            Ok(_) => std::process::exit(0),
            Err(e) => e,
        }
    }
}

// Ask for an existing project's folder, and open the project it belongs to.
// `Ok(None)` when the dialog is cancelled. The dialog is modal and blocking;
// main thread only.
pub(crate) fn open_folder() -> std::io::Result<Option<PathBuf>> {
    let mut dialog = rfd::FileDialog::new().set_title("Open an app's folder");
    let documents = documents_dir();
    if let Some(documents) = &documents {
        dialog = dialog.set_directory(documents);
    }
    let Some(dir) = dialog.pick_folder() else {
        return Ok(None);
    };
    project_of(&dir, documents.as_deref()).map(Some)
}

// The project a picked folder opens: the nearest folder at or above it holding
// a `.concinnity` marker, as `concinnity` finds a library's root, so a folder
// inside a project opens the whole project and its paths resolve. Without a
// marker, the folder itself, which must then hold an application directly. A
// marker at or above `documents`, such as one in the home folder, never makes
// the whole of it a project. Nothing below a folder is searched.
fn project_of(dir: &Path, documents: Option<&Path>) -> std::io::Result<PathBuf> {
    use concinnity_host::store::source::LIBRARY_MARKER;

    let marked = dir
        .ancestors()
        .take_while(|d| d.parent().is_some())
        .filter(|d| documents.is_none_or(|docs| !docs.starts_with(d)))
        .find(|d| d.join(LIBRARY_MARKER).is_dir());
    match marked {
        Some(root) => Ok(root.to_path_buf()),
        None if holds_app(dir) => Ok(dir.to_path_buf()),
        _ => Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("{} holds no app", folder_name(dir)),
        )),
    }
}

// A folder as the recent-projects screen names it in a message: its own name,
// which fits the narrow sidebar where a whole path would not.
pub(crate) fn folder_name(dir: &Path) -> String {
    dir.file_name()
        .map_or_else(|| dir.to_string_lossy(), |n| n.to_string_lossy())
        .into_owned()
}

// Whether a `.jsonl` file directly in `dir` declares an application.
fn holds_app(dir: &Path) -> bool {
    let Ok(read) = std::fs::read_dir(dir) else {
        return false;
    };
    read.filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "jsonl") && p.is_file())
        .filter_map(|p| std::fs::read_to_string(p).ok())
        .any(|text| concinnity_cook::authoring::world::declared_app_name(&text).is_some())
}

// Ask for the name and place of a new application, make a folder of that name
// there, and write the starter application into it. `Ok(None)` when the dialog
// is cancelled. Only the new folder is written: a folder that already exists
// is used only when it is empty. The dialog is modal and blocking; main thread
// only.
pub(crate) fn create_app() -> std::io::Result<Option<PathBuf>> {
    let mut dialog = rfd::FileDialog::new()
        .set_title("Create a new app")
        .set_file_name(NEW_APP_NAME);
    if let Some(documents) = documents_dir() {
        dialog = dialog.set_directory(documents);
    }
    let Some(dir) = dialog.save_file() else {
        return Ok(None);
    };
    make_app_folder(&dir)?;
    let app_path = dir.join(concinnity_cook::authoring::world::APP_JSONL);
    crate::command::write_starter(&app_path, &dir)?;
    Ok(Some(dir))
}

// Make `dir` for a new application: create it, or take it as it is when it is
// an empty folder already.
fn make_app_folder(dir: &Path) -> std::io::Result<()> {
    match std::fs::create_dir(dir) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            if dir.is_dir() && std::fs::read_dir(dir)?.next().is_none() {
                Ok(())
            } else {
                Err(std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    format!("{} already exists and is not empty", folder_name(dir)),
                ))
            }
        }
        Err(e) => Err(e),
    }
}

// The person's Documents folder, where the new-app dialog starts looking, as
// the operating system names it. Only a starting point: nothing is written
// there unless the person picks it. `None` where the platform has no lookup,
// which leaves the dialog to start where it likes.
fn documents_dir() -> Option<PathBuf> {
    os_documents_dir().filter(|dir| dir.is_dir())
}

#[cfg(target_os = "macos")]
fn os_documents_dir() -> Option<PathBuf> {
    use objc2_foundation::{NSFileManager, NSSearchPathDirectory, NSSearchPathDomainMask};

    let urls = NSFileManager::defaultManager().URLsForDirectory_inDomains(
        NSSearchPathDirectory::DocumentDirectory,
        NSSearchPathDomainMask::UserDomainMask,
    );
    let path = urls.firstObject()?.path()?;
    Some(PathBuf::from(path.to_string()))
}

#[cfg(windows)]
fn os_documents_dir() -> Option<PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    use windows::Win32::System::Com::CoTaskMemFree;
    use windows::Win32::UI::Shell::{FOLDERID_Documents, KF_FLAG_DEFAULT, SHGetKnownFolderPath};

    // SAFETY: the GUID is a valid static, and no access token asks for the
    // calling user's folder.
    let path = unsafe { SHGetKnownFolderPath(&FOLDERID_Documents, KF_FLAG_DEFAULT, None) }.ok()?;
    // SAFETY: on success the shell hands back a NUL-terminated wide string.
    let wide = unsafe { path.as_wide() }.to_vec();
    // SAFETY: the string was allocated by the shell with the COM allocator and
    // is freed once, after its contents were copied.
    unsafe { CoTaskMemFree(Some(path.0.cast_const().cast())) };
    Some(PathBuf::from(std::ffi::OsString::from_wide(&wide)))
}

#[cfg(not(any(target_os = "macos", windows)))]
fn os_documents_dir() -> Option<PathBuf> {
    None
}

// Every absolute path recorded in `home`, in order.
fn recorded(home: &Path) -> Vec<PathBuf> {
    std::fs::read_to_string(home.join(RECENT_FILE))
        .unwrap_or_default()
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .collect()
}

fn write(home: &Path, list: &[PathBuf]) -> std::io::Result<()> {
    std::fs::create_dir_all(home)?;
    let mut text = String::new();
    for path in list {
        text.push_str(&path.to_string_lossy());
        text.push('\n');
    }
    std::fs::write(home.join(RECENT_FILE), text)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIBRARY_MARKER_DIR: &str = concinnity_host::store::source::LIBRARY_MARKER;

    // A restart that fails takes back the request it left for the next
    // launch, and one that fails to be requested never runs.
    #[test]
    fn a_failed_relaunch_withdraws_its_request() {
        let tree = concinnity_testing::TempTree::new();
        let home = tree.join("home");
        let game = tree.join("game");
        let e = request_then(&home, &game, || {
            assert!(
                home.join(PENDING_FILE).is_file(),
                "requested before the restart"
            );
            std::io::Error::other("no exec here")
        });
        assert_eq!(e.to_string(), "no exec here");
        assert!(!home.join(PENDING_FILE).exists());
        assert_eq!(take_pending_open(&home), None);
    }

    // Only a folder with an application directly in it opens as a project.
    #[test]
    fn a_folder_opens_only_when_it_holds_an_app() {
        let tree = concinnity_testing::TempTree::new();
        let game = tree.join("game");
        std::fs::create_dir_all(game.join("nested")).unwrap();
        assert!(!holds_app(&game));
        let app = "[\"AppConfig\",{\"$id\":\"cfg\",\"name\":\"Game\"}]\n";
        std::fs::write(game.join("nested/app.jsonl"), app).unwrap();
        assert!(!holds_app(&game), "nothing under the folder is searched");
        std::fs::write(game.join("app.jsonl"), app).unwrap();
        assert!(holds_app(&game));
    }

    // A folder inside a project opens the project its marker names, a folder
    // with an app and no marker above opens itself, and a marker at or above
    // Documents never claims everything under it.
    #[test]
    fn a_folder_opens_the_project_it_belongs_to() {
        let tree = concinnity_testing::TempTree::new();
        // The host's own folders above the tree may hold a marker.
        let above = Some(tree.path());
        let app = |dir: &Path| {
            std::fs::create_dir_all(dir).unwrap();
            crate::command::write_starter(&dir.join("app.jsonl"), dir).unwrap();
        };
        let project = tree.join("work/game");
        let apps = project.join("assets/apps");
        app(&apps);
        assert_eq!(project_of(&apps, above).unwrap(), apps, "no marker: itself");
        std::fs::create_dir_all(project.join(LIBRARY_MARKER_DIR)).unwrap();
        assert_eq!(project_of(&apps, above).unwrap(), project);
        // The project's listing finds the app below its root.
        let listed: Vec<_> = crate::editor::worlds::files::list(Some(&project))
            .into_iter()
            .map(|w| (w.name, w.path))
            .collect();
        assert_eq!(
            listed,
            [("assets/apps/app".to_string(), apps.join("app.jsonl"))]
        );
        assert_eq!(project_of(&project, above).unwrap(), project);
        assert_eq!(project_of(&project.join("assets"), above).unwrap(), project);
        assert!(
            project_of(&tree.join("work"), above).is_err(),
            "no app, no marker"
        );

        let home = tree.join("home");
        let docs = home.join("Documents");
        let loose = docs.join("game");
        app(&loose);
        std::fs::create_dir_all(home.join(LIBRARY_MARKER_DIR)).unwrap();
        assert_eq!(project_of(&loose, Some(&docs)).unwrap(), loose);
    }

    // A project the screen asks for is opened by the next launch only, and a
    // request naming no directory opens the screen.
    #[test]
    fn a_pending_project_is_taken_once() {
        let tree = concinnity_testing::TempTree::new();
        let home = tree.join("home");
        let game = tree.join("game");
        std::fs::create_dir_all(&game).unwrap();
        assert_eq!(take_pending_open(&home), None);

        std::fs::create_dir_all(&home).unwrap();
        std::fs::write(home.join(PENDING_FILE), game.to_string_lossy().as_bytes()).unwrap();
        assert_eq!(take_pending_open(&home), Some(game));
        assert_eq!(take_pending_open(&home), None);

        std::fs::write(
            home.join(PENDING_FILE),
            tree.join("gone").to_string_lossy().as_bytes(),
        )
        .unwrap();
        assert_eq!(take_pending_open(&home), None);
        assert!(!home.join(PENDING_FILE).exists());
    }

    // The most recent project leads, a project opened again moves to the
    // front rather than appearing twice, and one that is gone is not listed.
    #[test]
    fn the_list_is_most_recent_first_and_lists_only_what_exists() {
        let tree = concinnity_testing::TempTree::new();
        let home = tree.join("home");
        let a = tree.join("a");
        let b = tree.join("b");
        std::fs::create_dir_all(&a).unwrap();
        std::fs::create_dir_all(&b).unwrap();
        assert!(recent_projects(&home).is_empty());

        remember(&home, &a).unwrap();
        remember(&home, &b).unwrap();
        assert_eq!(recent_projects(&home), [b.clone(), a.clone()]);
        remember(&home, &a).unwrap();
        assert_eq!(recent_projects(&home), [a.clone(), b.clone()]);

        std::fs::remove_dir(&b).unwrap();
        assert_eq!(recent_projects(&home), std::slice::from_ref(&a));

        forget(&home, &a).unwrap();
        assert!(recent_projects(&home).is_empty());
        assert!(a.is_dir(), "forgetting a project leaves it on disk");
    }

    #[test]
    fn the_list_keeps_a_bounded_number_of_absolute_paths() {
        let tree = concinnity_testing::TempTree::new();
        let home = tree.join("home");
        for i in 0..RECENT_MAX + 5 {
            remember(&home, &tree.join(&format!("p{i}"))).unwrap();
        }
        assert_eq!(recorded(&home).len(), RECENT_MAX);
        std::fs::write(home.join(RECENT_FILE), "relative\n").unwrap();
        assert!(recorded(&home).is_empty());
    }

    // A new app gets a folder of its own: an empty one is taken as it is, and
    // anything else already there is refused rather than written into.
    #[test]
    fn a_new_app_goes_in_a_new_or_empty_folder_only() {
        let tree = concinnity_testing::TempTree::new();
        let fresh = tree.join("fresh");
        make_app_folder(&fresh).unwrap();
        assert!(fresh.is_dir());
        make_app_folder(&fresh).unwrap();

        std::fs::write(fresh.join("notes.txt"), "kept").unwrap();
        assert!(make_app_folder(&fresh).is_err());
        let file = tree.join("file");
        std::fs::write(&file, "").unwrap();
        assert!(make_app_folder(&file).is_err());
    }

    // The project keeps its content; what the session writes and caches moves
    // to the project's own folder under the per-user directory.
    #[test]
    fn a_per_user_tree_writes_and_caches_per_user() {
        let project = Path::new("/Users/u/game");
        let home = Path::new("/Users/u/Library/Application Support/Concinnity");
        let tree = per_user_tree(project, home);
        let state = project_state_dir(project, home);
        assert!(
            state.starts_with(home.join(PROJECTS_DIR)),
            "{}",
            state.display()
        );
        assert_eq!(tree.content_root(), project);
        assert_eq!(tree.assets_dir(), project.join("assets"));
        assert_eq!(tree.settings_path(), state.join("settings"));
        assert_eq!(tree.crash_log_path(), state.join("crash.log"));
        assert_eq!(
            tree.runtime_cache_path().parent(),
            Some(&*state.join("cache"))
        );
        assert_eq!(
            tree.build_cache_path().parent(),
            Some(&*state.join("cache"))
        );
    }

    // Two projects never share a state folder, even with the same folder name.
    #[test]
    fn each_project_keeps_its_own_state_folder() {
        let home = Path::new("/home/u/.local/share/Concinnity");
        let a = project_state_dir(Path::new("/work/game"), home);
        let b = project_state_dir(Path::new("/other/game"), home);
        assert_ne!(a, b);
        assert_eq!(a, project_state_dir(Path::new("/work/game"), home));
        assert!(
            a.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("game-")
        );
    }
}
