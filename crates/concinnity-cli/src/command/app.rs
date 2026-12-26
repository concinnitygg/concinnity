//! The applications of a project: each `.jsonl` file directly in its folder
//! that declares an `AppConfig` of its own, on any line, and which one a command
//! means. A file in a subfolder is what applications include, whatever it
//! declares.
//!
//! The folder may be the top of a repository with other `.jsonl` files of any
//! size, so what each file declares is remembered with the size and modified
//! time it was read at, and read again only once one of them changes.

use std::collections::HashMap;
use std::io::{BufReader, Error, ErrorKind};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{Duration, SystemTime};

use concinnity_cook::authoring::world::{Declared, declared_app};
use concinnity_host::store::links::stay_in;

use crate::command::data_files::{DataFiles, data_files, top_data_file, top_data_files};

/// One application: the name its `AppConfig` declares, the file declaring it,
/// and the preview image it names, if any.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct App {
    pub(crate) name: String,
    pub(crate) path: PathBuf,
    pub(crate) preview: Option<String>,
}

/// Every application directly in the folder `root`, a project's or its archive,
/// in path order. A file that cannot be read is not one, and neither is one
/// whose `AppConfig` line does not read; `check` reports it.
pub(crate) fn apps_under(root: &Path) -> Vec<App> {
    listed(root)
        .into_iter()
        .filter_map(|(path, declared)| app_of(path, declared))
        .collect()
}

/// The application in the file `file` directly in `root`, when it is one of
/// [`apps_under`]'s. Reads that file alone.
pub(crate) fn app_at(root: &Path, file: &str) -> Option<App> {
    let path = top_data_file(root, file)?;
    let declared = declared_in(&path);
    app_of(path, declared)
}

/// Every file directly in `root` that is an application's, in path order: those
/// of [`apps_under`], and those with an `AppConfig` line that does not read.
pub(crate) fn app_files(root: &Path) -> Vec<PathBuf> {
    listed(root)
        .into_iter()
        .filter(|(_, declared)| *declared != Declared::Nothing)
        .map(|(path, _)| path)
        .collect()
}

/// Every `.jsonl` file of the project in `folder`, whose assets folder is
/// `assets`: its [`app_files`], then those under the assets folder, each file
/// once. Nothing else in the folder is looked at.
pub(crate) fn project_files(folder: &Path, assets: &Path) -> DataFiles {
    let mut found = DataFiles::default();
    if assets.symlink_metadata().is_ok() {
        found = data_files(assets);
    }
    let mut files = app_files(folder);
    files.append(&mut found.files);
    found.files = files;
    found.keep_first();
    found
}

// Every `.jsonl` file directly in `root` with what it declares.
fn listed(root: &Path) -> Vec<(PathBuf, Declared)> {
    let files = top_data_files(root);
    // What is remembered of files since gone from here goes too.
    let here = absolute(root);
    known().retain(|path, _| {
        path.parent() != Some(&here)
            || files
                .iter()
                .any(|file| file.file_name() == path.file_name())
    });
    files
        .into_iter()
        .map(|path| {
            let declared = declared_in(&path);
            (path, declared)
        })
        .collect()
}

fn app_of(path: PathBuf, declared: Declared) -> Option<App> {
    let Declared::App(declared) = declared else {
        return None;
    };
    Some(App {
        name: declared.name,
        preview: declared.preview,
        path,
    })
}

// How long before it is read a file must have last changed for what it
// declares to be remembered: a second change right after the first may leave its
// size and, on a file system that keeps coarse times, its modified time.
const SETTLED: Duration = Duration::from_secs(2);

// What a file declared when it had this size and modified time.
struct Known {
    size: u64,
    modified: SystemTime,
    declared: Declared,
}

fn known() -> std::sync::MutexGuard<'static, HashMap<PathBuf, Known>> {
    static KNOWN: OnceLock<Mutex<HashMap<PathBuf, Known>>> = OnceLock::new();
    KNOWN
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

fn absolute(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
}

// What the file at `path` declares. One that cannot be read declares nothing.
fn declared_in(path: &Path) -> Declared {
    let Ok(file) = std::fs::File::open(path) else {
        return Declared::Nothing;
    };
    let key = absolute(path);
    // Taken before the file is read, so a change meanwhile is seen next time.
    let stamp = file
        .metadata()
        .and_then(|found| Ok((found.len(), found.modified()?)))
        .ok();
    if let Some((size, modified)) = stamp
        && let Some(known) = known().get(&key)
        && (known.size, known.modified) == (size, modified)
    {
        return known.declared.clone();
    }
    let read_at = SystemTime::now();
    let Ok(declared) = declared_app(BufReader::with_capacity(READ_AHEAD, file)) else {
        return Declared::Nothing;
    };
    if let Some((size, modified)) = stamp
        && read_at
            .duration_since(modified)
            .is_ok_and(|since| since > SETTLED)
    {
        known().insert(
            key,
            Known {
                size,
                modified,
                declared: declared.clone(),
            },
        );
    }
    declared
}

// How much of a file is read at once.
const READ_AHEAD: usize = 256 << 10;

/// The application among `apps` a command means: the one named `wanted`, or
/// the only one when no name is given. `None` when there is none and none was
/// asked for. Paths in errors are shown relative to `root`.
///
/// # Errors
///
/// Returns an error listing the applications when several match, or when
/// `wanted` names none of them.
pub(crate) fn select(
    apps: Vec<App>,
    wanted: Option<&str>,
    root: &Path,
) -> std::io::Result<Option<App>> {
    let listing = |apps: &[App]| {
        use std::fmt::Write;
        let width = apps.iter().map(|a| a.name.len()).max().unwrap_or(0);
        let mut out = String::new();
        for a in apps {
            let path = a.path.strip_prefix(root).unwrap_or(&a.path);
            #[expect(
                clippy::let_underscore_must_use,
                reason = "writing to a String cannot fail"
            )]
            let _ = write!(out, "\n  {:<width$}  {}", a.name, path.display());
        }
        out
    };
    let Some(wanted) = wanted else {
        return match apps.len() {
            0 | 1 => Ok(apps.into_iter().next()),
            n => Err(Error::new(
                ErrorKind::InvalidInput,
                format!(
                    "found {n} applications; pick one with `--app <name>`:{}",
                    listing(&apps)
                ),
            )),
        };
    };
    let (mut named, others): (Vec<App>, Vec<App>) =
        apps.into_iter().partition(|a| a.name == wanted);
    match named.len() {
        1 => Ok(named.pop()),
        0 if others.is_empty() => Err(Error::new(
            ErrorKind::NotFound,
            format!("no application named '{wanted}': no file declares an AppConfig"),
        )),
        0 => Err(Error::new(
            ErrorKind::NotFound,
            format!(
                "no application named '{wanted}'; found:{}",
                listing(&others)
            ),
        )),
        n => Err(Error::new(
            ErrorKind::InvalidInput,
            format!(
                "{n} applications are named '{wanted}'; name one with `-f <file>`:{}",
                listing(&named)
            ),
        )),
    }
}

/// Check that no link leads the application's file at `path`, found under
/// `root`, out of it. A project may be anyone's, so this comes before a change
/// to a file nobody named.
///
/// # Errors
///
/// When a link leads it out or to nothing.
pub(crate) fn stays_under(root: &Path, path: &Path) -> std::io::Result<()> {
    stay_in(root, path.strip_prefix(root).unwrap_or(path))
}

/// The error a command that needs an application reports when the project
/// has none.
pub(crate) fn no_application() -> Error {
    let broken = app_files(&crate::project::folder_or_cwd());
    let why = match broken.first().and_then(|path| path.file_name()) {
        Some(file) => format!(
            "no application found here: the AppConfig line in {} does not read; `cn check` says \
             why",
            file.to_string_lossy()
        ),
        None => "no application found here: start one with `cn add`, declare an AppConfig in a \
                 .jsonl file directly in this folder, or name a file with `-f`"
            .to_string(),
    };
    Error::new(ErrorKind::NotFound, why)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn app(name: &str, path: &str) -> App {
        App {
            name: name.to_string(),
            path: PathBuf::from(path),
            preview: None,
        }
    }

    fn write(root: &Path, rel: &str, contents: &str) {
        let path = root.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, contents).unwrap();
    }

    #[test]
    fn only_top_files_declaring_an_app_config_are_applications() {
        let dir = tempfile::tempdir().unwrap();
        let config = |name: &str| format!("[\"AppConfig\",{{\"name\":\"{name}\"}}]\n");
        write(dir.path(), "arena.jsonl", &config("Arena"));
        write(dir.path(), "garden.jsonl", &config("Garden"));
        write(dir.path(), ".hidden.jsonl", &config("Hidden"));
        write(dir.path(), "parts/nested.jsonl", &config("Nested"));
        write(dir.path(), "kit.jsonl", "[\"Logger\",{}]\n");
        write(
            dir.path(),
            "wrapper.jsonl",
            "[\"Include\",{\"path\":\"arena.jsonl\"}]\n",
        );
        let at = |file: &str| dir.path().join(file).to_string_lossy().into_owned();
        assert_eq!(
            apps_under(dir.path()),
            [
                app("Arena", &at("arena.jsonl")),
                app("Garden", &at("garden.jsonl")),
            ]
        );
        assert_eq!(
            app_at(dir.path(), "arena.jsonl"),
            Some(app("Arena", &at("arena.jsonl")))
        );
        for not_one in [
            "parts/nested.jsonl",
            ".hidden.jsonl",
            "kit.jsonl",
            "../x.jsonl",
        ] {
            assert_eq!(app_at(dir.path(), not_one), None, "{not_one}");
        }
    }

    fn age(path: &Path, by: Duration) {
        let file = std::fs::File::options().write(true).open(path).unwrap();
        file.set_modified(SystemTime::now() - by).unwrap();
    }

    // A file is read once, and again when its size or its modified time says it
    // changed. One changed just now is not remembered.
    #[test]
    fn what_a_file_declares_is_remembered_until_it_changes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("arena.jsonl");
        let hour = Duration::from_secs(3600);
        let config = |name: &str| format!("[\"AppConfig\",{{\"name\":\"{name}\"}}]\n");
        let name = || apps_under(dir.path()).pop().map(|app| app.name);

        write(dir.path(), "arena.jsonl", &config("Arena"));
        assert_eq!(name().as_deref(), Some("Arena"));
        write(dir.path(), "arena.jsonl", &config("Arene"));
        assert_eq!(name().as_deref(), Some("Arene"), "it was changed just now");

        age(&path, hour);
        assert_eq!(name().as_deref(), Some("Arene"));
        let then = std::fs::metadata(&path).unwrap().modified().unwrap();
        write(dir.path(), "arena.jsonl", &config("Areni"));
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(then)
            .unwrap();
        assert_eq!(name().as_deref(), Some("Arene"), "it was read again");
        age(&path, 2 * hour);
        assert_eq!(name().as_deref(), Some("Areni"));

        std::fs::remove_file(&path).unwrap();
        assert_eq!(name(), None);
        assert!(!known().contains_key(&path));
    }

    #[test]
    fn a_projects_files_are_its_applications_and_what_its_assets_folder_holds() {
        let dir = tempfile::tempdir().unwrap();
        let config = "[\"AppConfig\",{\"name\":\"Arena\"}]\n";
        write(dir.path(), "arena.jsonl", config);
        write(dir.path(), "broken.jsonl", "[\"AppConfig\",{\n");
        write(dir.path(), "events.jsonl", "{\"at\":1}\n");
        write(dir.path(), "src/data/more.jsonl", config);
        let assets = dir.path().join("assets");
        let named = |found: DataFiles| -> Vec<String> {
            let files = found.files.iter();
            let named = files.map(|file| crate::authoring::named(dir.path(), file));
            named.collect()
        };
        let found = project_files(dir.path(), &assets);
        assert!(found.unreadable.is_empty());
        assert_eq!(named(found), ["arena.jsonl", "broken.jsonl"]);

        write(dir.path(), "assets/areas/sea/sea.jsonl", "");
        assert_eq!(
            named(project_files(dir.path(), &assets)),
            ["arena.jsonl", "broken.jsonl", "assets/areas/sea/sea.jsonl"]
        );
        let apps: Vec<String> = apps_under(dir.path()).into_iter().map(|a| a.name).collect();
        assert_eq!(apps, ["Arena"]);
    }

    #[test]
    fn the_only_application_is_picked_without_a_name() {
        let picked = select(vec![app("Arena", "a.jsonl")], None, Path::new("")).unwrap();
        assert_eq!(picked, Some(app("Arena", "a.jsonl")));
    }

    #[test]
    fn no_application_and_no_name_is_none() {
        assert_eq!(select(Vec::new(), None, Path::new("")).unwrap(), None);
    }

    #[test]
    fn several_applications_need_a_name_and_are_listed() {
        let apps = vec![
            app("Arena", "/p/apps/a.jsonl"),
            app("Garden", "/p/apps/g.jsonl"),
        ];
        let err = select(apps.clone(), None, Path::new("/p")).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
        let message = err.to_string();
        assert!(message.contains("--app"), "{message}");
        assert!(message.contains("Arena   apps/a.jsonl"), "{message}");
        assert!(message.contains("Garden  apps/g.jsonl"), "{message}");

        let picked = select(apps, Some("Garden"), Path::new("/p")).unwrap();
        assert_eq!(picked, Some(app("Garden", "/p/apps/g.jsonl")));
    }

    #[test]
    fn an_unknown_name_lists_the_applications_there_are() {
        let err = select(vec![app("Arena", "a.jsonl")], Some("Nope"), Path::new("")).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::NotFound);
        assert!(err.to_string().contains("Arena"), "{err}");

        let err = select(Vec::new(), Some("Nope"), Path::new("")).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::NotFound);
    }

    #[test]
    fn a_name_two_applications_share_asks_for_a_file() {
        let apps = vec![app("Arena", "a.jsonl"), app("Arena", "b.jsonl")];
        let err = select(apps, Some("Arena"), Path::new("")).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
        assert!(err.to_string().contains("-f"), "{err}");
    }
}
