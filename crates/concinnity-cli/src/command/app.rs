//! The applications of a project: each `.jsonl` file directly in its assets
//! folder that declares an `AppConfig` of its own, and which one a command
//! means. A file in a subfolder is what applications include, whatever it
//! declares.

use std::io::{Error, ErrorKind};
use std::path::{Path, PathBuf};

use concinnity_cook::authoring::registry::RegisteredType;
use concinnity_cook::authoring::world::{declared_app_name, declared_app_preview};
use concinnity_host::store::links::stay_in;

use crate::command::data_files::{top_data_file, top_data_files};

/// One application: the name its `AppConfig` declares, the file declaring it,
/// and the preview image it names, if any.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct App {
    pub(crate) name: String,
    pub(crate) path: PathBuf,
    pub(crate) preview: Option<String>,
}

/// Every application directly in the folder `root`, a project's assets
/// folder, in path order. A file that cannot be read is not one; `check`
/// reports it.
pub(crate) fn apps_under(root: &Path) -> Vec<App> {
    top_data_files(root)
        .into_iter()
        .filter_map(read_app)
        .collect()
}

/// The application in the file `file` directly in `root`, when it is one of
/// [`apps_under`]'s. Reads that file alone.
pub(crate) fn app_at(root: &Path, file: &str) -> Option<App> {
    read_app(top_data_file(root, file)?)
}

// The application the file at `path` declares.
fn read_app(path: PathBuf) -> Option<App> {
    let text = std::fs::read_to_string(&path).ok()?;
    // Most files are not applications, and naming the type is cheaper than
    // parsing every line to find that out.
    if !text.contains(RegisteredType::AppConfig.as_str()) {
        return None;
    }
    Some(App {
        name: declared_app_name(&text)?,
        preview: declared_app_preview(&text),
        path,
    })
}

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
    let root = crate::project::root_or_cwd();
    let assets = root.file_name().map_or_else(
        || crate::project::ASSETS_DIR.into(),
        |name| name.to_string_lossy(),
    );
    let why = if root.is_dir() {
        format!(
            "no application found in {assets}/: start one in {assets}/app.jsonl with `cn add`, \
             declare an AppConfig in a .jsonl file directly in {assets}/, or name a file with `-f`"
        )
    } else {
        format!(
            "no {assets}/ folder here, which is where a project's applications are: start one \
             in {assets}/app.jsonl with `cn add`, or name a file with `-f`"
        )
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
