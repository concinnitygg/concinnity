//! Areas: the parts of a project's world, each a folder under `areas/` in the
//! project's assets folder, whose index file the application includes. A file is
//! named from the project's folder, as an `Include` names it. An area is named
//! for what it holds, and every `$id` its files declare starts with its name and
//! a dot, so no two areas declare one id. The applications the server starts are
//! here too.

use std::path::Path;

use serde::{Deserialize, Serialize};

use super::scope::{FOLDS_CASE, same};
use super::writes::Writes;
use crate::authoring::app_config_line;
use crate::authoring::named;
use crate::project::{App, app_at, apps_under, free_names};
use crate::project::{Layout, archive_dir};

// The folder, at the top of the assets folder, that holds a project's areas.
const AREAS: &str = "areas";

/// The folder that holds the areas of the project at `at`, as it names it.
pub(super) fn areas_in(at: &Layout) -> String {
    format!("{}/{AREAS}", at.assets())
}

/// The folder of area `name` in the project at `at`, as it names it.
pub(super) fn folder_of(at: &Layout, name: &str) -> String {
    format!("{}/{AREAS}/{name}", at.assets())
}

/// The area the file at `path` in the project at `at` is in, by its name. On a
/// system whose file names ignore case, so does this.
pub(in crate::api) fn area_of(at: &Layout, path: &str) -> Option<String> {
    let rest = in_areas(at, path)?;
    let (name, file) = rest.split_once('/')?;
    if name.is_empty() || file.is_empty() {
        return None;
    }
    Some(if FOLDS_CASE {
        name.to_ascii_lowercase()
    } else {
        name.to_string()
    })
}

// What follows `areas/` in the path of the file at `path` in the project at
// `at`, when it is in that folder, which on a system whose file names ignore
// case is `Areas/` too.
fn in_areas<'a>(at: &Layout, path: &'a str) -> Option<&'a str> {
    let (top, rest) = at.in_assets(path)?.split_once('/')?;
    let named = if FOLDS_CASE {
        top.eq_ignore_ascii_case(AREAS)
    } else {
        top == AREAS
    };
    named.then_some(rest)
}

/// Whether a change to the project's file at `path` may change what an
/// application builds: it is in the assets folder, or a `.jsonl` file, which
/// an application may include from anywhere. A change to no such file needs no
/// check and no cook.
pub(super) fn builds(at: &Layout, path: &str) -> bool {
    let assets = at.assets();
    let jsonl = Path::new(path)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("jsonl"));
    let in_assets = path
        .get(..assets.len())
        .is_some_and(|top| same(top, assets))
        && path[assets.len()..].starts_with('/');
    jsonl || in_assets
}

/// The index file of area `name` in the project at `at`, which the application
/// includes.
pub(super) fn index_of(at: &Layout, name: &str) -> String {
    format!("{}/{name}.jsonl", folder_of(at, name))
}

/// What every `$id` declared in area `name` should start with.
pub(super) fn id_prefix(name: &str) -> String {
    format!("{name}.")
}

/// Whether area `name` is in the project at `at`: its index file is there.
pub(super) fn exists(at: &Layout, name: &str) -> bool {
    at.root().join(index_of(at, name)).is_file()
}

/// The application of the project at `root` a prompt is about, by [`app_of`].
///
/// # Errors
///
/// When the project has no application, or [`app_of`] finds none.
pub(super) fn application(root: &Path, chosen: Option<&str>) -> Result<App, String> {
    app_of(root, chosen)?
        .ok_or_else(|| "the project has no application (no file declares an AppConfig)".to_string())
}

/// Whether the project at `root` has an application, so it is not a new one.
pub(super) fn has_app(root: &Path) -> bool {
    !apps_under(root).is_empty()
}

// The application of the project at `root` in the file `chosen` directly in it,
// which the prompt is about, else the only one, or none in a new project.
fn app_of(root: &Path, chosen: Option<&str>) -> Result<Option<App>, String> {
    if let Some(file) = chosen {
        return app_at(root, file)
            .map(Some)
            .ok_or_else(|| format!("no application is in {file}"));
    }
    let mut apps = apps_under(root);
    match apps.len() {
        0 | 1 => Ok(apps.pop()),
        _ => {
            let names: Vec<String> = apps
                .iter()
                .map(|app| format!("{} ({})", app.name, named(root, &app.path)))
                .collect();
            Err(format!(
                "the project has several applications, and the request names none: {}",
                names.join(", ")
            ))
        }
    }
}

/// An application started for a prompt that asks for a new one.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct NewApp {
    /// Its file, directly in the project's folder.
    pub(super) file: String,
    /// What the file was started with.
    pub(super) text: String,
}

impl NewApp {
    fn of(file: &str, title: &str) -> Self {
        Self {
            file: file.to_string(),
            text: format!("{}\n", app_config_line(title)),
        }
    }

    /// Take the application away from the project at `root`, when its file
    /// still reads as it was started: whether it was. A file changed since, or
    /// another that took its place, is something else's and stays.
    ///
    /// # Errors
    ///
    /// When the file cannot be read or removed.
    pub(super) fn take_away(&self, root: &Path) -> std::io::Result<bool> {
        let path = root.join(&self.file);
        // A link is never the file that was started.
        if !path.symlink_metadata().is_ok_and(|at| at.is_file()) {
            return Ok(false);
        }
        let unchanged = std::fs::read(&path)? == self.text.as_bytes();
        if unchanged {
            std::fs::remove_file(&path)?;
        }
        Ok(unchanged)
    }
}

/// Start another application, called `title`, of the project at `root`: in the
/// first file [`free_names`] gives, so it never meets one that is there, one
/// that is archived, or one in `held`, which a prompt whose changes are kept
/// started an application in and whose undo may take it away. It is made for
/// `task`.
///
/// # Errors
///
/// When no file is free or the file cannot be made.
pub(super) fn start_new(
    root: &Path,
    title: &str,
    held: &[String],
    writes: &Writes,
    task: &str,
) -> Result<NewApp, String> {
    for name in free_names(title, root, &archive_dir(root), held) {
        let new = NewApp::of(&name.file, &name.title);
        match writes.make(task, &new.file, &new.text) {
            Ok(()) => return Ok(new),
            // Something else made that file just now: the next one is tried.
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(not_started(&e)),
        }
    }
    Err(format!("no file is free for an application called {title}"))
}

fn not_started(e: &std::io::Error) -> String {
    format!("the new application could not be started: {e}")
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;
    use crate::api::agent::scope::tests::layout;
    use crate::api::agent::writes::tests::writes;

    const APP: &str = "[\"AppConfig\",{\"name\":\"arena\"}]";

    #[test]
    fn a_file_is_in_the_area_its_folder_names() {
        let tree = TempTree::new();
        let at = layout(tree.path());
        let market = Some("market".to_string());
        assert_eq!(area_of(&at, "assets/areas/market/market.jsonl"), market);
        assert_eq!(area_of(&at, "assets/areas/market/stalls/a.jsonl"), market);
        let folded = area_of(&at, "assets/Areas/Market/a.jsonl");
        assert_eq!(folded, if FOLDS_CASE { market } else { None });
        for path in [
            "assets/areas/market",
            "assets/areas//x.jsonl",
            "app.jsonl",
            "assets/areasx/m/a.jsonl",
            "areas/market/a.jsonl",
        ] {
            assert_eq!(area_of(&at, path), None, "{path}");
        }
    }

    #[test]
    fn a_prompt_that_names_no_application_is_about_the_only_one() {
        let tree = TempTree::new();
        assert!(
            application(tree.path(), None)
                .unwrap_err()
                .contains("no application")
        );
        tree.write("app.jsonl", APP);
        assert_eq!(application(tree.path(), None).unwrap().name, "arena");
        // One in a subfolder is what an application includes, not another.
        tree.write("other/app.jsonl", "[\"AppConfig\",{\"name\":\"bench\"}]");
        assert_eq!(application(tree.path(), None).unwrap().name, "arena");
        tree.write("bench.jsonl", "[\"AppConfig\",{\"name\":\"bench\"}]");
        let several = application(tree.path(), None).unwrap_err();
        assert!(
            several.contains("arena (app.jsonl)") && several.contains("bench (bench.jsonl)"),
            "{several}"
        );
    }

    // Start one called `title` in the project at `project`.
    fn started(project: &Path, title: &str, held: &[&str]) -> NewApp {
        let held: Vec<String> = held.iter().map(|file| (*file).to_string()).collect();
        start_new(project, title, &held, &writes(project), "1").unwrap()
    }

    #[test]
    fn a_new_application_takes_a_file_and_a_name_no_other_has() {
        let tree = TempTree::new();
        tree.write("garden/notes.txt", "");
        let root = tree.join("garden");
        let name = |file: &str| app_at(&root, file).unwrap().name;
        assert_eq!(started(&root, "Pong", &[]).file, "pong.jsonl");
        assert_eq!(name("pong.jsonl"), "Pong");
        // One archived from a file keeps that file free for its return, and
        // one a kept prompt started stays that prompt's though it is gone.
        tree.write(
            "garden/.concinnity/archive/pong-2.jsonl",
            "[\"AppConfig\",{\"name\":\"Pong 2\"}]",
        );
        let third = started(&root, "Pong", &["pong-3.jsonl"]);
        assert_eq!(third.file, "pong-4.jsonl");
        assert_eq!(name("pong-4.jsonl"), "Pong 3");
    }

    #[test]
    fn a_new_application_goes_only_as_it_was_started() {
        let tree = TempTree::new();
        let root = tree.path();
        let started = started(root, "Race", &[]);
        let path = root.join(&started.file);
        // Another application took the file since: it is not the prompt's.
        let other = "[\"AppConfig\",{\"name\":\"Pong\"}]\n";
        std::fs::write(&path, other).unwrap();
        assert!(!started.take_away(root).unwrap());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), other);
        std::fs::write(&path, &started.text).unwrap();
        assert!(started.take_away(root).unwrap());
        assert!(!path.exists());
        // Gone already is no failure.
        assert!(!started.take_away(root).unwrap());
    }

    #[test]
    fn only_assets_and_jsonl_files_change_what_an_application_builds() {
        let tree = TempTree::new();
        let at = layout(tree.path());
        for built in [
            "app.jsonl",
            "levels/one.JSONL",
            "assets/a.png",
            "assets/x/y.hlsl",
        ] {
            assert!(builds(&at, built), "{built}");
        }
        for apart in [
            "src/main.rs",
            "README.md",
            "assetsx/a.png",
            "assets",
            ".env",
        ] {
            assert!(!builds(&at, apart), "{apart}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_new_application_is_never_written_through_a_link() {
        let tree = TempTree::new();
        let outside = TempTree::new();
        let link = tree.join("pong.jsonl");
        std::os::unix::fs::symlink(outside.join("pong.jsonl"), link).unwrap();
        assert_eq!(started(tree.path(), "Pong", &[]).file, "pong-2.jsonl");
        assert!(!outside.join("pong.jsonl").exists());
    }
}
