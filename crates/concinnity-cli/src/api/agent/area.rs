//! Areas: the parts of a project's world a task writes, each a folder under
//! `areas/` in the project's assets folder, whose index file the application
//! includes. A file is named from the project's folder, as an `Include` names
//! it. An area is named for
//! what it holds, outlives the task that made it, and every `$id` its files
//! declare starts with its name and a dot, so no two areas declare one id.

use std::fs::File;
use std::path::{Path, PathBuf};

use concinnity_cook::Diagnostic;
use concinnity_cook::authoring::world::{entry_id, entry_type_name, parse_world_lines};
use concinnity_cook::build_only::include::file_root;
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::scope::FOLDS_CASE;
use super::writes::Writes;
use crate::authoring::{named, slashed};
use crate::command::{App, app_at, app_config_line, apps_under, first_app, free_names};
use crate::project::{Layout, archive_dir};

// The folder, at the top of the assets folder, that holds a project's areas.
const AREAS: &str = "areas";

// The longest name an area takes.
const NAME_CHARS: usize = 32;

/// Whether `name` can name an area: lowercase letters, digits and dashes, at
/// most 32, starting with a letter.
pub(super) fn valid_name(name: &str) -> bool {
    name.len() <= NAME_CHARS
        && name.starts_with(|c: char| c.is_ascii_lowercase())
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

/// The folder that holds the areas of the project at `at`, as it names it.
pub(super) fn areas_in(at: &Layout) -> String {
    format!("{}/{AREAS}", at.assets())
}

/// The folder of area `name` in the project at `at`, as it names it.
pub(super) fn folder_of(at: &Layout, name: &str) -> String {
    format!("{}/{AREAS}/{name}", at.assets())
}

/// The name of the area whose folder is `folder`.
pub(super) fn name_of(folder: &str) -> &str {
    folder.rsplit('/').next().unwrap_or(folder)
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

/// What follows `areas/` in the path of the file at `path` in the project at
/// `at`, when it is in that folder, which on a system whose file names ignore
/// case is `Areas/` too.
pub(super) fn in_areas<'a>(at: &Layout, path: &'a str) -> Option<&'a str> {
    let (top, rest) = at.in_assets(path)?.split_once('/')?;
    let named = if FOLDS_CASE {
        top.eq_ignore_ascii_case(AREAS)
    } else {
        top == AREAS
    };
    named.then_some(rest)
}

/// The index file of area `name` in the project at `at`, which the application
/// includes.
pub(super) fn index_of(at: &Layout, name: &str) -> String {
    format!("{}/{name}.jsonl", folder_of(at, name))
}

/// What every `$id` declared in area `name` starts with.
pub(super) fn id_prefix(name: &str) -> String {
    format!("{name}.")
}

/// Whether area `name` is in the project at `at`: its index file is there.
pub(super) fn exists(at: &Layout, name: &str) -> bool {
    at.root().join(index_of(at, name)).is_file()
}

/// Whether area `name` can be made in the project at `at`: nothing is in its
/// folder.
pub(super) fn is_free(at: &Layout, name: &str) -> bool {
    std::fs::read_dir(at.root().join(folder_of(at, name)))
        .map_or(true, |mut dir| dir.next().is_none())
}

/// The application of the project at `root` that new areas join, by
/// [`app_of`].
///
/// # Errors
///
/// When the project has no application, or [`app_of`] finds none.
pub(super) fn application(root: &Path, chosen: Option<&str>) -> Result<App, String> {
    app_of(root, chosen)?
        .ok_or_else(|| "the project has no application (no file declares an AppConfig)".to_string())
}

/// The file of the application new areas join in the project at `root`, by
/// [`app_of`]. A project with none yet is a new one, whose application will be
/// the one [`start`] makes.
///
/// # Errors
///
/// When [`app_of`] finds no application, or the new one can have no name.
pub(super) fn app_file(root: &Path, chosen: Option<&str>) -> Result<PathBuf, String> {
    match app_of(root, chosen)? {
        Some(app) => Ok(app.path),
        None => first_app(root)
            .map(|(path, _)| path)
            .map_err(|e| e.to_string()),
    }
}

/// Whether the project at `root` has an application, so it is not a new one.
pub(super) fn has_app(root: &Path) -> bool {
    !apps_under(root).is_empty()
}

/// The application new areas join in the project at `root`: the one in the
/// file `chosen` directly in it, which the prompt is about, else the only
/// one, or none in a new project.
///
/// # Errors
///
/// When `chosen` is no application's file, or none is chosen and the project
/// has several applications.
pub(super) fn app_of(root: &Path, chosen: Option<&str>) -> Result<Option<App>, String> {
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
                "the project has several applications, so a new area cannot pick one: {}",
                names.join(", ")
            ))
        }
    }
}

/// Start the application of the new project at `root` in a file of its own, both
/// named after the project's folder, for `task`.
///
/// # Errors
///
/// When it can have no name or its file cannot be made.
pub(super) fn start(root: &Path, writes: &mut Writes, task: &str) -> Result<NewApp, String> {
    let (_, name) = first_app(root).map_err(|e| e.to_string())?;
    let new = NewApp::of(&name.file, &name.title);
    writes
        .make(task, &new.file, &new.text)
        .map_err(|e| not_started(&e))?;
    Ok(new)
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
    writes: &mut Writes,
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

/// Check that areas `names` can be made in the project at `at` and joined to the
/// application's file `app`, there or about to be.
///
/// # Errors
///
/// When `app` cannot be written or reads its includes from a folder `areas/` is
/// not in, or the way to `app` or to an area's index passes through a link,
/// which nothing is written through.
pub(super) fn may_join(at: &Layout, app: &Path, names: &[String]) -> Result<(), String> {
    let root = at.root();
    unlinked(root, app)?;
    for name in names {
        unlinked(root, &root.join(index_of(at, name)))?;
    }
    includes(at, app, names)?;
    match File::options().append(true).open(app) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            Err(format!("{} cannot be written: {e}", named(root, app)))
        }
        _ => Ok(()),
    }
}

/// Make the areas `names` in the project at `at`, which [`may_join`] let, and
/// join each to `app`, for `task`: write each one's empty index file, then the
/// `Include` lines that name them, so no `Include` ever names a missing file.
/// Returns the files written, as the project names them.
///
/// # Errors
///
/// When a file cannot be written. What was made before it stays.
pub(super) fn create(
    at: &Layout,
    app: &Path,
    names: &[String],
    writes: &mut Writes,
    task: &str,
) -> Result<Vec<String>, String> {
    if names.is_empty() {
        return Ok(Vec::new());
    }
    let lines = includes(at, app, names)?;
    let mut written = Vec::new();
    for name in names {
        let index = index_of(at, name);
        writes
            .make(task, &index, "")
            .map_err(|e| format!("{index} could not be written: {e}"))?;
        written.push(index);
    }
    let app = named(at.root(), app);
    let joined = writes.rewrite(task, &app, |mut text| {
        if !text.is_empty() && !text.ends_with('\n') {
            text.push('\n');
        }
        for line in &lines {
            text.push_str(line);
            text.push('\n');
        }
        text
    });
    joined.map_err(|e| format!("the application's file could not be written: {e}"))?;
    written.push(app);
    Ok(written)
}

// Refuses `path` in the project at `root` when it, or a folder on the way to
// it, is a link, naming the first that is. Parts not there yet are no links.
fn unlinked(root: &Path, path: &Path) -> Result<(), String> {
    let Ok(inside) = path.strip_prefix(root) else {
        return Err(format!("{} is outside the project", path.display()));
    };
    let mut at = root.to_path_buf();
    for part in inside.components() {
        at.push(part);
        let name = named(root, &at);
        let meta = match std::fs::symlink_metadata(&at) {
            Ok(meta) => meta,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(format!("{name} could not be read: {e}")),
        };
        if meta.file_type().is_symlink() {
            return Err(format!(
                "{name} is a link; replace it with what it links to, to let agents add areas"
            ));
        }
    }
    Ok(())
}

// The paths the application's file `app` in the project at `at` includes
// areas `names` by, one each.
fn included(at: &Layout, app: &Path, names: &[String]) -> Result<Vec<String>, String> {
    let root = at.root();
    let app_root = file_root(Some(app), Some(root), Some(root)).unwrap_or_else(|| root.into());
    names
        .iter()
        .map(|name| {
            let index = root.join(index_of(at, name));
            let from_app = index.strip_prefix(&app_root).map_err(|_| {
                format!(
                    "the application reads its includes from {}, which {}/ is not in",
                    app_root.display(),
                    areas_in(at)
                )
            })?;
            Ok(slashed(from_app))
        })
        .collect()
}

// The lines that include areas `names` from the application's file `app` in
// the project at `at`, one each.
fn includes(at: &Layout, app: &Path, names: &[String]) -> Result<Vec<String>, String> {
    let paths = included(at, app, names)?;
    Ok(paths
        .iter()
        .map(|path| json!(["Include", { "path": path }]).to_string())
        .collect())
}

/// Each `$id` declared in the project at `at`'s area files that does not
/// start with its area's prefix: its file, its line and what is wrong, in the
/// same words for each, so a list can show many as one.
pub(super) fn unprefixed_ids<'a>(
    at: &Layout,
    files: impl IntoIterator<Item = &'a str>,
) -> Vec<(String, usize, Diagnostic)> {
    let mut problems = Vec::new();
    for path in files {
        let Some(name) = area_of(at, path) else {
            continue;
        };
        let prefix = id_prefix(&name);
        let Ok(text) = std::fs::read_to_string(at.root().join(path)) else {
            continue;
        };
        let Ok(entries) = parse_world_lines(&text) else {
            continue;
        };
        for (line, entry) in entries {
            if let Some(id) = entry_id(&entry).filter(|id| !id.starts_with(&prefix)) {
                problems.push((
                    path.to_string(),
                    line,
                    Diagnostic::asset(
                        entry_type_name(&entry).unwrap_or("asset"),
                        id,
                        format!("its `$id` is in area {name}, so it must start with '{prefix}'"),
                    ),
                ));
            }
        }
    }
    problems
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;
    use crate::api::agent::scope::tests::layout;
    use crate::api::agent::writes::tests::writes;

    const APP: &str = "[\"AppConfig\",{\"name\":\"arena\"}]";

    // Make areas `names` in the project in `tree` and join them to `app`.
    fn joined(tree: &TempTree, app: &Path, names: &[String]) -> Result<Vec<String>, String> {
        let at = layout(tree.path());
        may_join(&at, app, names)?;
        create(&at, app, names, &mut writes(tree.path()), "1")
    }

    // `path` in `tree` where the project really is, as an application is found.
    fn real(tree: &TempTree, path: &str) -> PathBuf {
        tree.path().canonicalize().unwrap().join(path)
    }

    #[test]
    fn a_read_only_app_file_is_left_as_it_is() {
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        let app = real(&tree, "app.jsonl");
        let writable = std::fs::metadata(&app).unwrap().permissions();
        let mut permissions = writable.clone();
        permissions.set_readonly(true);
        std::fs::set_permissions(&app, permissions).unwrap();
        let refused = joined(&tree, &app, &["market".to_string()]).unwrap_err();
        assert!(
            refused.starts_with("app.jsonl cannot be written"),
            "{refused}"
        );
        assert_eq!(std::fs::read_to_string(&app).unwrap(), APP);
        assert!(!tree.join("assets/areas").exists(), "no area is made");
        // So the tree can go on every system.
        std::fs::set_permissions(&app, writable).unwrap();
    }

    // Nothing is written where a link leads, which may be outside the project.
    #[cfg(unix)]
    #[test]
    fn no_area_is_added_through_a_link() {
        use std::os::unix::fs::symlink;
        let refused = |link: &str, to: &str, app: &str| {
            let tree = TempTree::new();
            tree.write("real/app.jsonl", APP);
            tree.write("real/assets/areas/market/.keep", "");
            if let Some((parent, _)) = link.rsplit_once('/') {
                std::fs::create_dir_all(tree.join(parent)).unwrap();
            }
            symlink(to, tree.join(link)).unwrap();
            let app = real(&tree, app);
            let refused = joined(&tree, &app, &["market".to_string()]).unwrap_err();
            assert_eq!(
                std::fs::read_to_string(tree.join("real/app.jsonl")).unwrap(),
                APP
            );
            assert!(!tree.join("real/assets/areas/market/market.jsonl").exists());
            refused
        };
        let file = refused("app.jsonl", "real/app.jsonl", "app.jsonl");
        assert!(
            file.starts_with("app.jsonl is a link; replace it with what"),
            "{file}"
        );
        let folder = refused("game", "real", "game/app.jsonl");
        assert!(folder.starts_with("game is a link"), "{folder}");
        let dangling = refused("gone", "nowhere", "gone/app.jsonl");
        assert!(dangling.starts_with("gone is a link"), "{dangling}");
        let areas = refused("assets/areas", "../real/assets/areas", "real/app.jsonl");
        assert!(areas.starts_with("assets/areas is a link"), "{areas}");
        let area = refused(
            "assets/areas/market",
            "../../real/assets/areas/market",
            "real/app.jsonl",
        );
        assert!(area.starts_with("assets/areas/market is a link"), "{area}");
    }

    #[test]
    fn an_area_is_named_in_lowercase_words() {
        for name in ["market", "lamps-2", "a"] {
            assert!(valid_name(name), "{name}");
        }
        for name in [
            "",
            "Market",
            "2lamps",
            "lamp.s",
            "lamp/s",
            "lamp_s",
            &"a".repeat(33),
        ] {
            assert!(!valid_name(name), "{name}");
        }
    }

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
    fn a_new_area_writes_its_file_before_the_include_that_names_it() {
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        let names = ["market".to_string(), "lamps".to_string()];
        let written = joined(&tree, &real(&tree, "app.jsonl"), &names).unwrap();
        assert_eq!(
            written,
            [
                "assets/areas/market/market.jsonl",
                "assets/areas/lamps/lamps.jsonl",
                "app.jsonl"
            ]
        );
        assert!(exists(&layout(tree.path()), "market") && !is_free(&layout(tree.path()), "market"));
        let app = std::fs::read_to_string(tree.join("app.jsonl")).unwrap();
        assert_eq!(
            app,
            format!(
                "{APP}\n{}\n{}\n",
                r#"["Include",{"path":"assets/areas/market/market.jsonl"}]"#,
                r#"["Include",{"path":"assets/areas/lamps/lamps.jsonl"}]"#
            )
        );
    }

    #[test]
    fn new_areas_join_the_one_application() {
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
        start_new(project, title, &held, &mut writes(project), "1").unwrap()
    }

    #[test]
    fn a_new_projects_application_is_named_after_its_folder() {
        let tree = TempTree::new();
        let light = "[\"PointLight\",{\"$id\":\"sun\"}]\n";
        tree.write("garden/garden.jsonl", light);
        let root = tree.join("garden");
        // The file there is no application, and is left as it is.
        let app = app_file(&root, None).unwrap();
        assert!(!has_app(&root) && app == root.join("garden-2.jsonl"));
        let started = start(&root, &mut writes(&root), "1").unwrap();
        assert_eq!(app_at(&root, "garden-2.jsonl").unwrap().name, "garden");
        started.take_away(&root).unwrap();
        assert!(!app.exists());
        let text = std::fs::read_to_string(root.join("garden.jsonl")).unwrap();
        assert_eq!(text, light);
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

    #[test]
    fn an_id_in_an_area_starts_with_its_name() {
        let tree = TempTree::new();
        tree.write(
            "assets/areas/market/market.jsonl",
            "[\"PointLight\",{\"$id\":\"market.lamp\"}]\n\n[\"PointLight\",{\"$id\":\"lamp\"}]\n[\"PointLight\",{}]\n",
        );
        tree.write("app.jsonl", "[\"PointLight\",{\"$id\":\"sun\"}]\n");
        let problems = unprefixed_ids(
            &layout(tree.path()),
            ["assets/areas/market/market.jsonl", "app.jsonl"],
        );
        assert_eq!(
            problems,
            [(
                "assets/areas/market/market.jsonl".to_string(),
                3,
                Diagnostic::asset(
                    "PointLight",
                    "lamp",
                    "its `$id` is in area market, so it must start with 'market.'"
                )
            )]
        );
    }
}
