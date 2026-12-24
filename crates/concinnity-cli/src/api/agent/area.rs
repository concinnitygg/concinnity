//! Areas: the parts of a project's world a task writes, each a folder under
//! `areas/` in the project's assets folder, whose index file the application
//! includes. Every `root` here is that assets folder, and a file is named
//! from it, as an `Include` names it. An area is named for
//! what it holds, outlives the task that made it, and every `$id` its files
//! declare starts with its name and a dot, so no two areas declare one id.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use concinnity_cook::Diagnostic;
use concinnity_cook::authoring::world::{APP_JSONL, entry_id, entry_type_name, parse_world_lines};
use concinnity_cook::build_only::include::file_root;
use concinnity_host::store::atomic::create_afresh;
use serde_json::json;

use super::scope::FOLDS_CASE;
use crate::authoring::{named, slashed};
use crate::command::{App, app_at, app_config_line, apps_under, declare_app, folder_name};

/// The folder, at the top of the assets folder, that holds a project's areas.
pub(super) const AREAS: &str = "areas";

// How many files a new application is tried in before none is said to be free.
const NEW_FILES: usize = 1000;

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

/// The area the project's file at `path` is in, by its name. On a system
/// whose file names ignore case, so does this.
pub(in crate::api) fn area_of(path: &str) -> Option<String> {
    let rest = in_areas(path)?;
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

/// What follows `areas/` in the project's file at `path`, when it is in that
/// folder, which on a system whose file names ignore case is `Areas/` too.
pub(super) fn in_areas(path: &str) -> Option<&str> {
    let (top, rest) = path.split_once('/')?;
    let named = if FOLDS_CASE {
        top.eq_ignore_ascii_case(AREAS)
    } else {
        top == AREAS
    };
    named.then_some(rest)
}

/// The area `name`'s index file, which the application includes.
pub(super) fn index_of(name: &str) -> String {
    format!("{AREAS}/{name}/{name}.jsonl")
}

/// What every `$id` declared in area `name` starts with.
pub(super) fn id_prefix(name: &str) -> String {
    format!("{name}.")
}

/// Whether area `name` is in the project at `root`: its index file is there.
pub(super) fn exists(root: &Path, name: &str) -> bool {
    root.join(index_of(name)).is_file()
}

/// Whether area `name` can be made in the project at `root`: nothing is in its
/// folder.
pub(super) fn is_free(root: &Path, name: &str) -> bool {
    std::fs::read_dir(root.join(AREAS).join(name)).map_or(true, |mut dir| dir.next().is_none())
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
/// [`app_of`] and [`joined`].
///
/// # Errors
///
/// When [`app_of`] finds no application.
pub(super) fn app_file(root: &Path, chosen: Option<&str>) -> Result<PathBuf, String> {
    Ok(joined(root, app_of(root, chosen)?))
}

/// The file new areas join in the project at `root`, whose application for
/// them is `app`. A project with none yet is a new one, whose application
/// will be the `app.jsonl` at the top of its assets folder, which [`start`]
/// makes.
pub(super) fn joined(root: &Path, app: Option<App>) -> PathBuf {
    app.map_or_else(|| root.join(APP_JSONL), |app| app.path)
}

/// Whether the file new applications start in, at the top of the assets
/// folder `root`, declares one, so the project is not a new one. Reads that file
/// alone.
pub(super) fn has_top_app(root: &Path) -> bool {
    app_at(root, APP_JSONL).is_some()
}

/// The application new areas join in the project at `root`: the one in the
/// file `chosen` at the top of it, which the prompt is about, else the only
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

/// An application just started, which can be taken back.
pub(super) struct Started {
    app: PathBuf,
    // What its file held before, when it was there.
    before: Option<Vec<u8>>,
}

impl Started {
    /// Leave its file as it was.
    pub(super) fn take_back(self) {
        drop(match self.before {
            Some(before) => std::fs::write(&self.app, before),
            None => std::fs::remove_file(&self.app),
        });
    }
}

/// Start the application of the new project at `root` in the file `app`, named
/// after the project's folder, keeping what that file already holds.
///
/// # Errors
///
/// When the file cannot be written, does not parse, or is reached through a
/// link, as for [`create`].
pub(super) fn start(project: &Path, root: &Path, app: &Path) -> Result<Started, String> {
    unlinked(root, app)?;
    let failed = |e: std::io::Error| format!("the project's application could not be started: {e}");
    let before = match std::fs::read(app) {
        Ok(before) => Some(before),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(failed(e)),
    };
    declare_app(project, app).map_err(failed)?;
    Ok(Started {
        app: app.to_path_buf(),
        before,
    })
}

/// An application started for a prompt that asks for a new one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct NewApp {
    /// Its file, as the assets folder names it.
    pub(super) file: String,
    /// What the file was started with.
    pub(super) text: String,
}

impl NewApp {
    /// Take the application away from the assets folder `root`, when its
    /// file still reads as it was started. A file changed since, or another
    /// that took its place, is something else's and stays.
    ///
    /// # Errors
    ///
    /// When the file cannot be read or removed.
    pub(super) fn take_away(&self, root: &Path) -> std::io::Result<()> {
        let path = root.join(&self.file);
        // A link is never the file that was started.
        if !path.symlink_metadata().is_ok_and(|at| at.is_file()) {
            return Ok(());
        }
        if std::fs::read_to_string(&path)? == self.text {
            std::fs::remove_file(&path)?;
        }
        Ok(())
    }
}

/// Start another application of the project at `project`, for a prompt that
/// asks for a new one: in the first file at the top of its assets folder
/// `root` that nothing is in, there or in `archive`, where its archived
/// applications are kept at the same paths, so restoring one never meets it.
/// A file in `held`, which a prompt whose changes are kept started an
/// application in, is passed over though the file is gone, so that prompt's
/// undo never meets another's application. It is named after the project's
/// folder, with a number when an application there or in the archive has that
/// name.
///
/// # Errors
///
/// When no file is free, the file cannot be written, or the assets folder is
/// reached through a link, as for [`create`].
pub(super) fn start_new(
    project: &Path,
    root: &Path,
    archive: &Path,
    held: &[String],
) -> Result<NewApp, String> {
    let taken: Vec<String> = apps_under(root)
        .into_iter()
        .chain(apps_under(archive))
        .map(|app| app.name)
        .collect();
    let base = folder_name(project);
    let name = (2..=taken.len() + 1)
        .map(|n| format!("{base} {n}"))
        .find(|name| !taken.contains(name))
        .filter(|_| taken.contains(&base))
        .unwrap_or(base);
    let text = format!("{}\n", app_config_line(&name));
    let there = |path: PathBuf| path.symlink_metadata().is_ok();
    let stem = APP_JSONL.strip_suffix(".jsonl").unwrap_or(APP_JSONL);
    for n in 1..=NEW_FILES {
        let file = if n == 1 {
            APP_JSONL.to_string()
        } else {
            format!("{stem}-{n}.jsonl")
        };
        if held.contains(&file) || there(root.join(&file)) || there(archive.join(&file)) {
            continue;
        }
        let path = root.join(&file);
        unlinked(root, &path)?;
        // Never written over: a file made by something else just now is not
        // the prompt's, and the next one is tried.
        let mut made = match File::create_new(&path) {
            Ok(made) => made,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("the new application could not be started: {e}")),
        };
        if let Err(e) = made.write_all(text.as_bytes()) {
            drop(made);
            drop(std::fs::remove_file(&path));
            return Err(format!("the new application could not be started: {e}"));
        }
        return Ok(NewApp { file, text });
    }
    Err(format!(
        "no file is free for a new application: {APP_JSONL} to {stem}-{NEW_FILES}.jsonl are taken"
    ))
}

/// Make the areas `names` in the project at `root` and join each to `app`:
/// write each one's empty index file, then the `Include` lines that name them,
/// so no `Include` ever names a missing file. Returns the files written, as
/// the project names them. Nothing is left behind when it fails.
///
/// # Errors
///
/// When a file cannot be written, `app` reads its includes from a folder
/// `areas/` is not in, or the way to `app` or to an area's index passes
/// through a link, whose target the journal does not note, so an undo could
/// not take back what was written there.
pub(super) fn create(root: &Path, app: &Path, names: &[String]) -> Result<Vec<String>, String> {
    if names.is_empty() {
        return Ok(Vec::new());
    }
    unlinked(root, app)?;
    for name in names {
        unlinked(root, &root.join(index_of(name)))?;
    }
    let mut lines = String::new();
    for line in includes(root, app, names)? {
        lines.push_str(&line);
        lines.push('\n');
    }
    let mut written = Vec::new();
    // The folders this made, shallowest first, which an undo takes away; one
    // that was there before stays, empty or not.
    let mut made = Vec::new();
    let undo = |written: &[String], made: &[PathBuf]| {
        for path in written {
            drop(std::fs::remove_file(root.join(path)));
        }
        for folder in made.iter().rev() {
            drop(std::fs::remove_dir(folder));
        }
    };
    for name in names {
        let index = index_of(name);
        let file = root.join(&index);
        for folder in [root.join(AREAS), root.join(AREAS).join(name)] {
            if !folder.exists() {
                if let Err(e) = std::fs::create_dir(&folder) {
                    undo(&written, &made);
                    return Err(format!("{index} could not be written: {e}"));
                }
                made.push(folder);
            }
        }
        if let Err(e) = std::fs::write(&file, "") {
            undo(&written, &made);
            return Err(format!("{index} could not be written: {e}"));
        }
        written.push(index);
    }
    if let Err(e) = append(root, app, &lines) {
        undo(&written, &made);
        return Err(format!("the application's file could not be written: {e}"));
    }
    written.push(named(root, app));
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

// The paths the application's file `app` in the project at `root` includes
// areas `names` by, one each.
fn included(root: &Path, app: &Path, names: &[String]) -> Result<Vec<String>, String> {
    let app_root = file_root(Some(app), Some(root), Some(root)).unwrap_or_else(|| root.into());
    names
        .iter()
        .map(|name| {
            let index = root.join(index_of(name));
            let from_app = index.strip_prefix(&app_root).map_err(|_| {
                format!(
                    "the application reads its includes from {}, which {AREAS}/ is not in",
                    app_root.display()
                )
            })?;
            Ok(slashed(from_app))
        })
        .collect()
}

// The lines that include areas `names` from the application's file `app` in
// the project at `root`, one each.
fn includes(root: &Path, app: &Path, names: &[String]) -> Result<Vec<String>, String> {
    let paths = included(root, app, names)?;
    Ok(paths
        .iter()
        .map(|path| json!(["Include", { "path": path }]).to_string())
        .collect())
}

// The path `line` of an application's file includes, when it is an `Include`.
fn include_of(line: &str) -> Option<String> {
    let value: serde_json::Value = serde_json::from_str(line).ok()?;
    let [kind, fields] = value.as_array()?.as_slice() else {
        return None;
    };
    let path = fields.get("path")?.as_str()?;
    (kind == "Include").then(|| path.trim_start_matches("./").to_string())
}

/// Take areas `names` away from the project at `root`: the lines that joined
/// them to the application's file `app` come out of it, then their index
/// files and folders go, and the folder of areas too when `all` says it was
/// made for them and it is empty. A line or file no longer there is passed by.
///
/// # Errors
///
/// When the application's file cannot be read or written.
pub(super) fn unmake(root: &Path, app: &Path, names: &[String], all: bool) -> Result<(), String> {
    unjoin(root, app, names)?;
    for name in names {
        drop(std::fs::remove_file(root.join(index_of(name))));
        drop(std::fs::remove_dir(root.join(AREAS).join(name)));
    }
    if all {
        drop(std::fs::remove_dir(root.join(AREAS)));
    }
    Ok(())
}

/// Take the lines that joined areas `names` to the application's file `app`
/// out of it, leaving the rest of it as it is now: what another task changed
/// there since stays. A line is one of them by what it says, an `Include` of
/// the area's index, however it is spaced. No agent may be writing `app`
/// meanwhile.
///
/// # Errors
///
/// When the application's file cannot be read or written, or when a line
/// that cannot be read as an `Include` still names an area's index, so the
/// area may still be joined: nothing is written then.
pub(super) fn unjoin(root: &Path, app: &Path, names: &[String]) -> Result<(), String> {
    let paths = included(root, app, names)?;
    let text = std::fs::read_to_string(app).map_err(|e| e.to_string())?;
    let mut kept = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        if include_of(line).is_some_and(|path| paths.contains(&path)) {
            continue;
        }
        // A comment joins nothing, whatever it names.
        if line.trim_start().starts_with("//") {
            kept.push_str(line);
            continue;
        }
        if let Some(path) = paths.iter().find(|path| line.contains(path.as_str())) {
            return Err(format!("a line of {} still names {path}", named(root, app)));
        }
        kept.push_str(line);
    }
    if kept.len() == text.len() {
        return Ok(());
    }
    rewrite(root, app, |_| kept).map_err(|e| e.to_string())
}

// Add `lines` at the end of the file at `path` in the project at `root`, on
// lines of their own.
fn append(root: &Path, path: &Path, lines: &str) -> std::io::Result<()> {
    rewrite(root, path, |mut text| {
        if !text.is_empty() && !text.ends_with('\n') {
            text.push('\n');
        }
        text.push_str(lines);
        text
    })
}

// Write the file at `path` in the project at `root` as `change` makes its
// text. The whole file is written beside it and moved over it with its
// permissions, so a reader never sees it half written. A read-only file, or
// one reached through a link, is left as it is.
fn rewrite(root: &Path, path: &Path, change: impl FnOnce(String) -> String) -> std::io::Result<()> {
    unlinked(root, path).map_err(std::io::Error::other)?;
    let permissions = std::fs::metadata(path)?.permissions();
    if permissions.readonly() {
        return Err(std::io::Error::other(format!(
            "{} is read-only",
            named(root, path)
        )));
    }
    let text = change(std::fs::read_to_string(path)?);
    let mut partial = path.as_os_str().to_owned();
    partial.push(".partial");
    let partial = PathBuf::from(partial);
    let written = create_afresh(&partial, File::options().write(true)).and_then(|mut file| {
        file.write_all(text.as_bytes())?;
        file.set_permissions(permissions)
    });
    written
        .and_then(|()| std::fs::rename(&partial, path))
        .inspect_err(|_| drop(std::fs::remove_file(&partial)))
}

/// Each `$id` declared in the project at `root`'s area files that does not
/// start with its area's prefix: its file, its line and what is wrong, in the
/// same words for each, so a list can show many as one.
pub(super) fn unprefixed_ids<'a>(
    root: &Path,
    files: impl IntoIterator<Item = &'a str>,
) -> Vec<(String, usize, Diagnostic)> {
    let mut problems = Vec::new();
    for path in files {
        let Some(name) = area_of(path) else {
            continue;
        };
        let prefix = id_prefix(&name);
        let Ok(text) = std::fs::read_to_string(root.join(path)) else {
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

    const APP: &str = "[\"AppConfig\",{\"name\":\"arena\"}]";

    #[test]
    fn an_include_comes_out_however_its_line_is_spaced() {
        let tree = TempTree::new();
        let app = tree.join("app.jsonl");
        let names = ["market".to_string()];
        for line in [
            r#"["Include",{"path":"areas/market/market.jsonl"}]"#,
            r#"[ "Include", { "path": "areas/market/market.jsonl" } ]"#,
            r#"["Include",{"path":"./areas/market/market.jsonl"}]"#,
        ] {
            tree.write("app.jsonl", format!("{APP}\n{line}\n[\"Other\",{{}}]\n"));
            unjoin(tree.path(), &app, &names).unwrap();
            let text = std::fs::read_to_string(&app).unwrap();
            assert_eq!(text, format!("{APP}\n[\"Other\",{{}}]\n"), "{line}");
        }
        // A comment that names the index stays, and holds nothing up.
        let noted = format!("{APP}\n// [\"Include\",{{\"path\":\"areas/market/market.jsonl\"}}]\n");
        tree.write("app.jsonl", &noted);
        unjoin(tree.path(), &app, &names).unwrap();
        assert_eq!(std::fs::read_to_string(&app).unwrap(), noted);
        // A line that names the index and cannot be read is not passed by.
        let broken = format!("{APP}\n[\"Include\" {{\"path\":\"areas/market/market.jsonl\"}}]\n");
        tree.write("app.jsonl", &broken);
        let refused = unjoin(tree.path(), &app, &names).unwrap_err();
        assert!(refused.contains("still names"), "{refused}");
        assert_eq!(std::fs::read_to_string(&app).unwrap(), broken);
    }

    #[cfg(unix)]
    #[test]
    fn appending_keeps_the_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        let app = tree.join("app.jsonl");
        std::fs::set_permissions(&app, std::fs::Permissions::from_mode(0o640)).unwrap();
        append(tree.path(), &app, "[\"Include\",{}]\n").unwrap();
        assert_eq!(
            std::fs::read_to_string(&app).unwrap(),
            format!("{APP}\n[\"Include\",{{}}]\n")
        );
        let mode = std::fs::metadata(&app).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o640);
        assert!(!tree.join("app.jsonl.partial").exists());
    }

    // A `.partial` left from before that links out of the project is taken
    // away as a link, never written through.
    #[cfg(unix)]
    #[test]
    fn a_stale_partial_link_is_never_written_through() {
        let tree = TempTree::new();
        let outside = TempTree::new();
        outside.write("victim.txt", "untouched");
        tree.write("app.jsonl", APP);
        let app = tree.join("app.jsonl");
        std::os::unix::fs::symlink(outside.join("victim.txt"), tree.join("app.jsonl.partial"))
            .unwrap();
        append(tree.path(), &app, "[\"Include\",{}]\n").unwrap();
        assert_eq!(
            std::fs::read_to_string(outside.join("victim.txt")).unwrap(),
            "untouched"
        );
        assert!(!app.is_symlink());
        assert_eq!(
            std::fs::read_to_string(&app).unwrap(),
            format!("{APP}\n[\"Include\",{{}}]\n")
        );
        assert!(!tree.join("app.jsonl.partial").exists());
    }

    #[test]
    fn a_read_only_app_file_is_left_as_it_is() {
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        let app = tree.join("app.jsonl");
        let writable = std::fs::metadata(&app).unwrap().permissions();
        let mut permissions = writable.clone();
        permissions.set_readonly(true);
        std::fs::set_permissions(&app, permissions).unwrap();
        let refused = create(tree.path(), &app, &["market".to_string()]).unwrap_err();
        assert!(refused.ends_with("app.jsonl is read-only"), "{refused}");
        assert_eq!(std::fs::read_to_string(&app).unwrap(), APP);
        assert!(!tree.join("app.jsonl.partial").exists());
        assert!(!tree.join(AREAS).exists(), "the area it made is taken back");
        // So the tree can go on every system.
        std::fs::set_permissions(&app, writable).unwrap();
    }

    #[test]
    fn a_failed_create_leaves_the_folders_that_were_there() {
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        let app = tree.join("app.jsonl");
        std::fs::create_dir_all(tree.join("areas/market")).unwrap();
        let writable = std::fs::metadata(&app).unwrap().permissions();
        let mut permissions = writable.clone();
        permissions.set_readonly(true);
        std::fs::set_permissions(&app, permissions).unwrap();
        create(tree.path(), &app, &["market".to_string()]).unwrap_err();
        assert!(tree.join("areas/market").is_dir());
        assert!(!tree.join("areas/market/market.jsonl").exists());
        std::fs::set_permissions(&app, writable).unwrap();
    }

    // The journal does not follow links, so an undo could not take back what
    // was written through one.
    #[cfg(unix)]
    #[test]
    fn no_area_is_added_through_a_link() {
        use std::os::unix::fs::symlink;
        let refused = |link: &str, to: &str, app: &str| {
            let tree = TempTree::new();
            tree.write("real/app.jsonl", APP);
            tree.write("real/areas/market/.keep", "");
            if let Some((parent, _)) = link.rsplit_once('/') {
                std::fs::create_dir_all(tree.join(parent)).unwrap();
            }
            symlink(to, tree.join(link)).unwrap();
            let app = tree.join(app);
            let refused = create(tree.path(), &app, &["market".to_string()]).unwrap_err();
            assert_eq!(
                std::fs::read_to_string(tree.join("real/app.jsonl")).unwrap(),
                APP
            );
            assert!(!tree.join("real/areas/market/market.jsonl").exists());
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
        let areas = refused("areas", "real/areas", "real/app.jsonl");
        assert!(areas.starts_with("areas is a link"), "{areas}");
        let area = refused("areas/market", "../real/areas/market", "real/app.jsonl");
        assert!(area.starts_with("areas/market is a link"), "{area}");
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
        let market = Some("market".to_string());
        assert_eq!(area_of("areas/market/market.jsonl"), market);
        assert_eq!(area_of("areas/market/stalls/a.jsonl"), market);
        let folded = area_of("Areas/Market/a.jsonl");
        assert_eq!(folded, if FOLDS_CASE { market } else { None });
        for path in [
            "areas/market",
            "areas//x.jsonl",
            "app.jsonl",
            "areasx/m/a.jsonl",
        ] {
            assert_eq!(area_of(path), None, "{path}");
        }
    }

    #[test]
    fn a_new_area_writes_its_file_before_the_include_that_names_it() {
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        let written = create(
            tree.path(),
            &tree.join("app.jsonl"),
            &["market".to_string(), "lamps".to_string()],
        )
        .unwrap();
        assert_eq!(
            written,
            [
                "areas/market/market.jsonl",
                "areas/lamps/lamps.jsonl",
                "app.jsonl"
            ]
        );
        assert!(exists(tree.path(), "market") && !is_free(tree.path(), "market"));
        let app = std::fs::read_to_string(tree.join("app.jsonl")).unwrap();
        assert_eq!(
            app,
            format!(
                "{APP}\n{}\n{}\n",
                r#"["Include",{"path":"areas/market/market.jsonl"}]"#,
                r#"["Include",{"path":"areas/lamps/lamps.jsonl"}]"#
            )
        );
    }

    #[test]
    fn a_failed_area_leaves_nothing_behind() {
        let tree = TempTree::new();
        let written = create(tree.path(), &tree.join("missing.jsonl"), &["market".into()]);
        assert!(written.unwrap_err().contains("application's file"));
        assert!(!tree.join(AREAS).exists());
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

    #[test]
    fn a_new_projects_application_starts_in_a_file_of_its_own_or_one_there() {
        let tree = TempTree::new();
        let app = app_file(tree.path(), None).unwrap();
        assert!(!has_top_app(tree.path()) && app == tree.join("app.jsonl"));
        let started = start(tree.path(), tree.path(), &app).unwrap();
        assert!(has_top_app(tree.path()));
        started.take_back();
        assert!(!app.exists());
        let light = "[\"PointLight\",{\"$id\":\"sun\"}]\n";
        tree.write("app.jsonl", light);
        let started = start(tree.path(), tree.path(), &app).unwrap();
        let text = std::fs::read_to_string(&app).unwrap();
        assert!(
            text.starts_with("[\"AppConfig\"") && text.contains("sun"),
            "{text}"
        );
        started.take_back();
        assert_eq!(std::fs::read_to_string(&app).unwrap(), light);
    }

    #[test]
    fn a_new_application_takes_a_file_and_a_name_no_other_has() {
        let tree = TempTree::new();
        let project = tree.join("garden");
        let (root, archive) = (project.join("content"), project.join("kept"));
        std::fs::create_dir_all(&root).unwrap();
        let name = |file: &str| app_at(&root, file).unwrap().name;
        let start = |held: &[String]| start_new(&project, &root, &archive, held).unwrap().file;
        assert_eq!(start(&[]), "app.jsonl");
        assert_eq!(name("app.jsonl"), "garden");
        // A file that is no application is still not written over, one
        // archived from a file keeps that file free for its return, and one
        // a kept prompt started stays that prompt's though it is gone.
        tree.write("garden/content/app-2.jsonl", "");
        tree.write(
            "garden/kept/app-3.jsonl",
            "[\"AppConfig\",{\"name\":\"garden 2\"}]",
        );
        assert_eq!(start(&["app-4.jsonl".to_string()]), "app-5.jsonl");
        assert_eq!(name("app-5.jsonl"), "garden 3");
        assert_eq!(apps_under(&root).len(), 2);
    }

    #[test]
    fn a_new_application_goes_only_as_it_was_started() {
        let tree = TempTree::new();
        let started = start_new(tree.path(), tree.path(), &tree.join("kept"), &[]).unwrap();
        let path = tree.join(&started.file);
        // Another application took the file since: it is not the prompt's.
        let other = "[\"AppConfig\",{\"name\":\"Pong\"}]\n";
        std::fs::write(&path, other).unwrap();
        started.take_away(tree.path()).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), other);
        std::fs::write(&path, &started.text).unwrap();
        started.take_away(tree.path()).unwrap();
        assert!(!path.exists());
        // Gone already is no failure.
        started.take_away(tree.path()).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_new_application_is_never_written_through_a_link() {
        let tree = TempTree::new();
        let outside = TempTree::new();
        std::os::unix::fs::symlink(outside.join("app.jsonl"), tree.join("app.jsonl")).unwrap();
        let started = start_new(tree.path(), tree.path(), &tree.join("kept"), &[]).unwrap();
        assert_eq!(started.file, "app-2.jsonl");
        assert!(!outside.join("app.jsonl").exists());
    }

    #[test]
    fn an_id_in_an_area_starts_with_its_name() {
        let tree = TempTree::new();
        tree.write(
            "areas/market/market.jsonl",
            "[\"PointLight\",{\"$id\":\"market.lamp\"}]\n\n[\"PointLight\",{\"$id\":\"lamp\"}]\n[\"PointLight\",{}]\n",
        );
        tree.write("app.jsonl", "[\"PointLight\",{\"$id\":\"sun\"}]\n");
        let problems = unprefixed_ids(tree.path(), ["areas/market/market.jsonl", "app.jsonl"]);
        assert_eq!(
            problems,
            [(
                "areas/market/market.jsonl".to_string(),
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
