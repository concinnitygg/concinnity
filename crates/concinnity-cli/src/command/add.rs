//! Target wrapper around `crate::authoring::add_to_path`.
//!
//! Adds to the file `-f` names, else the project's application. With no
//! application, it adds to `app.jsonl` in the working directory and declares
//! the `AppConfig` that makes it one when the file lacks it; a file it creates
//! gets a `.gitignore` beside it, unless the settings say not to. The page's
//! upload adds the same way to a project the server knows. An application
//! found, rather than named, is not changed through a link out of the project.

use concinnity_cook::authoring::world::{APP_JSONL, parse_entry, patch_world_jsonl_to};

use crate::authoring::{add_in, add_to_path};
use crate::command::Target;
use crate::command::app::{apps_under, select, stays_under};
use std::fs::File;
use std::io::Write as _;
use std::path::{Component, Path, PathBuf};

/// Add the assets `targets` name to the file `target` names. An application
/// this starts gets a `.gitignore` with the folders in `ignore` too, or none
/// without any.
pub(crate) fn add(
    target: Target<'_>,
    name: Option<&str>,
    targets: &[String],
    template: Option<&str>,
    ignore: Option<&[String]>,
) -> std::io::Result<()> {
    if let Some(path) = target.find_to_change()? {
        return add_to_path(&path, name, targets, template);
    }
    let path = Path::new(APP_JSONL);
    for line in add_to_app(Path::new(""), path, name, targets, template, ignore)? {
        println!("{line}");
    }
    Ok(())
}

/// Add the files `targets` name, relative to `root`, to the application of
/// the project at `root`, as `cn add` run there does. An application this
/// starts gets a `.gitignore` with the folders in `ignore` too, or none without
/// any. Returns what changed, a line each.
///
/// # Errors
///
/// When the project has several applications, a link leads its file out of the
/// project, or a target cannot be added.
pub(crate) fn add_to_project(
    root: &Path,
    targets: &[String],
    ignore: Option<&[String]>,
) -> std::io::Result<Vec<String>> {
    let path = app_file(root)?;
    add_to_app(root, &path, None, targets, None, ignore)
}

// Add `targets`, read against `root`, to the application at `path`, declaring
// its `AppConfig` when it has none. A file this creates gets a `.gitignore`
// beside it, with the folders in `ignore` too, unless that is `None`; a failure
// leaves neither behind.
fn add_to_app(
    root: &Path,
    path: &Path,
    name: Option<&str>,
    targets: &[String],
    template: Option<&str>,
    ignore: Option<&[String]>,
) -> std::io::Result<Vec<String>> {
    stays_under(root, path)?;
    let dir = dir_of(path);
    let created = !path.exists();
    let report = add_in(root, path, name, targets, template, Some(app_config(dir)?))?;
    if created
        && let Some(folders) = ignore
        && let Err(e) = write_gitignore(dir, folders)
    {
        drop(std::fs::remove_file(path));
        return Err(e);
    }
    Ok(report)
}

/// The file of the application in the project at `root`: the one it holds, or
/// the `app.jsonl` at its top that an add would make.
///
/// # Errors
///
/// When the project has several applications.
pub(crate) fn app_file(root: &Path) -> std::io::Result<PathBuf> {
    Ok(select(apps_under(root), None, root)?.map_or_else(|| root.join(APP_JSONL), |app| app.path))
}

/// Make the file at `path` an application, named after its directory, writing
/// it when it is not there.
///
/// # Errors
///
/// When the file cannot be written, or does not parse.
pub(crate) fn declare_app(path: &Path) -> std::io::Result<()> {
    let dir = dir_of(path);
    if !path.exists() {
        // A link to nothing is refused rather than written through.
        return File::create_new(path)?.write_all(format!("{}\n", app_config_line(dir)).as_bytes());
    }
    let entry = app_config(dir)?;
    patch_world_jsonl_to(path, path, |assets| {
        assets.insert(0, entry);
        Ok(())
    })
}

// The directory the file at `path` is in.
fn dir_of(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

// [`app_config_line`] as an entry.
fn app_config(dir: &Path) -> std::io::Result<serde_json::Value> {
    parse_entry(&app_config_line(dir))
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}

// The `AppConfig` line that starts an application in `dir`, named after it.
fn app_config_line(dir: &Path) -> String {
    let name = std::fs::canonicalize(dir)
        .ok()
        .and_then(|dir| dir.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_default();
    serde_json::json!(["AppConfig", {"name": name}]).to_string()
}

/// Leave out of git the folders in `dir` that `folders` names, which the tools
/// write screenshots and exports to, when `dir` has no `.gitignore` yet. What
/// a build or a run writes is kept out of the project, so it needs no line, and
/// with no folder to name no file is written.
///
/// # Errors
///
/// When the file cannot be written.
pub(crate) fn write_gitignore(dir: &Path, folders: &[String]) -> std::io::Result<()> {
    let path = dir.join(".gitignore");
    // A link counts as one even when it leads nowhere.
    let text = gitignore(folders);
    if text.is_empty() || path.symlink_metadata().is_ok() {
        return Ok(());
    }
    std::fs::write(path, text)
}

fn gitignore(folders: &[String]) -> String {
    let mut text = String::new();
    for folder in folders {
        let line = pattern(folder);
        // The project itself is no folder to leave out.
        if !line.is_empty() {
            text.push_str(&line);
            text.push('\n');
        }
    }
    text
}

// The line that leaves out `folder` alone, each character git reads as more
// than itself escaped.
fn pattern(folder: &str) -> String {
    let mut line = String::new();
    for part in Path::new(folder).components() {
        if let Component::Normal(name) = part {
            line.push('/');
            for c in name.to_string_lossy().chars() {
                if matches!(c, '*' | '?' | '[' | '\\') {
                    line.push('\\');
                }
                line.push(c);
            }
        }
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_project_adds_a_file_to_its_application_wherever_the_server_runs() {
        let dir = concinnity_testing::TempTree::new();
        dir.write("lamp/intro.txt", "Hello\n");
        let root = dir.join("lamp");
        let report = add_to_project(&root, &["intro.txt".to_string()], None).unwrap();
        assert_eq!(report, ["Added TextLabel 'intro'"]);
        let app = std::fs::read_to_string(root.join(APP_JSONL)).unwrap();
        assert!(app.starts_with(r#"["AppConfig",{"name":"lamp"}]"#), "{app}");
        assert!(app.contains("Hello"), "{app}");
        let missing = add_to_project(&root, &["gone.glb".to_string()], None).unwrap_err();
        assert_eq!(missing.kind(), std::io::ErrorKind::NotFound);
    }

    #[cfg(unix)]
    #[test]
    fn a_project_adds_nothing_through_a_link_out_of_it() {
        use std::os::unix::fs::symlink;

        let dir = concinnity_testing::TempTree::new();
        // One application, and one file yet to be made one.
        let app = "[\"AppConfig\",{\"name\":\"Arena\"}]\n";
        dir.write("outside/app.jsonl", app);
        dir.write("plain/app.jsonl", "");
        for (project, link, to, why) in [
            ("folder", "apps", "../outside", "leads out of"),
            ("file", "app.jsonl", "../outside/app.jsonl", "leads out of"),
            ("bare", "app.jsonl", "../plain/app.jsonl", "leads out of"),
            (
                "gone",
                "app.jsonl",
                "../missing.jsonl",
                "app.jsonl is a link to nothing",
            ),
        ] {
            let root = dir.join(project);
            dir.write(&format!("{project}/intro.txt"), "Hello\n");
            symlink(to, root.join(link)).unwrap();
            let refused = add_to_project(&root, &["intro.txt".to_string()], Some(&[]));
            let refused = refused.unwrap_err().to_string();
            assert!(refused.contains(why), "{project}: {refused}");
            assert!(root.join(link).is_symlink(), "{project}");
            assert!(!root.join(".gitignore").exists(), "{project}");
        }
        assert!(!dir.join("missing.jsonl").exists());
        for (folder, text) in [("outside", app), ("plain", "")] {
            let folder = dir.join(folder);
            assert_eq!(
                std::fs::read_to_string(folder.join(APP_JSONL)).unwrap(),
                text
            );
            assert_eq!(std::fs::read_dir(folder).unwrap().count(), 1);
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_link_that_stays_in_the_project_is_followed() {
        let dir = concinnity_testing::TempTree::new();
        dir.write("shared/app.jsonl", "[\"AppConfig\",{\"name\":\"Arena\"}]\n");
        dir.write("intro.txt", "Hello\n");
        std::os::unix::fs::symlink("shared", dir.join("apps")).unwrap();
        add_to_project(dir.path(), &["intro.txt".to_string()], None).unwrap();
        let app = std::fs::read_to_string(dir.join("shared/app.jsonl")).unwrap();
        assert!(app.contains("Hello"), "{app}");
    }

    #[cfg(unix)]
    #[test]
    fn an_application_is_never_started_through_a_link() {
        let dir = concinnity_testing::TempTree::new();
        dir.write("lamp/intro.txt", "Hello\n");
        let root = dir.join("lamp");
        let app = root.join(APP_JSONL);
        std::os::unix::fs::symlink("../outside.jsonl", &app).unwrap();
        assert!(declare_app(&app).is_err());
        assert!(add_to_project(&root, &["intro.txt".to_string()], None).is_err());
        assert!(!dir.join("outside.jsonl").exists());
        assert!(app.is_symlink());
    }

    #[test]
    fn a_new_application_file_declares_its_app_config_first() {
        let parent = tempfile::tempdir().unwrap();
        let dir = parent.path().join("garden");
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join(APP_JSONL);
        std::fs::write(&path, "[\"Logger\",{\"$id\":\"log\"}]\n").unwrap();

        declare_app(&path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let first = text.lines().next().unwrap();
        assert_eq!(first, r#"["AppConfig",{"name":"garden"}]"#);
        assert!(text.contains("\"log\""), "{text}");
    }

    #[test]
    fn the_starter_app_config_is_named_after_its_directory() {
        let parent = tempfile::tempdir().unwrap();
        let dir = parent.path().join("my-app");
        std::fs::create_dir(&dir).unwrap();
        assert_eq!(app_config_line(&dir), r#"["AppConfig",{"name":"my-app"}]"#);
    }

    #[test]
    fn the_gitignore_leaves_out_the_folders_the_tools_write_to() {
        let text = gitignore(&["./shots/today".into(), "out[1]".into(), ".".into()]);
        assert_eq!(text, "/shots/today\n/out\\[1]\n");

        // With no folder in the project to leave out there is no file to write.
        let dir = tempfile::tempdir().unwrap();
        write_gitignore(dir.path(), &[".".into()]).unwrap();
        assert!(!dir.path().join(".gitignore").exists());
    }

    #[test]
    fn an_existing_gitignore_is_kept() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(".gitignore");
        std::fs::write(&path, "mine\n").unwrap();
        write_gitignore(dir.path(), &["shots".into()]).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "mine\n");
    }

    #[test]
    fn only_the_add_that_starts_an_application_writes_a_gitignore() {
        let dir = concinnity_testing::TempTree::new();
        let ignored = dir.join(".gitignore");
        let shots = ["shots".to_string()];
        add_to_project(dir.path(), &["PointLight".to_string()], Some(&shots)).unwrap();
        assert_eq!(
            std::fs::read_to_string(&ignored).unwrap(),
            gitignore(&shots)
        );

        std::fs::remove_file(&ignored).unwrap();
        add_to_project(dir.path(), &["PointLight".to_string()], Some(&shots)).unwrap();
        assert!(!ignored.exists());
    }

    #[test]
    fn an_add_told_not_to_starts_an_application_without_a_gitignore() {
        let dir = concinnity_testing::TempTree::new();
        add_to_project(dir.path(), &["PointLight".to_string()], None).unwrap();
        assert!(dir.join(APP_JSONL).exists());
        assert!(!dir.join(".gitignore").exists());
    }

    // The file added declares no AppConfig itself; one it includes does, from a
    // hidden folder no application is looked for in.
    #[test]
    fn a_first_add_that_brings_in_another_application_leaves_nothing() {
        let dir = concinnity_testing::TempTree::new();
        dir.write(
            "lamp/.kit/other.jsonl",
            "[\"AppConfig\",{\"name\":\"other\"}]\n",
        );
        dir.write(
            "lamp/wrapper.jsonl",
            "[\"Include\",{\"path\":\".kit/other.jsonl\"}]\n",
        );
        let root = dir.join("lamp");
        let e = add_to_project(&root, &["wrapper.jsonl".to_string()], Some(&[])).unwrap_err();
        assert!(e.to_string().contains("AppConfig"), "{e}");
        assert!(!root.join(APP_JSONL).exists());
        assert!(!root.join(".gitignore").exists());
    }
}
