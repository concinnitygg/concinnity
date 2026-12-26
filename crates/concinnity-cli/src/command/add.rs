//! Target wrapper around `crate::authoring::add_to_path`.
//!
//! Adds to the file `-f` names, else the project's application. With no
//! application, it starts one in a file at the top of the project named after
//! the project's folder, and gives it a `.gitignore` beside it, unless the
//! settings say not to. The
//! page's upload adds the same way to a project the server knows. An application
//! found, rather than named, is not changed through a link out of the project.

use concinnity_cook::authoring::world::parse_entry;

use crate::authoring::{add_in, add_to_path};
use crate::command::Target;
use crate::command::app::{apps_under, select, stays_under};
use crate::command::app_name::first_app;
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
    let folder = crate::project::folder_or_cwd();
    let app = AppFile::first(&folder)?;
    let root = Path::new("");
    for line in add_to_app(&folder, root, &app, name, targets, template, ignore)? {
        println!("{line}");
    }
    Ok(())
}

/// Add the files `targets` name, relative to the project's `folder`, to its
/// application, as `cn add` run in that folder does. An
/// application this starts gets a `.gitignore` with the folders in `ignore`
/// too, or none without any. Returns what changed, a line each.
///
/// # Errors
///
/// When the project has several applications, a link leads its file out of the
/// project, or a target cannot be added.
pub(crate) fn add_to_project(
    folder: &Path,
    targets: &[String],
    ignore: Option<&[String]>,
) -> std::io::Result<Vec<String>> {
    let app = AppFile::of(folder)?;
    add_to_app(folder, folder, &app, None, targets, None, ignore)
}

// The file of a project's application.
struct AppFile {
    path: PathBuf,
    // What the application is called when it is yet to be started.
    starts: Option<String>,
}

impl AppFile {
    // The one the project in `folder` has, or the one it would start.
    fn of(folder: &Path) -> std::io::Result<Self> {
        match select(apps_under(folder), None, folder)? {
            Some(app) => Ok(Self {
                path: app.path,
                starts: None,
            }),
            None => Self::first(folder),
        }
    }

    // The one a project with none starts.
    fn first(folder: &Path) -> std::io::Result<Self> {
        let (path, name) = first_app(folder)?;
        Ok(Self {
            path,
            starts: Some(name.title),
        })
    }
}

// Add `targets`, read against `root`, to the application `app` of the project
// in `folder`. An application this starts gets a `.gitignore` beside it with the
// folders in `ignore` too, unless that is `None`; a failure leaves neither
// behind.
fn add_to_app(
    folder: &Path,
    root: &Path,
    app: &AppFile,
    name: Option<&str>,
    targets: &[String],
    template: Option<&str>,
    ignore: Option<&[String]>,
) -> std::io::Result<Vec<String>> {
    let path = app.path.as_path();
    stays_under(folder, path)?;
    let config = app.starts.as_deref().map(app_config).transpose()?;
    let created = app.starts.is_some();
    let report = add_in(root, path, name, targets, template, config)?;
    if created
        && let Some(folders) = ignore
        && let Err(e) = write_gitignore(folder, folders)
    {
        drop(std::fs::remove_file(path));
        return Err(e);
    }
    Ok(report)
}

/// The file of the application of the project in `folder`: the one it has, or
/// the one that an add would make.
///
/// # Errors
///
/// When the project has several applications, or none and [`first_app`] names
/// none.
pub(crate) fn app_file(folder: &Path) -> std::io::Result<PathBuf> {
    Ok(AppFile::of(folder)?.path)
}

// [`app_config_line`] as an entry.
fn app_config(name: &str) -> std::io::Result<serde_json::Value> {
    parse_entry(&app_config_line(name))
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}

/// The `AppConfig` line that starts an application called `name`.
pub(crate) fn app_config_line(name: &str) -> String {
    serde_json::json!(["AppConfig", {"name": name}]).to_string()
}

/// The name of the folder `dir`, which an application started in it takes.
pub(crate) fn folder_name(dir: &Path) -> String {
    std::fs::canonicalize(dir)
        .ok()
        .and_then(|dir| dir.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_default()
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

    #[cfg(unix)]
    const ASSETS: &str = crate::project::ASSETS_DIR;

    #[test]
    fn a_project_adds_a_file_to_its_application_wherever_the_server_runs() {
        let dir = concinnity_testing::TempTree::new();
        dir.write("lamp/assets/intro.txt", "Hello\n");
        // An application's file in a subfolder is not the project's own.
        dir.write(
            "lamp/assets/app.jsonl",
            "[\"AppConfig\",{\"name\":\"old\"}]\n",
        );
        dir.write("notes.txt", "Elsewhere\n");
        let root = dir.join("lamp");
        let report = add_to_project(&root, &["assets/intro.txt".to_string()], None).unwrap();
        assert_eq!(report, ["Added TextLabel 'intro'"]);
        let app = std::fs::read_to_string(root.join("lamp.jsonl")).unwrap();
        assert!(app.starts_with(r#"["AppConfig",{"name":"lamp"}]"#), "{app}");
        assert!(app.contains("Hello"), "{app}");
        for missing in ["assets/gone.glb", "../notes.txt"] {
            let e = add_to_project(&root, &[missing.to_string()], None).unwrap_err();
            assert!(e.to_string().contains(missing), "{e}");
        }
    }

    // An add that starts an application puts it at the top of the project, and
    // a failed one leaves nothing there.
    #[test]
    fn a_first_add_makes_one_file_and_a_failed_one_leaves_none() {
        let dir = concinnity_testing::TempTree::new();
        dir.write("My Lamp/notes.txt", "");
        let root = dir.join("My Lamp");
        let there = || std::fs::read_dir(&root).unwrap().count();
        add_to_project(&root, &["NotAType".to_string()], Some(&[])).unwrap_err();
        assert_eq!(there(), 1);
        add_to_project(&root, &["PointLight".to_string()], None).unwrap();
        assert!(root.join("my-lamp.jsonl").is_file());
        assert_eq!(there(), 2);
        // Told of no folders to leave out, it writes no `.gitignore`.
        assert!(!root.join(".gitignore").exists());
    }

    #[cfg(unix)]
    #[test]
    fn a_project_adds_nothing_through_a_link_out_of_it() {
        use std::os::unix::fs::symlink;

        let dir = concinnity_testing::TempTree::new();
        // One application, and one file yet to be made one.
        let app = "[\"AppConfig\",{\"name\":\"Arena\"}]\n";
        dir.write("outside/app.jsonl", app);
        let link = "app.jsonl";
        for (project, to, why) in [
            ("file", "../outside/app.jsonl", "leads out of"),
            ("gone", "../missing.jsonl", "app.jsonl is a link to nothing"),
        ] {
            let root = dir.join(project);
            std::fs::create_dir_all(&root).unwrap();
            symlink(to, root.join(link)).unwrap();
            let refused = add_to_project(&root, &["PointLight".to_string()], Some(&[]));
            let refused = refused.unwrap_err().to_string();
            assert!(refused.contains(why), "{project}: {refused}");
            assert!(root.join(link).is_symlink(), "{project}");
            assert!(!root.join(".gitignore").exists(), "{project}");
        }
        assert!(!dir.join("missing.jsonl").exists());
        let outside = dir.join("outside");
        assert_eq!(
            std::fs::read_to_string(outside.join("app.jsonl")).unwrap(),
            app
        );
        assert_eq!(std::fs::read_dir(outside).unwrap().count(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn a_link_that_stays_in_the_project_is_followed() {
        let dir = concinnity_testing::TempTree::new();
        dir.write("shared/app.jsonl", "[\"AppConfig\",{\"name\":\"Arena\"}]\n");
        dir.write("shared/intro.txt", "Hello\n");
        std::os::unix::fs::symlink("shared", dir.join(ASSETS)).unwrap();
        std::os::unix::fs::symlink("shared/app.jsonl", dir.join("arena.jsonl")).unwrap();
        add_to_project(dir.path(), &["assets/intro.txt".to_string()], None).unwrap();
        let app = std::fs::read_to_string(dir.join("shared/app.jsonl")).unwrap();
        assert!(app.contains("Hello"), "{app}");
    }

    #[cfg(unix)]
    #[test]
    fn an_application_is_never_started_through_a_link() {
        let dir = concinnity_testing::TempTree::new();
        dir.write("lamp/assets/intro.txt", "Hello\n");
        let root = dir.join("lamp");
        let app = root.join("app.jsonl");
        std::os::unix::fs::symlink("../outside.jsonl", &app).unwrap();
        assert!(add_to_project(&root, &["assets/intro.txt".to_string()], None).is_err());
        assert!(!dir.join("outside.jsonl").exists());
        assert!(app.is_symlink());
    }

    #[test]
    fn a_first_add_never_writes_to_a_file_that_is_there() {
        let dir = concinnity_testing::TempTree::new();
        let light = "[\"PointLight\",{\"$id\":\"sun\"}]\n";
        let mine = dir.write("garden/garden.jsonl", light);
        add_to_project(&dir.join("garden"), &["PointLight".to_string()], None).unwrap();
        assert_eq!(std::fs::read_to_string(mine).unwrap(), light);
        let text = std::fs::read_to_string(dir.join("garden/garden-2.jsonl")).unwrap();
        let first = text.lines().next().unwrap();
        assert_eq!(first, r#"["AppConfig",{"name":"garden"}]"#);
        assert!(text.contains("PointLight"), "{text}");
    }

    #[test]
    fn the_starter_app_config_is_named_after_its_directory() {
        let parent = tempfile::tempdir().unwrap();
        let dir = parent.path().join("my-app");
        std::fs::create_dir(&dir).unwrap();
        assert_eq!(
            app_config_line(&folder_name(&dir)),
            r#"["AppConfig",{"name":"my-app"}]"#
        );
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

    // The file added declares no AppConfig itself; one it includes does.
    #[test]
    fn a_first_add_that_brings_in_another_application_leaves_nothing() {
        let dir = concinnity_testing::TempTree::new();
        dir.write(
            "lamp/assets/parts/other.jsonl",
            "[\"AppConfig\",{\"name\":\"other\"}]\n",
        );
        dir.write(
            "lamp/assets/wrapper.jsonl",
            "[\"Include\",{\"path\":\"assets/parts/other.jsonl\"}]\n",
        );
        let root = dir.join("lamp");
        let e =
            add_to_project(&root, &["assets/wrapper.jsonl".to_string()], Some(&[])).unwrap_err();
        assert!(e.to_string().contains("AppConfig"), "{e}");
        assert!(!root.join("lamp.jsonl").exists());
        assert!(!root.join(".gitignore").exists());
    }
}
