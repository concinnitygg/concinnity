//! Target wrapper around `crate::authoring::add_to_path`.
//!
//! Adds to the file `-f` names, else the project's application. With no
//! application, it adds to `app.jsonl` in the project's assets folder, making
//! the folder, and declares the `AppConfig` that makes it one when the file
//! lacks it; an application it starts gets a `.gitignore` at the top of the
//! project, unless the settings say not to. The page's upload adds the same
//! way to a project the server knows. An application found, rather than named,
//! is not changed through a link out of the project.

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
    let folder = crate::project::folder_or_cwd();
    let path = crate::project::root_or_cwd().join(APP_JSONL);
    let root = Path::new("");
    for line in add_to_app(&folder, root, &path, name, targets, template, ignore)? {
        println!("{line}");
    }
    Ok(())
}

/// Add the files `targets` name, relative to the assets folder of the project
/// in `folder`, to its application, as `cn add` run in that folder does. An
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
    let path = app_file(folder)?;
    let assets = crate::project::assets_of(folder)?;
    add_to_app(folder, &assets, &path, None, targets, None, ignore)
}

// Add `targets`, read against `root`, to the application at `path` of the
// project in `folder`, declaring its `AppConfig` when it has none. An
// application this starts gets its assets folder, and a `.gitignore` at the
// top of the project with the folders in `ignore` too, unless that is `None`;
// a failure leaves none of them behind.
fn add_to_app(
    folder: &Path,
    root: &Path,
    path: &Path,
    name: Option<&str>,
    targets: &[String],
    template: Option<&str>,
    ignore: Option<&[String]>,
) -> std::io::Result<Vec<String>> {
    stays_under(folder, path)?;
    let config = Some(app_config(&folder_name(folder))?);
    let created = !path.exists();
    let assets = path.parent().filter(|dir| created && !dir.exists());
    if let Some(assets) = assets {
        std::fs::create_dir(assets)?;
    }
    let undo = |e| {
        if let Some(assets) = assets {
            // Only an empty one goes: it may hold the file a person just put there.
            drop(std::fs::remove_dir(assets));
        }
        e
    };
    let report = add_in(root, path, name, targets, template, config).map_err(undo)?;
    if created
        && let Some(folders) = ignore
        && let Err(e) = write_gitignore(folder, folders)
    {
        drop(std::fs::remove_file(path));
        return Err(undo(e));
    }
    Ok(report)
}

/// The file of the application of the project in `folder`: the one its assets
/// folder holds, or the `app.jsonl` there that an add would make.
///
/// # Errors
///
/// When the project has several applications.
pub(crate) fn app_file(folder: &Path) -> std::io::Result<PathBuf> {
    let assets = crate::project::assets_of(folder)?;
    Ok(select(apps_under(&assets), None, folder)?
        .map_or_else(|| assets.join(APP_JSONL), |app| app.path))
}

/// Make the file at `path` an application of the project in `folder`, named
/// after that folder, writing it when it is not there.
///
/// # Errors
///
/// When the file cannot be written, or does not parse.
pub(crate) fn declare_app(folder: &Path, path: &Path) -> std::io::Result<()> {
    let name = folder_name(folder);
    if !path.exists() {
        // A link to nothing is refused rather than written through.
        return File::create_new(path)?
            .write_all(format!("{}\n", app_config_line(&name)).as_bytes());
    }
    let entry = app_config(&name)?;
    patch_world_jsonl_to(path, path, |assets| {
        assets.insert(0, entry);
        Ok(())
    })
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

    const ASSETS: &str = crate::project::ASSETS_DIR;

    #[test]
    fn a_project_adds_a_file_to_its_application_wherever_the_server_runs() {
        let dir = concinnity_testing::TempTree::new();
        dir.write("lamp/assets/intro.txt", "Hello\n");
        // What is at the top of the project is not content.
        dir.write("lamp/app.jsonl", "[\"AppConfig\",{\"name\":\"old\"}]\n");
        dir.write("lamp/notes.txt", "Elsewhere\n");
        let root = dir.join("lamp");
        let report = add_to_project(&root, &["intro.txt".to_string()], None).unwrap();
        assert_eq!(report, ["Added TextLabel 'intro'"]);
        let app = std::fs::read_to_string(root.join(ASSETS).join(APP_JSONL)).unwrap();
        assert!(app.starts_with(r#"["AppConfig",{"name":"lamp"}]"#), "{app}");
        assert!(app.contains("Hello"), "{app}");
        for missing in ["gone.glb", "notes.txt"] {
            let e = add_to_project(&root, &[missing.to_string()], None).unwrap_err();
            assert!(e.to_string().contains(missing), "{e}");
        }
    }

    // An add that starts an application makes the assets folder, and a failed
    // one takes back the folder it made.
    #[test]
    fn a_first_add_makes_the_assets_folder_and_a_failed_one_leaves_none() {
        let dir = concinnity_testing::TempTree::new();
        let assets = dir.join(ASSETS);
        add_to_project(dir.path(), &["NotAType".to_string()], Some(&[])).unwrap_err();
        assert!(!assets.exists());
        add_to_project(dir.path(), &["PointLight".to_string()], None).unwrap();
        assert!(assets.join(APP_JSONL).is_file());
        // Told of no folders to leave out, it writes no `.gitignore`.
        assert!(!dir.join(".gitignore").exists());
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
            ("folder", "assets", "../outside", "leads out of"),
            (
                "file",
                "assets/app.jsonl",
                "../../outside/app.jsonl",
                "leads out of",
            ),
            (
                "bare",
                "assets/app.jsonl",
                "../../plain/app.jsonl",
                "leads out of",
            ),
            (
                "gone",
                "assets/app.jsonl",
                "../../missing.jsonl",
                "app.jsonl is a link to nothing",
            ),
        ] {
            let root = dir.join(project);
            std::fs::create_dir_all(root.join(link).parent().unwrap()).unwrap();
            symlink(to, root.join(link)).unwrap();
            let refused = add_to_project(&root, &["PointLight".to_string()], Some(&[]));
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
        dir.write("shared/intro.txt", "Hello\n");
        std::os::unix::fs::symlink("shared", dir.join(ASSETS)).unwrap();
        add_to_project(dir.path(), &["intro.txt".to_string()], None).unwrap();
        let app = std::fs::read_to_string(dir.join("shared/app.jsonl")).unwrap();
        assert!(app.contains("Hello"), "{app}");
    }

    #[cfg(unix)]
    #[test]
    fn an_application_is_never_started_through_a_link() {
        let dir = concinnity_testing::TempTree::new();
        dir.write("lamp/assets/intro.txt", "Hello\n");
        let root = dir.join("lamp");
        let app = root.join(ASSETS).join(APP_JSONL);
        std::os::unix::fs::symlink("../../outside.jsonl", &app).unwrap();
        assert!(declare_app(&root, &app).is_err());
        assert!(add_to_project(&root, &["intro.txt".to_string()], None).is_err());
        assert!(!dir.join("outside.jsonl").exists());
        assert!(app.is_symlink());
    }

    #[test]
    fn a_new_application_file_declares_its_app_config_first() {
        let dir = concinnity_testing::TempTree::new();
        let path = dir.write(
            "garden/assets/app.jsonl",
            "[\"Logger\",{\"$id\":\"log\"}]\n",
        );

        declare_app(&dir.join("garden"), &path).unwrap();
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

    // The `.gitignore` goes at the top of the project, not beside the file.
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
        assert!(!dir.join(ASSETS).join(".gitignore").exists());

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
            "[\"Include\",{\"path\":\"parts/other.jsonl\"}]\n",
        );
        let root = dir.join("lamp");
        let e = add_to_project(&root, &["wrapper.jsonl".to_string()], Some(&[])).unwrap_err();
        assert!(e.to_string().contains("AppConfig"), "{e}");
        assert!(!root.join(ASSETS).join(APP_JSONL).exists());
        assert!(!root.join(".gitignore").exists());
    }
}
