//! Target wrapper around `crate::authoring::add_to_path`.
//!
//! Adds to the file `-f` names, else the project's application. With no
//! application, it adds to `app.jsonl` in the working directory and declares
//! the `AppConfig` that makes it one when the file lacks it; a file it creates
//! gets a `.gitignore` beside it, unless the settings say not to. The page's upload adds the same way to a
//! project the server knows.

use concinnity_cook::authoring::world::{APP_JSONL, parse_entry, patch_world_jsonl_to};
use concinnity_engine::launch::DEFAULT_SCREENSHOTS_DIR;
use concinnity_host::store::paths::GENERATED;

use crate::authoring::{add_in, add_to_path};
use crate::cli::DEFAULT_EXPORT_DIR;
use crate::command::Target;
use crate::command::app::{apps_under, select};
use std::path::{Path, PathBuf};

/// Add the assets `targets` name to the file `target` names. `ignore` gives an
/// application this starts a `.gitignore`.
pub(crate) fn add(
    target: Target<'_>,
    name: Option<&str>,
    targets: &[String],
    template: Option<&str>,
    ignore: bool,
) -> std::io::Result<()> {
    if let Some(path) = target.find()? {
        return add_to_path(&path, name, targets, template);
    }
    let path = Path::new(APP_JSONL);
    for line in add_to_app(Path::new(""), path, name, targets, template, ignore)? {
        println!("{line}");
    }
    Ok(())
}

/// Add the files `targets` name, relative to `root`, to the application of
/// the project at `root`, as `cn add` run there does. `ignore` gives an
/// application this starts a `.gitignore`. Returns what changed, a line each.
///
/// # Errors
///
/// When the project has several applications, or a target cannot be added.
pub(crate) fn add_to_project(
    root: &Path,
    targets: &[String],
    ignore: bool,
) -> std::io::Result<Vec<String>> {
    let path = app_file(root)?;
    add_to_app(root, &path, None, targets, None, ignore)
}

// Add `targets`, read against `root`, to the application at `path`, declaring
// its `AppConfig` when it has none. A file this creates gets a `.gitignore`
// beside it when `ignore` says so; a failure leaves neither behind.
fn add_to_app(
    root: &Path,
    path: &Path,
    name: Option<&str>,
    targets: &[String],
    template: Option<&str>,
    ignore: bool,
) -> std::io::Result<Vec<String>> {
    let dir = dir_of(path);
    let created = !path.exists();
    let report = add_in(root, path, name, targets, template, Some(app_config(dir)?))?;
    if created
        && ignore
        && let Err(e) = write_gitignore(dir)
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
        return std::fs::write(path, format!("{}\n", app_config_line(dir)));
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

/// Leave out of git what the tools write when `dir` has no `.gitignore` yet.
///
/// # Errors
///
/// When the file cannot be written.
pub(crate) fn write_gitignore(dir: &Path) -> std::io::Result<()> {
    let path = dir.join(".gitignore");
    // A link counts as one even when it leads nowhere.
    if path.symlink_metadata().is_ok() {
        return Ok(());
    }
    std::fs::write(path, gitignore())
}

fn gitignore() -> String {
    let dirs = [DEFAULT_SCREENSHOTS_DIR, DEFAULT_EXPORT_DIR];
    let mut text = String::new();
    for name in GENERATED.iter().chain(&dirs) {
        text.push('/');
        text.push_str(name);
        text.push('\n');
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_project_adds_a_file_to_its_application_wherever_the_server_runs() {
        let dir = concinnity_testing::TempTree::new();
        dir.write("lamp/intro.txt", "Hello\n");
        let root = dir.join("lamp");
        let report = add_to_project(&root, &["intro.txt".to_string()], true).unwrap();
        assert_eq!(report, ["Added TextLabel 'intro'"]);
        let app = std::fs::read_to_string(root.join(APP_JSONL)).unwrap();
        assert!(app.starts_with(r#"["AppConfig",{"name":"lamp"}]"#), "{app}");
        assert!(app.contains("Hello"), "{app}");
        let missing = add_to_project(&root, &["gone.glb".to_string()], true).unwrap_err();
        assert_eq!(missing.kind(), std::io::ErrorKind::NotFound);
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
    fn the_gitignore_leaves_out_what_the_tools_write() {
        let text = gitignore();
        for name in [
            "/data",
            "/cook-lock.json",
            "/cache",
            "/settings",
            "/screenshots",
            "/dist",
        ] {
            assert!(text.lines().any(|line| line == name), "{name}: {text}");
        }
        assert!(!text.contains("jsonl"));
    }

    #[test]
    fn an_existing_gitignore_is_kept() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(".gitignore");
        std::fs::write(&path, "mine\n").unwrap();
        write_gitignore(dir.path()).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "mine\n");
    }

    #[test]
    fn only_the_add_that_starts_an_application_writes_a_gitignore() {
        let dir = concinnity_testing::TempTree::new();
        let ignored = dir.join(".gitignore");
        add_to_project(dir.path(), &["PointLight".to_string()], true).unwrap();
        assert_eq!(std::fs::read_to_string(&ignored).unwrap(), gitignore());

        std::fs::remove_file(&ignored).unwrap();
        add_to_project(dir.path(), &["PointLight".to_string()], true).unwrap();
        assert!(!ignored.exists());
    }

    #[test]
    fn an_add_told_not_to_starts_an_application_without_a_gitignore() {
        let dir = concinnity_testing::TempTree::new();
        add_to_project(dir.path(), &["PointLight".to_string()], false).unwrap();
        assert!(dir.join(APP_JSONL).exists());
        assert!(!dir.join(".gitignore").exists());
    }

    // The file added declares no AppConfig itself; one it includes does.
    #[test]
    fn a_first_add_that_brings_in_another_application_leaves_nothing() {
        let dir = concinnity_testing::TempTree::new();
        dir.write("other/app.jsonl", "[\"AppConfig\",{\"name\":\"other\"}]\n");
        dir.write(
            "lamp/wrapper.jsonl",
            "[\"Include\",{\"path\":\"../other/app.jsonl\"}]\n",
        );
        let root = dir.join("lamp");
        let e = add_to_project(&root, &["wrapper.jsonl".to_string()], true).unwrap_err();
        assert!(e.to_string().contains("AppConfig"), "{e}");
        assert!(!root.join(APP_JSONL).exists());
        assert!(!root.join(".gitignore").exists());
    }
}
