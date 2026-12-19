//! Target wrapper around `crate::authoring::add_to_path`.
//!
//! Adds to the file `-f` names, else the project's application. With no
//! application, it adds to `app.jsonl` in the working directory and declares
//! the `AppConfig` that makes it one when the file lacks it. The page's upload
//! adds the same way to a project the server knows.

use concinnity_cook::authoring::world::{
    APP_JSONL, declared_app_name, parse_entry, patch_world_jsonl_to,
};

use crate::authoring::{add_in, add_to_path};
use crate::command::Target;
use crate::command::app::{apps_under, select};
use crate::command::new::app_config_line;
use std::path::{Path, PathBuf};

/// Add the assets `targets` name to the file `target` names.
pub(crate) fn add(
    target: Target<'_>,
    name: Option<&str>,
    targets: &[String],
    template: Option<&str>,
) -> std::io::Result<()> {
    if let Some(path) = target.find()? {
        return add_to_path(&path, name, targets, template);
    }
    let path = PathBuf::from(APP_JSONL);
    add_to_path(&path, name, targets, template)?;
    if declared_app_name(&std::fs::read_to_string(&path)?).is_none() {
        declare_app(&path)?;
    }
    Ok(())
}

/// Add the files `targets` name, relative to `root`, to the application of
/// the project at `root`, as `cn add` run there does. Returns what changed, a
/// line each.
///
/// # Errors
///
/// When the project has several applications, or a target cannot be added.
pub(crate) fn add_to_project(root: &Path, targets: &[String]) -> std::io::Result<Vec<String>> {
    let path = app_file(root)?;
    let report = add_in(root, &path, None, targets, None)?;
    if declared_app_name(&std::fs::read_to_string(&path)?).is_none() {
        declare_app(&path)?;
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
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let line = app_config_line(dir);
    if !path.exists() {
        return std::fs::write(path, format!("{line}\n"));
    }
    let entry =
        parse_entry(&line).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    patch_world_jsonl_to(path, path, |assets| {
        assets.insert(0, entry);
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_project_adds_a_file_to_its_application_wherever_the_server_runs() {
        let dir = concinnity_testing::TempTree::new();
        dir.write("lamp/intro.txt", "Hello\n");
        let root = dir.join("lamp");
        let report = add_to_project(&root, &["intro.txt".to_string()]).unwrap();
        assert_eq!(report, ["Added TextLabel 'intro'"]);
        let app = std::fs::read_to_string(root.join(APP_JSONL)).unwrap();
        assert!(app.starts_with(r#"["AppConfig",{"name":"lamp"}]"#), "{app}");
        assert!(app.contains("Hello"), "{app}");
        let missing = add_to_project(&root, &["gone.glb".to_string()]).unwrap_err();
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
}
