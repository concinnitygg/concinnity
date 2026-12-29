//! `cn check`: validate one named file, or every `.jsonl` file of the project,
//! its applications' and those in its assets folder, each included file within
//! the files that include it. Any other `.jsonl` file is not the project's.

use std::collections::HashSet;
use std::io::{Error, ErrorKind};
use std::path::{Path, PathBuf};

use concinnity_api::authoring::{check_at_path, check_located, named, top_files};
use concinnity_api::project::{Target, project_files};

/// Validate files of assets and report their errors without building blobs.
///
/// `json_path` names one file, which must exist; `None` checks every `.jsonl`
/// file of the project in the working directory.
pub(crate) fn check(json_path: Option<&str>) -> std::io::Result<()> {
    match json_path {
        Some(file) => {
            let path = Target::file(file).resolve()?;
            let root = concinnity_api::project::root();
            check_at_path(&path, root.as_ref(), &path.display().to_string())
        }
        None => check_tree(&concinnity_api::project::folder_or_cwd()),
    }
}

// Check every `.jsonl` file of the project in `root`, with includes resolved
// against `root`: each file no other one includes as a whole, which checks the
// files it includes within it. Fail when any file holds a problem or a directory
// could not be read.
fn check_tree(root: &Path) -> std::io::Result<()> {
    let assets = concinnity_api::project::assets_name(root)?;
    let found = project_files(root, &root.join(&assets));
    let total = found.files.len() + found.unreadable.len();
    if total == 0 {
        let why = format!(
            "nothing to check here: no .jsonl file directly in this folder declares an \
             AppConfig, and there is none in {assets}/"
        );
        return Err(Error::new(ErrorKind::NotFound, why));
    }
    // Each file is named from `root`, as a command line names it.
    let label = |path: &Path| named(root, path);
    for (dir, e) in &found.unreadable {
        eprintln!("failed: {}\nerror:   {e}", label(dir));
    }
    // Each file holding a problem, once, by its canonical path.
    let mut failed: HashSet<PathBuf> = HashSet::new();
    let held = concinnity_api::project::root_of(root);
    for file in top_files(&found.files, &held) {
        let label = label(&file);
        match check_located(&file, Some(&held), &label) {
            Ok(located) => failed.extend(located.into_iter().map(|e| {
                let at = e.file.unwrap_or_else(|| file.clone());
                std::fs::canonicalize(&at).unwrap_or(at)
            })),
            Err(e) => {
                eprintln!("failed: {label}\nerror:   {e}");
                failed.insert(std::fs::canonicalize(&file).unwrap_or(file));
            }
        }
    }
    let failed = failed.len() + found.unreadable.len();
    if failed > 0 {
        return Err(Error::new(
            ErrorKind::InvalidData,
            format!("{failed} of {total} file(s) or folder(s) failed"),
        ));
    }
    println!("ok: {total} file(s) checked");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const VALID: &str = "[\"PhysicsConfig\",{\"$id\":\"phys\"}]\n";
    const APP: &str = "[\"AppConfig\",{\"name\":\"Arena\"}]\n";
    const INVALID: &str = "[\"NotARealAssetType\",{\"$id\":\"x\"}]\n";

    fn write(root: &Path, rel: &str, contents: &str) {
        let path = root.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, contents).unwrap();
    }

    // An explicit, existing path is validated in place -- the discovery branch
    // (and its process-global path anchors) is never touched.
    #[test]
    fn check_validates_an_explicit_existing_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("app.jsonl");
        std::fs::write(&path, VALID).unwrap();
        check(path.to_str()).unwrap();
    }

    #[test]
    fn check_reports_an_invalid_explicit_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("app.jsonl");
        std::fs::write(&path, INVALID).unwrap();
        assert!(check(path.to_str()).is_err());
    }

    #[test]
    fn check_of_a_missing_explicit_file_is_not_found() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("absent.jsonl");
        let err = check(path.to_str()).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::NotFound);
    }

    #[test]
    fn check_tree_passes_when_every_file_does() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "app.jsonl", APP);
        write(dir.path(), "assets/kits/physics.jsonl", VALID);
        check_tree(dir.path()).unwrap();
    }

    #[test]
    fn check_tree_counts_the_files_that_fail() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "app.jsonl", APP);
        write(dir.path(), "assets/kits/bad.jsonl", INVALID);
        write(dir.path(), "assets/kits/worse.jsonl", INVALID);
        let err = check_tree(dir.path()).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidData);
        assert!(err.to_string().contains("2 of 3"), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn check_tree_fails_on_an_unreadable_directory_but_checks_the_rest() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "app.jsonl", APP);
        write(dir.path(), "assets/locked/kit.jsonl", VALID);
        let locked = dir.path().join("assets/locked");
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).unwrap();
        let result = check_tree(dir.path());
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
        let err = result.unwrap_err();
        assert!(err.to_string().contains("1 of 2"), "{err}");
    }

    #[test]
    fn check_tree_resolves_includes_against_the_root() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "assets/kits/physics.jsonl", VALID);
        write(
            dir.path(),
            "arena.jsonl",
            "[\"AppConfig\",{\"name\":\"Arena\"}]\n[\"Include\",{\"path\":\"assets/kits/physics.jsonl\"}]\n",
        );
        check_tree(dir.path()).unwrap();
    }

    #[test]
    fn check_tree_checks_an_included_file_within_its_includer() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "app.jsonl",
            "[\"AppConfig\",{\"name\":\"Arena\"}]\n[\"Material\",{\"$id\":\"warm\"}]\n[\"ProceduralMesh\",{\"$id\":\"cube\",\"generator\":\"box\"}]\n[\"Include\",{\"path\":\"assets/parts/lamps.jsonl\"}]\n",
        );
        write(
            dir.path(),
            "assets/parts/lamps.jsonl",
            "[\"Prop\",{\"mesh\":\"cube\",\"material\":\"warm\"}]\n",
        );
        check_tree(dir.path()).unwrap();
    }

    #[test]
    fn check_tree_counts_an_included_file_that_fails_once() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "app.jsonl",
            "[\"AppConfig\",{\"name\":\"Arena\"}]\n[\"Include\",{\"path\":\"assets/kits/bad.jsonl\"}]\n",
        );
        write(
            dir.path(),
            "other.jsonl",
            "[\"AppConfig\",{\"name\":\"Arena\"}]\n[\"Include\",{\"path\":\"assets/kits/bad.jsonl\"}]\n",
        );
        write(
            dir.path(),
            "assets/kits/bad.jsonl",
            "[\"Prop\",{\"mesh\":\"nowhere\"}]\n",
        );
        let err = check_tree(dir.path()).unwrap_err();
        assert!(err.to_string().contains("1 of 3"), "{err}");
    }

    #[test]
    fn check_tree_without_jsonl_files_is_not_found() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "notes.txt", "");
        let err = check_tree(dir.path()).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::NotFound);
        // A file at the top that is no application's is not the project's.
        write(dir.path(), "events.jsonl", INVALID);
        let err = check_tree(dir.path()).unwrap_err();
        assert!(err.to_string().contains("none in assets/"), "{err}");
    }
}
