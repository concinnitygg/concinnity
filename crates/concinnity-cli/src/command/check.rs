//! `cn check`: validate one named file, or every `.jsonl` file in the
//! project's assets folder, each included file within the files that include
//! it.

use std::collections::HashSet;
use std::io::{Error, ErrorKind};
use std::path::{Path, PathBuf};

use crate::authoring::{check_at_path, check_located, top_files};
use crate::command::Target;
use crate::command::data_files::{DATA_EXTENSION, data_files};

/// Validate files of assets and report their errors without building blobs.
///
/// `json_path` names one file, which must exist; `None` checks every `.jsonl`
/// file in the assets folder of the project in the working directory.
pub(crate) fn check(json_path: Option<&str>) -> std::io::Result<()> {
    match json_path {
        Some(file) => {
            let path = Target::file(file).resolve()?;
            let root = crate::project::content_root();
            check_at_path(&path, root.as_deref(), &path.display().to_string())
        }
        None => check_tree(Path::new(&crate::project::assets_name(Path::new("."))?)),
    }
}

// Check every `.jsonl` file under `root`, with includes resolved against
// `root`: each file no other one includes as a whole, which checks the files it
// includes within it. Fail when any file holds a problem or a directory could
// not be read.
fn check_tree(root: &Path) -> std::io::Result<()> {
    if !root.is_dir() {
        let why = format!(
            "no {} folder here, which is where a project's .{DATA_EXTENSION} files are",
            root.display()
        );
        return Err(Error::new(ErrorKind::NotFound, why));
    }
    let found = data_files(root);
    let total = found.files.len() + found.unreadable.len();
    if total == 0 {
        let why = format!("no .{DATA_EXTENSION} files in {}", root.display());
        return Err(Error::new(ErrorKind::NotFound, why));
    }
    // `root` is named from the project's folder, as a command line names a
    // file, and so is each file under it.
    let label = |path: &Path| path.display().to_string();
    for (dir, e) in &found.unreadable {
        eprintln!("failed: {}\nerror:   {e}", label(dir));
    }
    // Each file holding a problem, once, by its canonical path.
    let mut failed: HashSet<PathBuf> = HashSet::new();
    for file in top_files(&found.files, root) {
        let label = label(&file);
        match check_located(&file, Some(root), &label) {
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
        write(dir.path(), "app.jsonl", VALID);
        write(dir.path(), "kits/physics.jsonl", VALID);
        check_tree(dir.path()).unwrap();
    }

    #[test]
    fn check_tree_counts_the_files_that_fail() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "app.jsonl", VALID);
        write(dir.path(), "kits/bad.jsonl", INVALID);
        write(dir.path(), "kits/worse.jsonl", INVALID);
        let err = check_tree(dir.path()).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidData);
        assert!(err.to_string().contains("2 of 3"), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn check_tree_fails_on_an_unreadable_directory_but_checks_the_rest() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "app.jsonl", VALID);
        write(dir.path(), "locked/kit.jsonl", VALID);
        let locked = dir.path().join("locked");
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).unwrap();
        let result = check_tree(dir.path());
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755)).unwrap();
        let err = result.unwrap_err();
        assert!(err.to_string().contains("1 of 2"), "{err}");
    }

    #[test]
    fn check_tree_resolves_includes_against_the_root() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "kits/physics.jsonl", VALID);
        write(
            dir.path(),
            "apps/arena.jsonl",
            "[\"Include\",{\"path\":\"kits/physics.jsonl\"}]\n",
        );
        check_tree(dir.path()).unwrap();
    }

    #[test]
    fn check_tree_checks_an_included_file_within_its_includer() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "app.jsonl",
            "[\"Material\",{\"$id\":\"warm\"}]\n[\"ProceduralMesh\",{\"$id\":\"cube\",\"generator\":\"box\"}]\n[\"Include\",{\"path\":\"parts/lamps.jsonl\"}]\n",
        );
        write(
            dir.path(),
            "parts/lamps.jsonl",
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
            "[\"Include\",{\"path\":\"kits/bad.jsonl\"}]\n",
        );
        write(
            dir.path(),
            "other.jsonl",
            "[\"Include\",{\"path\":\"kits/bad.jsonl\"}]\n",
        );
        write(
            dir.path(),
            "kits/bad.jsonl",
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
        let err = check_tree(&dir.path().join("assets")).unwrap_err();
        assert!(err.to_string().contains("folder here"), "{err}");
    }
}
