//! Directory targets of an add: each stands for the `.jsonl` files under it.

use concinnity_cook::authoring::registry::RegisteredType;
use std::io::{Error, ErrorKind};
use std::path::{Component, Path, PathBuf};

use crate::authoring::locate::{includes, top_files};
use crate::command::{data_files, project_outputs};

/// The targets of an add with no directory left among them.
#[derive(Default)]
pub(super) struct Expanded {
    pub(super) targets: Vec<String>,
    /// A line for each file left out because the world already includes it.
    pub(super) report: Vec<String>,
}

/// `targets` with each directory, read against `root`, replaced by the
/// `.jsonl` files under it, named as they would be on their own. Left out are
/// `world_path` itself, and each file that it or another file under the
/// directory already includes, however deep, resolved against `content_root`.
///
/// # Errors
///
/// When there is a directory and an `id` to give it, or one holds no file to
/// include or cannot be read throughout.
pub(super) fn expand_directories<T: AsRef<str>>(
    root: &Path,
    content_root: &Path,
    world_path: &Path,
    id: Option<&str>,
    targets: &[T],
) -> std::io::Result<Expanded> {
    let mut expanded = Expanded::default();
    for target in targets {
        let target = target.as_ref();
        // A bare type name is the type, whatever is on disk.
        if RegisteredType::parse(target).is_some() || !root.join(target).is_dir() {
            expanded.targets.push(target.to_string());
            continue;
        }
        if id.is_some() {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                format!("--id names a single asset, and '{target}' is a directory"),
            ));
        }
        let mut files = files_under(root, world_path, target)?;
        let included = includes(world_path, content_root);
        files.retain(|file| {
            let new = !file.canonicalize().is_ok_and(|f| included.contains(&f));
            if !new {
                let name = target_name(root, target, file);
                expanded.report.push(format!("Already includes {name}"));
            }
            new
        });
        for file in top_files(&files, content_root) {
            expanded.targets.push(target_name(root, target, &file));
        }
    }
    Ok(expanded)
}

// The `.jsonl` files under the directory `target`, in path order, without
// `world_path`.
fn files_under(root: &Path, world_path: &Path, target: &str) -> std::io::Result<Vec<PathBuf>> {
    let outputs = if root.as_os_str().is_empty() {
        project_outputs()
    } else {
        crate::project::tree_for(root).output_dirs().into()
    };
    let mut found = data_files(&root.join(target), &outputs);
    if let Some((unreadable, e)) = found.unreadable.first() {
        return Err(Error::new(
            e.kind(),
            format!("could not read {}: {e}", unreadable.display()),
        ));
    }
    found.files.retain(|file| !same_file(file, world_path));
    if found.files.is_empty() {
        return Err(Error::new(
            ErrorKind::NotFound,
            format!("no .jsonl files to include under '{target}'"),
        ));
    }
    Ok(found.files)
}

// The target that names `file`, found under the directory `target`. It has no
// `.` parts, so a file has one name however its directory is written.
fn target_name(root: &Path, target: &str, file: &Path) -> String {
    let dir: PathBuf = Path::new(target)
        .components()
        .filter(|part| *part != Component::CurDir)
        .collect();
    dir.join(file.strip_prefix(root.join(target)).unwrap_or(file))
        .to_string_lossy()
        .replace(std::path::is_separator, "/")
}

/// Whether `a` and `b` are one file on disk.
pub(super) fn same_file(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use crate::authoring::add_in;
    use concinnity_testing::TempTree;
    use std::io::ErrorKind;

    const APP: &str = "[\"AppConfig\",{\"name\":\"lamp\"}]\n";

    fn project() -> TempTree {
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        tree
    }

    fn add(tree: &TempTree, target: &str, id: Option<&str>) -> std::io::Result<Vec<String>> {
        let app = tree.join("app.jsonl");
        add_in(tree.path(), &app, id, &[target], None, None)
    }

    fn app(tree: &TempTree) -> String {
        std::fs::read_to_string(tree.join("app.jsonl")).unwrap()
    }

    // The paths the application includes, in order.
    fn included(tree: &TempTree) -> Vec<String> {
        app(tree)
            .lines()
            .filter_map(|line| line.strip_prefix(r#"["Include",{"path":""#))
            .map(|rest| rest.trim_end_matches(r#""}]"#).to_string())
            .collect()
    }

    #[test]
    fn a_directory_adds_each_file_under_it_once() {
        let tree = project();
        tree.write("props/b.jsonl", "");
        tree.write("props/a/deep.jsonl", "");
        tree.write("props/notes.txt", "not an asset file");
        add(&tree, "props/", None).unwrap();
        assert_eq!(included(&tree), ["props/a/deep.jsonl", "props/b.jsonl"]);

        tree.write("props/c.jsonl", "");
        let report = add(&tree, "./props", None).unwrap();
        assert_eq!(
            report,
            [
                "Already includes props/a/deep.jsonl",
                "Already includes props/b.jsonl",
                "Added Include"
            ]
        );
        assert_eq!(
            included(&tree),
            ["props/a/deep.jsonl", "props/b.jsonl", "props/c.jsonl"]
        );
    }

    #[test]
    fn the_project_directory_leaves_out_the_application() {
        let tree = project();
        tree.write("lights.jsonl", "");
        // No build writes into the project, so every folder in it is authored.
        tree.write("data/built.jsonl", "");
        add(&tree, ".", None).unwrap();
        assert_eq!(included(&tree), ["data/built.jsonl", "lights.jsonl"]);
    }

    // Loading a file twice would double its entries.
    #[test]
    fn a_file_included_already_is_not_included_again() {
        let include = |path: &str| format!("[\"Include\",{{\"path\":\"{path}\"}}]\n");
        let tree = project();
        tree.write("ui/a.jsonl", include("ui/b.jsonl"));
        tree.write("ui/b.jsonl", "[\"TextLabel\",{\"content\":\"Hi\"}]\n");
        add(&tree, "ui", None).unwrap();
        assert_eq!(included(&tree), ["ui/a.jsonl"], "a brings b");

        // The application reaches every file but one, each spelled its own way.
        tree.write("kit.jsonl", include("./ui/a.jsonl"));
        tree.write("app.jsonl", format!("{APP}{}", include("./kit.jsonl")));
        tree.write("ui/c.jsonl", "");
        assert_eq!(
            add(&tree, ".", None).unwrap(),
            [
                "Already includes kit.jsonl",
                "Already includes ui/a.jsonl",
                "Already includes ui/b.jsonl",
                "Added Include"
            ]
        );
        assert_eq!(included(&tree), ["./kit.jsonl", "ui/c.jsonl"]);
    }

    #[test]
    fn a_directory_outside_the_project_is_refused() {
        let tree = project();
        tree.write("props/a.jsonl", "");
        let outside = TempTree::new();
        outside.write("kit/b.jsonl", "");
        let before = std::fs::read_to_string(tree.join("app.jsonl")).unwrap();
        // Named from its own root, or reached by climbing out.
        for dir in [
            tree.join("props").to_str().unwrap().to_string(),
            outside.join("kit").to_str().unwrap().to_string(),
            "props/../..".to_string(),
        ] {
            let e = add(&tree, &dir, None).unwrap_err().to_string();
            assert!(
                e.contains("outside the project") || e.contains("absolute path"),
                "{e}"
            );
        }
        assert_eq!(
            std::fs::read_to_string(tree.join("app.jsonl")).unwrap(),
            before
        );
    }

    #[test]
    fn a_directory_that_cannot_be_added_changes_nothing() {
        let tree = project();
        std::fs::create_dir(tree.join("empty")).unwrap();
        tree.write("props/a.jsonl", "");
        tree.write("apps/a.jsonl", "");
        tree.write("apps/other.jsonl", APP);

        let e = add(&tree, "empty", None).unwrap_err();
        assert!(e.to_string().contains("no .jsonl files"), "{e}");
        let e = add(&tree, "props", Some("lamp")).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::InvalidInput, "{e}");
        let e = add(&tree, "apps", None).unwrap_err();
        assert!(
            e.to_string().contains("apps/other.jsonl declares"),
            "names the application: {e}"
        );
        assert_eq!(app(&tree), APP);
    }

    #[cfg(unix)]
    #[test]
    fn a_directory_that_cannot_be_read_throughout_adds_nothing() {
        use std::os::unix::fs::PermissionsExt;
        let tree = project();
        tree.write("props/a.jsonl", "");
        tree.write("props/locked/b.jsonl", "");
        let locked = tree.join("props/locked");
        let mode = |mode| {
            std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(mode)).unwrap();
        };
        mode(0o000);
        // Root reads it all the same, so there is nothing to refuse.
        let readable = std::fs::read_dir(&locked).is_ok();
        let added = add(&tree, "props", None);
        mode(0o755);
        if !readable {
            let e = added.unwrap_err();
            assert!(e.to_string().contains("props/locked"), "{e}");
            assert_eq!(app(&tree), APP);
        }
    }
}
