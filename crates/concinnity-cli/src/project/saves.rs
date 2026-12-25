//! Where a run in a project keeps its saves: a folder for each file it runs,
//! among the project's outputs, so every application has its own, which can
//! go when it does.

use std::path::{Component, Path, PathBuf};

use concinnity_host::store::paths::{SAVES_DIR, StateTree};

/// `tree` for a run of `file`: its saves are kept in a folder named as the
/// file is in the content root. A run of no file, or of one outside the
/// content root, keeps them in the saves directory itself.
pub(crate) fn tree_running(tree: &StateTree, file: Option<&Path>) -> StateTree {
    let within = file.and_then(|file| within(tree.content_root(), file));
    match within {
        Some(within) => tree.clone().with_saves_in(within),
        None => tree.clone(),
    }
}

/// The folder that holds the saves of the file a project names `file` in its
/// assets folder, among the outputs of the project in `folder`, when its runs
/// kept any. A link is none, and neither is anything in a saves directory that
/// is one: only folders of the tools' own are theirs to move.
pub(crate) fn kept(folder: &Path, file: &str) -> Option<PathBuf> {
    kept_in(&super::outputs::outputs_of(folder).join(SAVES_DIR), file)
}

fn kept_in(saves: &Path, file: &str) -> Option<PathBuf> {
    let own = |path: &Path| path.symlink_metadata().is_ok_and(|found| found.is_dir());
    let kept = saves.join(plain(Path::new(file))?);
    (own(saves) && own(&kept)).then_some(kept)
}

// `file` as it is named in `content`, when it is in there.
fn within(content: &Path, file: &Path) -> Option<PathBuf> {
    let named = |content: &Path, file: &Path| plain(file.strip_prefix(content).ok()?);
    named(content, file)
        .or_else(|| named(&content.canonicalize().ok()?, &file.canonicalize().ok()?))
}

// `path` when it only names folders and a file, one inside the other.
fn plain(path: &Path) -> Option<PathBuf> {
    let named = path
        .components()
        .all(|part| matches!(part, Component::Normal(_)));
    (named && !path.as_os_str().is_empty()).then(|| path.to_path_buf())
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;

    #[test]
    fn each_file_a_project_runs_keeps_its_own_saves() {
        let dir = TempTree::new();
        dir.write("arena/assets/app.jsonl", "");
        dir.write("arena/assets/areas/hall.jsonl", "");
        dir.write("arena/other.jsonl", "");
        let assets = dir.join("arena/assets");
        let tree = StateTree::at(&assets).with_writable(dir.join("out"));
        let saves = dir.join("out/saves");
        let running = |file: &Path| tree_running(&tree, Some(file)).saves_dir();

        assert_eq!(running(&assets.join("app.jsonl")), saves.join("app.jsonl"));
        assert_eq!(
            running(&assets.join("areas/hall.jsonl")),
            saves.join("areas/hall.jsonl")
        );
        // Named another way, it is the same file.
        assert_eq!(
            running(&assets.join("areas/../app.jsonl")),
            saves.join("app.jsonl")
        );
        // Outside the content root, and with no file at all.
        assert_eq!(running(&dir.join("arena/other.jsonl")), saves);
        assert_eq!(tree_running(&tree, None).saves_dir(), saves);
    }

    #[test]
    fn only_a_folder_of_saves_under_a_plain_name_is_kept() {
        let dir = TempTree::new();
        dir.write("saves/app.jsonl/auto", "mine");
        dir.write("saves/auto", "no file's");
        let saves = dir.join("saves");

        assert_eq!(kept_in(&saves, "app.jsonl"), Some(saves.join("app.jsonl")));
        for none in ["menu.jsonl", "auto", "", "..", "../saves", "a/../../b", "."] {
            assert_eq!(kept_in(&saves, none), None, "{none}");
        }
        assert_eq!(kept_in(&dir.join("none"), "app.jsonl"), None);
        assert!(plain(Path::new("/abs/app.jsonl")).is_none());
    }

    // Neither a linked folder of saves nor one in a linked saves directory is
    // the tools' own.
    #[cfg(unix)]
    #[test]
    fn nothing_is_kept_through_a_link() {
        use std::os::unix::fs::symlink;
        let dir = TempTree::new();
        dir.write("elsewhere/app.jsonl/auto", "the person's");
        symlink(dir.join("elsewhere"), dir.join("linked")).unwrap();
        std::fs::create_dir_all(dir.join("saves")).unwrap();
        symlink(dir.join("elsewhere/app.jsonl"), dir.join("saves/app.jsonl")).unwrap();

        assert_eq!(kept_in(&dir.join("linked"), "app.jsonl"), None);
        assert_eq!(kept_in(&dir.join("saves"), "app.jsonl"), None);
    }
}
