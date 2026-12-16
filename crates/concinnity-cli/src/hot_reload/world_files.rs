//! The directories a world file's sources live in: its own, each included
//! file's, and each story source's.

use concinnity_cook::authoring::world::parse_entry;
use concinnity_cook::build_only::include::{SourcedEntry, with_includes};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

// Every directory a save under `world` can land in, resolved against the
// build's `root`. A malformed line is skipped, and an include chain that does
// not resolve leaves the top file's own entries.
pub(super) fn world_dirs(world: &Path, root: Option<&Path>) -> BTreeSet<PathBuf> {
    let mut dirs = BTreeSet::from([parent_dir(world)]);
    let Ok(content) = std::fs::read_to_string(world) else {
        return dirs;
    };
    let lines: Vec<serde_json::Value> = content
        .lines()
        .filter_map(|line| parse_entry(line.trim()).ok())
        .collect();
    let entries = with_includes(lines.clone(), Some(world), root).unwrap_or_else(|_| {
        lines
            .into_iter()
            .map(|entry| SourcedEntry {
                entry,
                file: None,
                root: root.map(Path::to_path_buf),
            })
            .collect()
    });
    for sourced in entries {
        if let Some(file) = &sourced.file {
            dirs.insert(parent_dir(file));
        }
        if let Some(source) = story_source(&sourced.entry) {
            let path = concinnity_host::store::source::resolve(source, sourced.root.as_deref());
            dirs.insert(parent_dir(&path));
        }
    }
    dirs
}

fn story_source(entry: &serde_json::Value) -> Option<&str> {
    if entry.get("type")?.as_str()? != "StoryImport" {
        return None;
    }
    entry.get("args")?.get("source")?.as_str()
}

// A file named with no folder is in the working directory.
fn parent_dir(path: &Path) -> PathBuf {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_testing::TempTree;

    fn write(tree: &TempTree, file: &str, lines: &[&str]) -> PathBuf {
        let path = tree.path().join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, lines.join("\n")).unwrap();
        path
    }

    fn dirs(world: &Path, root: &Path) -> Vec<PathBuf> {
        world_dirs(world, Some(root)).into_iter().collect()
    }

    #[test]
    fn every_included_file_adds_its_directory() {
        let tree = TempTree::new();
        write(
            &tree,
            "tasks/a/a.jsonl",
            &[r#"["Include",{"path":"deep/b.jsonl"}]"#],
        );
        write(&tree, "deep/b.jsonl", &[r#"["PointLight",{}]"#]);
        let world = write(
            &tree,
            "app.jsonl",
            &[r#"["Include",{"path":"tasks/a/a.jsonl"}]"#],
        );
        assert_eq!(
            dirs(&world, tree.path()),
            [
                tree.path().to_path_buf(),
                tree.path().join("deep"),
                tree.path().join("tasks/a"),
            ]
        );
    }

    #[test]
    fn story_sources_add_their_directories() {
        let tree = TempTree::new();
        let world = write(
            &tree,
            "app.jsonl",
            &[
                r#"["StoryImport",{"$id":"s1","source":"stories/tale.md"}]"#,
                r#"["StoryImport",{"$id":"s2","source":"bare.md"}]"#,
                r#"["StoryImport",{"$id":"s3"}]"#,
                "not json at all",
            ],
        );
        assert_eq!(
            dirs(&world, tree.path()),
            [tree.path().to_path_buf(), tree.path().join("stories")]
        );
    }

    #[test]
    fn a_missing_include_keeps_the_top_files_own_directories() {
        let tree = TempTree::new();
        let world = write(
            &tree,
            "app.jsonl",
            &[
                r#"["Include",{"path":"gone/x.jsonl"}]"#,
                r#"["StoryImport",{"source":"stories/tale.md"}]"#,
            ],
        );
        assert_eq!(
            dirs(&world, tree.path()),
            [tree.path().to_path_buf(), tree.path().join("stories")]
        );
    }

    #[test]
    fn a_missing_world_has_only_its_own_directory() {
        let tree = TempTree::new();
        assert_eq!(
            dirs(&tree.path().join("gone.jsonl"), tree.path()),
            [tree.path().to_path_buf()]
        );
        assert_eq!(parent_dir(Path::new("bare.jsonl")), Path::new("."));
    }
}
