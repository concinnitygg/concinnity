//! What an agent may write in a project: its `.jsonl` asset files, its `.hlsl`
//! shaders and the Markdown story sources its applications name. The project is the user's, so
//! every other file is left alone, and so are hidden entries.
//!
//! Symlinks: the journal does not follow them, and Claude Code 2.1.347 under
//! `--restricted` resolves a path before it confines it, so it refused, in a
//! probe, a write through a file or folder link that leads out of the project.

use std::collections::BTreeSet;
use std::path::Path;

use super::canonical;
use crate::authoring::slashed;
use crate::command::apps_under;
use crate::hot_reload::world_files;

// What the name of a file an agent may write anywhere in the project ends
// with: an asset file or a shader.
const OPEN: [&str; 2] = [".jsonl", ".hlsl"];

// The extension of a story source an agent may write.
const STORY: &str = "md";

// Whether this system's file names ignore case, so `Cache/` is `cache/`.
pub(super) const FOLDS_CASE: bool = cfg!(any(target_os = "macos", windows));

/// The files an agent may write in one project, by their `/`-separated paths
/// in its assets folder.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Scope {
    stories: BTreeSet<String>,
}

impl Scope {
    /// The scope of the project whose assets folder is `root`: asset files,
    /// shaders, and the story sources its applications name as it stands now.
    pub(super) fn of(root: &Path) -> Self {
        let root = canonical(root);
        let stories = apps_under(&root)
            .iter()
            .flat_map(|app| world_files(&app.path, Some(&root)).stories)
            .filter(|story| {
                story
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case(STORY))
            })
            .filter_map(|story| Some(slashed(story.strip_prefix(&root).ok()?)))
            .filter(|story| writable(story))
            .collect();
        Self { stories }
    }

    #[cfg(test)]
    pub(super) fn with_stories(stories: BTreeSet<String>) -> Self {
        Self { stories }
    }

    /// Whether an agent may write the file at `path` in the project.
    pub(super) fn allows(&self, path: &str) -> bool {
        self.stories.contains(path)
            || (OPEN.iter().any(|end| path.ends_with(end)) && writable(path))
    }

    /// The paths in `paths` it does not allow.
    pub(super) fn outside<'a>(&self, paths: impl IntoIterator<Item = &'a str>) -> Vec<String> {
        paths
            .into_iter()
            .filter(|path| !self.allows(path))
            .map(str::to_string)
            .collect()
    }
}

// Whether `path` is outside hidden entries. Nothing the tools write is in the
// assets folder, so every other folder there is the person's.
fn writable(path: &str) -> bool {
    !path.split('/').any(|part| part.starts_with('.'))
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;

    #[test]
    fn asset_files_and_shaders_are_allowed_anywhere_but_in_hidden_folders() {
        let scope = Scope::default();
        // The tools write nothing in the assets folder, so `dist` is a folder
        // as any.
        for path in [
            "app.jsonl",
            "scenes/hall.jsonl",
            "dist/levels.jsonl",
            "areas/market/neon.hlsl",
        ] {
            assert!(scope.allows(path), "{path}");
        }
        for path in [
            "notes.txt",
            "cook-lock.json",
            ".claude/app.jsonl",
            ".claude/neon.hlsl",
            "areas/market/neon.obj",
            "scenes/.backup/hall.jsonl",
            "story/intro.md",
        ] {
            assert!(!scope.allows(path), "{path}");
        }
    }

    #[test]
    fn the_story_sources_an_application_names_are_allowed() {
        let tree = TempTree::new();
        tree.write(
            "app.jsonl",
            concat!(
                r#"["AppConfig",{"name":"arena"}]"#,
                "\n",
                r#"["StoryImport",{"source":"story/intro.md"}]"#,
                "\n",
                r#"["StoryImport",{"source":"story/tale.txt"}]"#,
                "\n",
                r#"["StoryImport",{"source":".kept/packed.md"}]"#,
                "\n"
            ),
        );
        tree.write("story/tale.txt", "Once\n");
        tree.write(".kept/packed.md", "# Packed\n");
        tree.write("story/intro.md", "# Intro\n");
        tree.write("story/other.md", "# Other\n");
        let scope = Scope::of(tree.path());
        assert_eq!(
            scope,
            Scope::with_stories(["story/intro.md".to_string()].into())
        );
        assert!(scope.allows("story/intro.md"));
        assert_eq!(
            scope.outside(["story/intro.md", "story/other.md", "app.jsonl"]),
            ["story/other.md"]
        );
    }
}
