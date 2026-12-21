//! What an agent may write in a project: its `.jsonl` asset files and the
//! Markdown story sources its applications name. The project is the user's, so
//! every other file is left alone, and the folders the tools write screenshots
//! and exports to most of all, and hidden entries.
//!
//! Symlinks: the journal does not follow them, and Claude Code 2.1.347 under
//! `--restricted` resolves a path before it confines it, so it refused, in a
//! probe, a write through a file or folder link that leads out of the project.

use std::collections::BTreeSet;
use std::path::Path;

use concinnity_engine::launch::DEFAULT_SCREENSHOTS_DIR;

use super::canonical;
use crate::authoring::slashed;
use crate::cli::DEFAULT_EXPORT_DIR;
use crate::command::apps_under;
use crate::hot_reload::world_files;

/// The folders the tools write into a project, by their names at its top,
/// which no agent writes. What a build or a run writes is kept out of the
/// project, so a folder called `data` or `saves` is the person's.
pub(super) const PROTECTED: [&str; 2] = [DEFAULT_SCREENSHOTS_DIR, DEFAULT_EXPORT_DIR];

// The extension of an asset file.
const ASSETS: &str = ".jsonl";

// The extension of a story source an agent may write.
const STORY: &str = "md";

// Whether this system's file names ignore case, so `Cache/` is `cache/`.
pub(super) const FOLDS_CASE: bool = cfg!(any(target_os = "macos", windows));

/// The files an agent may write in one project, by their `/`-separated paths
/// in it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Scope {
    stories: BTreeSet<String>,
}

impl Scope {
    /// The scope of the project at `root`: asset files, and the story sources
    /// its applications name as it stands now.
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
        self.stories.contains(path) || (path.ends_with(ASSETS) && writable(path))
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

// Whether `path` is outside the folders the tools write to and outside hidden
// entries.
fn writable(path: &str) -> bool {
    let top = path.split('/').next().unwrap_or_default();
    let protected = PROTECTED.iter().any(|name| {
        if FOLDS_CASE {
            name.eq_ignore_ascii_case(top)
        } else {
            *name == top
        }
    });
    !protected && !path.split('/').any(|part| part.starts_with('.'))
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;

    #[test]
    fn asset_files_are_allowed_anywhere_but_where_the_tools_write() {
        let scope = Scope::default();
        // No build or run writes into the project, so `data` is a folder as any.
        for path in ["app.jsonl", "scenes/hall.jsonl", "data/levels.jsonl"] {
            assert!(scope.allows(path), "{path}");
        }
        for path in [
            "notes.txt",
            "screenshots/app.jsonl",
            "dist/1/x.jsonl",
            "cook-lock.json",
            ".claude/app.jsonl",
            "scenes/.backup/hall.jsonl",
            "story/intro.md",
        ] {
            assert!(!scope.allows(path), "{path}");
        }
        assert_eq!(scope.allows("Dist/x.jsonl"), !FOLDS_CASE);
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
                r#"["StoryImport",{"source":"dist/packed.md"}]"#,
                "\n"
            ),
        );
        tree.write("story/tale.txt", "Once\n");
        tree.write("dist/packed.md", "# Packed\n");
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
