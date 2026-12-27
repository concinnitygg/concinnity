//! What of a project its agents may see and write. The project's folder may be
//! a whole repository, so an agent sees its assets folder and its applications'
//! own files alone. It may write the `.jsonl` asset files and `.hlsl` shaders
//! there, the Markdown story sources the applications name, and those
//! applications' files. The project is the user's, so every other file is left
//! alone, and so are hidden entries.
//!
//! Symlinks: a path is resolved before it is judged, so one that a link leads
//! out of these is refused.

use concinnity_host::store::source::{Root, Seen};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use crate::authoring::named;
use crate::command::{app_files, apps_under};
use crate::hot_reload::world_files;
use crate::project::Layout;

use super::provider::{in_project, project_path};

// What the name of a file an agent may write anywhere in the assets folder ends
// with: an asset file or a shader.
const OPEN: [&str; 2] = [".jsonl", ".hlsl"];

// The extension of a story source an agent may write.
const STORY: &str = "md";

// Whether this system's file names ignore case, so `Cache/` is `cache/`.
pub(super) const FOLDS_CASE: bool = cfg!(any(target_os = "macos", windows));

/// Whether `a` and `b` are one path to the system.
pub(super) fn same(a: &str, b: &str) -> bool {
    if FOLDS_CASE {
        a.eq_ignore_ascii_case(b)
    } else {
        a == b
    }
}

/// The files the agents of one project may see and write, by their
/// `/`-separated paths in it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Scope {
    layout: Layout,
    // What an agent sees: the applications' files, directly in the project's
    // folder, and the assets folder but for hidden entries.
    seen: Seen,
    stories: BTreeSet<String>,
}

impl Scope {
    /// The scope of the project at `layout` as it stands now.
    pub(super) fn of(layout: Layout) -> Self {
        let scope = Self::seen(layout);
        let (root, held) = (scope.layout.root(), scope.root());
        let stories = apps_under(root)
            .iter()
            .flat_map(|app| world_files(&app.path, Some(&held)).stories)
            .filter(|story| {
                story
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case(STORY))
            })
            .map(|story| named(root, &story))
            .filter(|story| scope.seen.has_asset(story))
            .collect();
        Self { stories, ..scope }
    }

    /// The scope of the project at `layout` for an agent that only reads.
    pub(super) fn seen(layout: Layout) -> Self {
        Self {
            seen: layout.seen(),
            layout,
            stories: BTreeSet::new(),
        }
    }

    /// This scope with `files` too, each directly in the project's folder: the
    /// file of an application a prompt is about or has begun, which is still one
    /// when its `AppConfig` line does not read just now.
    pub(super) fn with_apps(mut self, files: impl IntoIterator<Item = String>) -> Self {
        self.seen.files.extend(files);
        self
    }

    pub(super) fn add_app(&mut self, file: &str) {
        self.seen.files.insert(file.to_string());
    }

    /// Where the project's files are.
    pub(super) fn layout(&self) -> &Layout {
        &self.layout
    }

    /// What a build for an agent reads the project from: what it sees alone.
    pub(super) fn root(&self) -> Root {
        self.layout.held(self.seen.clone())
    }

    /// Whether an agent may see the file at `path` in the project.
    pub(super) fn sees(&self, path: &str) -> bool {
        self.seen.has(path)
    }

    /// The file an agent names `path`, in full or from the project's folder, as
    /// the project names it: where it really is, through any link on the way.
    ///
    /// # Errors
    ///
    /// When the agent may not see it.
    pub(super) fn find(&self, path: &str) -> Result<String, String> {
        self.place(path)
            .filter(|named| self.sees(named))
            .ok_or_else(|| self.unseen(path))
    }

    // `path`, in full or from the project's folder, as the project names it,
    // or none when it is outside the project.
    fn place(&self, path: &str) -> Option<String> {
        let root = self.layout.root();
        let named = project_path(&root.join(path).to_string_lossy(), root);
        in_project(Path::new(&named)).then_some(named)
    }

    /// Whether an agent may write the file at `path` in the project.
    pub(super) fn allows(&self, path: &str) -> bool {
        self.seen.files.contains(path)
            || self.stories.contains(path)
            || (OPEN.iter().any(|end| path.ends_with(end)) && self.seen.has_asset(path))
    }

    /// The file at `path`, which an agent names in full, as the project names it.
    ///
    /// # Errors
    ///
    /// Why the agent may not write it.
    pub(super) fn writable(&self, path: &str) -> Result<String, String> {
        // A relative name would be judged by where the server runs, not where
        // the write lands.
        if !Path::new(path).is_absolute() {
            return Err(format!("{path} is not a full path; name the file in full"));
        }
        let path = project_path(path, self.layout.root());
        if !in_project(Path::new(&path)) {
            return Err(format!("{path} is outside the project"));
        }
        if !self.allows(&path) {
            return Err(self.unwritable(&path));
        }
        Ok(path)
    }

    // Why an agent may not see `path`, which is outside what it may.
    fn unseen(&self, path: &str) -> String {
        format!(
            "{path} is not one of the project's own files; read only what is in {} and not \
             hidden{}",
            self.layout.assets(),
            self.apps_said(),
        )
    }

    /// Why an agent may not write `path`, which it does not allow.
    pub(super) fn unwritable(&self, path: &str) -> String {
        let assets = self.layout.assets();
        if self.layout.in_assets(path).is_none() {
            return format!(
                "{path} is not a file an agent may write: every file goes in {assets}, but for \
                 the applications' own{}, which the server makes",
                self.apps_said(),
            );
        }
        format!(
            "{path} is not a file an agent may write: only `.jsonl` files, `.hlsl` shaders and \
             the story files the application names"
        )
    }

    // The applications' files, as part of a sentence.
    fn apps_said(&self) -> String {
        if self.seen.files.is_empty() {
            return String::new();
        }
        let apps: Vec<&str> = self.seen.files.iter().map(String::as_str).collect();
        format!(" ({})", apps.join(", "))
    }

    /// The files directly in the project's folder that are its applications' now
    /// or are this scope's, each with its full path. A link is none.
    pub(super) fn top_files(&self) -> Vec<(String, PathBuf)> {
        let root = self.layout.root();
        let mut names = self.seen.files.clone();
        names.extend(app_files(root).iter().map(|path| named(root, path)));
        names
            .into_iter()
            .map(|name| (name.clone(), root.join(name)))
            .filter(|(_, path)| path.symlink_metadata().is_ok_and(|meta| meta.is_file()))
            .collect()
    }
}

#[cfg(test)]
pub(super) mod tests {
    use std::path::Path;

    use concinnity_testing::TempTree;

    use super::*;

    /// Where the files of the project in `folder` are.
    pub(in crate::api::agent) fn layout(folder: &Path) -> Layout {
        Layout::of(folder).unwrap()
    }

    /// The scope of the project in `folder` as it stands now.
    pub(in crate::api::agent) fn scope(folder: &Path) -> Scope {
        Scope::of(layout(folder))
    }

    const APP: &str = "[\"AppConfig\",{\"name\":\"arena\"}]\n";

    #[test]
    fn an_agent_writes_asset_files_and_shaders_in_assets_and_the_applications_file() {
        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        tree.write("data.jsonl", "[\"PointLight\",{}]\n");
        let scope = scope(tree.path());
        // The tools write nothing in the assets folder, so `dist` is a folder
        // as any.
        for path in [
            "app.jsonl",
            "assets/scenes/hall.jsonl",
            "assets/dist/levels.jsonl",
            "assets/areas/market/neon.hlsl",
        ] {
            assert!(scope.allows(path) && scope.sees(path), "{path}");
        }
        for path in [
            "assets/notes.txt",
            "assets/areas/market/neon.obj",
            "assets/story/intro.md",
        ] {
            assert!(!scope.allows(path) && scope.sees(path), "{path}");
        }
        for path in [
            "data.jsonl",
            "new.jsonl",
            "src/main.rs",
            "src/levels.jsonl",
            ".env",
            ".claude/app.jsonl",
            "assets",
            "assets.jsonl",
            "assets/.claude/neon.hlsl",
            "assets/scenes/.backup/hall.jsonl",
        ] {
            assert!(!scope.allows(path) && !scope.sees(path), "{path}");
        }
        assert!(scope.unwritable("new.jsonl").contains("goes in assets"));
        assert!(scope.unwritable("assets/a.txt").contains("only `.jsonl`"));
        // The file of the application a prompt is about stays its agents' when
        // its `AppConfig` line is gone.
        tree.write("app.jsonl", "");
        assert!(!self::scope(tree.path()).sees("app.jsonl"));
        let scope = self::scope(tree.path()).with_apps(["app.jsonl".to_string()]);
        assert!(scope.sees("app.jsonl"));
        assert_eq!(scope.top_files().len(), 1);
    }

    #[test]
    fn an_agent_looks_only_in_assets_and_the_applications_file() {
        let tree = TempTree::new();
        tree.write("work/app.jsonl", APP);
        tree.write("work/src/main.rs", "");
        tree.write("work/assets/a.txt", "");
        tree.write("other.txt", "");
        let root = tree.path().canonicalize().unwrap().join("work");
        let scope = scope(&root);
        let full = |path: &str| root.join(path).to_string_lossy().into_owned();
        let at = |path: &str| scope.find(path).ok();
        for path in ["assets/a.txt", "app.jsonl", "assets/new.jsonl"] {
            assert_eq!(at(path).as_deref(), Some(path));
            assert_eq!(at(&full(path)).as_deref(), Some(path));
        }
        for path in [
            "src/main.rs",
            "assets/../src/main.rs",
            "../other.txt",
            "src",
            ".",
        ] {
            assert_eq!(at(path), None, "{path}");
            assert_eq!(at(&full(path)), None, "{path}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn no_link_shows_an_agent_what_is_outside_assets() {
        use std::os::unix::fs::symlink;

        let tree = TempTree::new();
        tree.write("app.jsonl", APP);
        tree.write("src/main.rs", "");
        tree.write("assets/a.txt", "");
        symlink("../src", tree.join("assets/src")).unwrap();
        symlink("a.txt", tree.join("assets/b.txt")).unwrap();
        let scope = scope(tree.path());
        assert!(scope.find("assets/src/main.rs").is_err());
        assert_eq!(scope.find("assets/b.txt").as_deref(), Ok("assets/a.txt"));
    }

    #[test]
    fn the_story_sources_an_application_names_are_allowed() {
        let tree = TempTree::new();
        let mut app = "[\"AppConfig\",{\"name\":\"arena\"}]\n".to_string();
        for source in [
            "assets/story/intro.md",
            "assets/story/tale.txt",
            "assets/.kept/packed.md",
            "README.md",
        ] {
            app += "[\"StoryImport\",{\"source\":\"";
            app += source;
            app += "\"}]\n";
            tree.write(source, "Once\n");
        }
        tree.write("app.jsonl", &app);
        tree.write("assets/story/other.md", "# Other\n");
        let scope = scope(tree.path());
        assert!(scope.allows("assets/story/intro.md"));
        assert!(scope.allows("app.jsonl"));
        for path in [
            "assets/story/tale.txt",
            "assets/.kept/packed.md",
            "assets/story/other.md",
            "README.md",
        ] {
            assert!(!scope.allows(path), "{path}");
        }
    }
}
