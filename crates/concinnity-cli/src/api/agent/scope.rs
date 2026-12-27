//! What of a project its agents may see and write: every file in its folder,
//! hidden ones too, as a coding agent's. What is in a `.git` folder may be read
//! but never written, nor what the tools keep for themselves: the archive, the
//! trash and the pictures in the project's `.concinnity` folder, and cn's own
//! folder where it is in the project. Nothing outside the folder is reached.
//!
//! Symlinks: a path is resolved before it is judged, so one that a link leads
//! out of the folder, or into a `.git` folder, is judged where it leads.

use std::path::Path;

use concinnity_host::store::source::{
    LIBRARY_MARKER, TOOL_ARCHIVE_DIR, TOOL_THUMBNAILS_DIR, TOOL_TRASHING_DIR,
};

use crate::per_user;
use crate::project::Layout;

use super::provider::{in_project, project_path};

// Whether this system's file names ignore case, so `Cache/` is `cache/`.
pub(super) const FOLDS_CASE: bool = cfg!(any(target_os = "macos", windows));

// The folder git keeps a repository's history in, which no agent writes.
const GIT: &str = ".git";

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
    // cn's own folder, as the project names it, where it is in the project.
    own: Option<String>,
}

impl Scope {
    /// The scope of the project at `layout`.
    pub(super) fn of(layout: Layout) -> Self {
        let own = per_user::dir().and_then(|own| within(&layout, &own));
        Self { layout, own }
    }

    /// Where the project's files are.
    pub(super) fn layout(&self) -> &Layout {
        &self.layout
    }

    /// The file an agent names `path`, in full or from the project's folder, as
    /// the project names it: where it really is, through any link on the way.
    ///
    /// # Errors
    ///
    /// When it is outside the project, or is the project's folder itself.
    pub(super) fn find(&self, path: &str) -> Result<String, String> {
        let root = self.layout.root();
        let named = project_path(&root.join(path).to_string_lossy(), root);
        if named.is_empty() {
            return Err(format!("{path} is the project's folder, not a file in it"));
        }
        if !in_project(Path::new(&named)) {
            return Err(format!(
                "{path} is outside the project; only the files in {} can be reached",
                root.display()
            ));
        }
        Ok(named)
    }

    /// The file at `path`, which an agent names in full, as the project names it.
    ///
    /// # Errors
    ///
    /// Why the agent may not write it: it is outside the project or in a `.git`
    /// folder.
    pub(super) fn writable(&self, path: &str) -> Result<String, String> {
        // A relative name would be judged by where the server runs, not where
        // the write lands.
        if !Path::new(path).is_absolute() {
            return Err(format!("{path} is not a full path; name the file in full"));
        }
        let path = self.find(path)?;
        if in_git(&path) {
            return Err(format!(
                "{path} is in a `{GIT}` folder, which holds the repository's history: no agent \
                 writes there"
            ));
        }
        let own = self.own.as_deref().is_some_and(|own| under(&path, own));
        let tools = TOOLS_OWN
            .iter()
            .any(|folder| under(&path, &format!("{LIBRARY_MARKER}/{folder}")));
        if own || tools {
            return Err(format!(
                "{path} is where cn keeps files of its own, which no agent writes"
            ));
        }
        Ok(path)
    }

    /// The folders of the project no agent writes, as the project names them:
    /// its history and what cn keeps for itself, which a command's sandbox
    /// keeps from it too.
    pub(super) fn kept(&self) -> Vec<String> {
        let tools = TOOLS_OWN
            .iter()
            .map(|folder| format!("{LIBRARY_MARKER}/{folder}"));
        std::iter::once(GIT.to_string())
            .chain(tools)
            .chain(self.own.clone())
            .collect()
    }
}

// The folders in the project's tools' folder that cn alone writes.
const TOOLS_OWN: [&str; 3] = [TOOL_ARCHIVE_DIR, TOOL_TRASHING_DIR, TOOL_THUMBNAILS_DIR];

// Whether `path` is `folder` or in it, both as the project names them.
fn under(path: &str, folder: &str) -> bool {
    path.get(..folder.len())
        .is_some_and(|top| same(top, folder))
        && matches!(path.as_bytes().get(folder.len()), None | Some(b'/'))
}

// The folder `own` as the project at `layout` names it, when it is in the
// project.
fn within(layout: &Layout, own: &Path) -> Option<String> {
    let root = layout.root().canonicalize().ok()?;
    let own = own.canonicalize().ok()?;
    let inside = own.strip_prefix(&root).ok()?;
    let parts: Vec<_> = inside.iter().map(|part| part.to_string_lossy()).collect();
    (!parts.is_empty()).then(|| parts.join("/"))
}

// Whether the project's file at `path` is in a `.git` folder, or is one.
fn in_git(path: &str) -> bool {
    path.split('/').any(|part| same(part, GIT))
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

    /// The scope of the project in `folder`.
    pub(in crate::api::agent) fn scope(folder: &Path) -> Scope {
        Scope::of(layout(folder))
    }

    #[test]
    fn an_agent_writes_any_file_of_the_project_but_its_history() {
        let tree = TempTree::new();
        tree.write(".git/config", "");
        let root = tree.path().canonicalize().unwrap();
        let scope = scope(&root);
        let full = |path: &str| root.join(path).to_string_lossy().into_owned();
        for path in [
            "app.jsonl",
            "src/main.rs",
            ".env",
            ".github/workflows/ci.yml",
            "assets/.kept/a.jsonl",
            "new/folder/file.txt",
            "a.git/x",
            ".gitignore",
        ] {
            assert_eq!(scope.writable(&full(path)).as_deref(), Ok(path), "{path}");
        }
        for path in [".git/config", ".git", "sub/.git/HEAD", ".GIT/config"] {
            let folds = FOLDS_CASE || !path.starts_with(".GIT");
            let refused = scope.writable(&full(path));
            assert_eq!(refused.is_err(), folds, "{path}: {refused:?}");
        }
        assert!(
            scope
                .writable("app.jsonl")
                .unwrap_err()
                .contains("full path")
        );
        // Reading its history is no change to it.
        assert_eq!(scope.find(".git/config").as_deref(), Ok(".git/config"));
    }

    #[test]
    fn an_agent_reaches_nothing_outside_the_project() {
        let tree = TempTree::new();
        tree.write("work/app.jsonl", "");
        tree.write("work/src/main.rs", "");
        tree.write("other.txt", "");
        let root = tree.path().canonicalize().unwrap().join("work");
        let scope = scope(&root);
        let full = |path: &str| root.join(path).to_string_lossy().into_owned();
        for path in [
            "src/main.rs",
            "app.jsonl",
            "assets/new.jsonl",
            "src/../app.jsonl",
        ] {
            assert!(scope.find(path).is_ok(), "{path}");
            assert!(scope.find(&full(path)).is_ok(), "{path}");
        }
        for path in ["../other.txt", "src/../../other.txt", ".", ""] {
            assert!(scope.find(path).is_err(), "{path}");
            assert!(scope.writable(&full(path)).is_err(), "{path}");
        }
        let outside = tree.path().join("other.txt");
        assert!(scope.writable(&outside.to_string_lossy()).is_err());
    }

    #[test]
    fn no_agent_writes_what_cn_keeps_for_itself() {
        let tree = TempTree::new();
        tree.write("work/app.jsonl", "");
        tree.write("work/.concinnity/settings.json", "{}");
        tree.write("work/tools/.concinnity/server.json", "{}");
        let root = tree.path().canonicalize().unwrap().join("work");
        let mut scope = scope(&root);
        scope.own = within(scope.layout(), &root.join("tools/.concinnity"));
        let full = |path: &str| root.join(path).to_string_lossy().into_owned();
        for path in [
            ".concinnity/settings.json",
            ".concinnity/archives/x",
            "tools/x",
        ] {
            assert_eq!(scope.writable(&full(path)).as_deref(), Ok(path), "{path}");
        }
        for path in [
            ".concinnity/archive/garden/app.jsonl",
            ".concinnity/trashing/x",
            ".concinnity/thumbnails",
            "tools/.concinnity/server.json",
        ] {
            let refused = scope.writable(&full(path)).unwrap_err();
            assert!(refused.contains("cn keeps files"), "{path}: {refused}");
        }
        // A command's sandbox keeps the same folders.
        assert_eq!(
            scope.kept(),
            [
                ".git",
                ".concinnity/archive",
                ".concinnity/trashing",
                ".concinnity/thumbnails",
                "tools/.concinnity"
            ]
        );
    }

    #[cfg(unix)]
    #[test]
    fn no_link_leads_an_agent_out_or_into_the_history() {
        use std::os::unix::fs::symlink;

        let tree = TempTree::new();
        tree.write("project/src/main.rs", "");
        tree.write("project/.git/HEAD", "");
        tree.write("outside/secret.txt", "");
        let root = tree.path().canonicalize().unwrap().join("project");
        symlink("../outside", root.join("out")).unwrap();
        symlink(".git", root.join("history")).unwrap();
        symlink("src", root.join("code")).unwrap();
        let scope = scope(&root);
        let full = |path: &str| root.join(path).to_string_lossy().into_owned();
        assert!(scope.find("out/secret.txt").is_err());
        assert!(scope.writable(&full("out/new.txt")).is_err());
        assert!(scope.writable(&full("history/HEAD")).is_err());
        assert_eq!(scope.find("code/main.rs").as_deref(), Ok("src/main.rs"));
        assert_eq!(
            scope.writable(&full("code/new.rs")).as_deref(),
            Ok("src/new.rs")
        );
    }
}
