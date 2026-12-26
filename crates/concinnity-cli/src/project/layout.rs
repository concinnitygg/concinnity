//! Where a project's own files are in its folder, which may be a whole
//! repository: its applications' files directly in it, and all they are made of
//! in its assets folder.

use std::io;
use std::path::{Path, PathBuf};

use concinnity_host::store::links::stay_in;
use concinnity_host::store::source::{Root, Seen};

use super::assets_name;
use crate::authoring::named;
use crate::command::{DataFiles, app_files, project_files};

/// A project's folder and the assets folder in it, both where they really are.
/// Every file of the project is named from the project's folder, as an
/// `Include` names it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    root: PathBuf,
    assets: String,
}

impl Layout {
    /// The project in `folder`, whose assets folder need not be there yet.
    ///
    /// # Errors
    ///
    /// When the project's settings cannot be used, or a link leads its assets
    /// folder out of it.
    pub(crate) fn of(folder: &Path) -> io::Result<Self> {
        let name = assets_name(folder)?;
        let root = folder.canonicalize()?;
        stay_in(&root, Path::new(&name))?;
        let assets = match root.join(&name).canonicalize() {
            Ok(real) if real == root => {
                return Err(io::Error::other(format!(
                    "{name} is a link to the project's own folder; its assets need a folder in \
                     there"
                )));
            }
            Ok(real) => named(&root, &real),
            Err(e) if e.kind() == io::ErrorKind::NotFound => name,
            Err(e) => return Err(e),
        };
        Ok(Self { root, assets })
    }

    /// The project's folder.
    pub(crate) fn root(&self) -> &Path {
        &self.root
    }

    /// The assets folder, as the project names it.
    pub(crate) fn assets(&self) -> &str {
        &self.assets
    }

    /// The assets folder in full.
    pub(crate) fn assets_dir(&self) -> PathBuf {
        self.root.join(&self.assets)
    }

    /// The path in the assets folder of the project's file at `path`, when it is
    /// in there.
    pub(crate) fn in_assets<'a>(&self, path: &'a str) -> Option<&'a str> {
        path.strip_prefix(self.assets.as_str())?.strip_prefix('/')
    }

    /// What an agent sees of the project: its applications' own files as they
    /// are now, and the files in its assets folder that are not hidden.
    pub(crate) fn seen(&self) -> Seen {
        Seen {
            assets: self.assets.clone(),
            files: app_files(&self.root)
                .iter()
                .map(|path| named(&self.root, path))
                .collect(),
        }
    }

    /// What a build for an agent reads the project from: `seen` of it alone.
    pub(crate) fn held(&self, seen: Seen) -> Root {
        Root::at(&self.root)
            .with_presets(self.assets_dir())
            .only(seen)
    }

    /// The project's `.jsonl` files that an agent sees, by [`project_files`]:
    /// one that a link leads to from the assets folder is left out unless it is
    /// among what an agent sees where it really is.
    pub(crate) fn files(&self) -> DataFiles {
        let mut found = project_files(&self.root, &self.assets_dir());
        let held = self.held(self.seen());
        found.files.retain(|file| held.check(file).is_ok());
        found
    }
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;

    // What the outline and the check are made from is what an agent sees: a
    // link in the assets folder brings in no file from elsewhere.
    #[cfg(unix)]
    #[test]
    fn a_link_in_the_assets_folder_brings_in_no_file_from_elsewhere() {
        let tree = TempTree::new();
        tree.write("project/app.jsonl", "[\"AppConfig\",{\"name\":\"a\"}]\n");
        tree.write("project/assets/areas/a.jsonl", "");
        tree.write("project/src/b.jsonl", "");
        tree.write("outside/c.jsonl", "");
        let project = tree.path().join("project");
        for (link, to) in [("in", "areas"), ("up", "../src"), ("out", "../../outside")] {
            std::os::unix::fs::symlink(to, project.join("assets").join(link)).unwrap();
        }
        let at = Layout::of(&project).unwrap();
        let files: Vec<String> = at
            .files()
            .files
            .iter()
            .map(|f| named(at.root(), f))
            .collect();
        assert_eq!(files, ["app.jsonl", "assets/areas/a.jsonl"]);
    }

    #[test]
    fn a_projects_assets_are_in_the_folder_its_settings_name() {
        let tree = TempTree::new();
        let layout = Layout::of(tree.path()).unwrap();
        assert_eq!(layout.assets(), "assets");
        assert_eq!(
            layout.in_assets("assets/areas/a.jsonl"),
            Some("areas/a.jsonl")
        );
        for outside in [
            "arena.jsonl",
            "assets",
            "assets.jsonl",
            "src/assets/a.jsonl",
        ] {
            assert_eq!(layout.in_assets(outside), None, "{outside}");
        }
        tree.write(".concinnity/settings.json", r#"{"assets_dir":"content"}"#);
        assert_eq!(Layout::of(tree.path()).unwrap().assets(), "content");
    }

    #[cfg(unix)]
    #[test]
    fn a_linked_assets_folder_is_the_one_in_the_project_it_leads_to() {
        use std::os::unix::fs::symlink;

        let tree = TempTree::new();
        tree.write("work/content/a.jsonl", "");
        let work = tree.join("work");
        symlink("content", work.join("assets")).unwrap();
        assert_eq!(Layout::of(&work).unwrap().assets(), "content");
        std::fs::remove_file(work.join("assets")).unwrap();
        for outside in ["..", "."] {
            symlink(outside, work.join("assets")).unwrap();
            assert!(Layout::of(&work).is_err(), "{outside}");
            std::fs::remove_file(work.join("assets")).unwrap();
        }
    }
}
