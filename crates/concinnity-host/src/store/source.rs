//! Where a path a line names points on disk: one home for the rule, so every
//! reader of a .jsonl file resolves a path the same way.
//!
//! A relative path is relative to a root. A file and each file it includes
//! take theirs from the nearest directory at or above them, and within the
//! build's root, holding a [`LIBRARY_MARKER`], so a library of .jsonl files
//! names its own files the same whether it is run on its own or sits inside a
//! project. Once a file is read, every path in it is [`rebase`]d onto the one
//! [`Root`] the build was given, and everything after that [`resolve`]s against
//! that root, which refuses an [`is_anchored`] path, one that names itself
//! everywhere, and any other that leaves it, links followed.
//!
//! The root is the caller's: nothing here picks one, so two builds may resolve
//! against different trees in one process.

use std::collections::BTreeSet;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use super::links::{reach, refused};

/// The directory whose presence marks its parent as a library root. A
/// project keeps its own, for what the tools hold there, at its top, which is
/// the content root a build is given, so it marks no other.
pub const LIBRARY_MARKER: &str = ".concinnity";

/// The file in a project's [`LIBRARY_MARKER`] directory its settings for the
/// tools are kept in.
pub const TOOL_SETTINGS_FILE: &str = "settings.json";

/// The folder in a project's [`LIBRARY_MARKER`] directory the server's page
/// keeps the pictures on its application cards in.
pub const TOOL_THUMBNAILS_DIR: &str = "thumbnails";

/// The folder in a project's [`LIBRARY_MARKER`] directory the server's page
/// keeps the applications archived out of the project in.
pub const TOOL_ARCHIVE_DIR: &str = "archive";

/// The folder in a project's [`LIBRARY_MARKER`] directory the server gathers
/// an application's files in, to go to the system's trash together.
pub const TOOL_TRASHING_DIR: &str = "trashing";

/// What an agent sees of a project: the `files` directly in its folder that are
/// its applications', and what is in its `assets` folder but for hidden entries.
/// Each is named from the project's folder, with `/` separators.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Seen {
    /// The assets folder.
    pub assets: String,
    /// The applications' files.
    pub files: BTreeSet<String>,
}

impl Seen {
    /// Whether the file at `path`, where it really is, is among them.
    pub fn has(&self, path: &str) -> bool {
        self.files.contains(path) || self.has_asset(path)
    }

    /// Whether the file at `path`, where it really is, is in the assets folder
    /// and not hidden.
    pub fn has_asset(&self, path: &str) -> bool {
        path.strip_prefix(self.assets.as_str())
            .and_then(|inside| inside.strip_prefix('/'))
            .is_some_and(|inside| !inside.split('/').any(|part| part.starts_with('.')))
    }
}

/// What a build reads its files from: a folder that holds every one of them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Root {
    dir: PathBuf,
    presets: Option<PathBuf>,
    seen: Option<Arc<Seen>>,
}

impl Root {
    /// The folder `dir`. An empty one is the working directory.
    pub fn at(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            presets: None,
            seen: None,
        }
    }

    /// Find presets by name under `dir`, a folder in this one, alone: for a root
    /// that holds more than what is authored for the build.
    #[must_use]
    pub fn with_presets(mut self, dir: impl Into<PathBuf>) -> Self {
        self.presets = Some(dir.into());
        self
    }

    /// Read only what is `seen`.
    #[must_use]
    pub fn only(mut self, seen: Seen) -> Self {
        self.seen = Some(Arc::new(seen));
        self
    }

    /// The folder.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The folder presets are found by name under: the whole one, unless one in
    /// it was named.
    pub fn presets(&self) -> &Path {
        self.presets.as_deref().unwrap_or(&self.dir)
    }

    /// Check that a build may read the file at `path`, the folder's own path
    /// with the file's joined on. One that is not there yet passes when it could
    /// be read once it is.
    ///
    /// # Errors
    ///
    /// When it is not in the folder or a link leads it out or to nothing, and
    /// when it is not among what may be read.
    pub fn check(&self, path: &Path) -> io::Result<()> {
        self.shows(&self.real(path)?)
    }

    // Where the file at `path` really is in the folder, with `/` separators.
    fn real(&self, path: &Path) -> io::Result<String> {
        let real = reach(&self.dir, path.strip_prefix(&self.dir).unwrap_or(path))?;
        let parts: Vec<_> = real.iter().map(|part| part.to_string_lossy()).collect();
        Ok(parts.join("/"))
    }

    // Check that the file really at `real` is among what may be read. The error
    // goes on from the file's name.
    fn shows(&self, real: &str) -> io::Result<()> {
        match &self.seen {
            Some(seen) if !seen.has(real) => Err(refused(format!(
                "is not one of the applications' own files or a visible file in {}/, which are \
                 all that may be used here",
                seen.assets
            ))),
            _ => Ok(()),
        }
    }

    /// The file `path` names in the folder, which an error calls what its line
    /// has `written`.
    ///
    /// # Errors
    ///
    /// When `path` is [`is_anchored`], and those of [`check`](Self::check).
    pub fn find(&self, path: &str, written: &str) -> io::Result<PathBuf> {
        if is_anchored(Path::new(path)) {
            return Err(refused(format!(
                "'{written}' is an absolute path; a path is relative to the content root and \
                 stays in it"
            )));
        }
        let file = self.dir.join(path);
        let said = |why: String, e: io::Error| io::Error::new(e.kind(), why);
        let real = self
            .real(&file)
            .map_err(|e| said(format!("'{written}' is outside the content root: {e}"), e))?;
        self.shows(&real)
            .map_err(|e| said(format!("'{written}' {e}"), e))?;
        Ok(file)
    }

    /// The preset file `name`: the first of that name under
    /// [`presets`](Self::presets) that a build may read.
    pub fn preset(&self, name: &str) -> Option<PathBuf> {
        find_in(self.presets(), &|path| {
            path.file_name().is_some_and(|n| n == name) && self.check(path).is_ok()
        })
    }
}

/// The nearest library root at or above `file`, looking no higher than `within` (the build's root), so a marker
/// outside the tree being built never takes a file over.
pub fn marked_root(file: &Path, within: &Path) -> Option<PathBuf> {
    let within = normalized(within);
    normalized(file)
        .ancestors()
        .skip(1)
        .take_while(|dir| dir.starts_with(&within))
        .find(|dir| dir.join(LIBRARY_MARKER).is_dir())
        .map(Path::to_path_buf)
}

/// Whether `path` carries its own root or drive (`/x`, `C:\x`, or `\x` and
/// `C:x` on Windows), so it is never read relative to another root.
pub fn is_anchored(path: &Path) -> bool {
    matches!(
        path.components().next(),
        Some(Component::Prefix(_) | Component::RootDir)
    )
}

/// The file `path` names under `root`, for whoever reads it: every source a
/// build reads is found here. With no root the path is returned as is.
///
/// # Errors
///
/// When `path` is [`is_anchored`], leaves `root`, or is not among what `root`
/// lets a build read.
pub fn resolve(path: &str, root: Option<&Root>) -> io::Result<PathBuf> {
    root.map_or_else(|| Ok(PathBuf::from(path)), |root| root.find(path, path))
}

/// [`resolve`], when the file is there and may be read.
pub fn find_existing(path: &str, root: Option<&Root>) -> Option<PathBuf> {
    resolve(path, root).ok().filter(|p| p.exists())
}

/// Where `path`, read from `dir`, is said to be, unchecked: to compare or show,
/// not to read. An [`is_anchored`] one is kept whole.
pub fn joined(path: &str, dir: Option<&Path>) -> PathBuf {
    dir.map_or_else(|| PathBuf::from(path), |dir| dir.join(path))
}

/// `path`, written relative to `from`, rewritten to name the same file relative
/// to `to`, with `/` separators. An [`is_anchored`] or empty path, or one whose
/// roots are the same, is returned unchanged.
pub fn rebase(path: &str, from: &Path, to: &Path) -> String {
    if path.is_empty() || is_anchored(Path::new(path)) {
        return path.to_string();
    }
    let (from, to) = (normalized(from), normalized(to));
    if from == to {
        return path.to_string();
    }
    relative_from(&to, &normalized(&from.join(path)))
}

/// `path` made absolute against the working directory, with every `.` and `..`
/// folded away lexically: two spellings of one file compare equal.
pub fn normalized(path: &Path) -> PathBuf {
    let absolute = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let mut out = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other),
        }
    }
    out
}

/// How a path relative to `dir` names `target`, with `/` separators, so a
/// file reads the same on every host.
pub fn relative_from(dir: &Path, target: &Path) -> String {
    let dir = normalized(dir);
    let target = normalized(target);
    let shared = dir
        .components()
        .zip(target.components())
        .take_while(|(a, b)| a == b)
        .count();
    let ups = dir.components().count() - shared;
    std::iter::repeat_n("..".to_string(), ups)
        .chain(
            target
                .components()
                .skip(shared)
                .map(|c| c.as_os_str().to_string_lossy().into_owned()),
        )
        .collect::<Vec<_>>()
        .join("/")
}

// The first file under `dir`, however deep, that is `wanted`.
fn find_in(dir: &Path, wanted: &dyn Fn(&Path) -> bool) -> Option<PathBuf> {
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() && wanted(&path) {
            return Some(path);
        }
        if path.is_dir()
            && let Some(found) = find_in(&path, wanted)
        {
            return Some(found);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn marked(root: &Path) {
        std::fs::create_dir_all(root.join(LIBRARY_MARKER)).unwrap();
    }

    #[test]
    fn a_relative_path_joins_onto_the_root() {
        let dir = tempfile::tempdir().unwrap();
        let root = Root::at(dir.path());
        for path in ["shaders/a.hlsl", "a.hlsl", "shaders/../a.hlsl"] {
            assert_eq!(resolve(path, Some(&root)).unwrap(), dir.path().join(path));
        }
        for path in ["/abs/a.hlsl", "../a.hlsl", "shaders/../../a.hlsl"] {
            assert!(resolve(path, Some(&root)).is_err(), "{path}");
        }
        let inside = dir.path().join("a.hlsl");
        assert!(resolve(inside.to_str().unwrap(), Some(&root)).is_err());
        assert_eq!(resolve("a.hlsl", None).unwrap(), Path::new("a.hlsl"));
    }

    #[cfg(unix)]
    #[test]
    fn a_root_reads_no_file_a_link_leads_out_to() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let project = dir.path().join("project");
        std::fs::create_dir_all(project.join("assets")).unwrap();
        std::fs::write(dir.path().join("rig.json"), "").unwrap();
        std::fs::write(project.join("own.json"), "").unwrap();
        symlink("../../rig.json", project.join("assets/rig.json")).unwrap();
        symlink("../own.json", project.join("assets/linked.json")).unwrap();
        let root = Root::at(&project);
        assert!(resolve("assets/rig.json", Some(&root)).is_err());
        assert_eq!(find_existing("assets/rig.json", Some(&root)), None);
        assert_eq!(root.preset("rig.json"), None);
        assert!(resolve("assets/linked.json", Some(&root)).is_ok());
        // A link in the assets folder shows no more than what it leads to.
        let seen = root.only(seen());
        assert!(resolve("assets/linked.json", Some(&seen)).is_err());
        assert_eq!(seen.preset("linked.json"), None);
    }

    fn seen() -> Seen {
        Seen {
            assets: "assets".to_string(),
            files: BTreeSet::from(["pong.jsonl".to_string()]),
        }
    }

    #[test]
    fn a_root_may_read_only_what_is_seen() {
        let dir = tempfile::tempdir().unwrap();
        for file in [
            "src/noon.json",
            "assets/.git/noon.json",
            "assets/rigs/noon.json",
            "assets/.git/dusk.json",
        ] {
            let path = dir.path().join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, "").unwrap();
        }
        let root = Root::at(dir.path()).only(seen());
        for path in ["pong.jsonl", "assets/a.png", "assets/x/../a.png"] {
            assert!(resolve(path, Some(&root)).is_ok(), "{path}");
        }
        for path in [
            "data.jsonl",
            "src/noon.json",
            "assets/../src/noon.json",
            "assets/.git/noon.json",
            "assets",
            "assetsx/a.png",
        ] {
            assert!(resolve(path, Some(&root)).is_err(), "{path}");
        }
        assert_eq!(
            root.preset("noon.json"),
            Some(dir.path().join("assets/rigs/noon.json"))
        );
        assert_eq!(root.preset("dusk.json"), None);
        assert_eq!(root.preset("absent.json"), None);
    }

    #[test]
    fn a_path_with_a_root_or_drive_is_anchored() {
        assert!(is_anchored(Path::new("/abs/a.hlsl")));
        assert!(!is_anchored(Path::new("a.hlsl")));
        assert!(!is_anchored(Path::new("./a.hlsl")));
        assert!(!is_anchored(Path::new("../a.hlsl")));
        if cfg!(windows) {
            assert!(is_anchored(Path::new(r"\abs\a.hlsl")));
            assert!(is_anchored(Path::new(r"C:\abs\a.hlsl")));
            assert!(is_anchored(Path::new("C:a.hlsl")));
        }
    }

    #[test]
    fn find_existing_names_only_a_file_that_is_there() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("shaders")).unwrap();
        std::fs::write(dir.path().join("shaders/blob.hlsl"), b"x").unwrap();
        assert_eq!(
            find_existing("shaders/blob.hlsl", Some(&Root::at(dir.path()))),
            Some(dir.path().join("shaders/blob.hlsl"))
        );
        assert_eq!(
            find_existing("blob.hlsl", Some(&Root::at(dir.path()))),
            None
        );
    }

    #[test]
    fn the_nearest_marked_directory_is_the_library_root() {
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path();
        let library = project.join("assets");
        marked(project);
        marked(&library);
        let kit = library.join("shaders/kit.jsonl");
        assert_eq!(marked_root(&kit, project), Some(normalized(&library)));
        assert_eq!(
            marked_root(&project.join("worlds/w.jsonl"), project),
            Some(normalized(project))
        );
    }

    #[test]
    fn a_file_with_no_marked_directory_above_has_no_library_root() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(
            marked_root(&dir.path().join("worlds/w.jsonl"), dir.path()),
            None
        );
    }

    // A marker above the build's root, such as a checkout the project sits
    // in, is not the project's.
    #[test]
    fn a_marker_above_the_build_root_is_ignored() {
        let dir = tempfile::tempdir().unwrap();
        marked(dir.path());
        let project = dir.path().join("project");
        let world = project.join("worlds/w.jsonl");
        assert_eq!(marked_root(&world, &project), None);
        assert_eq!(
            marked_root(&world, dir.path()),
            Some(normalized(dir.path()))
        );
    }

    // A marker that is a file, not a directory, marks nothing.
    #[test]
    fn a_marker_file_is_not_a_library_root() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(LIBRARY_MARKER), b"").unwrap();
        assert_eq!(marked_root(&dir.path().join("w.jsonl"), dir.path()), None);
    }

    #[test]
    fn a_path_is_rebased_onto_another_root() {
        let project = Path::new("/p");
        let library = Path::new("/p/assets");
        assert_eq!(
            rebase("shaders/a.hlsl", library, project),
            "assets/shaders/a.hlsl"
        );
        assert_eq!(rebase("../x/a.hlsl", library, project), "x/a.hlsl");
        assert_eq!(
            rebase("worlds/a.jsonl", project, library),
            "../worlds/a.jsonl"
        );
    }

    #[test]
    fn an_absolute_empty_or_same_root_path_is_not_rebased() {
        let (a, b) = (Path::new("/p/assets"), Path::new("/p"));
        assert_eq!(rebase("/abs/a.hlsl", a, b), "/abs/a.hlsl");
        assert_eq!(rebase("", a, b), "");
        assert_eq!(rebase("./a.hlsl", a, Path::new("/p/./assets")), "./a.hlsl");
    }

    #[test]
    fn spellings_of_one_file_normalize_alike() {
        assert_eq!(
            normalized(Path::new("nested/../assets/g.jsonl")),
            normalized(Path::new("./assets/g.jsonl"))
        );
    }

    #[test]
    fn a_relative_path_climbs_out_of_its_directory() {
        let root = Path::new("/p");
        assert_eq!(
            relative_from(&root.join("nested"), &root.join("assets/ground/a.jsonl")),
            "../assets/ground/a.jsonl"
        );
        assert_eq!(
            relative_from(root, &root.join("assets/a.jsonl")),
            "assets/a.jsonl"
        );
    }

    #[test]
    fn presets_are_found_in_the_folder_named_for_them() {
        let dir = tempfile::tempdir().unwrap();
        for file in ["a/sky.json", "b/sky.json"] {
            let path = dir.path().join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, "").unwrap();
        }
        let root = Root::at(dir.path()).with_presets(dir.path().join("b"));
        assert_eq!(root.preset("sky.json"), Some(dir.path().join("b/sky.json")));
        let gone = Root::at(dir.path()).with_presets(dir.path().join("c"));
        assert_eq!(gone.preset("sky.json"), None);
    }
}
