// The state tree as a value: a content root, three roots that may split from it,
// and every file and directory name in its layout.

use std::io;
use std::path::{Component, Path, PathBuf};

use crate::store::links::stay_in;

/// The `assets/` directory under the content root `content`: where a preset is
/// looked up by name.
pub fn assets_dir_of(content: &Path) -> PathBuf {
    content.join(ASSETS_DIR)
}

// The tree's layout, spelled once. Private: a caller asks the tree for a path
// rather than for a segment's name, so nothing outside this module has to know
// that a build's cache is `cache/1`. The settings file and saves directory are
// the exceptions, since a browser keeps the same records without a tree.
const ASSETS_DIR: &str = "assets";
const DATA_DIR: &str = "data";
const COOK_LOCK_FILE: &str = "cook-lock.json";
const SHIPPED_SHADERS_FILE: &str = "shaders";
/// The directory, under the writable root, that holds the saves.
pub const SAVES_DIR: &str = "saves";
/// The settings record's name, a file in the writable root.
pub const SETTINGS_FILE: &str = "settings";
const CRASH_LOG_FILE: &str = "crash.log";
const CRASH_DUMP_FILE: &str = "crash.dmp";
const CACHE_DIR: &str = "cache";
const RUNTIME_CACHE_SEGMENT: &str = "0";
const BUILD_CACHE_SEGMENT: &str = "1";

/// Every name a build or a run writes beside the authored files, in a tree that
/// keeps its roots together: what a project's version control leaves out.
pub const GENERATED: [&str; 7] = [
    DATA_DIR,
    COOK_LOCK_FILE,
    CACHE_DIR,
    SAVES_DIR,
    SETTINGS_FILE,
    CRASH_LOG_FILE,
    CRASH_DUMP_FILE,
];

/// Where a project's state lives, and what hangs off it.
///
/// Built by whatever runs the process -- the dev CLI from its project
/// directory, a shipped application from the directory beside its executable,
/// an embedder from whatever its own layout implies -- and passed down. Library
/// code is handed one; it never resolves a root for itself.
///
/// Four roots, because the four fall apart on real installs:
///
/// - the **content** root holds what a person authors (`assets/` and the
///   .jsonl files beside it),
/// - the **build** root holds what a build produces (`data/`, the cook lock),
///   split away when the authored content should stay visible and the output
///   should not,
/// - the **writable** root holds what the running application writes
///   (`saves/`, `settings`, the crash log), split away when the content root is a
///   read-only install such as Program Files,
/// - the **cache** root holds the regenerable segments, split away when the
///   caches should outlive (or be shared across) the content beside them.
///
/// An unsplit tree resolves all four at the content root, which is the
/// single-folder layout a portable install uses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateTree {
    content: PathBuf,
    build: Option<PathBuf>,
    writable: Option<PathBuf>,
    cache: Option<PathBuf>,
}

impl StateTree {
    /// A tree with every root at `content`.
    pub fn at<P: Into<PathBuf>>(content: P) -> Self {
        Self {
            content: content.into(),
            build: None,
            writable: None,
            cache: None,
        }
    }

    /// The tree a blob named directly implies: the directory holding it,
    /// stepping out of a `data` directory so the tree matches what a build
    /// produces (`data/` under the root, with `saves/` and `settings` beside
    /// it). `None` for a bare file name, which has no directory to anchor to.
    pub fn for_blob(primary: &Path) -> Option<Self> {
        let dir = primary.parent().filter(|p| !p.as_os_str().is_empty())?;
        if dir.file_name() == Some(std::ffi::OsStr::new(DATA_DIR)) {
            return Some(Self::at(dir.parent().unwrap_or(dir)));
        }
        Some(Self::at(dir))
    }

    /// Move what a build produces to `dir`, leaving the authored content where
    /// it is: for a host that keeps authored content apart from build output.
    #[must_use]
    pub fn with_build<P: Into<PathBuf>>(mut self, dir: P) -> Self {
        self.build = Some(dir.into());
        self
    }

    /// Move the runtime-writable state to `dir`, leaving the content where it
    /// is: a read-only install writes its saves and settings per-user.
    #[must_use]
    pub fn with_writable<P: Into<PathBuf>>(mut self, dir: P) -> Self {
        self.writable = Some(dir.into());
        self
    }

    /// Move both cache segments to `dir`. Anchors the regenerable artifacts
    /// away from the content and the writable state, so a warm cache can sit
    /// behind a content root that is read-only, or freshly built, or both.
    #[must_use]
    pub fn with_cache<P: Into<PathBuf>>(mut self, dir: P) -> Self {
        self.cache = Some(dir.into());
        self
    }

    /// The root holding what a person authors.
    pub fn content_root(&self) -> &Path {
        &self.content
    }

    /// The root holding what a build produces.
    pub fn build_root(&self) -> &Path {
        self.build.as_deref().unwrap_or(&self.content)
    }

    /// The root holding what the running application writes.
    pub fn writable_root(&self) -> &Path {
        self.writable.as_deref().unwrap_or(&self.content)
    }

    /// An authored writable `home` resolved against the content root: an
    /// absolute path is used verbatim, a relative one hangs off the content
    /// root. `None` when a relative path has no root to hang off, which leaves
    /// the tree in place rather than resolving against the working directory.
    pub fn resolve_home(&self, home: &str) -> Option<PathBuf> {
        let home = Path::new(home);
        if home.is_absolute() {
            return Some(home.to_path_buf());
        }
        (!self.content.as_os_str().is_empty()).then(|| self.content.join(home))
    }

    /// The content root's `assets/` directory, holding authored source files.
    pub fn assets_dir(&self) -> PathBuf {
        assets_dir_of(&self.content)
    }

    /// The build root's `data/` directory, holding the blobs a build writes
    /// and a run reads.
    pub fn data_dir(&self) -> PathBuf {
        self.build_root().join(DATA_DIR)
    }

    /// The record a build writes beside its blobs: what went into them, and
    /// what the build injected that no authored line asked for.
    pub fn cook_lock_path(&self) -> PathBuf {
        self.build_root().join(COOK_LOCK_FILE)
    }

    /// The shaders an exported app ships among its blobs, compiled
    /// ahead of time so the app needs no shader compiler.
    pub fn shipped_shaders_path(&self) -> PathBuf {
        self.data_dir().join(SHIPPED_SHADERS_FILE)
    }

    /// Directory holding the runtime save files. Created on first write by the
    /// running application, never by a build.
    pub fn saves_dir(&self) -> PathBuf {
        self.writable_root().join(SAVES_DIR)
    }

    /// The mutable settings file, written by the in-engine settings menu and
    /// never by a build.
    pub fn settings_path(&self) -> PathBuf {
        self.writable_root().join(SETTINGS_FILE)
    }

    /// The crash log: one file holding the latest run's crashes, rewritten by
    /// each run's first.
    pub fn crash_log_path(&self) -> PathBuf {
        self.writable_root().join(CRASH_LOG_FILE)
    }

    /// The segment a running application writes: one container holding every
    /// regenerable artifact it produces for its own later launches, indexed by
    /// producer and key.
    ///
    /// Deletable at any time; whatever is missing is recomputed. The
    /// application writes this file and no other, so a concurrent build writing
    /// a segment of its own never shares a file with it.
    pub fn runtime_cache_path(&self) -> PathBuf {
        self.cache_root_for_runtime()
            .join(CACHE_DIR)
            .join(RUNTIME_CACHE_SEGMENT)
    }

    /// The segment a build writes: one container holding every payload,
    /// expansion, and baked thumbnail a cook produced, indexed by producer and
    /// key.
    ///
    /// Deletable at any time; whatever is missing is recompiled.
    pub fn build_cache_path(&self) -> PathBuf {
        self.cache_root_for_build()
            .join(CACHE_DIR)
            .join(BUILD_CACHE_SEGMENT)
    }

    /// The directories a build or a run writes into, none of which holds
    /// authored content: the blobs, both cache directories and the saves.
    pub fn output_dirs(&self) -> [PathBuf; 4] {
        [
            self.data_dir(),
            self.cache_root_for_build().join(CACHE_DIR),
            self.cache_root_for_runtime().join(CACHE_DIR),
            self.saves_dir(),
        ]
    }

    /// Check that no link leads what a build or a run writes out of the root it
    /// is written under. A project may be anyone's, so whoever opens one checks
    /// it before building or running there.
    ///
    /// # Errors
    ///
    /// When one leads out, or cannot be read.
    pub fn check_generated(&self) -> io::Result<()> {
        for name in GENERATED {
            let name = Path::new(name);
            for root in [
                self.build_root(),
                self.writable_root(),
                self.cache_root_for_build(),
                self.cache_root_for_runtime(),
            ] {
                stay_in(root, name)?;
            }
        }
        Ok(())
    }

    /// Check that `dir`, the writable root an application asks for, is in the
    /// content root, and that no link leads it or what is written there out.
    ///
    /// # Errors
    ///
    /// When it is elsewhere, its path has a `..`, a link leads out, or one
    /// cannot be read.
    pub fn check_home(&self, dir: &Path) -> io::Result<()> {
        let content = if self.content.as_os_str().is_empty() {
            Path::new(".")
        } else {
            &self.content
        };
        // An absolute one may spell the root as it is or as a link to it.
        let real = content.canonicalize().ok();
        let home = [Some(self.content.as_path()), real.as_deref()]
            .into_iter()
            .flatten()
            .find_map(|root| dir.strip_prefix(root).ok().filter(|home| !home.has_root()))
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("{} is not in {}", dir.display(), content.display()),
                )
            })?;
        // Where a `..` leads can change once the folder before it is made, so
        // what is checked now would not be what is written.
        if home.components().any(|part| part == Component::ParentDir) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{} has a `..`", dir.display()),
            ));
        }
        GENERATED
            .iter()
            .try_for_each(|name| stay_in(&self.content, &home.join(name)))
    }

    // Without a cache root the runtime segment follows what the application
    // writes, which is what keeps it writable on a read-only install.
    fn cache_root_for_runtime(&self) -> &Path {
        self.cache
            .as_deref()
            .unwrap_or_else(|| self.writable_root())
    }

    // Without a cache root the build segment follows the build root: a build
    // writes the `data/` beside it, so a tree it cannot write is a tree it
    // cannot cook into either.
    fn cache_root_for_build(&self) -> &Path {
        self.cache.as_deref().unwrap_or_else(|| self.build_root())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // An unsplit tree: one folder, everything under it. The portable install
    // and the dev checkout.
    #[test]
    fn one_root_resolves_the_whole_layout() {
        let tree = StateTree::at("/flat");
        let root = Path::new("/flat");

        assert_eq!(tree.content_root(), root);
        assert_eq!(tree.build_root(), root);
        assert_eq!(tree.writable_root(), root);
        assert_eq!(tree.assets_dir(), root.join("assets"));
        assert_eq!(tree.data_dir(), root.join("data"));
        assert_eq!(tree.cook_lock_path(), root.join(COOK_LOCK_FILE));
        assert_eq!(
            tree.shipped_shaders_path(),
            root.join("data").join("shaders")
        );
        assert_eq!(tree.saves_dir(), root.join("saves"));
        assert_eq!(tree.settings_path(), root.join("settings"));
        assert_eq!(tree.crash_log_path(), root.join("crash.log"));
        assert_eq!(tree.runtime_cache_path(), root.join("cache").join("0"));
        assert_eq!(tree.build_cache_path(), root.join("cache").join("1"));
    }

    // What a build or run writes, wherever each root went, and nothing authored.
    #[test]
    fn the_output_dirs_follow_their_roots() {
        let tree = StateTree::at("/content")
            .with_build("/build")
            .with_writable("/state")
            .with_cache("/caches");
        assert_eq!(
            tree.output_dirs()
                .map(|d| d.to_string_lossy().replace('\\', "/")),
            [
                "/build/data",
                "/caches/cache",
                "/caches/cache",
                "/state/saves",
            ]
        );
    }

    // A read-only install: only what the application writes moves. The content
    // (and the segment a build writes into it) stays put.
    #[test]
    fn a_writable_root_moves_only_what_the_application_writes() {
        let content = Path::new("/opt/MyGame");
        let writable = Path::new("/home/u/.local/share/MyGame");
        let tree = StateTree::at(content).with_writable(writable);

        assert_eq!(tree.content_root(), content);
        assert_eq!(tree.writable_root(), writable);
        assert_eq!(tree.saves_dir(), writable.join("saves"));
        assert_eq!(tree.settings_path(), writable.join("settings"));
        assert_eq!(tree.crash_log_path(), writable.join("crash.log"));
        assert_eq!(tree.runtime_cache_path(), writable.join("cache").join("0"));

        assert_eq!(tree.data_dir(), content.join("data"));
        assert_eq!(tree.cook_lock_path(), content.join(COOK_LOCK_FILE));
        assert_eq!(tree.assets_dir(), content.join("assets"));
        assert_eq!(tree.build_cache_path(), content.join("cache").join("1"));
    }

    // A cache root moves both regenerable segments and nothing else: the point
    // of the split is a warm cache behind content that is fresh, read-only, or
    // both.
    #[test]
    fn a_cache_root_moves_both_segments_and_nothing_else() {
        let content = Path::new("/build/content");
        let cache = Path::new("/var/cache/mygame");
        let tree = StateTree::at(content).with_cache(cache);

        assert_eq!(tree.runtime_cache_path(), cache.join("cache").join("0"));
        assert_eq!(tree.build_cache_path(), cache.join("cache").join("1"));
        assert_eq!(tree.data_dir(), content.join("data"));
        assert_eq!(tree.saves_dir(), content.join("saves"));
    }

    // All four split: the case one knob could never express, and the reason
    // each is a root of its own.
    #[test]
    fn all_four_roots_split_independently() {
        let tree = StateTree::at("/opt/app")
            .with_build("/opt/app/out")
            .with_writable("/home/u/app")
            .with_cache("/var/cache/app");

        assert_eq!(tree.assets_dir(), Path::new("/opt/app/assets"));
        assert_eq!(tree.data_dir(), Path::new("/opt/app/out/data"));
        assert_eq!(
            tree.shipped_shaders_path(),
            Path::new("/opt/app/out/data/shaders")
        );
        assert_eq!(tree.saves_dir(), Path::new("/home/u/app/saves"));
        assert_eq!(
            tree.runtime_cache_path(),
            Path::new("/var/cache/app/cache/0")
        );
        assert_eq!(tree.build_cache_path(), Path::new("/var/cache/app/cache/1"));
    }

    // Authored content stays at the project root while every derived byte moves
    // to one directory beside it.
    #[test]
    fn a_build_root_moves_the_output_and_leaves_the_authored_content() {
        let project = Path::new("/proj");
        let out = Path::new("/proj/out");
        let tree = StateTree::at(project).with_writable(out).with_build(out);

        assert_eq!(tree.assets_dir(), project.join("assets"));

        assert_eq!(tree.data_dir(), out.join("data"));
        assert_eq!(tree.cook_lock_path(), out.join(COOK_LOCK_FILE));
        assert_eq!(tree.settings_path(), out.join("settings"));
        assert_eq!(tree.saves_dir(), out.join("saves"));
        // Both segments follow without a cache root of their own, which is what
        // keeps a `cache/` out of the project root.
        assert_eq!(tree.runtime_cache_path(), out.join("cache").join("0"));
        assert_eq!(tree.build_cache_path(), out.join("cache").join("1"));
    }

    // A cache root still outranks the build root for the segment a build
    // writes: the two splits answer different questions.
    #[test]
    fn a_cache_root_outranks_the_build_root() {
        let tree = StateTree::at("/proj")
            .with_build("/proj/out")
            .with_cache("/var/cache/app");

        assert_eq!(tree.build_cache_path(), Path::new("/var/cache/app/cache/1"));
        assert_eq!(tree.data_dir(), Path::new("/proj/out/data"));
    }

    // The builders are independent: setting one leaves the others resolving at
    // their own defaults.
    #[test]
    fn builders_do_not_disturb_each_other() {
        let base = StateTree::at("/root");
        assert_eq!(
            base.clone().with_cache("/c").saves_dir(),
            base.saves_dir(),
            "a cache root leaves the writable state alone"
        );
        assert_eq!(
            base.clone().with_writable("/w").build_cache_path(),
            base.build_cache_path(),
            "a writable root leaves the build segment with the content"
        );
        assert_eq!(
            base.clone().with_build("/b").assets_dir(),
            base.assets_dir(),
            "a build root leaves the authored content where it is"
        );
        assert_eq!(
            base.clone().with_build("/b").saves_dir(),
            base.saves_dir(),
            "a build root leaves the writable state alone"
        );
    }

    // `home` picks where the running runtime writes. An absolute path is taken
    // verbatim; a relative one hangs off the content root, which is what puts a
    // portable install's state in a subfolder of its own bundle.
    #[test]
    fn home_resolves_absolute_verbatim_and_relative_against_the_content_root() {
        // What counts as absolute is platform-specific: Windows wants a drive
        // prefix, and a rooted `/var/lib` there names the current drive rather
        // than a whole path, so it takes the relative branch.
        let (root, absolute) = if cfg!(windows) {
            (r"C:\apps\MyGame", r"C:\ProgramData\mygame")
        } else {
            ("/apps/MyGame", "/var/lib/mygame")
        };
        let tree = StateTree::at(root);
        let state = Path::new(root);

        assert_eq!(tree.resolve_home("state"), Some(state.join("state")));
        assert_eq!(tree.resolve_home(absolute), Some(PathBuf::from(absolute)));
        // An absolute home needs no content root behind it.
        assert_eq!(
            StateTree::at("").resolve_home(absolute),
            Some(PathBuf::from(absolute))
        );
    }

    // A relative `home` with nothing to resolve against is declined rather than
    // anchored to the working directory, so the host's own choice stands.
    #[test]
    fn a_relative_home_without_a_content_root_resolves_to_nothing() {
        assert_eq!(StateTree::at("").resolve_home("state"), None);
    }

    // A blob named directly anchors the tree beside the world it holds,
    // stepping out of a `data` directory so `saves/` and `settings` end up
    // where a build would have put them.
    #[test]
    fn a_named_blob_anchors_the_state_tree_beside_its_world() {
        assert_eq!(
            StateTree::for_blob(Path::new("mygame/data/0")).map(|t| t.content_root().to_path_buf()),
            Some(PathBuf::from("mygame"))
        );
        // A blob directory called anything else is the state dir itself.
        assert_eq!(
            StateTree::for_blob(Path::new("out/blobs/0")).map(|t| t.content_root().to_path_buf()),
            Some(PathBuf::from("out").join("blobs"))
        );
        // `data/0` relative to the cwd leaves the tree at the cwd.
        assert_eq!(
            StateTree::for_blob(Path::new("data/0")).map(|t| t.content_root().to_path_buf()),
            Some(PathBuf::new())
        );
        // A bare file name has no directory to anchor to.
        assert_eq!(
            StateTree::for_blob(Path::new("0")).map(|t| t.content_root().to_path_buf()),
            None
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_generated_name_linked_out_of_any_root_is_refused() {
        use std::os::unix::fs::symlink;

        for name in GENERATED {
            let dir = concinnity_testing::TempTree::new();
            dir.write("outside/kept", "");
            dir.write("arena/app.jsonl", "");
            let root = dir.join("arena");
            let tree = StateTree::at(&root);
            assert!(tree.check_generated().is_ok());
            symlink("../outside", root.join(name)).unwrap();
            assert!(tree.check_generated().is_err(), "{name}");
            let split = StateTree::at(dir.join("elsewhere")).with_writable(&root);
            assert!(split.check_generated().is_err(), "{name}");
        }
    }

    #[test]
    fn a_home_stays_in_the_content_root() {
        let dir = concinnity_testing::TempTree::new();
        dir.write("arena/app.jsonl", "");
        let root = dir.join("arena");
        let tree = StateTree::at(&root);
        let check =
            |home: &Path| tree.check_home(&tree.resolve_home(home.to_str().unwrap()).unwrap());
        for home in [
            Path::new("state"),
            Path::new("."),
            Path::new("a/b"),
            &root.join("state"),
        ] {
            assert!(check(home).is_ok(), "{home:?}");
        }
        for home in [
            Path::new("../outside"),
            Path::new("state/../../outside"),
            Path::new("new/../state"),
            &dir.join("outside"),
            &root.join("../outside"),
        ] {
            assert!(check(home).is_err(), "{home:?}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_home_a_link_leads_out_is_refused() {
        use std::os::unix::fs::symlink;

        let dir = concinnity_testing::TempTree::new();
        dir.write("outside/kept", "");
        dir.write("arena/held/app.jsonl", "");
        let root = dir.join("arena");
        symlink("../outside", root.join("state")).unwrap();
        symlink("../../outside", root.join("held/saves")).unwrap();
        symlink("arena", dir.join("alias")).unwrap();
        let tree = StateTree::at(&root);
        for home in ["state", "state/new", "new/../state", "held", "new/../held"] {
            assert!(tree.check_home(&root.join(home)).is_err(), "{home}");
        }
        assert!(tree.check_home(&root.join("new")).is_ok());
        // The root itself may be opened through a link.
        let linked = StateTree::at(dir.join("alias"));
        assert!(
            linked
                .check_home(&root.canonicalize().unwrap().join("new"))
                .is_ok()
        );
    }
}
