//! What a folder the page adds is refused for: one too broad to hold only
//! apps (the home folder, a drive's top folder, a system folder), one inside
//! or around a folder already listed, which would show the same apps twice,
//! and one the server cannot write to. A folder with other files in it is
//! fine.

use std::fs::{self, OpenOptions};
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};

const JUST_FOR_APPS: &str = "Pick or make a folder just for your apps.";

// The system folders, as paths from the top of the drive: each holds the
// system's own files, and so do the folders in it.
#[cfg(target_os = "macos")]
const SYSTEM_TREES: &[&str] = &[
    "System",
    "Library",
    "Applications",
    "bin",
    "sbin",
    "usr",
    "opt",
    "cores",
    "dev",
    "private/etc",
];
#[cfg(windows)]
const SYSTEM_TREES: &[&str] = &[
    "Windows",
    "Program Files",
    "Program Files (x86)",
    "ProgramData",
];
#[cfg(all(unix, not(target_os = "macos")))]
const SYSTEM_TREES: &[&str] = &[
    "bin", "boot", "dev", "etc", "lib", "lib32", "lib64", "libx32", "proc", "sbin", "snap", "sys",
    "usr",
];

// The system folders whose own folders may be anyone's.
#[cfg(target_os = "macos")]
const SYSTEM_FOLDERS: &[&str] = &["Users", "Volumes", "private", "private/var", "private/tmp"];
#[cfg(windows)]
const SYSTEM_FOLDERS: &[&str] = &["Users"];
#[cfg(all(unix, not(target_os = "macos")))]
const SYSTEM_FOLDERS: &[&str] = &[
    "home", "media", "mnt", "opt", "root", "run", "srv", "tmp", "var",
];

// The folders in the home folder the system keeps its own files in.
#[cfg(target_os = "macos")]
const HOME_TREES: &[&str] = &["Library"];
#[cfg(windows)]
const HOME_TREES: &[&str] = &["AppData"];
#[cfg(all(unix, not(target_os = "macos")))]
const HOME_TREES: &[&str] = &[];

// The folders in those that hold the person's own files, synced: iCloud Drive
// and the other cloud drives' folders.
#[cfg(target_os = "macos")]
const HOME_SYNCED: &[&str] = &[
    "Library/Mobile Documents/com~apple~CloudDocs",
    "Library/CloudStorage",
];
#[cfg(not(target_os = "macos"))]
const HOME_SYNCED: &[&str] = &[];

/// Why the canonical `folder` cannot be added beside the canonical `listed`,
/// with `home` the person's canonical home folder, or `None` when it can.
pub(super) fn refusal(folder: &Path, home: Option<&Path>, listed: &[PathBuf]) -> Option<String> {
    if let Some(why) = too_broad(folder, home) {
        return Some(format!("{why} {JUST_FOR_APPS}"));
    }
    // A listed folder too broad to add, such as a drive's top folder the
    // server was started in, holds no other back.
    let others = listed
        .iter()
        .filter(|other| *other != folder && too_broad(other, home).is_none());
    for other in others {
        let name = other
            .file_name()
            .map_or_else(|| other.to_string_lossy(), |name| name.to_string_lossy());
        if folder.starts_with(other) {
            return Some(format!(
                "This is inside {name}, which is already on the list."
            ));
        }
        if other.starts_with(folder) {
            return Some(format!("This holds {name}, which is already on the list."));
        }
    }
    None
}

/// Whether the server can write files into `folder`, tried with one it makes
/// and removes at once.
///
/// # Errors
///
/// What to tell the person when it cannot.
pub(super) fn writable(folder: &Path) -> Result<(), String> {
    unwritable(folder).map_or(Ok(()), |why| Err(format!("{why} {JUST_FOR_APPS}")))
}

/// Why the canonical `folder` is no place to keep apps, with `home` the
/// person's canonical home folder, or `None` when it is one: it holds more
/// than apps, or the server cannot write to it.
pub(super) fn unfit(folder: &Path, home: Option<&Path>) -> Option<String> {
    too_broad(folder, home)
        .map(str::to_string)
        .or_else(|| unwritable(folder))
}

// Why the server cannot write files into `folder`, or `None` when it can.
fn unwritable(folder: &Path) -> Option<String> {
    let probe = folder.join(format!(".cn-write-check-{}", std::process::id()));
    match OpenOptions::new().write(true).create_new(true).open(&probe) {
        Ok(file) => {
            drop(file);
            if let Err(e) = fs::remove_file(&probe) {
                tracing::warn!("{} was left behind: {e}", probe.display());
            }
            None
        }
        Err(e) if e.kind() == ErrorKind::AlreadyExists => None,
        Err(e) => Some(format!("Concinnity can't save files in this folder ({e}).")),
    }
}

// Why `folder` holds more than apps, or `None`.
fn too_broad(folder: &Path, home: Option<&Path>) -> Option<&'static str> {
    let parts = below_top(folder);
    if parts.is_empty() || mounted(folder) {
        return Some("This is the top folder of a drive.");
    }
    if let Some(home) = home {
        if folder == home {
            return Some("This is your home folder.");
        }
        if home.starts_with(folder) {
            return Some("This folder holds your home folder.");
        }
        let in_home = |tree: &&str| folder.starts_with(home.join(tree));
        if HOME_TREES.iter().any(in_home) && !HOME_SYNCED.iter().any(in_home) {
            return Some("This is a system folder.");
        }
    }
    let tree = |entry: &&str| starts(&parts, entry, false);
    let own = |entry: &&str| starts(&parts, entry, true);
    (SYSTEM_TREES.iter().any(tree) || SYSTEM_FOLDERS.iter().any(own))
        .then_some("This is a system folder.")
}

// The names of the folders on the way to `folder` from the top of its drive.
fn below_top(folder: &Path) -> Vec<String> {
    folder
        .components()
        .filter_map(|part| match part {
            Component::Normal(name) => Some(name.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect()
}

// Whether `parts` are `entry`'s, or of a folder in it unless `exactly`.
fn starts(parts: &[String], entry: &str, exactly: bool) -> bool {
    let names: Vec<&str> = entry.split('/').collect();
    if parts.len() < names.len() || (exactly && parts.len() != names.len()) {
        return false;
    }
    parts
        .iter()
        .zip(&names)
        .all(|(part, name)| same(part, name))
}

#[cfg(windows)]
fn same(a: &str, b: &str) -> bool {
    a.eq_ignore_ascii_case(b)
}

#[cfg(not(windows))]
fn same(a: &str, b: &str) -> bool {
    a == b
}

// Whether `folder` is the top of a drive mounted there, on another device than
// the folder it is in.
#[cfg(unix)]
fn mounted(folder: &Path) -> bool {
    use std::os::unix::fs::MetadataExt as _;
    let device = |path: &Path| fs::metadata(path).map(|meta| meta.dev()).ok();
    match (device(folder), folder.parent().and_then(device)) {
        (Some(this), Some(parent)) => this != parent,
        _ => false,
    }
}

#[cfg(not(unix))]
fn mounted(_folder: &Path) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;

    struct Fixture {
        dir: TempTree,
        home: PathBuf,
    }

    impl Fixture {
        fn new() -> Self {
            let dir = TempTree::new();
            for folder in ["person/apps/levels", "person/other", "elsewhere/apps"] {
                dir.write(&format!("{folder}/app.jsonl"), b"");
            }
            let home = dir.join("person").canonicalize().unwrap();
            Self { dir, home }
        }

        fn at(&self, folder: &str) -> PathBuf {
            self.dir.join(folder).canonicalize().unwrap()
        }

        fn refusal(&self, folder: &str, listed: &[&str]) -> Option<String> {
            let listed: Vec<PathBuf> = listed.iter().map(|other| self.at(other)).collect();
            refusal(&self.at(folder), Some(&self.home), &listed)
        }
    }

    #[test]
    fn a_folder_of_its_own_is_taken() {
        let fixture = Fixture::new();
        assert_eq!(fixture.refusal("person/apps", &[]), None);
        assert_eq!(
            fixture.refusal("person/apps", &["person/apps", "person/other"]),
            None,
            "listed already, or beside one listed"
        );
    }

    #[test]
    fn the_home_folder_and_the_ones_around_it_are_refused() {
        let fixture = Fixture::new();
        let home = fixture.refusal("person", &[]).unwrap();
        assert!(home.starts_with("This is your home folder."), "{home}");
        let above = fixture.refusal(".", &[]).unwrap();
        assert!(
            above.starts_with("This folder holds your home folder."),
            "{above}"
        );
        assert!(above.ends_with(JUST_FOR_APPS));
    }

    #[test]
    fn a_folder_inside_or_around_a_listed_one_is_refused() {
        let fixture = Fixture::new();
        let inside = fixture.refusal("person/apps/levels", &["person/apps"]);
        assert_eq!(
            inside.unwrap(),
            "This is inside apps, which is already on the list."
        );
        let around = fixture.refusal("elsewhere", &["elsewhere/apps"]);
        assert_eq!(
            around.unwrap(),
            "This holds apps, which is already on the list."
        );
    }

    // The server may start in a folder too broad to add, which then keeps no
    // folder in it from being added.
    #[test]
    fn a_listed_folder_too_broad_to_add_holds_none_back() {
        let fixture = Fixture::new();
        assert_eq!(fixture.refusal("person/apps", &["person"]), None);
    }

    #[test]
    fn the_top_of_a_drive_and_a_system_folder_are_refused() {
        let fixture = Fixture::new();
        let top = fixture.home.ancestors().last().unwrap().to_path_buf();
        let refused = refusal(&top, None, &[]).unwrap();
        assert!(
            refused.starts_with("This is the top folder of a drive."),
            "{refused}"
        );
        let system = top.join(SYSTEM_TREES[0]).join("inside");
        let refused = refusal(&system, None, &[]).unwrap();
        assert!(refused.starts_with("This is a system folder."), "{refused}");
        let own = top.join(SYSTEM_FOLDERS[0]);
        assert!(refusal(&own, None, &[]).is_some());
        assert_eq!(refusal(&own.join("someone/apps"), None, &[]), None);
    }

    // iCloud Drive and the cloud drives are the person's own files, though they
    // are in the system's Library.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_cloud_drive_in_the_library_is_taken_and_the_rest_refused() {
        let fixture = Fixture::new();
        for folder in [
            "Library/Mobile Documents/com~apple~CloudDocs/apps",
            "Library/CloudStorage/Dropbox/apps",
            "Library/Caches/apps",
            "Library/Mobile Documents/com~apple~Pages",
        ] {
            fixture
                .dir
                .write(&format!("person/{folder}/app.jsonl"), b"");
        }
        let at = |folder: &str| fixture.refusal(&format!("person/{folder}"), &[]);
        assert_eq!(at("Library/Mobile Documents/com~apple~CloudDocs"), None);
        assert_eq!(
            at("Library/Mobile Documents/com~apple~CloudDocs/apps"),
            None
        );
        assert_eq!(at("Library/CloudStorage/Dropbox/apps"), None);
        for refused in [
            "Library",
            "Library/Caches/apps",
            "Library/Mobile Documents/com~apple~Pages",
        ] {
            assert!(
                at(refused).unwrap().starts_with("This is a system folder."),
                "{refused}"
            );
        }
    }

    #[test]
    fn a_folder_is_writable_once_a_file_can_be_made_in_it() {
        let fixture = Fixture::new();
        assert_eq!(writable(&fixture.at("person/apps")), Ok(()));
        let left = fs::read_dir(fixture.at("person/apps")).unwrap().count();
        assert_eq!(left, 1, "the check's file is gone");
        let file = fixture.at("person/apps/levels/app.jsonl");
        assert!(writable(&file).unwrap_err().ends_with(JUST_FOR_APPS));
        let why = unfit(&file, Some(&fixture.home)).unwrap();
        assert!(why.starts_with("Concinnity can't save files"), "{why}");
        assert_eq!(unfit(&fixture.at("person/apps"), Some(&fixture.home)), None);
        assert_eq!(
            unfit(&fixture.home, Some(&fixture.home)).unwrap(),
            "This is your home folder."
        );
    }
}
