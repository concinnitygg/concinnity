//! Finding `.jsonl` files: every one under a directory, as a project's assets
//! folder is walked, and those directly in one, as the project's own folder,
//! which may hold anything else, is read for its applications.

use std::collections::HashSet;
use std::io::Error;
use std::path::{Component, Path, PathBuf};

/// The extension of a file of assets.
pub(crate) const DATA_EXTENSION: &str = "jsonl";

// The file a directory of regenerable output carries (a Cargo `target/` among
// them), by the Cache Directory Tagging convention.
const CACHE_TAG: &str = "CACHEDIR.TAG";

/// What a walk for `.jsonl` files turned up: the files, and each directory that
/// could not be read with the reason.
#[derive(Default)]
pub(crate) struct DataFiles {
    pub(crate) files: Vec<PathBuf>,
    pub(crate) unreadable: Vec<(PathBuf, Error)>,
}

impl DataFiles {
    /// Leave each file once, where it is first listed, however many links lead
    /// to it.
    pub(crate) fn keep_first(&mut self) {
        let mut seen = HashSet::new();
        self.files
            .retain(|f| seen.insert(std::fs::canonicalize(f).unwrap_or_else(|_| f.clone())));
    }
}

/// Every `.jsonl` file under `root`, sorted, each file and directory once.
/// Hidden entries are skipped, as is any directory tagged as a cache with a
/// `CACHEDIR.TAG`. Symlinks are followed.
pub(crate) fn data_files(root: &Path) -> DataFiles {
    let mut found = DataFiles::default();
    collect(root, &mut HashSet::new(), &mut found);
    found.keep_first();
    found
}

/// Every `.jsonl` file directly in `root`, sorted. Hidden files are skipped,
/// and a link is followed.
pub(crate) fn top_data_files(root: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| !is_hidden(path) && is_data(path) && path.is_file())
        .collect();
    files.sort();
    files
}

/// The file called `name` directly in `root`, when [`top_data_files`] would
/// list it. Looks only at it.
pub(crate) fn top_data_file(root: &Path, name: &str) -> Option<PathBuf> {
    let mut parts = Path::new(name).components();
    let (Some(Component::Normal(part)), None) = (parts.next(), parts.next()) else {
        return None;
    };
    let path = root.join(part);
    (!is_hidden(&path) && is_data(&path) && path.is_file()).then_some(path)
}

fn is_hidden(path: &Path) -> bool {
    path.file_name()
        .is_some_and(|n| n.to_string_lossy().starts_with('.'))
}

fn is_cache(dir: &Path) -> bool {
    dir.join(CACHE_TAG).exists()
}

fn is_data(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == DATA_EXTENSION)
}

// Entries are walked in name order, so which spelling of a file reached twice
// is kept does not depend on the file system.
fn collect(dir: &Path, seen: &mut HashSet<PathBuf>, found: &mut DataFiles) {
    let entries = std::fs::canonicalize(dir).and_then(|canonical| {
        if !seen.insert(canonical) {
            return Ok(Vec::new());
        }
        let mut paths = std::fs::read_dir(dir)?
            .map(|entry| entry.map(|e| e.path()))
            .collect::<std::io::Result<Vec<_>>>()?;
        paths.sort();
        Ok(paths)
    });
    let paths = match entries {
        Ok(paths) => paths,
        Err(e) => {
            found.unreadable.push((dir.to_path_buf(), e));
            return;
        }
    };
    for path in paths {
        if is_hidden(&path) {
            continue;
        }
        if path.is_dir() {
            if !is_cache(&path) {
                collect(&path, seen, found);
            }
        } else if is_data(&path) {
            found.files.push(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(root: &Path, rel: &str) {
        let path = root.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, "").unwrap();
    }

    fn relative(root: &Path) -> Vec<String> {
        data_files(root)
            .files
            .iter()
            .map(|f| {
                f.strip_prefix(root)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/")
            })
            .collect()
    }

    #[test]
    fn data_files_are_every_jsonl_below_the_root_in_order() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "app.jsonl");
        write(dir.path(), "props/b.jsonl");
        write(dir.path(), "props/a.jsonl");
        write(dir.path(), "props/deep/c.jsonl");
        write(dir.path(), "effects/embers.json");
        write(dir.path(), "notes.txt");
        assert_eq!(
            relative(dir.path()),
            [
                "app.jsonl",
                "props/a.jsonl",
                "props/b.jsonl",
                "props/deep/c.jsonl",
            ]
        );
    }

    #[test]
    fn data_files_skip_hidden_entries() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), ".git/objects.jsonl");
        write(dir.path(), ".hidden.jsonl");
        write(dir.path(), "app.jsonl");
        assert_eq!(relative(dir.path()), ["app.jsonl"]);
    }

    #[test]
    fn data_files_skip_the_tagged_directories() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "app.jsonl");
        write(dir.path(), "target/CACHEDIR.TAG");
        write(dir.path(), "target/debug/fixture.jsonl");
        let found = data_files(dir.path());
        assert_eq!(found.files, [dir.path().join("app.jsonl")]);
        assert!(found.unreadable.is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn data_files_follow_symlinks_without_looping() {
        let dir = tempfile::tempdir().unwrap();
        let kits = tempfile::tempdir().unwrap();
        write(kits.path(), "kit.jsonl");
        std::os::unix::fs::symlink(kits.path(), dir.path().join("assets")).unwrap();
        std::os::unix::fs::symlink(dir.path(), dir.path().join("loop")).unwrap();
        assert_eq!(relative(dir.path()), ["assets/kit.jsonl"]);
    }

    #[cfg(unix)]
    #[test]
    fn a_file_reached_through_a_symlink_is_listed_once() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "app.jsonl");
        std::os::unix::fs::symlink(dir.path().join("app.jsonl"), dir.path().join("alias.jsonl"))
            .unwrap();
        assert_eq!(relative(dir.path()), ["alias.jsonl"]);
    }

    // An unreadable folder is reported by its path and the rest is still
    // walked.
    #[test]
    fn an_unreadable_directory_is_reported_and_the_walk_goes_on() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "app.jsonl");
        let missing = dir.path().join("gone");
        let mut found = DataFiles::default();
        collect(&missing, &mut HashSet::new(), &mut found);
        collect(dir.path(), &mut HashSet::new(), &mut found);
        assert_eq!(found.unreadable.len(), 1);
        assert_eq!(found.unreadable[0].0, missing);
        assert_eq!(found.files, [dir.path().join("app.jsonl")]);
    }
}
