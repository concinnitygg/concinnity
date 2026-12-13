//! The demo: the application in the concinnitygg/demo repository, downloaded
//! at the commit this build is pinned to and kept in the tool's per-user
//! folder, where a session opens it as it does any project.

use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};

use concinnity_cook::authoring::world::APP_JSONL;

use crate::{download, per_user, vendor};

/// The commit of the demo this build plays.
const COMMIT: &str = "9d2f1e3f4b384c4dd1e3791085561f1075be8adf";

// The file in the demo's folder that names the commit the folder holds.
const MARKER: &str = ".commit";

/// Reaches the demo's project folder, fetching it when needed.
pub(crate) type Fetch = fn() -> io::Result<PathBuf>;

/// The demo's project folder, downloaded first unless it already holds the
/// pinned commit.
///
/// # Errors
///
/// When this machine has no per-user directory, the download fails, or the
/// archive does not hold the application.
pub(crate) fn fetch() -> io::Result<PathBuf> {
    let folder = per_user::folder()?.join("demo");
    fetch_into(&folder, download::get)?;
    Ok(folder)
}

// Fill `folder` with the pinned commit, downloaded with `get`, unless it holds
// it already. A folder that holds another commit is replaced whole, with what
// was cooked from it.
fn fetch_into(folder: &Path, get: impl FnOnce(&str) -> io::Result<Vec<u8>>) -> io::Result<()> {
    // Held until the folder is whole, so a process that fetches meanwhile
    // waits and then finds it, rather than unpacking over this one.
    let _lock = lock(&folder.with_extension("lock"))?;
    if fetched(folder) {
        return Ok(());
    }
    let url = format!("https://github.com/concinnitygg/demo/archive/{COMMIT}.tar.gz");
    let archive = get(&url)?;
    vendor::unpack(&archive, &url, APP_JSONL, folder, None).map_err(io::Error::other)?;
    std::fs::write(folder.join(MARKER), COMMIT)
}

// Hold the file at `path` locked for as long as the returned file is open,
// waiting for a process that holds it.
fn lock(path: &Path) -> io::Result<File> {
    let at = |e: io::Error| io::Error::new(e.kind(), format!("{}: {e}", path.display()));
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(at)?;
    }
    let file = File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path)
        .map_err(at)?;
    file.lock().map_err(at)?;
    Ok(file)
}

fn fetched(folder: &Path) -> bool {
    std::fs::read_to_string(folder.join(MARKER)).is_ok_and(|commit| commit == COMMIT)
        && folder.join(APP_JSONL).is_file()
}

#[cfg(test)]
mod tests {
    use concinnity_testing::TempTree;

    use super::*;

    // The archive GitHub serves for a commit: the repository under one folder.
    fn archive_of(members: &[(&str, &[u8])]) -> Vec<u8> {
        let gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        let mut builder = tar::Builder::new(gz);
        for (name, bytes) in members {
            let mut header = tar::Header::new_gnu();
            header.set_size(bytes.len() as u64);
            header.set_mode(0o644);
            builder
                .append_data(&mut header, format!("demo-{COMMIT}/{name}"), *bytes)
                .unwrap();
        }
        builder.into_inner().unwrap().finish().unwrap()
    }

    #[test]
    fn the_pinned_commit_is_downloaded_once() {
        let dir = TempTree::new();
        let folder = dir.join("concinnity/demo");
        let mut asked = Vec::new();
        fetch_into(&folder, |url| {
            asked.push(url.to_string());
            Ok(archive_of(&[(APP_JSONL, b"app"), (".gitignore", b"")]))
        })
        .unwrap();
        assert_eq!(
            asked,
            [format!(
                "https://github.com/concinnitygg/demo/archive/{COMMIT}.tar.gz"
            )]
        );
        assert_eq!(std::fs::read(folder.join(APP_JSONL)).unwrap(), b"app");

        fetch_into(&folder, |_| Err(io::Error::other("fetched again"))).unwrap();
    }

    #[test]
    fn a_folder_holding_another_commit_is_replaced() {
        let dir = TempTree::new();
        dir.write("demo/app.jsonl", b"old");
        dir.write("demo/.commit", b"0000");
        dir.write("demo/data/0", b"cooked from the old one");
        let folder = dir.join("demo");
        fetch_into(&folder, |_| Ok(archive_of(&[(APP_JSONL, b"new")]))).unwrap();
        assert_eq!(std::fs::read(folder.join(APP_JSONL)).unwrap(), b"new");
        assert!(!folder.join("data").exists());
        assert!(fetched(&folder));
    }

    #[test]
    fn a_fetch_waits_for_one_under_way_and_then_finds_its_demo() {
        let dir = TempTree::new();
        let folder = dir.join("demo");
        let held = lock(&folder.with_extension("lock")).unwrap();
        let (asked, asks) = std::sync::mpsc::channel();
        let waiting = std::thread::spawn(move || {
            fetch_into(&folder, |_| {
                asked.send(()).unwrap();
                Err(io::Error::other("fetched again"))
            })
        });
        let waited = asks.recv_timeout(std::time::Duration::from_millis(100));
        assert!(
            waited.is_err(),
            "it downloaded while another fetch held the lock"
        );

        dir.write("demo/app.jsonl", b"app");
        dir.write("demo/.commit", COMMIT.as_bytes());
        drop(held);
        waiting.join().unwrap().unwrap();
    }

    #[test]
    fn a_failed_download_or_an_archive_without_the_application_leaves_no_demo() {
        let dir = TempTree::new();
        let folder = dir.join("demo");
        let offline = fetch_into(&folder, |_| Err(io::Error::other("offline"))).unwrap_err();
        assert_eq!(offline.to_string(), "offline");
        let empty = fetch_into(&folder, |_| Ok(archive_of(&[("README.md", b"")]))).unwrap_err();
        assert!(
            empty.to_string().contains("contains no app.jsonl"),
            "{empty}"
        );
        assert!(!fetched(&folder));
    }
}
