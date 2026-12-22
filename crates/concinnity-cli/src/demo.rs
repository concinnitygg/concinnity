//! The demo: the application in the concinnitygg/demo repository, downloaded
//! at the commit this build is pinned to and kept in the tool's per-user
//! folder, where a session opens it as it does any project. The repository
//! holds the application at its top, so its archive is unpacked into the
//! folder's assets folder, which is where a project's files are read.

use std::io;
use std::path::{Path, PathBuf};

use crate::status::{DownloadLines, Reporter};
use crate::{download, per_user, vendor};

/// The commit of the demo this build plays.
const COMMIT: &str = "cb535b0ed9c68f1de36f204d14c5cc52d633f6a4";

// The demo's application, at the top of the repository's archive.
const APP: &str = "app.jsonl";

// The file in the demo's folder that names the commit the folder holds.
const MARKER: &str = ".commit";

/// Reaches the demo's project folder, fetching it when needed and reporting
/// the download to the reporter.
pub(crate) type Fetch = fn(&Reporter) -> io::Result<PathBuf>;

/// The demo's project folder, downloaded first unless it already holds the
/// pinned commit, reporting the download to `status`.
///
/// # Errors
///
/// When this machine has no per-user directory, the download fails, or the
/// archive does not hold the application.
pub(crate) fn fetch(status: &Reporter) -> io::Result<PathBuf> {
    let folder = per_user::folder()?.join("demo");
    fetch_into(&folder, |url| {
        let mut lines = DownloadLines::start("the demo".to_string(), status);
        let archive = download::get_reporting(url, &mut |received| lines.received(received))?;
        status.running("Unpacking the demo", None);
        Ok(archive)
    })?;
    Ok(folder)
}

// Fill the assets folder of `folder` with the pinned commit, downloaded with
// `get`, unless it holds it already. A folder that holds anything else is
// replaced whole.
fn fetch_into(folder: &Path, get: impl FnOnce(&str) -> io::Result<Vec<u8>>) -> io::Result<()> {
    // Held until the folder is whole, so a process that fetches meanwhile
    // waits and then finds it, rather than unpacking over this one.
    let _lock = vendor::lock(&folder.with_extension("lock"))?;
    if fetched(folder) {
        return Ok(());
    }
    let url = format!("https://github.com/concinnitygg/demo/archive/{COMMIT}.tar.gz");
    let archive = get(&url)?;
    match std::fs::remove_dir_all(folder) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
        _ => {}
    }
    let assets = folder.join(crate::project::ASSETS_DIR);
    vendor::unpack(&archive, &url, APP, &assets, None).map_err(io::Error::other)?;
    std::fs::write(folder.join(MARKER), COMMIT)
}

fn fetched(folder: &Path) -> bool {
    std::fs::read_to_string(folder.join(MARKER)).is_ok_and(|commit| commit == COMMIT)
        && folder.join(crate::project::ASSETS_DIR).join(APP).is_file()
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
            Ok(archive_of(&[(APP, b"app"), (".gitignore", b"")]))
        })
        .unwrap();
        assert_eq!(
            asked,
            [format!(
                "https://github.com/concinnitygg/demo/archive/{COMMIT}.tar.gz"
            )]
        );
        assert_eq!(
            std::fs::read(folder.join("assets/app.jsonl")).unwrap(),
            b"app"
        );
        assert!(!folder.join("app.jsonl").exists());

        fetch_into(&folder, |_| Err(io::Error::other("fetched again"))).unwrap();
    }

    #[test]
    fn a_folder_holding_another_commit_is_replaced() {
        let dir = TempTree::new();
        dir.write("demo/assets/app.jsonl", b"old");
        dir.write("demo/assets/gone.png", b"old");
        dir.write("demo/.commit", b"0000");
        let folder = dir.join("demo");
        fetch_into(&folder, |_| Ok(archive_of(&[(APP, b"new")]))).unwrap();
        assert_eq!(
            std::fs::read(folder.join("assets/app.jsonl")).unwrap(),
            b"new"
        );
        assert!(!folder.join("assets/gone.png").exists());
        assert!(fetched(&folder));
    }

    #[test]
    fn a_fetch_waits_for_one_under_way_and_then_finds_its_demo() {
        let dir = TempTree::new();
        let folder = dir.join("demo");
        let held = vendor::lock(&folder.with_extension("lock")).unwrap();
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

        dir.write("demo/assets/app.jsonl", b"app");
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
