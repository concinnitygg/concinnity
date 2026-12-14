//! The demo: the application in the concinnitygg/demo repository, downloaded
//! at the commit this build is pinned to and kept in the tool's per-user
//! folder, where a session opens it as it does any project. Its preview image
//! is fetched alone, so it shows before the demo is downloaded.

use std::io;
use std::path::{Path, PathBuf};

use concinnity_cook::authoring::world::{APP_JSONL, declared_app_preview};

use crate::status::{DownloadLines, Reporter};
use crate::{download, per_user, vendor};

/// The commit of the demo this build plays.
const COMMIT: &str = "cb535b0ed9c68f1de36f204d14c5cc52d633f6a4";

// The file in the demo's folder that names the commit the folder holds.
const MARKER: &str = ".commit";

// The folder in the tool's folder that keeps the pinned commit's preview.
const PREVIEWS: &str = "demo-preview";

// The bytes every PNG starts with.
const PNG_SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";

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

// Fill `folder` with the pinned commit, downloaded with `get`, unless it holds
// it already. A folder that holds another commit is replaced whole, with what
// was cooked from it.
fn fetch_into(folder: &Path, get: impl FnOnce(&str) -> io::Result<Vec<u8>>) -> io::Result<()> {
    // Held until the folder is whole, so a process that fetches meanwhile
    // waits and then finds it, rather than unpacking over this one.
    let _lock = vendor::lock(&folder.with_extension("lock"))?;
    if fetched(folder) {
        return Ok(());
    }
    let url = format!("https://github.com/concinnitygg/demo/archive/{COMMIT}.tar.gz");
    let archive = get(&url)?;
    vendor::unpack(&archive, &url, APP_JSONL, folder, None).map_err(io::Error::other)?;
    std::fs::write(folder.join(MARKER), COMMIT)
}

fn fetched(folder: &Path) -> bool {
    std::fs::read_to_string(folder.join(MARKER)).is_ok_and(|commit| commit == COMMIT)
        && folder.join(APP_JSONL).is_file()
}

/// The demo's preview image, a PNG, or `None` when the demo names none.
pub(crate) type Preview = fn() -> io::Result<Option<Vec<u8>>>;

/// The preview image the demo's `AppConfig` names, read from the demo's
/// folder when it holds the pinned commit and downloaded alone otherwise.
/// The image is kept, so it is fetched once per pinned commit.
///
/// # Errors
///
/// When this machine has no per-user directory, a download fails, or the
/// demo names a preview that is not a PNG in it.
pub(crate) fn preview() -> io::Result<Option<Vec<u8>>> {
    let tool = per_user::folder()?;
    preview_in(&tool.join("demo"), &tool.join(PREVIEWS), download::get)
}

// The preview kept in `kept`, else the one the demo in `folder` names, else
// the one the pinned commit names, downloaded with `get`.
fn preview_in(
    folder: &Path,
    kept: &Path,
    get: impl Fn(&str) -> io::Result<Vec<u8>>,
) -> io::Result<Option<Vec<u8>>> {
    // Held until the preview is kept, so a process that asks meanwhile waits
    // and then finds it, rather than clearing it while it is written.
    let _lock = vendor::lock(&kept.with_extension("lock"))?;
    let kept_png = kept.join(format!("{COMMIT}.png"));
    if let Ok(png) = std::fs::read(&kept_png) {
        return Ok(Some(png));
    }
    let local = fetched(folder);
    let read = |file: &str| {
        if local {
            std::fs::read(folder.join(file))
        } else {
            get(&raw_url(file))
        }
    };
    let app = read(APP_JSONL)?;
    let Some(file) = declared_app_preview(&String::from_utf8_lossy(&app)) else {
        return Ok(None);
    };
    if !in_repository(&file) {
        return Err(invalid(format!(
            "the demo's preview {file} is not a file in it"
        )));
    }
    let png = read(&file)?;
    if !png.starts_with(PNG_SIGNATURE) {
        return Err(invalid(format!("the demo's preview {file} is not a PNG")));
    }
    per_user::write_private(&kept_png, &png)?;
    forget_other_previews(kept, &kept_png)?;
    Ok(Some(png))
}

// Remove every preview in `kept` but `current`, so only the pinned commit's
// is kept.
fn forget_other_previews(kept: &Path, current: &Path) -> io::Result<()> {
    for entry in std::fs::read_dir(kept)? {
        let path = entry?.path();
        if path != current && path.extension().is_some_and(|ext| ext == "png") {
            std::fs::remove_file(path)?;
        }
    }
    Ok(())
}

fn invalid(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

// Whether `file` names a file inside the repository by a plain relative path.
fn in_repository(file: &str) -> bool {
    file.split('/')
        .all(|part| !matches!(part, "" | "." | "..") && !part.contains(['\\', ':']))
}

// Where the pinned commit's `file` is served alone.
fn raw_url(file: &str) -> String {
    let mut path = String::new();
    for byte in file.bytes() {
        if byte.is_ascii_alphanumeric() || b"-._~/".contains(&byte) {
            path.push(char::from(byte));
        } else {
            const HEX: &[u8; 16] = b"0123456789ABCDEF";
            path.push('%');
            path.push(char::from(HEX[usize::from(byte >> 4)]));
            path.push(char::from(HEX[usize::from(byte & 0xF)]));
        }
    }
    format!("https://raw.githubusercontent.com/concinnitygg/demo/{COMMIT}/{path}")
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

    // What a preview test serves as a PNG; only its signature is read.
    const PNG: &[u8] = b"\x89PNG\r\n\x1a\nrest";

    fn app_with_preview(file: &str) -> Vec<u8> {
        format!("[\"AppConfig\",{{\"name\":\"Demo\",\"preview\":\"{file}\"}}]\n").into_bytes()
    }

    fn base() -> String {
        format!("https://raw.githubusercontent.com/concinnitygg/demo/{COMMIT}/")
    }

    #[test]
    fn the_preview_is_downloaded_alone_and_kept() {
        let dir = TempTree::new();
        let (folder, kept) = (dir.join("demo"), dir.join("demo-preview"));
        dir.write("demo-preview/0000.png", PNG);
        dir.write("demo-preview/notes.txt", b"not a preview");
        let asked = std::cell::RefCell::new(Vec::new());
        let png = preview_in(&folder, &kept, |url| {
            asked.borrow_mut().push(url.to_string());
            match url.strip_prefix(&base()) {
                Some(APP_JSONL) => Ok(app_with_preview("art/the preview.png")),
                Some("art/the%20preview.png") => Ok(PNG.to_vec()),
                _ => Err(io::Error::other("not found")),
            }
        })
        .unwrap();
        assert_eq!(png.as_deref(), Some(PNG));
        assert_eq!(asked.borrow().len(), 2);
        assert!(!folder.exists(), "the demo itself was downloaded");
        assert!(
            !kept.join("0000.png").exists(),
            "another commit's preview was kept"
        );
        assert!(
            kept.join("notes.txt").exists(),
            "a file that is no preview went"
        );

        let again = preview_in(&folder, &kept, |_| Err(io::Error::other("fetched again")));
        assert_eq!(again.unwrap().as_deref(), Some(PNG));
    }

    #[test]
    fn a_downloaded_demo_gives_its_own_preview() {
        let dir = TempTree::new();
        dir.write("demo/app.jsonl", app_with_preview("preview.png"));
        dir.write("demo/preview.png", PNG);
        dir.write("demo/.commit", COMMIT.as_bytes());
        let png = preview_in(&dir.join("demo"), &dir.join("kept"), |_| {
            Err(io::Error::other("offline"))
        });
        assert_eq!(png.unwrap().as_deref(), Some(PNG));
    }

    #[test]
    fn a_demo_without_a_preview_has_none() {
        let dir = TempTree::new();
        let png = preview_in(&dir.join("demo"), &dir.join("kept"), |_| {
            Ok(b"[\"AppConfig\",{\"name\":\"Demo\"}]\n".to_vec())
        });
        assert_eq!(png.unwrap(), None);
    }

    #[test]
    fn a_preview_that_leaves_the_demo_or_is_not_a_png_is_refused() {
        let dir = TempTree::new();
        for file in [
            "../secret.png",
            "/etc/preview.png",
            "art//p.png",
            "C:\\\\p.png",
        ] {
            let refused = preview_in(&dir.join("demo"), &dir.join("kept"), |url| {
                assert!(url.ends_with(APP_JSONL), "{url} was fetched");
                Ok(app_with_preview(file))
            })
            .unwrap_err();
            assert!(
                refused.to_string().contains("is not a file in it"),
                "{refused}"
            );
        }
        let text = preview_in(&dir.join("demo"), &dir.join("kept"), |url| {
            Ok(if url.ends_with(APP_JSONL) {
                app_with_preview("p.png")
            } else {
                b"<html>".to_vec()
            })
        })
        .unwrap_err();
        assert!(text.to_string().contains("is not a PNG"), "{text}");
        assert!(!dir.join("kept").exists());
    }
}
