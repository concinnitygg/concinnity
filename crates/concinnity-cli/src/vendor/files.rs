//! The small file moves every install shares.

use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};

use super::{Context, Result};

/// Put `built` at `payload`, which only exists once the copy is whole.
///
/// # Errors
///
/// When the copy or the move into place fails.
pub(crate) fn install(built: &Path, payload: &Path) -> Result {
    if let Some(parent) = payload.parent() {
        fs::create_dir_all(parent).context(parent.display())?;
    }
    let mut incoming = payload.as_os_str().to_owned();
    incoming.push(".incoming");
    fs::copy(built, &incoming).context(format!("copy {}", built.display()))?;
    fs::rename(&incoming, payload).context(payload.display())
}

/// Write `bytes` to `path` whole: beside it first, then moved into place, so a
/// reader sees the old file or the new one.
///
/// # Errors
///
/// When the write or the move into place fails.
pub(crate) fn write_whole(path: &Path, bytes: &[u8]) -> Result {
    let mut incoming = path.as_os_str().to_owned();
    incoming.push(".incoming");
    fs::write(&incoming, bytes).context(path.display())?;
    fs::rename(&incoming, path).context(path.display())
}

/// Hold the file at `path` locked for as long as the returned file is open,
/// waiting for another thread or process that holds it.
///
/// # Errors
///
/// When the file cannot be made or locked.
pub(crate) fn lock(path: &Path) -> io::Result<File> {
    let at = |e: io::Error| io::Error::new(e.kind(), format!("{}: {e}", path.display()));
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(at)?;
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

/// Remove `dir` if it is there, ignoring what was not.
pub(crate) fn remove_dir_quietly(dir: &Path) {
    let _removed = fs::remove_dir_all(dir);
}

/// Where an install is assembled before it replaces `target` whole.
pub(crate) fn staging_dir(target: &Path) -> PathBuf {
    let name = target.file_name().unwrap_or_default().to_string_lossy();
    target.with_file_name(format!(".{name}.incoming"))
}

/// The last component of `path`, for messages.
pub(crate) fn file_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staging_sits_beside_the_target() {
        assert_eq!(
            staging_dir(Path::new("/vendor/dxc-1.9.2607-linux-x86_64")),
            Path::new("/vendor/.dxc-1.9.2607-linux-x86_64.incoming")
        );
    }

    #[test]
    fn install_creates_the_payload_directory() {
        let dir = tempfile::tempdir().unwrap();
        let built = dir.path().join("built.dll");
        fs::write(&built, b"dll").unwrap();
        let payload = dir.path().join("sdk/bin/out.dll");
        install(&built, &payload).unwrap();
        assert_eq!(fs::read(&payload).unwrap(), b"dll");
        assert!(!dir.path().join("sdk/bin/out.dll.incoming").exists());
    }
}
