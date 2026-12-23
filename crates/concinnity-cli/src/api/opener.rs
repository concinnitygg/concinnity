//! Handing an address, a page or a folder to the program the system opens it
//! with.

use std::ffi::OsString;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Open `target`, an address or a page, in the default browser.
///
/// # Errors
///
/// When the system's opener does not start.
pub(in crate::api) fn browse(target: OsString) -> io::Result<()> {
    run(browser(target), "The browser")
}

/// Show the folder at `path` in the system's file manager.
///
/// # Errors
///
/// When the system's opener does not start.
pub(in crate::api) fn show_folder(path: &Path) -> io::Result<()> {
    run(file_manager(&plain(path)), "The folder")
}

/// `path` as a person writes it: without the prefix Windows gives a resolved
/// one, which its file manager does not take.
pub(in crate::api) fn plain(path: &Path) -> PathBuf {
    if !cfg!(windows) {
        return path.to_path_buf();
    }
    path.to_str()
        .and_then(unprefixed)
        .map_or_else(|| path.to_path_buf(), PathBuf::from)
}

// `path` without its `\\?\`, or none when it has no such prefix or cannot be
// written without it.
fn unprefixed(path: &str) -> Option<String> {
    let rest = path.strip_prefix(r"\\?\")?;
    if let Some(share) = rest.strip_prefix(r"UNC\") {
        return Some(format!(r"\\{share}"));
    }
    (rest.as_bytes().get(1) == Some(&b':')).then(|| rest.to_string())
}

// Start `opener` without waiting for it, as it may stay with the program it
// starts. A failure it reports later is printed, naming `what` did not open.
fn run(mut opener: Command, what: &'static str) -> io::Result<()> {
    let mut opener = opener
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    std::thread::Builder::new()
        .name("opener".to_string())
        .spawn(move || match opener.wait() {
            // The Windows file manager exits with 1 when it opened the folder.
            Ok(status) if status.success() || (cfg!(windows) && status.code() == Some(1)) => {}
            Ok(status) => eprintln!("{what} did not open ({status})"),
            Err(e) => tracing::debug!("the opener: {e}"),
        })?;
    Ok(())
}

#[cfg(target_os = "macos")]
fn browser(target: OsString) -> Command {
    let mut command = Command::new("open");
    command.arg(target);
    command
}

#[cfg(windows)]
fn browser(target: OsString) -> Command {
    let mut command = Command::new("rundll32");
    command.arg("url.dll,FileProtocolHandler").arg(target);
    command
}

#[cfg(all(unix, not(target_os = "macos")))]
fn browser(target: OsString) -> Command {
    let mut command = Command::new("xdg-open");
    command.arg(target);
    command
}

#[cfg(windows)]
fn file_manager(folder: &Path) -> Command {
    use std::os::windows::process::CommandExt;
    let mut quoted = OsString::from("\"");
    quoted.push(folder);
    quoted.push("\"");
    let mut command = Command::new("explorer");
    // Quoted whatever it holds: a comma would end the path otherwise.
    command.raw_arg(quoted);
    command
}

#[cfg(not(windows))]
fn file_manager(folder: &Path) -> Command {
    browser(folder.as_os_str().to_os_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_resolved_windows_path_reads_as_a_person_writes_it() {
        let plain = |path: &str| unprefixed(path);
        assert_eq!(
            plain(r"\\?\C:\work\arena").as_deref(),
            Some(r"C:\work\arena")
        );
        assert_eq!(plain(r"\\?\UNC\nas\work").as_deref(), Some(r"\\nas\work"));
        assert_eq!(plain(r"\\?\Volume{1}\work"), None);
        assert_eq!(plain(r"C:\work"), None);
    }
}
