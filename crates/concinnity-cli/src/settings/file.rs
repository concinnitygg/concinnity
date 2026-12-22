//! The person's settings file, in the tool's per-user folder.

use std::io;
use std::path::{Path, PathBuf};

use super::ToolSettings;

/// The name of a settings file, the person's or a project's.
pub(crate) const FILE: &str = concinnity_host::store::source::TOOL_SETTINGS_FILE;

// What an earlier version called the person's file: read while there is no
// `FILE` beside it, and never written.
const EARLIER_FILE: &str = "config.json";

/// Where the settings are kept: the file `named` on the command line, else the
/// person's own, `None` when this machine has no per-user directory.
pub(crate) fn kept_at(named: Option<&Path>) -> Option<PathBuf> {
    named
        .map(Path::to_path_buf)
        .or_else(|| crate::per_user::dir().map(|dir| dir.join(FILE)))
}

impl ToolSettings {
    /// The settings in the file `named` on the command line, which has to be
    /// there, else the person's own, or the defaults when there are none.
    ///
    /// # Errors
    ///
    /// When the file cannot be read or does not hold settings.
    pub(crate) fn load(named: Option<&Path>) -> io::Result<Self> {
        match (named, crate::per_user::dir()) {
            (Some(path), _) => Self::load_named(path),
            (None, Some(dir)) => Self::load_in(&dir),
            (None, None) => Ok(Self::default()),
        }
    }

    // The settings in `dir`, or the defaults when it holds no file of them.
    pub(super) fn load_in(dir: &Path) -> io::Result<Self> {
        for name in [FILE, EARLIER_FILE] {
            let path = dir.join(name);
            if path.try_exists().map_err(|e| at(&path, &e))? {
                return Self::load_named(&path);
            }
        }
        Ok(Self::default())
    }

    /// The settings in the file at `path`, which has to be there.
    ///
    /// # Errors
    ///
    /// When the file cannot be read or does not hold settings.
    pub(crate) fn load_named(path: &Path) -> io::Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| at(path, &e))?;
        let mut settings: Self = serde_json::from_str(&text).map_err(|e| at(path, &e))?;
        settings.adopt_earlier();
        // A project's alone to set, so one here is ignored, whatever it holds.
        settings.assets_dir = None;
        Ok(settings)
    }

    /// Keep these settings in the file at `path`, or the one it links to.
    ///
    /// # Errors
    ///
    /// When the file cannot be written.
    pub(crate) fn save(&self, path: &Path) -> io::Result<()> {
        let mut text = serde_json::to_string_pretty(self).map_err(io::Error::other)?;
        text.push('\n');
        crate::per_user::write_private(&linked(path), text.as_bytes()).map_err(|e| at(path, &e))
    }
}

// Where `path` leads, so a file written there leaves a link to it in place.
pub(super) fn linked(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

pub(super) fn at(path: &Path, e: &dyn std::fmt::Display) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("{}: {e}", path.display()),
    )
}
