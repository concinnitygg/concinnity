use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// What both sides must share to play together.
#[derive(Clone, Debug)]
pub struct Version {
    /// The engine release each side runs.
    pub engine: EngineVersion,
    /// The app each side runs.
    pub app: AppFingerprint,
}

/// A digest of the app's content. It must leave out anything that differs
/// between platforms, such as compiled shaders.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppFingerprint(pub [u8; 32]);

/// The engine's version, such as `0.22.0`: 1 to 64 visible ASCII characters.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String")]
pub struct EngineVersion(String);

/// Text that cannot be an engine version.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
#[error(
    "an engine version is 1 to {} visible ASCII characters",
    EngineVersion::MAX_BYTES
)]
pub struct InvalidEngineVersion;

impl EngineVersion {
    pub(crate) const MAX_BYTES: usize = 64;
}

impl TryFrom<String> for EngineVersion {
    type Error = InvalidEngineVersion;

    fn try_from(text: String) -> Result<Self, InvalidEngineVersion> {
        let fits = (1..=Self::MAX_BYTES).contains(&text.len());
        if fits && text.bytes().all(|b| b.is_ascii_graphic()) {
            Ok(Self(text))
        } else {
            Err(InvalidEngineVersion)
        }
    }
}

impl fmt::Display for EngineVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_engine_version_is_short_visible_ascii() {
        let is_valid = |text: &str| EngineVersion::try_from(text.to_string()).is_ok();
        assert!(is_valid("0.22.0-rc.1+abc"));
        assert!(is_valid(&"1".repeat(64)));
        assert!(!is_valid(&"1".repeat(65)));
        assert!(!is_valid(""));
        assert!(!is_valid("0.22.0\n"));
        assert!(!is_valid("0.22.\u{e9}"));
    }
}
