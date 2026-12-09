// Audio mix-bus schema shared by the audio asset types.

use crate::components::Vocabulary;

/// A mix bus grouping related sounds under one user volume.
///
/// Every sound routes through one of three buses under the master output:
/// `music` for looping tracks, `sfx` for effects and positional emitters, and
/// `voice` for dialogue. Each bus has its own volume in the settings menu.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
    Vocabulary,
    crate::blob::BlobForm,
)]
#[serde(rename_all = "lowercase")]
pub enum AudioBus {
    /// Looping music tracks.
    #[vocab("music")]
    Music,
    /// Sound effects and positional emitters.
    #[vocab("sfx")]
    Sfx,
    /// Dialogue and narration.
    #[vocab("voice")]
    Voice,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bus_names_parse_lowercase() {
        for (name, bus) in [
            ("\"music\"", AudioBus::Music),
            ("\"sfx\"", AudioBus::Sfx),
            ("\"voice\"", AudioBus::Voice),
        ] {
            let parsed: AudioBus = serde_json::from_str(name).unwrap();
            assert_eq!(parsed, bus);
            assert_eq!(serde_json::to_string(&bus).unwrap(), name);
        }
    }
}
