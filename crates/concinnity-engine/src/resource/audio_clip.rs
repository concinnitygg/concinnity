// Baked audio-clip schema.

use crate::ecs::PayloadLocator;
use alloc::string::String;

/// A baked audio clip: the sound an [`AudioEmitter`](#audioemitter) plays.
///
/// The build reads the `source` file (any format the engine can decode:
/// `.ogg`, `.wav`, `.flac`, `.mp3`) and packs it into the world. A clip with
/// a `tone` instead has the build synthesize it, a short beep needing no file:
///
/// ```json
/// ["AudioClip", {"$id": "beep", "tone": {"frequency_hz": 660, "seconds": 0.06}}]
/// ```
///
/// An `AudioClip` is inert on its own: reference it from an
/// [`AudioEmitter`](#audioemitter)'s `clip` field to place the sound in the world.
///
/// ```rust
/// # use concinnity_engine::components::AudioClip;
/// AudioClip {
///     source: "audio/fire_crackle.ogg".into(),
///     ..Default::default()
/// };
/// ```
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, crate::ecs::AssetFields)]
#[serde(default)]
#[derive(Default)]
pub struct AudioClip {
    /// Path to the source audio file. Leave it empty for a `tone`.
    #[asset(file)]
    pub source: String,
    /// A tone the build synthesizes in place of a `source` file.
    pub tone: Option<Tone>,
    /// Injected at load time from the compiled blob payload.
    #[serde(skip)]
    pub locator: Option<PayloadLocator>,
}

/// A tone an [`AudioClip`](#audioclip) is synthesized as: one pitch, held for
/// a moment, faded in and out so it starts and stops without a click.
#[derive(
    Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize, crate::ecs::AssetFields,
)]
#[serde(default)]
pub struct Tone {
    /// Pitch in hertz (440 is concert A).
    pub frequency_hz: f32,
    /// Length in seconds, fades included.
    pub seconds: f32,
    /// The wave's shape, from the pure `sine` to the buzzy `square`.
    pub waveform: Waveform,
    /// Seconds the tone takes to fade in, and again to fade out.
    pub fade_seconds: f32,
}

impl Default for Tone {
    fn default() -> Self {
        Self {
            frequency_hz: 880.0,
            seconds: 0.1,
            waveform: Waveform::Square,
            fade_seconds: 0.005,
        }
    }
}

/// The shape of a [Tone](#tone)'s wave.
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    Default,
    serde::Serialize,
    serde::Deserialize,
    crate::components::Vocabulary,
)]
#[serde(rename_all = "lowercase")]
pub enum Waveform {
    /// A pure, soft tone.
    #[vocab("sine")]
    Sine,
    /// A hollow, classic arcade beep.
    #[default]
    #[vocab("square")]
    Square,
    /// Between the two: softer than a square, brighter than a sine.
    #[vocab("triangle")]
    Triangle,
    /// A bright, buzzy tone.
    #[vocab("sawtooth")]
    Sawtooth,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_blank_clip_names_no_source() {
        let c = AudioClip::default();
        assert!(c.source.is_empty());
        assert!(c.locator.is_none());
    }

    #[test]
    fn only_the_source_and_tone_are_authored() {
        let c: AudioClip = serde_json::from_str(r#"{"source":"audio/theme.wav"}"#).unwrap();
        assert_eq!(c.source, "audio/theme.wav");
        // Identity and payload location are injected, so neither is authorable
        // nor carried on the wire.
        assert_eq!(
            serde_json::to_string(&c).unwrap(),
            r#"{"source":"audio/theme.wav","tone":null}"#
        );

        let bytes = postcard::to_allocvec(&c).unwrap();
        let back: AudioClip = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(back.source, "audio/theme.wav");
        assert!(back.locator.is_none());
    }

    // A tone fills what it leaves out from the default, a short square beep.
    #[test]
    fn a_tone_defaults_to_a_short_square_beep() {
        let c: AudioClip = serde_json::from_str(r#"{"tone":{"frequency_hz":660}}"#).unwrap();
        let tone = c.tone.expect("a tone");
        assert_eq!(tone.frequency_hz, 660.0);
        assert_eq!(tone.waveform, Waveform::Square);
        assert_eq!(tone.seconds, Tone::default().seconds);
    }
}
