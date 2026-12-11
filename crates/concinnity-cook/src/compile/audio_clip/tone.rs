// A tone synthesized into a 16-bit mono WAV, the payload a source file would
// otherwise supply.

use crate::compile::CompileError;
use concinnity_core::math::{SaturatingFrom, narrow_f32};
use concinnity_engine::components::{Tone, Waveform};

const SAMPLE_RATE: u32 = 44_100;
// Headroom under full scale, so a square wave at unit gain does not clip.
const PEAK: f32 = 0.5;
const AUDIBLE_HZ: core::ops::RangeInclusive<f32> = 20.0..=20_000.0;
const LONGEST_SECONDS: f32 = 10.0;

// The WAV file `tone` describes.
pub(super) fn wav(tone: &Tone) -> Result<Vec<u8>, CompileError> {
    if !AUDIBLE_HZ.contains(&tone.frequency_hz) {
        return Err(CompileError::Invalid(format!(
            "AudioClip: tone frequency_hz {} is outside {}..={} Hz",
            tone.frequency_hz,
            AUDIBLE_HZ.start(),
            AUDIBLE_HZ.end()
        )));
    }
    if !(tone.seconds > 0.0 && tone.seconds <= LONGEST_SECONDS) {
        return Err(CompileError::Invalid(format!(
            "AudioClip: tone seconds {} must be above 0 and at most {LONGEST_SECONDS}",
            tone.seconds
        )));
    }
    let samples = samples(tone);
    let data_len = u32::saturating_from(samples.len() * 2);
    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    out.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    Ok(out)
}

// The tone's samples, each wave value scaled by the fade envelope.
fn samples(tone: &Tone) -> Vec<i16> {
    let rate = SAMPLE_RATE as f32;
    let count = usize::saturating_from((tone.seconds * rate).round()).max(1);
    let fade = (tone.fade_seconds.max(0.0) * rate).min(count as f32 / 2.0);
    (0..count)
        .map(|i| {
            let phase = phase(i, tone.frequency_hz);
            let from_edge = i.min(count - 1 - i) as f32;
            let envelope = if fade > 0.0 {
                (from_edge / fade).min(1.0)
            } else {
                1.0
            };
            let value = wave(tone.waveform, phase) * envelope * PEAK;
            i16::saturating_from(value * f32::from(i16::MAX))
        })
        .collect()
}

// How far sample `i` sits into its wave's period, in 0..1. Computed in f64 so
// a long, high tone keeps its pitch to the last sample.
fn phase(i: usize, frequency_hz: f32) -> f32 {
    narrow_f32((i as f64 * f64::from(frequency_hz) / f64::from(SAMPLE_RATE)).fract())
}

// One wave's value in -1..=1 at `phase`, a fraction of its period.
fn wave(waveform: Waveform, phase: f32) -> f32 {
    match waveform {
        Waveform::Sine => (phase * core::f32::consts::TAU).sin(),
        Waveform::Square => {
            if phase < 0.5 {
                1.0
            } else {
                -1.0
            }
        }
        Waveform::Triangle => 4.0 * (phase - 0.5).abs() - 1.0,
        Waveform::Sawtooth => 2.0 * phase - 1.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_long_high_tone_keeps_its_phase_to_the_last_sample() {
        let last = 10 * SAMPLE_RATE as usize - 1;
        let exact = (last as u64 * 20_000 % u64::from(SAMPLE_RATE)) as f32 / SAMPLE_RATE as f32;
        assert!((phase(last, 20_000.0) - exact).abs() < 1e-4);
    }

    fn tone(waveform: Waveform) -> Tone {
        Tone {
            frequency_hz: 441.0,
            seconds: 0.1,
            waveform,
            fade_seconds: 0.01,
        }
    }

    #[test]
    fn the_file_holds_one_sample_per_tick_of_its_length() {
        let bytes = wav(&tone(Waveform::Square)).unwrap();
        assert_eq!(&bytes[..4], b"RIFF");
        assert_eq!(&bytes[8..16], b"WAVEfmt ");
        let data_len = u32::from_le_bytes(bytes[40..44].try_into().unwrap());
        assert_eq!(data_len, 4410 * 2);
        assert_eq!(bytes.len(), 44 + 4410 * 2);
    }

    // The fade starts and ends the tone at silence, and the body reaches the
    // peak, so the clip neither clicks nor clips.
    #[test]
    fn the_envelope_fades_both_ends_and_peaks_in_between() {
        let samples = samples(&tone(Waveform::Square));
        assert_eq!(samples[0], 0);
        assert_eq!(*samples.last().unwrap(), 0);
        let loudest = samples.iter().map(|s| s.unsigned_abs()).max().unwrap();
        assert_eq!(f32::from(loudest), (f32::from(i16::MAX) * PEAK).trunc());
    }

    #[test]
    fn each_waveform_spans_its_range_over_a_period() {
        for (waveform, at_quarter) in [
            (Waveform::Sine, 1.0),
            (Waveform::Square, 1.0),
            (Waveform::Triangle, 0.0),
            (Waveform::Sawtooth, -0.5),
        ] {
            assert!(
                (wave(waveform, 0.25) - at_quarter).abs() < 1e-5,
                "{waveform:?}"
            );
            for i in 0..100 {
                let v = wave(waveform, i as f32 / 100.0);
                assert!((-1.0..=1.0).contains(&v), "{waveform:?} {v}");
            }
        }
    }

    #[test]
    fn an_inaudible_or_empty_tone_is_refused() {
        let mut low = tone(Waveform::Sine);
        low.frequency_hz = 5.0;
        assert!(wav(&low).is_err());
        let mut empty = tone(Waveform::Sine);
        empty.seconds = 0.0;
        assert!(wav(&empty).is_err());
    }
}
