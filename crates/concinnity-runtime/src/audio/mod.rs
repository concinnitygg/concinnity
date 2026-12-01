//! The kira adapter behind the engine's audio: the [`AudioOut`] a world's
//! `AudioSystem` plays through, its background decode thread, and authored
//! attenuation mapped onto kira's spatial tracks. kira (and its cpal /
//! symphonia dependencies) is confined to this module.
//!
//! [`AudioOut`]: concinnity_engine::audio::out::AudioOut

// The background decode worker thread.
mod decode;
// The kira-backed mixer.
mod out;
// Authored attenuation mapped onto kira's spatial parameters.
mod rolloff;
// The page events that are user gestures, which resume the browser's output.
#[cfg(any(test, all(target_family = "wasm", target_os = "unknown")))]
mod gesture;
// The browser's output, resumed by a user gesture.
#[cfg(all(target_family = "wasm", target_os = "unknown"))]
mod web;

pub(crate) use out::open;
