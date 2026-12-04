//! The browser's audio output: kira's mixer through cpal's Web Audio stream.
//! A browser starts an audio context suspended until the page has had a user
//! gesture, so every click, key press or tap on the page resumes it while it
//! is suspended or interrupted.

#[cfg(target_feature = "atomics")]
compile_error!("the browser's audio output runs only in a build without threads");

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use kira::backend::{Backend, Renderer};
use wasm_bindgen::JsCast;
use wasm_bindgen::closure::Closure;
use web_sys::{AudioContext, AudioContextState, EventTarget, KeyboardEvent, PointerEvent};

use super::gesture::{self, GESTURES};

/// The browser's audio output for kira.
pub(crate) struct WebBackend {
    state: State,
}

// SAFETY: a browser build without threads (the module refuses one with them)
// runs on one thread, so the Web Audio objects this holds never cross threads.
unsafe impl Send for WebBackend {}

enum State {
    Ready {
        device: cpal::Device,
        config: cpal::StreamConfig,
    },
    // The listeners go before the stream, whose drop closes the context.
    Playing {
        _resume: ResumeOnGesture,
        _stream: cpal::Stream,
    },
}

/// Why the browser's audio output did not start.
pub(crate) struct OutputError(String);

impl std::fmt::Debug for OutputError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl<E: std::fmt::Display> From<E> for OutputError {
    fn from(e: E) -> Self {
        Self(e.to_string())
    }
}

impl Backend for WebBackend {
    type Settings = ();
    type Error = OutputError;

    fn setup((): (), _internal_buffer_size: usize) -> Result<(Self, u32), OutputError> {
        let device = cpal::default_host()
            .default_output_device()
            .ok_or("the browser offers no audio output")?;
        let config = device.default_output_config()?.config();
        let sample_rate = config.sample_rate;
        Ok((
            Self {
                state: State::Ready { device, config },
            },
            sample_rate,
        ))
    }

    fn start(&mut self, mut renderer: Renderer) -> Result<(), OutputError> {
        let State::Ready { device, config } = &self.state else {
            return Err("the audio output was started twice".into());
        };
        let (device, config) = (device.clone(), *config);
        let channels = config.channels;
        let stream = device.build_output_stream(
            config,
            move |data: &mut [f32], _| {
                renderer.on_start_processing();
                renderer.process(data, channels);
            },
            |e| tracing::warn!("audio: the browser's output failed: {e}"),
            None,
        )?;
        stream.play()?;
        let cpal::platform::StreamInner::WebAudio(web) = stream.as_inner();
        let resume = ResumeOnGesture::listen(web.audio_context().clone());
        self.state = State::Playing {
            _resume: resume,
            _stream: stream,
        };
        Ok(())
    }
}

// Listeners on the page that resume a suspended audio context from a user
// gesture, removed when dropped.
struct ResumeOnGesture {
    target: Option<EventTarget>,
    handler: Closure<dyn FnMut(web_sys::Event)>,
}

impl ResumeOnGesture {
    fn listen(context: AudioContext) -> Self {
        let handler: Closure<dyn FnMut(web_sys::Event)> = Closure::new(move |event| {
            // Safari's "interrupted" is neither running nor closed, and also
            // waits for a gesture.
            let waiting = !matches!(
                context.state(),
                AudioContextState::Running | AudioContextState::Closed
            );
            if !waiting || !activates(&event) {
                return;
            }
            match context.resume() {
                Ok(resumed) => js_sys::futures::spawn_local(async move {
                    if let Err(e) = js_sys::futures::JsFuture::from(resumed).await {
                        tracing::debug!("audio: the browser kept its output suspended: {e:?}");
                    }
                }),
                Err(e) => tracing::debug!("audio: could not resume the browser's output: {e:?}"),
            }
        });
        let target = web_sys::window().map(EventTarget::from);
        if let Some(target) = &target {
            for kind in GESTURES {
                // Capturing, so a listener that stops the event cannot hide it.
                let added = target.add_event_listener_with_callback_and_bool(
                    kind,
                    handler.as_ref().unchecked_ref(),
                    true,
                );
                if let Err(e) = added {
                    tracing::warn!("audio: could not listen for {kind}: {e:?}");
                }
            }
        }
        Self { target, handler }
    }
}

impl Drop for ResumeOnGesture {
    fn drop(&mut self) {
        let Some(target) = &self.target else {
            return;
        };
        for kind in GESTURES {
            let removed = target.remove_event_listener_with_callback_and_bool(
                kind,
                self.handler.as_ref().unchecked_ref(),
                true,
            );
            if let Err(e) = removed {
                tracing::debug!("audio: could not stop listening for {kind}: {e:?}");
            }
        }
    }
}

// Whether `event` is a user gesture the browser lets resume audio.
fn activates(event: &web_sys::Event) -> bool {
    let pointer = event
        .dyn_ref::<PointerEvent>()
        .map(PointerEvent::pointer_type);
    let key = event.dyn_ref::<KeyboardEvent>().map(KeyboardEvent::key);
    gesture::activates(&event.type_(), pointer.as_deref(), key.as_deref())
}
