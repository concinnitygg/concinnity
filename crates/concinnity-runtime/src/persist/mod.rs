//! The stores behind the engine's persistence seams: settings, story saves and
//! behavior state as records on a shelf, which is files under the host's state
//! tree written off the sim thread, a browser page's local storage, or a
//! preview session's memory.

pub(crate) mod behavior;
#[cfg(any(test, all(target_family = "wasm", target_os = "unknown")))]
mod local;
pub(crate) mod place;
pub(crate) mod settings;
mod shelf;
pub(crate) mod story;
