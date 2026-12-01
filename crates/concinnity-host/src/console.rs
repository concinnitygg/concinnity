//! The browser console, where a page's diagnostics go: a WebAssembly build in a
//! browser has no stdout or stderr.

use web_sys::wasm_bindgen::JsValue;

/// How a console line is reported, which sets how the browser styles and
/// filters it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// A failure.
    Error,
    /// Something that may be wrong.
    Warn,
    /// Ordinary progress.
    Info,
    /// Detail for whoever is tracing a problem.
    Debug,
}

/// Write `text` to the browser console at `level`.
pub fn write(level: Level, text: &str) {
    let text = JsValue::from_str(text);
    match level {
        Level::Error => web_sys::console::error_1(&text),
        Level::Warn => web_sys::console::warn_1(&text),
        Level::Info => web_sys::console::info_1(&text),
        Level::Debug => web_sys::console::debug_1(&text),
    }
}
