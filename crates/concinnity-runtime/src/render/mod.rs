//! The graphics driver: `GraphicsSystem`, the load threads and payload sources
//! behind the engine's streaming pools, and the standalone loading and
//! startup-error windows. The
//! decisions they act on live in `concinnity_engine::settings` and
//! `concinnity_engine::render`.

// The bundled glyph atlas baked into the binary: the face the startup error
// screen draws with, and the fallback for a world whose labels name no Font.
pub(crate) mod builtin_font;
// The standalone startup-error window, shown when a fatal startup failure
// happens before any world exists.
pub(crate) mod error_screen;
// The window a world is prepared in, handed to the world once it is ready.
pub(crate) mod loading_window;
// The window both screens draw in.
pub(crate) mod screen_window;
pub(crate) mod streaming;
pub(crate) mod system;
