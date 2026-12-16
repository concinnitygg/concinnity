// Native AppKit windowing, input, and display-mode switching for every macOS
// backend (Metal, and Vulkan through `vulkan/window/appkit.rs`). Works through
// `NSView` so each backend picks its own view. Counterpart of `win32`.

pub(crate) mod chrome;
pub(crate) mod clipboard;
pub(crate) mod display_mode;
pub(crate) mod input;
pub(crate) mod window;
pub(crate) mod window_delegate;
mod window_mode;

pub(crate) use window::{AppKitWindow, AppKitWindowParts};
