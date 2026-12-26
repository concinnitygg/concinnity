//! The window a backend renders into, as the settings menu sees it.
//!
//! The close request and the input sampled from the window, the window mode
//! and size, the display-mode list, the overlay's logical size, the
//! cursor state the UI drives, and the system clipboard. Every method here is
//! about the surface and its input, never about the scene drawn on it.

use crate::input::snapshot::{InputPacket, InputSnapshot};
use crate::window::clipboard::Clipboard;
use alloc::boxed::Box;
use alloc::vec::Vec;

/// The presentation surface and its input: the close request, input, the
/// window mode and size, the display modes the target supports, and the
/// cursor.
///
/// The close request and the input are required, so a backend missing one
/// fails to compile rather than ignoring the user. The rest are defaulted. A
/// backend on a fixed surface (an embedded view, a headless target) reports the
/// conservative values and ignores the mutators, which is what lets the
/// settings menu ask any backend these questions.
pub trait WindowControl {
    /// Whether the window has been asked to close, polled once a frame.
    fn window_closed(&mut self) -> bool;
    /// Take the input sampled since the last call.
    fn take_input(&mut self) -> InputSnapshot;
    /// Ask the window to capture the cursor; a backend may defer until the first content click.
    fn request_cursor_capture(&mut self);

    /// Sample the input accumulated since the last call, with the cursor's
    /// containment and the window's logical size, into one packet. Called
    /// right after the draw so the frame's event pump is reflected.
    fn sample_input(&mut self) -> InputPacket {
        InputPacket {
            raw: self.take_input(),
            cursor_outside_window: self.cursor_outside_window(),
            viewport: self.logical_size(),
            top_inset: self.top_content_inset(),
            window_minimized: self.window_minimized(),
            sole: false,
        }
    }

    /// The overlay coordinate space: the window's content size in logical,
    /// DPI-independent units (points on macOS, client pixels on Windows, window
    /// coordinates on Linux). Every backend reports the cursor in these same
    /// units, so UI hit-testing, text layout, and the overlay shader's divide to
    /// NDC all share one space regardless of the backing scale. A backend
    /// converts to attachment pixels only where a pixel rect is unavoidable,
    /// through `fullscreen::clip_rect_to_scissor`.
    ///
    /// Default `(0.0, 0.0)` for a headless backend with no window.
    fn logical_size(&self) -> (f32, f32) {
        (0.0, 0.0)
    }

    /// Height of the window chrome overlapping the top of the render surface,
    /// in the logical units `logical_size` reports. Non-zero only where the
    /// content view runs under a transparent title bar (macOS), which leaves
    /// the OS window buttons floating over the frame's top-left corner. UI that
    /// must stay clear of them starts below this; the frame itself still covers
    /// the whole window.
    ///
    /// Default `0.0`: a window whose content already begins below its chrome.
    fn top_content_inset(&self) -> f32 {
        0.0
    }

    /// Show or hide the OS cursor for an in-engine UI cursor (e.g. a `MainMenu`),
    /// independent of camera capture. Edge-triggered by the backend, so calling
    /// it every frame with the same value is cheap. Default no-op: a backend
    /// without a free-mode cursor hide leaves the system cursor visible.
    fn set_ui_cursor_hidden(&mut self, hidden: bool) {
        let _ = hidden;
    }

    /// Whether the real cursor has left the window, so an in-engine UI cursor
    /// should stop drawing (windowed / borderless). The backend confines the
    /// cursor to the active screen while in fullscreen, so it reports `false`
    /// there. Default `false` (inside): a backend without window-bounds tracking
    /// always draws the in-engine cursor.
    fn cursor_outside_window(&self) -> bool {
        false
    }

    /// Whether the window is minimized (on macOS also: its app is hidden), so
    /// nothing it draws can be seen. A covered or occluded window does not
    /// count. Default `false`: a headless backend has no window to minimize.
    fn window_minimized(&self) -> bool {
        false
    }

    /// Tell the backend a togglable menu (a Screen toggled by an Escape `KeyBinding`)
    /// coexists with a captured camera. In this mode Escape routes to the ECS
    /// (so the menu shows/hides) instead of releasing the cursor inline, and a
    /// click never recaptures the cursor (it fires a UI action). Set once at
    /// setup. Default no-op: a backend without dynamic capture keeps the static
    /// behavior.
    fn set_menu_mode(&mut self, on: bool) {
        let _ = on;
    }

    /// Drive cursor capture from the menu state each frame: capture for camera
    /// control, release while a menu is open. Edge-triggered by the backend.
    /// Default no-op: the startup capture decision stands.
    fn set_camera_capture(&mut self, capture: bool) {
        let _ = capture;
    }

    /// Switch the window between windowed / borderless / fullscreen at runtime.
    /// The change flows through the backend's normal resize path (no GPU rebuild
    /// beyond the resize it triggers). Default no-op: a backend without a window
    /// (embedded / preview) ignores it.
    fn set_window_mode(&mut self, mode: crate::components::WindowMode) {
        let _ = mode;
    }

    /// Set the window's title. Default no-op: a backend without a window
    /// ignores it.
    fn set_title(&mut self, title: &str) {
        let _ = title;
    }

    /// Let the player resize the window, or not. Default no-op: a backend
    /// without a window, or one whose windows always resize, ignores it.
    fn set_resizable(&mut self, resizable: bool) {
        let _ = resizable;
    }

    /// Resize the window's content area at runtime. Drives the same resize path
    /// as a user-dragged resize. A borderless or fullscreen window keeps the
    /// display's size and ignores it. Default no-op: a backend without a window
    /// ignores it.
    fn set_window_size(&mut self, width: u32, height: u32) {
        let _ = (width, height);
    }

    /// The display modes (pixel resolution + refresh rate) the display this
    /// backend renders to supports, unshaped (the caller dedups + sorts).
    /// Default empty: a backend that cannot enumerate (or has no window) makes
    /// the Resolution row fall back to the static preset list.
    fn display_modes(&self) -> Vec<crate::window::display_mode::DisplayMode> {
        Vec::new()
    }

    /// The mode the display is currently running, if the backend can read it.
    /// Shown by the Resolution row when the user has never chosen a mode (the
    /// display keeps its desktop mode until one is chosen). Default `None`.
    fn current_display_mode(&self) -> Option<crate::window::display_mode::DisplayMode> {
        None
    }

    /// How fast the display this backend renders to can refresh. Default: the
    /// current mode's rate, with no variable range.
    fn display_refresh(&self) -> Option<crate::window::display_mode::DisplayRefresh> {
        self.current_display_mode()
            .and_then(crate::window::display_mode::DisplayRefresh::from_mode)
    }

    /// Select the display mode to hold while the window is in fullscreen. The
    /// backend applies it whenever the window is (or becomes) fullscreen and
    /// restores the display's original mode when the window leaves fullscreen
    /// or shuts down; outside fullscreen the choice is only remembered. Default
    /// no-op: a backend without mode switching leaves the display alone.
    fn set_display_mode(&mut self, mode: crate::window::display_mode::DisplayMode) {
        let _ = mode;
    }

    /// The system clipboard this window reaches. Default `None`: a headless
    /// backend or an embedded view has none, and a caller falls back to a
    /// clipboard of its own.
    fn clipboard(&mut self) -> Option<&mut dyn Clipboard> {
        None
    }

    /// The same system clipboard as a handle any thread may hold and use, for
    /// systems that run away from the window's thread. Default `None`: a window
    /// whose clipboard only its own thread may touch offers just
    /// [`Self::clipboard`].
    fn shared_clipboard(&self) -> Option<Box<dyn Clipboard + Send + Sync>> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::backend::recording::recording_backend;

    // A sampled packet carries whatever chrome the backend reports over the
    // top of its frame; a backend reporting none leaves it at zero.
    #[test]
    fn a_sampled_packet_carries_the_backends_top_content_inset() {
        let (state, mut backend) = recording_backend();
        assert_eq!(backend.sample_input().top_inset, 0.0);
        state.lock().top_inset = 28.0;
        assert_eq!(backend.sample_input().top_inset, 28.0);
    }
}
