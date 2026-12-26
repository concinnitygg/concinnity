//! On-screen HUD overlays. Internal systems (not declarable assets): each is
//! built by the host's system table when the world declares its matching
//! request component (`FpsCounter` / `StatHud` / `DebugHud` / `LoadingOverlay`),
//! and drives the referenced UI elements each frame.

mod content_text;
pub(crate) mod debug_hud;
pub(crate) mod fps_counter;
pub(crate) mod loading_overlay;
mod rate_window;
pub(crate) mod stat_hud;
