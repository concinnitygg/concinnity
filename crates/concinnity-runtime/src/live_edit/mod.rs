//! Live editing of a running world: the source catalogs a hot reload works
//! from, and the render backend handoff that carries a window and device into a
//! rebuilt world.
//!
//! Every entry point here assumes one ordering, which the runtime's own systems
//! rely on:
//!
//! - When the launch request arms the dev loop, graphics init captures the
//!   source catalogs ([`hot_reload_sources`]) and parks them as world
//!   resources beside the render backend (the engine's `Parked` slot), with the
//!   texture-name map and the pushed fog settings.
//! - A host reaches the parked backend only on the main thread, between world
//!   steps; from inside a step it is taken.
//! - A [`PendingBackend`] inserted into a freshly built world is consumed by
//!   that world's graphics init, which reloads the world into it instead of
//!   building a new backend.

use concinnity_engine::components::Window;
use concinnity_engine::render::backend::RenderBackend;
use concinnity_engine::render::backend::init::BackendInit;

pub mod hot_reload_sources;
pub mod shader_overrides;

/// A render backend transplanted out of a previous world, inserted into a
/// freshly built world so its graphics init reuses the live GPU device and
/// window. Init calls `WorldReload::reload_world` on it when the swapchain
/// config is unchanged, and otherwise idles and drops it and builds a new one.
pub struct PendingBackend {
    backend: crate::OwnedBackend,
    // The window a loading screen opened, for a world that opens in it; `None`
    // for a world swapped in place, which keeps the window as it is.
    opening: Option<Window>,
}

impl PendingBackend {
    /// Hand `backend` to the next world, bound to the calling thread, which
    /// must be the one that built it.
    pub fn new(backend: Box<dyn RenderBackend>) -> Self {
        Self {
            backend: concinnity_host::thread::ThreadBound::new(backend),
            opening: None,
        }
    }

    /// [`new`](Self::new), for a world that opens in `window`, the one a
    /// loading screen showed in `backend`. The world takes the window over
    /// when its chrome matches, and fades in from black.
    pub(crate) fn opening(backend: Box<dyn RenderBackend>, window: Window) -> Self {
        Self {
            opening: Some(window),
            ..Self::new(backend)
        }
    }

    /// The backend back, for a world that never started with it. `None` off
    /// the thread that built it.
    pub fn into_backend(self) -> Option<Box<dyn RenderBackend>> {
        self.backend.into_inner()
    }

    /// Whether the world opens from a loading screen.
    pub(crate) fn opens(&self) -> bool {
        self.opening.is_some()
    }

    // The backend when `init` can reload into it on this thread: its swapchain
    // config matches, and so does the opening window's title bar, which a live
    // window cannot change. Otherwise it is idled and dropped, so a new one is
    // built.
    pub(crate) fn reusable_for(self, init: &BackendInit<'_>) -> Option<Box<dyn RenderBackend>> {
        let backend = self.backend.into_inner()?;
        let chrome_fits = self
            .opening
            .as_ref()
            .is_none_or(|opened| opened.title_bar == init.window.title_bar);
        if chrome_fits && init.reloads_into(backend.as_ref()) {
            Some(backend)
        } else {
            backend.wait_idle();
            None
        }
    }
}
