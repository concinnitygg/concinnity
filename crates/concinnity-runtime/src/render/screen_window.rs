// The process's window for a screen drawn before any world runs, holding the
// embedded face as its only font.

use concinnity_engine::components::Window;
use concinnity_engine::ecs::FontHandle;
use concinnity_engine::render::backend::RenderBackend;
use concinnity_engine::render::backend::init::BackendInit;
use concinnity_engine::render::overlay::text::FontSet;

// The single atlas slot the embedded face occupies.
pub(crate) const FONT_HANDLE: FontHandle = FontHandle::new(0);

pub(crate) struct ScreenWindow {
    pub(crate) backend: Box<dyn RenderBackend>,
    pub(crate) fonts: FontSet,
}

/// Open `window`, or `None` when none can be stood up: no embedded font, or no
/// backend. Must run on the main thread.
pub(crate) fn open(window: &Window) -> Option<ScreenWindow> {
    if !crate::platform::device::AVAILABLE {
        return None;
    }
    let builtin = crate::render::builtin_font::load(FONT_HANDLE)?;
    let atlases = vec![builtin.atlas];
    let mut fonts = FontSet::default();
    fonts.insert(FONT_HANDLE, builtin.loaded);

    // Must precede window creation so AppKit will display it.
    #[cfg(target_os = "macos")]
    crate::app::runloop::activate_app_macos();

    let init = BackendInit::minimal(crate::platform::current(), window, atlases);
    match crate::platform::device::init_backend(init) {
        Ok(backend) => Some(ScreenWindow { backend, fonts }),
        Err(e) => {
            tracing::error!("screen window: no render backend ({e})");
            None
        }
    }
}
