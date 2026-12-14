// A window that shows how far a world's preparation has come, then hands itself
// to the world as its window.

use concinnity_engine::components::Window;
use concinnity_engine::render::backend::RenderBackend;
use concinnity_engine::render::overlay::loading_screen::LoadingScreen;
use concinnity_engine::render::overlay::screen;
use concinnity_engine::render::overlay::text::FontSet;
use concinnity_host::clock::Instant;

use super::screen_window::{self, FONT_HANDLE, ScreenWindow};
use crate::app::runtime::Runtime;
use crate::live_edit::PendingBackend;

/// The process's window while a world is prepared for it. Dropped without
/// being handed over, it closes.
pub struct LoadingWindow {
    // `None` once handed to a world.
    opened: Option<ScreenWindow>,
    window: Window,
    started: Instant,
    screen: LoadingScreen,
}

impl LoadingWindow {
    /// Open a window titled `title`, or `None` when none can be stood up. Must
    /// run on the main thread, which then keeps the window drawing.
    pub fn open(title: &str) -> Option<Self> {
        let window = Window {
            title: title.to_string(),
            ..Window::default()
        };
        let opened = screen_window::open(&window)?;
        Some(Self {
            opened: Some(opened),
            window,
            started: Instant::now(),
            screen: LoadingScreen::default(),
        })
    }

    /// Draw one frame of `line` over a bar filled to `progress`, from 0 to 1.
    /// `false` once the window is closed or can no longer draw.
    pub fn draw(&mut self, line: &str, progress: Option<f32>) -> bool {
        let elapsed = self.started.elapsed().as_secs_f64();
        let layout = &mut self.screen;
        self.opened.as_mut().is_some_and(|opened| {
            draw(
                opened.backend.as_mut(),
                &opened.fonts,
                layout,
                line,
                progress,
                elapsed,
            )
        })
    }

    /// Show `message` as an error with a Quit button until it is dismissed,
    /// then close.
    pub fn fail(mut self, message: &str) {
        if let Some(opened) = self.opened.as_mut() {
            super::error_screen::run_loop(opened.backend.as_mut(), message, &opened.fonts);
        }
    }

    /// Hand the window to `runtime`'s world, which takes it over as it starts:
    /// the window takes the world's title, size and mode, and the world fades
    /// in from black. A world that draws nothing has no use for it, and it
    /// closes. `false`, with nothing handed over, once the window is closed.
    pub fn hand_to(mut self, runtime: &mut Runtime) -> bool {
        let Some(opened) = self.opened.as_mut() else {
            return false;
        };
        if opened.backend.window_mut().window_closed() {
            return false;
        }
        if !runtime.render_mode().renders() {
            return true;
        }
        let Some(opened) = self.opened.take() else {
            return false;
        };
        let window = std::mem::take(&mut self.window);
        runtime
            .world_mut()
            .insert_resource(PendingBackend::opening(opened.backend, window));
        true
    }
}

impl Drop for LoadingWindow {
    fn drop(&mut self) {
        let Some(opened) = self.opened.take() else {
            return;
        };
        opened.backend.wait_idle();
        drop(opened);
        // The app was activated for this window alone.
        #[cfg(target_os = "macos")]
        crate::app::runloop::retire_app_macos();
    }
}

// Draw one frame of the screen, then drain the input it gathered. `false` once
// the window is closed or the frame fails.
fn draw(
    backend: &mut dyn RenderBackend,
    fonts: &FontSet,
    layout: &mut LoadingScreen,
    line: &str,
    progress: Option<f32>,
    elapsed: f64,
) -> bool {
    if backend.window_mut().window_closed() {
        return false;
    }
    let (win_w, win_h) = backend.window().logical_size();
    let calls = layout.build(line, progress, win_w, win_h, fonts, FONT_HANDLE);

    // The screen draws overlay text only, so no camera is involved.
    backend.update_view(concinnity_engine::transform::IDENTITY);
    if let Err(e) = backend.draw_frame(screen::frame_params(calls, elapsed)) {
        tracing::error!("loading screen: draw failed, closing: {e}");
        return false;
    }
    // Nothing on this screen reads input; taking it keeps it from piling up.
    let _ = backend.window_mut().take_input();
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_engine::render::backend::error::RenderError;
    use concinnity_engine::render::backend::recording::{Call, SharedRecording, recording_backend};

    fn fonts() -> FontSet {
        let builtin = crate::render::builtin_font::load(FONT_HANDLE).expect("baked atlas");
        let mut fonts = FontSet::default();
        fonts.insert(FONT_HANDLE, builtin.loaded);
        fonts
    }

    // Draw one frame after `state` primes the backend, returning whether the
    // window stays open and what was recorded.
    fn draw_once(state: impl FnOnce(&SharedRecording)) -> (bool, SharedRecording) {
        let (recorded, mut backend) = recording_backend();
        state(&recorded);
        let mut layout = LoadingScreen::default();
        let open = draw(
            &mut backend,
            &fonts(),
            &mut layout,
            "Compiling 3/10",
            Some(0.3),
            0.0,
        );
        (open, recorded)
    }

    #[test]
    fn a_frame_draws_the_line_and_the_bar_without_a_camera() {
        let (open, recorded) = draw_once(|_| {});
        assert!(open);
        let s = recorded.lock();
        assert!(s.saw(&Call::UpdateView(concinnity_engine::transform::IDENTITY)));
        let Some(Call::DrawFrame { text_calls, .. }) = s.last_draw_frame() else {
            panic!("one frame was drawn");
        };
        assert!(text_calls >= 2, "the line and the bar each draw");
    }

    #[test]
    fn a_closed_window_draws_nothing() {
        let (open, recorded) = draw_once(|r| r.lock().window_closed = true);
        assert!(!open);
        assert_eq!(recorded.lock().draw_frames(), 0);
    }

    #[test]
    fn a_failed_draw_closes_the_screen() {
        let (open, _) = draw_once(|r| {
            r.lock().fail_draw = Some(RenderError::Other("gone".to_string()));
        });
        assert!(!open);
    }
}
