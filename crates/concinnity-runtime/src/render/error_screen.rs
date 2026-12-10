// A standalone window that reports a fatal startup error with a Quit button. It
// depends only on the device layer and an embedded atlas, since the errors it
// reports are failures to load world data.

use concinnity_engine::components::Window;
use concinnity_engine::ecs::FontHandle;
use concinnity_engine::render::backend::RenderBackend;
use concinnity_engine::render::backend::init::BackendInit;
use concinnity_engine::render::overlay::error_screen::{self, dismissed};
use concinnity_engine::render::overlay::text::{FontSet, build_text_calls};

// The single atlas slot the embedded face occupies: this screen uploads it
// alone, with no world fonts beside it.
const FONT_HANDLE: FontHandle = FontHandle::new(0);

/// Show `message` in a window with a Quit button, returning once the user
/// dismisses it. `false` means no window could be stood up (no embedded font,
/// or the backend failed to initialize), in which case nothing was displayed
/// and the caller should fall back to reporting the error on the console.
///
/// Blocks the calling thread until dismissed, and must run on the main thread:
/// it creates the process's window.
pub(crate) fn show(title: &str, message: &str) -> bool {
    if !crate::platform::device::AVAILABLE {
        return false;
    }
    let Some(builtin) = crate::render::builtin_font::load(FONT_HANDLE) else {
        return false;
    };
    let atlases = vec![builtin.atlas];
    let mut fonts = FontSet::default();
    fonts.insert(FONT_HANDLE, builtin.loaded);

    let window = Window {
        title: title.to_string(),
        resizable: true,
        ..Window::default()
    };

    // Must precede window creation so AppKit will display it.
    #[cfg(target_os = "macos")]
    crate::app::runloop::activate_app_macos();

    let init = BackendInit::minimal(crate::platform::current(), &window, atlases);
    let mut backend = match crate::platform::device::init_backend(init) {
        Ok(backend) => backend,
        Err(e) => {
            tracing::error!(
                "error screen: no render backend ({e}); reporting on the console instead"
            );
            return false;
        }
    };

    run_loop(backend.as_mut(), message, &fonts);
    backend.wait_idle();
    true
}

// Draw until the user dismisses the screen: a click on Quit, Escape, Return, or
// closing the window.
fn run_loop(backend: &mut dyn RenderBackend, message: &str, fonts: &FontSet) {
    let started = concinnity_host::clock::Instant::now();
    // Hover is resolved against the rect the previous frame laid out, since the
    // cursor position arriving now was sampled against what the user last saw.
    let mut hovered = false;

    loop {
        if backend.window_mut().window_closed() {
            return;
        }

        let (win_w, win_h) = backend.window().logical_size();
        let screen = error_screen::build(message, win_w, win_h, fonts, FONT_HANDLE, hovered);
        let text_calls = build_text_calls(&screen.labels, fonts, [win_w, win_h]);

        // The screen draws overlay text only, so no camera is involved.
        backend.update_view(concinnity_engine::transform::IDENTITY);
        // Metal pumps its window events inside `draw_frame`, so the draw comes
        // before the input sample, exactly as the world's frame path orders it.
        if let Err(e) = backend.draw_frame(error_screen::frame_params(
            &text_calls,
            started.elapsed().as_secs_f64(),
        )) {
            // The screen cannot report its own failure to draw; the log is all
            // that is left, and staying in the loop would spin on it.
            tracing::error!("error screen: draw failed, closing: {e}");
            return;
        }

        let input = backend.window_mut().take_input();
        hovered = screen.quit_hit(input.mouse_x, input.mouse_y);
        if dismissed(&input, hovered) {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_engine::components::{InputKey, KeyEvent};
    use concinnity_engine::input::snapshot::InputSnapshot;
    use concinnity_engine::render::backend::error::RenderError;
    use concinnity_engine::render::backend::recording::{Call, SharedRecording, recording_backend};

    const MESSAGE: &str = "world data is missing";

    fn fonts() -> FontSet {
        let builtin = crate::render::builtin_font::load(FONT_HANDLE).expect("baked atlas");
        let mut fonts = FontSet::default();
        fonts.insert(FONT_HANDLE, builtin.loaded);
        fonts
    }

    // Run the loop until it returns, after `state` primes the backend, and
    // count the frames it drew.
    fn run(state: impl FnOnce(&SharedRecording)) -> usize {
        let (recorded, mut backend) = recording_backend();
        state(&recorded);
        run_loop(&mut backend, MESSAGE, &fonts());
        recorded.lock().draw_frames()
    }

    fn with_input(input: InputSnapshot) -> usize {
        run(|r| r.lock().next_input = input)
    }

    #[test]
    fn a_closed_window_ends_the_screen_before_it_draws() {
        assert_eq!(run(|r| r.lock().window_closed = true), 0);
    }

    // The frame is drawn before the input is read, so a dismissal still shows
    // the screen once, with the message on it.
    #[test]
    fn escape_and_enter_dismiss_after_one_frame() {
        let escape = InputSnapshot {
            escape: true,
            ..Default::default()
        };
        assert_eq!(with_input(escape), 1);
        let enter = InputSnapshot {
            key_events: vec![KeyEvent::press(InputKey::Enter)],
            ..Default::default()
        };
        assert_eq!(with_input(enter), 1);
    }

    #[test]
    fn the_frame_carries_the_message_text_without_a_camera() {
        let (recorded, mut backend) = recording_backend();
        recorded.lock().next_input = InputSnapshot {
            escape: true,
            ..Default::default()
        };
        run_loop(&mut backend, MESSAGE, &fonts());
        let s = recorded.lock();
        assert!(s.saw(&Call::UpdateView(concinnity_engine::transform::IDENTITY)));
        let Some(Call::DrawFrame { text_calls, .. }) = s.last_draw_frame() else {
            panic!("one frame was drawn");
        };
        assert!(text_calls > 0, "the header, message and Quit draw as text");
    }

    // A click is tested against the Quit button this frame laid out, so a
    // click over it dismisses on the frame it lands.
    #[test]
    fn a_click_on_quit_dismisses() {
        let fonts = fonts();
        let (w, h) = (1280.0, 720.0);
        let screen = error_screen::build(MESSAGE, w, h, &fonts, FONT_HANDLE, false);
        let (x, y) = (0..720)
            .flat_map(|y| (0..1280).map(move |x| (x as f32, y as f32)))
            .find(|&(x, y)| screen.quit_hit(x, y))
            .expect("the Quit button is on screen");
        let click = InputSnapshot {
            left_click: true,
            mouse_x: x,
            mouse_y: y,
            ..Default::default()
        };
        let frames = run(|r| {
            let mut s = r.lock();
            s.logical_size = (w, h);
            s.next_input = click;
        });
        assert_eq!(frames, 1);
    }

    // A screen that cannot draw closes instead of spinning on the failure.
    #[test]
    fn a_failed_draw_ends_the_screen() {
        let frames = run(|r| {
            r.lock().fail_draw = Some(RenderError::Other("gone".to_string()));
        });
        assert_eq!(frames, 1);
    }
}
