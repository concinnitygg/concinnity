// Where the window and the cursor go: the frame of each window mode, the mode
// GLFW shows the cursor in, and the clamp that keeps a fullscreen cursor on
// its monitor.

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::window::display_mode::DisplayMode;

// The smallest windowed size a mode switch restores to.
const MIN_WINDOWED: (i32, i32) = (640, 480);

// The (x, y, width, height) a window returning to windowed mode takes: where it
// is, kept on screen, at least the minimum windowed size.
pub(super) fn windowed_frame(pos: (i32, i32), size: (i32, i32)) -> (i32, i32, u32, u32) {
    (
        pos.0.max(0),
        pos.1.max(0),
        u32::saturating_from(size.0.max(MIN_WINDOWED.0)),
        u32::saturating_from(size.1.max(MIN_WINDOWED.1)),
    )
}

// The size a borderless window covers: the monitor's current mode, or the
// desktop mode when leaving a mode-switched fullscreen, whose mode the monitor
// still reports while GLFW restores the desktop one.
pub(super) fn borderless_size(
    leaving_switched_fullscreen: bool,
    desktop: Option<DisplayMode>,
    current: Option<DisplayMode>,
) -> Option<(u32, u32)> {
    desktop
        .filter(|_| leaving_switched_fullscreen)
        .or(current)
        .map(|m| (m.width, m.height))
}

// The (width, height, refresh) fullscreen switches to: the chosen mode, else
// the monitor's current one, with no refresh rate for one it does not know.
pub(super) fn fullscreen_mode(
    chosen: Option<DisplayMode>,
    current: Option<DisplayMode>,
) -> Option<(u32, u32, Option<u32>)> {
    chosen.or(current).map(|m| {
        (
            m.width,
            m.height,
            (m.refresh_hz != 0).then_some(m.refresh_hz),
        )
    })
}

// The GLFW cursor mode for the two independent intents. A captured camera
// locks and hides the cursor (raw deltas) and wins; otherwise an in-engine UI
// cursor hides it but leaves it free; with neither, the OS cursor shows.
pub(super) fn cursor_mode(captured: bool, ui_cursor_hidden: bool) -> glfw::CursorMode {
    if captured {
        glfw::CursorMode::Disabled
    } else if ui_cursor_hidden {
        glfw::CursorMode::Hidden
    } else {
        glfw::CursorMode::Normal
    }
}

// Where a cursor outside a window of `size` goes to stay inside it, or `None`
// when it is already inside (or the window has no area).
pub(super) fn confined(cursor: (f64, f64), size: (i32, i32)) -> Option<(f64, f64)> {
    if size.0 <= 0 || size.1 <= 0 {
        return None;
    }
    let clamped = (
        cursor.0.clamp(0.0, f64::from(size.0 - 1)),
        cursor.1.clamp(0.0, f64::from(size.1 - 1)),
    );
    (clamped != cursor).then_some(clamped)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mode(width: u32, height: u32, refresh_hz: u32) -> DisplayMode {
        DisplayMode {
            width,
            height,
            refresh_hz,
        }
    }

    #[test]
    fn a_windowed_frame_stays_on_screen_at_the_minimum_size_or_more() {
        assert_eq!(windowed_frame((40, 30), (1280, 720)), (40, 30, 1280, 720));
        assert_eq!(windowed_frame((-10, -5), (320, 200)), (0, 0, 640, 480));
    }

    #[test]
    fn borderless_covers_the_desktop_only_when_leaving_a_switched_fullscreen() {
        let desktop = Some(mode(2560, 1440, 60));
        let switched = Some(mode(1280, 720, 144));
        assert_eq!(borderless_size(true, desktop, switched), Some((2560, 1440)));
        assert_eq!(borderless_size(false, desktop, switched), Some((1280, 720)));
        assert_eq!(borderless_size(true, None, switched), Some((1280, 720)));
        assert_eq!(borderless_size(true, desktop, None), Some((2560, 1440)));
        assert_eq!(borderless_size(false, desktop, None), None);
    }

    #[test]
    fn fullscreen_takes_the_chosen_mode_then_the_current_one() {
        let chosen = Some(mode(1920, 1080, 144));
        let current = Some(mode(2560, 1440, 0));
        assert_eq!(
            fullscreen_mode(chosen, current),
            Some((1920, 1080, Some(144)))
        );
        assert_eq!(fullscreen_mode(None, current), Some((2560, 1440, None)));
        assert_eq!(fullscreen_mode(None, None), None);
    }

    #[test]
    fn cursor_mode_prefers_capture_then_ui_then_normal() {
        assert_eq!(cursor_mode(true, false), glfw::CursorMode::Disabled);
        assert_eq!(cursor_mode(true, true), glfw::CursorMode::Disabled);
        assert_eq!(cursor_mode(false, true), glfw::CursorMode::Hidden);
        assert_eq!(cursor_mode(false, false), glfw::CursorMode::Normal);
    }

    #[test]
    fn a_cursor_outside_the_window_is_clamped_to_its_last_pixel() {
        assert_eq!(confined((10.0, 20.0), (800, 600)), None);
        assert_eq!(confined((-4.0, 700.0), (800, 600)), Some((0.0, 599.0)));
        assert_eq!(confined((900.0, 5.0), (800, 600)), Some((799.0, 5.0)));
        assert_eq!(confined((900.0, 5.0), (0, 600)), None);
    }
}
