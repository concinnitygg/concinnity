// Where the window and the cursor go: the frame of each window mode, the mode
// GLFW shows the cursor in, and the clamp that keeps a fullscreen cursor on
// its monitor.

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::components::WindowMode;
use concinnity_engine::window::display_mode::DisplayMode;

// The smallest windowed size a mode switch restores to.
const MIN_WINDOWED: (i32, i32) = (640, 480);

// A window's position and size, in screen coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Frame {
    pub(super) pos: (i32, i32),
    pub(super) size: (i32, i32),
}

// The frame a window takes on returning to windowed mode: the one it left
// windowed mode at, kept across borderless and fullscreen switches.
#[derive(Debug)]
pub(super) struct WindowedFrame(Option<Frame>);

impl WindowedFrame {
    // A window created at `frame`, whatever mode it starts in.
    pub(super) fn new(frame: Frame) -> Self {
        Self(Some(frame))
    }

    // Note a switch from `from` to `to` with the window at `current`, and
    // return the frame windowed mode takes.
    pub(super) fn switch(&mut self, from: WindowMode, to: WindowMode, current: Frame) -> Frame {
        match (from, to) {
            (WindowMode::Windowed, WindowMode::Windowed) => current,
            (WindowMode::Windowed, _) => *self.0.insert(current),
            (_, WindowMode::Windowed) => self.0.take().unwrap_or(current),
            _ => self.0.unwrap_or(current),
        }
    }
}

// A window of `size` centered in `area`, the part of the screen windows may
// take, or at the origin when the area is unknown. One too big for it sits at
// its corner.
pub(super) fn centered(size: (u32, u32), area: Option<Frame>) -> Frame {
    let size = (i32::saturating_from(size.0), i32::saturating_from(size.1));
    let offset = |start: i32, room: i32, side: i32| start + (room - side).max(0) / 2;
    let pos = area.map_or((0, 0), |a| {
        (
            offset(a.pos.0, a.size.0, size.0),
            offset(a.pos.1, a.size.1, size.1),
        )
    });
    Frame { pos, size }
}

// The (x, y, width, height) a window returning to windowed mode takes from
// `frame`: kept on screen, at least the minimum windowed size.
pub(super) fn windowed_frame(frame: Frame) -> (i32, i32, u32, u32) {
    let Frame { pos, size } = frame;
    (
        pos.0.max(0),
        pos.1.max(0),
        u32::saturating_from(size.0.max(MIN_WINDOWED.0)),
        u32::saturating_from(size.1.max(MIN_WINDOWED.1)),
    )
}

// The (width, height, refresh) a borderless window covers its monitor at: the
// monitor's current mode, or the desktop mode when leaving a mode-switched
// fullscreen, whose mode the monitor still reports.
pub(super) fn borderless_mode(
    leaving_switched_fullscreen: bool,
    desktop: Option<DisplayMode>,
    current: Option<DisplayMode>,
) -> Option<(u32, u32, Option<u32>)> {
    let mode = desktop.filter(|_| leaving_switched_fullscreen).or(current);
    fullscreen_mode(mode, None)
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
        let frame = |pos, size| Frame { pos, size };
        assert_eq!(
            windowed_frame(frame((40, 30), (1280, 720))),
            (40, 30, 1280, 720)
        );
        assert_eq!(
            windowed_frame(frame((-10, -5), (320, 200))),
            (0, 0, 640, 480)
        );
    }

    #[test]
    fn windowed_mode_returns_to_the_frame_it_was_left_at() {
        let left = Frame {
            pos: (40, 30),
            size: (800, 600),
        };
        let cover = Frame {
            pos: (0, 0),
            size: (1920, 1080),
        };
        let mut windowed = WindowedFrame::new(cover);
        windowed.switch(WindowMode::Windowed, WindowMode::Borderless, left);
        windowed.switch(WindowMode::Borderless, WindowMode::Fullscreen, cover);
        assert_eq!(
            windowed.switch(WindowMode::Fullscreen, WindowMode::Windowed, cover),
            left
        );
        // Once back, the window's own frame is the one kept.
        assert_eq!(
            windowed.switch(WindowMode::Windowed, WindowMode::Windowed, cover),
            cover
        );
    }

    #[test]
    fn a_window_created_outside_windowed_mode_returns_to_its_created_frame() {
        let screen = Frame {
            pos: (0, 0),
            size: (1920, 1080),
        };
        let created = centered((1280, 720), Some(screen));
        assert_eq!(
            created,
            Frame {
                pos: (320, 180),
                size: (1280, 720),
            }
        );
        let cover = Frame {
            pos: (0, 0),
            size: (1920, 1080),
        };
        let mut windowed = WindowedFrame::new(created);
        windowed.switch(WindowMode::Borderless, WindowMode::Fullscreen, cover);
        assert_eq!(
            windowed.switch(WindowMode::Fullscreen, WindowMode::Windowed, cover),
            created
        );
    }

    #[test]
    fn a_window_centers_in_its_work_area_or_sits_at_its_corner() {
        // A second monitor's work area, right of the first and below a top bar.
        let area = Some(Frame {
            pos: (1920, 32),
            size: (1920, 1048),
        });
        assert_eq!(centered((640, 480), area).pos, (2560, 316));
        assert_eq!(centered((2560, 1440), area).pos, (1920, 32));
        assert_eq!(centered((640, 480), None).pos, (0, 0));
    }

    #[test]
    fn borderless_covers_the_desktop_only_when_leaving_a_switched_fullscreen() {
        let desktop = Some(mode(2560, 1440, 60));
        let switched = Some(mode(1280, 720, 144));
        let desktop_at = Some((2560, 1440, Some(60)));
        let switched_at = Some((1280, 720, Some(144)));
        assert_eq!(borderless_mode(true, desktop, switched), desktop_at);
        assert_eq!(borderless_mode(false, desktop, switched), switched_at);
        assert_eq!(borderless_mode(true, None, switched), switched_at);
        assert_eq!(borderless_mode(true, desktop, None), desktop_at);
        assert_eq!(borderless_mode(false, desktop, None), None);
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
