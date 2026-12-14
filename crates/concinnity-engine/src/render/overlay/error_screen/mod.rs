//! A screen that reports a fatal startup error and offers a Quit button: its
//! layout and the input that dismisses it.

mod layout;

pub use layout::{Layout, build};

use crate::components::{InputKey, KeyEvent};
use crate::input::snapshot::InputSnapshot;

/// Whether this frame's input dismisses the screen: Escape, Return, or a click
/// while the cursor is over Quit.
pub fn dismissed(input: &InputSnapshot, hovered: bool) -> bool {
    input.escape
        || (input.left_click && hovered)
        || input
            .key_events
            .iter()
            .any(|e| matches!(e, KeyEvent::Press(p) if p.key == InputKey::Enter))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escape_dismisses() {
        let input = InputSnapshot {
            escape: true,
            ..Default::default()
        };
        assert!(dismissed(&input, false));
    }

    #[test]
    fn a_click_over_quit_dismisses() {
        let input = InputSnapshot {
            left_click: true,
            ..Default::default()
        };
        assert!(dismissed(&input, true));
    }

    #[test]
    fn a_click_away_from_quit_does_not_dismiss() {
        let input = InputSnapshot {
            left_click: true,
            ..Default::default()
        };
        assert!(!dismissed(&input, false));
    }

    #[test]
    fn enter_dismisses() {
        let input = InputSnapshot {
            key_events: alloc::vec![KeyEvent::press(InputKey::Enter)],
            ..Default::default()
        };
        assert!(dismissed(&input, false));
    }

    #[test]
    fn a_frame_without_a_dismissal_does_not_dismiss() {
        assert!(!dismissed(&InputSnapshot::default(), true));
    }
}
