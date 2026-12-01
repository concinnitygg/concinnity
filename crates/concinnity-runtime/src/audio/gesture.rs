//! Which page events are user gestures, the only events a browser lets start
//! its audio from: a key press other than Escape, a mouse press, and the lift
//! that ends a touch or pen tap.

/// The events that can carry a user gesture.
pub(super) const GESTURES: [&str; 4] = ["keydown", "pointerdown", "pointerup", "touchend"];

/// Whether an event of type `kind` is a user gesture, given its pointer type
/// if it is a pointer event and its key if it is a key event.
pub(super) fn activates(kind: &str, pointer: Option<&str>, key: Option<&str>) -> bool {
    match kind {
        "keydown" => key != Some("Escape"),
        "pointerdown" => pointer == Some("mouse"),
        "pointerup" => pointer.is_some_and(|pointer| pointer != "mouse"),
        "touchend" => true,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mouse_activates_on_its_press_and_a_tap_on_its_lift() {
        assert!(activates("pointerdown", Some("mouse"), None));
        assert!(!activates("pointerup", Some("mouse"), None));
        for touch in ["touch", "pen"] {
            assert!(!activates("pointerdown", Some(touch), None));
            assert!(activates("pointerup", Some(touch), None));
        }
        assert!(activates("touchend", None, None));
    }

    #[test]
    fn every_key_but_escape_activates() {
        assert!(activates("keydown", None, Some("a")));
        assert!(!activates("keydown", None, Some("Escape")));
    }

    #[test]
    fn every_listened_event_can_activate() {
        for kind in GESTURES {
            let can = [None, Some("mouse"), Some("touch")]
                .into_iter()
                .any(|pointer| activates(kind, pointer, Some("a")));
            assert!(can, "{kind}");
        }
        assert!(!activates("click", Some("mouse"), None));
    }
}
