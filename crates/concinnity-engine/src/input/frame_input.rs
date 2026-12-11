use crate::components::{InputKey, KeyEvent, KeyPress};
use crate::input::held_keys::HeldKeys;
use alloc::vec::Vec;

/// Per-frame keyboard and mouse input state.
///
/// One `FrameInput` is updated each frame from the window's keyboard and mouse
/// state and read by camera and UI behavior. It is maintained automatically and
/// is never saved with the world.
#[derive(Debug, Default, Clone, serde::Serialize, serde::Deserialize, crate::ecs::AssetFields)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "an input snapshot: one flag per action or key"
)]
pub struct FrameInput {
    /// True while the move-forward key (W) is held.
    pub forward: bool,
    /// True while the move-backward key (S) is held.
    pub backward: bool,
    /// True while the strafe-left key (A) is held.
    pub left: bool,
    /// True while the strafe-right key (D) is held.
    pub right: bool,
    /// True while the sprint key (Shift) is held.
    pub sprint: bool,
    /// True for exactly one frame when the interact key (E) is pressed.
    pub interact: bool,
    /// True for exactly one frame when the jump key (Space) is pressed.
    pub jump: bool,
    /// True while the jump key (Space) is held.
    pub jump_held: bool,
    /// True while the descend key (Control) is held.
    pub descend: bool,
    /// True while the Control key is held. A modifier used by UI (e.g. a story
    /// fast-forwards its dialogue while it is down). Like [escape](#structfield.escape)
    /// and [`key_events`](#structfield.key_events) it is not frozen while a
    /// menu is open.
    pub ctrl: bool,
    /// True while the Shift key is held. A modifier used by UI (e.g. additive
    /// selection in the editor). Unlike [sprint](#structfield.sprint) it is
    /// not frozen while a menu is open, matching [ctrl](#structfield.ctrl).
    pub shift: bool,
    /// True while the Alt (Option) key is held. A modifier used by UI (e.g.
    /// the editor's orbit drag). Not frozen while a menu is open, matching
    /// [ctrl](#structfield.ctrl).
    pub alt: bool,
    /// True while the platform's command modifier is held: the Command key on
    /// macOS, where application shortcuts are built on it. Windows and Linux
    /// leave this false and use [ctrl](#structfield.ctrl) instead, since the
    /// Super key there belongs to the desktop shell. UI that offers a shortcut
    /// on both accepts either modifier. Not frozen while a menu is open,
    /// matching [ctrl](#structfield.ctrl).
    pub cmd: bool,
    /// Gamepad left-stick movement vector `[x, y]`: `x` is rightward strafe,
    /// `y` is forward. Radial deadzone applied, magnitude at most 1, so partial
    /// deflection walks slower. `[0.0, 0.0]` with no gamepad; frozen (zeroed)
    /// while a menu is open, like the movement keys.
    pub move_axis: [f32; 2],
    /// Gamepad right-stick look vector `[x, y]` in the mouse-delta sign
    /// convention (positive `x` looks right, positive `y` looks down), with
    /// deadzone and response curve applied, magnitude at most 1. Unlike the
    /// pixel-based mouse deltas this is a deflection rate: consumers scale it
    /// by their look speed and the frame time. Frozen while a menu is open.
    pub look_axis: [f32; 2],
    /// The gamepad button pressed this frame, for one frame, or `None`.
    /// Surfaced regardless of menu state (like
    /// [`key_events`](#structfield.key_events)) so the settings menu can
    /// capture a button for rebinding.
    pub captured_button: Option<crate::components::GamepadButton>,
    /// The UI-navigation pulse this frame, or `None`. A one-frame
    /// [`NavDirection`](#navdirection) produced from a d-pad press (repeating
    /// while held) or a deliberate left-stick deflection. Surfaced regardless
    /// of menu state (like [`key_events`](#structfield.key_events)); menu
    /// focus movement consumes it only while a screen is active, so during
    /// play the d-pad and stick keep their movement meaning.
    pub nav: Option<crate::components::NavDirection>,
    /// True for exactly one frame when the confirm button (South) is pressed.
    /// Surfaced regardless of menu state; menus fire their focused control
    /// from it while a screen is active.
    pub confirm: bool,
    /// True for exactly one frame when the back button (East) is pressed.
    /// Surfaced regardless of menu state; menus treat it like Escape while a
    /// screen is active.
    pub back: bool,
    /// Accumulated horizontal mouse movement since the last frame (pixels).
    pub mouse_dx: f32,
    /// Accumulated vertical mouse movement since the last frame (pixels).
    pub mouse_dy: f32,
    /// Accumulated vertical scroll-wheel movement since the last frame. Positive
    /// scrolls the content up (a scrollable UI panel moves its rows up). Cleared
    /// each frame like the mouse deltas.
    pub scroll_delta: f32,
    /// Absolute cursor X position in window pixels (origin top-left).
    /// Only meaningful when the cursor is not captured.
    pub mouse_x: f32,
    /// Absolute cursor Y position in window pixels (origin top-left).
    /// Only meaningful when the cursor is not captured.
    pub mouse_y: f32,
    /// True for exactly one frame when the left mouse button is pressed
    /// while the cursor is not captured.
    pub left_click: bool,
    /// True while the left mouse button is held down (cursor not captured).
    /// Unlike `left_click` this stays true across frames until release, so a
    /// UI drag (e.g. a slider) can track the cursor for its whole duration.
    pub left_button_down: bool,
    /// True for exactly one frame when the right mouse button is pressed
    /// while the cursor is not captured. Used for contextual UI (e.g. a
    /// create-at-cursor menu); it never captures the cursor.
    pub right_click: bool,
    /// Live logical viewport size in pixels `[width, height]`. Used to map
    /// overlay (Screen-owned) UI between its fixed reference resolution and the
    /// window, so menus scale with the window and the cursor still hit-tests
    /// against the scaled controls. `[0.0, 0.0]` before the backend is ready.
    pub viewport: [f32; 2],
    /// Height of the window chrome overlapping the top of the render surface,
    /// in the same logical units as [viewport](#structfield.viewport). Non-zero
    /// only where the window's content runs under a transparent title bar
    /// (macOS), leaving the OS window buttons floating over the frame's
    /// top-left corner: UI anchored to the top of the window starts below this
    /// so it cannot land under them. `0.0` on a window whose content already
    /// begins below its chrome.
    pub top_inset: f32,
    /// True for exactly one frame when the HUD-toggle key (F1) is pressed.
    pub hud_toggle: bool,
    /// True for exactly one frame when Escape is pressed while the cursor is
    /// not captured (menu / UI worlds). Used to fire [`KeyBinding`](#keybinding)
    /// actions. In worlds that capture the cursor, Escape instead releases the
    /// cursor and this stays false.
    pub escape: bool,
    /// Every key press (auto-repeats included) and every typed character since
    /// the last frame, in the order the window received them, so fast typing at
    /// a low frame rate loses nothing. Surfaced regardless of menu state (unlike
    /// the gameplay keys, which freeze while a menu is open) so text fields type
    /// while a menu is up, the settings menu can capture a key for rebinding,
    /// and scrollable menu lists react to the arrow keys.
    pub key_events: Vec<KeyEvent>,
    /// Every key held down right now, whatever it is bound to. Empty while
    /// gameplay input is frozen, like the gameplay keys above.
    #[serde(skip)]
    pub held: HeldKeys,
}

impl FrameInput {
    /// This frame's key presses, in order.
    pub fn key_presses(&self) -> impl Iterator<Item = KeyPress> + '_ {
        self.key_events.iter().filter_map(|e| match e {
            KeyEvent::Press(p) => Some(*p),
            KeyEvent::Text(_) => None,
        })
    }

    /// The keys pressed this frame, in order, auto-repeats included: what
    /// navigation and text editing follow, so a held key keeps stepping.
    pub fn pressed_keys(&self) -> impl Iterator<Item = InputKey> + '_ {
        self.key_presses().map(|p| p.key)
    }

    /// The keys freshly pressed this frame, in order, auto-repeats left out:
    /// what a toggle, a binding, or a confirm follows, so a held key fires once.
    pub fn fresh_keys(&self) -> impl Iterator<Item = InputKey> + '_ {
        self.key_presses().filter(|p| !p.repeat).map(|p| p.key)
    }

    /// Whether `key` was pressed (or repeated) this frame.
    pub fn pressed(&self, key: InputKey) -> bool {
        self.pressed_keys().any(|k| k == key)
    }

    /// Whether `key` was freshly pressed this frame, not auto-repeated.
    pub fn pressed_fresh(&self, key: InputKey) -> bool {
        self.fresh_keys().any(|k| k == key)
    }

    /// The characters typed this frame, in order.
    fn typed_chars(&self) -> impl Iterator<Item = char> + '_ {
        self.key_events.iter().filter_map(|e| match e {
            KeyEvent::Text(c) => Some(*c),
            KeyEvent::Press(_) => None,
        })
    }

    /// Whether any character was typed this frame.
    pub fn typed_any(&self) -> bool {
        self.typed_chars().next().is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::KeyMods;
    use alloc::vec;

    fn press(key: InputKey) -> KeyEvent {
        KeyEvent::Press(KeyPress::new(key, KeyMods::NONE))
    }

    // Two presses and the text they typed in one frame all survive, in order.
    #[test]
    fn the_queue_keeps_every_event_in_order() {
        let input = FrameInput {
            key_events: vec![
                press(InputKey::A),
                KeyEvent::Text('a'),
                press(InputKey::Backspace),
                press(InputKey::B),
                KeyEvent::Text('b'),
            ],
            ..Default::default()
        };
        let keys: Vec<InputKey> = input.pressed_keys().collect();
        assert_eq!(keys, [InputKey::A, InputKey::Backspace, InputKey::B]);
        let text: Vec<char> = input.typed_chars().collect();
        assert_eq!(text, ['a', 'b']);
        assert_eq!(input.fresh_keys().next(), Some(InputKey::A));
        assert!(input.pressed(InputKey::Backspace));
        assert!(!input.pressed(InputKey::Enter));
        assert!(input.typed_any());
    }

    // A held key's auto-repeat still steps navigation but is not fresh.
    #[test]
    fn repeats_are_pressed_but_not_fresh() {
        let repeat = KeyPress {
            repeat: true,
            ..KeyPress::new(InputKey::Down, KeyMods::NONE)
        };
        let input = FrameInput {
            key_events: vec![KeyEvent::Press(repeat), press(InputKey::Enter)],
            ..Default::default()
        };
        assert!(input.pressed(InputKey::Down));
        assert!(!input.pressed_fresh(InputKey::Down));
        assert!(input.pressed_fresh(InputKey::Enter));
        let fresh: Vec<InputKey> = input.fresh_keys().collect();
        assert_eq!(fresh, [InputKey::Enter]);
    }

    #[test]
    fn an_empty_frame_reports_nothing() {
        let input = FrameInput::default();
        assert_eq!(input.fresh_keys().next(), None);
        assert!(!input.typed_any());
        assert_eq!(input.key_presses().count(), 0);
    }
}
