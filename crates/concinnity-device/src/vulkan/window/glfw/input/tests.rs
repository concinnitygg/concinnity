use super::*;
use glfw::{Action, Key, Modifiers, MouseButton, WindowEvent as E};

fn key(key: Key, action: Action, mods: Modifiers) -> E {
    E::Key(key, 0, action, mods)
}

fn press(k: Key) -> E {
    key(k, Action::Press, Modifiers::empty())
}

fn button(button: MouseButton, action: Action) -> E {
    E::MouseButton(button, action, Modifiers::empty())
}

fn captured() -> GlfwInput {
    let mut input = GlfwInput::default();
    input.set_captured(true);
    input
}

#[test]
fn a_close_event_asks_the_window_to_close() {
    assert_eq!(GlfwInput::default().apply(&E::Close), Effect::Close);
}

#[test]
fn escape_pulses_while_the_cursor_is_free() {
    let mut input = GlfwInput::default();
    assert_eq!(input.apply(&press(Key::Escape)), Effect::None);
    assert!(input.take().escape);
    assert!(!input.take().escape, "a pulse lasts one take");
}

#[test]
fn escape_releases_a_captured_cursor_without_pulsing() {
    let mut input = captured();
    assert_eq!(input.apply(&press(Key::Escape)), Effect::ReleaseCursor);
    assert!(!input.captured());
    assert!(!input.take().escape);
}

#[test]
fn escape_release_turns_motion_back_into_position() {
    let mut input = captured();
    input.apply(&E::CursorPos(100.0, 100.0));
    input.apply(&press(Key::Escape));
    input.apply(&E::CursorPos(130.0, 90.0));
    let taken = input.take();
    assert_eq!((taken.mouse_x, taken.mouse_y), (130.0, 90.0));
    assert_eq!((taken.mouse_dx, taken.mouse_dy), (0.0, 0.0));
}

#[test]
fn escape_goes_to_the_menu_while_captured_in_menu_mode() {
    let mut input = captured();
    input.set_menu_mode(true);
    assert_eq!(input.apply(&press(Key::Escape)), Effect::None);
    assert!(input.captured());
    assert!(input.take().escape);
}

#[test]
fn f1_pulses_the_hud_toggle() {
    let mut input = GlfwInput::default();
    input.apply(&press(Key::F1));
    assert!(input.take().hud_toggle);
    assert!(!input.take().hud_toggle);
}

#[test]
fn a_key_is_held_from_its_press_to_its_release() {
    let mut input = GlfwInput::default();
    input.apply(&key(Key::W, Action::Press, Modifiers::Shift));
    input.apply(&key(Key::W, Action::Repeat, Modifiers::empty()));
    let held = input.take();
    assert!(held.held.contains(InputKey::W));
    assert_eq!(
        held.key_events,
        [
            KeyEvent::Press(KeyPress {
                key: InputKey::W,
                mods: KeyMods {
                    shift: true,
                    ..KeyMods::NONE
                },
                repeat: false,
            }),
            KeyEvent::Press(KeyPress {
                key: InputKey::W,
                mods: KeyMods::NONE,
                repeat: true,
            }),
        ]
    );

    assert!(input.take().held.contains(InputKey::W), "held across takes");
    input.apply(&key(Key::W, Action::Release, Modifiers::empty()));
    let released = input.take();
    assert!(!released.held.contains(InputKey::W));
    assert!(released.key_events.is_empty(), "a release queues no press");
}

#[test]
fn a_key_the_engine_does_not_bind_is_ignored() {
    let mut input = GlfwInput::default();
    assert_eq!(input.apply(&press(Key::F12)), Effect::None);
    assert_eq!(input.take(), InputSnapshot::default());
}

#[test]
fn printable_characters_queue_as_text() {
    let mut input = GlfwInput::default();
    input.apply(&E::Char('a'));
    input.apply(&E::Char('\u{8}'));
    assert_eq!(input.take().key_events, [KeyEvent::Text('a')]);
}

#[test]
fn a_free_cursor_reports_its_position() {
    let mut input = GlfwInput::default();
    input.apply(&E::CursorPos(12.5, 40.0));
    let taken = input.take();
    assert_eq!((taken.mouse_x, taken.mouse_y), (12.5, 40.0));
    assert_eq!((taken.mouse_dx, taken.mouse_dy), (0.0, 0.0));
    let again = input.take();
    assert_eq!((again.mouse_x, again.mouse_y), (12.5, 40.0), "persists");
}

#[test]
fn a_captured_cursor_accumulates_motion_from_its_second_position() {
    let mut input = captured();
    input.apply(&E::CursorPos(100.0, 100.0));
    input.apply(&E::CursorPos(103.0, 98.0));
    input.apply(&E::CursorPos(105.0, 99.0));
    let taken = input.take();
    assert_eq!((taken.mouse_dx, taken.mouse_dy), (5.0, -1.0));
    assert_eq!((taken.mouse_x, taken.mouse_y), (0.0, 0.0));
    assert_eq!(input.take().mouse_dx, 0.0, "motion starts over each take");
}

#[test]
fn a_new_capture_forgets_the_last_position() {
    let mut input = captured();
    input.apply(&E::CursorPos(100.0, 100.0));
    input.set_captured(true);
    input.apply(&E::CursorPos(400.0, 300.0));
    assert_eq!(input.take().mouse_dx, 0.0);
}

#[test]
fn a_left_press_clicks_and_holds_until_released() {
    let mut input = GlfwInput::default();
    input.apply(&button(MouseButton::Button1, Action::Press));
    let pressed = input.take();
    assert!(pressed.left_click && pressed.left_button_down);
    let held = input.take();
    assert!(!held.left_click && held.left_button_down);
    input.apply(&button(MouseButton::Button1, Action::Release));
    assert!(!input.take().left_button_down);
}

#[test]
fn a_right_press_clicks_without_holding() {
    let mut input = GlfwInput::default();
    input.apply(&button(MouseButton::Button2, Action::Press));
    let taken = input.take();
    assert!(taken.right_click && !taken.left_button_down);
    assert!(!input.take().right_click);
}

#[test]
fn a_captured_cursor_neither_clicks_nor_scrolls() {
    let mut input = captured();
    input.apply(&button(MouseButton::Button1, Action::Press));
    input.apply(&button(MouseButton::Button2, Action::Press));
    input.apply(&E::Scroll(0.0, 1.0));
    assert_eq!(input.take(), InputSnapshot::default());
}

#[test]
fn a_release_while_captured_ends_a_drag_begun_before_it() {
    let mut input = GlfwInput::default();
    input.apply(&button(MouseButton::Button1, Action::Press));
    input.set_captured(true);
    input.apply(&button(MouseButton::Button1, Action::Release));
    assert!(!input.take().left_button_down);
}

#[test]
fn the_wheel_accumulates_until_taken() {
    let mut input = GlfwInput::default();
    input.apply(&E::Scroll(0.0, 1.0));
    input.apply(&E::Scroll(0.0, 2.0));
    assert_eq!(
        input.take().scroll_delta,
        wheel_notches_to_scroll_delta(3.0)
    );
    assert_eq!(input.take().scroll_delta, 0.0);
}

#[test]
fn editing_keys_decode_as_presses() {
    // Editing and navigation keys travel as presses; printable glyphs arrive
    // separately as characters.
    for (glfw_key, key) in [
        (Key::Backspace, InputKey::Backspace),
        (Key::Delete, InputKey::Delete),
        (Key::Left, InputKey::Left),
        (Key::Right, InputKey::Right),
        (Key::Home, InputKey::Home),
        (Key::End, InputKey::End),
        (Key::PageUp, InputKey::PageUp),
        (Key::PageDown, InputKey::PageDown),
    ] {
        assert_eq!(key_from_glfw(glfw_key), Some(key));
    }
}

// Both sides of each modifier decode as one key, so it is held and pressed
// like any other and can be bound to an action.
#[test]
fn modifiers_decode_as_keys() {
    for (left, right, key) in [
        (Key::LeftShift, Key::RightShift, InputKey::Shift),
        (Key::LeftControl, Key::RightControl, InputKey::Control),
        (Key::LeftAlt, Key::RightAlt, InputKey::Alt),
    ] {
        assert_eq!(key_from_glfw(left), Some(key));
        assert_eq!(key_from_glfw(right), Some(key));
    }
}

#[test]
fn key_mods_read_each_flag_but_super() {
    assert_eq!(key_mods(Modifiers::empty()), KeyMods::NONE);
    assert_eq!(key_mods(Modifiers::Control), KeyMods::CTRL);
    assert_eq!(key_mods(Modifiers::Super), KeyMods::NONE);
    let both = key_mods(Modifiers::Shift | Modifiers::Alt);
    assert!(both.shift && both.alt && !both.ctrl);
}

// Each GLFW key decodes to its own engine key, but for the two sides of a
// modifier, which share one.
#[test]
fn every_bound_key_decodes_to_its_own_engine_key() {
    for (i, &(glfw_key, key)) in KEYS.iter().enumerate() {
        assert_eq!(key_from_glfw(glfw_key), Some(key));
        let shared = KEYS[..i].iter().filter(|(_, k)| *k == key).count();
        let modifier = matches!(key, InputKey::Shift | InputKey::Control | InputKey::Alt);
        assert!(
            shared == 0 || (modifier && shared == 1),
            "{key:?} bound twice"
        );
    }
}
