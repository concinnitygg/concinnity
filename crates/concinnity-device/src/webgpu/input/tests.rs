use super::*;

fn key_down<'a>(code: &'a str, key: &'a str, mods: Mods) -> DomInput<'a> {
    DomInput::KeyDown {
        code,
        key,
        mods,
        repeat: false,
        composing: false,
    }
}

fn click(button: i16) -> DomInput<'static> {
    DomInput::ButtonDown {
        button,
        offset: (0.0, 0.0),
        mouse: true,
    }
}

fn moved(movement: (f64, f64)) -> DomInput<'static> {
    DomInput::Move {
        offset: (0.0, 0.0),
        movement,
        button: -1,
        buttons: 0,
    }
}

// A button pressed (`buttons` holding it) or released while another is held.
fn chord(button: i16, buttons: u16) -> DomInput<'static> {
    DomInput::Move {
        offset: (0.0, 0.0),
        movement: (0.0, 0.0),
        button,
        buttons,
    }
}

const CTRL: Mods = Mods {
    ctrl: true,
    shift: false,
    alt: false,
    meta: false,
};

// An input that wants the pointer and holds it.
fn captured(menu_mode: bool) -> WebInput {
    let mut input = WebInput::new(false);
    input.set_menu_mode(menu_mode);
    input.request_capture();
    assert_eq!(input.frame_request(), Some(LockRequest::Lock));
    input.apply(DomInput::LockChanged(true));
    input
}

#[test]
fn codes_name_physical_keys() {
    assert_eq!(key_from_code("KeyA"), Some(InputKey::A));
    assert_eq!(key_from_code("KeyZ"), Some(InputKey::Z));
    assert_eq!(key_from_code("Digit0"), Some(InputKey::Num0));
    assert_eq!(key_from_code("Digit9"), Some(InputKey::Num9));
    assert_eq!(key_from_code("Equal"), Some(InputKey::Equals));
    assert_eq!(key_from_code("Backquote"), Some(InputKey::Backtick));
    assert_eq!(key_from_code("NumpadEnter"), Some(InputKey::Enter));
    for (left, right, key) in [
        ("ShiftLeft", "ShiftRight", InputKey::Shift),
        ("ControlLeft", "ControlRight", InputKey::Control),
        ("AltLeft", "AltRight", InputKey::Alt),
    ] {
        assert_eq!(key_from_code(left), Some(key));
        assert_eq!(key_from_code(right), Some(key));
    }
    for unbound in ["F5", "Numpad1", "KeyAB", "Key", "MetaLeft", "Escape"] {
        assert_eq!(key_from_code(unbound), None, "{unbound}");
    }
}

// Every key the engine binds is reachable from some code.
#[test]
fn every_input_key_has_a_code() {
    let codes = [
        "Space",
        "Tab",
        "Enter",
        "Backspace",
        "Delete",
        "ShiftLeft",
        "ControlLeft",
        "AltLeft",
        "ArrowUp",
        "ArrowDown",
        "ArrowLeft",
        "ArrowRight",
        "Home",
        "End",
        "PageUp",
        "PageDown",
        "Minus",
        "Equal",
        "BracketLeft",
        "BracketRight",
        "Backslash",
        "Semicolon",
        "Quote",
        "Comma",
        "Period",
        "Slash",
        "Backquote",
    ];
    let letters = ('A'..='Z').map(|c| format!("Key{c}"));
    let digits = ('0'..='9').map(|c| format!("Digit{c}"));
    let mapped: Vec<_> = letters
        .chain(digits)
        .chain(codes.iter().map(ToString::to_string))
        .filter_map(|code| key_from_code(&code))
        .collect();
    for key in InputKey::ALL {
        assert!(mapped.contains(key), "{key:?}");
    }
}

#[test]
fn the_platform_decides_whether_meta_is_command() {
    assert!(meta_is_command("MacIntel"));
    assert!(meta_is_command("iPhone"));
    assert!(!meta_is_command("Win32"));
    assert!(!meta_is_command("Linux x86_64"));
    assert!(!meta_is_command(""));
}

// A printable key presses, holds and types; the browser's own action for it
// is suppressed. Named keys only press.
#[test]
fn a_key_presses_holds_and_types() {
    let mut input = WebInput::new(false);
    let response = input.apply(key_down("KeyQ", "q", Mods::default()));
    assert!(response.prevent_default);
    input.apply(key_down("Enter", "Enter", Mods::default()));
    let snapshot = input.take();
    assert!(snapshot.held.contains(InputKey::Q));
    assert_eq!(
        snapshot.key_events,
        [
            KeyEvent::press(InputKey::Q),
            KeyEvent::Text('q'),
            KeyEvent::press(InputKey::Enter),
        ]
    );
    input.apply(DomInput::KeyUp { code: "KeyQ" });
    let snapshot = input.take();
    assert!(!snapshot.held.contains(InputKey::Q));
    assert!(snapshot.key_events.is_empty());
}

// Text a layout types on a key the engine does not bind still arrives.
#[test]
fn an_unbound_key_still_types() {
    let mut input = WebInput::new(false);
    let response = input.apply(key_down("Numpad7", "7", Mods::default()));
    assert!(response.prevent_default);
    assert_eq!(input.take().key_events, [KeyEvent::Text('7')]);
    let response = input.apply(key_down("F5", "F5", Mods::default()));
    assert!(
        !response.prevent_default,
        "a key the engine ignores is the browser's"
    );
}

// A repeat queues another press without changing what is held; a composing
// key is the IME's.
#[test]
fn repeats_queue_and_compositions_are_skipped() {
    let mut input = WebInput::new(false);
    input.apply(DomInput::KeyDown {
        code: "KeyA",
        key: "a",
        mods: Mods::default(),
        repeat: true,
        composing: false,
    });
    let snapshot = input.take();
    assert!(!snapshot.held.contains(InputKey::A));
    assert!(matches!(
        snapshot.key_events[0],
        KeyEvent::Press(KeyPress { repeat: true, .. })
    ));
    let response = input.apply(DomInput::KeyDown {
        code: "KeyA",
        key: "a",
        mods: Mods::default(),
        repeat: false,
        composing: true,
    });
    assert_eq!(response, Response::default());
    assert!(input.take().key_events.is_empty());
}

// Ctrl chords are shortcuts the browser keeps, and type nothing; AltGr, which
// reports Ctrl and Alt together, types.
#[test]
fn shortcuts_stay_the_browsers_and_altgr_types() {
    let mut input = WebInput::new(false);
    let response = input.apply(key_down("KeyR", "r", CTRL));
    assert!(!response.prevent_default);
    assert_eq!(
        input.take().key_events,
        [KeyEvent::Press(KeyPress::new(InputKey::R, KeyMods::CTRL))]
    );
    let altgr = Mods { alt: true, ..CTRL };
    let response = input.apply(key_down("KeyQ", "@", altgr));
    assert!(response.prevent_default);
    assert_eq!(input.take().key_events.last(), Some(&KeyEvent::Text('@')));
}

// On an Apple platform Meta is Command: held while down, set on a chord's
// press, and a Command chord holds no key. Elsewhere Meta is not Command.
#[test]
fn meta_is_command_only_on_apple() {
    let meta = Mods {
        meta: true,
        ..Mods::default()
    };
    let mut apple = WebInput::new(true);
    apple.apply(key_down("MetaLeft", "Meta", meta));
    apple.apply(key_down("KeyW", "w", meta));
    let snapshot = apple.take();
    assert!(snapshot.cmd);
    assert!(
        !snapshot.held.contains(InputKey::W),
        "a Command chord holds nothing"
    );
    assert_eq!(
        snapshot.key_events,
        [KeyEvent::Press(KeyPress::new(InputKey::W, KeyMods::CMD))],
        "and types nothing"
    );
    apple.apply(DomInput::KeyUp { code: "MetaLeft" });
    assert!(!apple.take().cmd);

    let mut other = WebInput::new(false);
    other.apply(key_down("MetaLeft", "Meta", meta));
    other.apply(key_down("KeyW", "w", meta));
    let snapshot = other.take();
    assert!(!snapshot.cmd);
    assert!(snapshot.held.contains(InputKey::W));
}

// Holding Escape or F1 pulses once, not on every repeat.
#[test]
fn repeats_do_not_pulse() {
    let mut input = WebInput::new(false);
    for code in ["Escape", "F1"] {
        input.apply(DomInput::KeyDown {
            code,
            key: code,
            mods: Mods::default(),
            repeat: true,
            composing: false,
        });
    }
    let snapshot = input.take();
    assert!(!snapshot.escape && !snapshot.hud_toggle);
}

#[test]
fn auxiliary_buttons_are_middle_back_and_forward() {
    assert!(is_auxiliary(1) && is_auxiliary(3) && is_auxiliary(4));
    assert!(!is_auxiliary(0) && !is_auxiliary(2));
}

#[test]
fn escape_and_f1_pulse_once() {
    let mut input = WebInput::new(false);
    let escape = input.apply(key_down("Escape", "Escape", Mods::default()));
    assert!(!escape.prevent_default);
    let f1 = input.apply(key_down("F1", "F1", Mods::default()));
    assert!(f1.prevent_default, "the browser's help page stays closed");
    let snapshot = input.take();
    assert!(snapshot.escape && snapshot.hud_toggle);
    assert!(snapshot.key_events.is_empty());
    let snapshot = input.take();
    assert!(!snapshot.escape && !snapshot.hud_toggle);
}

// Losing the keyboard lets every key and the button go, since their releases
// will never arrive.
#[test]
fn blur_lets_everything_go() {
    let mut input = WebInput::new(true);
    input.apply(key_down("KeyW", "w", Mods::default()));
    input.apply(key_down("MetaLeft", "Meta", Mods::default()));
    input.apply(click(0));
    input.apply(DomInput::Blur);
    let snapshot = input.take();
    assert_eq!(snapshot.held, HeldKeys::NONE);
    assert!(!snapshot.cmd && !snapshot.left_button_down);
}

// The pointer is placed in the content box, inside the canvas's padding.
#[test]
fn the_pointer_is_measured_from_the_content_box() {
    let mut input = WebInput::new(false);
    input.set_content((4.0, 6.0), 100.0);
    input.apply(DomInput::Move {
        offset: (14.5, 26.0),
        movement: (3.0, 3.0),
        button: -1,
        buttons: 0,
    });
    let snapshot = input.take();
    assert_eq!(
        (snapshot.mouse_x, snapshot.mouse_y),
        (10.5, 20.0),
        "to the fraction"
    );
    assert_eq!((snapshot.mouse_dx, snapshot.mouse_dy), (0.0, 0.0));
}

// A press clicks once and holds until its release; a touch places the
// pointer where it lands.
#[test]
fn buttons_click_and_hold() {
    let mut input = WebInput::new(false);
    input.apply(DomInput::ButtonDown {
        button: 0,
        offset: (7.0, 9.0),
        mouse: true,
    });
    let snapshot = input.take();
    assert!(snapshot.left_click && snapshot.left_button_down);
    assert_eq!((snapshot.mouse_x, snapshot.mouse_y), (7.0, 9.0));
    let snapshot = input.take();
    assert!(!snapshot.left_click && snapshot.left_button_down);
    input.apply(DomInput::ButtonUp {
        buttons: 0,
        touch_gesture: false,
    });
    assert!(!input.take().left_button_down);
    input.apply(click(2));
    let snapshot = input.take();
    assert!(snapshot.right_click && !snapshot.left_click);
}

// A notch scrolls as far as a desktop notch, whether reported in pixels
// with a legacy notch delta or in lines; precise pixels pass through; a page
// is the canvas's height; a scroll down is positive; and Ctrl with the wheel
// stays the browser's zoom.
#[test]
fn the_wheel_scrolls_as_far_as_on_the_desktop() {
    let mut input = WebInput::new(false);
    input.set_content((0.0, 0.0), 300.0);
    let wheel = |delta_y, mode, legacy_delta_y| DomInput::Wheel {
        delta_y,
        mode,
        legacy_delta_y,
        ctrl: false,
    };
    let notch_down = wheel_notches_to_scroll_delta(-1.0);
    assert!(input.apply(wheel(100.0, 0, Some(-120.0))).prevent_default);
    assert_eq!(input.take().scroll_delta, notch_down, "a notch in pixels");
    input.apply(wheel(LINES_PER_NOTCH, 1, Some(-120.0)));
    assert_eq!(input.take().scroll_delta, notch_down, "a notch in lines");
    input.apply(wheel(7.5, 0, Some(-22.5)));
    input.apply(wheel(2.5, 0, None));
    assert_eq!(input.take().scroll_delta, 10.0, "precise pixels");
    input.apply(wheel(1.0, 2, None));
    assert_eq!(input.take().scroll_delta, 300.0, "a page");
    let zoom = input.apply(DomInput::Wheel {
        delta_y: 1.0,
        mode: 0,
        legacy_delta_y: None,
        ctrl: true,
    });
    assert!(!zoom.prevent_default);
    assert_eq!(input.take().scroll_delta, 0.0, "a zoom does not scroll");
}

#[test]
fn the_pointer_is_outside_only_while_free_and_off_the_canvas() {
    let mut input = WebInput::new(false);
    assert!(!input.cursor_outside());
    input.apply(DomInput::Hover(false));
    assert!(input.cursor_outside());
    let mut input = captured(false);
    input.apply(DomInput::Hover(false));
    assert!(!input.cursor_outside());
}

// A wanted capture asks for the lock once; while captured, motion arrives
// as deltas (bar the jump into the lock) and clicks and the wheel do not.
#[test]
fn a_captured_pointer_moves_the_camera() {
    let mut input = captured(false);
    assert_eq!(input.frame_request(), None, "held, so nothing to ask");
    input.apply(moved((500.0, 500.0)));
    input.apply(moved((2.0, -3.5)));
    input.apply(click(0));
    input.apply(DomInput::Wheel {
        delta_y: 5.0,
        mode: 0,
        legacy_delta_y: None,
        ctrl: false,
    });
    let snapshot = input.take();
    assert_eq!((snapshot.mouse_dx, snapshot.mouse_dy), (2.0, -3.5));
    assert!(!snapshot.left_click);
    assert_eq!(snapshot.scroll_delta, 0.0);
}

// A request waiting on the browser is not repeated; a refused one waits for
// a click, which asks again from the gesture instead of clicking.
#[test]
fn a_refused_lock_waits_for_a_click() {
    let mut input = WebInput::new(false);
    input.request_capture();
    assert_eq!(input.frame_request(), Some(LockRequest::Lock));
    assert_eq!(input.frame_request(), None, "still pending");
    input.apply(DomInput::LockRefused);
    assert_eq!(input.frame_request(), None, "refused");
    let response = input.apply(click(0));
    assert_eq!(response.lock, Some(LockRequest::Lock));
    assert!(!input.take().left_click, "the click took the pointer");
}

// Outside a menu, letting go of the lock (Escape) frees the pointer without
// an Escape pulse, and the next click takes it back.
#[test]
fn outside_a_menu_a_click_recaptures() {
    let mut input = captured(false);
    input.apply(DomInput::LockChanged(false));
    assert!(!input.take().escape);
    assert_eq!(input.frame_request(), None, "no lock without a click");
    assert_eq!(input.apply(click(0)).lock, Some(LockRequest::Lock));
}

// In a menu, letting go of the lock is the menu's one Escape, even where the
// browser also delivers the Escape key that let go. Until the menu opens and
// releases the capture, the frame does not ask for the lock again.
#[test]
fn in_a_menu_letting_go_is_escape() {
    let mut input = captured(true);
    input.apply(key_down("Escape", "Escape", Mods::default()));
    assert!(!input.take().escape, "the lock change is the Escape");
    input.apply(DomInput::LockChanged(false));
    assert!(input.take().escape);
    input.set_camera_capture(true);
    assert_eq!(input.frame_request(), None, "no lock without a gesture");

    // The menu opens: a click is a UI click.
    input.set_camera_capture(false);
    let response = input.apply(click(0));
    assert_eq!(response.lock, None);
    assert!(input.take().left_click);

    // The menu closes: the frame asks for the lock, and a refused request is
    // asked again by the next click, which only takes the pointer.
    input.set_camera_capture(true);
    assert_eq!(input.frame_request(), Some(LockRequest::Lock));
    input.apply(DomInput::LockRefused);
    let response = input.apply(click(0));
    assert_eq!(response.lock, Some(LockRequest::Lock));
    assert!(!input.take().left_click);
}

// A secondary press is a UI signal only: it never asks for the lock.
#[test]
fn a_right_click_never_takes_the_pointer() {
    for menu_mode in [false, true] {
        let mut input = WebInput::new(false);
        input.set_menu_mode(menu_mode);
        input.request_capture();
        input.apply(DomInput::LockRefused);
        assert_eq!(input.apply(click(2)).lock, None);
        assert!(input.take().right_click);
    }
}

// A lock that lands after the engine let go of the capture is given back.
#[test]
fn a_late_lock_is_released() {
    let mut input = WebInput::new(false);
    input.set_menu_mode(true);
    input.set_camera_capture(true);
    assert_eq!(input.frame_request(), Some(LockRequest::Lock));
    input.set_camera_capture(false);
    input.apply(DomInput::LockChanged(true));
    assert_eq!(input.frame_request(), Some(LockRequest::Unlock));
}

// A button pressed while another is held arrives as a move; the primary
// button is held only while the browser reports it, so a cancel or a release
// inside a chord lets it go.
#[test]
fn chords_and_cancels_keep_the_buttons_true() {
    let mut input = WebInput::new(false);
    input.apply(click(0));
    input.apply(chord(2, 0b11));
    let snapshot = input.take();
    assert!(snapshot.right_click && snapshot.left_button_down);
    input.apply(chord(0, 0b10));
    assert!(!input.take().left_button_down, "released inside the chord");
    input.apply(chord(2, 0));
    assert!(!input.take().right_click, "a release does not click");

    input.apply(click(0));
    input.apply(DomInput::ButtonUp {
        buttons: 0,
        touch_gesture: false,
    });
    assert!(!input.take().left_button_down, "canceled");
}

// Releasing Command lets go of every key its chord may have hidden the
// release of, but not of the other modifiers.
#[test]
fn releasing_command_lets_go_of_hidden_keys() {
    let mut input = WebInput::new(true);
    input.apply(key_down("KeyW", "w", Mods::default()));
    input.apply(key_down("ShiftLeft", "Shift", Mods::default()));
    input.apply(key_down("MetaLeft", "Meta", Mods::default()));
    input.apply(DomInput::KeyUp { code: "MetaLeft" });
    let snapshot = input.take();
    assert!(!snapshot.held.contains(InputKey::W));
    assert!(snapshot.held.contains(InputKey::Shift));
    assert!(!snapshot.cmd);
}

// The engine releasing the lock unlocks once, and that unlock is not taken
// as the user's Escape.
#[test]
fn the_engine_releases_the_lock_without_an_escape() {
    let mut input = captured(true);
    input.set_camera_capture(false);
    assert_eq!(input.frame_request(), Some(LockRequest::Unlock));
    assert_eq!(input.frame_request(), None);
    input.apply(DomInput::LockChanged(false));
    assert!(!input.take().escape);
    assert_eq!(input.frame_request(), None);
}

// A refusal waits for a click, but the engine asking for capture again (or
// a menu closing) is reason to ask at the next frame.
#[test]
fn asking_again_clears_a_refusal() {
    let mut input = WebInput::new(false);
    input.request_capture();
    assert_eq!(input.frame_request(), Some(LockRequest::Lock));
    input.apply(DomInput::LockRefused);
    input.request_capture();
    assert_eq!(input.frame_request(), Some(LockRequest::Lock));

    input.set_menu_mode(true);
    input.apply(DomInput::LockRefused);
    input.set_camera_capture(false);
    input.set_camera_capture(true);
    assert_eq!(input.frame_request(), Some(LockRequest::Lock));
}

// A chord's primary press is no gesture to the browser, so it asks for no
// lock and stays a click.
#[test]
fn a_chord_asks_for_no_lock() {
    let mut input = WebInput::new(false);
    input.request_capture();
    input.apply(DomInput::LockRefused);
    assert_eq!(input.apply(chord(0, 0b11)).lock, None);
    assert!(input.take().left_click);
    assert_eq!(input.frame_request(), None, "still waiting for a click");
}

// A tap is no gesture until it lifts: it never asks for the lock, always
// clicks, and its release asks for a wanted fullscreen.
#[test]
fn a_tap_clicks_and_its_release_is_the_gesture() {
    let mut input = WebInput::new(false);
    input.request_capture();
    input.apply(DomInput::LockRefused);
    let _ = input.set_fullscreen(true);
    let tap = input.apply(DomInput::ButtonDown {
        button: 0,
        offset: (5.0, 5.0),
        mouse: false,
    });
    assert_eq!(tap.lock, None);
    assert_eq!(tap.fullscreen, None);
    assert!(input.take().left_click);
    let lift = input.apply(DomInput::ButtonUp {
        buttons: 0,
        touch_gesture: true,
    });
    assert_eq!(lift.fullscreen, Some(FullscreenRequest::Enter));
    let mouse_up = input.apply(DomInput::ButtonUp {
        buttons: 0,
        touch_gesture: false,
    });
    assert_eq!(mouse_up.fullscreen, None);
}

// A fullscreen the browser refused is asked again by the next press or key,
// but not by Escape or a repeat.
#[test]
fn a_gesture_asks_for_a_wanted_fullscreen() {
    let mut input = WebInput::new(false);
    assert!(input.apply(click(0)).fullscreen.is_none(), "not wanted");
    assert_eq!(input.set_fullscreen(true), Some(FullscreenRequest::Enter));
    assert!(input.apply(click(0)).fullscreen.is_some());
    assert!(
        input
            .apply(key_down("KeyA", "a", Mods::default()))
            .fullscreen
            .is_some()
    );
    assert!(
        input
            .apply(key_down("Escape", "Escape", Mods::default()))
            .fullscreen
            .is_none()
    );
    input.apply(DomInput::FullscreenChanged(true));
    assert!(input.apply(click(0)).fullscreen.is_none(), "given");
    input.apply(DomInput::FullscreenChanged(false));
    assert!(
        input.apply(click(0)).fullscreen.is_none(),
        "the user left it"
    );
}
