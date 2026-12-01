//! What the canvas's DOM events do to the engine's input: the keys and
//! buttons held, the pointer's position or motion, the wheel, and when the
//! pointer should be locked to the canvas for a captured camera.
//!
//! A browser locks the pointer only on its own terms: a request needs a recent
//! user gesture, the answer comes later as an event, and the user can let go
//! of the lock at any time (Escape always does). So capture is kept as two
//! states, the one the engine wants and the one the browser has, and the
//! difference becomes a [`LockRequest`] at the next frame or gesture.

use concinnity_core::math::narrow_f32;
use concinnity_engine::components::{InputKey, KeyEvent, KeyMods, KeyPress};
use concinnity_engine::input::held_keys::HeldKeys;
use concinnity_engine::input::snapshot::{InputSnapshot, wheel_notches_to_scroll_delta};

use super::fullscreen::{Fullscreen, FullscreenRequest};

// The lines a wheel notch scrolls, for a wheel that reports in lines
// (Firefox), so a notch scrolls as far as it does on the desktop.
const LINES_PER_NOTCH: f64 = 3.0;

// The legacy `wheelDeltaY` of one notch of a notched wheel.
const LEGACY_NOTCH: f64 = 120.0;

/// The modifier flags a DOM keyboard or wheel event carries.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[expect(clippy::struct_excessive_bools, reason = "one flag per modifier key")]
pub(super) struct Mods {
    pub(super) shift: bool,
    pub(super) ctrl: bool,
    pub(super) alt: bool,
    pub(super) meta: bool,
}

/// One DOM event the canvas listens for, as plain data. Positions are the
/// event's offset from the canvas's padding edge, and motions, in CSS pixels.
#[derive(Debug, Clone, Copy)]
pub(super) enum DomInput<'a> {
    /// `keydown`: the physical key's `code`, the `key` it produced, and
    /// whether it repeated or is part of an IME composition.
    KeyDown {
        code: &'a str,
        key: &'a str,
        mods: Mods,
        repeat: bool,
        composing: bool,
    },
    /// `keyup`.
    KeyUp { code: &'a str },
    /// `pointermove`, with the motion since the last one. A button pressed
    /// or released while another is held (a chord) arrives as a move whose
    /// `button` is the one that changed (otherwise -1); `buttons` is the
    /// bitmask held after it (1 primary, 2 secondary, 4 middle).
    Move {
        offset: (f64, f64),
        movement: (f64, f64),
        button: i16,
        buttons: u16,
    },
    /// `pointerdown` of a `button` (0 primary, 2 secondary), by a mouse or by
    /// a touch or pen, whose press is no user gesture to the browser.
    ButtonDown {
        button: i16,
        offset: (f64, f64),
        mouse: bool,
    },
    /// `pointerup` or `pointercancel`, with the buttons still held. A touch or
    /// pen's `pointerup` is its user gesture.
    ButtonUp { buttons: u16, touch_gesture: bool },
    /// `wheel`: the vertical delta in units of `mode` (0 pixels, 1 lines,
    /// 2 pages), the legacy `wheelDeltaY` where the browser has it (120 per
    /// notch of a notched wheel, positive away from the user), and whether
    /// Ctrl was held.
    Wheel {
        delta_y: f64,
        mode: u32,
        legacy_delta_y: Option<f64>,
        ctrl: bool,
    },
    /// `pointerenter` (true) or `pointerleave` (false).
    Hover(bool),
    /// `pointerlockchange`: whether the canvas now holds the lock.
    LockChanged(bool),
    /// `pointerlockerror`: the browser refused a lock request.
    LockRefused,
    /// `fullscreenchange`: whether the canvas now fills the screen.
    FullscreenChanged(bool),
    /// `blur`: the canvas lost the keyboard, so every key is let go.
    Blur,
}

/// A change the page should make to the pointer lock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LockRequest {
    Lock,
    Unlock,
}

/// What a listener does after an event: whether the browser's own action
/// (scrolling, a context menu, a help page) is suppressed, and the lock or
/// fullscreen request the event, as a user gesture, may make.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct Response {
    pub(super) prevent_default: bool,
    pub(super) lock: Option<LockRequest>,
    pub(super) fullscreen: Option<FullscreenRequest>,
}

impl Response {
    fn prevented() -> Self {
        Self {
            prevent_default: true,
            ..Self::default()
        }
    }
}

/// The input a canvas has gathered since the engine last took it, and the
/// pointer-capture state between the engine and the browser.
#[derive(Debug)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent pointer and capture states of the canvas"
)]
pub(super) struct WebInput {
    snapshot: InputSnapshot,
    // Command is the shortcut modifier: Meta on Apple platforms, where it is
    // the Command key; elsewhere Meta is the desktop shell's.
    meta_is_command: bool,
    // Where the content box starts inside the padding edge the pointer
    // offsets are measured from, and its height, in CSS pixels.
    content_origin: (f64, f64),
    content_height: f64,
    hovered: bool,
    // A togglable menu coexists with a captured camera: Escape is the
    // engine's, and a click is a UI click rather than a recapture.
    menu_mode: bool,
    // Capture as the engine wants it, and the lock as the browser has it.
    wants_capture: bool,
    captured: bool,
    // A lock request the browser has not answered yet.
    lock_pending: bool,
    // The browser refused the last request, or the user let go of the lock:
    // only a click asks again.
    lock_refused: bool,
    // An unlock this side asked for, so its change is not the user's.
    unlock_pending: bool,
    // The first motion after a lock can carry the jump to the lock.
    discard_next_motion: bool,
    fullscreen: Fullscreen,
}

impl WebInput {
    pub(super) fn new(meta_is_command: bool) -> Self {
        Self {
            snapshot: InputSnapshot::default(),
            meta_is_command,
            content_origin: (0.0, 0.0),
            content_height: 0.0,
            hovered: true,
            menu_mode: false,
            wants_capture: false,
            captured: false,
            lock_pending: false,
            lock_refused: false,
            unlock_pending: false,
            discard_next_motion: false,
            fullscreen: Fullscreen::default(),
        }
    }

    /// Take the content box's `origin` inside the padding edge and its
    /// `height`, both in CSS pixels, as the canvas was last measured.
    pub(super) fn set_content(&mut self, origin: (f64, f64), height: f64) {
        self.content_origin = origin;
        self.content_height = height;
    }

    /// Ask for the pointer to be captured, as soon as the browser allows.
    pub(super) fn request_capture(&mut self) {
        self.wants_capture = true;
        self.lock_refused = false;
    }

    pub(super) fn set_menu_mode(&mut self, on: bool) {
        self.menu_mode = on;
    }

    /// Capture or release the pointer as a menu closes or opens. Called every
    /// frame, so only a change is acted on.
    pub(super) fn set_camera_capture(&mut self, capture: bool) {
        if capture != self.wants_capture {
            self.wants_capture = capture;
            self.lock_refused = false;
        }
    }

    /// Want the canvas to fill the screen or not, and the request to make of
    /// the page now; one the browser refuses is asked again by a gesture.
    pub(super) fn set_fullscreen(&mut self, wanted: bool) -> Option<FullscreenRequest> {
        self.fullscreen.set_wanted(wanted)
    }

    /// Whether the pointer is off the canvas, so an in-engine cursor should
    /// not draw. Never while captured.
    pub(super) fn cursor_outside(&self) -> bool {
        !self.hovered && !self.captured
    }

    /// The lock request this frame should make to bring the lock to what the
    /// engine wants. A request the browser refused waits for a click.
    pub(super) fn frame_request(&mut self) -> Option<LockRequest> {
        if self.wants_capture && !self.captured && !self.lock_pending && !self.lock_refused {
            self.lock_pending = true;
            return Some(LockRequest::Lock);
        }
        if !self.wants_capture && self.captured && !self.unlock_pending {
            self.unlock_pending = true;
            return Some(LockRequest::Unlock);
        }
        None
    }

    /// Take the input gathered since the last call. Held keys, the held
    /// button and the pointer position persist; pulses and deltas restart.
    pub(super) fn take(&mut self) -> InputSnapshot {
        let snapshot = InputSnapshot {
            key_events: core::mem::take(&mut self.snapshot.key_events),
            ..self.snapshot.clone()
        };
        let input = &mut self.snapshot;
        input.left_click = false;
        input.right_click = false;
        input.hud_toggle = false;
        input.escape = false;
        input.mouse_dx = 0.0;
        input.mouse_dy = 0.0;
        input.scroll_delta = 0.0;
        snapshot
    }

    /// Fold one DOM event into the input.
    pub(super) fn apply(&mut self, event: DomInput<'_>) -> Response {
        match event {
            DomInput::KeyDown {
                code,
                key,
                mods,
                repeat,
                composing,
            } => {
                let mut response = self.key_down(code, key, mods, repeat, composing);
                // Escape is no user gesture, and leaves fullscreen.
                response.fullscreen = self.gesture_fullscreen(code != "Escape" && !repeat);
                response
            }
            DomInput::KeyUp { code } => {
                if let Some(key) = key_from_code(code) {
                    self.snapshot.held.set(key, false);
                }
                if self.is_command(code) {
                    self.command_released();
                }
                Response::default()
            }
            DomInput::Move {
                offset,
                movement,
                button,
                buttons,
            } => {
                self.pointer_moved(offset, movement);
                self.buttons_held(buttons);
                // A chord's press is no user gesture to the browser, so it asks
                // for no lock.
                if button >= 0 && buttons & button_bit(button) != 0 {
                    self.button_down(button, offset, false);
                }
                Response::default()
            }
            DomInput::ButtonDown {
                button,
                offset,
                mouse,
            } => {
                let mut response = self.button_down(button, offset, mouse);
                response.fullscreen = self.gesture_fullscreen(mouse);
                response
            }
            DomInput::ButtonUp {
                buttons,
                touch_gesture,
            } => {
                self.buttons_held(buttons);
                Response {
                    fullscreen: self.gesture_fullscreen(touch_gesture),
                    ..Response::default()
                }
            }
            DomInput::Wheel {
                delta_y,
                mode,
                legacy_delta_y,
                ctrl,
            } => {
                // Ctrl with the wheel (or a pinch) zooms the page, which stays the
                // browser's.
                if !self.captured && !ctrl {
                    self.snapshot.scroll_delta += self.wheel_scroll(delta_y, mode, legacy_delta_y);
                }
                Response {
                    prevent_default: !ctrl,
                    ..Response::default()
                }
            }
            DomInput::Hover(over) => {
                self.hovered = over;
                Response::default()
            }
            DomInput::LockChanged(locked) => {
                self.lock_changed(locked);
                Response::default()
            }
            DomInput::LockRefused => {
                self.lock_pending = false;
                self.lock_refused = true;
                Response::default()
            }
            DomInput::FullscreenChanged(held) => Response {
                fullscreen: self.fullscreen.changed(held),
                ..Response::default()
            },
            DomInput::Blur => {
                self.snapshot.held = HeldKeys::NONE;
                self.snapshot.cmd = false;
                self.snapshot.left_button_down = false;
                Response::default()
            }
        }
    }

    // The browser withholds the release of a key let go while Command was
    // down, so Command's own release lets go of every key it may have hidden.
    fn command_released(&mut self) {
        self.snapshot.cmd = false;
        let held = self.snapshot.held;
        self.snapshot.held = [InputKey::Shift, InputKey::Control, InputKey::Alt]
            .into_iter()
            .filter(|key| held.contains(*key))
            .fold(HeldKeys::NONE, HeldKeys::with);
    }

    // The primary button is held only while the browser reports it held, so a
    // release or cancel the input missed cannot leave it down.
    fn buttons_held(&mut self, buttons: u16) {
        if buttons & button_bit(0) == 0 {
            self.snapshot.left_button_down = false;
        }
    }

    fn is_command(&self, code: &str) -> bool {
        self.meta_is_command && matches!(code, "MetaLeft" | "MetaRight")
    }

    fn key_down(
        &mut self,
        code: &str,
        key: &str,
        mods: Mods,
        repeat: bool,
        composing: bool,
    ) -> Response {
        // An IME owns the keys of a composition.
        if composing {
            return Response::default();
        }
        let key_mods = KeyMods {
            shift: mods.shift,
            ctrl: mods.ctrl,
            alt: mods.alt,
            cmd: mods.meta && self.meta_is_command,
        };
        // Ctrl or Meta without AltGr (which reports Ctrl and Alt together) is a
        // shortcut: the browser keeps its own (reload, new tab, copy).
        let shortcut = mods.meta || (mods.ctrl && !mods.alt);
        match code {
            "Escape" => {
                // A held lock is the browser's to release on Escape; the change
                // arrives as a lock event, which is the menu's Escape.
                if !self.captured && !repeat {
                    self.snapshot.escape = true;
                }
                return Response::default();
            }
            "F1" => {
                self.snapshot.hud_toggle |= !repeat;
                return Response::prevented();
            }
            _ => {}
        }
        if self.is_command(code) {
            self.snapshot.cmd = true;
        }
        let mapped = key_from_code(code);
        if let Some(key) = mapped {
            self.snapshot.key_events.push(KeyEvent::Press(KeyPress {
                key,
                mods: key_mods,
                repeat,
            }));
            // A Command chord is a shortcut, so its press holds no key; the
            // browser withholds the key's release while Command is down.
            if !repeat && !key_mods.cmd {
                self.snapshot.held.set(key, true);
            }
        }
        let text = (!shortcut).then(|| typed_char(key)).flatten();
        if let Some(c) = text {
            self.snapshot.key_events.push(KeyEvent::Text(c));
        }
        Response {
            prevent_default: !shortcut && (mapped.is_some() || text.is_some()),
            ..Response::default()
        }
    }

    fn pointer_moved(&mut self, offset: (f64, f64), movement: (f64, f64)) {
        if self.captured {
            if self.discard_next_motion {
                self.discard_next_motion = false;
            } else {
                self.snapshot.mouse_dx += narrow_f32(movement.0);
                self.snapshot.mouse_dy += narrow_f32(movement.1);
            }
        } else {
            self.set_position(offset);
        }
    }

    fn set_position(&mut self, offset: (f64, f64)) {
        self.snapshot.mouse_x = narrow_f32(offset.0 - self.content_origin.0);
        self.snapshot.mouse_y = narrow_f32(offset.1 - self.content_origin.1);
    }

    // A press, which as a user `gesture` may ask for the lock.
    fn button_down(&mut self, button: i16, offset: (f64, f64), gesture: bool) -> Response {
        if self.captured {
            return Response::default();
        }
        // A touch or pen has no motion before it lands.
        self.set_position(offset);
        match button {
            0 => {
                let lock = if gesture { self.gesture_lock() } else { None };
                // A click that takes the pointer back only takes it, as a
                // captured window ignores clicks.
                if lock.is_none() {
                    self.snapshot.left_click = true;
                    self.snapshot.left_button_down = true;
                }
                Response {
                    lock,
                    ..Response::default()
                }
            }
            // A secondary press is only a UI signal: it never takes the pointer.
            2 => {
                self.snapshot.right_click = true;
                Response::default()
            }
            _ => Response::default(),
        }
    }

    // The fullscreen request a user `gesture` makes, for a wanted fullscreen
    // the browser has not given.
    fn gesture_fullscreen(&self, gesture: bool) -> Option<FullscreenRequest> {
        (gesture && self.fullscreen.gesture_request()).then_some(FullscreenRequest::Enter)
    }

    // A lock request a user gesture can make, past an earlier refusal.
    fn gesture_lock(&mut self) -> Option<LockRequest> {
        if !self.wants_capture || self.lock_pending {
            return None;
        }
        self.lock_refused = false;
        self.lock_pending = true;
        Some(LockRequest::Lock)
    }

    fn lock_changed(&mut self, locked: bool) {
        let was_captured = self.captured;
        self.captured = locked;
        self.lock_pending = false;
        if locked {
            self.lock_refused = false;
            self.discard_next_motion = true;
            self.snapshot.mouse_dx = 0.0;
            self.snapshot.mouse_dy = 0.0;
            return;
        }
        if self.unlock_pending {
            self.unlock_pending = false;
            return;
        }
        if was_captured {
            // The user let go of the lock, so only a click takes it back. A menu
            // takes that as its Escape and opens, releasing the capture.
            self.lock_refused = true;
            if self.menu_mode {
                self.snapshot.escape = true;
            }
        }
    }

    // The scroll a wheel delta makes, as far per notch as on the desktop: a
    // notched wheel reported in pixels counts by its legacy delta's notches,
    // and lines by the notch; other pixels are precise deltas, passed through
    // as on macOS; a page is the canvas's height.
    fn wheel_scroll(&self, delta: f64, mode: u32, legacy: Option<f64>) -> f32 {
        match mode {
            0 => match legacy.filter(|legacy| *legacy != 0.0 && legacy % LEGACY_NOTCH == 0.0) {
                Some(legacy) => wheel_notches_to_scroll_delta(narrow_f32(legacy / LEGACY_NOTCH)),
                None => narrow_f32(delta),
            },
            1 => wheel_notches_to_scroll_delta(narrow_f32(-delta / LINES_PER_NOTCH)),
            _ => narrow_f32(delta * self.content_height),
        }
    }
}

/// Whether a DOM `button` index is an auxiliary one (middle, back, forward),
/// whose browser actions (autoscroll, history navigation) a canvas keeps off.
pub(super) fn is_auxiliary(button: i16) -> bool {
    matches!(button, 1 | 3 | 4)
}

// The bit a DOM `button` index holds in a `buttons` mask.
fn button_bit(button: i16) -> u16 {
    match button {
        0 => 1,
        1 => 4,
        2 => 2,
        other => u32::try_from(other)
            .ok()
            .and_then(|shift| 1u16.checked_shl(shift))
            .unwrap_or(0),
    }
}

/// Whether the platform a browser reports (`navigator.platform`) is Apple's,
/// where the Meta key is Command.
pub(super) fn meta_is_command(platform: &str) -> bool {
    ["Mac", "iPhone", "iPad", "iPod"]
        .iter()
        .any(|prefix| platform.starts_with(prefix))
}

// The character a key typed, when its `key` is one printable character rather
// than a named key ("Enter", "Dead", "ArrowUp").
fn typed_char(key: &str) -> Option<char> {
    let mut chars = key.chars();
    let c = chars.next()?;
    (chars.next().is_none() && !c.is_control()).then_some(c)
}

// The `InputKey` at the physical key a DOM `code` names, or `None` for one the
// engine does not bind. Left and right Shift, Control and Alt each map to one
// key.
fn key_from_code(code: &str) -> Option<InputKey> {
    // Letters and digits are named for the key, like their `InputKey`s.
    let named = code
        .strip_prefix("Key")
        .or_else(|| code.strip_prefix("Digit"))
        .filter(|name| name.len() == 1);
    if let Some(name) = named {
        return InputKey::ALL
            .iter()
            .copied()
            .find(|key| key.name() == name || key.name().strip_prefix("Num") == Some(name));
    }
    Some(match code {
        "Space" => InputKey::Space,
        "Tab" => InputKey::Tab,
        "Enter" | "NumpadEnter" => InputKey::Enter,
        "Backspace" => InputKey::Backspace,
        "Delete" => InputKey::Delete,
        "ShiftLeft" | "ShiftRight" => InputKey::Shift,
        "ControlLeft" | "ControlRight" => InputKey::Control,
        "AltLeft" | "AltRight" => InputKey::Alt,
        "ArrowUp" => InputKey::Up,
        "ArrowDown" => InputKey::Down,
        "ArrowLeft" => InputKey::Left,
        "ArrowRight" => InputKey::Right,
        "Home" => InputKey::Home,
        "End" => InputKey::End,
        "PageUp" => InputKey::PageUp,
        "PageDown" => InputKey::PageDown,
        "Minus" => InputKey::Minus,
        "Equal" => InputKey::Equals,
        "BracketLeft" => InputKey::LeftBracket,
        "BracketRight" => InputKey::RightBracket,
        "Backslash" => InputKey::Backslash,
        "Semicolon" => InputKey::Semicolon,
        "Quote" => InputKey::Quote,
        "Comma" => InputKey::Comma,
        "Period" => InputKey::Period,
        "Slash" => InputKey::Slash,
        "Backquote" => InputKey::Backtick,
        _ => return None,
    })
}

#[cfg(test)]
mod tests;
