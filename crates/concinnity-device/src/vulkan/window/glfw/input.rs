// What GLFW's window events do to the engine's input: the keys held and
// pressed, the cursor's position or motion, the buttons and the wheel, between
// one `take` and the next.

use concinnity_core::math::narrow_f32;
use concinnity_engine::components::{InputKey, KeyEvent, KeyMods, KeyPress};
use concinnity_engine::input::snapshot::{InputSnapshot, wheel_notches_to_scroll_delta};

// What the window must do after an event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    None,
    Close,
    // Escape let go of a captured cursor.
    ReleaseCursor,
}

// The input gathered since the engine last took it.
#[derive(Debug, Default)]
pub(super) struct GlfwInput {
    snapshot: InputSnapshot,
    // The last cursor position while captured, to turn positions into deltas.
    last_cursor: Option<(f64, f64)>,
    captured: bool,
    // A togglable menu coexists with a captured camera (a MainMenu over a
    // Camera3D world), so Escape goes to the engine instead of releasing the
    // cursor.
    menu_mode: bool,
}

impl GlfwInput {
    pub(super) fn captured(&self) -> bool {
        self.captured
    }

    // Start or stop reading the cursor as relative motion.
    pub(super) fn set_captured(&mut self, captured: bool) {
        self.captured = captured;
        self.last_cursor = None;
    }

    pub(super) fn set_menu_mode(&mut self, on: bool) {
        self.menu_mode = on;
    }

    // Fold one event into the input.
    pub(super) fn apply(&mut self, event: &glfw::WindowEvent) -> Effect {
        use glfw::{Action, MouseButton, WindowEvent as E};
        let input = &mut self.snapshot;
        match *event {
            E::Close => return Effect::Close,
            E::Key(glfw::Key::Escape, _, Action::Press, _) => {
                if self.menu_mode || !self.captured {
                    input.escape = true;
                } else {
                    self.set_captured(false);
                    return Effect::ReleaseCursor;
                }
            }
            E::Key(glfw::Key::F1, _, Action::Press, _) => input.hud_toggle = true,
            E::Key(key, _, action, mods) => {
                let Some(key) = key_from_glfw(key) else {
                    return Effect::None;
                };
                // Every press queues, auto-repeats included; only a fresh
                // press or a release changes what is held.
                if action != Action::Release {
                    input.key_events.push(KeyEvent::Press(KeyPress {
                        key,
                        mods: key_mods(mods),
                        repeat: action == Action::Repeat,
                    }));
                }
                if action != Action::Repeat {
                    input.held.set(key, action == Action::Press);
                }
            }
            // The printable glyph for text fields; editing keys travel as presses.
            E::Char(c) if !c.is_control() => input.key_events.push(KeyEvent::Text(c)),
            E::CursorPos(x, y) if self.captured => {
                if let Some((lx, ly)) = self.last_cursor {
                    input.mouse_dx += narrow_f32(x - lx);
                    input.mouse_dy += narrow_f32(y - ly);
                }
                self.last_cursor = Some((x, y));
            }
            // Window coordinates, top-left origin, which is the overlay space as is.
            E::CursorPos(x, y) => {
                input.mouse_x = narrow_f32(x);
                input.mouse_y = narrow_f32(y);
            }
            E::MouseButton(MouseButton::Button1, Action::Press, _) if !self.captured => {
                input.left_click = true;
                input.left_button_down = true;
            }
            // A right press is only a UI signal (context menus); it never
            // begins a drag or recaptures the cursor.
            E::MouseButton(MouseButton::Button2, Action::Press, _) if !self.captured => {
                input.right_click = true;
            }
            // Always ends a drag, even one begun before a capture, so the flag
            // never sticks across the transition.
            E::MouseButton(MouseButton::Button1, Action::Release, _) => {
                input.left_button_down = false;
            }
            E::Scroll(_, notches) if !self.captured => {
                input.scroll_delta += wheel_notches_to_scroll_delta(narrow_f32(notches));
            }
            _ => {}
        }
        Effect::None
    }

    // The input so far. Held keys, the held button and the cursor position
    // persist, since GLFW sends nothing while they stay put; the pulses and
    // the accumulated motion start over.
    pub(super) fn take(&mut self) -> InputSnapshot {
        let input = &mut self.snapshot;
        let snapshot = InputSnapshot {
            key_events: std::mem::take(&mut input.key_events),
            ..input.clone()
        };
        input.left_click = false;
        input.right_click = false;
        input.hud_toggle = false;
        input.escape = false;
        input.mouse_dx = 0.0;
        input.mouse_dy = 0.0;
        input.scroll_delta = 0.0;
        snapshot
    }
}

// The modifiers GLFW reports with a key event. Super belongs to the desktop
// shell on Linux, so `cmd` is never set.
fn key_mods(mods: glfw::Modifiers) -> KeyMods {
    KeyMods {
        shift: mods.contains(glfw::Modifiers::Shift),
        ctrl: mods.contains(glfw::Modifiers::Control),
        alt: mods.contains(glfw::Modifiers::Alt),
        cmd: false,
    }
}

// Map a GLFW key to an `InputKey`, or `None` for one the engine does not bind.
fn key_from_glfw(key: glfw::Key) -> Option<InputKey> {
    KEYS.iter().find(|(g, _)| *g == key).map(|&(_, k)| k)
}

// The GLFW keys the engine binds. Left and right Shift, Control and Alt each
// map to one key.
const KEYS: [(glfw::Key, InputKey); 66] = {
    use glfw::Key as G;
    [
        (G::A, InputKey::A),
        (G::B, InputKey::B),
        (G::C, InputKey::C),
        (G::D, InputKey::D),
        (G::E, InputKey::E),
        (G::F, InputKey::F),
        (G::G, InputKey::G),
        (G::H, InputKey::H),
        (G::I, InputKey::I),
        (G::J, InputKey::J),
        (G::K, InputKey::K),
        (G::L, InputKey::L),
        (G::M, InputKey::M),
        (G::N, InputKey::N),
        (G::O, InputKey::O),
        (G::P, InputKey::P),
        (G::Q, InputKey::Q),
        (G::R, InputKey::R),
        (G::S, InputKey::S),
        (G::T, InputKey::T),
        (G::U, InputKey::U),
        (G::V, InputKey::V),
        (G::W, InputKey::W),
        (G::X, InputKey::X),
        (G::Y, InputKey::Y),
        (G::Z, InputKey::Z),
        (G::Num0, InputKey::Num0),
        (G::Num1, InputKey::Num1),
        (G::Num2, InputKey::Num2),
        (G::Num3, InputKey::Num3),
        (G::Num4, InputKey::Num4),
        (G::Num5, InputKey::Num5),
        (G::Num6, InputKey::Num6),
        (G::Num7, InputKey::Num7),
        (G::Num8, InputKey::Num8),
        (G::Num9, InputKey::Num9),
        (G::Space, InputKey::Space),
        (G::Tab, InputKey::Tab),
        (G::Enter, InputKey::Enter),
        (G::Backspace, InputKey::Backspace),
        (G::Delete, InputKey::Delete),
        (G::LeftShift, InputKey::Shift),
        (G::RightShift, InputKey::Shift),
        (G::LeftControl, InputKey::Control),
        (G::RightControl, InputKey::Control),
        (G::LeftAlt, InputKey::Alt),
        (G::RightAlt, InputKey::Alt),
        (G::Up, InputKey::Up),
        (G::Down, InputKey::Down),
        (G::Left, InputKey::Left),
        (G::Right, InputKey::Right),
        (G::Home, InputKey::Home),
        (G::End, InputKey::End),
        (G::PageUp, InputKey::PageUp),
        (G::PageDown, InputKey::PageDown),
        (G::Minus, InputKey::Minus),
        (G::Equal, InputKey::Equals),
        (G::LeftBracket, InputKey::LeftBracket),
        (G::RightBracket, InputKey::RightBracket),
        (G::Backslash, InputKey::Backslash),
        (G::Semicolon, InputKey::Semicolon),
        (G::Apostrophe, InputKey::Quote),
        (G::Comma, InputKey::Comma),
        (G::Period, InputKey::Period),
        (G::Slash, InputKey::Slash),
        (G::GraveAccent, InputKey::Backtick),
    ]
};

#[cfg(test)]
mod tests;
