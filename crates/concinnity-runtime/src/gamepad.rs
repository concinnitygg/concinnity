//! The gilrs adapter: OS gamepad events converted to the engine's `PadEvent` and
//! folded into a `PadState`.

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::components::GamepadButton;
use concinnity_engine::input::pad::{PadAxis, PadEvent, PadState};
use concinnity_engine::input::system::PadSource;

// The OS-facing gamepad event source. Construction is deferred to the first
// poll so a world without a step never starts the platform's HID machinery;
// an init failure (no HID access) logs once and leaves gamepads inert.
#[derive(Debug, Default)]
pub(crate) struct GamepadSource {
    gilrs: Option<gilrs::Gilrs>,
    tried: bool,
}

impl PadSource for GamepadSource {
    // Drain pending OS gamepad events into `state`.
    fn poll(&mut self, state: &mut PadState) {
        if !self.tried {
            self.tried = true;
            match gilrs::Gilrs::new() {
                Ok(gilrs) => {
                    // Seed pads that were already connected before init.
                    for (id, _) in gilrs.gamepads() {
                        state.ingest(PadEvent::Connected {
                            pad: u32::saturating_from(usize::from(id)),
                        });
                    }
                    self.gilrs = Some(gilrs);
                }
                Err(e) => tracing::warn!("gamepad input unavailable: {e}"),
            }
        }
        let Some(gilrs) = self.gilrs.as_mut() else {
            return;
        };
        while let Some(event) = gilrs.next_event() {
            if let Some(pad_event) = convert(&event) {
                state.ingest(pad_event);
            }
        }
    }
}

// A gilrs event as a `PadEvent`, or `None` for event kinds and buttons the
// engine does not consume. Triggers arrive as buttons (gilrs applies its press
// threshold), so they bind like any other button.
fn convert(event: &gilrs::Event) -> Option<PadEvent> {
    let pad = u32::saturating_from(usize::from(event.id));
    Some(match event.event {
        gilrs::EventType::ButtonPressed(b, _) => PadEvent::Button {
            pad,
            button: button_of(b)?,
            pressed: true,
        },
        gilrs::EventType::ButtonReleased(b, _) => PadEvent::Button {
            pad,
            button: button_of(b)?,
            pressed: false,
        },
        gilrs::EventType::AxisChanged(a, value, _) => PadEvent::Axis {
            pad,
            axis: axis_of(a)?,
            value,
        },
        gilrs::EventType::Connected => PadEvent::Connected { pad },
        gilrs::EventType::Disconnected => PadEvent::Disconnected { pad },
        _ => return None,
    })
}

// gilrs names the shoulder row LeftTrigger/LeftTrigger2 (bumper/trigger); map
// both onto the engine's Shoulder/Trigger naming. Mode (the vendor button) is
// dropped: the OS commonly reserves it.
fn button_of(button: gilrs::Button) -> Option<GamepadButton> {
    Some(match button {
        gilrs::Button::South => GamepadButton::South,
        gilrs::Button::East => GamepadButton::East,
        gilrs::Button::West => GamepadButton::West,
        gilrs::Button::North => GamepadButton::North,
        gilrs::Button::LeftTrigger => GamepadButton::LeftShoulder,
        gilrs::Button::LeftTrigger2 => GamepadButton::LeftTrigger,
        gilrs::Button::RightTrigger => GamepadButton::RightShoulder,
        gilrs::Button::RightTrigger2 => GamepadButton::RightTrigger,
        gilrs::Button::LeftThumb => GamepadButton::LeftStick,
        gilrs::Button::RightThumb => GamepadButton::RightStick,
        gilrs::Button::DPadUp => GamepadButton::DpadUp,
        gilrs::Button::DPadDown => GamepadButton::DpadDown,
        gilrs::Button::DPadLeft => GamepadButton::DpadLeft,
        gilrs::Button::DPadRight => GamepadButton::DpadRight,
        gilrs::Button::Start => GamepadButton::Start,
        gilrs::Button::Select => GamepadButton::Select,
        _ => return None,
    })
}

fn axis_of(axis: gilrs::Axis) -> Option<PadAxis> {
    Some(match axis {
        gilrs::Axis::LeftStickX => PadAxis::LeftX,
        gilrs::Axis::LeftStickY => PadAxis::LeftY,
        gilrs::Axis::RightStickX => PadAxis::RightX,
        gilrs::Axis::RightStickY => PadAxis::RightY,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const GILRS_BUTTONS: [gilrs::Button; 20] = [
        gilrs::Button::South,
        gilrs::Button::East,
        gilrs::Button::North,
        gilrs::Button::West,
        gilrs::Button::C,
        gilrs::Button::Z,
        gilrs::Button::LeftTrigger,
        gilrs::Button::LeftTrigger2,
        gilrs::Button::RightTrigger,
        gilrs::Button::RightTrigger2,
        gilrs::Button::Select,
        gilrs::Button::Start,
        gilrs::Button::Mode,
        gilrs::Button::LeftThumb,
        gilrs::Button::RightThumb,
        gilrs::Button::DPadUp,
        gilrs::Button::DPadDown,
        gilrs::Button::DPadLeft,
        gilrs::Button::DPadRight,
        gilrs::Button::Unknown,
    ];

    // Every engine button is reachable from exactly one OS button, so a binding
    // to any of them can fire and no two pad buttons alias.
    #[test]
    fn every_engine_button_has_exactly_one_os_button() {
        for &engine in GamepadButton::ALL {
            let sources: Vec<_> = GILRS_BUTTONS
                .iter()
                .filter(|&&b| button_of(b) == Some(engine))
                .collect();
            assert_eq!(sources.len(), 1, "{engine:?} maps from {sources:?}");
        }
    }

    #[test]
    fn the_shoulder_row_splits_into_bumpers_and_triggers() {
        assert_eq!(
            button_of(gilrs::Button::LeftTrigger),
            Some(GamepadButton::LeftShoulder)
        );
        assert_eq!(
            button_of(gilrs::Button::LeftTrigger2),
            Some(GamepadButton::LeftTrigger)
        );
        assert_eq!(
            button_of(gilrs::Button::RightTrigger),
            Some(GamepadButton::RightShoulder)
        );
        assert_eq!(
            button_of(gilrs::Button::RightTrigger2),
            Some(GamepadButton::RightTrigger)
        );
    }

    // The vendor button is reserved by the OS, and buttons the engine has no
    // name for are dropped rather than aliased onto one it does.
    #[test]
    fn reserved_and_unnamed_buttons_are_dropped() {
        for b in [
            gilrs::Button::Mode,
            gilrs::Button::C,
            gilrs::Button::Z,
            gilrs::Button::Unknown,
        ] {
            assert_eq!(button_of(b), None, "{b:?}");
        }
    }

    #[test]
    fn only_the_two_sticks_map_to_axes() {
        assert_eq!(axis_of(gilrs::Axis::LeftStickX), Some(PadAxis::LeftX));
        assert_eq!(axis_of(gilrs::Axis::LeftStickY), Some(PadAxis::LeftY));
        assert_eq!(axis_of(gilrs::Axis::RightStickX), Some(PadAxis::RightX));
        assert_eq!(axis_of(gilrs::Axis::RightStickY), Some(PadAxis::RightY));
        for a in [
            gilrs::Axis::LeftZ,
            gilrs::Axis::RightZ,
            gilrs::Axis::DPadX,
            gilrs::Axis::DPadY,
            gilrs::Axis::Unknown,
        ] {
            assert_eq!(axis_of(a), None, "{a:?}");
        }
    }
}
