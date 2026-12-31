# 19. Input

The backend's event pump produces a raw input snapshot. The input system runs
right after graphics, merges the gamepad, and publishes `FrameInput` and cursor
state.

| Group       | Contents                                                              |
| ----------- | --------------------------------------------------------------------- |
| Actions     | Forward, backward, left, right, sprint, jump, interact.              |
| Modifiers   | Ctrl, shift, alt, command.                                            |
| Analog      | Move and look axes.                                                   |
| Navigation  | Directional pulses, confirm, back.                                    |
| Mouse       | Delta, scroll, position, button state and clicks.                     |
| Other       | Escape, HUD toggle, viewport and inset, per-frame key events.         |

**Bindings.** Keyboard actions and gamepad buttons are rebindable and persisted in
settings; escape and start are fixed. `KeyBinding` assets fire an action once per
press while the cursor is free and no text input has focus.

**Gamepads.** The most recently used pad wins; a disconnect zeroes its state. Sticks
use a radial dead zone with rescaling and a squared response curve for look.
D-pad and stick produce navigation pulses with hold-to-repeat and hysteresis.

**Text input.** Click to focus, typed characters, and basic editing keys.
