# 27. Settings and persistence

## 27.1 Settings

Choices made in the in-engine settings menu persist to a `settings` file under the
writable root, as CBOR: binary, but **self-describing**. Adding or removing a setting
never invalidates an existing file; a missing field takes its default and an unknown
field is ignored. The blob's positional format would be wrong here, since settings
persist across builds. Every field is optional, and absent means "use the world's
authored value".

Settings are grouped into video, audio, and controls. Graphics settings apply in
one of three ways:

| Class            | Applied                                                                    | Examples                                                 |
| ---------------- | -------------------------------------------------------------------------- | -------------------------------------------------------- |
| Live             | This frame.                                                                | FPS cap, HUD toggles, shadow cascade count.              |
| Restart-required | Sized once at backend init.                                                | Render scale, upscaler backend, anisotropy.              |
| Preset-governed  | Clamped by the preset; a manual change goes Custom at the same ceiling.    | Shadow settings, effect quality.                         |

The quality preset resolves at first launch from the GPU tier ([12.17](rendering-techniques.md#1217-quality-tiers)) and is saved
once.

A launch option that sets a setting (the quality preset, graphics API, window mode,
vsync, frame-rate cap, upscaling, ray-traced reflections or DLSS preset) fixes it for
the whole run: its row shows the option's value, grayed and inert, and the value is
never saved. A preset given at launch also fixes every row the preset governs.

## 27.2 Saves

Save files live under the writable root as CBOR, for the same reason. Behaviors save
variables and once-flags (keyed by asset and content hash); stories save an
auto-slot and three numbered slots. Preview sessions keep their saves in memory for
the session, so the save UI works against real-looking state while real saves are
never touched.
