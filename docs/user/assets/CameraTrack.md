<!-- Auto-generated - do not edit. -->

# CameraTrack

Drives the world's [`Camera3D`](Camera3D.md) along a scripted path, so a
fly-through visits the same poses on every machine that runs it.

One per world. While it drives, the camera ignores its `controller` and
physics.

`travel` is where the camera goes and `turn` is where it looks, played
against one clock from the camera's authored pose. A list that runs out
holds its last value. A leg marked `cut` jumps instead of moving.

The track drives the camera until it is removed, as by a
[Behavior](Behavior.md)'s `despawn`. The camera's `controller` then takes over.

With a `subject`, the track films an unparented [Prop](Prop.md) in third
person: `travel` carries the prop, `turn` aims the camera, and `boom` sets
the camera's distance and framing.

The clock is the fixed simulation step, and it freezes while a world-pausing
screen is open.

## Parameters

- `travel`: An array of [CameraTravel](CameraTravel.md) objects. Where the camera goes, leg by leg. Defaults to `[]`.
- `turn`: An array of [CameraTurn](CameraTurn.md) objects. Where the camera looks, leg by leg. Played against the same clock as `travel` and independent of it, so the camera can turn one way while traveling another. Defaults to `[]`.
- `subject`: A string. The [Prop](Prop.md) the track carries and films, or unset for a track that carries the camera itself.
- `boom`: An array of [CameraBoom](CameraBoom.md) objects. How the camera frames the `subject`, leg by leg, on the same clock as the other two lists. Used only with a `subject`. Defaults to `[]`.
- `carry_from_seconds`: A float. Seconds into the track before which it only films its `subject`, which moves by itself: rolled by its physics, steered by its drive. From then the track carries it, picking it up where it is and as fast as it is going and easing it onto travel's path over the next few seconds, so neither its position nor its speed jumps. `0` carries it from the start. Defaults to `0.0`.
- `carry_until_seconds`: A float. Seconds into the track from which it lets go of its `subject` again: its physics and its drive move it once more, going as fast as it was carried, and the track only films it. `0` carries it to the end. Defaults to `0.0`.
