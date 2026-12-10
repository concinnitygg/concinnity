<!-- Auto-generated - do not edit. -->

# PropReflectionProbe

A reflection probe that rides on a [Prop](Prop.md) and is captured every
frame, so a mirror-like prop such as a chrome ball reflects its surroundings
wherever it goes.

The capture leaves out the prop itself and draws the opaque scene within
`capture_distance`, 200 m by default (`null` for all of it). It is skipped
where ray-traced reflections are on. A larger reflector seen up close may
want a `resolution` of 256.

```json
["PropReflectionProbe",{"prop":"car","resolution":256,"capture_distance":400.0}]
```

A world uses at most one.

## Parameters

- `prop`: A string. The [Prop](Prop.md) the probe rides on and reflects in. Optional.
- `resolution`: An integer. Edge of each cube face, in texels: a power of two from 16 to 512. Another value is rounded to the nearest power of two in that range. Defaults to `128`.
- `capture_distance`: A float. How far the capture reaches, in meters: an object lying wholly farther than this from the prop along the axis a cube face looks down is left out of that face, and the sky shows in its place. `null` captures without limit. Defaults to `200.0`.
