<!-- Auto-generated - do not edit. -->

# ReflectionProbe

A localized reflection probe. The renderer captures the scene into a cubemap
from `position` and uses it for reflections on glossy surfaces inside the
influence box (`position` plus or minus `half_extents`), parallax-corrected
to that box.

Place several across a level, each with a tight box around a distinct space.
Overlapping boxes cross-fade. A world with no `ReflectionProbe` gets a few
automatic ones: one in each enclosed room found, then a small grid over the
rest of the scene.

A probe also lights the matte surfaces inside its box with the soft light it
captured, in place of the sky's. A closed room gets dark, and its lamps,
glowing surfaces and sun patches light the walls around them. Fit the box to
the room's inner walls: one much larger lights what is next door too. The
light reaches `blend_distance` past the box, so where the walls are thinner
than that, set `blend_distance` to their thickness, or the ground just outside
takes some of the room's light. A large or uneven room wants several probes
with overlapping boxes. Set `diffuse` to `false` for a probe that should only
give reflections. The automatic probes give reflections alone, so place a
probe in each room that needs its own light.

The light is captured once, when the world loads. In a world whose
[`SkyRotation`](SkyRotation.md) turns, every probe leaves it to the sky. Where
the sun, a lamp or a wall moves in another way, the old light stays, so set
`diffuse` to `false` there.

`capture_distance` limits how far a probe captures, which suits a room.
`blend_distance` widens the fade past the box, for neighbors that meet in
open space. `sky_fallback` off keeps the probe's capture, not the sky, for
surfaces far past an enclosed space's box.

## Parameters

- `position`: An array of 3 floats. World-space capture point the cubemap is rendered from. Put it at roughly eye height in open space (not inside geometry) for the area it serves. Defaults to `[0.0, 1.7, 0.0]`.
- `half_extents`: An array of 3 floats. Half-size of the influence box around `position`, per axis. A surface inside `position` plus or minus `half_extents` may select this probe, and the box is the parallax-correction volume. Make it span the local space the probe represents (e.g. a room's walls). Defaults to `[10.0, 5.0, 10.0]`.
- `capture_distance`: A float. How far the capture reaches, in world units: an object lying wholly farther than this from `position` along the axis a cube face looks down is left out of that face, so the capture covers a cube of this half-size around `position`. An object that straddles the distance is captured whole, never cut, and the sky shows wherever an object was left out. `null` (the default) captures without limit.
- `blend_distance`: A float. How far past the influence box the probe's influence reaches, in meters, the same on every axis. A surface fades from this probe's reflection into its neighbors' over that distance either side of the box surface. `null` (the default) is a fifth of the box's smallest half-extent.
- `sky_fallback`: A boolean. Whether a surface outside every probe's influence, for which this is the nearest probe, fades from this capture to the sky with distance from the box. `false` keeps this capture at any distance, for probes covering enclosed spaces the sky cannot reach. Defaults to `true`.
- `diffuse`: A boolean. Whether the probe lights the matte surfaces inside its box, in place of the sky's soft light. `false` leaves them the sky's and gives reflections alone. Defaults to `true`.
