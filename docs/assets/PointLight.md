<!-- Auto-generated - do not edit. -->

# PointLight

A light shining equally in every direction from one point.

Its brightness falls with the square of the distance, as real light does:
`intensity / d^2`, eased to zero at `range` by the window
`1 - (d / range)^4`. At one meter a light of intensity 1 is as bright as a
[`DirectionalLight`](DirectionalLight.md) of intensity 1 (a candela to its
lux), and at three meters it takes an intensity of 9.

The forward renderer lights every surface from all declared point lights (up
to a large per-scene budget). Secondary effects (volumetric fog, SDF
raymarching, and reflection-probe capture) still consider only the first 8.

## Parameters

- `position`: An array of 3 floats. World-space position of the light source. Defaults to `[0.0, 2.5, 0.0]`.
- `color`: An array of 3 floats. Linear-space RGB color of the light. Defaults to `[1.0, 1.0, 1.0]`.
- `intensity`: A float. Brightness one meter away, as a multiplier on the color. Defaults to `18.0`.
- `range`: A float. Maximum reach in world units; the light is zero from this distance on. A shorter range costs less and dims only the last stretch. Defaults to `6.0`.
