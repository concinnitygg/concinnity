<!-- Auto-generated - do not edit. -->

# Decal

A projected texture stamped onto whatever scene geometry sits inside the
decal's oriented box.

The decal is a box volume positioned by `position`/`rotation_deg`/`size` in
world space. The texture is projected down the box's local +Y axis onto the
local X-Z plane and stamped onto the surfaces inside the box; anything
outside the box is unaffected. Surfaces near the box's top and bottom faces
fade out so the stamp doesn't show a hard edge on a curved surface.

The defaults orient the decal as a ground stamp: a flat 1×1 m square laid on
the world X-Z plane, projecting down from +Y. To stamp a wall, rotate so
local +Y points into the surface (e.g. `rotation_deg:[0,0,90]` for a +X
wall).

A decal replaces the base color of the opaque surfaces it stamps, so it is
lit and shadowed as they are.

Limits:
- A decal changes base color only. The surface keeps its roughness,
  metallic value and normals, so a decal on a metallic surface only tints
  its reflections and looks faint.
- Grass blades, [`SdfVolume`](SdfVolume.md) surfaces, water and glass take no
  decals.
- A world holds any number of decals, and the ones out of view cost next to
  nothing. A view shows at most 4096 at once, the ones that look largest.
  The last 512 of those places fade, so past 3584 in view the smallest are
  partly faded. A decal smaller than about two pixels across fades too.
- The WebGPU renderer draws no decals.

## Parameters

- `texture`: A string. The [Texture](Texture.md) asset projected onto the scene. Optional.
- `position`: An array of 3 floats. World-space position of the decal box's center. Defaults to `[0.0, 0.0, 0.0]`.
- `rotation_deg`: An array of 3 floats. Euler rotation in degrees [pitch, yaw, roll], YXZ order, same as [Prop](Prop.md). Defaults to `[0.0, 0.0, 0.0]`.
- `size`: An array of 3 floats. Local-space box extents. Local +Y is the projection axis; the texture is sampled on the local X-Z plane. A non-positive component disables the decal. Defaults to `[1.0, 1.0, 1.0]`.
- `tint`: An array of 4 floats. Linear-space RGBA tint multiplied with the sampled texture. The alpha channel scales how much of the surface the decal covers, so `[1,1,1,0]` hides the decal. Defaults to `[1.0, 1.0, 1.0, 1.0]`.
- `visible`: A boolean. When false the decal is skipped each frame. Defaults to `true`.
