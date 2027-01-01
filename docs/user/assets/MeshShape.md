<!-- Auto-generated - do not edit. -->

# MeshShape

One shape built by a named generator, then placed, repeated and mirrored.

A [`ProceduralMesh`](ProceduralMesh.md) is a shape, and each of its `cuts` is
another. The generator builds the shape around the origin; `scale`,
`rotation_deg` and `position` then place it, `repeat` copies it, and
`mirror` reflects the result.

The generators:

- `box`, `cylinder`, `sphere`, `plane`, `room`, `water_grid`: standard
  shapes, sized by the fields that name them.
- `extrude`: `profile` as an `[x, z]` outline, given `height` along Y.
- `lathe`: `profile` as an `[radius, y]` outline, turned around the Y axis.
- `loft`: a skin over the outlines in `sections`, which stand along Z.
- `sweep`: `profile` as an `[x, y]` outline, carried along `path`. Where the
  path starts, X points to the left of travel and Y points up, or along Z if
  the path starts straight up or down. The outline then turns with the path.

Textures repeat once per world unit across a shape, in whole repeats around
a `cylinder`, `sphere` or `lathe` so they meet themselves. `scale` stretches
them with the shape. `wrap_once` fits one picture around a sphere.

Every outline closes from its last point back to its first, and may run in
either direction.

## Parameters

- `generator`: A string. Generator name (required): `box`, `cylinder`, `sphere`, `plane`, `room`, `water_grid`, `extrude`, `lathe`, `loft` or `sweep`. Defaults to `""`.
- `half_width`: A float. Half-width along X, in world units. Defaults to 8 for `room`, 1 for `plane` and 10 for `water_grid`.
- `half_depth`: A float. Half-depth along Z, in world units. Defaults to 10 for `room`, 1 for `plane` and 10 for `water_grid`.
- `ceiling_height`: A float. Ceiling height for the `room` generator, in world units. Defaults to 3.5.
- `half_extents`: An array of 3 floats. Half-extents `[x, y, z]` for the `box` generator. Optional.
- `radius`: A float. Radius for the `cylinder` and `sphere` generators. Optional.
- `height`: A float. Height for the `cylinder` and `extrude` generators. Optional.
- `segments`: An integer. Number of segments around the `cylinder`, `sphere` and `lathe` generators. Defaults to 32 for `lathe` and 16 for the others.
- `rings`: An integer. Number of horizontal rings on the `sphere` generator. Optional.
- `wrap_once`: A boolean. Whether a texture wraps a `sphere` once, the way a globe's map does, instead of repeating. Defaults to `false`.
- `subdivisions`: An integer. Grid subdivisions for the `water_grid` generator. For `loft` and `sweep`, the steps between one section or path point and the next: more than 1 bends the shape through them in a smooth curve instead of straight runs. Optional.
- `profile`: An array of arrays of 2 floats. 2D outline `[[a, b], ...]` for the `extrude`, `lathe` and `sweep` generators, and for each `loft` section without `points` of its own. Optional.
- `corner_radius`: A float. Corner-rounding radius for the outline of the `extrude`, `lathe` and `sweep` generators. 0 keeps sharp corners. A `lathe` turns the corners into its edges, and keeps those on the axis sharp. Optional.
- `corner_segments`: An integer. Number of segments used to round each corner. Optional.
- `edge_radius`: A float. Radius of the round on the edges of the `box`, `cylinder` and `extrude` generators, in world units. 0 keeps sharp edges. On an `extrude` it rounds the rims of the two ends, and `corner_radius` the edges along the height. The shape stays the same size, and a radius too large for it is reduced to fit. On a shape in `cuts`, whatever its generator, it rounds the rims the cut leaves in flat faces instead. Defaults to `0.0`.
- `edge_segments`: An integer. Number of faces across each rounded edge, 1 to 8. Defaults to `3`.
- `sections`: An array of [LoftSection](LoftSection.md) objects. The outlines the `loft` generator skins over, in order of increasing `z`. They all need the same number of points. Defaults to `[]`.
- `path`: An array of arrays of 3 floats. The points `[[x, y, z], ...]` the `sweep` generator follows, with the outline's X to the left of travel and its Y up. A path that ends where it starts closes into a loop. Defaults to `[]`.
- `smooth_angle`: A float. The angle in degrees at which an edge turns sharp, for the `lathe`, `loft` and `sweep` generators. Faces that meet at less are shaded as one rounded surface; 0 shades every face flat. Defaults to `40.0`.
- `position`: An array of 3 floats. Where the shape sits, in the mesh's own space. Defaults to `[0.0, 0.0, 0.0]`.
- `rotation_deg`: An array of 3 floats. Euler rotation in degrees `[pitch, yaw, roll]`, YXZ order, same as [Prop](Prop.md). Defaults to `[0.0, 0.0, 0.0]`.
- `scale`: An array of 3 floats. Scale along each axis, applied before the rotation. Defaults to `[1.0, 1.0, 1.0]`.
- `repeat`: An array of [MeshRepeat](MeshRepeat.md) objects. Copies of the placed shape. Each entry copies everything the ones before it made, so two entries make a grid. Defaults to `[]`.
- `mirror`: An array of strings (see [MirrorAxis](MirrorAxis.md)). Axes to reflect the shape across, each adding the mirror image. A shape with a flat side on the mirror plane joins its image there without a seam, so half a symmetric shape is enough. The edges around that side stay sharp, so a rounded shape joins too. The exceptions are a side along a `sweep` and a flat wall of a `cylinder` or `lathe` with few `segments`: their rounded edges leave a groove there. Defaults to `[]`.
