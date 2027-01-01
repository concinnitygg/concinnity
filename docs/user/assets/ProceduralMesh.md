<!-- Auto-generated - do not edit. -->

# ProceduralMesh

Geometry built by a named generator at compile time. Use for standard shapes
and for parts that a few outlines describe.

For custom / hand-authored geometry use [Mesh](Mesh.md) instead.

The mesh is one [`MeshShape`](MeshShape.md), whose fields sit at the top level,
less the shapes in `cuts`.

A tire, turned from half its cross-section and lying along Y:

```json
["ProceduralMesh",{"$id":"tire","generator":"lathe","segments":48,"profile":[[0.2,0],[0.33,0],[0.33,0.08],[0.3,0.11],[0.2,0.1]],"mirror":["y"]}]
```

A block with a row of three holes through it:

```json
["ProceduralMesh",{"$id":"bracket","generator":"box","half_extents":[0.4,0.05,0.1],"cuts":[{"generator":"cylinder","radius":0.05,"height":0.2,"position":[-0.25,0,0],"repeat":[{"count":3,"step":[0.25,0,0]}]}]}]
```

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
- `cuts`: An array of [MeshShape](MeshShape.md) objects. Shapes removed from the mesh, in order. Each is placed, repeated and mirrored on its own, and must reach the mesh. The mesh and every cut must be closed solids, which `plane`, `room` and `water_grid` are not. An `edge_radius` on a cut rounds the rims it leaves in flat faces of the mesh: those of holes, slots, arches and pockets, and the front and back of a doorway or notch in a mesh with sharp edges, whose short edges through the mesh stay sharp. A rim on a curved surface, over an edge of the mesh, at a steep slant or with a corner where two cuts meet stays sharp too, one without the room gets a smaller round all along, and an edge between two cuts stays sharp. The build warns about these. Edges within one cut keep the cut's own shape. On a slanted cut, `edge_radius` is how far the round reaches from the rim. Defaults to `[]`.
- `lod_levels`: An integer. Number of level-of-detail versions to generate, including the original. `1` (the default) generates none; values are clamped to `[1, 8]`.
- `lod_distances`: An array of floats. Camera distances at which to switch to each lower-detail version; length should be `lod_levels - 1`. Empty lets the build choose defaults.
