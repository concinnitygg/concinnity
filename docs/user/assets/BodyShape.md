<!-- Auto-generated - do not edit. -->

# BodyShape

One rounded shape of a [`BodyPart`](BodyPart.md): a ball, or a limb of
changing thickness along a run of points.

## Parameters

- `joints`: An array of strings. Names of the joints that move the shape: one for a rigid shape, or a run down the skeleton, each joint the parent of the next. The shape bends smoothly where one joint of a run hands over to the next. Defaults to `[]`.
- `points`: An array of arrays of 3 floats. The points `[[x, y, z], ...]` the shape runs through, in the mesh's own space. One makes a ball; three or more bend in a smooth curve. Defaults to `[]`.
- `radii`: An array of floats. Radius at each point. A single radius serves every point. Defaults to `[]`.
- `stretch`: An array of 3 floats. Thickness along each axis `[x, y, z]`, as a multiple of the radius. The points stay where they are. Defaults to `[1.0, 1.0, 1.0]`.
- `mirror`: A boolean. Also build the shape's mirror image across X, on the other side's joints: `_l` and `_r` at the end of a joint name trade places. Defaults to `false`.
