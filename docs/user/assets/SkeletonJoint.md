<!-- Auto-generated - do not edit. -->

# SkeletonJoint

One joint of a skeleton's bind pose.

## Parameters

- `name`: A string. Human-readable joint name (animation tracks may reference it later). Defaults to `""`.
- `parent`: An integer. Parent joint index, or -1 for a root. Parents must appear before their children in the `skeleton` list. Defaults to `-1`.
- `translation`: An array of 3 floats. Local bind translation relative to the parent. Defaults to `[0.0, 0.0, 0.0]`.
- `rotation_deg`: An array of 3 floats. Local bind rotation, Euler degrees [pitch, yaw, roll], YXZ order. Defaults to `[0.0, 0.0, 0.0]`.
- `scale`: An array of 3 floats. Local bind scale. Defaults to `[1.0, 1.0, 1.0]`.
- `inverse_bind`: An array of 4 arrays of 4 floats. Column-major matrix taking a mesh-space vertex into the joint's own space. Omitted, it is the inverse of the joint's pose above, so the mesh rests exactly as its vertices are given. Set it when the vertices were bound in a different pose from the one the joints rest in.
