<!-- Auto-generated - do not edit. -->

# VertexData

A single vertex as supplied in raw Mesh args.

## Parameters

- `pos`: An array of 3 floats. Vertex position `[x, y, z]` in model space.
- `color`: An array of 3 floats. Vertex color `[r, g, b]` in [0, 1], multiplied into the material albedo. Use `[1, 1, 1]` to leave the albedo as it is.
- `uv`: An array of 2 floats. Texture coordinates in [0, 1] space.  Defaults to [0, 0] when omitted.
- `normal`: An array of 3 floats. Vertex normal `[x, y, z]` in model space. When omitted, the build averages the normals of the triangles that share the vertex.
