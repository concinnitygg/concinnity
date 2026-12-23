<!-- Auto-generated - do not edit. -->

# BodyPart

One closed surface of a [`SkinnedBody`](SkinnedBody.md), in one color. Its
shapes blend into each other but not into another part's, so the edge
between two parts stays crisp.

## Parameters

- `name`: A string. Name of the part. That of one of the ready-made body's parts changes that part: the fields given here replace its own. No two entries may share a name. Defaults to `""`.
- `color`: An array of 3 floats. Color `[r, g, b]` in [0, 1]. Defaults to white.
- `blend`: A float. How far apart two shapes start to melt into each other. Defaults to 0.03; 0 joins them in a crease.
- `detail`: A float. Size of the triangles the surface is built from. Smaller keeps finer shapes and makes more vertices; a shape thinner than this is lost. Defaults to 0.012.
- `shapes`: An array of [BodyShape](BodyShape.md) objects. The shapes the part is blended from. Defaults to `[]`.
