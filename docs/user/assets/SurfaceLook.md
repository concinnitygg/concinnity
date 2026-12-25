<!-- Auto-generated - do not edit. -->

# SurfaceLook

The look of a patch of one material, one meter across and repeating
seamlessly.

## Parameters

- `look`: A string (see [SurfaceKind](SurfaceKind.md)). What the surface is made of. Required: it has no default.
- `color`: An array of 3 floats. Linear albedo of the clean surface, on average. Omitted takes the look's own.
- `wear`: A float. How worn and dirty the surface is, in [0, 1]. 0 is new. Defaults to `0.4`.
- `size`: A float. How large the pattern is drawn, from 0.25 to 4 times its usual size. Whole planks, blocks and threads fit the tile, so it is approximate. Defaults to `1.0`.
- `seed`: An integer. Seed of the pattern; two surfaces with different seeds never repeat each other. Defaults to `0`.
