<!-- Auto-generated - do not edit. -->

# Surface

A ready-made surface with bumps, stains and varied shine, drawn by the cook
into seamless one-meter textures.

Only `look` is required. Expands into a [Material](Material.md) of the same
name, so anything with a `material` names it directly, and the three
[Texture](Texture.md)s that material samples: `<name>_albedo` (base color),
`<name>_normal` and `<name>_orm` (roughness and metalness).

The textures repeat every UV unit, which generated shapes map to a meter
before a [Prop](Prop.md)'s own scale: size the shape rather than scaling the
prop to keep the detail true.

## Parameters

- `look`: A string (see [SurfaceKind](SurfaceKind.md)). What the surface is made of. Required: it has no default.
- `color`: An array of 3 floats. Linear albedo of the clean surface, on average. Omitted takes the look's own.
- `wear`: A float. How worn and dirty the surface is, in [0, 1]. 0 is new. Defaults to `0.4`.
- `size`: A float. How large the pattern is drawn, from 0.25 to 4 times its usual size. Whole planks, blocks and threads fit the tile, so it is approximate. Defaults to `1.0`.
- `seed`: An integer. Seed of the pattern; two surfaces with different seeds never repeat each other. Defaults to `0`.
- `resolution`: An integer. Texels across each one-meter tile of its textures. The three take about 16 MB uncompressed at 1024 and 4 MB at 512. Defaults to `1024`.
