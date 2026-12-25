<!-- Auto-generated - do not edit. -->

# SurfaceMap

Which of a drawn surface's maps a [Texture](Texture.md) holds.

## Values

- `albedo`: Base color, with the surface's relief height in alpha (0 lowest, 1 highest), which height-blended ground covers read.
- `normal`: Tangent-space normal.
- `orm`: Roughness in green and metalness in blue, as a [Material](Material.md)'s `orm_map` reads them. Sand and dirt are even all over, so theirs leaves both to the material.
