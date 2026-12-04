<!-- Auto-generated - do not edit. -->

# TextureCompression

How a [Texture](Texture.md) is stored where the platform takes it in a fixed
set of sizes and formats.

## Values

- `compressed`: Block-compressed (BC7) at a quarter of the memory, with a loss of detail most textures do not show.
- `lossless`: Uncompressed, four bytes a texel, for a texture whose every texel has to survive as authored.
