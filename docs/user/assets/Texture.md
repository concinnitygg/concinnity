<!-- Auto-generated - do not edit. -->

# Texture

A 2D texture image.

Use the `generator` field for built-in patterns or supply a `source` file path.

**Built-in generators:**

- `checker`: a two-tone check.
- `brick`: red-orange bricks in mortar.
- `concrete`: mottled light gray.
- `plaster`: cream-white wall plaster.
- `stone`: dark blue-gray rock with faint layers.
- `tile`: square tiles with grout lines.
- `wood`: brown grain running along u.
- `metal`: brushed gray metal.
- `grass`: green blades over soil.
- `terrain`: patches of sand, soil and rock.
- `sky`: a gradient from blue overhead to pale at the horizon.
- `puff`: a soft white disc fading to clear at its rim, for particle
  sprites.

They hold color only. A [Surface](Surface.md) asset also brings bumps and
shine.

**Choosing a room texture**: a [Room](Room.md) takes these generators by
name. For neutral indoor spaces prefer `plaster` (cream-white) or
`concrete` (gray). `brick` is reddish-orange, only use it when you
explicitly want that look. `stone` (dark gray-blue) suits dungeons or
medieval rooms. Wherever a [Material](Material.md) is named instead, such as
on a [Prop](Prop.md), prefer a [Surface](Surface.md) of the same material.

## Parameters

- `generator`: A string. Procedural generator name. Empty or omitted means use `source` instead. Defaults to `""`.
- `source`: A string. Path to the source image, relative to the root of the file holding the line. Used only when `generator` is empty. A `.glb` path is allowed, use `image_index` to pick which embedded image to use. Defaults to `""`.
- `image_index`: An integer. When `source` points to a `.glb` file, which embedded image to import. Ignored for regular image files. Defaults to `0`.
- `resolution`: An integer. Resolution hint for procedural generators (width = height). Defaults to 512. Ignored for file-backed textures.
- `max_size`: An integer. Optional ceiling on the longest edge of the image, in pixels. `0` (the default) sets none. A file-backed image larger than this is box-filtered down so its longest edge is at most this value, which keeps very large source maps (4K+) from bloating the compiled scene. Where textures come in a few fixed sizes (`compression`), the texture takes the largest size no larger than this, or the smallest size where none is.
- `srgb`: A boolean. Whether the image's RGB is sRGB-encoded, as painted and photographed color is. The renderer then decodes it to linear light as a material samples it. Leave it off for data (a normal, roughness or metalness map), for a texture already in linear light, and for one a Sprite draws. A [`SceneImport`](SceneImport.md) sets it on a file's color textures. Defaults to `false`.
- `sand`: A [SandLook](SandLook.md) object. A sand surface the cook draws `surface_map` of, in place of `generator` and `source`. A [Sand](Sand.md) asset writes these for its material. Optional.
- `dirt`: A [DirtLook](DirtLook.md) object. A dirt surface the cook draws `surface_map` of, in place of `generator` and `source`. A [Dirt](Dirt.md) asset writes these for its material. Optional.
- `surface`: A [SurfaceLook](SurfaceLook.md) object. A ready-made surface the cook draws `surface_map` of, in place of `generator` and `source`. A [Surface](Surface.md) asset writes these for its material. Optional.
- `surface_map`: A string (see [SurfaceMap](SurfaceMap.md)). Which map of `sand`, `dirt` or `surface` the texture holds. Ignored otherwise. Defaults to `"albedo"`.
- `compression`: A string (see [TextureCompression](TextureCompression.md)). How the texture is stored for a platform that keeps the scene's textures in a few arrays of one size and format each (WebGPU), which takes every scene texture at one of those sizes. A texture only Sprites and Story stages draw keeps its own size and format, and other platforms ignore it. Defaults to `"compressed"`.
