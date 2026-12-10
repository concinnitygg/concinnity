<!-- Auto-generated - do not edit. -->

# SceneImport

Imports a `.fbx`, `.glb` or `.gltf` scene file as a single declaration.

The build expands the import into the [Texture](Texture.md)s,
[Material](Material.md)s, [Mesh](Mesh.md)es, [Model](Model.md)s and [Prop](Prop.md)s
it describes, plus a [`SkinnedMesh`](SkinnedMesh.md) and its
[Animation](Animation.md)s for each rigged part. A glTF file's lights and
repeated meshes become lights and [`InstancedProp`](InstancedProp.md)s.
Generated names are prefixed with the import's `name`. The build warns about
each glTF feature it leaves out.

Props keep the file's hierarchy, and hidden glTF nodes are left out. Set
`scene` to the [Scene](Scene.md) the props belong to; left empty, they show in
every scene.

Imported light intensities are the file's own, times
`light_intensity_scale`.

The first perspective camera of a glTF file becomes the
[`Camera3D`](Camera3D.md); otherwise one is framed to the scene's bounds. No
camera is made when the world declares its own or `emit_camera` is `false`.

## Parameters

- `source`: A string. Path to the scene file, relative to the root of the file holding the line. `.fbx`, `.glb` or `.gltf`. Defaults to `""`.
- `scene`: A string. [Scene](Scene.md) the generated [Prop](Prop.md)s belong to. Empty leaves them unbound, which makes them visible in every scene.
- `texture_max_size`: An integer. Ceiling on the longest edge of each imported texture, in pixels. Large source maps (2K-4K) are box-filtered down so the compiled scene, which stores uncompressed pixels, stays within a sane memory budget. `0` keeps each texture at its source resolution. Defaults to `512`.
- `emissive_map_strength`: A float. Emissive factor applied to a material that carries an emissive map. Scene files often ship a zero emissive factor that would cancel the map, so a textured emissive gets this punchy factor instead. Defaults to `3.0`.
- `light_intensity_scale`: A float. Multiplies the intensity of every imported light. `0` or more; `1` keeps the file's own intensities. Defaults to `1.0`.
- `emit_camera`: A boolean. Whether to emit a [`Camera3D`](Camera3D.md): the file's own, or one framed to the scene's bounds. Suppressed automatically when the world already declares a `Camera3D`. Defaults to `true`.
