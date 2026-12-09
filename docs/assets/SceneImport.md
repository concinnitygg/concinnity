<!-- Auto-generated - do not edit. -->

# SceneImport

Imports a 3D scene file as a single declaration.

One `SceneImport` stands in for the whole asset graph a scene file
describes: its [Texture](Texture.md)s, [Material](Material.md)s,
[Mesh](Mesh.md)es, [Model](Model.md)s, and [Prop](Prop.md)s, plus a
[`SkinnedMesh`](SkinnedMesh.md) and its [Animation](Animation.md)s for each
rigged part. A glTF file's lights and repeated meshes become
[`DirectionalLight`](DirectionalLight.md)s, [`PointLight`](PointLight.md)s,
[`SpotLight`](SpotLight.md)s and [`InstancedProp`](InstancedProp.md)s. The build
expands the import into those concrete assets, so the authored file stays
small and human-editable while the full graph lives in the lock file and
compiled blob. Geometry and texture pixels are never inlined into a .jsonl
file.

Supported `source` formats: `.fbx`, `.glb` and `.gltf`. The build warns about
each feature of a glTF file it leaves out.

**Generated names** are prefixed with the import's own asset `name`
(`<name>_mat_0`, `<name>_prim_0`, `<name>_model_0`, ...), so they never
clash with hand-authored assets. Because they only appear in the lock file
and blob, you never reference them by hand.

**Hierarchy:** each prop keeps its place under its `parent`, so moving one
moves everything the file hung from it. A node that only groups others becomes
a prop that draws nothing.

**Scene:** set `scene` to the [Scene](Scene.md) the imported props belong to.
Left empty they belong to no scene, which makes them visible in every one.
Imported lights and instanced props belong to no scene either way.

**Lights:** a light's `intensity` is the file's own number, in lux for a
directional light and candela for the others, times `light_intensity_scale`.
A file lit in real-world units can look far too bright; a scale below 1 dims
its lights and leaves the rest of the world alone. A light the file gives no
range reaches until it has faded to 0.01 lux, and at most twice its distance
to the scene's farthest corner.

**Hidden nodes:** the geometry and lights of a node a glTF file hides, and of
every node under it, are left out. A camera there still counts.

**Camera:** the first perspective camera of a glTF file becomes the
[`Camera3D`](Camera3D.md). For any other file the import frames one to the
scene's bounds, so a freshly imported scene is immediately viewable. Either
way the fly speed is scaled to the scene's size. The camera is suppressed when
the world already declares a `Camera3D` (yours wins) or when `emit_camera` is
set to `false`.

## Parameters

- `source`: A string. Path to the scene file, relative to the root of the file holding the line. `.fbx`, `.glb` or `.gltf`. Defaults to `""`.
- `scene`: A string. [Scene](Scene.md) the generated [Prop](Prop.md)s belong to. Empty leaves them unbound, which makes them visible in every scene.
- `texture_max_size`: An integer. Ceiling on the longest edge of each imported texture, in pixels. Large source maps (2K-4K) are box-filtered down so the compiled scene, which stores uncompressed pixels, stays within a sane memory budget. `0` keeps each texture at its source resolution. Defaults to `512`.
- `emissive_map_strength`: A float. Emissive factor applied to a material that carries an emissive map. Scene files often ship a zero emissive factor that would cancel the map, so a textured emissive gets this punchy factor instead. Defaults to `3.0`.
- `light_intensity_scale`: A float. Multiplies the intensity of every imported light. `0` or more; `1` keeps the file's own intensities. Defaults to `1.0`.
- `emit_camera`: A boolean. Whether to emit a [`Camera3D`](Camera3D.md): the file's own, or one framed to the scene's bounds. Suppressed automatically when the world already declares a `Camera3D`. Defaults to `true`.
