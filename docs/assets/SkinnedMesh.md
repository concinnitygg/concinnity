<!-- Auto-generated - do not edit. -->

# SkinnedMesh

A skeletally animated mesh placed directly in the world.

Unlike a [Mesh](Mesh.md), a `SkinnedMesh` carries its own world transform and a
`skeleton` (a joint hierarchy with a bind pose). Each vertex is bound to up
to four joints; an [Animation](Animation.md) targeting this mesh deforms it at
runtime. With no animation the mesh renders in its bind pose.

The geometry + skeleton may be authored inline (`vertices` / `indices` /
`skeleton`) or imported with `source` from a glTF (`.glb` / `.gltf`) or
binary `.fbx` file. The import fills the mesh, the skeleton bind pose,
and (for glTF) any morph targets; animations are imported separately by
[Animation](Animation.md) assets referencing the same file.

The `customize_character` example ships a neutral unclothed body
(`base_humanoid.glb`, about 21k vertices, A-pose bind) with a 25-joint
skeleton (`root`, `hips`, `spine`, `chest`,
`upper_chest`, `neck`, `head`, and `clavicle` / `upper_arm` / `forearm` /
`hand` / `thumb` / `thigh` / `shin` / `foot` / `toe` with an `_l` / `_r`
suffix), the morph targets a [`CharacterShape`](CharacterShape.md) slider set
names (`weight+/-`, `muscle`, `shoulders+/-`, `hips+/-`, `chest+/-`,
`belly`, `head+/-`, `jaw+/-`, `nose+/-`, `brow`, `cheeks+/-`,
`chin+/-`, `eyes+/-`, `lips+/-`, `mouth_width+/-`, `ears+/-`,
`cheekbones+/-`), and a rotation-only `idle` clip an Animation can import from
the same file; a [`CharacterModel`](CharacterModel.md) is the usual way to
declare it.

The `skeleton` (joint hierarchy and bind pose) is provided as an arg
(authored inline alongside `vertices`/`indices`, or filled in from the
imported `.glb`) and is baked into the mesh at build time.

A vertex that gives no `normal` takes the average of the triangles sharing
it. Tangents are always computed at build time.

## Parameters

- `source`: A string. Optional path to a `.glb` / `.gltf` / `.fbx` file. When set, the build imports `vertices` / `indices` / `skeleton` from it; an inline-authored mesh leaves this empty. Defaults to `""`.
- `skin_index`: An integer. Which skinned mesh of `source` to import, in file declaration order (default 0). A character split into several meshes bound to one skeleton (body, hair, clothes) needs one `SkinnedMesh` per part, each naming its own index.
- `primitive_index`: An integer. Which primitive of that mesh to import, counted from 0. Omitted, every primitive is merged into one mesh. A mesh that uses several materials needs one `SkinnedMesh` per primitive. glTF sources only.
- `chunk_index`: An integer. Which 16-bit-indexable chunk of the imported geometry to take, for geometry over 65,536 vertices. Omitted, the geometry must fit whole. glTF sources only.
- `vertices`: An array of [SkinnedVertexData](SkinnedVertexData.md) objects. Skinned vertex list. Defaults to `[]`.
- `indices`: An array of integers. Triangle index list. Defaults to `[]`.
- `morph_target_names`: An array of strings. Morph-target names, one per target, in target order. Filled from the source file's target names when importing; empty for a mesh without morph targets. Defaults to `[]`.
- `morph_deltas`: An array of [MorphDelta](MorphDelta.md) objects. Dense morph-target deltas, target-major: entry `t * vertex_count + v` is target `t`'s delta for vertex `v`. Length must be `morph_target_names.len() * vertices.len()`. An [Animation](Animation.md) with a `morph_track` drives the per-target weights at runtime. Defaults to `[]`.
- `material`: A string. [Material](Material.md); provides the albedo texture plus lighting parameters. Optional.
- `position`: An array of 3 floats. World-space position. Defaults to `[0.0, 0.0, 0.0]`.
- `rotation_deg`: An array of 3 floats. World rotation, Euler degrees [pitch, yaw, roll], YXZ order. Defaults to `[0.0, 0.0, 0.0]`.
- `scale`: An array of 3 floats. World scale. Defaults to `[0.0, 0.0, 0.0]`.
- `lod_levels`: An integer. Number of level-of-detail versions to generate, including the original. `1` (the default) generates none; values are clamped to `[1, 8]`.
- `lod_distances`: An array of floats. Camera distances at which to switch to each lower-detail version. When non-empty, must have exactly `lod_levels - 1` entries; empty lets the build choose defaults.
- `max_instances`: An integer. How many runtime copies of this mesh may exist at once beyond the authored one. `0` (the default) means the mesh is not runtime-spawnable. A non-zero value pre-reserves that many extra instance slots at load: the engine appends that many hidden bind-pose copies to the skinned geometry so a runtime spawn can claim one without growing any GPU buffer, and a despawn returns it to the pool. Spawns past the reserve are dropped (a warning is logged). Capped at 4096.
- `capsule`: A [CharacterCapsule](CharacterCapsule.md) object. Optional character capsule. When set, the mesh collides with the scene as a kinematic character and is moved by the root motion of its [Animation](Animation.md) clips (those with `root_motion` set): the capsule slides along obstacles and settles under gravity, and the rendered mesh follows it. The capsule stands on the mesh origin (its feet), centered `half_height + radius` above it.
