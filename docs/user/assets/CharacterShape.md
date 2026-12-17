<!-- Auto-generated - do not edit. -->

# CharacterShape

Shape sliders and joint proportions applied to one
[`SkinnedMesh`](SkinnedMesh.md) or [`CharacterModel`](CharacterModel.md).

The deformation sits under any [Animation](Animation.md) playing on the same
mesh.

**Sliders** drive morph targets by name. A target named `name` takes the
value clamped to `[0, 1]`; a `name+` / `name-` pair takes positive and
negative values. A slider with no matching target is a build warning.

**Proportions** scale (uniformly) or lengthen joints by name. Clips with
translation tracks on those joints fight them, so keep such rigs
rotation-only. A mesh's `capsule` follows the change.

With `bake` set, the build flattens the shape into a plain `SkinnedMesh`,
for characters that never change shape.

## Parameters

- `target`: A string. The [`SkinnedMesh`](SkinnedMesh.md) this shape deforms. Optional.
- `sliders`: An array of [ShapeSlider](ShapeSlider.md) objects. Named shape values, each resolved to the mesh's morph targets. Defaults to `[]`.
- `proportions`: An array of [JointProportion](JointProportion.md) objects. Per-joint scale and length changes. Defaults to `[]`.
- `bake`: A boolean. Flatten the shape into the target mesh at build time and drop this asset, instead of deforming at runtime. Defaults to `false`.
