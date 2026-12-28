<!-- Auto-generated - do not edit. -->

# CharacterSchema

The contract between a character body and everything that uses it.

A schema names the joints a conforming skeleton must have (with their
parents), the shape keys a conforming mesh carries, the regions those keys
group by, the proportion rows a shape panel offers, the morph targets the
build synthesizes from the mesh, the panel's section order, and the presets
it offers. A [`CharacterModel`](CharacterModel.md) names one
schema and is validated against it at build time, so any conforming body
gets the same sliders, panel, and animations.

**Regions** are joint groups. A vertex belongs to a region by the skin
weight it gives the region's joints, which needs no authoring and holds
at any vertex count. Regions scope every synthesized target and group the
panel.

**Synthesized targets** are ordinary morph targets the build generates:
`girth` pushes a region's vertices away from its bone axes, `taper` ramps
that push along each bone, `bulge` raises a gaussian lobe at a point along
a bone, `mirror` reflects an authored target across X, `blend_mask`
restricts an authored whole-body target to a region, `surface_offset`
pushes along the vertex normal, and `landmark` moves, scales or turns the
surface around a named landmark, fading smoothly to nothing at its
`radius`, on both sides of the body at once when `mirrored`. Normals are
recomputed from the displaced mesh. At runtime they are indistinguishable
from sculpted keys.

**Landmarks** are named points placed from a joint: the tip of the nose,
the chin, the corners of the eyes and the mouth. A `landmark` target names
one and a `range`, and the build makes its targets at the ends of that
range, so a slider at full deflection is exactly the range's limit.

The reserved name `builtin:humanoid` is the schema of the humanoid body
bundled with the build, which a [`CharacterModel`](CharacterModel.md) gets
when it names this schema and no `source`. Any body with the same 21
required joints and 22 shape keys conforms to it; thumb, finger and toe
joints are optional.

## Parameters

- `joints`: An array of [SchemaJoint](SchemaJoint.md) objects. Required (and optional) joints with their parents. Defaults to `[]`.
- `keys`: An array of [SchemaKey](SchemaKey.md) objects. Shape keys a conforming source carries. Defaults to `[]`.
- `regions`: An array of [SchemaRegion](SchemaRegion.md) objects. Named joint groups. Defaults to `[]`.
- `landmarks`: An array of [SchemaLandmark](SchemaLandmark.md) objects. Named points on the body that `landmark` targets work around. Defaults to `[]`.
- `proportion_groups`: An array of [ProportionGroup](ProportionGroup.md) objects. Proportion rows. Defaults to `[]`.
- `synthesized`: An array of [SynthesizedTarget](SynthesizedTarget.md) objects. Targets the build generates from the mesh. Defaults to `[]`.
- `panel`: An array of [PanelSection](PanelSection.md) objects. Panel sections in display order. Regions no section lists, and keys the schema does not know, show under a trailing "Other" section. Defaults to `[]`.
- `presets`: An array of [ShapePreset](ShapePreset.md) objects. Named slider vectors offered as buttons. Defaults to `[]`.
