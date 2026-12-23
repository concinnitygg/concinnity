<!-- Auto-generated - do not edit. -->

# SkinnedBody

A body for a [`SkinnedMesh`](SkinnedMesh.md), blended from rounded shapes and
bound to its joints by the build.

`rig` picks a ready-made body. `humanoid` is a person in a relaxed pose with
the arms held away from the sides, standing on the origin and facing +Z, so
its left is +X. It has the parts `head`, `hands`, `top`, `trousers`, `shoes`
and `soles`. Name one of them in `parts` to recolor it or give it new
shapes; a part of any other name is added.

Every length is that of a body 1.8 tall, and `height` scales the whole of
it. At that size the humanoid's joints stand at:

The `_r` joints mirror the `_l` ones across X. These are the joint names of
the `builtin:humanoid` [`CharacterSchema`](CharacterSchema.md), so a
[`CharacterShape`](CharacterShape.md) can change their proportions. Leave its
`bake` off if a clip plays on the body, since the clip would undo the change.

Without a `rig`, `parts` is the whole body and the mesh's own `skeleton`
moves it.

The mesh takes its colors from its parts and has no texture coordinates.

## Parameters

- `rig`: A string. The ready-made body to start from: `humanoid`, or empty for none. Defaults to `""`.
- `height`: A float. Height the 1.8 tall body is scaled to, in world units, 0.05 or more. It scales every part and joint alike. Defaults to `1.8`.
- `girth`: A float. How stout the ready-made body's trunk and limbs are, from 0.6 to 1.8. 1 is its own build. Defaults to `1.0`.
- `parts`: An array of [BodyPart](BodyPart.md) objects. The parts to change in the ready-made body or add to it. Defaults to `[]`.
