<!-- Auto-generated - do not edit. -->

# Animation

A skeletal animation clip that animates one [`SkinnedMesh`](SkinnedMesh.md).

The clip plays every frame, sampling each track and deforming the target
mesh's skeleton. Joints with no track hold their bind pose.

Several `Animation` assets may target the same [`SkinnedMesh`](SkinnedMesh.md);
they are then blended into one pose, weighted by each clip's `weight` (a
normalized weighted average). A single clip plays at full strength
regardless of its `weight`.

**File import.** A clip may be authored entirely by hand (`tracks` filled
out, `source` left empty) or imported from the same glTF (`.glb` /
`.gltf`) or `.fbx` file that backs the target [`SkinnedMesh`](SkinnedMesh.md).
Set `source` to the file path and the build imports `duration` + `tracks`
from it. `animation_index` picks one clip when the file contains several
(default 0); `animation_name` names it for matching against the file's
clip names: when set it takes precedence over the index. FBX curves are
baked at `sample_rate` keys per second. Channels that move nodes outside
the target's skeleton are dropped. The same file should back the target
[`SkinnedMesh`](SkinnedMesh.md) so the joint indices agree.

**Generated walk.** With `generator` set to `walk` the build makes a looping
walk for a target with a `body` or an inline `skeleton`, and fills in
`duration` and `tracks`. The stride fits the length of the legs and
`walk_speed`, and a foot on the ground moves back at exactly that speed. It
needs the joints `hips`, `thigh_l`, `shin_l`, `foot_l` and their `_r`
counterparts, and moves the humanoid's other joints where the skeleton has
them. The mesh walks on the spot, facing +Z, unless `root_motion` is set.

## Parameters

- `target`: A string. The [`SkinnedMesh`](SkinnedMesh.md) asset this clip animates. Optional.
- `source`: A string. Optional path to a `.glb`, `.gltf`, or `.fbx` file. When set, the build imports `duration` + `tracks` from it; inline-authored clips leave this empty. Defaults to `""`.
- `animation_index`: An integer. Index of the animation to import when `source` is set and the file contains several. Ignored when `animation_name` is non-empty. Defaults to `0`.
- `animation_name`: A string. Name of the animation to import. When set, the matching clip in the source file is looked up by name; takes precedence over `animation_index`. Defaults to `""`.
- `sample_rate`: A float. Keys per second baked from sources whose curves need resampling at import (FBX). glTF clips keep their own key times, except cubic-spline channels, which are always baked at 60. Default 30.
- `generator`: A string. Clip to generate for the target: `walk`, or empty for none. Defaults to `""`.
- `walk_speed`: A float. Ground speed of a generated walk, in units of the target's own space per second. From 0.2 to 4. Defaults to `1.4`.
- `duration`: A float. Clip length in seconds. Overridden by an import or a `generator`. Defaults to `1.0`.
- `looping`: A boolean. When true, playback wraps after `duration`. Defaults to `true`.
- `weight`: A float. Blend weight used when several clips target the same [`SkinnedMesh`](SkinnedMesh.md). Ignored when this is the only clip on its target. Defaults to `1.0`.
- `fade_in_secs`: A float. When non-zero, the clip's contribution ramps from 0 to its declared `weight` over this many seconds after the world starts. Zero (the default) plays the clip at full `weight` from the first frame.
- `root_motion`: A boolean. When true, the build strips the root joint's travel out of the pose and bakes it into `root_track`: the pose stays anchored in place and the runtime moves the character by the curve's frame-to-frame delta instead (the [`SkinnedMesh`](SkinnedMesh.md) `capsule` is the usual consumer). X and Z travel is always stripped; Y only with `root_motion_y`. Defaults to `false`.
- `root_motion_y`: A boolean. Also strip the root joint's vertical travel into `root_track`. Leave false (the default) so jumps and crouches stay authored in the pose.
- `root_track`: An array of objects. The displacement curve baked out of the root joint by the build when `root_motion` is set. Filled by the build; not usually authored by hand. Defaults to `[]`.
- `tracks`: An array of [AnimationTrack](AnimationTrack.md) objects. Per-joint keyframe channels. Defaults to `[]`.
- `morph_track`: An array of [MorphKey](MorphKey.md) objects. Morph-target weight keys for the target mesh, in time order. Each key holds one weight per morph target of the [`SkinnedMesh`](SkinnedMesh.md). Filled by the glTF import; empty when the clip animates no morph targets. Defaults to `[]`.
