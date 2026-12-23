use alloc::string::String;
use alloc::vec::Vec;

use crate::ecs::SkinnedMeshHandle;
use crate::simulation::animation::skeleton::{self as skinning, JointPose};

/// One keyframe in an animation track: a joint pose sampled at `time` seconds.
/// The pose fields (`translation`, `rotation_deg`, `scale`) are given directly
/// on the keyframe, each defaulting to the identity transform when omitted.
#[derive(
    Debug, Clone, crate::ecs::AssetFields, crate::ecs::ReadableSerde, crate::blob::BlobForm,
)]
pub struct Keyframe {
    /// Time of this keyframe in seconds from the clip start.
    pub time: f32,
    /// The joint's transform at this keyframe.
    #[serde(flatten)]
    pub pose: JointPose,
}

/// An animation channel: a time-ordered list of keyframes for one joint.
#[derive(
    Debug,
    Clone,
    serde::Serialize,
    serde::Deserialize,
    crate::ecs::AssetFields,
    crate::blob::BlobForm,
)]
pub struct AnimationTrack {
    /// Index of the joint in the target skeleton this track drives.
    pub joint: usize,
    /// Keyframes, expected in ascending time order.
    pub keyframes: Vec<Keyframe>,
}

/// A skeletal animation clip that animates one [`SkinnedMesh`](#skinnedmesh).
///
/// The clip plays every frame, sampling each track and deforming the target
/// mesh's skeleton. Joints with no track hold their bind pose.
///
/// Several `Animation` assets may target the same [`SkinnedMesh`](#skinnedmesh);
/// they are then blended into one pose, weighted by each clip's `weight` (a
/// normalized weighted average). A single clip plays at full strength
/// regardless of its `weight`.
///
/// **File import.** A clip may be authored entirely by hand (`tracks` filled
/// out, `source` left empty) or imported from the same glTF (`.glb` /
/// `.gltf`) or `.fbx` file that backs the target [`SkinnedMesh`](#skinnedmesh).
/// Set `source` to the file path and the build imports `duration` + `tracks`
/// from it. `animation_index` picks one clip when the file contains several
/// (default 0); `animation_name` names it for matching against the file's
/// clip names: when set it takes precedence over the index. FBX curves are
/// baked at `sample_rate` keys per second. Channels that move nodes outside
/// the target's skeleton are dropped. The same file should back the target
/// [`SkinnedMesh`](#skinnedmesh) so the joint indices agree.
///
/// **Generated walk.** With `generator` set to `walk` the build makes a looping
/// walk for a target with a `body` or an inline `skeleton`, and fills in
/// `duration` and `tracks`. The stride fits the length of the legs and
/// `walk_speed`, and a foot on the ground moves back at exactly that speed. It
/// needs the joints `hips`, `thigh_l`, `shin_l`, `foot_l` and their `_r`
/// counterparts, and moves the humanoid's other joints where the skeleton has
/// them. The mesh walks on the spot, facing +Z, unless `root_motion` is set.
///
/// ```rust
/// # use concinnity_engine::components::Animation;
/// Animation {
///     duration: 2.0,
///     ..Default::default()
/// };
/// ```
#[derive(
    Debug,
    Clone,
    serde::Serialize,
    serde::Deserialize,
    crate::ecs::AssetFields,
    crate::ecs::AssetDefault,
    crate::blob::BlobForm,
)]
#[serde(default)]
pub struct Animation {
    /// The [`SkinnedMesh`](#skinnedmesh) asset this clip animates.
    pub target: Option<SkinnedMeshHandle>,
    /// Optional path to a `.glb`, `.gltf`, or `.fbx` file. When set, the
    /// build imports `duration` + `tracks` from it; inline-authored clips
    /// leave this empty.
    #[asset(file)]
    pub source: String,
    /// Index of the animation to import when `source` is set and the file
    /// contains several. Ignored when `animation_name` is non-empty.
    pub animation_index: u32,
    /// Name of the animation to import. When set, the matching clip in the
    /// source file is looked up by name; takes precedence over
    /// `animation_index`.
    pub animation_name: String,
    /// Keys per second baked from sources whose curves need resampling at
    /// import (FBX). glTF clips keep their own key times, except cubic-spline
    /// channels, which are always baked at 60. Default 30.
    #[asset(default = 30.0)]
    pub sample_rate: f32,
    /// Clip to generate for the target: `walk`, or empty for none.
    pub generator: String,
    /// Ground speed of a generated walk, in units of the target's own space per
    /// second. From 0.2 to 4.
    #[asset(default = 1.4)]
    pub walk_speed: f32,
    /// Clip length in seconds. Overridden by an import or a `generator`.
    #[asset(default = 1.0)]
    pub duration: f32,
    /// When true, playback wraps after `duration`.
    #[asset(default = true)]
    pub looping: bool,
    /// Blend weight used when several clips target the same
    /// [`SkinnedMesh`](#skinnedmesh). Ignored when this is the only clip on its
    /// target.
    #[asset(default = 1.0)]
    pub weight: f32,
    /// When non-zero, the clip's contribution ramps from 0 to its declared
    /// `weight` over this many seconds after the world starts. Zero (the
    /// default) plays the clip at full `weight` from the first frame.
    pub fade_in_secs: f32,
    /// When true, the build strips the root joint's travel out of the pose
    /// and bakes it into `root_track`: the pose stays anchored in place and
    /// the runtime moves the character by the curve's frame-to-frame delta
    /// instead (the [`SkinnedMesh`](#skinnedmesh) `capsule` is the usual
    /// consumer). X and Z travel is always stripped; Y only with
    /// `root_motion_y`.
    pub root_motion: bool,
    /// Also strip the root joint's vertical travel into `root_track`. Leave
    /// false (the default) so jumps and crouches stay authored in the pose.
    pub root_motion_y: bool,
    /// The displacement curve baked out of the root joint by the build when
    /// `root_motion` is set. Filled by the build; not usually authored by
    /// hand.
    pub root_track: Vec<crate::simulation::animation::root_motion::RootKey>,
    /// Per-joint keyframe channels.
    pub tracks: Vec<AnimationTrack>,
    /// Morph-target weight keys for the target mesh, in time order. Each key
    /// holds one weight per morph target of the [`SkinnedMesh`](#skinnedmesh).
    /// Filled by the glTF import; empty when the clip animates no morph
    /// targets.
    pub morph_track: Vec<MorphKey>,
}

/// One morph-weight keyframe of an [Animation](#animation): per-target
/// weights at one sample time.
#[derive(
    Debug,
    Clone,
    Default,
    serde::Serialize,
    serde::Deserialize,
    crate::ecs::AssetFields,
    crate::blob::BlobForm,
)]
#[serde(default)]
pub struct MorphKey {
    /// Sample time in seconds from clip start.
    pub time: f32,
    /// One weight per morph target, in target order.
    pub weights: Vec<f32>,
}

impl Animation {
    /// Convert this asset into the runtime `AnimationClip` consumed by the
    /// skinning math.
    pub fn to_clip(&self) -> skinning::AnimationClip {
        skinning::AnimationClip {
            duration: self.duration.max(1e-3),
            looping: self.looping,
            tracks: self
                .tracks
                .iter()
                .map(|t| skinning::JointTrack {
                    joint: t.joint,
                    keys: t
                        .keyframes
                        .iter()
                        .map(|k| skinning::Keyframe {
                            time: k.time,
                            pose: k.pose,
                        })
                        .collect(),
                })
                .collect(),
            morph_keys: self
                .morph_track
                .iter()
                .map(|k| (k.time, k.weights.clone()))
                .collect(),
            root: (!self.root_track.is_empty()).then(|| {
                crate::simulation::animation::root_motion::RootTrack {
                    keys: self.root_track.clone(),
                }
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keyframe_pose_fields_are_flattened_onto_the_authored_keyframe() {
        let a: Animation = serde_json::from_str(
            r#"{"tracks":[{"joint":0,"keyframes":[{"time":0.5,"rotation_deg":[0,30,0]}]}]}"#,
        )
        .unwrap();
        let key = &a.tracks[0].keyframes[0];
        assert_eq!(key.time, 0.5);
        assert_eq!(key.pose.rotation_deg, [0.0, 30.0, 0.0]);
    }

    // The authored JSON writes the pose beside `time`; the binary form nests
    // it after `time`, and both read back.
    #[test]
    fn a_keyframe_is_flat_in_json_and_nested_in_binary() {
        let key = Keyframe {
            time: 0.5,
            pose: JointPose {
                translation: [1.0, 2.0, 3.0],
                ..JointPose::default()
            },
        };
        let json = serde_json::to_value(&key).unwrap();
        assert_eq!(json["translation"], serde_json::json!([1.0, 2.0, 3.0]));
        let back: Keyframe = serde_json::from_value(json).unwrap();
        assert_eq!(back.pose, key.pose);

        let bytes = postcard::to_allocvec(&key).unwrap();
        assert_eq!(bytes, postcard::to_allocvec(&(key.time, key.pose)).unwrap());
        let back: Keyframe = postcard::from_bytes(&bytes).unwrap();
        assert_eq!((back.time, back.pose), (key.time, key.pose));
    }

    #[test]
    fn to_clip_floors_duration_so_runtime_loop_does_not_divide_by_zero() {
        let a = Animation {
            duration: 0.0,
            ..Default::default()
        };
        let clip = a.to_clip();
        assert!(clip.duration >= 1e-3);
    }
}
