//! glTF animations as joint and morph-weight tracks.

use concinnity_engine::simulation::animation::skeleton::JointPose;
use gltf::animation::Property;
use gltf::animation::util::ReadOutputs;
use std::collections::BTreeMap;

use super::curve::{Curve, quat};
use super::skeleton::{ImportedSkeleton, JointFrame, Trs, import_skeleton};
use super::{SkinnedNode, skinned_node};
use crate::import::gltf_source::GltfDoc;

/// A single keyframe extracted from a glTF animation channel.
#[derive(Debug, Clone, Copy)]
pub struct ImportedKeyframe {
    /// Seconds from the clip start.
    pub time: f32,
    /// The joint's local pose at this key.
    pub pose: JointPose,
}

/// Per-joint channel of an imported animation.
#[derive(Debug, Clone)]
pub struct ImportedAnimationTrack {
    /// Index in the engine's parents-before-children joint array.
    pub joint: usize,
    /// Keyframes, in ascending time order.
    pub keys: Vec<ImportedKeyframe>,
}

/// One morph-weight keyframe: per-target weights at one sample time.
#[derive(Debug, Clone)]
pub struct ImportedMorphKey {
    /// Seconds from the clip start.
    pub time: f32,
    /// One weight per morph target, in target order.
    pub weights: Vec<f32>,
}

/// One animation extracted from a glTF file.
#[derive(Debug, Clone)]
pub struct ImportedAnimation {
    /// glTF-side name; empty if the source did not name the clip.
    pub name: String,
    /// Clip length in seconds: the largest key time across all channels, so
    /// every part of a character loops together.
    pub duration: f32,
    /// Joint tracks in joint order, at most one per joint.
    pub tracks: Vec<ImportedAnimationTrack>,
    /// Morph-target weight keys for the skinned mesh node; empty when the
    /// clip animates no morph targets.
    pub morph_track: Vec<ImportedMorphKey>,
}

/// Import one animation of a parsed glTF document, resolved against the
/// `skin_index`-th skinned node. A non-empty `animation_name` picks the clip by
/// name; otherwise `animation_index` does.
///
/// # Errors
///
/// Returns an error if the skin cannot be imported, or no clip matches the name
/// or index.
pub fn import_glb_animation_from_doc(
    doc: &GltfDoc,
    source: &str,
    skin_index: u32,
    animation_index: u32,
    animation_name: &str,
) -> Result<ImportedAnimation, String> {
    let SkinnedNode { index, skin, .. } = skinned_node(doc, source, skin_index)?;
    let skeleton = import_skeleton(doc, &skin)?;
    let mut animations = doc.doc.document.animations();
    let count = animations.len();
    let plural = if count == 1 { "" } else { "s" };
    let animation = if animation_name.is_empty() {
        animations.nth(animation_index as usize).ok_or_else(|| {
            format!(
                "'{source}': animation_index {animation_index} out of range \
                 (file has {count} animation{plural})"
            )
        })?
    } else {
        animations
            .find(|a| a.name() == Some(animation_name))
            .ok_or_else(|| {
                format!(
                    "'{source}': no animation named '{animation_name}' \
                     (file has {count} clip{plural})"
                )
            })?
    };
    Ok(import_animation(&animation, &skeleton, doc, index))
}

// The channels that move one joint.
#[derive(Default)]
struct JointCurves {
    translation: Option<Curve>,
    rotation: Option<Curve>,
    scale: Option<Curve>,
}

impl JointCurves {
    // Key the joint wherever any channel needs a key. Each channel is sampled
    // at every one of them, and a property without a channel rests.
    fn keys(&self, frame: &JointFrame) -> Vec<ImportedKeyframe> {
        let mut times: Vec<f32> = [&self.translation, &self.rotation, &self.scale]
            .into_iter()
            .flatten()
            .flat_map(Curve::key_times)
            .collect();
        times.sort_by(f32::total_cmp);
        times.dedup();
        let vec3_at = |curve: &Option<Curve>, time: f32, rest: [f32; 3]| {
            curve
                .as_ref()
                .and_then(|c| c.sample(time).first_chunk().copied())
                .unwrap_or(rest)
        };
        times
            .into_iter()
            .map(|time| ImportedKeyframe {
                time,
                pose: frame.pose(&Trs {
                    translation: vec3_at(&self.translation, time, frame.rest.translation),
                    rotation: self
                        .rotation
                        .as_ref()
                        .map_or(frame.rest.rotation, |c| quat(&c.sample(time))),
                    scale: vec3_at(&self.scale, time, frame.rest.scale),
                }),
            })
            .collect()
    }
}

// Build one clip: channels on the skeleton's nodes become joint tracks, and the
// weights channel of `mesh_node` the morph track. Channels on other nodes, and
// channels whose data is missing or malformed, contribute nothing.
fn import_animation(
    animation: &gltf::Animation<'_>,
    skeleton: &ImportedSkeleton,
    doc: &GltfDoc,
    mesh_node: usize,
) -> ImportedAnimation {
    let mut joints: BTreeMap<usize, JointCurves> = BTreeMap::new();
    let mut morph_track = Vec::new();
    let mut duration: f32 = 1.0e-3;

    for channel in animation.channels() {
        let reader = channel.reader(|b| doc.buffer_bytes(&b));
        let Some(times) = reader.read_inputs().map(Iterator::collect::<Vec<f32>>) else {
            continue;
        };
        duration = times.iter().fold(duration, |d, t| d.max(*t));
        let Some(outputs) = reader.read_outputs() else {
            continue;
        };
        let mode = channel.sampler().interpolation();
        let node = channel.target().node().index();

        if channel.target().property() == Property::MorphTargetWeights {
            if let (true, ReadOutputs::MorphTargetWeights(w)) = (node == mesh_node, outputs) {
                morph_track =
                    morph_keys(times, w.into_f32().collect(), mode).unwrap_or(morph_track);
            }
            continue;
        }
        let Some(&joint) = skeleton.node_to_joint.get(&node) else {
            continue;
        };
        let curves = joints.entry(joint).or_default();
        match outputs {
            ReadOutputs::Translations(v) => {
                curves.translation = Curve::new(times, v.flatten().collect(), 3, mode);
            }
            ReadOutputs::Rotations(v) => {
                let values = v.into_f32().flatten().collect();
                curves.rotation = Curve::rotation(times, values, mode);
            }
            ReadOutputs::Scales(v) => {
                curves.scale = Curve::new(times, v.flatten().collect(), 3, mode);
            }
            ReadOutputs::MorphTargetWeights(_) => {}
        }
    }

    ImportedAnimation {
        name: animation.name().unwrap_or("").to_string(),
        duration,
        tracks: joints
            .into_iter()
            .map(|(joint, curves)| ImportedAnimationTrack {
                joint,
                keys: curves.keys(&skeleton.frames[joint]),
            })
            .filter(|track| !track.keys.is_empty())
            .collect(),
        morph_track,
    }
}

// Morph keys from a weights channel, whose values hold every target's weight
// for each key in turn.
fn morph_keys(
    times: Vec<f32>,
    values: Vec<f32>,
    mode: gltf::animation::Interpolation,
) -> Option<Vec<ImportedMorphKey>> {
    let per_key = match mode {
        gltf::animation::Interpolation::CubicSpline => 3,
        _ => 1,
    };
    let targets = values.len().checked_div(times.len() * per_key)?;
    let curve = Curve::new(times, values, targets, mode)?;
    Some(
        curve
            .key_times()
            .into_iter()
            .map(|time| ImportedMorphKey {
                time,
                weights: curve.sample(time),
            })
            .collect(),
    )
}
