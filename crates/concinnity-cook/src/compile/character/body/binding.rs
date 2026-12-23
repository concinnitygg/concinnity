// How a shape's surface is shared between the joints it names.

use concinnity_core::math::vec3::{add, dot, normalize, sub};
use concinnity_core::math::{SaturatingFrom, smoothstep};
use concinnity_engine::components::SkeletonJoint;

use crate::compile::character::frame::BoneFrame;

// The joints a vertex may be bound to.
const SLOTS: usize = 4;

// Weight per joint of the skeleton.
pub(super) type Weights = Vec<f32>;

// Where one joint of a run hands over to the next.
struct Joint {
    index: usize,
    // The plane it takes over at, facing down its own bone.
    origin: [f32; 3],
    facing: [f32; 3],
}

pub(super) struct Binding {
    joints: Vec<Joint>,
}

impl Binding {
    pub(super) fn new(
        names: &[String],
        skeleton: &[SkeletonJoint],
        frames: &[BoneFrame],
    ) -> Result<Self, String> {
        if names.is_empty() {
            return Err("`joints` is empty; name the joint that moves the shape".to_string());
        }
        let mut joints: Vec<Joint> = Vec::with_capacity(names.len());
        for name in names {
            let index = skeleton
                .iter()
                .position(|j| j.name == *name)
                .ok_or_else(|| format!("`joints` names '{name}', which is not in the skeleton"))?;
            let mut facing = frames[index].axis;
            if let Some(before) = joints.last() {
                if skeleton[index].parent != i32::saturating_from(before.index) {
                    return Err(format!(
                        "`joints` lists '{name}' after '{}', which is not its parent",
                        skeleton[before.index].name
                    ));
                }
                // Halfway through the bend, so both sides of it share alike.
                let into = sub(frames[index].origin, frames[before.index].origin);
                if dot(into, into) > 0.0 && dot(into, facing) > 0.0 {
                    facing = normalize(add(normalize(into), facing));
                }
            }
            joints.push(Joint {
                index,
                origin: frames[index].origin,
                facing,
            });
        }
        Ok(Self { joints })
    }

    // The share each joint has of the surface at `p`, where the shape is
    // `radius` thick, mixed into `into` by `amount`.
    pub(super) fn mix(&self, p: [f32; 3], radius: f32, amount: f32, into: &mut [f32]) {
        for w in into.iter_mut() {
            *w *= 1.0 - amount;
        }
        let mut left = amount;
        for (i, joint) in self.joints.iter().enumerate() {
            // How much of what reached this joint goes on to the next.
            let on = self.joints.get(i + 1).map_or(0.0, |next| {
                smoothstep(-radius, radius, dot(sub(p, next.origin), next.facing))
            });
            into[joint.index] += left * (1.0 - on);
            left *= on;
        }
    }
}

// The four largest of `weights`, less the fifth, so that a joint has faded out
// where another takes its slot.
pub(super) fn strongest(weights: &[f32]) -> ([u32; SLOTS], [f32; SLOTS]) {
    let mut order: Vec<usize> = (0..weights.len()).collect();
    order.sort_by(|&a, &b| weights[b].total_cmp(&weights[a]).then(a.cmp(&b)));
    let rest = order.get(SLOTS).map_or(0.0, |&j| weights[j]);
    let mut joints = [0; SLOTS];
    let mut kept = [0.0; SLOTS];
    for (slot, &j) in order.iter().take(SLOTS).enumerate() {
        let weight = weights[j] - rest;
        if weight > 0.0 {
            joints[slot] = u32::saturating_from(j);
            kept[slot] = weight;
        }
    }
    let sum: f32 = kept.iter().sum();
    if sum > 0.0 {
        (joints, kept.map(|w| w / sum))
    } else {
        // Five joints or more with one share between them.
        (
            [u32::saturating_from(order[0]), 0, 0, 0],
            [1.0, 0.0, 0.0, 0.0],
        )
    }
}
