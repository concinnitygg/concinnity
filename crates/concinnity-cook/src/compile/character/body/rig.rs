// The ready-made bodies a `SkinnedBody` can start from: a skeleton and the
// parts that cover it.

use std::sync::OnceLock;

use concinnity_core::math::vec3::sub;
use concinnity_core::math::{SaturatingFrom, vec3};
use concinnity_engine::components::{BodyPart, BodyShape, SkeletonJoint, SkinnedBody};
use serde::Deserialize;

use crate::compile::character::frame::check_parents;

const HUMANOID: &str = "humanoid";
const HUMANOID_JSON: &str = include_str!("humanoid.json");

// Height of the ready-made bodies, which every authored length is given at.
const BUILT_HEIGHT: f32 = 1.8;
// The least `height` may be.
const MIN_HEIGHT: f32 = 0.05;

#[derive(Deserialize)]
struct Rig {
    joints: Vec<RigJoint>,
    parts: Vec<BodyPart>,
    // The parts `girth` leaves alone.
    fixed_girth: Vec<String>,
}

#[derive(Deserialize)]
struct RigJoint {
    name: String,
    // Empty for the root.
    #[serde(default)]
    parent: String,
    // In mesh space.
    at: [f32; 3],
}

#[expect(
    clippy::expect_used,
    reason = "parses only the bundled rig, which its tests parse too"
)]
fn humanoid() -> &'static Rig {
    static RIG: OnceLock<Rig> = OnceLock::new();
    RIG.get_or_init(|| serde_json::from_str(HUMANOID_JSON).expect("the bundled rig parses"))
}

impl Rig {
    fn skeleton(&self) -> Vec<SkeletonJoint> {
        self.joints
            .iter()
            .map(|joint| {
                let parent = self.joints.iter().position(|j| j.name == joint.parent);
                SkeletonJoint {
                    name: joint.name.clone(),
                    parent: parent.map_or(-1, i32::saturating_from),
                    translation: parent.map_or(joint.at, |p| sub(joint.at, self.joints[p].at)),
                    ..SkeletonJoint::default()
                }
            })
            .collect()
    }

    fn parts(&self, girth: f32) -> Vec<BodyPart> {
        let mut parts = self.parts.clone();
        for part in &mut parts {
            if self.fixed_girth.contains(&part.name) {
                continue;
            }
            for radius in part.shapes.iter_mut().flat_map(|s| &mut s.radii) {
                *radius *= girth;
            }
        }
        parts
    }
}

// How much larger than built `body` is.
fn size(body: &SkinnedBody) -> Result<f32, String> {
    let size = body.height / BUILT_HEIGHT;
    if size.is_finite() && body.height >= MIN_HEIGHT {
        Ok(size)
    } else {
        Err(format!("`height` must be {MIN_HEIGHT} or more"))
    }
}

fn rig(body: &SkinnedBody) -> Result<Option<&'static Rig>, String> {
    match body.rig.as_str() {
        "" => Ok(None),
        HUMANOID => Ok(Some(humanoid())),
        other => Err(format!(
            "unknown rig '{other}'; the ready-made one is '{HUMANOID}'"
        )),
    }
}

// The skeleton that moves `body`: the ready-made one, or `own`.
pub(super) fn skeleton(
    body: &SkinnedBody,
    own: &[SkeletonJoint],
) -> Result<Vec<SkeletonJoint>, String> {
    let mut skeleton = match rig(body)? {
        Some(_) if !own.is_empty() => {
            return Err("`rig` brings its own skeleton; remove `skeleton` or `rig`".to_string());
        }
        Some(rig) => rig.skeleton(),
        None if own.is_empty() => {
            return Err("it needs a `rig`, or a `skeleton` beside it".to_string());
        }
        None => {
            check_parents(own)?;
            own.to_vec()
        }
    };
    let size = size(body)?;
    for joint in &mut skeleton {
        joint.translation = vec3::scale(joint.translation, size);
    }
    Ok(skeleton)
}

// Every part of `body` at its final size.
pub(super) fn parts(body: &SkinnedBody) -> Result<Vec<BodyPart>, String> {
    if !(0.6..=1.8).contains(&body.girth) {
        return Err("`girth` must be from 0.6 to 1.8".to_string());
    }
    for (i, part) in body.parts.iter().enumerate() {
        if !part.name.is_empty() && body.parts[..i].iter().any(|p| p.name == part.name) {
            return Err(format!("two of its `parts` are named '{}'", part.name));
        }
    }
    let mut parts = rig(body)?.map_or_else(Vec::new, |rig| rig.parts(body.girth));
    for part in &body.parts {
        match parts
            .iter_mut()
            .find(|p| !p.name.is_empty() && p.name == part.name)
        {
            Some(own) => change(own, part),
            None => parts.push(part.clone()),
        }
    }
    if parts.is_empty() {
        return Err("it has no `parts`".to_string());
    }
    let size = size(body)?;
    for part in &mut parts {
        part.blend = Some(part.blend.unwrap_or(0.03) * size);
        part.detail = Some(part.detail.unwrap_or(0.012) * size);
        part.shapes.iter_mut().for_each(|shape| grow(shape, size));
    }
    Ok(parts)
}

// Replace what `with` gives.
fn change(part: &mut BodyPart, with: &BodyPart) {
    part.color = with.color.or(part.color);
    part.blend = with.blend.or(part.blend);
    part.detail = with.detail.or(part.detail);
    if !with.shapes.is_empty() {
        part.shapes.clone_from(&with.shapes);
    }
}

fn grow(shape: &mut BodyShape, size: f32) {
    for point in &mut shape.points {
        *point = vec3::scale(*point, size);
    }
    for radius in &mut shape.radii {
        *radius *= size;
    }
}
