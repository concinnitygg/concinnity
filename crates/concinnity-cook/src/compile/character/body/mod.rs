//! Builds the mesh a `SkinnedBody` describes: each part's shapes become one
//! smooth surface, and each vertex is bound to the joints of the shapes it came
//! from.

mod binding;
mod field;
mod net;
mod rig;
mod shape;

#[cfg(test)]
mod tests;

use concinnity_engine::components::{
    BodyPart, BodyShape, SkeletonJoint, SkinnedBody, SkinnedVertexData,
};
use rayon::prelude::*;

use super::frame::{BoneFrame, bone_frames};
use crate::import::glb::ImportedSkinnedMesh;
use binding::Binding;
use field::{Blended, Field};
use shape::Shape;

const WHITE: [f32; 3] = [1.0; 3];

/// The skeleton that moves `body`. `own` is the one authored beside it.
///
/// # Errors
///
/// Returns why the body and the skeleton do not go together.
pub(crate) fn skeleton(
    body: &SkinnedBody,
    own: &[SkeletonJoint],
) -> Result<Vec<SkeletonJoint>, String> {
    rig::skeleton(body, own).map_err(|e| format!("`body`: {e}"))
}

/// Check everything about `body` that can be told without building it.
///
/// # Errors
///
/// Returns the first thing wrong with it.
pub(crate) fn check(body: &SkinnedBody, own: &[SkeletonJoint]) -> Result<(), String> {
    fields(body, &skeleton(body, own)?).map(|_| ())
}

/// Build the mesh of `body`.
///
/// # Errors
///
/// Returns what is wrong with the body, or that it has too many vertices.
pub(crate) fn build(
    body: &SkinnedBody,
    own: &[SkeletonJoint],
) -> Result<ImportedSkinnedMesh, String> {
    let skeleton = skeleton(body, own)?;
    let mut mesh = ImportedSkinnedMesh {
        vertices: Vec::new(),
        indices: Vec::new(),
        skeleton: Vec::new(),
        morph_target_names: Vec::new(),
        morph_deltas: Vec::new(),
    };
    for (label, color, field) in fields(body, &skeleton)? {
        let net = net::build(&field).map_err(|e| format!("`body`: {label}: {e}"))?;
        if net.triangles.is_empty() {
            return Err(format!(
                "`body`: {label} is thinner than its `detail`, so nothing is left of it"
            ));
        }
        let base = mesh.vertices.len();
        let vertices: Vec<_> = net
            .positions
            .par_iter()
            .zip(&net.normals)
            .map(|(&pos, &normal)| {
                let weights = field.weights(pos, skeleton.len());
                let (joints, weights) = binding::strongest(&weights);
                SkinnedVertexData {
                    pos,
                    color,
                    uv: [0.0; 2],
                    normal: Some(normal),
                    joints,
                    weights,
                }
            })
            .collect();
        mesh.vertices.extend(vertices);
        for corner in net.triangles.iter().flatten() {
            let index = u16::try_from(base + corner).map_err(|_| {
                "`body`: it has more than 65,536 vertices; give its parts a larger `detail`"
                    .to_string()
            })?;
            mesh.indices.push(index);
        }
    }
    mesh.skeleton = skeleton;
    Ok(mesh)
}

// Each part's name for an error, color and surface.
fn fields(
    body: &SkinnedBody,
    skeleton: &[SkeletonJoint],
) -> Result<Vec<(String, [f32; 3], Field)>, String> {
    let frames = bone_frames(skeleton, &[]);
    let parts = rig::parts(body).map_err(|e| format!("`body`: {e}"))?;
    let mut fields = Vec::with_capacity(parts.len());
    for (i, part) in parts.iter().enumerate() {
        let label = if part.name.is_empty() {
            format!("part {i}")
        } else {
            format!("part '{}'", part.name)
        };
        let field = field(part, skeleton, &frames).map_err(|e| format!("`body`: {label}: {e}"))?;
        fields.push((label, part.color.unwrap_or(WHITE), field));
    }
    Ok(fields)
}

fn field(
    part: &BodyPart,
    skeleton: &[SkeletonJoint],
    frames: &[BoneFrame],
) -> Result<Field, String> {
    let blend = part.blend.unwrap_or_default();
    let cell = part.detail.unwrap_or_default();
    if !blend.is_finite() || blend < 0.0 {
        return Err("`blend` must be 0 or more".to_string());
    }
    if !cell.is_finite() || cell <= 0.0 {
        return Err("`detail` must be above 0".to_string());
    }
    if part.shapes.is_empty() {
        return Err("it has no `shapes`".to_string());
    }
    let build =
        |shape: &BodyShape| Shape::new(shape, Binding::new(&shape.joints, skeleton, frames)?);
    let shapes = part
        .shapes
        .iter()
        .enumerate()
        .map(|(i, shape)| {
            let mirrored = shape.mirror.then(|| build(&mirror(shape))).transpose();
            build(shape)
                .and_then(|shape| {
                    Ok(Blended {
                        shape,
                        mirrored: mirrored?,
                    })
                })
                .map_err(|e| format!("`shapes[{i}]`: {e}"))
        })
        .collect::<Result<_, _>>()?;
    Ok(Field {
        shapes,
        blend,
        cell,
    })
}

// `shape` reflected across X, on the other side's joints.
fn mirror(shape: &BodyShape) -> BodyShape {
    let mut mirrored = shape.clone();
    for point in &mut mirrored.points {
        point[0] = -point[0];
    }
    for joint in &mut mirrored.joints {
        if let Some(name) = joint.strip_suffix("_l") {
            *joint = format!("{name}_r");
        } else if let Some(name) = joint.strip_suffix("_r") {
            *joint = format!("{name}_l");
        }
    }
    mirrored
}
