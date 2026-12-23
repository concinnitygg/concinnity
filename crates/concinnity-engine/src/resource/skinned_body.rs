//! The authored description of a generated body: the shapes a `SkinnedMesh`'s
//! surface is blended from, and the joints that move them. The cook builds the
//! mesh.

use alloc::string::String;
use alloc::vec::Vec;

/// A body for a [`SkinnedMesh`](#skinnedmesh), blended from rounded shapes and
/// bound to its joints by the build.
///
/// `rig` picks a ready-made body. `humanoid` is a person in a relaxed pose with
/// the arms held away from the sides, standing on the origin and facing +Z, so
/// its left is +X. It has the parts `head`, `hands`, `top`, `trousers`, `shoes`
/// and `soles`. Name one of them in `parts` to recolor it or give it new
/// shapes; a part of any other name is added.
///
/// Every length is that of a body 1.8 tall, and `height` scales the whole of
/// it. At that size the humanoid's joints stand at:
///
/// | Joint         | Parent        | Position              |
/// | ------------- | ------------- | --------------------- |
/// | `root`        |               | `[0, 0, 0]`           |
/// | `hips`        | `root`        | `[0, 0.95, 0]`        |
/// | `spine`       | `hips`        | `[0, 1.06, -0.005]`   |
/// | `chest`       | `spine`       | `[0, 1.19, -0.01]`    |
/// | `upper_chest` | `chest`       | `[0, 1.32, -0.015]`   |
/// | `neck`        | `upper_chest` | `[0, 1.49, -0.015]`   |
/// | `head`        | `neck`        | `[0, 1.6, -0.005]`    |
/// | `clavicle_l`  | `upper_chest` | `[0.03, 1.45, -0.01]` |
/// | `upper_arm_l` | `clavicle_l`  | `[0.18, 1.44, -0.01]` |
/// | `forearm_l`   | `upper_arm_l` | `[0.36, 1.225, -0.015]` |
/// | `hand_l`      | `forearm_l`   | `[0.52, 1.034, 0.01]` |
/// | `thigh_l`     | `hips`        | `[0.095, 0.91, 0]`    |
/// | `shin_l`      | `thigh_l`     | `[0.1, 0.5, 0.012]`   |
/// | `foot_l`      | `shin_l`      | `[0.1, 0.09, -0.015]` |
/// | `toe_l`       | `foot_l`      | `[0.108, 0.03, 0.115]` |
///
/// The `_r` joints mirror the `_l` ones across X. These are the joint names of
/// the `builtin:humanoid` [`CharacterSchema`](#characterschema), so a
/// [`CharacterShape`](#charactershape) can change their proportions. Leave its
/// `bake` off if a clip plays on the body, since the clip would undo the change.
///
/// Without a `rig`, `parts` is the whole body and the mesh's own `skeleton`
/// moves it.
///
/// The mesh takes its colors from its parts and has no texture coordinates.
#[derive(
    Debug,
    Clone,
    PartialEq,
    serde::Serialize,
    serde::Deserialize,
    crate::ecs::AssetFields,
    crate::ecs::AssetDefault,
)]
#[serde(default)]
pub struct SkinnedBody {
    /// The ready-made body to start from: `humanoid`, or empty for none.
    pub rig: String,
    /// Height the 1.8 tall body is scaled to, in world units, 0.05 or more. It
    /// scales every part and joint alike.
    #[asset(default = 1.8)]
    pub height: f32,
    /// How stout the ready-made body's trunk and limbs are, from 0.6 to 1.8. 1
    /// is its own build.
    #[asset(default = 1.0)]
    pub girth: f32,
    /// The parts to change in the ready-made body or add to it.
    pub parts: Vec<BodyPart>,
}

/// One closed surface of a [`SkinnedBody`](#skinnedbody), in one color. Its
/// shapes blend into each other but not into another part's, so the edge
/// between two parts stays crisp.
#[derive(
    Debug,
    Clone,
    PartialEq,
    serde::Serialize,
    serde::Deserialize,
    crate::ecs::AssetFields,
    crate::ecs::AssetDefault,
)]
#[serde(default)]
pub struct BodyPart {
    /// Name of the part. That of one of the ready-made body's parts changes
    /// that part: the fields given here replace its own. No two entries may share
    /// a name.
    pub name: String,
    /// Color `[r, g, b]` in [0, 1]. Defaults to white.
    pub color: Option<[f32; 3]>,
    /// How far apart two shapes start to melt into each other. Defaults to
    /// 0.03; 0 joins them in a crease.
    pub blend: Option<f32>,
    /// Size of the triangles the surface is built from. Smaller keeps finer
    /// shapes and makes more vertices; a shape thinner than this is lost.
    /// Defaults to 0.012.
    pub detail: Option<f32>,
    /// The shapes the part is blended from.
    pub shapes: Vec<BodyShape>,
}

/// One rounded shape of a [`BodyPart`](#bodypart): a ball, or a limb of
/// changing thickness along a run of points.
#[derive(
    Debug,
    Clone,
    PartialEq,
    serde::Serialize,
    serde::Deserialize,
    crate::ecs::AssetFields,
    crate::ecs::AssetDefault,
)]
#[serde(default)]
pub struct BodyShape {
    /// Names of the joints that move the shape: one for a rigid shape, or a run
    /// down the skeleton, each joint the parent of the next. The shape bends
    /// smoothly where one joint of a run hands over to the next.
    pub joints: Vec<String>,
    /// The points `[[x, y, z], ...]` the shape runs through, in the mesh's own
    /// space. One makes a ball; three or more bend in a smooth curve.
    pub points: Vec<[f32; 3]>,
    /// Radius at each point. A single radius serves every point.
    pub radii: Vec<f32>,
    /// Thickness along each axis `[x, y, z]`, as a multiple of the radius. The
    /// points stay where they are.
    #[asset(default = [1.0, 1.0, 1.0])]
    pub stretch: [f32; 3],
    /// Also build the shape's mirror image across X, on the other side's
    /// joints: `_l` and `_r` at the end of a joint name trade places.
    pub mirror: bool,
}
