//! The authored description of one generated shape, and the generators that
//! build it: which one, its dimensions, and where its copies sit.

mod build;
mod loft;
mod placement;
mod surface;
mod sweep;

use alloc::string::String;
use alloc::vec::Vec;

use super::Vert;

pub use build::{build_shape, check_edge_radius, join_pieces};

/// The vertices and indices of one connected part of a mesh.
pub type Piece = (Vec<Vert>, Vec<u16>);

/// One shape built by a named generator, then placed, repeated and mirrored.
///
/// A [`ProceduralMesh`](#proceduralmesh) is a shape, and each of its `cuts` is
/// another. The generator builds the shape around the origin; `scale`,
/// `rotation_deg` and `position` then place it, `repeat` copies it, and
/// `mirror` reflects the result.
///
/// The generators:
///
/// - `box`, `cylinder`, `sphere`, `plane`, `room`, `water_grid`: standard
///   shapes, sized by the fields that name them.
/// - `extrude`: `profile` as an `[x, z]` outline, given `height` along Y.
/// - `lathe`: `profile` as an `[radius, y]` outline, turned around the Y axis.
/// - `loft`: a skin over the outlines in `sections`, which stand along Z.
/// - `sweep`: `profile` as an `[x, y]` outline, carried along `path`. Where the
///   path starts, X points to the left of travel and Y points up, or along Z if
///   the path starts straight up or down. The outline then turns with the path.
///
/// Textures repeat once per world unit across a shape, in whole repeats around
/// a `cylinder`, `sphere` or `lathe` so they meet themselves. `scale` stretches
/// them with the shape. `wrap_once` fits one picture around a sphere.
///
/// Every outline closes from its last point back to its first, and may run in
/// either direction.
#[derive(
    Debug,
    Clone,
    PartialEq,
    serde::Serialize,
    serde::Deserialize,
    crate::ecs::AssetFields,
    crate::ecs::AssetDefault,
    crate::blob::BlobForm,
)]
#[serde(default)]
pub struct MeshShape {
    /// Generator name (required): `box`, `cylinder`, `sphere`, `plane`, `room`,
    /// `water_grid`, `extrude`, `lathe`, `loft` or `sweep`.
    pub generator: String,

    /// Half-width along X, in world units. Defaults to 8 for `room`, 1 for
    /// `plane` and 10 for `water_grid`.
    pub half_width: Option<f32>,
    /// Half-depth along Z, in world units. Defaults to 10 for `room`, 1 for
    /// `plane` and 10 for `water_grid`.
    pub half_depth: Option<f32>,
    /// Ceiling height for the `room` generator, in world units. Defaults to 3.5.
    pub ceiling_height: Option<f32>,

    /// Half-extents `[x, y, z]` for the `box` generator.
    pub half_extents: Option<[f32; 3]>,

    /// Radius for the `cylinder` and `sphere` generators.
    pub radius: Option<f32>,
    /// Height for the `cylinder` and `extrude` generators.
    pub height: Option<f32>,
    /// Number of segments around the `cylinder`, `sphere` and `lathe`
    /// generators. Defaults to 32 for `lathe` and 16 for the others.
    pub segments: Option<u32>,
    /// Number of horizontal rings on the `sphere` generator.
    pub rings: Option<u32>,
    /// Whether a texture wraps a `sphere` once, the way a globe's map does,
    /// instead of repeating.
    pub wrap_once: bool,

    /// Grid subdivisions for the `water_grid` generator. For `loft` and
    /// `sweep`, the steps between one section or path point and the next: more
    /// than 1 bends the shape through them in a smooth curve instead of
    /// straight runs.
    pub subdivisions: Option<u32>,

    /// 2D outline `[[a, b], ...]` for the `extrude`, `lathe` and `sweep`
    /// generators, and for each `loft` section without `points` of its own.
    pub profile: Option<Vec<[f32; 2]>>,
    /// Corner-rounding radius for the outline of the `extrude`, `lathe` and
    /// `sweep` generators. 0 keeps sharp corners. A `lathe` turns the corners
    /// into its edges, and keeps those on the axis sharp.
    pub corner_radius: Option<f32>,
    /// Number of segments used to round each corner.
    pub corner_segments: Option<u32>,
    /// Radius of the round on the edges of the `box`, `cylinder` and `extrude`
    /// generators, in world units. 0 keeps sharp edges. On an `extrude` it
    /// rounds the rims of the two ends, and `corner_radius` the edges along the
    /// height. The shape stays the same size, and a radius too large for it is
    /// reduced to fit. On a shape in `cuts`, whatever its generator, it rounds
    /// the rims the cut leaves in flat faces instead.
    pub edge_radius: f32,
    /// Number of faces across each rounded edge, 1 to 8.
    #[asset(default = 3)]
    pub edge_segments: u32,
    /// The outlines the `loft` generator skins over, in order of increasing `z`.
    /// They all need the same number of points.
    pub sections: Vec<LoftSection>,
    /// The points `[[x, y, z], ...]` the `sweep` generator follows, with the
    /// outline's X to the left of travel and its Y up. A path that
    /// ends where it starts closes into a loop.
    pub path: Vec<[f32; 3]>,
    /// The angle in degrees at which an edge turns sharp, for the `lathe`,
    /// `loft` and `sweep` generators. Faces that meet at less are shaded as one
    /// rounded surface; 0 shades every face flat.
    #[asset(default = 40.0)]
    pub smooth_angle: f32,

    /// Where the shape sits, in the mesh's own space.
    pub position: [f32; 3],
    /// Euler rotation in degrees `[pitch, yaw, roll]`, YXZ order, same as
    /// [Prop](#prop).
    pub rotation_deg: [f32; 3],
    /// Scale along each axis, applied before the rotation.
    #[asset(default = [1.0, 1.0, 1.0])]
    pub scale: [f32; 3],
    /// Copies of the placed shape. Each entry copies everything the ones before
    /// it made, so two entries make a grid.
    pub repeat: Vec<MeshRepeat>,
    /// Axes to reflect the shape across, each adding the mirror image. A shape
    /// with a flat side on the mirror plane joins its image there without a
    /// seam, so half a symmetric shape is enough. The edges around that side stay
    /// sharp, so a rounded shape joins too. The exceptions are a side along a
    /// `sweep` and a flat wall of a `cylinder` or `lathe` with few `segments`:
    /// their rounded edges leave a groove there.
    pub mirror: Vec<MirrorAxis>,
}

/// One outline of a `loft` [`MeshShape`](#meshshape).
#[derive(
    Debug,
    Clone,
    PartialEq,
    serde::Serialize,
    serde::Deserialize,
    crate::ecs::AssetFields,
    crate::ecs::AssetDefault,
    crate::blob::BlobForm,
)]
#[serde(default)]
pub struct LoftSection {
    /// Where the outline stands along Z.
    pub z: f32,
    /// The outline's `[x, y]` points. Empty uses the shape's `profile`.
    pub points: Vec<[f32; 2]>,
    /// Scale of the outline along X and Y. `[0, 0]` closes the skin to a tip.
    #[asset(default = [1.0, 1.0])]
    pub scale: [f32; 2],
    /// Offset of the scaled outline along X and Y.
    pub offset: [f32; 2],
}

/// A row or ring of copies of a [`MeshShape`](#meshshape).
///
/// Each copy is the one before it turned by `turn_deg` around the origin, then
/// moved by `step`. A turn alone makes a ring, a step alone a row, and both a
/// spiral.
#[derive(
    Debug,
    Clone,
    PartialEq,
    serde::Serialize,
    serde::Deserialize,
    crate::ecs::AssetFields,
    crate::ecs::AssetDefault,
    crate::blob::BlobForm,
)]
#[serde(default)]
pub struct MeshRepeat {
    /// How many there are, the original included.
    #[asset(default = 1)]
    pub count: u32,
    /// How far each copy moves from the last.
    pub step: [f32; 3],
    /// How far each copy turns from the last, in Euler degrees
    /// `[pitch, yaw, roll]`.
    pub turn_deg: [f32; 3],
}

/// The axis a [`MeshShape`](#meshshape) is reflected along.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[derive(crate::components::Vocabulary, crate::blob::BlobForm)]
pub enum MirrorAxis {
    /// Left to right, across the plane where X is 0.
    #[vocab("x")]
    X,
    /// Top to bottom, across the plane where Y is 0.
    #[vocab("y")]
    Y,
    /// Front to back, across the plane where Z is 0.
    #[vocab("z")]
    Z,
}

#[cfg(test)]
mod tests;
