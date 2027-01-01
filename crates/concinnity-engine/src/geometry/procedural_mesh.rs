//! `ProceduralMesh`'s `Component` impl is generated centrally (see
//! `cn_impl_components!`).

use crate::ecs::PayloadLocator;
use crate::geometry::shape::MeshShape;
use alloc::vec::Vec;

/// Geometry built by a named generator at compile time. Use for standard shapes
/// and for parts that a few outlines describe.
///
/// For custom / hand-authored geometry use [Mesh](#mesh) instead.
///
/// The mesh is one [`MeshShape`](#meshshape), whose fields sit at the top level,
/// less the shapes in `cuts`.
///
/// ```rust
/// # use concinnity_engine::components::{MeshShape, ProceduralMesh};
/// ProceduralMesh {
///     shape: MeshShape {
///         generator: "room".into(),
///         half_width: Some(16.0),
///         half_depth: Some(20.0),
///         ceiling_height: Some(3.5),
///         ..Default::default()
///     },
///     ..Default::default()
/// };
/// ```
///
/// A tire, turned from half its cross-section and lying along Y:
///
/// ```json
/// ["ProceduralMesh", {
///   "$id": "tire", "generator": "lathe", "segments": 48,
///   "profile": [[0.2, 0], [0.33, 0], [0.33, 0.08], [0.3, 0.11], [0.2, 0.1]],
///   "mirror": ["y"]
/// }]
/// ```
///
/// A block with a row of three holes through it:
///
/// ```json
/// ["ProceduralMesh", {
///   "$id": "bracket", "generator": "box", "half_extents": [0.4, 0.05, 0.1],
///   "cuts": [{
///     "generator": "cylinder", "radius": 0.05, "height": 0.2,
///     "position": [-0.25, 0, 0], "repeat": [{"count": 3, "step": [0.25, 0, 0]}]
///   }]
/// }]
/// ```
#[derive(
    Debug,
    Clone,
    PartialEq,
    crate::ecs::ReadableSerde,
    crate::ecs::AssetFields,
    crate::ecs::AssetDefault,
    crate::blob::BlobForm,
)]
#[serde(default)]
pub struct ProceduralMesh {
    /// The shape the mesh is built from.
    #[serde(flatten)]
    pub shape: MeshShape,

    /// Shapes removed from the mesh, in order. Each is placed, repeated and
    /// mirrored on its own, and must reach the mesh. The mesh and every cut
    /// must be closed solids, which `plane`, `room` and `water_grid` are not.
    /// An `edge_radius` on a cut rounds the rims it leaves in flat faces of the
    /// mesh: those of holes, slots, arches and pockets, and the front and back
    /// of a doorway or notch in a mesh with sharp edges, whose short edges
    /// through the mesh stay sharp. A rim on a curved surface, over an edge of
    /// the mesh, at a steep slant or with a corner where two cuts meet stays
    /// sharp too, one without the room gets a smaller round all along, and an
    /// edge between two cuts stays sharp. The build warns about these. Edges
    /// within one cut keep the cut's own shape. On a slanted cut, `edge_radius`
    /// is how far the round reaches from the rim.
    pub cuts: Vec<MeshShape>,

    /// Number of level-of-detail versions to generate, including the original.
    /// `1` (the default) generates none; values are clamped to `[1, 8]`.
    #[asset(default = 1)]
    pub lod_levels: u32,
    /// Camera distances at which to switch to each lower-detail version; length
    /// should be `lod_levels - 1`. Empty lets the build choose defaults.
    pub lod_distances: Vec<f32>,

    /// Injected at load time from the compiled blob payload.
    #[serde(skip)]
    pub locator: Option<PayloadLocator>,
}
