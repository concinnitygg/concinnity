//! Backend-agnostic decal support: the `Decal` a world places, the per-decal
//! model / inverse-model matrix math, the `DecalSet` a scene keeps its decals
//! in, and the `VisibleDecals` each frame picks from it for the backends to
//! upload.
//! A decal is a box. The cluster binning kernel marks the clusters each box
//! reaches, and the forward pass stamps a fragment's decals into its base
//! color before lighting it, so a decal is lit and shadowed as its surface is.

mod record;
mod set;
mod tree;
mod visible;

use crate::ecs::TextureHandle;
pub use record::{DecalRecord, build_decal_records, decal_model_matrix, invert_decal_model};
pub use set::{DecalSet, seeded_decals};
pub use visible::{DecalSpan, DecalView, MAX_DECAL_ROWS, MAX_VISIBLE_DECALS, VisibleDecals};

/// A projected texture stamped onto whatever scene geometry sits inside the
/// decal's oriented box.
///
/// The decal is a box volume positioned by `position`/`rotation_deg`/`size` in
/// world space. The texture is projected down the box's local +Y axis onto the
/// local X-Z plane and stamped onto the surfaces inside the box; anything
/// outside the box is unaffected. Surfaces near the box's top and bottom faces
/// fade out so the stamp doesn't show a hard edge on a curved surface.
///
/// The defaults orient the decal as a ground stamp: a flat 1×1 m square laid on
/// the world X-Z plane, projecting down from +Y. To stamp a wall, rotate so
/// local +Y points into the surface (e.g. `rotation_deg:[0,0,90]` for a +X
/// wall).
///
/// A decal replaces the base color of the opaque surfaces it stamps, so it is
/// lit and shadowed as they are.
///
/// Limits:
/// - A decal changes base color only. The surface keeps its roughness,
///   metallic value and normals, so a decal on a metallic surface only tints
///   its reflections and looks faint.
/// - Grass blades, [`SdfVolume`](#sdfvolume) surfaces, water and glass take no
///   decals.
/// - A world holds any number of decals, and the ones out of view cost next to
///   nothing. A view shows at most 4096 at once, the ones that look largest.
///   The last 512 of those places fade, so past 3584 in view the smallest are
///   partly faded. A decal smaller than about two pixels across fades too.
/// - The WebGPU renderer draws no decals.
///
/// ```rust
/// # use concinnity_engine::components::Decal;
/// Decal {
///     position: [2.0, 0.01, -1.5],
///     size: [1.5, 0.5, 1.5],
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
pub struct Decal {
    /// The [Texture](#texture) asset projected onto the scene.
    pub texture: Option<TextureHandle>,
    /// World-space position of the decal box's center.
    pub position: [f32; 3],
    /// Euler rotation in degrees [pitch, yaw, roll], YXZ order, same as
    /// [Prop](#prop).
    pub rotation_deg: [f32; 3],
    /// Local-space box extents. Local +Y is the projection axis; the texture
    /// is sampled on the local X-Z plane. A non-positive component disables
    /// the decal.
    #[asset(default = [1.0, 1.0, 1.0])]
    pub size: [f32; 3],
    /// Linear-space RGBA tint multiplied with the sampled texture. The alpha
    /// channel scales how much of the surface the decal covers, so `[1,1,1,0]`
    /// hides the decal.
    #[asset(default = [1.0, 1.0, 1.0, 1.0])]
    pub tint: [f32; 4],
    /// When false the decal is skipped each frame.
    #[asset(default = true)]
    pub visible: bool,
}
