// Point-light schema.

/// A light shining equally in every direction from one point.
///
/// Its brightness falls with the square of the distance, as real light does:
/// `intensity / d^2`, eased to zero at `range` by the window
/// `1 - (d / range)^4`. At one meter a light of intensity 1 is as bright as a
/// [`DirectionalLight`](#directionallight) of intensity 1 (a candela to its
/// lux), and at three meters it takes an intensity of 9.
///
/// The forward renderer lights every surface from all declared point lights (up
/// to a large per-scene budget). Secondary effects (volumetric fog, SDF
/// raymarching, and reflection-probe capture) still consider only the first 8.
///
/// ```rust
/// # use concinnity_engine::components::PointLight;
/// PointLight {
///     position: [2.0, 2.5, -3.0],
///     color: [1.0, 0.8, 0.5],
///     intensity: 18.0,
///     range: 6.0,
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
pub struct PointLight {
    /// World-space position of the light source.
    #[asset(default = [0.0, 2.5, 0.0])]
    pub position: [f32; 3],
    /// Linear-space RGB color of the light.
    #[asset(default = [1.0, 1.0, 1.0])]
    pub color: [f32; 3],
    /// Brightness one meter away, as a multiplier on the color.
    #[asset(default = 18.0)]
    pub intensity: f32,
    /// Maximum reach in world units; the light is zero from this distance on.
    /// A shorter range costs less and dims only the last stretch.
    #[asset(default = 6.0)]
    pub range: f32,
}
