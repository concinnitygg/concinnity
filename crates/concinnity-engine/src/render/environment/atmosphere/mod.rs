//! A physically based sky: the `Atmosphere` a world declares, resolved into the numbers
//! the renderer draws it from, and the CPU halves of what the shaders compute.
//!
//! The technique is Hillaire's (EGSR 2020): a few small lookup tables built on
//! the GPU every frame from the air's scattering coefficients, then read by
//! the passes that need the sky. The transmittance table holds how much light
//! survives a straight path out of the air from any height and angle; the
//! multiple-scattering table holds the light scattered more than once, so one
//! scattering event per ray accounts for all orders; the sky-view table holds
//! the sky's radiance around the camera, read by the sky draw; the aerial
//! volume holds the light scattered into, and the light lost from, every view
//! ray out to some distance, read when surfaces are hazed. A final step
//! projects the sky onto spherical harmonics and writes the irradiance cube
//! the surfaces take their ambient light from.
//!
//! Every length here is in kilometers, as in the literature: scattering
//! coefficients are per kilometer, and the planet and camera are placed in
//! kilometers about the planet's center.
//!
//! The irradiance cube carries the sky's diffuse light; its reflections come
//! from a small cube the sky is drawn into and prefiltered like a reflection
//! probe, redrawn only as the sky moves (`sky_cube`). A small planet can have
//! its sky drawn as if over a bigger one near the ground (`apparent`).
//!
//! The shader side is `shaders/atmosphere_common.hlsl` (shared math) and

//! `shaders/atmosphere.hlsl` (the table kernels and the haze pass). The
//! table parameterizations, the transmittance integral and the spherical
//! harmonics are mirrored here line for line, so they are tested on the CPU,
//! and the sun's color is computed from the same transmittance the GPU table
//! holds.

mod air;
mod air_tables;
mod apparent;
mod daylight;
mod frame;
mod look;
mod lut;
mod optics;
mod params;
mod readiness;
mod settings;
mod sh;
mod sky_cube;
mod surface;

use crate::components::Cloud;
use crate::ecs::Ref;
use alloc::vec::Vec;

pub use air::AirProfile;
pub use air_tables::AirTables;
pub use apparent::{ApparentGround, table_view_angle, zenith_horizon};
pub(in crate::render) use daylight::knot_coord;
pub use daylight::{DAYLIGHT_KNOTS, DaylightCurves};
pub use frame::{AtmosphereFrame, sun_light};
pub use lut::{
    AERIAL_MAX_DISTANCE_KM, AERIAL_SIZE, IRRADIANCE_FACE, MULTISCATTER_SIZE, SKY_CUBE_FACE,
    SKY_VIEW_HEIGHT, SKY_VIEW_WIDTH, TRANSMITTANCE_HEIGHT, TRANSMITTANCE_WIDTH,
    aerial_slice_distance, aerial_slice_of, aerial_span, bspline_taps, sky_angles,
    sky_view_direction, sky_view_row_taps, sky_view_uv, transmittance_r_mu, transmittance_uv,
};
pub use optics::{
    disc_set_depth, disc_visible_fraction, optical_depth, sun_visible_fraction, transmittance,
};
pub use params::{AtmosphereParams, AtmosphereView};
pub use readiness::TableReadiness;
pub use settings::AtmosphereSettings;
pub use sh::{Sh9, fibonacci_direction, sh9_basis};
pub use sky_cube::{
    SKY_CUBE_HEIGHT_FRACTION, SKY_CUBE_HEIGHT_KM, SKY_CUBE_LOW_SUN_DEG, SKY_CUBE_LOW_SUN_TURN_DEG,
    SKY_CUBE_PLAN, SKY_CUBE_TURN_DEG, SkyCubeKey, SkyCubeSchedule,
};
pub use surface::{
    SURFACE_AZIMUTHS, SURFACE_BANDS, SURFACE_GRASS_LAYERS, SURFACE_SHALLOWEST_DEG,
    SURFACE_STEEPEST_DEG, SURFACE_TABLE_LEN, SeaLook, SurfaceBelow, SurfacePalette, SurfaceView,
    band_depression_deg,
};

/// The air above the ground: a physically based sky that scatters sunlight into
/// blue overhead, white haze at the horizon and red at sunset, and that looks
/// right from the ground to high above it.
///
/// The air is a shell `height_km` thick around the world's [`Planet`](#planet),
/// or without one, around a sphere of `planet_radius_km` whose top is at height
/// 0. Rayleigh, Mie and ozone coefficients are per kilometer at the ground. The
/// defaults are Earth's.
///
/// The sun is the first [`DirectionalLight`](#directionallight), and the light
/// that reaches the scene is dimmed and reddened by the air it crossed. A
/// [`SkyRotation`](#skyrotation) drives the day cycle.
///
/// The sky is drawn behind everything and lights the scene in place of an
/// [`EnvironmentMap`](#environmentmap). Distant surfaces fade into it, behind
/// any [`VolumetricFog`](#volumetricfog). Its `clouds` are drawn in the air.
///
/// `sky_color`, `sunset_color` and `haze_color` give the sky a look of its
/// own in plain colors, such as a violet sky over a warm low sun. Everything
/// the sky lights follows them: the sunlight, the shade, reflections, the
/// haze over distant surfaces and the clouds.
///
/// ```json
/// ["Atmosphere",{"sky_color":[0.17,0.09,0.6],"sunset_color":[1.0,0.6,0.2]}]
/// ```
///
/// One per world.
///
/// ```rust
/// # use concinnity_engine::components::Atmosphere;
/// Atmosphere {
///     mie_scattering: [0.008, 0.008, 0.008],
///     ground_albedo: [0.2, 0.25, 0.15],
///     ..Default::default()
/// };
/// ```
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
pub struct Atmosphere {
    /// Thickness of the air above the lowest ground, in kilometers. At
    /// least 1.
    #[asset(default = 100.0)]
    pub height_km: f32,
    /// Radius of the ground the air wraps, in kilometers, when the world has
    /// no `Planet`; a planet's own radius is used when it has one. At least 1.
    #[asset(default = 6360.0)]
    pub planet_radius_km: f32,
    /// Linear-space color of the clear sky overhead by day, in place of
    /// `rayleigh_scattering`. A darker color is a darker sky. Earth's is
    /// `[0.175, 0.41, 1.0]`. `null` (the default) keeps `rayleigh_scattering`.
    pub sky_color: Option<[f32; 3]>,
    /// Linear-space color of the low sun's light, and so of the glow along
    /// the horizon at sunset and of what the sun lights then. Only its hue
    /// counts, not its brightness. A strongly colored one also deepens the
    /// midday sky and tints its horizon and the sunlight at noon. Earth's is
    /// `[1.0, 0.63, 0.19]`. `null` (the default) is Earth's under a
    /// `sky_color`, and otherwise whatever `rayleigh_scattering` leaves.
    pub sunset_color: Option<[f32; 3]>,
    /// Linear-space color of the haze: the pale band along the horizon and
    /// the glow around the sun, in place of `mie_scattering`. White is
    /// Earth's, and a brighter color is a thicker haze. `null` (the default)
    /// keeps `mie_scattering`.
    pub haze_color: Option<[f32; 3]>,
    /// Rayleigh (air molecule) scattering per kilometer at the ground, for
    /// red, green and blue.
    #[asset(default = look::EARTH_RAYLEIGH)]
    pub rayleigh_scattering: [f32; 3],
    /// Height over which the air thins by a factor of e, in kilometers.
    #[asset(default = 8.0)]
    pub rayleigh_scale_height_km: f32,
    /// Mie (haze) scattering per kilometer at the ground.
    #[asset(default = [look::EARTH_MIE; 3])]
    pub mie_scattering: [f32; 3],
    /// Mie (haze) absorption per kilometer at the ground: haze that darkens
    /// rather than brightens.
    #[asset(default = [0.000_444, 0.000_444, 0.000_444])]
    pub mie_absorption: [f32; 3],
    /// Height over which the haze thins by a factor of e, in kilometers.
    #[asset(default = 1.2)]
    pub mie_scale_height_km: f32,
    /// How strongly haze scatters forward, in `[-0.99, 0.99]`: higher draws a
    /// tighter, brighter glow around the sun.
    #[asset(default = 0.8)]
    pub mie_anisotropy: f32,
    /// Ozone absorption per kilometer at the center of the ozone layer.
    #[asset(default = [0.00065, 0.001_881, 0.000_085])]
    pub ozone_absorption: [f32; 3],
    /// Height of the ozone layer's densest point, in kilometers.
    #[asset(default = 25.0)]
    pub ozone_center_km: f32,
    /// Full width of the ozone layer, in kilometers: its density falls off
    /// linearly to nothing half this far above and below its center.
    #[asset(default = 30.0)]
    pub ozone_width_km: f32,
    /// Linear-space color of the ground as seen from far above: the light it
    /// bounces back into the air. Around a [Planet](#planet), what the sky
    /// reflects and lights surfaces with below the horizon is the planet's
    /// own ground and sea near the camera instead.
    #[asset(default = [0.3, 0.3, 0.3])]
    pub ground_albedo: [f32; 3],
    /// Angular diameter of the sun's disc, in degrees. Clamped to
    /// `[0.05, 10]`.
    #[asset(default = 0.53)]
    pub sun_angular_diameter_deg: f32,
    /// Brightness of the sun's disc, as a multiple of the sunlight it casts.
    /// 0 hides the disc.
    #[asset(default = 1000.0)]
    pub sun_disc_intensity: f32,
    /// Radius, in kilometers, of the planet the sky is drawn over while the
    /// camera is near the ground, in place of the true one. A small planet's
    /// own sky is a flat deep blue with a pale sun at sunset, since a ray
    /// along its horizon crosses little air; drawn over an Earth-sized radius
    /// it gets a pale horizon and red sunsets. The haze over the ground keeps
    /// its true distances, and the horizon still meets the ground where it
    /// really is. At least 1. `null` (the default) draws the sky over the
    /// true radius.
    pub apparent_radius_km: Option<f32>,
    /// Heights above the ground, in kilometers, between which the sky fades
    /// from `apparent_radius_km` to the true radius as the camera climbs, so
    /// the planet's limb seen from high up is its own. The air's heights
    /// describe it over the apparent ground and shrink in proportion with the
    /// radius, its coefficients growing to keep its optical depth.
    #[asset(default = [1.0, 20.0])]
    pub apparent_radius_fade_km: [f32; 2],
    /// The [`Cloud`](#cloud) layers in the air, at most two, no two sharing
    /// heights. Each is drawn at its own heights, whatever their order here.
    pub clouds: Vec<Ref<Cloud>>,
}
