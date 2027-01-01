//! The master graphics-quality preset and the performance ceiling it resolves
//! to over a world's authored look.
//!
//! A preset produces a [`QualityCeiling`] that clamps the performance-relevant
//! settings DOWN where the chosen tier (or the detected GPU, under `Auto`)
//! cannot honor them. A ceiling never turns a feature on, it only reduces, so a
//! world authored conservatively is never upgraded, and an explicit per-row
//! user override always wins over it. The component defaults author the
//! top-tier look, except SSGI, which a world opts into, so under `Auto` the
//! ceiling is what picks a world's quality: every tier below Ultra is reached
//! by clamping, not by opting in.
//!
//! The preset is the only setting that moves others. A per-row change opts the
//! preset out to `Custom`, which keeps the ceiling of the preset it left
//! ([`ceiling_preset`]), so every row the user did not touch keeps its value.

use crate::render::environment::clouds::CloudMarch;
use crate::render::environment::grass::GrassThinning;
use crate::render::world_load::world_fx::EffectQuality;
use alloc::format;
use alloc::string::{String, ToString};

use crate::components::{AaMode, PassResolution, Relevance, ShadowUpdate, UpscaleQuality};
use crate::environment::water::ocean::OceanQuality;
use crate::render::backend::{GpuProfile, GpuTier};
use crate::render::planar_reflection;
use crate::render::shadow::far::FarShadowBudget;
use crate::settings::levels::{AA_MODE, RENDER_SCALE};

/// The graphics-quality preset `graphics_quality` picks: `Auto`, a named tier
/// (Low, Medium, High, Ultra), or `Custom`.
///
/// A tier is a ceiling over the world's authored look: it lowers the settings
/// below where a world asks for more than the tier allows, and never turns a
/// feature on. Changing any setting the preset governs switches the preset to
/// `Custom`, which keeps the ceiling of the preset it left, so only that
/// setting changes. Picking `Custom` itself keeps every current value.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize, crate::ecs::Documented,
)]
pub enum QualityPreset {
    /// Picks the tier from the GPU, each launch.
    Auto,
    /// Fixed low-tier ceiling.
    Low,
    /// Fixed mid-tier ceiling.
    Medium,
    /// Fixed high-tier ceiling.
    High,
    /// Fixed top-tier ceiling.
    Ultra,
    /// The ceiling of the preset it was entered from (none without one), with
    /// the per-row overrides over it.
    Custom,
}

impl QualityPreset {
    /// The presets in menu-cycle order, matching
    /// [`levels::GRAPHICS_QUALITY`](crate::settings::levels::GRAPHICS_QUALITY).
    pub const ALL: [Self; 6] = [
        Self::Auto,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::Ultra,
        Self::Custom,
    ];

    /// The display name, without an `Auto` tier suffix (see [`preset_label`]).
    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
            Self::Ultra => "Ultra",
            Self::Custom => "Custom",
        }
    }
}

/// A ceiling on the performance-relevant settings: which features are permitted
/// (`false` forces one off), and the least aggressive value each knob may take.
/// Each cap's no-ceiling value is the engine maximum, so an authored value
/// always stands under [`QualityCeiling::NONE`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "one ceiling per independent quality feature"
)]
pub struct QualityCeiling {
    /// The most expensive anti-aliasing mode permitted, by rank (Off < FXAA <
    /// MSAA < TAA). A lower tier can force TAA or MSAA to FXAA but never
    /// enables a mode the world did not author.
    pub aa_mode: AaMode,
    /// Whether screen-space ambient occlusion is permitted.
    pub ssao: bool,
    /// Whether screen-space reflections are permitted.
    pub ssr: bool,
    /// Whether ray-traced reflections are permitted.
    pub ray_traced_reflections: bool,
    /// Whether ray-traced reflections may cast sun-shadow rays from their hits.
    pub rt_reflection_shadows: bool,
    /// Whether the screen-space indirect bounce is permitted.
    pub ssgi: bool,
    /// Whether auto-exposure is permitted.
    pub auto_exposure: bool,
    /// The least aggressive upscaling permitted: the effective render scale is
    /// the more aggressive of the world's choice and this. `Native` forces
    /// nothing.
    pub min_upscale: UpscaleQuality,
    /// The finest SSGI trace resolution permitted.
    pub ssgi_resolution: PassResolution,
    /// The most SSGI rays per pixel per frame permitted.
    pub ssgi_rays: u32,
    /// The finest roughness-aware reflection blur permitted.
    pub reflection_blur_resolution: PassResolution,
    /// The finest ray-traced reflection trace permitted.
    pub rt_reflection_resolution: PassResolution,
    /// The largest shadow map permitted, in texels.
    pub shadow_map_size: u32,
    /// Whether the `EveryFrame` shadow cadence is permitted; when not, it is
    /// clamped to `Hybrid`.
    pub allow_every_frame_shadows: bool,
    /// The highest scene-sampler anisotropy permitted.
    pub anisotropy: u32,
    /// The share of the authored shadow reach the cascades cover, in percent: a
    /// lower tier hands off to whatever lies past the cascades sooner.
    pub shadow_reach_percent: u32,
    /// The most shadow cascades permitted.
    pub shadow_cascades: u32,
    /// What the far shadow spends: its map's size and how often it may
    /// redraw. No world authors this: every tier runs the far shadow a world
    /// asks for, coarser and less often on the lower ones.
    pub far_shadow: FarShadowBudget,
    /// The planar reflection planes rendered each frame. No world authors this:
    /// the budget is the cap itself, and reflectors past it fall back to the
    /// box-projected probe cube.
    pub planar_reflection_planes: u32,
    /// The resolution each planar mirror renders at, relative to the render
    /// resolution. No world authors this either.
    pub planar_reflection_resolution: PassResolution,
    /// How finely large water's simulated ocean runs. No world authors this:
    /// a lower tier runs fewer or coarser cascades, leaving more of the sea to
    /// the ripples.
    pub ocean: OceanQuality,
    /// The smallest a planet's finest terrain cells may be, in meters: the
    /// effective size is the coarser of the world's and this.
    pub min_planet_cell_size: u32,
    /// How finely clouds are marched. No world authors this: a lower tier
    /// takes fewer, longer steps and leaves the clouds' edges smoother.
    pub clouds: CloudMarch,
    /// How densely far grass may cover the screen. No world authors this: a
    /// lower tier caps the blades each pixel shows, so far grass seen at a
    /// glancing angle thins out.
    pub grass: GrassThinning,
    /// The authored relevance thresholds' scale, in percent: a lower tier
    /// asks an effect to span more pixels before it runs, so it stands down
    /// sooner.
    pub relevance_pixels_percent: u32,
}

// The engine maxima each cap takes where a tier imposes none.
const SSGI_RAYS_MAX: u32 = crate::render::post::ssgi::settings::MAX_RAYS;
const ANISO_MAX: u32 = 16;
#[expect(
    clippy::cast_possible_truncation,
    reason = "a single-digit cascade count"
)]
const SHADOW_CASCADES_MAX: u32 = crate::gfx::render_types::NUM_SHADOW_CASCADES as u32;
#[expect(
    clippy::cast_possible_truncation,
    reason = "a single-digit plane count"
)]
const PLANAR_PLANES_MAX: u32 = planar_reflection::MAX_PLANAR_PLANES as u32;

impl QualityCeiling {
    /// What the ceiling caps the world's effects at.
    pub fn effects(&self) -> EffectQuality {
        EffectQuality {
            ocean: self.ocean,
            clouds: self.clouds,
            grass: self.grass,
        }
    }

    /// No ceiling: everything permitted, no forced upscaling. What `Custom`
    /// resolves to when it was entered from no other preset.
    pub const NONE: Self = Self {
        aa_mode: AaMode::Taa,
        ssao: true,
        ssr: true,
        ray_traced_reflections: true,
        rt_reflection_shadows: true,
        ssgi: true,
        auto_exposure: true,
        min_upscale: UpscaleQuality::Native,
        ssgi_resolution: PassResolution::Full,
        ssgi_rays: SSGI_RAYS_MAX,
        reflection_blur_resolution: PassResolution::Full,
        rt_reflection_resolution: PassResolution::Full,
        shadow_map_size: u32::MAX,
        allow_every_frame_shadows: true,
        anisotropy: ANISO_MAX,
        shadow_reach_percent: 100,
        shadow_cascades: SHADOW_CASCADES_MAX,
        far_shadow: FarShadowBudget::MAX,
        planar_reflection_planes: PLANAR_PLANES_MAX,
        planar_reflection_resolution: PassResolution::Full,
        ocean: OceanQuality::FULL,
        min_planet_cell_size: 0,
        clouds: CloudMarch::FULL,
        grass: GrassThinning::Full,
        relevance_pixels_percent: 100,
    };

    /// The integrated / weakest tier.
    pub const LOW: Self = Self {
        aa_mode: AaMode::Fxaa,
        ssao: false,
        ssr: false,
        ray_traced_reflections: false,
        rt_reflection_shadows: false,
        ssgi: false,
        auto_exposure: true,
        min_upscale: UpscaleQuality::Performance,
        ssgi_resolution: PassResolution::Quarter,
        ssgi_rays: 1,
        reflection_blur_resolution: PassResolution::Quarter,
        rt_reflection_resolution: PassResolution::Quarter,
        shadow_map_size: 1024,
        allow_every_frame_shadows: false,
        anisotropy: 4,
        shadow_reach_percent: 50,
        shadow_cascades: 2,
        far_shadow: FarShadowBudget {
            map_size: 1024,
            refresh_frames: 8,
        },
        // The two most impactful mirror planes (a floor plus one wall).
        planar_reflection_planes: 2,
        planar_reflection_resolution: PassResolution::Half,
        ocean: OceanQuality {
            size: 128,
            cascades: 2,
            wake: false,
        },
        min_planet_cell_size: 4,
        clouds: CloudMarch {
            steps: 48,
            light_steps: 3,
            max_distance_km: 60,
            detail: false,
        },
        grass: GrassThinning::PerPixel(10),
        relevance_pixels_percent: 200,
    };

    /// The entry discrete tier.
    pub const MEDIUM: Self = Self {
        aa_mode: AaMode::Taa,
        ssao: true,
        ssr: false,
        ray_traced_reflections: false,
        rt_reflection_shadows: false,
        ssgi: false,
        auto_exposure: true,
        min_upscale: UpscaleQuality::Balanced,
        ssgi_resolution: PassResolution::Quarter,
        ssgi_rays: 1,
        reflection_blur_resolution: PassResolution::Half,
        rt_reflection_resolution: PassResolution::Half,
        shadow_map_size: 2048,
        allow_every_frame_shadows: false,
        anisotropy: 8,
        shadow_reach_percent: 75,
        shadow_cascades: 3,
        far_shadow: FarShadowBudget {
            map_size: 2048,
            refresh_frames: 4,
        },
        planar_reflection_planes: 3,
        planar_reflection_resolution: PassResolution::Half,
        ocean: OceanQuality {
            size: 128,
            cascades: 3,
            ..OceanQuality::FULL
        },
        min_planet_cell_size: 2,
        clouds: CloudMarch {
            steps: 64,
            light_steps: 4,
            max_distance_km: 80,
            detail: true,
        },
        grass: GrassThinning::PerPixel(25),
        relevance_pixels_percent: 150,
    };

    /// The mainstream discrete tier.
    pub const HIGH: Self = Self {
        aa_mode: AaMode::Taa,
        ssao: true,
        ssr: true,
        ray_traced_reflections: false,
        rt_reflection_shadows: true,
        ssgi: true,
        auto_exposure: true,
        min_upscale: UpscaleQuality::Quality,
        // A coarser trace, or fewer rays, leaves bounced light crawling over a
        // still scene.
        ssgi_resolution: PassResolution::Half,
        ssgi_rays: 2,
        reflection_blur_resolution: PassResolution::Half,
        rt_reflection_resolution: PassResolution::Half,
        shadow_map_size: 4096,
        allow_every_frame_shadows: false,
        anisotropy: 16,
        shadow_reach_percent: 100,
        shadow_cascades: 4,
        far_shadow: FarShadowBudget {
            map_size: 2048,
            refresh_frames: 2,
        },
        planar_reflection_planes: PLANAR_PLANES_MAX,
        planar_reflection_resolution: PassResolution::Full,
        ocean: OceanQuality::FULL,
        min_planet_cell_size: 1,
        clouds: CloudMarch {
            steps: 80,
            light_steps: 5,
            ..CloudMarch::FULL
        },
        grass: GrassThinning::Full,
        relevance_pixels_percent: 100,
    };

    /// The enthusiast tier: everything but a second SSGI ray past two.
    pub const ULTRA: Self = Self {
        aa_mode: AaMode::Taa,
        ssao: true,
        ssr: true,
        ray_traced_reflections: true,
        rt_reflection_shadows: true,
        ssgi: true,
        auto_exposure: true,
        min_upscale: UpscaleQuality::Native,
        ssgi_resolution: PassResolution::Full,
        ssgi_rays: 2,
        reflection_blur_resolution: PassResolution::Full,
        rt_reflection_resolution: PassResolution::Full,
        shadow_map_size: u32::MAX,
        allow_every_frame_shadows: true,
        anisotropy: ANISO_MAX,
        shadow_reach_percent: 100,
        shadow_cascades: SHADOW_CASCADES_MAX,
        far_shadow: FarShadowBudget {
            map_size: 2048,
            refresh_frames: 2,
        },
        planar_reflection_planes: PLANAR_PLANES_MAX,
        planar_reflection_resolution: PassResolution::Full,
        ocean: OceanQuality::FULL,
        min_planet_cell_size: 1,
        clouds: CloudMarch::FULL,
        grass: GrassThinning::Full,
        relevance_pixels_percent: 100,
    };

    /// Whether water traces its own per-pixel reflection in the transparent
    /// pass, which only a tier tracing reflections at full resolution affords.
    /// Below it water takes the probe, sky or planar reflection.
    pub fn water_trace(&self) -> bool {
        self.rt_reflection_resolution == PassResolution::Full
    }
}

/// The authored anti-aliasing mode under a cap: the lower of the two by rank
/// (Off < FXAA < MSAA < TAA). Never raises the authored mode.
pub fn clamp_aa_mode(authored: AaMode, cap: AaMode) -> AaMode {
    if AA_MODE.index_of(authored) <= AA_MODE.index_of(cap) {
        authored
    } else {
        cap
    }
}

/// The authored cascade reach scaled by the ceiling's share of it, rounded to
/// the nearest world unit.
pub fn scale_shadow_reach(authored: u32, ceiling: &QualityCeiling) -> u32 {
    let scaled = (u64::from(authored) * u64::from(ceiling.shadow_reach_percent) + 50) / 100;
    u32::try_from(scaled).unwrap_or(u32::MAX)
}

/// The authored relevance thresholds scaled by the ceiling's share, in place.
/// The disocclusion mark's motion threshold stays as authored: it follows
/// what the upscaler would miss, not what the tier can afford.
pub fn scale_relevance(relevance: &mut Relevance, ceiling: &QualityCeiling) {
    let scale = ceiling.relevance_pixels_percent as f32 / 100.0;
    relevance.min_reach_pixels *= scale;
    relevance.min_wave_pixels *= scale;
    relevance.min_subject_pixels *= scale;
}

/// The authored shadow cadence under the ceiling: `Hybrid` where the tier
/// forbids `EveryFrame`, otherwise the authored cadence. Never raises.
pub fn clamp_shadow_update(authored: ShadowUpdate, ceiling: &QualityCeiling) -> ShadowUpdate {
    if ceiling.allow_every_frame_shadows {
        authored
    } else {
        ShadowUpdate::Hybrid
    }
}

/// The more aggressive (lower internal resolution) of two upscale qualities.
pub fn more_aggressive_upscale(a: UpscaleQuality, b: UpscaleQuality) -> UpscaleQuality {
    if RENDER_SCALE.index_of(a) >= RENDER_SCALE.index_of(b) {
        a
    } else {
        b
    }
}

/// The active ceiling for a preset on this GPU. `Auto` maps the GPU tier to a
/// named tier; `Custom` imposes none; a named tier is fixed. Pass the
/// [`ceiling_preset`], so a `Custom` keeps the ceiling it was entered from.
pub fn resolve_ceiling(preset: QualityPreset, profile: &GpuProfile) -> QualityCeiling {
    match preset {
        QualityPreset::Custom => QualityCeiling::NONE,
        QualityPreset::Low => QualityCeiling::LOW,
        QualityPreset::Medium => QualityCeiling::MEDIUM,
        QualityPreset::High => QualityCeiling::HIGH,
        QualityPreset::Ultra => QualityCeiling::ULTRA,
        QualityPreset::Auto => auto_tier(profile).1,
    }
}

/// The preset whose ceiling `preset` runs under: `Custom` keeps the ceiling of
/// the preset it was entered from, `customized_from`, and every other preset
/// its own.
pub fn ceiling_preset(
    preset: QualityPreset,
    customized_from: Option<QualityPreset>,
) -> QualityPreset {
    match (preset, customized_from) {
        (QualityPreset::Custom, Some(from)) => from,
        _ => preset,
    }
}

/// The output size, in pixels, above which a tier below the top upscales:
/// 2560x1440.
pub const AUTO_UPSCALE_PIXELS: u64 = 2560 * 1440;

/// Whether the preset turns temporal upscaling on where neither the world nor
/// the user chose: every tier below Ultra, named or reached through `Auto`, on
/// an output of more than [`AUTO_UPSCALE_PIXELS`]. The render scale is the
/// tier's `min_upscale`. Ultra renders natively, and a `Custom` with no ceiling
/// keeps the world's choice. Pass the [`ceiling_preset`].
pub fn auto_upscaling(preset: QualityPreset, profile: &GpuProfile, output: [u32; 2]) -> bool {
    preset != QualityPreset::Custom
        && resolve_ceiling(preset, profile) != QualityCeiling::ULTRA
        && u64::from(output[0]) * u64::from(output[1]) > AUTO_UPSCALE_PIXELS
}

/// The named tier `Auto` resolves to on this GPU, as (label, ceiling). One
/// table, so the menu label can never disagree with the ceiling applied.
fn auto_tier(profile: &GpuProfile) -> (&'static str, QualityCeiling) {
    match profile.tier {
        // A discrete GPU whose driver would not report its VRAM: the mid tier
        // keeps the cheap wins and drops what an unknown GPU might not carry,
        // rather than handing it the whole top-tier look the defaults author.
        GpuTier::Integrated => ("Low", QualityCeiling::LOW),
        GpuTier::Unknown | GpuTier::EntryDiscrete => ("Medium", QualityCeiling::MEDIUM),
        GpuTier::MidDiscrete => ("High", QualityCeiling::HIGH),
        GpuTier::HighDiscrete => ("Ultra", QualityCeiling::ULTRA),
    }
}

/// The master row's text for a preset: a named tier shows its name, while
/// `Auto` names the tier it resolved to on this GPU (e.g. "Auto (High)").
pub fn preset_label(preset: QualityPreset, profile: &GpuProfile) -> String {
    match preset {
        QualityPreset::Auto => format!("Auto ({})", auto_tier(profile).0),
        other => other.name().to_string(),
    }
}

#[cfg(test)]
mod tests;
