//! The resolved graphics settings: `GraphicsConfig`'s sections with every field
//! set, which the settings menu shows and the renderer is built from.

use crate::components::{
    AaMode, AmbientOcclusion, AntiAliasing, Background, Bloom, ColorGrade, Culling, Display,
    Exposure, FramePacing, GraphicsConfig, IndirectLighting, IndirectTechnique, PlanetDetail,
    Reflections, Relevance, Shadows, TextureFiltering, Vignette, hdr_sample_count,
};
use crate::gfx::auto_exposure::AutoExposureSettings;
use crate::gfx::render_types::PostProcessTunables;
use crate::render::backend::init::{ShadowCadence, ShadowMapSizes, ShadowParams};
use crate::render::output::dlss::DlssPreset;
use crate::render::post::rt_reflections::RtReflectionSettings;
use crate::render::post::ssao::settings::SsaoSettings;
use crate::render::post::ssgi::settings::SsgiSettings;
use crate::render::post::ssr::settings::SsrSettings;
use crate::render::shadow::far::FarShadowBudget;

use super::post_process_tunables;

/// Every graphics setting, resolved: one section per `GraphicsConfig` section
/// with each field the world, the quality ceiling, the user and the device
/// settled on, plus the two values that live outside `GraphicsConfig`.
#[derive(Clone, Debug)]
pub struct ResolvedGraphics {
    /// Frame pacing.
    pub frame_pacing: FramePacing,
    /// Cascaded shadows.
    pub shadows: Shadows,
    /// Texture filtering.
    pub texture_filtering: TextureFiltering,
    /// The color shown where nothing draws.
    pub background: Background,
    /// Screen-space ambient occlusion.
    pub ambient_occlusion: AmbientOcclusion,
    /// Screen-space and ray-traced reflections.
    pub reflections: Reflections,
    /// The ambient term and the screen-space bounce.
    pub indirect_lighting: IndirectLighting,
    /// Anti-aliasing and temporal upscaling.
    pub anti_aliasing: AntiAliasing,
    /// Fixed and automatic exposure.
    pub exposure: Exposure,
    /// Bloom.
    pub bloom: Bloom,
    /// Vignette.
    pub vignette: Vignette,
    /// The color grade.
    pub color_grade: ColorGrade,
    /// Display output.
    pub display: Display,
    /// Culling.
    pub culling: Culling,
    /// Planet terrain tile detail.
    pub planet_detail: PlanetDetail,
    /// When effects stand down for the view.
    pub relevance: Relevance,
    /// The `ColorLut` blend; 0 without one.
    pub lut_strength: f32,
    /// The DLSS render preset, chosen by the user only.
    pub dlss_preset: DlssPreset,
    /// Whether water traces its own ray-traced reflection, from the quality
    /// ceiling only ([`QualityCeiling::water_trace`]).
    ///
    /// [`QualityCeiling::water_trace`]: crate::settings::QualityCeiling::water_trace
    pub water_trace: bool,
    /// What the far shadow spends, from the quality ceiling only
    /// ([`QualityCeiling::far_shadow`]).
    ///
    /// [`QualityCeiling::far_shadow`]: crate::settings::QualityCeiling::far_shadow
    pub far_shadow: FarShadowBudget,
}

impl Default for ResolvedGraphics {
    fn default() -> Self {
        Self {
            frame_pacing: FramePacing::default(),
            shadows: Shadows::default(),
            texture_filtering: TextureFiltering::default(),
            background: Background::default(),
            ambient_occlusion: AmbientOcclusion::default(),
            reflections: Reflections::default(),
            indirect_lighting: IndirectLighting::default(),
            anti_aliasing: AntiAliasing::default(),
            exposure: Exposure::default(),
            bloom: Bloom::default(),
            vignette: Vignette::default(),
            color_grade: ColorGrade::default(),
            display: Display::default(),
            culling: Culling::default(),
            planet_detail: PlanetDetail::default(),
            relevance: Relevance::default(),
            lut_strength: 0.0,
            dlss_preset: DlssPreset::default(),
            water_trace: true,
            far_shadow: FarShadowBudget::MAX,
        }
    }
}

impl ResolvedGraphics {
    /// Replace every field `graphics` sets.
    pub fn apply(&mut self, graphics: &GraphicsConfig) {
        graphics.frame_pacing.apply_to(&mut self.frame_pacing);
        graphics.shadows.apply_to(&mut self.shadows);
        graphics
            .texture_filtering
            .apply_to(&mut self.texture_filtering);
        graphics.background.apply_to(&mut self.background);
        graphics
            .ambient_occlusion
            .apply_to(&mut self.ambient_occlusion);
        graphics.reflections.apply_to(&mut self.reflections);
        graphics
            .indirect_lighting
            .apply_to(&mut self.indirect_lighting);
        graphics.anti_aliasing.apply_to(&mut self.anti_aliasing);
        graphics.exposure.apply_to(&mut self.exposure);
        graphics.bloom.apply_to(&mut self.bloom);
        graphics.vignette.apply_to(&mut self.vignette);
        graphics.color_grade.apply_to(&mut self.color_grade);
        graphics.display.apply_to(&mut self.display);
        graphics.culling.apply_to(&mut self.culling);
        graphics.planet_detail.apply_to(&mut self.planet_detail);
        graphics.relevance.apply_to(&mut self.relevance);
    }

    /// Take the settings the quality preset governs from `other`: the five
    /// effect sections, upscaling and the render scale, the shadow maps and
    /// schedule, the texture filtering, the planet terrain detail, the
    /// relevance thresholds and the water trace.
    pub fn adopt_quality(&mut self, other: &Self) {
        self.ambient_occlusion = other.ambient_occlusion.clone();
        self.reflections = other.reflections.clone();
        self.indirect_lighting = other.indirect_lighting.clone();
        self.anti_aliasing.mode = other.anti_aliasing.mode;
        self.anti_aliasing.upscaling = other.anti_aliasing.upscaling;
        self.anti_aliasing.upscale_quality = other.anti_aliasing.upscale_quality;
        self.exposure = other.exposure.clone();
        self.shadows = other.shadows.clone();
        self.texture_filtering = other.texture_filtering.clone();
        self.planet_detail = other.planet_detail.clone();
        self.relevance = other.relevance.clone();
        self.water_trace = other.water_trace;
        self.far_shadow = other.far_shadow;
    }

    /// Frames in flight, at least one.
    pub fn frames_in_flight(&self) -> usize {
        (self.frame_pacing.frames_in_flight as usize).max(1)
    }

    /// The sun-shadow schedule, read each frame.
    pub fn shadow_cadence(&self) -> ShadowCadence {
        ShadowCadence {
            update: self.shadows.update,
            distance: self.shadows.distance,
            cascades: self.shadows.cascades,
            far_distance: self.shadows.far_distance,
            far_refresh_frames: self.far_shadow.refresh_frames,
        }
    }

    /// The sun's shadow maps to build: the cascades at the authored
    /// resolution, and the far shadow's beside them at the ceiling's, so
    /// `far_distance` turns the far shadow on and off without a new map.
    pub fn shadow_map_sizes(&self) -> ShadowMapSizes {
        let cascades = self.shadows.map_size;
        ShadowMapSizes {
            cascades,
            far: if cascades > 0 {
                self.far_shadow.map_size
            } else {
                0
            },
        }
    }

    /// The shadow map resolutions and schedule.
    pub fn shadow_params(&self) -> ShadowParams {
        let maps = self.shadow_map_sizes();
        ShadowParams {
            map_size: maps.cascades,
            far_map_size: maps.far,
            cadence: self.shadow_cadence(),
        }
    }

    /// The ambient (IBL) scale, which rides the light uniforms.
    pub fn ambient_intensity(&self) -> f32 {
        self.indirect_lighting.resolved_ambient()
    }

    /// The live composite tunables; `fxaa` follows the AA mode.
    pub fn post_process(&self) -> PostProcessTunables {
        post_process_tunables(
            &self.bloom,
            &self.exposure,
            &self.vignette,
            &self.color_grade,
            self.lut_strength,
            self.anti_aliasing.mode,
        )
    }

    /// Whether the temporal anti-aliasing pass runs.
    pub fn taa(&self) -> bool {
        self.anti_aliasing.mode.taa_enabled()
    }

    /// The requested HDR sample count: one under any temporal mode, else the
    /// multisampled count.
    pub fn hdr_samples(&self) -> u32 {
        hdr_sample_count(self.anti_aliasing.mode, self.anti_aliasing.upscaling)
    }

    /// The per-axis render-to-output ratio of the temporal upscaler a backend
    /// builds, or `None` while upscaling is off. A backend without one falls
    /// back to native rendering, and to the engine's TAA resolve under TAA.
    pub fn upscaler_scale(&self) -> Option<f32> {
        self.anti_aliasing
            .upscaling
            .then(|| self.anti_aliasing.upscale_quality.scale())
    }

    /// Screen-space ambient occlusion, or `None` when off or inert.
    pub fn ssao(&self) -> Option<SsaoSettings> {
        SsaoSettings::from_config(&self.ambient_occlusion)
    }

    /// Screen-space reflections, or `None` when off.
    pub fn ssr(&self) -> Option<SsrSettings> {
        SsrSettings::from_config(&self.reflections)
    }

    /// Ray-traced reflections, or `None` when off.
    pub fn rt_reflections(&self) -> Option<RtReflectionSettings> {
        RtReflectionSettings::from_config(&self.reflections).map(|rt| RtReflectionSettings {
            water_trace: self.water_trace,
            ..rt
        })
    }

    /// Screen-space global illumination, or `None` when off or inert.
    pub fn ssgi(&self) -> Option<SsgiSettings> {
        SsgiSettings::from_config(&self.indirect_lighting)
    }

    /// Per-axis divisor for the roughness-aware reflection blur target.
    pub fn reflection_blur_scale(&self) -> u32 {
        self.reflections.blur_divisor()
    }

    /// Auto-exposure, metered for the display output, or `None` when off.
    pub fn auto_exposure(&self) -> Option<AutoExposureSettings> {
        self.exposure.auto_settings(self.display.hdr)
    }

    /// The exposure offset auto-exposure adds to the adapted EV.
    pub fn auto_exposure_bias_ev(&self) -> f32 {
        self.exposure.ev
    }

    /// Turn off every feature that only decorates a 3D scene, for a world that
    /// draws none. TAA gives way to FXAA, so the composite still filters
    /// edges; the HDR sample count is the caller's to keep from before the trim.
    pub fn trim_scene_features(&mut self) {
        self.shadows.map_size = 0;
        self.ambient_occlusion.enabled = false;
        self.reflections.screen_space = false;
        self.reflections.ray_traced = false;
        self.indirect_lighting.technique = IndirectTechnique::Ibl;
        self.exposure.auto = false;
        self.culling.two_pass_occlusion = false;
        self.anti_aliasing.upscaling = false;
        if self.anti_aliasing.mode == AaMode::Taa {
            self.anti_aliasing.mode = AaMode::Fxaa;
        }
    }
}
