//! Every program here compiles on all three backends from the same file, entry
//! and gates. Where a backend binds a declaration at a different slot, the
//! source branches on the backend define the assembler adds, so the row stays
//! one row.
//!
//! A static's name is its label's stem, uppercased.

use super::ShaderProgram;

/// `vertex_main_bindless` from `main_bindless.hlsl`.
pub static MAIN_BINDLESS_VERT: ShaderProgram = ShaderProgram {
    file: "main_bindless.hlsl",
    entry: "vertex_main_bindless",
    label: "main_bindless_vert.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};
/// `fragment_main_bindless` from `main_bindless.hlsl`.
pub static MAIN_BINDLESS_FRAG: ShaderProgram = ShaderProgram {
    file: "main_bindless.hlsl",
    entry: "fragment_main_bindless",
    label: "main_bindless_frag.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};
/// `fragment_main_bindless` from `main_bindless.hlsl` under `SURFACE_CANOPY`:
/// the main fragment that shades a far band as grass canopy.
pub static MAIN_BINDLESS_CANOPY_FRAG: ShaderProgram = ShaderProgram {
    file: "main_bindless.hlsl",
    entry: "fragment_main_bindless",
    label: "main_bindless_canopy_frag.hlsl",
    gates: &[super::surface::CANOPY_GATE],
    msaa: false,
    screen_derivatives: true,
};

/// [`MAIN_BINDLESS_CANOPY_FRAG`] under `SURFACE_DAYLIGHT`: lit from a planet's
/// own sky.
pub static MAIN_BINDLESS_CANOPY_DAYLIGHT_FRAG: ShaderProgram = ShaderProgram {
    file: "main_bindless.hlsl",
    entry: "fragment_main_bindless",
    label: "main_bindless_canopy_daylight_frag.hlsl",
    gates: &[super::surface::CANOPY_GATE, super::surface::DAYLIGHT_GATE],
    msaa: false,
    screen_derivatives: true,
};

/// `fragment_main_bindless` from `main_bindless.hlsl` under
/// `SURFACE_GRASS_GROUND`: the main fragment that shades the ground under
/// grass without the canopy.
pub static MAIN_BINDLESS_GROUND_FRAG: ShaderProgram = ShaderProgram {
    file: "main_bindless.hlsl",
    entry: "fragment_main_bindless",
    label: "main_bindless_ground_frag.hlsl",
    gates: &[super::surface::GROUND_GATE],
    msaa: false,
    screen_derivatives: true,
};

/// [`MAIN_BINDLESS_GROUND_FRAG`] under `SURFACE_DAYLIGHT`: lit from a planet's
/// own sky.
pub static MAIN_BINDLESS_GROUND_DAYLIGHT_FRAG: ShaderProgram = ShaderProgram {
    file: "main_bindless.hlsl",
    entry: "fragment_main_bindless",
    label: "main_bindless_ground_daylight_frag.hlsl",
    gates: &[super::surface::GROUND_GATE, super::surface::DAYLIGHT_GATE],
    msaa: false,
    screen_derivatives: true,
};

/// The engine's main fragment that shades `variant`.
pub fn main_bindless_frag(variant: super::surface::SurfaceVariant) -> &'static ShaderProgram {
    use super::surface::SurfaceVariant;
    match variant {
        SurfaceVariant::Plain => &MAIN_BINDLESS_FRAG,
        SurfaceVariant::Ground => &MAIN_BINDLESS_GROUND_FRAG,
        SurfaceVariant::GroundDaylight => &MAIN_BINDLESS_GROUND_DAYLIGHT_FRAG,
        SurfaceVariant::Canopy => &MAIN_BINDLESS_CANOPY_FRAG,
        SurfaceVariant::CanopyDaylight => &MAIN_BINDLESS_CANOPY_DAYLIGHT_FRAG,
    }
}

// The draw cull's decision. Metal runs it as the first half of the cull and
// turns the `cull_status` it writes into the indirect command buffer with the
// hand-written `cull_encode.metal`.
/// `cull_kernel` from `cull.hlsl`: early draw cull.
pub static CULL_EARLY: ShaderProgram = ShaderProgram {
    file: "cull.hlsl",
    entry: "cull_kernel",
    label: "cull_early.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};
/// `cull_kernel` from `cull.hlsl` under `CULL_LATE`: the two-pass occlusion
/// re-test against the rebuilt Hi-Z pyramid.
pub static CULL_LATE: ShaderProgram = ShaderProgram {
    file: "cull.hlsl",
    entry: "cull_kernel",
    label: "cull_late.hlsl",
    gates: &["CULL_LATE"],
    msaa: false,
    screen_derivatives: true,
};
/// `cull_kernel` from `cull.hlsl` under `SHADOW_CULL`: light-frustum only, with
/// no Hi-Z test, distance cull or status write, so it binds neither the Hi-Z
/// pyramid nor the status buffer.
pub static CULL_SHADOW: ShaderProgram = ShaderProgram {
    file: "cull.hlsl",
    entry: "cull_kernel",
    label: "cull_shadow.hlsl",
    gates: &["SHADOW_CULL"],
    msaa: false,
    screen_derivatives: true,
};
/// `cull_scan` from `cull_compact.hlsl`: each stream's place per cull group,
/// and its list's length.
pub static CULL_SCAN: ShaderProgram = ShaderProgram {
    file: "cull_compact.hlsl",
    entry: "cull_scan",
    label: "cull_scan.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};
/// `model_history_kernel` from `model_history.hlsl`: this frame's model
/// snapshot for the next frame's motion vectors.
pub static MODEL_HISTORY: ShaderProgram = ShaderProgram {
    file: "model_history.hlsl",
    entry: "model_history_kernel",
    label: "model_history.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};
/// `light_cull_kernel` from `light_cull.hlsl`.
pub static LIGHT_CULL: ShaderProgram = ShaderProgram {
    file: "light_cull.hlsl",
    entry: "light_cull_kernel",
    label: "light_cull.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};
/// `rt_skin` from `rt_skin.hlsl`.
pub static RT_SKIN: ShaderProgram = ShaderProgram {
    file: "rt_skin.hlsl",
    entry: "rt_skin",
    label: "rt_skin.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};

// The runtime reflection-probe prefilter. One variant per kernel, so each
// declares exactly the textures it binds.
/// `probe_mip0` from `probe_prefilter.hlsl`.
pub static PROBE_MIP0: ShaderProgram = ShaderProgram {
    file: "probe_prefilter.hlsl",
    entry: "probe_mip0",
    label: "probe_mip0.hlsl",
    gates: &["PROBE_MIP0"],
    msaa: false,
    screen_derivatives: true,
};
/// `probe_downsample` from `probe_prefilter.hlsl`.
pub static PROBE_DOWNSAMPLE: ShaderProgram = ShaderProgram {
    file: "probe_prefilter.hlsl",
    entry: "probe_downsample",
    label: "probe_downsample.hlsl",
    gates: &["PROBE_DOWNSAMPLE"],
    msaa: false,
    screen_derivatives: true,
};
/// `probe_ggx` from `probe_prefilter.hlsl`.
pub static PROBE_GGX: ShaderProgram = ShaderProgram {
    file: "probe_prefilter.hlsl",
    entry: "probe_ggx",
    label: "probe_ggx.hlsl",
    gates: &["PROBE_GGX"],
    msaa: false,
    screen_derivatives: true,
};

/// `vertex_prepass_bindless` from `main_bindless.hlsl`: the G-buffer
/// pre-pass under the engine's own vertex hook.
pub static MAIN_PREPASS_VERT: ShaderProgram = ShaderProgram {
    file: "main_bindless.hlsl",
    entry: "vertex_prepass_bindless",
    label: "main_prepass_vert.hlsl",
    gates: &[super::surface::PREPASS_GATE],
    msaa: false,
    screen_derivatives: true,
};
/// `fragment_prepass_bindless` from `main_bindless.hlsl`.
pub static MAIN_PREPASS_FRAG: ShaderProgram = ShaderProgram {
    file: "main_bindless.hlsl",
    entry: "fragment_prepass_bindless",
    label: "main_prepass_frag.hlsl",
    gates: &[super::surface::PREPASS_GATE],
    msaa: false,
    screen_derivatives: true,
};

// The sky's share of the G-buffer pre-pass, and the shadow family. Every entry
// is its own program so it declares only the resources it binds.
/// `gbuffer_sky_vertex` from `gbuffer_sky.hlsl`.
pub static GBUFFER_SKY_VERT: ShaderProgram = ShaderProgram {
    file: "gbuffer_sky.hlsl",
    entry: "gbuffer_sky_vertex",
    label: "gbuffer_sky_vert.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};
/// `gbuffer_sky_fragment` from `gbuffer_sky.hlsl`.
pub static GBUFFER_SKY_FRAG: ShaderProgram = ShaderProgram {
    file: "gbuffer_sky.hlsl",
    entry: "gbuffer_sky_fragment",
    label: "gbuffer_sky_frag.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};
/// `shadow_vertex_bindless` from `shadow.hlsl`.
pub static SHADOW_VERT_BINDLESS: ShaderProgram = ShaderProgram {
    file: "shadow.hlsl",
    entry: "shadow_vertex_bindless",
    label: "shadow_vert_bindless.hlsl",
    gates: &["SHADOW_BINDLESS"],
    msaa: false,
    screen_derivatives: true,
};

// The environment drawn as the background, at the tail of each opaque scene
// pass.
/// `sky_vertex` from `sky.hlsl`.
pub static SKY_VERT: ShaderProgram = ShaderProgram {
    file: "sky.hlsl",
    entry: "sky_vertex",
    label: "sky_vert.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};
/// `sky_fragment` from `sky.hlsl`.
pub static SKY_FRAG: ShaderProgram = ShaderProgram {
    file: "sky.hlsl",
    entry: "sky_fragment",
    label: "sky_frag.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};
/// `sky_atmosphere_fragment` from `sky.hlsl`: the atmosphere's sky.
pub static SKY_ATMOSPHERE_FRAG: ShaderProgram = ShaderProgram {
    file: "sky.hlsl",
    entry: "sky_atmosphere_fragment",
    label: "sky_atmosphere_frag.hlsl",
    gates: &["SKY_ATMOSPHERE"],
    msaa: false,
    screen_derivatives: true,
};

// The fullscreen-triangle vertex stage every post pass pairs with, and the post
// fragments.
/// `fullscreen_vertex` from `fullscreen.hlsl`.
pub static FULLSCREEN_VERT: ShaderProgram = ShaderProgram {
    file: "fullscreen.hlsl",
    entry: "fullscreen_vertex",
    label: "fullscreen_vert.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};
/// `taa_fragment_main` from `taa.hlsl`.
pub static TAA_FRAG: ShaderProgram = ShaderProgram {
    file: "taa.hlsl",
    entry: "taa_fragment_main",
    label: "taa_frag.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};
/// `bloom_prefilter_fragment` from `bloom.hlsl`.
pub static BLOOM_PREFILTER: ShaderProgram = ShaderProgram {
    file: "bloom.hlsl",
    entry: "bloom_prefilter_fragment",
    label: "bloom_prefilter.hlsl",
    gates: &["BLOOM_PREFILTER"],
    msaa: false,
    screen_derivatives: true,
};
/// `bloom_downsample_fragment` from `bloom.hlsl`.
pub static BLOOM_DOWNSAMPLE: ShaderProgram = ShaderProgram {
    file: "bloom.hlsl",
    entry: "bloom_downsample_fragment",
    label: "bloom_downsample.hlsl",
    gates: &["BLOOM_DOWNSAMPLE"],
    msaa: false,
    screen_derivatives: true,
};
/// `bloom_upsample_fragment` from `bloom.hlsl`.
pub static BLOOM_UPSAMPLE: ShaderProgram = ShaderProgram {
    file: "bloom.hlsl",
    entry: "bloom_upsample_fragment",
    label: "bloom_upsample.hlsl",
    gates: &["BLOOM_UPSAMPLE"],
    msaa: false,
    screen_derivatives: true,
};
/// `composite_fragment` from `composite.hlsl`.
pub static COMPOSITE_FRAG: ShaderProgram = ShaderProgram {
    file: "composite.hlsl",
    entry: "composite_fragment",
    label: "composite_frag.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};
/// `ssao_depth_fragment` from `ssao.hlsl`.
pub static SSAO_DEPTH: ShaderProgram = ShaderProgram {
    file: "ssao.hlsl",
    entry: "ssao_depth_fragment",
    label: "ssao_depth.hlsl",
    gates: &["SSAO_DEPTH"],
    msaa: false,
    screen_derivatives: true,
};
/// `ssao_kernel_fragment` from `ssao.hlsl`.
pub static SSAO_KERNEL: ShaderProgram = ShaderProgram {
    file: "ssao.hlsl",
    entry: "ssao_kernel_fragment",
    label: "ssao_kernel.hlsl",
    gates: &["SSAO_KERNEL"],
    msaa: false,
    screen_derivatives: true,
};
/// `ssao_blur_fragment` from `ssao.hlsl`.
pub static SSAO_BLUR: ShaderProgram = ShaderProgram {
    file: "ssao.hlsl",
    entry: "ssao_blur_fragment",
    label: "ssao_blur.hlsl",
    gates: &["SSAO_BLUR"],
    msaa: false,
    screen_derivatives: true,
};
/// `ssr_resolve_fragment` from `ssr.hlsl`.
pub static SSR_RESOLVE: ShaderProgram = ShaderProgram {
    file: "ssr.hlsl",
    entry: "ssr_resolve_fragment",
    label: "ssr_resolve.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};
/// `ssgi_depth_fragment` from `ssgi.hlsl`.
pub static SSGI_DEPTH: ShaderProgram = ShaderProgram {
    file: "ssgi.hlsl",
    entry: "ssgi_depth_fragment",
    label: "ssgi_depth.hlsl",
    gates: &["SSGI_DEPTH"],
    msaa: false,
    screen_derivatives: true,
};
/// `ssgi_reduce_fragment` from `ssgi.hlsl`.
pub static SSGI_REDUCE: ShaderProgram = ShaderProgram {
    file: "ssgi.hlsl",
    entry: "ssgi_reduce_fragment",
    label: "ssgi_reduce.hlsl",
    gates: &["SSGI_REDUCE"],
    msaa: false,
    screen_derivatives: true,
};
/// `ssgi_age_fragment` from `ssgi.hlsl`.
pub static SSGI_AGE: ShaderProgram = ShaderProgram {
    file: "ssgi.hlsl",
    entry: "ssgi_age_fragment",
    label: "ssgi_age.hlsl",
    gates: &["SSGI_AGE"],
    msaa: false,
    screen_derivatives: true,
};
/// `ssgi_trace_fragment` from `ssgi.hlsl`.
pub static SSGI_TRACE: ShaderProgram = ShaderProgram {
    file: "ssgi.hlsl",
    entry: "ssgi_trace_fragment",
    label: "ssgi_trace.hlsl",
    gates: &["SSGI_TRACE"],
    msaa: false,
    screen_derivatives: true,
};
/// `ssgi_accumulate_fragment` from `ssgi.hlsl`.
pub static SSGI_ACCUMULATE: ShaderProgram = ShaderProgram {
    file: "ssgi.hlsl",
    entry: "ssgi_accumulate_fragment",
    label: "ssgi_accumulate.hlsl",
    gates: &["SSGI_ACCUMULATE"],
    msaa: false,
    screen_derivatives: true,
};
/// `ssgi_resolve_fragment` from `ssgi.hlsl`.
pub static SSGI_RESOLVE: ShaderProgram = ShaderProgram {
    file: "ssgi.hlsl",
    entry: "ssgi_resolve_fragment",
    label: "ssgi_resolve.hlsl",
    gates: &["SSGI_RESOLVE"],
    msaa: false,
    screen_derivatives: true,
};
/// `disocclusion_mark_fragment` from `disocclusion.hlsl`.
pub static DISOCCLUSION_MARK: ShaderProgram = ShaderProgram {
    file: "disocclusion.hlsl",
    entry: "disocclusion_mark_fragment",
    label: "disocclusion_mark.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};
/// `motion_snapshot_fragment` from `motion_snapshot.hlsl`.
pub static MOTION_SNAPSHOT: ShaderProgram = ShaderProgram {
    file: "motion_snapshot.hlsl",
    entry: "motion_snapshot_fragment",
    label: "motion_snapshot.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};
/// `reflection_surface_fragment` from `reflection.hlsl`.
pub static REFLECTION_SURFACE: ShaderProgram = ShaderProgram {
    file: "reflection.hlsl",
    entry: "reflection_surface_fragment",
    label: "reflection_surface.hlsl",
    gates: &["REFLECTION_SURFACE"],
    msaa: false,
    screen_derivatives: true,
};
/// `reflection_temporal_fragment` from `reflection.hlsl`.
pub static REFLECTION_TEMPORAL: ShaderProgram = ShaderProgram {
    file: "reflection.hlsl",
    entry: "reflection_temporal_fragment",
    label: "reflection_temporal.hlsl",
    gates: &["REFLECTION_TEMPORAL"],
    msaa: false,
    screen_derivatives: true,
};
/// `reflection_glass_fragment` from `reflection.hlsl`.
pub static REFLECTION_GLASS: ShaderProgram = ShaderProgram {
    file: "reflection.hlsl",
    entry: "reflection_glass_fragment",
    label: "reflection_glass.hlsl",
    gates: &["REFLECTION_GLASS"],
    msaa: false,
    screen_derivatives: true,
};
/// `reflection_blur_fragment` from `reflection.hlsl`.
pub static REFLECTION_BLUR: ShaderProgram = ShaderProgram {
    file: "reflection.hlsl",
    entry: "reflection_blur_fragment",
    label: "reflection_blur.hlsl",
    gates: &["REFLECTION_BLUR"],
    msaa: false,
    screen_derivatives: true,
};
/// `reflection_composite_fragment` from `reflection.hlsl`.
pub static REFLECTION_COMPOSITE: ShaderProgram = ShaderProgram {
    file: "reflection.hlsl",
    entry: "reflection_composite_fragment",
    label: "reflection_composite.hlsl",
    gates: &["REFLECTION_COMPOSITE"],
    msaa: false,
    screen_derivatives: true,
};

// The fog family, auto-exposure and the particle simulation kernel. The fog
// fragment's vertex half is `FULLSCREEN_VERT`.
/// `fog_froxel_kernel` from `fog.hlsl`.
pub static FOG_FROXEL: ShaderProgram = ShaderProgram {
    file: "fog.hlsl",
    entry: "fog_froxel_kernel",
    label: "fog_froxel.hlsl",
    gates: &["FOG_FROXEL"],
    msaa: false,
    screen_derivatives: true,
};
/// `fog_fragment` from `fog.hlsl`.
pub static FOG_FRAG: ShaderProgram = ShaderProgram {
    file: "fog.hlsl",
    entry: "fog_fragment",
    label: "fog_frag.hlsl",
    gates: &[],
    msaa: true,
    screen_derivatives: true,
};
// The atmosphere's table kernels and its haze pass. The haze fragment's
// vertex half is `FULLSCREEN_VERT`.
/// `atmosphere_transmittance_kernel` from `atmosphere.hlsl`.
pub static ATMOSPHERE_TRANSMITTANCE: ShaderProgram = ShaderProgram {
    file: "atmosphere.hlsl",
    entry: "atmosphere_transmittance_kernel",
    label: "atmosphere_transmittance.hlsl",
    gates: &["ATMOSPHERE_TRANSMITTANCE"],
    msaa: false,
    screen_derivatives: true,
};
/// `atmosphere_multiscatter_kernel` from `atmosphere.hlsl`.
pub static ATMOSPHERE_MULTISCATTER: ShaderProgram = ShaderProgram {
    file: "atmosphere.hlsl",
    entry: "atmosphere_multiscatter_kernel",
    label: "atmosphere_multiscatter.hlsl",
    gates: &["ATMOSPHERE_MULTISCATTER"],
    msaa: false,
    screen_derivatives: true,
};
/// `atmosphere_sky_view_kernel` from `atmosphere.hlsl`.
pub static ATMOSPHERE_SKY_VIEW: ShaderProgram = ShaderProgram {
    file: "atmosphere.hlsl",
    entry: "atmosphere_sky_view_kernel",
    label: "atmosphere_sky_view.hlsl",
    gates: &["ATMOSPHERE_SKY_VIEW"],
    msaa: false,
    screen_derivatives: true,
};
/// `atmosphere_aerial_kernel` from `atmosphere.hlsl`.
pub static ATMOSPHERE_AERIAL: ShaderProgram = ShaderProgram {
    file: "atmosphere.hlsl",
    entry: "atmosphere_aerial_kernel",
    label: "atmosphere_aerial.hlsl",
    gates: &["ATMOSPHERE_AERIAL"],
    msaa: false,
    screen_derivatives: true,
};
/// `atmosphere_irradiance_kernel` from `atmosphere.hlsl`.
pub static ATMOSPHERE_IRRADIANCE: ShaderProgram = ShaderProgram {
    file: "atmosphere.hlsl",
    entry: "atmosphere_irradiance_kernel",
    label: "atmosphere_irradiance.hlsl",
    gates: &["ATMOSPHERE_IRRADIANCE"],
    msaa: false,
    screen_derivatives: true,
};
/// `atmosphere_sky_cube_kernel` from `atmosphere.hlsl`.
pub static ATMOSPHERE_SKY_CUBE: ShaderProgram = ShaderProgram {
    file: "atmosphere.hlsl",
    entry: "atmosphere_sky_cube_kernel",
    label: "atmosphere_sky_cube.hlsl",
    gates: &["ATMOSPHERE_SKY_CUBE"],
    msaa: false,
    screen_derivatives: true,
};
/// `aerial_perspective_fragment` from `atmosphere.hlsl`.
pub static AERIAL_PERSPECTIVE_FRAG: ShaderProgram = ShaderProgram {
    file: "atmosphere.hlsl",
    entry: "aerial_perspective_fragment",
    label: "aerial_perspective_frag.hlsl",
    gates: &["AERIAL_PERSPECTIVE"],
    msaa: true,
    screen_derivatives: true,
};
// The clouds: the noise volume built at load, the march and the
// reconstruction (which share the haze pass's bindings) and the composite.
// The composite's vertex half is `FULLSCREEN_VERT`.
/// `cloud_noise_kernel` from `clouds.hlsl`.
pub static CLOUD_NOISE: ShaderProgram = ShaderProgram {
    file: "clouds.hlsl",
    entry: "cloud_noise_kernel",
    label: "cloud_noise.hlsl",
    gates: &["CLOUD_NOISE"],
    msaa: false,
    screen_derivatives: true,
};
/// `cloud_march_kernel` from `atmosphere.hlsl`.
pub static CLOUD_MARCH: ShaderProgram = ShaderProgram {
    file: "atmosphere.hlsl",
    entry: "cloud_march_kernel",
    label: "cloud_march.hlsl",
    gates: &["CLOUD_MARCH"],
    msaa: true,
    screen_derivatives: true,
};
/// `cloud_panorama_kernel` from `atmosphere.hlsl`.
pub static CLOUD_PANORAMA: ShaderProgram = ShaderProgram {
    file: "atmosphere.hlsl",
    entry: "cloud_panorama_kernel",
    label: "cloud_panorama.hlsl",
    gates: &["CLOUD_PANORAMA"],
    msaa: false,
    screen_derivatives: true,
};
/// `cloud_shadow_kernel` from `atmosphere.hlsl`.
pub static CLOUD_SHADOW: ShaderProgram = ShaderProgram {
    file: "atmosphere.hlsl",
    entry: "cloud_shadow_kernel",
    label: "cloud_shadow.hlsl",
    gates: &["CLOUD_SHADOW"],
    msaa: false,
    screen_derivatives: true,
};
/// `cloud_weather_kernel` from `atmosphere.hlsl`.
pub static CLOUD_WEATHER: ShaderProgram = ShaderProgram {
    file: "atmosphere.hlsl",
    entry: "cloud_weather_kernel",
    label: "cloud_weather.hlsl",
    gates: &["CLOUD_WEATHER"],
    msaa: false,
    screen_derivatives: true,
};
/// `cloud_reconstruct_kernel` from `atmosphere.hlsl`.
pub static CLOUD_RECONSTRUCT: ShaderProgram = ShaderProgram {
    file: "atmosphere.hlsl",
    entry: "cloud_reconstruct_kernel",
    label: "cloud_reconstruct.hlsl",
    gates: &["CLOUD_RECONSTRUCT"],
    msaa: true,
    screen_derivatives: true,
};
/// `cloud_reflect_kernel` from `atmosphere.hlsl`.
pub static CLOUD_REFLECT: ShaderProgram = ShaderProgram {
    file: "atmosphere.hlsl",
    entry: "cloud_reflect_kernel",
    label: "cloud_reflect.hlsl",
    gates: &["CLOUD_REFLECT"],
    msaa: false,
    screen_derivatives: true,
};
/// `cloud_composite_fragment` from `clouds.hlsl`.
pub static CLOUD_COMPOSITE_FRAG: ShaderProgram = ShaderProgram {
    file: "clouds.hlsl",
    entry: "cloud_composite_fragment",
    label: "cloud_composite_frag.hlsl",
    gates: &["CLOUD_COMPOSITE"],
    msaa: true,
    screen_derivatives: true,
};
/// `histogram_build` from `auto_exposure.hlsl`.
pub static AUTO_EXPOSURE_BUILD: ShaderProgram = ShaderProgram {
    file: "auto_exposure.hlsl",
    entry: "histogram_build",
    label: "auto_exposure_build.hlsl",
    gates: &["AE_BUILD"],
    msaa: false,
    screen_derivatives: true,
};
/// `histogram_average` from `auto_exposure.hlsl`.
pub static AUTO_EXPOSURE_AVERAGE: ShaderProgram = ShaderProgram {
    file: "auto_exposure.hlsl",
    entry: "histogram_average",
    label: "auto_exposure_average.hlsl",
    gates: &["AE_AVERAGE"],
    msaa: false,
    screen_derivatives: true,
};
/// `receiver_bounds_reduce` from `shadow_receivers.hlsl`.
pub static SHADOW_RECEIVERS_REDUCE: ShaderProgram = ShaderProgram {
    file: "shadow_receivers.hlsl",
    entry: "receiver_bounds_reduce",
    label: "shadow_receivers_reduce.hlsl",
    gates: &["RECEIVERS_REDUCE"],
    msaa: false,
    screen_derivatives: true,
};
/// `receiver_bounds_merge` from `shadow_receivers.hlsl`.
pub static SHADOW_RECEIVERS_MERGE: ShaderProgram = ShaderProgram {
    file: "shadow_receivers.hlsl",
    entry: "receiver_bounds_merge",
    label: "shadow_receivers_merge.hlsl",
    gates: &["RECEIVERS_MERGE"],
    msaa: false,
    screen_derivatives: true,
};
/// `view_samples` from `view_samples.hlsl`.
pub static VIEW_SAMPLES: ShaderProgram = ShaderProgram {
    file: "view_samples.hlsl",
    entry: "view_samples",
    label: "view_samples.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};
/// `particle_simulate` from `particle_simulate.hlsl`.
pub static PARTICLE_SIMULATE: ShaderProgram = ShaderProgram {
    file: "particle_simulate.hlsl",
    entry: "particle_simulate",
    label: "particle_simulate.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};

// The remaining raster families: particles, decals, lines and the text and
// sprite overlay, each with its own vertex entry. Only the three depth-reading
// fragments take the sample count.
/// `particle_vertex` from `particle.hlsl`.
pub static PARTICLE_VERT: ShaderProgram = ShaderProgram {
    file: "particle.hlsl",
    entry: "particle_vertex",
    label: "particle_vert.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};
/// `particle_fragment` from `particle.hlsl`.
pub static PARTICLE_FRAG: ShaderProgram = ShaderProgram {
    file: "particle.hlsl",
    entry: "particle_fragment",
    label: "particle_frag.hlsl",
    gates: &[],
    msaa: true,
    screen_derivatives: true,
};
/// `particle_vertex` from `particle.hlsl`, for a lit emitter.
pub static PARTICLE_LIT_VERT: ShaderProgram = ShaderProgram {
    file: "particle.hlsl",
    entry: "particle_vertex",
    label: "particle_lit_vert.hlsl",
    gates: &["PARTICLE_LIT"],
    msaa: false,
    screen_derivatives: true,
};
/// `particle_fragment` from `particle.hlsl`, for a lit emitter.
pub static PARTICLE_LIT_FRAG: ShaderProgram = ShaderProgram {
    file: "particle.hlsl",
    entry: "particle_fragment",
    label: "particle_lit_frag.hlsl",
    gates: &["PARTICLE_LIT"],
    msaa: true,
    screen_derivatives: true,
};
/// `decal_vertex` from `decal.hlsl`.
pub static DECAL_VERT: ShaderProgram = ShaderProgram {
    file: "decal.hlsl",
    entry: "decal_vertex",
    label: "decal_vert.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};
/// `decal_fragment` from `decal.hlsl`.
pub static DECAL_FRAG: ShaderProgram = ShaderProgram {
    file: "decal.hlsl",
    entry: "decal_fragment",
    label: "decal_frag.hlsl",
    gates: &[],
    msaa: true,
    screen_derivatives: true,
};
/// `line_vertex` from `line.hlsl`.
pub static LINE_VERT: ShaderProgram = ShaderProgram {
    file: "line.hlsl",
    entry: "line_vertex",
    label: "line_vert.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};
/// `line_fragment` from `line.hlsl`.
pub static LINE_FRAG: ShaderProgram = ShaderProgram {
    file: "line.hlsl",
    entry: "line_fragment",
    label: "line_frag.hlsl",
    gates: &[],
    msaa: true,
    screen_derivatives: true,
};
/// `text_vertex_main` from `text.hlsl`.
pub static TEXT_VERT: ShaderProgram = ShaderProgram {
    file: "text.hlsl",
    entry: "text_vertex_main",
    label: "text_vert.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};
/// `text_fragment_main` from `text.hlsl`.
pub static TEXT_FRAG: ShaderProgram = ShaderProgram {
    file: "text.hlsl",
    entry: "text_fragment_main",
    label: "text_frag.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};

// The ray-traced families. A host builds these pipelines only on a device that
// supports ray queries, once an acceleration structure exists. The textured
// variants shade a hit with the bindless pool; the flat ones do not declare it
// at all, which keeps a non-bindless world from binding one.
/// `rt_reflections_classify_kernel` from `rt_reflections.hlsl`: the screen
/// trace that settles what it can and lists the pixels still owed a ray.
pub static RT_REFLECTIONS_CLASSIFY: ShaderProgram = ShaderProgram {
    file: "rt_reflections.hlsl",
    entry: "rt_reflections_classify_kernel",
    label: "rt_reflections_classify.hlsl",
    gates: &["RT_CLASSIFY"],
    msaa: false,
    screen_derivatives: true,
};
/// `rt_reflections_kernel` from `rt_reflections.hlsl`: the trace over the
/// classify's ray list.
pub static RT_REFLECTIONS_TRACE: ShaderProgram = ShaderProgram {
    file: "rt_reflections.hlsl",
    entry: "rt_reflections_kernel",
    label: "rt_reflections_trace.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};
/// [`RT_REFLECTIONS_TRACE`] shading hits from the bindless pool.
pub static RT_REFLECTIONS_TRACE_TEXTURED: ShaderProgram = ShaderProgram {
    file: "rt_reflections.hlsl",
    entry: "rt_reflections_kernel",
    label: "rt_reflections_trace_textured.hlsl",
    gates: &["RT_TEXTURED"],
    msaa: false,
    screen_derivatives: true,
};

// One vertex stage for both glass pipelines: the base pass and the ray-traced
// one differ only in where the reflection comes from.
/// `glass_vertex` from `glass.hlsl`.
pub static GLASS_VERT: ShaderProgram = ShaderProgram {
    file: "glass.hlsl",
    entry: "glass_vertex",
    label: "glass_vert.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};
/// `glass_fragment` from `glass.hlsl`.
pub static GLASS_FRAG: ShaderProgram = ShaderProgram {
    file: "glass.hlsl",
    entry: "glass_fragment",
    label: "glass_frag.hlsl",
    gates: &[],
    msaa: true,
    screen_derivatives: true,
};
/// `glass_rt_fragment` from `glass.hlsl`.
pub static GLASS_FRAG_RT: ShaderProgram = ShaderProgram {
    file: "glass.hlsl",
    entry: "glass_rt_fragment",
    label: "glass_frag_rt.hlsl",
    gates: &["GLASS_RT"],
    msaa: true,
    screen_derivatives: true,
};
/// `glass_rt_fragment` from `glass.hlsl`.
pub static GLASS_FRAG_RT_TEXTURED: ShaderProgram = ShaderProgram {
    file: "glass.hlsl",
    entry: "glass_rt_fragment",
    label: "glass_frag_rt_textured.hlsl",
    gates: &["GLASS_RT", "RT_TEXTURED"],
    msaa: true,
    screen_derivatives: true,
};
/// `glass_rt_reflection_fragment` from `glass.hlsl`.
pub static GLASS_REFLECTION_FRAG: ShaderProgram = ShaderProgram {
    file: "glass.hlsl",
    entry: "glass_rt_reflection_fragment",
    label: "glass_reflection_frag.hlsl",
    gates: &["GLASS_RT"],
    msaa: true,
    screen_derivatives: true,
};
/// `glass_rt_reflection_fragment` from `glass.hlsl`.
pub static GLASS_REFLECTION_FRAG_TEXTURED: ShaderProgram = ShaderProgram {
    file: "glass.hlsl",
    entry: "glass_rt_reflection_fragment",
    label: "glass_reflection_frag_textured.hlsl",
    gates: &["GLASS_RT", "RT_TEXTURED"],
    msaa: true,
    screen_derivatives: true,
};

// The see-through glass mesh family: ray-traced only, with its own vertex
// stage but every binding shared with the transparent pass.
/// `glass_mesh_vertex` from `glass_mesh.hlsl`.
pub static GLASS_MESH_VERT: ShaderProgram = ShaderProgram {
    file: "glass_mesh.hlsl",
    entry: "glass_mesh_vertex",
    label: "glass_mesh_vert.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};
/// `glass_mesh_rt_fragment` from `glass_mesh.hlsl`.
pub static GLASS_MESH_FRAG_RT: ShaderProgram = ShaderProgram {
    file: "glass_mesh.hlsl",
    entry: "glass_mesh_rt_fragment",
    label: "glass_mesh_frag_rt.hlsl",
    gates: &[],
    msaa: true,
    screen_derivatives: true,
};
/// `glass_mesh_rt_fragment` from `glass_mesh.hlsl`.
pub static GLASS_MESH_FRAG_RT_TEXTURED: ShaderProgram = ShaderProgram {
    file: "glass_mesh.hlsl",
    entry: "glass_mesh_rt_fragment",
    label: "glass_mesh_frag_rt_textured.hlsl",
    gates: &["RT_TEXTURED"],
    msaa: true,
    screen_derivatives: true,
};
/// `glass_mesh_reflection_fragment` from `glass_mesh.hlsl`.
pub static GLASS_MESH_REFLECTION_FRAG: ShaderProgram = ShaderProgram {
    file: "glass_mesh.hlsl",
    entry: "glass_mesh_reflection_fragment",
    label: "glass_mesh_reflection_frag.hlsl",
    gates: &[],
    msaa: true,
    screen_derivatives: true,
};
/// `glass_mesh_reflection_fragment` from `glass_mesh.hlsl`.
pub static GLASS_MESH_REFLECTION_FRAG_TEXTURED: ShaderProgram = ShaderProgram {
    file: "glass_mesh.hlsl",
    entry: "glass_mesh_reflection_fragment",
    label: "glass_mesh_reflection_frag_textured.hlsl",
    gates: &["RT_TEXTURED"],
    msaa: true,
    screen_derivatives: true,
};

// The water surface family, the transparent pass's other producer. Same shape as
// the glass table above, and deliberately the same bindings, so the transparent
// pass builds one layout per path and both producers draw under it.
/// `water_vertex` from `water.hlsl`.
pub static WATER_VERT: ShaderProgram = ShaderProgram {
    file: "water.hlsl",
    entry: "water_vertex",
    label: "water_vert.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};
/// `water_fragment` from `water.hlsl`.
pub static WATER_FRAG: ShaderProgram = ShaderProgram {
    file: "water.hlsl",
    entry: "water_fragment",
    label: "water_frag.hlsl",
    gates: &[],
    msaa: true,
    screen_derivatives: false,
};
/// `water_rt_fragment` from `water.hlsl`.
pub static WATER_FRAG_RT: ShaderProgram = ShaderProgram {
    file: "water.hlsl",
    entry: "water_rt_fragment",
    label: "water_frag_rt.hlsl",
    gates: &["WATER_RT"],
    msaa: true,
    screen_derivatives: false,
};
/// `water_rt_fragment` from `water.hlsl`.
pub static WATER_FRAG_RT_TEXTURED: ShaderProgram = ShaderProgram {
    file: "water.hlsl",
    entry: "water_rt_fragment",
    label: "water_frag_rt_textured.hlsl",
    gates: &["WATER_RT", "RT_TEXTURED"],
    msaa: true,
    screen_derivatives: false,
};

// A planet's sea: the same entries over the sea's own grid, bent onto the
// sphere, with its waves laid out on the planet's cube faces.
/// `water_vertex` from `water.hlsl`, for a planet sea, with or without its
/// own sky: the vertex stage reads none of the sky's code.
pub static WATER_SEA_VERT: ShaderProgram = ShaderProgram {
    file: "water.hlsl",
    entry: "water_vertex",
    label: "water_sea_vert.hlsl",
    gates: &["WATER_SEA", super::surface::DAYLIGHT_GATE],
    msaa: false,
    screen_derivatives: true,
};
/// `water_fragment` from `water.hlsl`, for a planet sea.
pub static WATER_SEA_FRAG: ShaderProgram = ShaderProgram {
    file: "water.hlsl",
    entry: "water_fragment",
    label: "water_sea_frag.hlsl",
    gates: &["WATER_SEA"],
    msaa: true,
    screen_derivatives: false,
};
/// [`WATER_SEA_FRAG`] under `SURFACE_DAYLIGHT`: lit from the planet's own sky.
pub static WATER_SEA_DAYLIGHT_FRAG: ShaderProgram = ShaderProgram {
    file: "water.hlsl",
    entry: "water_fragment",
    label: "water_sea_daylight_frag.hlsl",
    gates: &["WATER_SEA", super::surface::DAYLIGHT_GATE],
    msaa: true,
    screen_derivatives: false,
};
/// `water_rt_fragment` from `water.hlsl`, for a planet sea.
pub static WATER_SEA_FRAG_RT: ShaderProgram = ShaderProgram {
    file: "water.hlsl",
    entry: "water_rt_fragment",
    label: "water_sea_frag_rt.hlsl",
    gates: &["WATER_SEA", "WATER_RT"],
    msaa: true,
    screen_derivatives: false,
};
/// [`WATER_SEA_FRAG_RT`] under `SURFACE_DAYLIGHT`: lit from the planet's own sky.
pub static WATER_SEA_DAYLIGHT_FRAG_RT: ShaderProgram = ShaderProgram {
    file: "water.hlsl",
    entry: "water_rt_fragment",
    label: "water_sea_daylight_frag_rt.hlsl",
    gates: &["WATER_SEA", "WATER_RT", super::surface::DAYLIGHT_GATE],
    msaa: true,
    screen_derivatives: false,
};
/// `water_rt_fragment` from `water.hlsl`, for a planet sea.
pub static WATER_SEA_FRAG_RT_TEXTURED: ShaderProgram = ShaderProgram {
    file: "water.hlsl",
    entry: "water_rt_fragment",
    label: "water_sea_frag_rt_textured.hlsl",
    gates: &["WATER_SEA", "WATER_RT", "RT_TEXTURED"],
    msaa: true,
    screen_derivatives: false,
};
/// [`WATER_SEA_FRAG_RT_TEXTURED`] under `SURFACE_DAYLIGHT`: lit from the planet's own sky.
pub static WATER_SEA_DAYLIGHT_FRAG_RT_TEXTURED: ShaderProgram = ShaderProgram {
    file: "water.hlsl",
    entry: "water_rt_fragment",
    label: "water_sea_daylight_frag_rt_textured.hlsl",
    gates: &[
        "WATER_SEA",
        "WATER_RT",
        "RT_TEXTURED",
        super::surface::DAYLIGHT_GATE,
    ],
    msaa: true,
    screen_derivatives: false,
};

// The simulated ocean's kernels: the row and column halves of its FFT and the
// mip reduction of its outputs.
/// `water_fft_rows` from `water_fft.hlsl`.
pub static WATER_FFT_ROWS: ShaderProgram = ShaderProgram {
    file: "water_fft.hlsl",
    entry: "water_fft_rows",
    label: "water_fft_rows.hlsl",
    gates: &["WATER_FFT_ROWS"],
    msaa: false,
    screen_derivatives: true,
};
/// `water_fft_columns` from `water_fft.hlsl`.
pub static WATER_FFT_COLUMNS: ShaderProgram = ShaderProgram {
    file: "water_fft.hlsl",
    entry: "water_fft_columns",
    label: "water_fft_columns.hlsl",
    gates: &["WATER_FFT_COLUMNS"],
    msaa: false,
    screen_derivatives: true,
};
/// `water_fft_columns` from `water_fft.hlsl`, stepping the whitecap foam too.
pub static WATER_FFT_COLUMNS_FOAM: ShaderProgram = ShaderProgram {
    file: "water_fft.hlsl",
    entry: "water_fft_columns",
    label: "water_fft_columns_foam.hlsl",
    gates: &["WATER_FFT_COLUMNS", "WATER_FOAM"],
    msaa: false,
    screen_derivatives: true,
};
/// `water_mip` from `water_fft.hlsl`.
pub static WATER_MIP: ShaderProgram = ShaderProgram {
    file: "water_fft.hlsl",
    entry: "water_mip",
    label: "water_mip.hlsl",
    gates: &["WATER_MIP"],
    msaa: false,
    screen_derivatives: true,
};

// The water's wake: its rows in, its columns turned, its rows back, its
// shading field and that field's mips.
/// `water_wake_rows` from `water_wake.hlsl`.
pub static WATER_WAKE_ROWS: ShaderProgram = ShaderProgram {
    file: "water_wake.hlsl",
    entry: "water_wake_rows",
    label: "water_wake_rows.hlsl",
    gates: &["WATER_WAKE_ROWS"],
    msaa: false,
    screen_derivatives: true,
};
/// `water_wake_columns` from `water_wake.hlsl`.
pub static WATER_WAKE_COLUMNS: ShaderProgram = ShaderProgram {
    file: "water_wake.hlsl",
    entry: "water_wake_columns",
    label: "water_wake_columns.hlsl",
    gates: &["WATER_WAKE_COLUMNS"],
    msaa: false,
    screen_derivatives: true,
};
/// `water_wake_inverse` from `water_wake.hlsl`.
pub static WATER_WAKE_INVERSE: ShaderProgram = ShaderProgram {
    file: "water_wake.hlsl",
    entry: "water_wake_inverse",
    label: "water_wake_inverse.hlsl",
    gates: &["WATER_WAKE_INVERSE"],
    msaa: false,
    screen_derivatives: true,
};
/// `water_wake_shade` from `water_wake.hlsl`.
pub static WATER_WAKE_SHADE: ShaderProgram = ShaderProgram {
    file: "water_wake.hlsl",
    entry: "water_wake_shade",
    label: "water_wake_shade.hlsl",
    gates: &["WATER_WAKE_SHADE"],
    msaa: false,
    screen_derivatives: true,
};
/// `water_wake_mip` from `water_wake.hlsl`.
pub static WATER_WAKE_MIP: ShaderProgram = ShaderProgram {
    file: "water_wake.hlsl",
    entry: "water_wake_mip",
    label: "water_wake_mip.hlsl",
    gates: &["WATER_WAKE_MIP"],
    msaa: false,
    screen_derivatives: true,
};

// Grass: the blade kernel, the bend pass and the cascade's depth-only draw, then
// the blade pair the G-buffer pre-pass draws (under the pre-pass's own gate,
// like the surfaces') and the pair Main draws.
/// `grass_generate` from `grass.hlsl`.
pub static GRASS_GENERATE: ShaderProgram = ShaderProgram {
    file: "grass.hlsl",
    entry: "grass_generate",
    label: "grass_generate.hlsl",
    gates: &["GRASS_GENERATE"],
    msaa: false,
    screen_derivatives: true,
};
/// `grass_bend` from `grass.hlsl`.
pub static GRASS_BEND: ShaderProgram = ShaderProgram {
    file: "grass.hlsl",
    entry: "grass_bend",
    label: "grass_bend.hlsl",
    gates: &["GRASS_BEND"],
    msaa: false,
    screen_derivatives: true,
};
/// `grass_shadow_vertex` from `grass.hlsl`.
pub static GRASS_SHADOW_VERT: ShaderProgram = ShaderProgram {
    file: "grass.hlsl",
    entry: "grass_shadow_vertex",
    label: "grass_shadow_vert.hlsl",
    gates: &["GRASS_SHADOW"],
    msaa: false,
    screen_derivatives: true,
};
/// `grass_prepass_vertex` from `grass.hlsl`.
pub static GRASS_PREPASS_VERT: ShaderProgram = ShaderProgram {
    file: "grass.hlsl",
    entry: "grass_prepass_vertex",
    label: "grass_prepass_vert.hlsl",
    gates: &[super::surface::PREPASS_GATE],
    msaa: false,
    screen_derivatives: true,
};
/// `grass_prepass_fragment` from `grass.hlsl`.
pub static GRASS_PREPASS_FRAG: ShaderProgram = ShaderProgram {
    file: "grass.hlsl",
    entry: "grass_prepass_fragment",
    label: "grass_prepass_frag.hlsl",
    gates: &[super::surface::PREPASS_GATE],
    msaa: false,
    screen_derivatives: true,
};
/// `grass_prepass_fragment` from `grass.hlsl` for the blades handing the field
/// to the canopy: it discards the pixels that show the canopy instead.
pub static GRASS_PREPASS_CROSSFADE_FRAG: ShaderProgram = ShaderProgram {
    file: "grass.hlsl",
    entry: "grass_prepass_fragment",
    label: "grass_prepass_crossfade_frag.hlsl",
    gates: &[super::surface::PREPASS_GATE, "GRASS_CROSSFADE"],
    msaa: false,
    screen_derivatives: true,
};
/// `grass_vertex` from `grass.hlsl`.
pub static GRASS_VERT: ShaderProgram = ShaderProgram {
    file: "grass.hlsl",
    entry: "grass_vertex",
    label: "grass_vert.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};
/// `grass_fragment` from `grass.hlsl`.
pub static GRASS_FRAG: ShaderProgram = ShaderProgram {
    file: "grass.hlsl",
    entry: "grass_fragment",
    label: "grass_frag.hlsl",
    gates: &[],
    msaa: false,
    screen_derivatives: true,
};
/// `grass_fragment` from `grass.hlsl` for the blades handing the field to the
/// canopy: it discards the pixels that show the canopy instead.
pub static GRASS_CROSSFADE_FRAG: ShaderProgram = ShaderProgram {
    file: "grass.hlsl",
    entry: "grass_fragment",
    label: "grass_crossfade_frag.hlsl",
    gates: &["GRASS_CROSSFADE"],
    msaa: false,
    screen_derivatives: true,
};

/// Every program in this module.
pub static ALL: &[&ShaderProgram] = &[
    &MAIN_BINDLESS_VERT,
    &MAIN_BINDLESS_FRAG,
    &MAIN_BINDLESS_CANOPY_FRAG,
    &MAIN_BINDLESS_CANOPY_DAYLIGHT_FRAG,
    &MAIN_BINDLESS_GROUND_FRAG,
    &MAIN_BINDLESS_GROUND_DAYLIGHT_FRAG,
    &LIGHT_CULL,
    &MODEL_HISTORY,
    &CULL_EARLY,
    &CULL_LATE,
    &CULL_SHADOW,
    &CULL_SCAN,
    &RT_SKIN,
    &PROBE_MIP0,
    &PROBE_DOWNSAMPLE,
    &PROBE_GGX,
    &MAIN_PREPASS_VERT,
    &MAIN_PREPASS_FRAG,
    &GBUFFER_SKY_VERT,
    &GBUFFER_SKY_FRAG,
    &SHADOW_VERT_BINDLESS,
    &SKY_VERT,
    &SKY_FRAG,
    &SKY_ATMOSPHERE_FRAG,
    &FULLSCREEN_VERT,
    &TAA_FRAG,
    &BLOOM_PREFILTER,
    &BLOOM_DOWNSAMPLE,
    &BLOOM_UPSAMPLE,
    &COMPOSITE_FRAG,
    &SSAO_DEPTH,
    &SSAO_KERNEL,
    &SSAO_BLUR,
    &SSR_RESOLVE,
    &SSGI_DEPTH,
    &SSGI_REDUCE,
    &SSGI_AGE,
    &SSGI_TRACE,
    &SSGI_ACCUMULATE,
    &SSGI_RESOLVE,
    &DISOCCLUSION_MARK,
    &MOTION_SNAPSHOT,
    &REFLECTION_SURFACE,
    &REFLECTION_TEMPORAL,
    &REFLECTION_GLASS,
    &REFLECTION_BLUR,
    &REFLECTION_COMPOSITE,
    &FOG_FROXEL,
    &FOG_FRAG,
    &ATMOSPHERE_TRANSMITTANCE,
    &ATMOSPHERE_MULTISCATTER,
    &ATMOSPHERE_SKY_VIEW,
    &ATMOSPHERE_AERIAL,
    &ATMOSPHERE_IRRADIANCE,
    &ATMOSPHERE_SKY_CUBE,
    &AERIAL_PERSPECTIVE_FRAG,
    &CLOUD_NOISE,
    &CLOUD_MARCH,
    &CLOUD_PANORAMA,
    &CLOUD_SHADOW,
    &CLOUD_WEATHER,
    &CLOUD_RECONSTRUCT,
    &CLOUD_REFLECT,
    &CLOUD_COMPOSITE_FRAG,
    &AUTO_EXPOSURE_BUILD,
    &AUTO_EXPOSURE_AVERAGE,
    &SHADOW_RECEIVERS_REDUCE,
    &SHADOW_RECEIVERS_MERGE,
    &VIEW_SAMPLES,
    &PARTICLE_SIMULATE,
    &PARTICLE_VERT,
    &PARTICLE_FRAG,
    &PARTICLE_LIT_VERT,
    &PARTICLE_LIT_FRAG,
    &DECAL_VERT,
    &DECAL_FRAG,
    &LINE_VERT,
    &LINE_FRAG,
    &TEXT_VERT,
    &TEXT_FRAG,
    &RT_REFLECTIONS_CLASSIFY,
    &RT_REFLECTIONS_TRACE,
    &RT_REFLECTIONS_TRACE_TEXTURED,
    &GLASS_VERT,
    &GLASS_FRAG,
    &GLASS_FRAG_RT,
    &GLASS_FRAG_RT_TEXTURED,
    &GLASS_REFLECTION_FRAG,
    &GLASS_REFLECTION_FRAG_TEXTURED,
    &GLASS_MESH_VERT,
    &GLASS_MESH_FRAG_RT,
    &GLASS_MESH_FRAG_RT_TEXTURED,
    &GLASS_MESH_REFLECTION_FRAG,
    &GLASS_MESH_REFLECTION_FRAG_TEXTURED,
    &WATER_VERT,
    &WATER_FRAG,
    &WATER_FRAG_RT,
    &WATER_FRAG_RT_TEXTURED,
    &WATER_SEA_VERT,
    &WATER_SEA_FRAG,
    &WATER_SEA_DAYLIGHT_FRAG,
    &WATER_SEA_FRAG_RT,
    &WATER_SEA_DAYLIGHT_FRAG_RT,
    &WATER_SEA_FRAG_RT_TEXTURED,
    &WATER_SEA_DAYLIGHT_FRAG_RT_TEXTURED,
    &WATER_FFT_ROWS,
    &WATER_FFT_COLUMNS,
    &WATER_FFT_COLUMNS_FOAM,
    &WATER_MIP,
    &WATER_WAKE_ROWS,
    &WATER_WAKE_COLUMNS,
    &WATER_WAKE_INVERSE,
    &WATER_WAKE_SHADE,
    &WATER_WAKE_MIP,
    &GRASS_GENERATE,
    &GRASS_BEND,
    &GRASS_SHADOW_VERT,
    &GRASS_PREPASS_VERT,
    &GRASS_PREPASS_FRAG,
    &GRASS_PREPASS_CROSSFADE_FRAG,
    &GRASS_VERT,
    &GRASS_FRAG,
    &GRASS_CROSSFADE_FRAG,
];

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    // A declared program left off `ALL` compiles at renderer init on every host
    // instead of riding the binary, which is what a compiler-free player cannot
    // do. The declarations are read from this file's own text because nothing
    // else distinguishes the two cases.
    #[test]
    fn every_declared_program_is_in_the_table() {
        super::super::declared::assert_table_is_complete(include_str!("shared.rs"));
    }

    // Reading the main pass's depth is what makes a program's assembly depend on
    // the host's sample count, and export ships a variant per sample count for
    // exactly those. A program that gained or lost the dependency
    // silently would leave one MSAA mode compiling at renderer init.
    #[test]
    fn only_the_depth_reading_programs_take_the_sample_count() {
        let mut sampled: Vec<&str> = ALL.iter().filter(|p| p.msaa).map(|p| p.label).collect();
        sampled.sort_unstable();
        assert_eq!(
            sampled,
            [
                "aerial_perspective_frag.hlsl",
                "cloud_composite_frag.hlsl",
                "cloud_march.hlsl",
                "cloud_reconstruct.hlsl",
                "decal_frag.hlsl",
                "fog_frag.hlsl",
                "glass_frag.hlsl",
                "glass_frag_rt.hlsl",
                "glass_frag_rt_textured.hlsl",
                "glass_mesh_frag_rt.hlsl",
                "glass_mesh_frag_rt_textured.hlsl",
                "glass_mesh_reflection_frag.hlsl",
                "glass_mesh_reflection_frag_textured.hlsl",
                "glass_reflection_frag.hlsl",
                "glass_reflection_frag_textured.hlsl",
                "line_frag.hlsl",
                "particle_frag.hlsl",
                "particle_lit_frag.hlsl",
                "water_frag.hlsl",
                "water_frag_rt.hlsl",
                "water_frag_rt_textured.hlsl",
                "water_sea_daylight_frag.hlsl",
                "water_sea_daylight_frag_rt.hlsl",
                "water_sea_daylight_frag_rt_textured.hlsl",
                "water_sea_frag.hlsl",
                "water_sea_frag_rt.hlsl",
                "water_sea_frag_rt_textured.hlsl",
            ]
        );
    }
}
