//! The engine programs as WGSL. [`TABLE`] is what the WebGPU backend compiles
//! and an export ships: the programs a frame with no scene draws, the text
//! overlay and the composite onto the canvas, and the scene's GPU culls, main
//! pass, shadow maps, light binning, environment sky and Hi-Z pyramid.
//! [`SCENE`] is the scene programs that compile to WGSL a browser accepts.
//!
//! The backend's programs compile ahead of time through the shipped shader
//! plan, since a browser compiles only WGSL. The sources' default branches are the ones WebGPU takes:
//! it binds through the `[[vk::binding]]` annotations the SPIR-V carries, and
//! its clip space puts +1 at the top of the screen, as Metal and DirectX do.
//! A program's push constants become a uniform buffer in group 3 on the WGSL
//! leg (see `CN_PUSH_CONSTANT`), since a browser accepts immediates only behind a
//! feature.

use super::{ShaderProgram, Table, commands, hiz_chain, shared};

static PROGRAMS: &[&ShaderProgram] = &[
    &shared::FULLSCREEN_VERT,
    &shared::COMPOSITE_FRAG,
    &shared::TEXT_VERT,
    &shared::TEXT_FRAG,
    &shared::CULL_EARLY,
    &shared::CULL_SHADOW,
    &shared::CULL_SCAN,
    &commands::CULL_SCATTER,
    &shared::MAIN_BINDLESS_VERT,
    &shared::MAIN_BINDLESS_FRAG,
    &shared::SHADOW_VERT_BINDLESS,
    &shared::LIGHT_CULL,
    &shared::SKY_VERT,
    &shared::SKY_FRAG,
    &hiz_chain::HIZ_INIT_SINGLE,
    &hiz_chain::HIZ_DOWNSAMPLE,
];

/// Everything the WebGPU backend compiles.
pub static TABLE: Table = Table {
    programs: &[PROGRAMS],
    msaa: &[false],
};

// The scene programs that compile to WGSL a browser accepts: every engine
// program but those the tests list as not compiling to it.
static SCENE_PROGRAMS: &[&ShaderProgram] = &[
    &shared::MAIN_BINDLESS_CANOPY_FRAG,
    &shared::MAIN_BINDLESS_CANOPY_DAYLIGHT_FRAG,
    &shared::MAIN_BINDLESS_GROUND_FRAG,
    &shared::MAIN_BINDLESS_GROUND_DAYLIGHT_FRAG,
    &shared::MAIN_PREPASS_VERT,
    &shared::MAIN_PREPASS_FRAG,
    &shared::CULL_LATE,
    &shared::MODEL_HISTORY,
    &shared::RT_SKIN,
    &shared::PROBE_MIP0,
    &shared::PROBE_DOWNSAMPLE,
    &shared::PROBE_GGX,
    &shared::GBUFFER_SKY_VERT,
    &shared::GBUFFER_SKY_FRAG,
    &shared::SKY_ATMOSPHERE_FRAG,
    &shared::TAA_FRAG,
    &shared::BLOOM_PREFILTER,
    &shared::BLOOM_DOWNSAMPLE,
    &shared::BLOOM_UPSAMPLE,
    &shared::SSAO_DEPTH,
    &shared::SSAO_KERNEL,
    &shared::SSAO_BLUR,
    &shared::SSR_RESOLVE,
    &shared::SSGI_DEPTH,
    &shared::SSGI_REDUCE,
    &shared::SSGI_AGE,
    &shared::SSGI_TRACE,
    &shared::SSGI_ACCUMULATE,
    &shared::SSGI_RESOLVE,
    &shared::DISOCCLUSION_MARK,
    &shared::MOTION_SNAPSHOT,
    &shared::REFLECTION_SURFACE,
    &shared::REFLECTION_TEMPORAL,
    &shared::REFLECTION_GLASS,
    &shared::REFLECTION_BLUR,
    &shared::REFLECTION_COMPOSITE,
    &shared::FOG_FROXEL,
    &shared::FOG_FRAG,
    &shared::ATMOSPHERE_TRANSMITTANCE,
    &shared::ATMOSPHERE_MULTISCATTER,
    &shared::ATMOSPHERE_SKY_VIEW,
    &shared::ATMOSPHERE_AERIAL,
    &shared::ATMOSPHERE_IRRADIANCE,
    &shared::ATMOSPHERE_SKY_CUBE,
    &shared::AERIAL_PERSPECTIVE_FRAG,
    &shared::CLOUD_NOISE,
    &shared::CLOUD_MARCH,
    &shared::CLOUD_PANORAMA,
    &shared::CLOUD_SHADOW,
    &shared::CLOUD_WEATHER,
    &shared::CLOUD_RECONSTRUCT,
    &shared::CLOUD_REFLECT,
    &shared::CLOUD_COMPOSITE_FRAG,
    &shared::AUTO_EXPOSURE_BUILD,
    &shared::AUTO_EXPOSURE_AVERAGE,
    &shared::SHADOW_RECEIVERS_REDUCE,
    &shared::SHADOW_RECEIVERS_MERGE,
    &shared::VIEW_SAMPLES,
    &shared::PARTICLE_SIMULATE,
    &shared::PARTICLE_VERT,
    &shared::PARTICLE_FRAG,
    &shared::PARTICLE_LIT_VERT,
    &shared::PARTICLE_LIT_FRAG,
    &shared::DECAL_VERT,
    &shared::DECAL_FRAG,
    &shared::LINE_VERT,
    &shared::LINE_FRAG,
    &shared::RT_REFLECTIONS_CLASSIFY,
    &shared::GLASS_VERT,
    &shared::GLASS_FRAG,
    &shared::GLASS_MESH_VERT,
    &shared::WATER_VERT,
    &shared::WATER_FRAG,
    &shared::WATER_SEA_VERT,
    &shared::WATER_SEA_FRAG,
    &shared::WATER_SEA_DAYLIGHT_FRAG,
    &shared::WATER_FFT_ROWS,
    &shared::WATER_FFT_COLUMNS,
    &shared::WATER_FFT_COLUMNS_FOAM,
    &shared::WATER_MIP,
    &shared::WATER_WAKE_ROWS,
    &shared::WATER_WAKE_COLUMNS,
    &shared::WATER_WAKE_INVERSE,
    &shared::WATER_WAKE_SHADE,
    &shared::WATER_WAKE_MIP,
];

/// The scene programs that compile to WGSL, at both main-pass sample counts.
pub static SCENE: Table = Table {
    programs: &[SCENE_PROGRAMS],
    msaa: &[false, true],
};

#[cfg(test)]
mod tests {
    use super::super::{ENGINE, spd};
    use super::*;

    // The engine programs that do not compile to WGSL: those that trace rays,
    // which the web has no ray queries for, the single-dispatch Hi-Z builds,
    // which write more storage textures than a stage may bind, and the grass,
    // whose shadow stage Tint cannot translate and which the web does not draw.
    static WITHOUT_WGSL: &[&ShaderProgram] = &[
        &spd::HIZ_SPD_MSAA,
        &spd::HIZ_SPD_SINGLE,
        &spd::HIZ_SPD_TAIL,
        &shared::RT_REFLECTIONS_TRACE,
        &shared::RT_REFLECTIONS_TRACE_TEXTURED,
        &shared::GLASS_FRAG_RT,
        &shared::GLASS_FRAG_RT_TEXTURED,
        &shared::GLASS_REFLECTION_FRAG,
        &shared::GLASS_REFLECTION_FRAG_TEXTURED,
        &shared::GLASS_MESH_FRAG_RT,
        &shared::GLASS_MESH_FRAG_RT_TEXTURED,
        &shared::GLASS_MESH_REFLECTION_FRAG,
        &shared::GLASS_MESH_REFLECTION_FRAG_TEXTURED,
        &shared::WATER_FRAG_RT,
        &shared::WATER_FRAG_RT_TEXTURED,
        &shared::WATER_SEA_FRAG_RT,
        &shared::WATER_SEA_DAYLIGHT_FRAG_RT,
        &shared::WATER_SEA_FRAG_RT_TEXTURED,
        &shared::WATER_SEA_DAYLIGHT_FRAG_RT_TEXTURED,
        &shared::GRASS_GENERATE,
        &shared::GRASS_BEND,
        &shared::GRASS_SHADOW_VERT,
        &shared::GRASS_PREPASS_VERT,
        &shared::GRASS_PREPASS_FRAG,
        &shared::GRASS_PREPASS_CROSSFADE_FRAG,
        &shared::GRASS_VERT,
        &shared::GRASS_FRAG,
        &shared::GRASS_CROSSFADE_FRAG,
    ];

    // Every engine program is in exactly one of the web's tables or the list
    // of those without WGSL, so a new program is never left out of the WGSL
    // checks unnoticed.
    #[test]
    fn every_program_is_compiled_for_the_web_or_listed_as_not() {
        let listed = |program: &ShaderProgram| {
            TABLE
                .programs()
                .chain(SCENE.programs())
                .chain(WITHOUT_WGSL.iter().copied())
                .filter(|row| core::ptr::eq(*row, program))
                .count()
        };
        for program in ENGINE.iter().flat_map(|programs| programs.iter().copied()) {
            assert_eq!(listed(program), 1, "{}", program.label);
        }
    }
}
