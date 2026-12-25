// Pins what the settings chain hands the backend across every preset, worlds
// above and below every ceiling, and user overrides on and off. Each case
// digests the resolved settings, the backend's derivations and a preset
// change's re-resolution, so any change fails here by name.

use crate::components::BackgroundOverrides;
use crate::components::{PlanetDetailOverrides, RelevanceOverrides};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::components::{
    AaMode, AmbientOcclusion, AntiAliasing, Bloom, Culling, Display, Exposure, FramePacing,
    GraphicsConfig, IndirectLighting, IndirectTechnique, PassResolution, Reflections, ShadowUpdate,
    Shadows, StreamingConfig, TextureFiltering, UpscaleQuality, UpscalerBackend, Vignette,
    WindowMode,
};
use crate::launch::LaunchRequest;
use crate::render::backend::{GpuProfile, GpuTier};
use crate::render::config::ResolvedGraphics;
use crate::render::output::dlss::DlssPreset;
use crate::settings::quality::{more_aggressive_upscale, resolve_ceiling};
use crate::settings::{
    QualityPreset, ResolvedSettings, SettingsLayers, UserGraphicsSettings, WorldAssets,
    WorldSettings,
};
use concinnity_core::fnv::Fnv1a;

fn ceilings() -> Vec<(String, QualityPreset, GpuTier)> {
    let mut out = Vec::new();
    for tier in [
        GpuTier::Unknown,
        GpuTier::Integrated,
        GpuTier::EntryDiscrete,
        GpuTier::MidDiscrete,
        GpuTier::HighDiscrete,
    ] {
        out.push((format!("auto-{tier:?}"), QualityPreset::Auto, tier));
    }
    for preset in [
        QualityPreset::Low,
        QualityPreset::Medium,
        QualityPreset::High,
        QualityPreset::Ultra,
        QualityPreset::Custom,
    ] {
        out.push((format!("{preset:?}"), preset, GpuTier::Unknown));
    }
    out
}

// Every settings asset a world can declare, so a fixture names only what it
// changes from the defaults.
#[derive(Default)]
struct Declared {
    frame_pacing: FramePacing,
    shadows: Shadows,
    texture_filtering: TextureFiltering,
    ambient_occlusion: AmbientOcclusion,
    reflections: Reflections,
    indirect_lighting: IndirectLighting,
    anti_aliasing: AntiAliasing,
    exposure: Exposure,
    bloom: Bloom,
    vignette: Vignette,
    display: Display,
    culling: Culling,
}

impl Declared {
    // The world setting every field of every section, and `streaming` where
    // given.
    fn world(&self, streaming: Option<&StreamingConfig>) -> WorldSettings {
        let graphics = GraphicsConfig {
            frame_pacing: self.frame_pacing.clone().into(),
            shadows: self.shadows.clone().into(),
            texture_filtering: self.texture_filtering.clone().into(),
            background: BackgroundOverrides::default(),
            ambient_occlusion: self.ambient_occlusion.clone().into(),
            reflections: self.reflections.clone().into(),
            indirect_lighting: self.indirect_lighting.clone().into(),
            anti_aliasing: self.anti_aliasing.clone().into(),
            exposure: self.exposure.clone().into(),
            bloom: self.bloom.clone().into(),
            vignette: self.vignette.clone().into(),
            color_grade: crate::components::ColorGradeOverrides::default(),
            display: self.display.clone().into(),
            culling: self.culling.clone().into(),
            planet_detail: PlanetDetailOverrides::default(),
            relevance: RelevanceOverrides::default(),
        };
        WorldSettings::new(WorldAssets {
            graphics: Some(&graphics),
            streaming,
            ..Default::default()
        })
    }
}

fn worlds() -> Vec<(&'static str, WorldSettings)> {
    let above = Declared {
        frame_pacing: FramePacing {
            frames_in_flight: 3,
            vsync: true,
            fps_cap: 0,
        },
        shadows: Shadows {
            map_size: 8192,
            update: ShadowUpdate::EveryFrame,
            distance: 500,
            far_distance: 6000,
            cascades: 4,
        },
        texture_filtering: TextureFiltering { anisotropy: 16 },
        ambient_occlusion: AmbientOcclusion {
            enabled: true,
            ..Default::default()
        },
        reflections: Reflections {
            screen_space: true,
            ray_traced: true,
            ray_traced_shadows: true,
            ray_traced_resolution: PassResolution::Full,
            blur_resolution: PassResolution::Full,
            ..Default::default()
        },
        indirect_lighting: IndirectLighting {
            technique: IndirectTechnique::Ssgi,
            ssgi_resolution: PassResolution::Full,
            ssgi_rays: 4,
            ..Default::default()
        },
        anti_aliasing: AntiAliasing {
            mode: AaMode::Taa,
            upscaling: true,
            upscale_quality: UpscaleQuality::Quality,
            upscaler: UpscalerBackend::Dlss,
        },
        exposure: Exposure {
            auto: true,
            ..Default::default()
        },
        display: Display {
            hdr: true,
            pq: true,
        },
        culling: Culling {
            two_pass_occlusion: true,
        },
        ..Default::default()
    };
    let below = Declared {
        frame_pacing: FramePacing {
            frames_in_flight: 1,
            ..Default::default()
        },
        shadows: Shadows {
            map_size: 512,
            update: ShadowUpdate::Hybrid,
            distance: 10,
            far_distance: 0,
            cascades: 1,
        },
        texture_filtering: TextureFiltering { anisotropy: 1 },
        ambient_occlusion: AmbientOcclusion {
            enabled: false,
            ..Default::default()
        },
        reflections: Reflections {
            screen_space: false,
            ray_traced: false,
            ray_traced_shadows: false,
            ray_traced_resolution: PassResolution::Quarter,
            blur_resolution: PassResolution::Quarter,
            ..Default::default()
        },
        indirect_lighting: IndirectLighting {
            technique: IndirectTechnique::Ibl,
            ssgi_resolution: PassResolution::Quarter,
            ssgi_rays: 1,
            ..Default::default()
        },
        anti_aliasing: AntiAliasing {
            mode: AaMode::Off,
            upscale_quality: UpscaleQuality::UltraPerformance,
            ..Default::default()
        },
        culling: Culling {
            two_pass_occlusion: false,
        },
        ..Default::default()
    };
    let odd = Declared {
        frame_pacing: FramePacing {
            frames_in_flight: 7,
            ..Default::default()
        },
        shadows: Shadows {
            cascades: 9,
            ..Default::default()
        },
        texture_filtering: TextureFiltering { anisotropy: 64 },
        ambient_occlusion: AmbientOcclusion {
            intensity: 9.0,
            ..Default::default()
        },
        reflections: Reflections {
            max_distance: 5000.0,
            ..Default::default()
        },
        indirect_lighting: IndirectLighting {
            ambient_intensity: 40.0,
            ssgi_rays: 9,
            ..Default::default()
        },
        exposure: Exposure {
            ev: 30.0,
            auto: true,
            auto_min_ev: 30.0,
            auto_max_ev: -30.0,
            ..Default::default()
        },
        bloom: Bloom {
            intensity: -1.0,
            ..Default::default()
        },
        vignette: Vignette { strength: 3.0 },
        ..Default::default()
    };
    let streaming = StreamingConfig::default();
    vec![
        ("bare", WorldSettings::default()),
        ("defaults", Declared::default().world(Some(&streaming))),
        ("above", above.world(Some(&streaming))),
        ("below", below.world(None)),
        ("odd", odd.world(None)),
    ]
}

fn users() -> Vec<(&'static str, UserGraphicsSettings)> {
    let every = UserGraphicsSettings {
        graphics_quality: Some(QualityPreset::Custom),
        customized_from: None,
        vsync: Some(true),
        fps_cap: Some(60),
        perf_stats: Some(false),
        show_fps: Some(false),
        show_vram: Some(true),
        window_mode: Some(WindowMode::Borderless),
        resolution: Some([1920, 1080, 60]),
        graphics_api: Some(concinnity_core::platform::Platform::Vulkan),
        graphics_api_trial: Some(crate::settings::GraphicsApiTrial::Untried),
        render_scale: Some(UpscaleQuality::Balanced),
        upscale_backend: Some(UpscalerBackend::Fsr3),
        dlss_preset: Some(DlssPreset::K),
        exposure: Some(1.5),
        bloom_intensity: Some(1.2),
        bloom_threshold: Some(2.0),
        bloom_knee: Some(0.25),
        vignette: Some(0.4),
        lut_strength: Some(0.5),
        ambient_intensity: Some(2.0),
        fov: Some(90.0),
        aa_mode: Some(AaMode::Taa),
        ssao: Some(true),
        ssr: Some(true),
        ray_traced_reflections: Some(true),
        rt_reflection_shadows: Some(false),
        ssgi: Some(true),
        auto_exposure: Some(false),
        ssgi_resolution: Some(PassResolution::Full),
        ssgi_rays: Some(4),
        reflection_blur_resolution: Some(PassResolution::Full),
        rt_reflection_resolution: Some(PassResolution::Half),
        ssao_radius: Some(1.5),
        ssao_intensity: Some(2.0),
        ssr_intensity: Some(0.4),
        ssr_max_distance: Some(120.0),
        ssgi_intensity: Some(1.5),
        ssgi_max_distance: Some(20.0),
        auto_exposure_min_ev: Some(-4.0),
        auto_exposure_max_ev: Some(12.0),
        auto_exposure_speed: Some(3.0),
        shadow_map_size: Some(2048),
        shadow_update: Some(ShadowUpdate::EveryFrame),
        shadow_cascades: Some(3),
        anisotropy: Some(8),
        temporal_upscaling: Some(true),
        hdr_display: Some(false),
        hdr_pq: Some(true),
        frames_in_flight: Some(9),
        occlusion_two_pass: Some(true),
        texture_cap: Some(512),
        texture_budget: Some(8),
    };
    let off = UserGraphicsSettings {
        aa_mode: Some(AaMode::Off),
        ssao: Some(false),
        ssr: Some(false),
        ray_traced_reflections: Some(false),
        ssgi: Some(false),
        auto_exposure: Some(true),
        shadow_map_size: Some(0),
        exposure: Some(-40.0),
        ssao_radius: Some(0.0),
        frames_in_flight: Some(0),
        ..Default::default()
    };
    vec![
        ("none", UserGraphicsSettings::default()),
        ("every", every),
        ("off", off),
    ]
}

// Everything the settings chain resolved, field by field.
fn resolved_text(r: &ResolvedSettings) -> String {
    format!("{r:#?}")
}

// What the backend derives from the resolved settings at init.
fn backend_text(g: &ResolvedGraphics, launch: &LaunchRequest) -> String {
    format!(
        "{:#?}",
        (
            (g.post_process(), g.taa(), g.hdr_samples()),
            (g.ssao(), g.ssr(), g.ssgi(), g.rt_reflections()),
            (
                launch.resolve_rt_dynamic(),
                launch.resolve_rt_skinned_geometry(),
                g.reflection_blur_scale()
            ),
            (g.auto_exposure(), g.auto_exposure_bias_ev()),
            (
                g.upscaler_scale(),
                g.shadow_cadence(),
                g.ambient_intensity()
            ),
        )
    )
}

// What a live quality rebuild reads.
fn quality_text(g: &ResolvedGraphics) -> String {
    format!(
        "{:#?}",
        (
            g.taa(),
            g.ssao(),
            g.ssr(),
            g.rt_reflections(),
            g.ssgi(),
            g.reflection_blur_scale(),
            g.auto_exposure(),
            g.auto_exposure_bias_ev(),
        )
    )
}

// The user's choices after a preset change: every preset-governed override
// cleared, the way the settings menu clears them.
fn preset_cleared(user: &UserGraphicsSettings) -> UserGraphicsSettings {
    use crate::settings::rows::{QUALITY_CYCLES, QUALITY_TOGGLES};
    let mut user = user.clone();
    for row in &QUALITY_TOGGLES {
        *(row.persisted.get_mut)(&mut user) = None;
    }
    for row in &QUALITY_CYCLES {
        (row.clear)(&mut user);
    }
    user.shadow_map_size = None;
    user.shadow_update = None;
    user.shadow_cascades = None;
    user.anisotropy = None;
    user.render_scale = None;
    user
}

fn case_text(
    world_name: &str,
    world: &WorldSettings,
    user: &UserGraphicsSettings,
    preset: QualityPreset,
    tier: GpuTier,
) -> String {
    let profile = GpuProfile {
        tier,
        ..GpuProfile::UNKNOWN
    };
    let ceiling = resolve_ceiling(preset, &profile);
    let launch = LaunchRequest {
        args: crate::launch::LaunchArgs {
            dlss_preset: Some(DlssPreset::M),
            ..crate::launch::LaunchArgs::NONE
        },
        ..LaunchRequest::default()
    };
    // The settings state as init leaves it, then a preset change.
    let session = launch.session_overrides();
    let layers = |user| SettingsLayers {
        session: Some(&session),
        ..SettingsLayers::new(world, &ceiling, user)
    };
    let resolved = layers(user).resolve();

    let cleared = preset_cleared(user);
    let mut after_preset = resolved.clone();
    after_preset.set_quality(&layers(&cleared).resolve_quality());
    if world_name == "bare" {
        let g = &resolved.graphics;
        // TAA at a preset that renders natively takes the native scale.
        let native_taa = user.temporal_upscaling.is_none() && g.anti_aliasing.mode == AaMode::Taa;
        let render_scale = user.render_scale.unwrap_or_else(|| {
            if native_taa {
                UpscaleQuality::Native
            } else {
                more_aggressive_upscale(UpscaleQuality::default(), ceiling.min_upscale)
            }
        });
        assert_eq!(g.anti_aliasing.upscale_quality, render_scale);
        let two_pass = user.occlusion_two_pass.unwrap_or(true);
        assert_eq!(g.culling.two_pass_occlusion, two_pass);
        assert_eq!(after_preset.graphics.culling.two_pass_occlusion, two_pass);
    }
    format!(
        "{}\n{}\n{}\n{}",
        resolved_text(&resolved),
        backend_text(&resolved.graphics, &launch),
        quality_text(&resolved.graphics),
        resolved_text(&after_preset),
    )
}

// Every case's name, text and digest.
fn cases() -> Vec<(String, String, u64)> {
    let mut out = Vec::new();
    for (world_name, world) in worlds() {
        for (user_name, user) in users() {
            for (ceiling_name, preset, tier) in ceilings() {
                let text = case_text(world_name, &world, &user, preset, tier);
                let digest = Fnv1a::of(text.as_bytes());
                out.push((
                    format!("{world_name}/{user_name}/{ceiling_name}"),
                    text,
                    digest,
                ));
            }
        }
    }
    out
}

// Every case's digest as the settings chain resolves it.
const EXPECTED: &[(&str, u64)] = &[
    ("bare/none/auto-Unknown", 0x3052_8f38_73a4_5a08),
    ("bare/none/auto-Integrated", 0x909f_b5df_8393_dfe4),
    ("bare/none/auto-EntryDiscrete", 0x3052_8f38_73a4_5a08),
    ("bare/none/auto-MidDiscrete", 0x1042_1c41_86ca_fd49),
    ("bare/none/auto-HighDiscrete", 0x7829_3c36_0d1c_23e5),
    ("bare/none/Low", 0x909f_b5df_8393_dfe4),
    ("bare/none/Medium", 0x3052_8f38_73a4_5a08),
    ("bare/none/High", 0x1042_1c41_86ca_fd49),
    ("bare/none/Ultra", 0x7829_3c36_0d1c_23e5),
    ("bare/none/Custom", 0x33f4_31fd_e940_8cd8),
    ("bare/every/auto-Unknown", 0x376e_5282_f09d_1cb2),
    ("bare/every/auto-Integrated", 0x91fc_f5ad_694f_eecd),
    ("bare/every/auto-EntryDiscrete", 0x376e_5282_f09d_1cb2),
    ("bare/every/auto-MidDiscrete", 0x27e1_23d5_6f3e_f487),
    ("bare/every/auto-HighDiscrete", 0xdc8f_0f72_cc04_2082),
    ("bare/every/Low", 0x91fc_f5ad_694f_eecd),
    ("bare/every/Medium", 0x376e_5282_f09d_1cb2),
    ("bare/every/High", 0x27e1_23d5_6f3e_f487),
    ("bare/every/Ultra", 0xdc8f_0f72_cc04_2082),
    ("bare/every/Custom", 0xd293_284c_2c1b_9c13),
    ("bare/off/auto-Unknown", 0x9460_24b7_cecd_9d83),
    ("bare/off/auto-Integrated", 0xe73d_ccce_e248_60b8),
    ("bare/off/auto-EntryDiscrete", 0x9460_24b7_cecd_9d83),
    ("bare/off/auto-MidDiscrete", 0x0fe6_6005_15b7_afaa),
    ("bare/off/auto-HighDiscrete", 0xfb1d_dfee_99eb_5dfd),
    ("bare/off/Low", 0xe73d_ccce_e248_60b8),
    ("bare/off/Medium", 0x9460_24b7_cecd_9d83),
    ("bare/off/High", 0x0fe6_6005_15b7_afaa),
    ("bare/off/Ultra", 0xfb1d_dfee_99eb_5dfd),
    ("bare/off/Custom", 0x1b2f_6ec9_3a3f_ca6a),
    ("defaults/none/auto-Unknown", 0xf63e_fea1_a2aa_a628),
    ("defaults/none/auto-Integrated", 0x909f_b5df_8393_dfe4),
    ("defaults/none/auto-EntryDiscrete", 0xf63e_fea1_a2aa_a628),
    ("defaults/none/auto-MidDiscrete", 0x7338_631d_9bb4_ff3f),
    ("defaults/none/auto-HighDiscrete", 0x797e_1ecd_1b75_2f83),
    ("defaults/none/Low", 0x909f_b5df_8393_dfe4),
    ("defaults/none/Medium", 0xf63e_fea1_a2aa_a628),
    ("defaults/none/High", 0x7338_631d_9bb4_ff3f),
    ("defaults/none/Ultra", 0x797e_1ecd_1b75_2f83),
    ("defaults/none/Custom", 0x7c05_4708_a56e_67d2),
    ("defaults/every/auto-Unknown", 0xbb68_49c4_e676_a69e),
    ("defaults/every/auto-Integrated", 0xd281_1cc2_4c90_e59b),
    ("defaults/every/auto-EntryDiscrete", 0xbb68_49c4_e676_a69e),
    ("defaults/every/auto-MidDiscrete", 0x513f_d4ca_4eb7_c297),
    ("defaults/every/auto-HighDiscrete", 0x8d01_7d03_9fe0_cf7a),
    ("defaults/every/Low", 0xd281_1cc2_4c90_e59b),
    ("defaults/every/Medium", 0xbb68_49c4_e676_a69e),
    ("defaults/every/High", 0x513f_d4ca_4eb7_c297),
    ("defaults/every/Ultra", 0x8d01_7d03_9fe0_cf7a),
    ("defaults/every/Custom", 0x88e9_8503_e4cb_56b3),
    ("defaults/off/auto-Unknown", 0x0c27_1873_ba0c_d7a5),
    ("defaults/off/auto-Integrated", 0xe73d_ccce_e248_60b8),
    ("defaults/off/auto-EntryDiscrete", 0x0c27_1873_ba0c_d7a5),
    ("defaults/off/auto-MidDiscrete", 0xb344_0379_b0c2_b52f),
    ("defaults/off/auto-HighDiscrete", 0xc356_4c85_1535_4762),
    ("defaults/off/Low", 0xe73d_ccce_e248_60b8),
    ("defaults/off/Medium", 0x0c27_1873_ba0c_d7a5),
    ("defaults/off/High", 0xb344_0379_b0c2_b52f),
    ("defaults/off/Ultra", 0xc356_4c85_1535_4762),
    ("defaults/off/Custom", 0x78c4_1822_1966_4e11),
    ("above/none/auto-Unknown", 0x1a30_e4ee_331c_13f2),
    ("above/none/auto-Integrated", 0xf72f_f5a8_4759_ea8d),
    ("above/none/auto-EntryDiscrete", 0x1a30_e4ee_331c_13f2),
    ("above/none/auto-MidDiscrete", 0x3aa3_bee7_4d13_8916),
    ("above/none/auto-HighDiscrete", 0x9e86_6d65_eb4c_2b56),
    ("above/none/Low", 0xf72f_f5a8_4759_ea8d),
    ("above/none/Medium", 0x1a30_e4ee_331c_13f2),
    ("above/none/High", 0x3aa3_bee7_4d13_8916),
    ("above/none/Ultra", 0x9e86_6d65_eb4c_2b56),
    ("above/none/Custom", 0x5d0b_fe46_060e_421d),
    ("above/every/auto-Unknown", 0xcf62_a7bc_eb74_43a2),
    ("above/every/auto-Integrated", 0x74cb_57da_4395_0f79),
    ("above/every/auto-EntryDiscrete", 0xcf62_a7bc_eb74_43a2),
    ("above/every/auto-MidDiscrete", 0x8315_1b6a_81e1_ee87),
    ("above/every/auto-HighDiscrete", 0xcba4_3769_e5ad_e2a9),
    ("above/every/Low", 0x74cb_57da_4395_0f79),
    ("above/every/Medium", 0xcf62_a7bc_eb74_43a2),
    ("above/every/High", 0x8315_1b6a_81e1_ee87),
    ("above/every/Ultra", 0xcba4_3769_e5ad_e2a9),
    ("above/every/Custom", 0x26fe_6f30_150f_1e62),
    ("above/off/auto-Unknown", 0xa46d_c21d_fbab_61c6),
    ("above/off/auto-Integrated", 0x221a_89f6_78f4_f19e),
    ("above/off/auto-EntryDiscrete", 0xa46d_c21d_fbab_61c6),
    ("above/off/auto-MidDiscrete", 0x65d5_dbd3_9076_6d87),
    ("above/off/auto-HighDiscrete", 0xc64d_2f67_2d8b_f413),
    ("above/off/Low", 0x221a_89f6_78f4_f19e),
    ("above/off/Medium", 0xa46d_c21d_fbab_61c6),
    ("above/off/High", 0x65d5_dbd3_9076_6d87),
    ("above/off/Ultra", 0xc64d_2f67_2d8b_f413),
    ("above/off/Custom", 0x051f_64ab_407c_554e),
    ("below/none/auto-Unknown", 0x8d3e_09c0_5110_4968),
    ("below/none/auto-Integrated", 0xaf96_3288_06ec_7be9),
    ("below/none/auto-EntryDiscrete", 0x8d3e_09c0_5110_4968),
    ("below/none/auto-MidDiscrete", 0x98c2_b21c_019e_9e0b),
    ("below/none/auto-HighDiscrete", 0xf210_a90f_5ba0_86f5),
    ("below/none/Low", 0xaf96_3288_06ec_7be9),
    ("below/none/Medium", 0x8d3e_09c0_5110_4968),
    ("below/none/High", 0x98c2_b21c_019e_9e0b),
    ("below/none/Ultra", 0xf210_a90f_5ba0_86f5),
    ("below/none/Custom", 0x8d55_4a6c_527a_88c4),
    ("below/every/auto-Unknown", 0xc8d1_855a_c9f2_4d5f),
    ("below/every/auto-Integrated", 0xedc2_7a15_dab6_ebec),
    ("below/every/auto-EntryDiscrete", 0xc8d1_855a_c9f2_4d5f),
    ("below/every/auto-MidDiscrete", 0x7efd_71be_cd2c_a88c),
    ("below/every/auto-HighDiscrete", 0x1024_052f_2e07_79be),
    ("below/every/Low", 0xedc2_7a15_dab6_ebec),
    ("below/every/Medium", 0xc8d1_855a_c9f2_4d5f),
    ("below/every/High", 0x7efd_71be_cd2c_a88c),
    ("below/every/Ultra", 0x1024_052f_2e07_79be),
    ("below/every/Custom", 0xb46d_1ac5_3abd_582f),
    ("below/off/auto-Unknown", 0x3efd_81cc_8055_8d75),
    ("below/off/auto-Integrated", 0x34b6_1357_f86d_3a72),
    ("below/off/auto-EntryDiscrete", 0x3efd_81cc_8055_8d75),
    ("below/off/auto-MidDiscrete", 0x413b_2059_5e98_6252),
    ("below/off/auto-HighDiscrete", 0x346a_00ca_7115_48cc),
    ("below/off/Low", 0x34b6_1357_f86d_3a72),
    ("below/off/Medium", 0x3efd_81cc_8055_8d75),
    ("below/off/High", 0x413b_2059_5e98_6252),
    ("below/off/Ultra", 0x346a_00ca_7115_48cc),
    ("below/off/Custom", 0xc305_5b78_d47e_1d9f),
    ("odd/none/auto-Unknown", 0xa246_b372_429a_c851),
    ("odd/none/auto-Integrated", 0xd11d_57a9_bd1b_7b5d),
    ("odd/none/auto-EntryDiscrete", 0xa246_b372_429a_c851),
    ("odd/none/auto-MidDiscrete", 0xc61e_7538_3871_a608),
    ("odd/none/auto-HighDiscrete", 0xc43d_8997_6aad_40dc),
    ("odd/none/Low", 0xd11d_57a9_bd1b_7b5d),
    ("odd/none/Medium", 0xa246_b372_429a_c851),
    ("odd/none/High", 0xc61e_7538_3871_a608),
    ("odd/none/Ultra", 0xc43d_8997_6aad_40dc),
    ("odd/none/Custom", 0xae6a_7ab9_e52b_99bf),
    ("odd/every/auto-Unknown", 0x4c52_3e6b_c3d1_6c2d),
    ("odd/every/auto-Integrated", 0x382c_c7b5_f8db_f4d6),
    ("odd/every/auto-EntryDiscrete", 0x4c52_3e6b_c3d1_6c2d),
    ("odd/every/auto-MidDiscrete", 0x2260_e399_bb29_34f0),
    ("odd/every/auto-HighDiscrete", 0xfae3_0742_e4cc_c963),
    ("odd/every/Low", 0x382c_c7b5_f8db_f4d6),
    ("odd/every/Medium", 0x4c52_3e6b_c3d1_6c2d),
    ("odd/every/High", 0x2260_e399_bb29_34f0),
    ("odd/every/Ultra", 0xfae3_0742_e4cc_c963),
    ("odd/every/Custom", 0xeb91_33ea_93b7_aaf0),
    ("odd/off/auto-Unknown", 0x2980_6571_ab9c_07e9),
    ("odd/off/auto-Integrated", 0xbeba_af13_3d8b_a05e),
    ("odd/off/auto-EntryDiscrete", 0x2980_6571_ab9c_07e9),
    ("odd/off/auto-MidDiscrete", 0x7832_1bcf_8cd8_2d77),
    ("odd/off/auto-HighDiscrete", 0x20d3_7fe3_35b4_3cd4),
    ("odd/off/Low", 0xbeba_af13_3d8b_a05e),
    ("odd/off/Medium", 0x2980_6571_ab9c_07e9),
    ("odd/off/High", 0x7832_1bcf_8cd8_2d77),
    ("odd/off/Ultra", 0x20d3_7fe3_35b4_3cd4),
    ("odd/off/Custom", 0x386d_7e07_2e5a_c6d3),
];

#[test]
fn the_settings_chain_resolves_every_case_as_pinned() {
    let actual = cases();
    assert_eq!(actual.len(), EXPECTED.len());
    let mut changed = String::new();
    let mut listing = String::new();
    for ((name, text, digest), (expected_name, expected)) in actual.iter().zip(EXPECTED) {
        assert_eq!(name, expected_name, "the case matrix changed order");
        writeln!(listing, "    (\"{name}\", 0x{digest:016x}),").unwrap();
        if digest != expected {
            writeln!(changed, "{name} now resolves to:\n{text}\n").unwrap();
        }
    }
    assert!(
        changed.is_empty(),
        "the resolved settings changed:\n{changed}\nre-pinned digests:\n{listing}"
    );
}

// What a `bare` case resolves for render scale and two-pass occlusion,
// written out from the rules.
#[test]
fn a_bare_world_resolves_to_the_section_defaults() {
    let third = 2.0 / 3.0;
    let expected = |user: &str, ceiling: &str| -> (f32, bool) {
        if user == "every" {
            return (0.587, true);
        }
        let fxaa_tier = matches!(ceiling, "Low" | "auto-Integrated");
        if user == "none" && !fxaa_tier {
            return (1.0, true);
        }
        let scale = match ceiling {
            "Low" | "auto-Integrated" => 0.5,
            "Medium" | "auto-Unknown" | "auto-EntryDiscrete" => 0.587,
            _ => third,
        };
        (scale, true)
    };
    let bare = WorldSettings::default();
    for (user_name, user) in users() {
        for (ceiling_name, preset, tier) in ceilings() {
            let profile = GpuProfile {
                tier,
                ..GpuProfile::UNKNOWN
            };
            let ceiling = resolve_ceiling(preset, &profile);
            let graphics = SettingsLayers::new(&bare, &ceiling, &user)
                .resolve()
                .graphics;
            let (scale, two_pass) = expected(user_name, &ceiling_name);
            let case = format!("{user_name}/{ceiling_name}");
            assert_eq!(
                graphics.anti_aliasing.upscale_quality.scale(),
                scale,
                "{case}"
            );
            assert_eq!(graphics.culling.two_pass_occlusion, two_pass, "{case}");
        }
    }
}

// Absent sections and sections setting every field to its default resolve to
// the same text; `every` differs only through the `StreamingConfig` the
// `defaults` world declares.
#[test]
fn a_bare_world_resolves_like_every_field_set_to_its_default() {
    let bare = WorldSettings::default();
    let mut defaults = Declared::default().world(Some(&StreamingConfig::default()));
    // Leaving upscaling unset hands it to the preset, which an explicit
    // `false` refuses, so only its value is a default.
    defaults.upscaling = None;
    for (user_name, user) in users() {
        if user_name == "every" {
            continue;
        }
        for (ceiling_name, preset, tier) in ceilings() {
            assert_eq!(
                case_text("", &bare, &user, preset, tier),
                case_text("", &defaults, &user, preset, tier),
                "{user_name}/{ceiling_name}"
            );
        }
    }
}

// The exposure slider sets the resolved EV, which auto-exposure takes as its
// bias, and auto-exposure meters for the display the user resolved.
#[test]
fn user_overrides_reach_the_exposure_bias_and_metering() {
    use crate::gfx::auto_exposure::EV_LIMIT;
    for (world_name, world) in worlds() {
        for (user_name, user) in users() {
            let ceiling = crate::settings::QualityCeiling::NONE;
            let g = SettingsLayers::new(&world, &ceiling, &user)
                .resolve()
                .graphics;
            let w = &world.graphics;
            let case = format!("{world_name}/{user_name}");
            let ev = user
                .exposure
                .map_or(w.exposure.ev, |v| v.clamp(-EV_LIMIT, EV_LIMIT));
            assert_eq!(g.auto_exposure_bias_ev(), ev, "{case}");
            let hdr = user.hdr_display.unwrap_or(w.display.hdr);
            assert_eq!(g.auto_exposure(), g.exposure.auto_settings(hdr), "{case}");
        }
    }
}
