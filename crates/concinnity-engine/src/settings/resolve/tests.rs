use super::*;
use crate::components::{
    AaMode, AmbientOcclusion, AmbientOcclusionOverrides, AntiAliasing, AntiAliasingOverrides,
    Bloom, Culling, Display, DisplayOverrides, Exposure, FramePacing, FramePacingOverrides,
    IndirectLighting, IndirectTechnique, PassResolution, Reflections, ReflectionsOverrides,
    RelevanceOverrides, ShadowUpdate, Shadows, ShadowsOverrides, TextureFiltering,
    TextureFilteringOverrides, UpscaleQuality, Vignette,
};
use crate::ecs::World;
use crate::ecs::asset_fields::ApplyClass;
use crate::render::backend::{GpuProfile, GpuTier};
use crate::render::output::dlss::DlssPreset;
use crate::settings::quality::{QualityPreset, resolve_ceiling, scale_shadow_reach};
use alloc::vec::Vec;

fn ceiling_for(preset: QualityPreset, tier: GpuTier) -> QualityCeiling {
    resolve_ceiling(
        preset,
        &GpuProfile {
            tier,
            ..GpuProfile::UNKNOWN
        },
    )
}

// The schema defaults author the top-tier look, so the ceiling is what
// settles a world that declares none of the settings assets.
#[test]
fn the_low_ceiling_clamps_the_schema_defaults_off() {
    let mut cfg = ResolvedGraphics::default();
    clamp_quality_under_ceiling(
        &mut cfg,
        &UserGraphicsSettings::default(),
        &ceiling_for(QualityPreset::Low, GpuTier::Integrated),
    );
    assert!(!cfg.ambient_occlusion.enabled);
    assert!(!cfg.reflections.screen_space);
    assert!(!cfg.reflections.ray_traced);
    assert_eq!(cfg.indirect_lighting.technique, IndirectTechnique::Ibl);
    assert_eq!(cfg.anti_aliasing.mode, AaMode::Fxaa);
}

#[test]
fn the_top_ceiling_leaves_the_schema_defaults_alone() {
    let mut cfg = ResolvedGraphics::default();
    clamp_quality_under_ceiling(
        &mut cfg,
        &UserGraphicsSettings::default(),
        &ceiling_for(QualityPreset::Ultra, GpuTier::HighDiscrete),
    );
    assert!(cfg.ambient_occlusion.enabled);
    assert!(cfg.reflections.screen_space);
    assert!(cfg.reflections.ray_traced);
    assert_eq!(cfg.indirect_lighting.technique, IndirectTechnique::Ssgi);
    assert_eq!(cfg.anti_aliasing.mode, AaMode::Taa);
}

// Effects with every quality-governed feature authored off.
fn all_off() -> ResolvedGraphics {
    ResolvedGraphics {
        ambient_occlusion: AmbientOcclusion {
            enabled: false,
            ..Default::default()
        },
        reflections: Reflections {
            screen_space: false,
            ray_traced: false,
            ..Default::default()
        },
        indirect_lighting: IndirectLighting {
            technique: IndirectTechnique::Ibl,
            ..Default::default()
        },
        anti_aliasing: AntiAliasing {
            mode: AaMode::Off,
            ..Default::default()
        },
        ..Default::default()
    }
}

// A ceiling only reduces: what the world turned off stays off at any tier.
#[test]
fn a_ceiling_never_turns_a_feature_back_on() {
    let mut cfg = all_off();
    clamp_quality_under_ceiling(
        &mut cfg,
        &UserGraphicsSettings::default(),
        &ceiling_for(QualityPreset::Ultra, GpuTier::HighDiscrete),
    );
    assert!(!cfg.ambient_occlusion.enabled);
    assert!(!cfg.reflections.screen_space);
    assert!(!cfg.reflections.ray_traced);
    assert_eq!(cfg.indirect_lighting.technique, IndirectTechnique::Ibl);
    assert_eq!(cfg.anti_aliasing.mode, AaMode::Off);
}

// An explicit per-row choice survives a ceiling that would have cleared it.
#[test]
fn a_user_override_wins_over_the_ceiling() {
    let user = UserGraphicsSettings {
        ssao: Some(true),
        aa_mode: Some(AaMode::Taa),
        ..UserGraphicsSettings::default()
    };
    let mut cfg = ResolvedGraphics::default();
    cfg.ambient_occlusion.enabled = false;
    cfg.anti_aliasing.mode = AaMode::Off;
    overlay_quality_overrides(&mut cfg, &user);
    assert!(
        cfg.ambient_occlusion.enabled,
        "the override applies over the world's value"
    );
    clamp_quality_under_ceiling(
        &mut cfg,
        &user,
        &ceiling_for(QualityPreset::Low, GpuTier::Integrated),
    );
    assert!(
        cfg.ambient_occlusion.enabled,
        "the Low ceiling does not clear an explicit choice"
    );
    assert_eq!(cfg.anti_aliasing.mode, AaMode::Taa);
    // A row the user left alone still clamps.
    assert!(!cfg.reflections.screen_space);
}

fn low() -> QualityCeiling {
    ceiling_for(QualityPreset::Low, GpuTier::Integrated)
}

// The world a sparse `GraphicsConfig` authors.
fn authored(graphics: &GraphicsConfig) -> WorldSettings {
    WorldSettings::new(WorldAssets {
        graphics: Some(graphics),
        ..Default::default()
    })
}

#[test]
fn a_user_override_beats_the_world_value() {
    let world = authored(&GraphicsConfig {
        frame_pacing: FramePacingOverrides {
            vsync: Some(true),
            fps_cap: Some(60),
            ..Default::default()
        },
        display: DisplayOverrides {
            hdr: Some(true),
            ..Default::default()
        },
        anti_aliasing: AntiAliasingOverrides {
            upscaler: Some(UpscalerBackend::Fsr3),
            ..Default::default()
        },
        ..Default::default()
    });
    let user = UserGraphicsSettings {
        vsync: Some(false),
        fps_cap: Some(30),
        hdr_display: Some(false),
        upscale_backend: Some(UpscalerBackend::Auto),
        dlss_preset: Some(DlssPreset::L),
        perf_stats: Some(false),
        ..UserGraphicsSettings::default()
    };
    let r = resolve_settings(&world, &user, &low(), false);
    assert!(!r.graphics.frame_pacing.vsync);
    assert_eq!(r.graphics.frame_pacing.fps_cap, 30);
    assert!(!r.graphics.display.hdr);
    assert_eq!(r.graphics.anti_aliasing.upscaler, UpscalerBackend::Auto);
    assert_eq!(r.graphics.dlss_preset, DlssPreset::L);
    assert!(!r.perf_stats);
    assert!(r.show_fps, "an untouched stats toggle defaults on");

    let r = resolve_settings(&world, &UserGraphicsSettings::default(), &low(), false);
    assert!(r.graphics.frame_pacing.vsync);
    assert_eq!(r.graphics.frame_pacing.fps_cap, 60);
    assert!(r.graphics.display.hdr);
    assert_eq!(r.graphics.anti_aliasing.upscaler, UpscalerBackend::Fsr3);
    assert_eq!(r.graphics.dlss_preset, DlssPreset::Default);
}

#[test]
fn the_ceiling_clamps_only_a_knob_the_user_left_alone() {
    let world = authored(&GraphicsConfig {
        shadows: ShadowsOverrides::from(Shadows {
            map_size: 4096,
            update: ShadowUpdate::EveryFrame,
            distance: 200,
            far_distance: 0,
            cascades: 4,
        }),
        texture_filtering: TextureFilteringOverrides {
            anisotropy: Some(16),
        },
        ..Default::default()
    });
    let q = resolve_settings(&world, &UserGraphicsSettings::default(), &low(), false).graphics;
    assert_eq!(q.shadows.map_size, 1024);
    assert_eq!(
        q.shadow_cadence(),
        ShadowCadence {
            update: ShadowUpdate::Hybrid,
            distance: 100,
            cascades: 2,
            far_distance: 0,
            far_refresh_frames: 8,
        }
    );
    assert_eq!(q.texture_filtering.anisotropy, 4);

    let user = UserGraphicsSettings {
        shadow_map_size: Some(4096),
        ..UserGraphicsSettings::default()
    };
    let q = resolve_settings(&world, &user, &low(), false).graphics;
    assert_eq!(q.shadows.map_size, 4096);
    assert_eq!(q.shadows.distance, 100, "the tier still scales the reach");
    assert_eq!(q.shadows.cascades, 2);
}

#[test]
fn a_frames_in_flight_override_clamps_to_three() {
    let world = authored(&GraphicsConfig {
        frame_pacing: FramePacingOverrides {
            frames_in_flight: Some(7),
            ..Default::default()
        },
        ..Default::default()
    });
    let r = resolve_settings(&world, &UserGraphicsSettings::default(), &low(), false);
    assert_eq!(
        r.graphics.frame_pacing.frames_in_flight, 7,
        "the world value is not clamped"
    );
    let user = UserGraphicsSettings {
        frames_in_flight: Some(7),
        ..UserGraphicsSettings::default()
    };
    assert_eq!(
        resolve_settings(&world, &user, &low(), false)
            .graphics
            .frame_pacing
            .frames_in_flight,
        3
    );
}

#[test]
fn render_scale_takes_the_more_aggressive_of_world_and_ceiling() {
    let scale = |world: UpscaleQuality, user: Option<UpscaleQuality>| {
        let world = authored(&GraphicsConfig {
            anti_aliasing: AntiAliasingOverrides {
                upscale_quality: Some(world),
                ..Default::default()
            },
            ..Default::default()
        });
        let user = UserGraphicsSettings {
            render_scale: user,
            ..UserGraphicsSettings::default()
        };
        resolve_settings(&world, &user, &low(), false)
            .graphics
            .anti_aliasing
            .upscale_quality
    };
    assert_eq!(
        scale(UpscaleQuality::Quality, None),
        UpscaleQuality::Performance
    );
    assert_eq!(
        scale(UpscaleQuality::UltraPerformance, None),
        UpscaleQuality::UltraPerformance
    );
    assert_eq!(
        scale(UpscaleQuality::Performance, Some(UpscaleQuality::Quality)),
        UpscaleQuality::Quality
    );
}

// Absence is the section default: an empty `GraphicsConfig`, none at all, and
// every field set to its default resolve alike.
#[test]
fn an_unset_field_resolves_like_its_default_set_explicitly() {
    let none = UserGraphicsSettings::default();
    let every = GraphicsConfig {
        culling: Culling::default().into(),
        anti_aliasing: AntiAliasing::default().into(),
        shadows: Shadows::default().into(),
        ..Default::default()
    };
    for ceiling in [low(), QualityCeiling::NONE] {
        let bare = resolve_settings(&WorldSettings::default(), &none, &ceiling, false);
        let empty = resolve_settings(
            &authored(&GraphicsConfig::default()),
            &none,
            &ceiling,
            false,
        );
        let set = resolve_settings(&authored(&every), &none, &ceiling, false);
        assert!(bare.graphics.culling.two_pass_occlusion);
        // An explicit `upscaling: false` refuses the preset's choice, so the
        // render scale is compared where upscaling stays unset.
        assert_eq!(
            empty.graphics.anti_aliasing.upscale_quality,
            bare.graphics.anti_aliasing.upscale_quality
        );
        assert!(!set.graphics.anti_aliasing.upscaling);
        for r in [&empty, &set] {
            assert_eq!(
                r.graphics.culling.two_pass_occlusion,
                bare.graphics.culling.two_pass_occlusion
            );
            assert_eq!(r.graphics.shadows.map_size, bare.graphics.shadows.map_size);
            assert_eq!(r.graphics.shadow_cadence(), bare.graphics.shadow_cadence());
        }
    }
}

#[test]
fn texture_overrides_apply_only_where_the_world_streams() {
    let user = UserGraphicsSettings {
        texture_cap: Some(10),
        texture_budget: Some(1),
        ..UserGraphicsSettings::default()
    };
    let defaults = StreamingConfig::default();
    let r = resolve_settings(&WorldSettings::default(), &user, &low(), false);
    assert_eq!(
        (r.texture_cap, r.texture_budget),
        (defaults.texture_cap, defaults.texture_budget)
    );
    let streaming = WorldSettings::new(WorldAssets {
        streaming: Some(&defaults),
        ..Default::default()
    });
    let r = resolve_settings(&streaming, &user, &low(), false);
    assert_eq!((r.texture_cap, r.texture_budget), (10, 1));
}

// Without a `ColorLut` there is nothing to grade, so the composite skips the
// LUT; with one, its own strength blends it in.
#[test]
fn the_lut_strength_comes_from_the_color_lut() {
    let none = WorldSettings::new(WorldAssets::default());
    assert_eq!(none.post_process().lut_strength, 0.0);
    let graded = WorldSettings::new(WorldAssets {
        lut_strength: Some(0.6),
        ..Default::default()
    });
    assert_eq!(graded.post_process().lut_strength, 0.6);
}

#[test]
fn the_fxaa_flag_follows_the_clamped_aa_mode() {
    let world = WorldSettings::default();
    assert_eq!(world.graphics.anti_aliasing.mode, AaMode::Taa);
    let r = resolve_settings(&world, &UserGraphicsSettings::default(), &low(), false);
    assert_eq!(r.graphics.anti_aliasing.mode, AaMode::Fxaa);
    assert_eq!(r.graphics.post_process().fxaa, AaMode::Fxaa.fxaa_flag());
}

// A world authoring every quality-governed section as `effects` sets it.
fn effects_world(effects: &ResolvedGraphics) -> WorldSettings {
    let e = effects.clone();
    authored(&GraphicsConfig {
        ambient_occlusion: e.ambient_occlusion.into(),
        reflections: e.reflections.into(),
        indirect_lighting: e.indirect_lighting.into(),
        anti_aliasing: e.anti_aliasing.into(),
        exposure: e.exposure.into(),
        ..Default::default()
    })
}

fn graphics_under(
    world: &WorldSettings,
    user: &UserGraphicsSettings,
    preset: QualityPreset,
) -> ResolvedGraphics {
    let ceiling = resolve_ceiling(preset, &GpuProfile::UNKNOWN);
    SettingsLayers::new(world, &ceiling, user)
        .resolve()
        .graphics
}

#[test]
fn hdr_samples_follow_the_clamped_aa_mode() {
    let mut post = ResolvedGraphics::default();
    post.anti_aliasing.mode = AaMode::Taa;
    post.anti_aliasing.upscaling = false;
    let world = effects_world(&post);
    let user = UserGraphicsSettings::default();

    let unclamped = graphics_under(&world, &user, QualityPreset::Custom);
    assert!(unclamped.taa());
    assert_eq!(unclamped.hdr_samples(), 1);
    // The Low ceiling caps TAA to FXAA, which renders single-sampled too.
    let clamped = graphics_under(&world, &user, QualityPreset::Low);
    assert!(!clamped.taa());
    assert_eq!(clamped.hdr_samples(), 1);
    // MSAA alone multisamples, and Low caps it to FXAA as well.
    post.anti_aliasing.mode = AaMode::Msaa;
    let msaa_world = effects_world(&post);
    let msaa = graphics_under(&msaa_world, &user, QualityPreset::Custom);
    assert_eq!(msaa.hdr_samples(), crate::components::HDR_MULTISAMPLE_COUNT);
    let capped = graphics_under(&msaa_world, &user, QualityPreset::Low);
    assert_eq!(capped.anti_aliasing.mode, AaMode::Fxaa);
    assert_eq!(capped.hdr_samples(), 1);
}

#[test]
fn the_render_scale_follows_the_user_without_a_section() {
    let user = UserGraphicsSettings {
        render_scale: Some(UpscaleQuality::Performance),
        ..Default::default()
    };
    let undeclared = WorldSettings::default();
    let scaled = graphics_under(&undeclared, &user, QualityPreset::Custom);
    assert_eq!(
        scaled.anti_aliasing.upscale_quality,
        UpscaleQuality::Performance
    );

    let declared = effects_world(&ResolvedGraphics::default());
    let scaled = graphics_under(&declared, &user, QualityPreset::Custom);
    assert_eq!(
        scaled.anti_aliasing.upscale_quality,
        UpscaleQuality::Performance
    );
}

// Look tuning is not preset-governed, so a cleared set of Quality-row
// overrides still carries the user's sub-quality sliders.
#[test]
fn the_quality_group_keeps_the_look_tuning_sliders() {
    let world = authored(&GraphicsConfig {
        ambient_occlusion: AmbientOcclusionOverrides {
            radius: Some(0.5),
            ..Default::default()
        },
        ..Default::default()
    });
    let user = UserGraphicsSettings {
        ssao_radius: Some(1.5),
        ..UserGraphicsSettings::default()
    };
    let q = resolve_quality(&world, &user, &low(), false);
    assert_eq!(q.ambient_occlusion.radius, 1.5);
}

// Each layer beats the one below it: a scene beats the world, the ceiling
// clamps what the scene authored, the user's choice beats the ceiling, and a
// session override beats the user.
#[test]
fn each_layer_beats_the_one_below_it() {
    let world = authored(&GraphicsConfig {
        shadows: ShadowsOverrides {
            cascades: Some(4),
            ..Default::default()
        },
        frame_pacing: FramePacingOverrides {
            fps_cap: Some(120),
            ..Default::default()
        },
        ..Default::default()
    });
    let scene = SceneOverride {
        graphics: GraphicsConfig {
            shadows: ShadowsOverrides {
                cascades: Some(3),
                ..Default::default()
            },
            frame_pacing: FramePacingOverrides {
                fps_cap: Some(90),
                ..Default::default()
            },
            ..Default::default()
        },
    };
    let none = UserGraphicsSettings::default();
    let mut layers = SettingsLayers::new(&world, &QualityCeiling::NONE, &none);
    let base = layers.resolve();
    assert_eq!(base.graphics.shadows.cascades, 4);
    assert_eq!(base.graphics.frame_pacing.fps_cap, 120);

    layers.scene = Some(&scene);
    let scened = layers.resolve();
    assert_eq!(scened.graphics.shadows.cascades, 3);
    assert_eq!(scened.graphics.frame_pacing.fps_cap, 90);

    let low = low();
    layers.ceiling = &low;
    assert_eq!(layers.resolve().graphics.shadows.cascades, 2);

    let user = UserGraphicsSettings {
        shadow_cascades: Some(3),
        fps_cap: Some(60),
        ..Default::default()
    };
    layers.user = &user;
    let chosen = layers.resolve();
    assert_eq!(chosen.graphics.shadows.cascades, 3);
    assert_eq!(chosen.graphics.frame_pacing.fps_cap, 60);

    let session = UserGraphicsSettings {
        fps_cap: Some(0),
        ..Default::default()
    };
    layers.session = Some(&session);
    let sessioned = layers.resolve();
    assert_eq!(sessioned.graphics.frame_pacing.fps_cap, 0);
    assert_eq!(sessioned.graphics.shadows.cascades, 3);
}

// A scene replaces only the fields it sets; the world's other fields, set or
// not, show through.
#[test]
fn a_scene_replaces_only_the_fields_it_sets() {
    let world = authored(&GraphicsConfig {
        ambient_occlusion: AmbientOcclusionOverrides {
            radius: Some(2.0),
            ..Default::default()
        },
        ..Default::default()
    });
    let none = UserGraphicsSettings::default();
    let mut layers = SettingsLayers::new(&world, &QualityCeiling::NONE, &none);
    let scene = SceneOverride {
        graphics: GraphicsConfig {
            ambient_occlusion: AmbientOcclusionOverrides {
                enabled: Some(false),
                ..Default::default()
            },
            ..Default::default()
        },
    };
    layers.scene = Some(&scene);
    let r = layers.resolve();
    assert!(r.graphics.culling.two_pass_occlusion);
    let ao = &r.graphics.ambient_occlusion;
    assert!(!ao.enabled);
    assert_eq!(ao.radius, 2.0);
    assert!(!layers.resolve_quality().ambient_occlusion.enabled);
}

// The sparse authored layer sits between the section defaults and the
// ceiling: a field the world sets replaces the default, the ceiling caps set
// and unset fields alike, the user beats the ceiling, and the session beats
// the user.
#[test]
fn a_sparse_world_layers_between_the_defaults_and_the_ceiling() {
    let world = authored(&GraphicsConfig {
        shadows: ShadowsOverrides {
            map_size: Some(8192),
            ..Default::default()
        },
        ..Default::default()
    });
    let none = UserGraphicsSettings::default();
    let mut layers = SettingsLayers::new(&world, &QualityCeiling::NONE, &none);
    let top = layers.resolve().graphics;
    assert_eq!(top.shadows.map_size, 8192, "set replaces the default");
    assert_eq!(top.shadows.distance, 80, "unset takes the default");

    let low = low();
    layers.ceiling = &low;
    let capped = layers.resolve().graphics;
    assert_eq!(
        capped.shadows.map_size, 1024,
        "the ceiling caps a set field"
    );
    assert_eq!(capped.shadows.distance, 40, "and an unset one");

    let user = UserGraphicsSettings {
        shadow_map_size: Some(2048),
        ..Default::default()
    };
    layers.user = &user;
    assert_eq!(layers.resolve().graphics.shadows.map_size, 2048);
    let session = UserGraphicsSettings {
        shadow_map_size: Some(512),
        ..Default::default()
    };
    layers.session = Some(&session);
    assert_eq!(layers.resolve().graphics.shadows.map_size, 512);
}

// With nothing authored, each tier's resolution of a quality-governed field
// is the section default capped by that tier.
#[test]
fn an_unset_world_resolves_to_the_tier_capped_defaults() {
    let none = UserGraphicsSettings::default();
    let tiers = [
        (GpuTier::Integrated, QualityCeiling::LOW),
        (GpuTier::Unknown, QualityCeiling::MEDIUM),
        (GpuTier::EntryDiscrete, QualityCeiling::MEDIUM),
        (GpuTier::MidDiscrete, QualityCeiling::HIGH),
        (GpuTier::HighDiscrete, QualityCeiling::ULTRA),
    ];
    for (tier, cap) in tiers {
        assert_eq!(ceiling_for(QualityPreset::Auto, tier), cap);
        let r = resolve_settings(&WorldSettings::default(), &none, &cap, false);
        let q = &r.graphics;
        let fx = q;
        assert_eq!(q.shadows.map_size, 4096.min(cap.shadow_map_size));
        let update = if cap.allow_every_frame_shadows {
            ShadowUpdate::EveryFrame
        } else {
            ShadowUpdate::Hybrid
        };
        assert_eq!(q.shadows.update, update);
        assert_eq!(q.shadows.distance, scale_shadow_reach(80, &cap));
        assert_eq!(q.shadows.far_distance, 0);
        assert_eq!(q.shadows.cascades, 4.min(cap.shadow_cascades));
        assert_eq!(q.texture_filtering.anisotropy, 16.min(cap.anisotropy));
        assert_eq!(fx.ambient_occlusion.enabled, cap.ssao);
        assert_eq!(fx.reflections.screen_space, cap.ssr);
        assert_eq!(fx.reflections.ray_traced, cap.ray_traced_reflections);
        assert_eq!(fx.reflections.ray_traced_shadows, cap.rt_reflection_shadows);
        assert_eq!(
            fx.reflections.ray_traced_resolution,
            PassResolution::Full.max(cap.rt_reflection_resolution)
        );
        assert_eq!(
            fx.reflections.blur_resolution,
            PassResolution::Full.max(cap.reflection_blur_resolution)
        );
        let technique = if cap.ssgi {
            IndirectTechnique::Ssgi
        } else {
            IndirectTechnique::Ibl
        };
        assert_eq!(fx.indirect_lighting.technique, technique);
        assert_eq!(
            fx.indirect_lighting.ssgi_resolution,
            PassResolution::Full.max(cap.ssgi_resolution)
        );
        assert_eq!(
            fx.indirect_lighting.ssgi_rays,
            crate::components::DEFAULT_SSGI_RAYS.min(cap.ssgi_rays)
        );
        assert_eq!(fx.anti_aliasing.mode, cap.aa_mode);
        // These tiers render natively, so TAA upscales at the native scale.
        let taa = cap.aa_mode == AaMode::Taa;
        assert_eq!(q.anti_aliasing.upscaling, taa);
        let scale = if taa {
            UpscaleQuality::Native
        } else {
            more_aggressive_upscale(UpscaleQuality::Quality, cap.min_upscale)
        };
        assert_eq!(q.anti_aliasing.upscale_quality, scale);
        // Fields no tier governs resolve to their section defaults.
        assert_eq!(
            r.graphics.frame_pacing.fps_cap,
            FramePacing::default().fps_cap
        );
        assert_eq!(r.graphics.frame_pacing.frames_in_flight, 2);
        assert!(!r.graphics.frame_pacing.vsync && !r.graphics.display.hdr);
        assert!(r.graphics.culling.two_pass_occlusion);
        assert_eq!(fx.ambient_occlusion.radius, 0.5);
        assert!(!fx.exposure.auto);
    }
}

// A ceiling only reduces, so an unset world reaches every Ultra cap only if the
// section defaults are at least as fine as Ultra.
#[test]
fn an_unset_world_reaches_every_ultra_cap() {
    let cap = QualityCeiling::ULTRA;
    let r = resolve_settings(
        &WorldSettings::default(),
        &UserGraphicsSettings::default(),
        &cap,
        false,
    );
    let g = &r.graphics;
    assert!(g.reflections.screen_space && g.reflections.ray_traced);
    assert!(g.reflections.ray_traced_shadows);
    assert_eq!(
        g.reflections.ray_traced_resolution,
        cap.rt_reflection_resolution
    );
    assert_eq!(
        g.reflections.blur_resolution,
        cap.reflection_blur_resolution
    );
    assert_eq!(g.indirect_lighting.technique, IndirectTechnique::Ssgi);
    assert_eq!(g.indirect_lighting.ssgi_resolution, cap.ssgi_resolution);
    assert_eq!(g.indirect_lighting.ssgi_rays, cap.ssgi_rays);
    assert!(g.ambient_occlusion.enabled);
    assert_eq!(g.anti_aliasing.mode, cap.aa_mode);
    assert_eq!(g.shadows.update, ShadowUpdate::EveryFrame);
    assert_eq!(g.shadows.cascades, cap.shadow_cascades);
    assert_eq!(g.texture_filtering.anisotropy, cap.anisotropy);
}

// The device clamps after every layer: an explicit user choice cannot turn on
// what the hardware cannot run.
#[test]
fn capabilities_clamp_after_every_layer() {
    let world = WorldSettings::default();
    let user = UserGraphicsSettings {
        ray_traced_reflections: Some(true),
        upscale_backend: Some(UpscalerBackend::Dlss),
        ..Default::default()
    };
    let mut layers = SettingsLayers::new(&world, &QualityCeiling::NONE, &user);
    let capable = layers.resolve();
    assert!(capable.graphics.reflections.ray_traced);
    assert_eq!(
        capable.graphics.anti_aliasing.upscaler,
        UpscalerBackend::Dlss
    );

    let caps = DeviceCapabilities {
        ray_tracing: false,
        selectable_upscaler: false,
        ..DeviceCapabilities::ALL
    };
    layers.capabilities = &caps;
    let r = layers.resolve();
    assert!(!r.graphics.reflections.ray_traced);
    assert!(r.graphics.rt_reflections().is_none());
    assert_eq!(r.graphics.anti_aliasing.upscaler, UpscalerBackend::Auto);
    assert!(
        r.graphics.reflections.screen_space,
        "screen-space reflections stay"
    );
    assert!(!layers.resolve_quality().reflections.ray_traced);
}

// Ray tracing resolves off where the upscaler the request resolves to is XeSS
// and the device cannot run the two together, and stays on wherever either
// half differs.
#[test]
fn ray_tracing_gives_way_to_xess_where_they_cannot_share_the_device() {
    use crate::render::output::upscaler::UpscalerAvailability;
    let world = WorldSettings::default();
    let rt_with = |upscaling: bool, upscaler: UpscalerBackend, caps: DeviceCapabilities| {
        let user = UserGraphicsSettings {
            ray_traced_reflections: Some(true),
            temporal_upscaling: Some(upscaling),
            upscale_backend: Some(upscaler),
            ..Default::default()
        };
        let mut layers = SettingsLayers::new(&world, &QualityCeiling::NONE, &user);
        layers.capabilities = &caps;
        layers.resolve().graphics.reflections.ray_traced
    };
    let vulkan = DeviceCapabilities {
        ray_tracing_with_xess: false,
        ..DeviceCapabilities::ALL
    };
    assert!(!rt_with(true, UpscalerBackend::Xess, vulkan));
    assert!(
        rt_with(false, UpscalerBackend::Xess, vulkan),
        "no upscaling"
    );
    assert!(rt_with(true, UpscalerBackend::Dlss, vulkan), "DLSS leads");
    let only_xess = DeviceCapabilities {
        upscalers: UpscalerAvailability {
            dlss: false,
            xess: true,
            fsr: true,
        },
        ..vulkan
    };
    assert!(
        !rt_with(true, UpscalerBackend::Auto, only_xess),
        "Auto picks XeSS"
    );
    assert!(
        rt_with(true, UpscalerBackend::Fsr3, only_xess),
        "FSR asked for"
    );
    assert!(
        rt_with(true, UpscalerBackend::Xess, DeviceCapabilities::ALL),
        "a device that can run both"
    );
}

// A clamp shapes the resolution, never the user's stored choice, so the same
// settings file turns the feature on where the device can run it.
#[test]
fn a_capability_clamp_leaves_the_stored_choice_alone() {
    let world = WorldSettings::default();
    let user = UserGraphicsSettings {
        ray_traced_reflections: Some(true),
        ..Default::default()
    };
    let before = user.clone();
    let caps = DeviceCapabilities {
        ray_tracing: false,
        ..DeviceCapabilities::ALL
    };
    let mut layers = SettingsLayers::new(&world, &QualityCeiling::NONE, &user);
    layers.capabilities = &caps;
    assert!(!layers.resolve().graphics.reflections.ray_traced);
    assert_eq!(user, before);
}

#[test]
fn an_unchanged_snapshot_has_an_empty_diff() {
    let r = ResolvedSettings::default();
    let diff = r.diff(&r.clone());
    assert!(diff.is_empty());
    assert_eq!(diff.costliest(), None);
    assert_eq!(diff.changes().count(), 0);
}

// Each change lands under the class its authored field declares, once, even
// when two resolved values name the same field.
#[test]
fn the_diff_groups_changes_by_apply_class() {
    let world = WorldSettings::default();
    let none = UserGraphicsSettings::default();
    let before = SettingsLayers::new(&world, &QualityCeiling::NONE, &none).resolve();
    let user = UserGraphicsSettings {
        bloom_intensity: Some(1.5),
        ssao_radius: Some(1.25),
        ssao: Some(false),
        aa_mode: Some(AaMode::Fxaa),
        shadow_cascades: Some(2),
        shadow_map_size: Some(1024),
        hdr_display: Some(true),
        dlss_preset: Some(DlssPreset::M),
        show_fps: Some(false),
        ..Default::default()
    };
    let after = SettingsLayers::new(&world, &QualityCeiling::NONE, &user).resolve();
    let diff = after.diff(&before);
    let keys = |class| -> Vec<(&str, &str)> {
        diff.class(class).iter().map(|c| (c.asset, c.key)).collect()
    };
    assert_eq!(
        keys(ApplyClass::Live),
        [
            ("AmbientOcclusion", "radius"),
            ("Bloom", "intensity"),
            ("Shadows", "cascades"),
            ("UserGraphicsSettings", "show_fps"),
        ]
    );
    assert_eq!(
        keys(ApplyClass::Rebuild),
        [("AmbientOcclusion", "enabled"), ("AntiAliasing", "mode")]
    );
    assert!(keys(ApplyClass::Variant).is_empty());
    // FXAA gives up TAA's native upscaler, which only a launch builds.
    assert_eq!(
        keys(ApplyClass::Restart),
        [
            ("AntiAliasing", "upscaling"),
            ("AntiAliasing", "upscale_quality"),
            ("Display", "hdr"),
            ("Shadows", "map_size"),
            ("UserGraphicsSettings", "dlss_preset"),
        ]
    );
    assert_eq!(diff.costliest(), Some(ApplyClass::Restart));
}

// The planet's finest cell size is the world's, coarsened to the tier's floor
// and never refined by it, and a change to it applies live.
#[test]
fn the_planet_cell_size_resolves_under_the_ceiling() {
    use crate::components::PlanetDetailOverrides;
    let none = UserGraphicsSettings::default();
    let cells = |world: &WorldSettings, ceiling: &QualityCeiling| {
        resolve_settings(world, &none, ceiling, false)
            .graphics
            .planet_detail
            .finest_cell_size
    };
    let bare = WorldSettings::default();
    assert_eq!(cells(&bare, &QualityCeiling::NONE), 1);
    assert_eq!(cells(&bare, &low()), 4);
    let medium = authored(&GraphicsConfig {
        planet_detail: PlanetDetailOverrides {
            finest_cell_size: Some(3),
        },
        ..Default::default()
    });
    assert_eq!(cells(&medium, &QualityCeiling::NONE), 3);
    assert_eq!(cells(&medium, &QualityCeiling::HIGH), 3);
    assert_eq!(cells(&medium, &low()), 4);
    let coarse = authored(&GraphicsConfig {
        planet_detail: PlanetDetailOverrides {
            finest_cell_size: Some(8),
        },
        ..Default::default()
    });
    assert_eq!(cells(&coarse, &QualityCeiling::ULTRA), 8);

    let before = resolve_settings(&bare, &none, &QualityCeiling::NONE, false);
    let after = resolve_settings(&bare, &none, &low(), false);
    let live = after.diff(&before);
    assert!(
        live.class(ApplyClass::Live)
            .iter()
            .any(|c| c.asset == "PlanetDetail" && c.key == "finest_cell_size"),
        "{live:?}"
    );
}

// Every resolved value the diff names is a field that declares its class, so
// none falls back to the restart default by omission.
#[test]
fn every_diffed_field_declares_its_apply_class() {
    use crate::components::ColorLut;
    use crate::ecs::asset_fields::AssetFields;
    fn declares<A: AssetFields>(keys: &[&str]) {
        for key in keys {
            assert!(A::param(key).and_then(|m| m.apply).is_some(), "{key}");
        }
    }
    declares::<AntiAliasing>(&["upscale_quality", "mode", "upscaling", "upscaler"]);
    declares::<Exposure>(&["ev"]);
    declares::<Bloom>(&["intensity", "threshold", "knee"]);
    declares::<Vignette>(&["strength"]);
    declares::<crate::components::ColorGrade>(&["saturation", "contrast", "warmth"]);
    declares::<ColorLut>(&["strength"]);
    declares::<IndirectLighting>(&["ambient_intensity"]);
    declares::<Display>(&["hdr", "pq"]);
    declares::<Culling>(&["two_pass_occlusion"]);
    declares::<crate::components::PlanetDetail>(&["finest_cell_size"]);
    declares::<Shadows>(&["map_size", "update", "distance", "cascades"]);
    declares::<TextureFiltering>(&["anisotropy"]);
    declares::<FramePacing>(&["vsync", "fps_cap", "frames_in_flight"]);
    declares::<StreamingConfig>(&["texture_cap", "texture_budget"]);
}

#[test]
fn derived_feature_settings_follow_the_resolved_sections() {
    let world = WorldSettings::default();
    let none = UserGraphicsSettings::default();
    let g = SettingsLayers::new(&world, &low(), &none)
        .resolve()
        .graphics;
    assert!(!g.taa(), "the Low ceiling caps TAA to FXAA");
    assert!(g.ssao().is_none() && g.ssr().is_none() && g.ssgi().is_none());
    let g = SettingsLayers::new(&world, &QualityCeiling::NONE, &none)
        .resolve()
        .graphics;
    assert!(g.taa());
    assert!(g.ssao().is_some() && g.ssr().is_some() && g.rt_reflections().is_some());
    assert_eq!(g.reflection_blur_scale(), g.reflections.blur_divisor());
    assert_eq!(g.hdr_samples(), 1, "TAA renders single-sampled");
}

// The look sliders write their section fields, so the composite tunables and
// the auto-exposure bias both follow a moved exposure slider.
#[test]
fn a_slider_sets_its_section_field() {
    let world = WorldSettings::default();
    let user = UserGraphicsSettings {
        exposure: Some(1.5),
        bloom_intensity: Some(-2.0),
        lut_strength: Some(0.25),
        ambient_intensity: Some(3.0),
        ..Default::default()
    };
    let g = SettingsLayers::new(&world, &QualityCeiling::NONE, &user)
        .resolve()
        .graphics;
    assert_eq!(g.exposure.ev, 1.5);
    assert_eq!(g.auto_exposure_bias_ev(), 1.5);
    let tunables = g.post_process();
    assert_eq!(tunables.exposure, concinnity_core::math::exp2(1.5));
    assert_eq!(tunables.bloom_intensity, 0.0);
    assert_eq!(tunables.lut_strength, 0.25);
    assert_eq!(g.ambient_intensity(), 3.0);
}

// Auto-exposure meters for the display output the user resolved, not only
// the one the world authored.
#[test]
fn auto_exposure_meters_for_the_resolved_display() {
    let world = authored(&GraphicsConfig {
        display: DisplayOverrides {
            hdr: Some(true),
            ..Default::default()
        },
        exposure: crate::components::ExposureOverrides {
            auto: Some(true),
            ..Default::default()
        },
        ..Default::default()
    });
    let user = UserGraphicsSettings {
        hdr_display: Some(false),
        ..Default::default()
    };
    let g = SettingsLayers::new(&world, &QualityCeiling::NONE, &user)
        .resolve()
        .graphics;
    assert_eq!(g.auto_exposure(), g.exposure.auto_settings(false));
}

// The authored night vision reaches the auto-exposure settings the backends
// adapt with, and applies live.
#[test]
fn night_vision_resolves_into_the_auto_exposure() {
    let world = authored(&GraphicsConfig {
        exposure: crate::components::ExposureOverrides {
            auto: Some(true),
            auto_night_ev: Some(-3.0),
            night_vision: Some(0.75),
            ..Default::default()
        },
        ..Default::default()
    });
    let none = UserGraphicsSettings::default();
    let on = SettingsLayers::new(&world, &QualityCeiling::NONE, &none).resolve();
    let ae = on.graphics.auto_exposure().expect("auto-exposure on");
    assert_eq!(ae.night_vision, 0.75);
    assert_eq!(ae.night_bias_ev, -3.0);
    let world_off = authored(&GraphicsConfig {
        exposure: crate::components::ExposureOverrides {
            auto: Some(true),
            auto_night_ev: Some(-3.0),
            ..Default::default()
        },
        ..Default::default()
    });
    let off = SettingsLayers::new(&world_off, &QualityCeiling::NONE, &none).resolve();
    assert_eq!(off.graphics.exposure.night_vision, 0.0);
    let diff = on.diff(&off);
    let live: Vec<(&str, &str)> = diff
        .class(ApplyClass::Live)
        .iter()
        .map(|c| (c.asset, c.key))
        .collect();
    assert_eq!(live, [("Exposure", "night_vision")]);
    assert_eq!(diff.costliest(), Some(ApplyClass::Live));
}

// A preset change adopts the re-resolved quality group, upscaling with it,
// and leaves every other resolved value as it was.
#[test]
fn adopting_a_quality_group_keeps_the_rest() {
    let world = WorldSettings::default();
    let user = UserGraphicsSettings {
        fps_cap: Some(30),
        temporal_upscaling: Some(true),
        ..Default::default()
    };
    let mut r = SettingsLayers::new(&world, &QualityCeiling::NONE, &user).resolve();
    let quality =
        SettingsLayers::new(&world, &low(), &UserGraphicsSettings::default()).resolve_quality();
    r.set_quality(&quality);
    assert_eq!(r.graphics.anti_aliasing.mode, quality.anti_aliasing.mode);
    assert_eq!(r.graphics.shadows.map_size, quality.shadows.map_size);
    assert_eq!(
        r.graphics.anti_aliasing.upscale_quality,
        quality.anti_aliasing.upscale_quality
    );
    assert_eq!(r.graphics.frame_pacing.fps_cap, 30);
    assert_eq!(
        r.graphics.anti_aliasing.upscaling,
        quality.anti_aliasing.upscaling
    );
}

// Water traces in place only under a ceiling that traces at full resolution,
// even where the user turns ray tracing on under a ceiling that leaves it off.
#[test]
fn the_water_trace_follows_the_ceiling() {
    let traced = UserGraphicsSettings {
        ray_traced_reflections: Some(true),
        ..Default::default()
    };
    let world = WorldSettings::default();
    let water = |ceiling: &QualityCeiling| {
        resolve_settings(&world, &traced, ceiling, false)
            .graphics
            .rt_reflections()
            .map(|rt| rt.water_trace)
    };
    assert_eq!(water(&QualityCeiling::NONE), Some(true));
    assert_eq!(water(&QualityCeiling::ULTRA), Some(true));
    assert_eq!(water(&QualityCeiling::HIGH), Some(false));
}

#[test]
fn a_preset_change_that_moves_the_water_trace_rebuilds() {
    let none = UserGraphicsSettings::default();
    let world = WorldSettings::default();
    let ultra = resolve_settings(&world, &none, &QualityCeiling::ULTRA, false);
    let high = resolve_settings(&world, &none, &QualityCeiling::HIGH, false);
    let diff = high.diff(&ultra);
    assert!(
        diff.class(ApplyClass::Rebuild)
            .iter()
            .any(|c| (c.asset, c.key) == ("QualityCeiling", "water_trace"))
    );
}

fn far_world(far_distance: u32) -> WorldSettings {
    authored(&GraphicsConfig {
        shadows: ShadowsOverrides {
            far_distance: Some(far_distance),
            ..Default::default()
        },
        ..Default::default()
    })
}

// The far map is built beside the cascades at the ceiling's size, whether or
// not the world asks for a far shadow, and never without the cascades.
#[test]
fn the_far_map_is_built_beside_the_cascades() {
    let none = UserGraphicsSettings::default();
    let maps = |far, ceiling: &QualityCeiling| {
        resolve_settings(&far_world(far), &none, ceiling, false)
            .graphics
            .shadow_map_sizes()
    };
    assert_eq!(maps(0, &QualityCeiling::HIGH).far, 2048);
    assert_eq!(maps(4000, &QualityCeiling::HIGH).far, 2048);
    assert_eq!(maps(4000, &QualityCeiling::LOW).far, 1024);
    let mut off = resolve_settings(&far_world(4000), &none, &QualityCeiling::HIGH, false);
    off.graphics.shadows.map_size = 0;
    assert_eq!(off.graphics.shadow_map_sizes().far, 0);
}

// A far shadow turned on or off, or reaching farther, applies live; only a
// preset that resizes the far map waits for the restart that builds it.
#[test]
fn only_a_far_map_resized_waits_for_a_restart() {
    let none = UserGraphicsSettings::default();
    let resolve =
        |far, ceiling: &QualityCeiling| resolve_settings(&far_world(far), &none, ceiling, false);
    let restarts = |after: &ResolvedSettings, before: &ResolvedSettings| {
        after
            .diff(before)
            .class(ApplyClass::Restart)
            .iter()
            .any(|c| (c.asset, c.key) == ("QualityCeiling", "far_shadow_map_size"))
    };
    let (high, low) = (&QualityCeiling::HIGH, &QualityCeiling::LOW);
    assert!(!restarts(&resolve(4000, high), &resolve(0, high)));
    assert!(!restarts(&resolve(0, high), &resolve(4000, high)));
    assert!(!restarts(&resolve(5000, high), &resolve(4000, high)));
    assert!(restarts(&resolve(4000, low), &resolve(4000, high)));
    assert!(restarts(&resolve(0, low), &resolve(0, high)));
}

fn upscaling_world(upscaling: Option<bool>) -> WorldSettings {
    authored(&GraphicsConfig {
        anti_aliasing: AntiAliasingOverrides {
            upscaling,
            ..Default::default()
        },
        ..Default::default()
    })
}

// The preset renders below native only where the world, a scene and the user
// all left upscaling unset; each explicit choice wins over it, `false`
// included.
#[test]
fn the_preset_upscales_only_where_no_layer_chose() {
    let ceiling = ceiling_for(QualityPreset::Auto, GpuTier::MidDiscrete);
    let none = UserGraphicsSettings::default();
    let upscaled = |world: &WorldSettings, user: &UserGraphicsSettings, auto: bool| {
        SettingsLayers {
            auto_upscaling: auto,
            ..SettingsLayers::new(world, &ceiling, user)
        }
        .resolve()
        .graphics
        .upscaler_scale()
        .is_some_and(|scale| scale < 1.0)
    };
    let unset = upscaling_world(None);
    assert!(upscaled(&unset, &none, true));
    assert!(!upscaled(&unset, &none, false));
    assert!(!upscaled(&upscaling_world(Some(false)), &none, true));
    assert!(upscaled(&upscaling_world(Some(true)), &none, false));

    let declined = UserGraphicsSettings {
        temporal_upscaling: Some(false),
        ..Default::default()
    };
    assert!(!upscaled(&unset, &declined, true));
    let chose = UserGraphicsSettings {
        temporal_upscaling: Some(true),
        ..Default::default()
    };
    assert!(upscaled(&upscaling_world(Some(false)), &chose, false));

    // A scene's explicit choice replaces the world's silence.
    let scene = SceneOverride {
        graphics: GraphicsConfig {
            anti_aliasing: AntiAliasingOverrides {
                upscaling: Some(false),
                ..Default::default()
            },
            ..Default::default()
        },
    };
    let layers = SettingsLayers {
        auto_upscaling: true,
        scene: Some(&scene),
        ..SettingsLayers::new(&unset, &ceiling, &none)
    };
    assert!(!layers.resolve().graphics.anti_aliasing.upscaling);
}

// A launch's session override decides upscaling and ray-traced reflections
// over every layer below it, in either direction: the world, the user's
// persisted choice, the quality ceiling and the preset's own upscaling.
#[test]
fn a_session_override_beats_the_world_the_user_and_the_ceiling() {
    for on in [true, false] {
        let world = authored(&GraphicsConfig {
            anti_aliasing: AntiAliasingOverrides {
                upscaling: Some(!on),
                ..Default::default()
            },
            reflections: ReflectionsOverrides {
                ray_traced: Some(!on),
                ..Default::default()
            },
            ..Default::default()
        });
        let user = UserGraphicsSettings {
            temporal_upscaling: Some(!on),
            ray_traced_reflections: Some(!on),
            ..Default::default()
        };
        let session = UserGraphicsSettings {
            temporal_upscaling: Some(on),
            ray_traced_reflections: Some(on),
            ..Default::default()
        };
        // The High ceiling permits no ray tracing; Ultra permits it.
        let ceiling = if on {
            QualityCeiling::HIGH
        } else {
            QualityCeiling::ULTRA
        };
        let graphics = SettingsLayers {
            session: Some(&session),
            auto_upscaling: !on,
            ..SettingsLayers::new(&world, &ceiling, &user)
        }
        .resolve()
        .graphics;
        assert_eq!(graphics.anti_aliasing.upscaling, on, "upscaling {on}");
        assert_eq!(graphics.reflections.ray_traced, on, "ray tracing {on}");
    }
}

// A launch's anti-aliasing mode, render scale and screen-space toggles beat the
// preset's ceiling in either direction, as the user's choices do.
#[test]
fn a_session_quality_override_beats_the_ceiling() {
    let world = WorldSettings::default();
    let none = UserGraphicsSettings::default();
    for (ceiling, aa, scale, on) in [
        (
            QualityCeiling::LOW,
            AaMode::Taa,
            UpscaleQuality::Quality,
            true,
        ),
        (
            QualityCeiling::ULTRA,
            AaMode::Off,
            UpscaleQuality::UltraPerformance,
            false,
        ),
    ] {
        let session = UserGraphicsSettings {
            aa_mode: Some(aa),
            render_scale: Some(scale),
            ssao: Some(on),
            ssgi: Some(on),
            ..Default::default()
        };
        let graphics = SettingsLayers {
            session: Some(&session),
            ..SettingsLayers::new(&world, &ceiling, &none)
        }
        .resolve()
        .graphics;
        assert_eq!(graphics.anti_aliasing.mode, aa);
        assert_eq!(graphics.anti_aliasing.upscale_quality, scale);
        assert_eq!(graphics.ambient_occlusion.enabled, on);
        let ssgi = graphics.indirect_lighting.technique == IndirectTechnique::Ssgi;
        assert_eq!(ssgi, on);
    }
}

// The device clamps after every layer: a session cannot turn on ray tracing a
// GPU cannot run.
#[test]
fn a_session_override_cannot_trace_on_a_device_without_ray_tracing() {
    let session = UserGraphicsSettings {
        ray_traced_reflections: Some(true),
        ..Default::default()
    };
    let none = UserGraphicsSettings::default();
    let world = WorldSettings::default();
    let caps = DeviceCapabilities {
        ray_tracing: false,
        ..DeviceCapabilities::ALL
    };
    let layers = SettingsLayers {
        session: Some(&session),
        capabilities: &caps,
        ..SettingsLayers::new(&world, &QualityCeiling::ULTRA, &none)
    };
    assert!(!layers.resolve().graphics.reflections.ray_traced);
}

// Auto on a mid-tier GPU, an M2 among them, resolves to the High ceiling,
// which leaves ray-traced reflections to the top tier.
#[test]
fn auto_on_a_mid_tier_gpu_does_not_trace_reflections() {
    let none = UserGraphicsSettings::default();
    let world = WorldSettings::default();
    for (tier, traced) in [(GpuTier::MidDiscrete, false), (GpuTier::HighDiscrete, true)] {
        let ceiling = ceiling_for(QualityPreset::Auto, tier);
        let graphics = SettingsLayers::new(&world, &ceiling, &none)
            .resolve()
            .graphics;
        assert_eq!(graphics.reflections.ray_traced, traced, "{tier:?}");
    }
}

// The preset's upscaling renders at the tier's least aggressive scale.
#[test]
fn the_preset_upscales_at_the_tiers_render_scale() {
    let none = UserGraphicsSettings::default();
    let world = upscaling_world(None);
    for (tier, scale) in [
        (GpuTier::MidDiscrete, UpscaleQuality::Quality),
        (GpuTier::EntryDiscrete, UpscaleQuality::Balanced),
        (GpuTier::Integrated, UpscaleQuality::Performance),
    ] {
        let ceiling = ceiling_for(QualityPreset::Auto, tier);
        let aa = SettingsLayers {
            auto_upscaling: true,
            ..SettingsLayers::new(&world, &ceiling, &none)
        }
        .resolve()
        .graphics
        .anti_aliasing;
        assert!(aa.upscaling, "{tier:?}");
        assert_eq!(aa.upscale_quality, scale, "{tier:?}");
    }
}

// The tier scales the cascade reach only: the far shadow covers the same
// ground on every tier, so a lower tier just hands off to it sooner.
#[test]
fn the_tier_scales_the_cascade_reach_but_not_the_far_shadow() {
    let world = authored(&GraphicsConfig {
        shadows: ShadowsOverrides {
            distance: Some(250),
            far_distance: Some(4000),
            ..Default::default()
        },
        ..Default::default()
    });
    let none = UserGraphicsSettings::default();
    for (ceiling, reach) in [
        (QualityCeiling::LOW, 125),
        (QualityCeiling::MEDIUM, 188),
        (QualityCeiling::HIGH, 250),
        (QualityCeiling::ULTRA, 250),
    ] {
        let shadows = resolve_settings(&world, &none, &ceiling, false)
            .graphics
            .shadows;
        assert_eq!(shadows.distance, reach);
        assert_eq!(shadows.far_distance, 4000);
    }
}

// A world on a planet, authoring `graphics` over the planet's defaults.
fn on_a_planet(graphics: &GraphicsConfig) -> WorldSettings {
    WorldSettings::new(WorldAssets {
        content: &[Planet::graphics_defaults()],
        graphics: Some(graphics),
        ..Default::default()
    })
}

// A world's content supplies defaults only where it holds the asset that
// offers them.
#[test]
fn a_world_s_content_offers_the_planet_s_defaults() {
    let mut world = World::new();
    assert!(content_defaults(&world.context()).is_empty());
    world.push(Planet::default());
    assert_eq!(
        content_defaults(&world.context()),
        [Planet::graphics_defaults()]
    );
}

// A planet raises the shadow reach and the far shadow where the world sets
// neither, and leaves the fields it does not supply at their section defaults.
#[test]
fn a_planet_raises_the_fields_the_world_leaves_unset() {
    let world = on_a_planet(&GraphicsConfig {
        shadows: ShadowsOverrides {
            map_size: Some(2048),
            ..Default::default()
        },
        ..Default::default()
    });
    let shadows = &world.graphics.shadows;
    assert_eq!(shadows.distance, 250);
    assert_eq!(shadows.map_size, 2048);
    assert_eq!(shadows.far_distance, 4000);
    assert_eq!(shadows.cascades, Shadows::default().cascades);
    let empty = on_a_planet(&GraphicsConfig::default());
    assert_eq!(empty.graphics.shadows.distance, 250);
}

// The world's own values beat its content's: the planet only fills in.
#[test]
fn the_world_s_own_values_beat_its_content_defaults() {
    let world = on_a_planet(&GraphicsConfig {
        shadows: ShadowsOverrides {
            distance: Some(90),
            ..Default::default()
        },
        ..Default::default()
    });
    assert_eq!(world.graphics.shadows.distance, 90);
}

// The tier scales a planet's cascade reach like an authored one, and leaves
// the far shadow's reach alone.
#[test]
fn the_tier_scales_a_planet_s_cascade_reach_only() {
    let world = on_a_planet(&GraphicsConfig {
        shadows: ShadowsOverrides {
            far_distance: Some(4000),
            ..Default::default()
        },
        ..Default::default()
    });
    let none = UserGraphicsSettings::default();
    for (ceiling, reach) in [
        (QualityCeiling::LOW, 125),
        (QualityCeiling::MEDIUM, 188),
        (QualityCeiling::HIGH, 250),
        (QualityCeiling::ULTRA, 250),
    ] {
        let shadows = SettingsLayers::new(&world, &ceiling, &none)
            .resolve()
            .graphics
            .shadows;
        assert_eq!(shadows.distance, reach);
        assert_eq!(shadows.far_distance, 4000);
    }
}

// A lower tier asks an effect to span more pixels before it runs, so effects
// stand down sooner; the disocclusion mark's motion threshold stays as authored.
#[test]
fn the_tier_scales_the_relevance_thresholds() {
    let world = authored(&GraphicsConfig {
        relevance: RelevanceOverrides {
            min_reach_pixels: Some(2.0),
            min_motion_pixels: Some(3.0),
            ..Default::default()
        },
        ..Default::default()
    });
    let none = UserGraphicsSettings::default();
    for (ceiling, reach, wave) in [
        (QualityCeiling::LOW, 4.0, 6.0),
        (QualityCeiling::MEDIUM, 3.0, 4.5),
        (QualityCeiling::HIGH, 2.0, 3.0),
        (QualityCeiling::ULTRA, 2.0, 3.0),
    ] {
        let relevance = SettingsLayers::new(&world, &ceiling, &none)
            .resolve()
            .graphics
            .relevance;
        assert_eq!(relevance.min_reach_pixels, reach);
        assert_eq!(relevance.min_wave_pixels, wave);
        assert_eq!(relevance.min_motion_pixels, 3.0);
    }
}

// A scene's override and a replaced `GraphicsConfig` both land on the content
// defaults, not on the bare section defaults.
#[test]
fn overrides_and_edits_keep_the_content_defaults() {
    let world = WorldSettings::new(WorldAssets {
        content: &[Planet::graphics_defaults()],
        lut_strength: Some(0.4),
        streaming: Some(&StreamingConfig {
            texture_cap: 77,
            ..Default::default()
        }),
        ..Default::default()
    });
    let scene = SceneOverride::default().over(&world);
    assert_eq!(scene.graphics.shadows.distance, 250);

    let bloom = GraphicsConfig {
        bloom: crate::components::BloomOverrides {
            intensity: Some(0.5),
            ..Default::default()
        },
        ..Default::default()
    };
    let edited = world.reauthored(&bloom);
    assert_eq!(edited.graphics.shadows.distance, 250);
    assert_eq!(edited.graphics.bloom.intensity, 0.5);
    assert_eq!(edited.graphics.lut_strength, 0.4);
    assert_eq!(edited.texture_cap, Some(77));
    let nearer = edited.reauthored(&GraphicsConfig {
        shadows: ShadowsOverrides {
            distance: Some(60),
            ..Default::default()
        },
        ..Default::default()
    });
    assert_eq!(nearer.graphics.shadows.distance, 60);
    assert_eq!(nearer.graphics.bloom.intensity, Bloom::default().intensity);
}

// Upscaling left to the preset turns on at the native render scale under TAA
// where the preset renders natively; the user's or the world's choice, a
// preset that upscales, or another mode leaves it as before.
#[test]
fn taa_at_a_native_preset_upscales_at_the_native_scale() {
    let resolve = |world: &WorldSettings, user: &UserGraphicsSettings, auto: bool| {
        let aa = SettingsLayers {
            auto_upscaling: auto,
            ..SettingsLayers::new(world, &QualityCeiling::NONE, user)
        }
        .resolve()
        .graphics
        .anti_aliasing;
        (aa.upscaling, aa.upscale_quality)
    };
    let world = WorldSettings::default();
    let none = UserGraphicsSettings::default();
    let native = (true, UpscaleQuality::Native);
    let quality = UpscaleQuality::Quality;
    assert_eq!(resolve(&world, &none, false), native);
    assert_eq!(resolve(&world, &none, true), (true, quality));

    let declined = UserGraphicsSettings {
        temporal_upscaling: Some(false),
        ..Default::default()
    };
    assert_eq!(resolve(&world, &declined, false), (false, quality));
    let chose = UserGraphicsSettings {
        temporal_upscaling: Some(true),
        ..Default::default()
    };
    assert_eq!(resolve(&world, &chose, false), (true, quality));
    let scaled = UserGraphicsSettings {
        render_scale: Some(UpscaleQuality::Balanced),
        ..Default::default()
    };
    assert_eq!(
        resolve(&world, &scaled, false),
        (true, UpscaleQuality::Balanced)
    );

    let world_off = authored(&GraphicsConfig {
        anti_aliasing: AntiAliasingOverrides {
            upscaling: Some(false),
            ..Default::default()
        },
        ..Default::default()
    });
    assert_eq!(resolve(&world_off, &none, false), (false, quality));

    for mode in [AaMode::Off, AaMode::Fxaa, AaMode::Msaa] {
        let user = UserGraphicsSettings {
            aa_mode: Some(mode),
            ..Default::default()
        };
        assert_eq!(resolve(&world, &user, false), (false, quality), "{mode:?}");
    }
}

// A live AA mode change re-resolves upscaling with the rest of the quality
// group, so the menu shows what the next launch builds.
#[test]
fn the_quality_group_carries_the_native_upscaling() {
    let world = WorldSettings::default();
    let off = UserGraphicsSettings {
        aa_mode: Some(AaMode::Off),
        ..Default::default()
    };
    let none = UserGraphicsSettings::default();
    let layers = |user| SettingsLayers::new(&world, &QualityCeiling::NONE, user);
    let mut resolved = layers(&none).resolve();
    assert!(resolved.graphics.anti_aliasing.upscaling);
    resolved.set_quality(&layers(&off).resolve_quality());
    assert!(!resolved.graphics.anti_aliasing.upscaling);
    assert_eq!(resolved.graphics.upscaler_scale(), None);
}

// The upscaler a backend builds is the render scale while upscaling, else none.
#[test]
fn the_upscaler_scale_follows_upscaling() {
    let mut g = ResolvedGraphics::default();
    g.anti_aliasing.upscale_quality = UpscaleQuality::Performance;
    g.anti_aliasing.upscaling = true;
    assert_eq!(
        g.upscaler_scale(),
        Some(UpscaleQuality::Performance.scale())
    );
    g.anti_aliasing.upscale_quality = UpscaleQuality::Native;
    assert_eq!(g.upscaler_scale(), Some(1.0));
    g.anti_aliasing.upscaling = false;
    assert_eq!(g.upscaler_scale(), None);
}

// Where a native-scale upscaler would be XeSS and the device cannot trace
// beside it, upscaling gives way and keeps the ray-traced reflections; an
// upscaler that renders below native still takes precedence, as before.
#[test]
fn a_native_xess_gives_way_to_ray_tracing() {
    let caps = DeviceCapabilities {
        ray_tracing_with_xess: false,
        upscalers: crate::render::output::upscaler::UpscalerAvailability {
            dlss: false,
            xess: true,
            fsr: true,
        },
        ..DeviceCapabilities::ALL
    };
    let world = |ray_traced: bool| {
        authored(&GraphicsConfig {
            reflections: ReflectionsOverrides {
                ray_traced: Some(ray_traced),
                ..Default::default()
            },
            ..Default::default()
        })
    };
    let resolve = |world: &WorldSettings, user: &UserGraphicsSettings| {
        SettingsLayers {
            capabilities: &caps,
            ..SettingsLayers::new(world, &QualityCeiling::NONE, user)
        }
        .resolve()
        .graphics
    };
    let none = UserGraphicsSettings::default();
    let native = resolve(&world(true), &none);
    assert!(native.taa());
    assert!(native.reflections.ray_traced);
    assert!(!native.anti_aliasing.upscaling);

    let scaled = UserGraphicsSettings {
        temporal_upscaling: Some(true),
        ..Default::default()
    };
    let upscaled = resolve(&world(true), &scaled);
    assert!(upscaled.anti_aliasing.upscaling);
    assert!(!upscaled.reflections.ray_traced);

    // Without ray tracing asked for, XeSS stays the native TAA.
    let plain = resolve(&world(false), &none);
    assert_eq!(plain.upscaler_scale(), Some(1.0));
}
