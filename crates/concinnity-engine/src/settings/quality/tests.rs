use super::*;
use crate::components::ShadowUpdate;

fn profile_with_tier(tier: GpuTier) -> GpuProfile {
    GpuProfile {
        tier,
        ..GpuProfile::UNKNOWN
    }
}

#[test]
fn only_custom_imposes_no_ceiling() {
    // A Custom entered from no preset never clamps, regardless of hardware.
    assert_eq!(
        resolve_ceiling(
            QualityPreset::Custom,
            &profile_with_tier(GpuTier::Integrated)
        ),
        QualityCeiling::NONE
    );
    // Auto on an unclassified GPU takes the mid tier rather than handing it
    // the whole stack the component defaults author.
    assert_eq!(
        resolve_ceiling(QualityPreset::Auto, &profile_with_tier(GpuTier::Unknown)),
        QualityCeiling::MEDIUM
    );
}

// Custom keeps the ceiling of the preset it was entered from; every other
// preset keeps its own.
#[test]
fn custom_runs_under_the_preset_it_was_entered_from() {
    for from in QualityPreset::ALL {
        assert_eq!(ceiling_preset(QualityPreset::Custom, Some(from)), from);
    }
    assert_eq!(
        ceiling_preset(QualityPreset::Custom, None),
        QualityPreset::Custom
    );
    for preset in QualityPreset::ALL {
        if preset != QualityPreset::Custom {
            assert_eq!(ceiling_preset(preset, Some(QualityPreset::Low)), preset);
        }
    }
}

#[test]
fn auto_maps_tier_to_named_ceiling() {
    assert_eq!(
        resolve_ceiling(QualityPreset::Auto, &profile_with_tier(GpuTier::Integrated)),
        QualityCeiling::LOW
    );
    assert_eq!(
        resolve_ceiling(
            QualityPreset::Auto,
            &profile_with_tier(GpuTier::EntryDiscrete)
        ),
        QualityCeiling::MEDIUM
    );
    assert_eq!(
        resolve_ceiling(
            QualityPreset::Auto,
            &profile_with_tier(GpuTier::MidDiscrete)
        ),
        QualityCeiling::HIGH
    );
    assert_eq!(
        resolve_ceiling(
            QualityPreset::Auto,
            &profile_with_tier(GpuTier::HighDiscrete)
        ),
        QualityCeiling::ULTRA
    );
}

#[test]
fn named_presets_resolve_independent_of_hardware() {
    // A named preset ignores the GPU tier.
    let weak = profile_with_tier(GpuTier::Integrated);
    assert_eq!(
        resolve_ceiling(QualityPreset::Low, &weak),
        QualityCeiling::LOW
    );
    assert_eq!(
        resolve_ceiling(QualityPreset::Ultra, &weak),
        QualityCeiling::ULTRA
    );
}

#[test]
fn ceilings_are_monotonic_in_tier() {
    // Each tier permits a superset of the next-lower tier's features, so a
    // higher tier never disables something a lower tier allows.
    let order = [
        QualityCeiling::LOW,
        QualityCeiling::MEDIUM,
        QualityCeiling::HIGH,
        QualityCeiling::ULTRA,
    ];
    for pair in order.windows(2) {
        let (lo, hi) = (pair[0], pair[1]);
        for (lo_on, hi_on) in [
            (lo.ssao, hi.ssao),
            (lo.ssr, hi.ssr),
            (lo.ray_traced_reflections, hi.ray_traced_reflections),
            (lo.rt_reflection_shadows, hi.rt_reflection_shadows),
            (lo.ssgi, hi.ssgi),
            (lo.auto_exposure, hi.auto_exposure),
        ] {
            assert!(!lo_on || hi_on, "a higher tier dropped a feature");
        }
        // The AA-mode cap rises (or holds) with the tier: a higher tier
        // never permits a less aggressive (cheaper) anti-aliasing mode.
        assert!(
            AA_MODE.index_of(lo.aa_mode) <= AA_MODE.index_of(hi.aa_mode),
            "a higher tier capped AA at a cheaper mode"
        );
        // And never forces more aggressive upscaling than a lower tier.
        assert_eq!(
            more_aggressive_upscale(lo.min_upscale, hi.min_upscale),
            lo.min_upscale
        );
        // The SSGI sub-quality caps rise (or hold) with the tier too: a
        // higher tier never permits fewer rays / steps or a coarser gather.
        assert!(lo.ssgi_rays <= hi.ssgi_rays, "ssgi_rays cap dropped");
        assert!(
            lo.ssgi_resolution >= hi.ssgi_resolution,
            "a higher tier permitted a coarser SSGI trace"
        );
        assert!(
            lo.reflection_blur_resolution >= hi.reflection_blur_resolution,
            "a higher tier permitted a coarser reflection blur"
        );
        assert!(
            lo.rt_reflection_resolution >= hi.rt_reflection_resolution,
            "a higher tier permitted a coarser ray-traced reflection trace"
        );
        // The shadow caps rise (or hold) with the tier: a higher tier never
        // permits a smaller shadow map or forbids a cadence a lower tier
        // allowed.
        assert!(
            lo.shadow_map_size <= hi.shadow_map_size,
            "shadow_map_size cap dropped"
        );
        assert!(
            !lo.allow_every_frame_shadows || hi.allow_every_frame_shadows,
            "a higher tier forbade the EveryFrame shadow cadence"
        );
        // The anisotropy cap rises (or holds) with the tier too.
        assert!(lo.anisotropy <= hi.anisotropy, "anisotropy cap dropped");
        // The cascade reach share rises (or holds) with the tier too.
        assert!(
            lo.shadow_reach_percent <= hi.shadow_reach_percent,
            "shadow_reach_percent dropped"
        );
        // A higher tier never asks effects for more pixels before they run.
        assert!(
            lo.relevance_pixels_percent >= hi.relevance_pixels_percent,
            "relevance_pixels_percent rose"
        );
        // The shadow cascade-count cap rises (or holds) with the tier too.
        assert!(
            lo.shadow_cascades <= hi.shadow_cascades,
            "shadow_cascades cap dropped"
        );
        // The planar reflection plane budget rises (or holds) with the tier too.
        assert!(
            lo.planar_reflection_planes <= hi.planar_reflection_planes,
            "planar plane budget cap dropped"
        );
        assert!(
            lo.planar_reflection_resolution >= hi.planar_reflection_resolution,
            "a higher tier permitted a coarser planar mirror"
        );
        // The ocean simulation is never coarser or narrower a tier up.
        assert!(lo.ocean.size <= hi.ocean.size, "ocean size dropped");
        assert!(
            lo.ocean.cascades <= hi.ocean.cascades,
            "ocean cascades dropped"
        );
        assert!(
            lo.min_planet_cell_size >= hi.min_planet_cell_size,
            "a higher tier forced coarser planet terrain"
        );
    }
}

// Planet terrain cells coarsen tier by tier, and the top tier forces nothing
// over the section default.
#[test]
fn planet_cells_coarsen_down_the_tiers() {
    let floors = [
        QualityPreset::Low,
        QualityPreset::Medium,
        QualityPreset::High,
        QualityPreset::Ultra,
    ]
    .map(|p| resolve_ceiling(p, &GpuProfile::UNKNOWN).min_planet_cell_size);
    assert_eq!(floors, [4, 2, 1, 1]);
    assert_eq!(
        floors[3],
        crate::components::PlanetDetail::default().finest_cell_size
    );
    assert_eq!(QualityCeiling::NONE.min_planet_cell_size, 0);
}

// The top tiers run the full simulation; the lowest runs two cascades of
// 128, which the simulation supports as is, and no wake.
#[test]
fn the_ocean_simulation_scales_with_tier() {
    let ultra = resolve_ceiling(QualityPreset::Ultra, &GpuProfile::UNKNOWN);
    assert_eq!(ultra.ocean, OceanQuality::FULL);
    let custom = resolve_ceiling(QualityPreset::Custom, &GpuProfile::UNKNOWN);
    assert_eq!(custom.ocean, OceanQuality::FULL);
    let low = resolve_ceiling(QualityPreset::Low, &GpuProfile::UNKNOWN);
    assert_eq!(
        low.ocean,
        OceanQuality {
            size: 128,
            cascades: 2,
            wake: false,
        }
    );
    // Every tier past the weakest runs the wake.
    let medium = resolve_ceiling(QualityPreset::Medium, &GpuProfile::UNKNOWN);
    assert!(medium.ocean.wake);
    for preset in QualityPreset::ALL {
        let c = resolve_ceiling(preset, &GpuProfile::UNKNOWN);
        assert_eq!(c.ocean.clamped(), c.ocean, "{preset:?}");
    }
}

// High and Ultra keep every blade their size on screen allows; the lower tiers
// cap far grass, Low the hardest.
#[test]
fn far_grass_thins_only_below_high() {
    let blades = |preset| {
        resolve_ceiling(preset, &GpuProfile::UNKNOWN)
            .grass
            .blades_per_pixel()
    };
    assert_eq!(blades(QualityPreset::Ultra), None);
    assert_eq!(blades(QualityPreset::High), None);
    assert_eq!(blades(QualityPreset::Custom), None);
    let (medium, low) = (blades(QualityPreset::Medium), blades(QualityPreset::Low));
    assert!(
        low.zip(medium).is_some_and(|(l, m)| l < m),
        "{low:?} {medium:?}"
    );
}

// Callers clamp with `authored.min(ceiling.field)`, so what each tier
// actually promises is the cap value itself.
#[test]
fn tier_caps_bound_the_shadow_and_texture_knobs() {
    // No ceiling (Custom / Ultra) leaves a world's authored values alone.
    let none = resolve_ceiling(QualityPreset::Custom, &GpuProfile::UNKNOWN);
    assert_eq!(none.shadow_map_size, u32::MAX);
    assert_eq!(none.anisotropy, ANISO_MAX);
    assert_eq!(none.shadow_reach_percent, 100);
    assert_eq!(none.shadow_cascades, SHADOW_CASCADES_MAX);
    assert_eq!(
        clamp_shadow_update(ShadowUpdate::EveryFrame, &none),
        ShadowUpdate::EveryFrame
    );

    // Low caps every knob hard and forces the cheaper Hybrid cadence.
    let low = resolve_ceiling(QualityPreset::Low, &GpuProfile::UNKNOWN);
    assert_eq!(low.shadow_map_size, 1024);
    assert_eq!(low.anisotropy, 4);
    assert_eq!(low.shadow_reach_percent, 50);
    assert_eq!(low.shadow_cascades, 2);
    assert_eq!(
        clamp_shadow_update(ShadowUpdate::EveryFrame, &low),
        ShadowUpdate::Hybrid
    );
    // The cadence clamp never raises Hybrid to EveryFrame.
    assert_eq!(
        clamp_shadow_update(ShadowUpdate::Hybrid, &none),
        ShadowUpdate::Hybrid
    );

    let medium = resolve_ceiling(QualityPreset::Medium, &GpuProfile::UNKNOWN);
    assert_eq!(medium.shadow_cascades, 3);
}

// The tiers scale the authored cascade reach instead of capping it, so a world
// that authors a long reach keeps its proportions on every tier.
#[test]
fn tiers_scale_the_authored_shadow_reach() {
    assert_eq!(scale_shadow_reach(320, &QualityCeiling::LOW), 160);
    assert_eq!(scale_shadow_reach(320, &QualityCeiling::MEDIUM), 240);
    assert_eq!(scale_shadow_reach(320, &QualityCeiling::HIGH), 320);
    assert_eq!(scale_shadow_reach(320, &QualityCeiling::ULTRA), 320);
    assert_eq!(scale_shadow_reach(320, &QualityCeiling::NONE), 320);
    assert_eq!(
        scale_shadow_reach(81, &QualityCeiling::LOW),
        41,
        "rounds to nearest"
    );
    assert_eq!(scale_shadow_reach(0, &QualityCeiling::LOW), 0);
    assert_eq!(
        scale_shadow_reach(u32::MAX, &QualityCeiling::NONE),
        u32::MAX,
        "no overflow"
    );
}

#[test]
fn planar_plane_budget_scales_with_tier_within_capacity() {
    // No ceiling (Custom / Ultra) permits the full engine capacity, matching
    // the flat pre-scaling default so capable GPUs are never downgraded.
    let none = resolve_ceiling(QualityPreset::Custom, &GpuProfile::UNKNOWN);
    assert_eq!(none.planar_reflection_planes, PLANAR_PLANES_MAX);
    let ultra = resolve_ceiling(QualityPreset::Ultra, &GpuProfile::UNKNOWN);
    assert_eq!(ultra.planar_reflection_planes, PLANAR_PLANES_MAX);
    // High (mid discrete under Auto) also runs the full budget.
    let high = resolve_ceiling(QualityPreset::High, &GpuProfile::UNKNOWN);
    assert_eq!(high.planar_reflection_planes, PLANAR_PLANES_MAX);
    // Lower tiers reduce the budget but keep at least one sharp mirror plane,
    // and never exceed the capacity every backend's allocation is sized to.
    for preset in [QualityPreset::Low, QualityPreset::Medium] {
        let c = resolve_ceiling(preset, &GpuProfile::UNKNOWN);
        assert!(
            c.planar_reflection_planes >= 1,
            "{preset:?} dropped all planes"
        );
        assert!(
            c.planar_reflection_planes < PLANAR_PLANES_MAX,
            "{preset:?} did not reduce the budget"
        );
    }
}

#[test]
fn planar_mirrors_render_at_full_resolution_from_high_up() {
    for preset in [
        QualityPreset::Custom,
        QualityPreset::Ultra,
        QualityPreset::High,
    ] {
        let c = resolve_ceiling(preset, &GpuProfile::UNKNOWN);
        assert_eq!(
            c.planar_reflection_resolution,
            PassResolution::Full,
            "{preset:?}"
        );
    }
    for preset in [QualityPreset::Medium, QualityPreset::Low] {
        let c = resolve_ceiling(preset, &GpuProfile::UNKNOWN);
        assert_eq!(
            c.planar_reflection_resolution,
            PassResolution::Half,
            "{preset:?}"
        );
    }
}

#[test]
fn ssgi_caps_clamp_down_only() {
    // The no-ceiling values are the engine maxima, so any authored value
    // stands under them.
    assert_eq!(QualityCeiling::NONE.ssgi_rays, 4);
    assert_eq!(QualityCeiling::NONE.ssgi_resolution, PassResolution::Full);
    // The coarser resolution is the higher divisor (lower quality), and an
    // equal input is returned as-is.
    assert_eq!(
        PassResolution::Full.max(PassResolution::Quarter),
        PassResolution::Quarter
    );
    assert_eq!(
        PassResolution::Half.max(PassResolution::Half),
        PassResolution::Half
    );
    // Ultra allows a second ray; Low caps hard.
    let ultra = resolve_ceiling(QualityPreset::Ultra, &GpuProfile::UNKNOWN);
    assert_eq!(ultra.ssgi_rays, 2);
    assert_eq!(ultra.ssgi_resolution, PassResolution::Full);
    // High traces enough for a still scene's bounce to settle.
    let high = resolve_ceiling(QualityPreset::High, &GpuProfile::UNKNOWN);
    assert_eq!(high.ssgi_rays, 2);
    assert_eq!(high.ssgi_resolution, PassResolution::Half);
    let low = resolve_ceiling(QualityPreset::Low, &GpuProfile::UNKNOWN);
    assert_eq!(low.ssgi_rays, 1);
    assert_eq!(low.ssgi_resolution, PassResolution::Quarter);
}

#[test]
fn low_disables_the_expensive_effects() {
    // Resolve through the public path so the assertions are on a runtime
    // value, not the `const QualityCeiling::LOW` directly.
    let low = resolve_ceiling(QualityPreset::Low, &GpuProfile::UNKNOWN);
    assert!(!low.ssr);
    assert!(!low.ssgi);
    assert!(!low.ray_traced_reflections);
    assert!(!low.ssao);
    // Low caps anti-aliasing at FXAA: it keeps edges smooth nearly for free
    // but skips TAA's velocity pre-pass and history buffer. Auto-exposure is
    // cheap enough to keep on.
    assert_eq!(low.aa_mode, AaMode::Fxaa);
    assert!(low.auto_exposure);
}

#[test]
fn aa_mode_clamps_down_only() {
    // The no-ceiling cap is TAA (the maximum), so any authored mode stands.
    assert_eq!(QualityCeiling::NONE.aa_mode, AaMode::Taa);
    assert_eq!(
        clamp_aa_mode(AaMode::Taa, QualityCeiling::NONE.aa_mode),
        AaMode::Taa
    );
    // A lower cap forces a more expensive authored mode down to it, but
    // never raises a cheaper authored mode up.
    assert_eq!(clamp_aa_mode(AaMode::Taa, AaMode::Fxaa), AaMode::Fxaa);
    assert_eq!(clamp_aa_mode(AaMode::Fxaa, AaMode::Taa), AaMode::Fxaa);
    assert_eq!(clamp_aa_mode(AaMode::Fxaa, AaMode::Off), AaMode::Off);
    assert_eq!(clamp_aa_mode(AaMode::Off, AaMode::Taa), AaMode::Off);
    assert_eq!(clamp_aa_mode(AaMode::Msaa, AaMode::Fxaa), AaMode::Fxaa);
    assert_eq!(clamp_aa_mode(AaMode::Msaa, AaMode::Taa), AaMode::Msaa);
    // Ultra imposes the maximum (no clamp); Low caps at FXAA.
    let ultra = resolve_ceiling(QualityPreset::Ultra, &GpuProfile::UNKNOWN);
    assert_eq!(ultra.aa_mode, AaMode::Taa);
    let low = resolve_ceiling(QualityPreset::Low, &GpuProfile::UNKNOWN);
    assert_eq!(low.aa_mode, AaMode::Fxaa);
}

#[test]
fn auto_label_annotates_the_resolved_tier() {
    // Auto shows the tier it resolved to, so the user sees the auto choice.
    assert_eq!(
        preset_label(
            QualityPreset::Auto,
            &profile_with_tier(GpuTier::MidDiscrete)
        ),
        "Auto (High)"
    );
    assert_eq!(
        preset_label(QualityPreset::Auto, &profile_with_tier(GpuTier::Integrated)),
        "Auto (Low)"
    );
    // An unclassified GPU resolves to the mid tier, and says so.
    assert_eq!(
        preset_label(QualityPreset::Auto, &profile_with_tier(GpuTier::Unknown)),
        "Auto (Medium)"
    );
    // A named preset is just its own name, hardware-independent.
    assert_eq!(
        preset_label(
            QualityPreset::Ultra,
            &profile_with_tier(GpuTier::Integrated)
        ),
        "Ultra"
    );
    // The Auto suffix tracks the resolved ceiling.
    for tier in [
        GpuTier::Integrated,
        GpuTier::EntryDiscrete,
        GpuTier::MidDiscrete,
        GpuTier::HighDiscrete,
    ] {
        let profile = profile_with_tier(tier);
        let suffix = auto_tier(&profile).0;
        assert_eq!(
            preset_label(QualityPreset::Auto, &profile),
            format!("Auto ({suffix})")
        );
    }
}

#[test]
fn more_aggressive_picks_the_lower_resolution() {
    // Higher index = more aggressive (lower internal resolution).
    assert_eq!(
        more_aggressive_upscale(UpscaleQuality::Quality, UpscaleQuality::Performance),
        UpscaleQuality::Performance
    );
    assert_eq!(
        more_aggressive_upscale(UpscaleQuality::UltraPerformance, UpscaleQuality::Balanced),
        UpscaleQuality::UltraPerformance
    );
    // Equal inputs return that quality; a ceiling of Quality never raises.
    assert_eq!(
        more_aggressive_upscale(UpscaleQuality::Balanced, UpscaleQuality::Quality),
        UpscaleQuality::Balanced
    );
}

#[test]
fn only_full_resolution_tiers_trace_water() {
    let cases = [
        (QualityPreset::Custom, true),
        (QualityPreset::Ultra, true),
        (QualityPreset::High, false),
        (QualityPreset::Medium, false),
        (QualityPreset::Low, false),
    ];
    for (preset, traces) in cases {
        let ceiling = resolve_ceiling(preset, &GpuProfile::UNKNOWN);
        assert_eq!(ceiling.water_trace(), traces, "{}", preset.name());
    }
}

#[test]
fn every_tier_below_ultra_upscales_a_high_resolution_output() {
    let high = profile_with_tier(GpuTier::MidDiscrete);
    let retina = [3200, 1800];
    assert!(auto_upscaling(QualityPreset::Auto, &high, retina));
    for tier in [
        GpuTier::Integrated,
        GpuTier::Unknown,
        GpuTier::EntryDiscrete,
    ] {
        assert!(auto_upscaling(
            QualityPreset::Auto,
            &profile_with_tier(tier),
            retina
        ));
    }
    // The top tier renders natively at any size.
    let ultra = profile_with_tier(GpuTier::HighDiscrete);
    assert!(!auto_upscaling(QualityPreset::Auto, &ultra, [7680, 4320]));
    // 2560x1440 itself is not high resolution; one pixel more is.
    assert!(!auto_upscaling(QualityPreset::Auto, &high, [2560, 1440]));
    assert!(!auto_upscaling(QualityPreset::Auto, &high, [1600, 900]));
    assert!(auto_upscaling(QualityPreset::Auto, &high, [2561, 1440]));
    // A named tier below Ultra upscales the same way; Ultra renders natively
    // and Custom keeps the world's choice.
    for preset in [
        QualityPreset::Low,
        QualityPreset::Medium,
        QualityPreset::High,
    ] {
        assert!(auto_upscaling(preset, &ultra, retina), "{preset:?}");
        assert!(!auto_upscaling(preset, &ultra, [2560, 1440]), "{preset:?}");
    }
    for preset in [QualityPreset::Ultra, QualityPreset::Custom] {
        assert!(!auto_upscaling(preset, &high, retina), "{preset:?}");
    }
}
