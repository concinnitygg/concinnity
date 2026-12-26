use super::light::{
    CLUSTER_DECAL_MASK_WORDS, CLUSTER_DECAL_SUMMARY_WORDS, CLUSTER_GRID_X, CLUSTER_GRID_Y,
    CLUSTER_GRID_Z, CLUSTER_LIGHT_LIST_STRIDE, CLUSTER_PROBE_MASK_WORDS, MAX_CLUSTERED_PROBES,
    MAX_LIGHTS_PER_CLUSTER,
};
use super::post::DEPTH_VIEW_UNLIMITED_SPAN;
use super::*;
use crate::render::shader::consts;
use crate::test_support::draw_object;
use alloc::vec;
use alloc::vec::Vec;
use concinnity_core::math::SaturatingFrom;
use core::mem::{offset_of, size_of};

// The two reserved entries sit past the real textures in a fixed order, so
// the resolvers and every backend's pool construction agree.
#[test]
fn the_fallbacks_follow_the_real_textures_in_order() {
    let texture_count = 4;
    assert_eq!(normal_pool_index(NO_NORMAL_MAP_SLOT, texture_count), 4);
    assert_eq!(albedo_pool_index(NO_ALBEDO_SLOT, texture_count), 5);
    assert_eq!(
        FALLBACK_TEXTURE_COUNT, 2,
        "the pool reserves exactly the flat-normal and white entries"
    );
}

#[test]
fn draw_indices_round_trip_through_usize() {
    assert_eq!(DrawIndex::from_usize(7), DrawIndex(7));
    assert_eq!(DrawIndex(7).index(), 7);
    assert_eq!(SkinnedIndex::from_usize(3).index(), 3);
    let max = u32::MAX as usize;
    assert_eq!(DrawIndex::from_usize(max).0, u32::MAX);
    assert_eq!(alloc::format!("{}", SkinnedIndex(12)), "12");
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "DrawIndex does not fit in a u32")]
fn a_draw_index_past_u32_is_caught_in_debug() {
    let _ = DrawIndex::from_usize(u32::MAX as usize + 1);
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "SkinnedIndex does not fit in a u32")]
fn a_skinned_index_past_u32_is_caught_in_debug() {
    let _ = SkinnedIndex::from_usize(u32::MAX as usize + 1);
}

// A clone copies an existing draw object, so a world with none reserves no
// clone records; that is what keeps the GPU-driven path off for a
// menu-only world.
#[test]
fn the_clone_reserve_is_empty_without_build_time_objects() {
    assert_eq!(clone_reserve(0), 0);
    assert_eq!(clone_reserve(1), MAX_CLONE_DRAWS);
    assert_eq!(clone_reserve(500), MAX_CLONE_DRAWS);
}

// Only resident objects past the build-time count hold a runtime record, so
// a retired slot frees its record and build-time objects never count.
#[test]
fn the_runtime_reserve_counts_resident_runtime_objects_only() {
    let resident = draw_object();
    let mut retired = draw_object();
    retired.resident = false;
    let n_objects = 2;
    let objects = vec![
        draw_object(),
        draw_object(),
        resident,
        retired,
        draw_object(),
    ];
    assert!(!runtime_reserve_full(&objects, n_objects, 3));
    assert!(runtime_reserve_full(&objects, n_objects, 2));
    assert!(runtime_reserve_full(&objects, n_objects, 0));
    assert!(!runtime_reserve_full(&objects[..n_objects], n_objects, 1));
}

// The regression this fixes: slot 0 is a real handle, so an unset albedo
// encoded as 0 sampled whichever texture the world declared first. Only the
// sentinel may reach the white entry.
#[test]
fn an_unset_albedo_resolves_to_white_and_slot_zero_stays_a_real_texture() {
    let texture_count = 4;
    assert_eq!(albedo_pool_index(0, texture_count), 0);
    assert_ne!(
        albedo_pool_index(NO_ALBEDO_SLOT, texture_count),
        albedo_pool_index(0, texture_count)
    );
}

// A stale slot past the pool still has to land on a real texture rather
// than run off the end or be mistaken for the sentinel.
#[test]
fn an_out_of_range_albedo_clamps_into_the_real_textures() {
    assert_eq!(albedo_pool_index(9, 4), 3);
    assert_eq!(albedo_pool_index(0, 0), 0);
}

// Three (vec3, scalar) lanes, the two colors, then twelve scalars, the last
// three the emitter's bursts and its sprites' shape; 128 bytes, Vulkan's
// whole push range.
#[test]
fn particle_params_layout_matches_the_shader() {
    assert_eq!(size_of::<ParticleParams>(), 128);
    assert_eq!(offset_of!(ParticleParams, position), 0);
    assert_eq!(offset_of!(ParticleParams, spread_cos), 12);
    assert_eq!(offset_of!(ParticleParams, direction), 16);
    assert_eq!(offset_of!(ParticleParams, speed_min), 28);
    assert_eq!(offset_of!(ParticleParams, gravity), 32);
    assert_eq!(offset_of!(ParticleParams, speed_max), 44);
    assert_eq!(offset_of!(ParticleParams, color_start), 48);
    assert_eq!(offset_of!(ParticleParams, color_end), 64);
    assert_eq!(offset_of!(ParticleParams, lifetime_min), 80);
    assert_eq!(offset_of!(ParticleParams, lifetime_max), 84);
    assert_eq!(offset_of!(ParticleParams, size_start), 88);
    assert_eq!(offset_of!(ParticleParams, size_end), 92);
    assert_eq!(offset_of!(ParticleParams, dt), 96);
    assert_eq!(offset_of!(ParticleParams, spawn_count), 100);
    assert_eq!(offset_of!(ParticleParams, spawn_first), 104);
    assert_eq!(offset_of!(ParticleParams, random_seed), 108);
    assert_eq!(offset_of!(ParticleParams, max_particles), 112);
    assert_eq!(offset_of!(ParticleParams, bursts), 116);
    assert_eq!(offset_of!(ParticleParams, stretch), 120);
    assert_eq!(offset_of!(ParticleParams, size_variance), 124);
}

// Three float4 lanes of scalars after the four vector lanes; the
// pre-exposure opens the last one.
#[test]
fn fog_params_layout_matches_the_shader() {
    assert_eq!(size_of::<FogParams>(), 176);
    assert_eq!(offset_of!(FogParams, color), 64);
    assert_eq!(offset_of!(FogParams, cam_pos), 80);
    assert_eq!(offset_of!(FogParams, sun_dir), 96);
    assert_eq!(offset_of!(FogParams, sun_color), 112);
    assert_eq!(offset_of!(FogParams, density), 128);
    assert_eq!(offset_of!(FogParams, ambient), 148);
    assert_eq!(offset_of!(FogParams, viewport), 152);
    assert_eq!(offset_of!(FogParams, inv_max_distance), 160);
    assert_eq!(offset_of!(FogParams, pre_exposure), 164);
    assert_eq!(offset_of!(FogParams, _pad3), 168);
}

// Twenty-one scalars: the post tunables with the grade, the fade, the view
// selector, the depth view's two distances, the reactive flag, and the
// night-vision weight and luminance scale.
#[test]
fn composite_params_layout_matches_shaders() {
    assert_eq!(size_of::<CompositeParams>(), 84);
    assert_eq!(offset_of!(CompositeParams, post), 0);
    assert_eq!(size_of::<PostProcessParams>(), 56);
    assert_eq!(offset_of!(PostProcessParams, exposure), 12);
    assert_eq!(offset_of!(PostProcessParams, fxaa), 32);
    assert_eq!(offset_of!(PostProcessParams, grade), 36);
    assert_eq!(offset_of!(CompositeParams, fade), 56);
    assert_eq!(offset_of!(CompositeParams, view_mode), 60);
    assert_eq!(offset_of!(CompositeParams, depth_near), 64);
    assert_eq!(offset_of!(CompositeParams, depth_far), 68);
    assert_eq!(offset_of!(CompositeParams, reactive_valid), 72);
    assert_eq!(offset_of!(CompositeParams, night_vision), 76);
    assert_eq!(offset_of!(CompositeParams, night_nits), 80);
}

#[test]
fn the_depth_view_spans_near_to_the_view_distance() {
    assert_eq!(
        CompositeParams::depth_view_range(0.05, Some(400.0)),
        (0.05, 400.0)
    );
    assert_eq!(
        CompositeParams::depth_view_range(0.05, None),
        (0.05, DEPTH_VIEW_UNLIMITED_SPAN)
    );
    // Degenerate inputs still give the log ramp a span.
    assert_eq!(
        CompositeParams::depth_view_range(0.0, Some(0.0)),
        (1e-3, 2e-3)
    );
    assert_eq!(
        CompositeParams::depth_view_range(1.0, Some(0.5)),
        (1.0, 2.0)
    );
}

// The plain parameters show the scene untouched, with the depth range and
// the night-vision luminance the inputs give.
#[test]
fn plain_composite_params_show_the_scene_as_it_is() {
    let post = PostProcessParams {
        bloom_intensity: 0.0,
        bloom_threshold: 1.0,
        bloom_knee: 0.5,
        exposure: 0.25,
        vignette: 0.0,
        lut_strength: 0.0,
        hdr_output: 0.0,
        pq_output: 0.0,
        fxaa: 0.0,
        grade: ColorGradeParams::NEUTRAL,
    };
    let view = CompositeView {
        near: 0.05,
        view_distance: Some(400.0),
        sunlight: 2.0,
        exposure: 0.5,
    };
    let params = CompositeParams::plain(post, view);
    assert_eq!(params.post.exposure, 0.25);
    assert_eq!((params.fade, params.view_mode), (0.0, 0));
    assert_eq!((params.reactive_valid, params.night_vision), (0.0, 0.0));
    assert_eq!((params.depth_near, params.depth_far), (0.05, 400.0));
    assert_eq!(
        params.night_nits,
        crate::gfx::auto_exposure::nits_per_exposed(2.0, 0.5)
    );
}

// Every (vec3, scalar) pair shares one 16-byte lane, as the shader's float4
// spelling does.
#[test]
fn cluster_params_layout_matches_shaders() {
    assert_eq!(size_of::<ClusterParams>(), 144);
    assert_eq!(offset_of!(ClusterParams, inv_view_proj), 0);
    assert_eq!(offset_of!(ClusterParams, cam_pos), 64);
    assert_eq!(offset_of!(ClusterParams, z_near), 76);
    assert_eq!(offset_of!(ClusterParams, view_forward), 80);
    assert_eq!(offset_of!(ClusterParams, z_far), 92);
    assert_eq!(offset_of!(ClusterParams, grid_x), 96);
    assert_eq!(offset_of!(ClusterParams, grid_y), 100);
    assert_eq!(offset_of!(ClusterParams, grid_z), 104);
    assert_eq!(offset_of!(ClusterParams, num_lights), 108);
    assert_eq!(offset_of!(ClusterParams, screen_w), 112);
    assert_eq!(offset_of!(ClusterParams, screen_h), 116);
    assert_eq!(offset_of!(ClusterParams, use_clusters), 120);
    assert_eq!(offset_of!(ClusterParams, num_probes), 124);
    assert_eq!(offset_of!(ClusterParams, num_decals), 128);
    assert_eq!(offset_of!(ClusterParams, first_decal), 132);
}

#[test]
fn cluster_params_for_camera_fills_every_field() {
    let mut view = crate::transform::IDENTITY;
    // Camera looking down -X: view row 2 (the backward axis) is +X.
    view[0][2] = 1.0;
    view[2][2] = 0.0;
    let camera = ClusterCamera {
        view,
        proj: crate::transform::IDENTITY,
        position: [1.0, 2.0, 3.0],
        near: 0.0,
        range: 500.0,
        width: 1920,
        height: 1080,
    };
    let p = ClusterParams::for_camera(&camera, 7, 3, 5);
    assert_eq!(
        p.inv_view_proj,
        crate::transform::mat4_inverse(crate::transform::mat4_mul(
            crate::transform::IDENTITY,
            view
        ))
    );
    assert_eq!(p.cam_pos, [1.0, 2.0, 3.0]);
    assert_eq!(p.z_near, 1e-3, "near clamps off zero");
    assert_eq!(p.view_forward, [-1.0, 0.0, 0.0]);
    assert_eq!(p.z_far, 500.0);
    assert_eq!(
        (p.grid_x, p.grid_y, p.grid_z),
        (CLUSTER_GRID_X, CLUSTER_GRID_Y, CLUSTER_GRID_Z)
    );
    assert_eq!((p.num_lights, p.num_probes, p.use_clusters), (7, 3, 1));
    assert_eq!(p.num_decals, 5);
    assert_eq!((p.screen_w, p.screen_h), (1920.0, 1080.0));

    let off = ClusterParams::for_camera(&camera, -1, 0, 0);
    assert_eq!((off.num_lights, off.use_clusters), (0, 0));
    let probes_only = ClusterParams::for_camera(&camera, 0, 1, 0);
    assert_eq!((probes_only.num_lights, probes_only.use_clusters), (0, 1));
    let decals_only = ClusterParams::for_camera(&camera, 0, 0, 2);
    assert_eq!((decals_only.num_decals, decals_only.use_clusters), (2, 1));

    // A second view's own decals turn the clusters on or off for it.
    let own = off.with_decals(40, 6);
    assert_eq!(
        (own.first_decal, own.num_decals, own.use_clusters),
        (40, 6, 1)
    );
    assert_eq!(own.with_decals(46, 0).use_clusters, 0);
}

#[test]
fn cluster_params_with_camera_keeps_the_counts_and_moves_the_grid() {
    let main = ClusterCamera {
        view: crate::transform::IDENTITY,
        proj: crate::transform::IDENTITY,
        position: [0.0; 3],
        near: 0.1,
        range: 100.0,
        width: 1920,
        height: 1080,
    };
    let mut other_view = crate::transform::IDENTITY;
    other_view[0][2] = 1.0;
    other_view[2][2] = 0.0;
    let other = ClusterCamera {
        view: other_view,
        position: [4.0, 5.0, 6.0],
        near: 0.2,
        range: 40.0,
        width: 960,
        height: 540,
        ..main
    };
    let base = ClusterParams::for_camera(&main, 9, 2, 0);
    let moved = base.with_camera(&other);
    let direct = ClusterParams::for_camera(&other, 9, 2, 0);
    assert_eq!(bytemuck::bytes_of(&moved), bytemuck::bytes_of(&direct));
    assert_eq!(
        (moved.num_lights, moved.num_probes, moved.use_clusters),
        (9, 2, 1)
    );
}

// `cluster_types.hlsl` hardcodes the list layout every cluster reader and
// the binning kernel share, so it must track the values the CPU sizes the
// buffer with.
#[test]
fn cluster_list_constants_match_shaders() {
    let src = crate::render::shader::embedded::CLUSTER_TYPES;
    for (name, value) in [
        ("CLUSTER_LIGHT_LIST_STRIDE", CLUSTER_LIGHT_LIST_STRIDE),
        ("MAX_LIGHTS_PER_CLUSTER", MAX_LIGHTS_PER_CLUSTER),
        ("CLUSTER_PROBE_MASK_WORDS", CLUSTER_PROBE_MASK_WORDS),
        ("MAX_CLUSTERED_PROBES", MAX_CLUSTERED_PROBES),
        ("CLUSTER_DECAL_MASK_WORDS", CLUSTER_DECAL_MASK_WORDS),
        ("CLUSTER_DECAL_SUMMARY_WORDS", CLUSTER_DECAL_SUMMARY_WORDS),
    ] {
        assert_eq!(
            consts::uint(src, name),
            value as usize,
            "cluster_types.hlsl {name} drifted from render_types"
        );
    }
}

// The light and shadow blocks' array lengths, which every pass that splices
// `light_types.hlsl` sizes them by.
#[test]
fn light_limits_match_shaders() {
    let src = crate::render::shader::embedded::LIGHT_TYPES;
    for (name, value) in [
        ("MAX_DIRECTIONAL_LIGHTS", MAX_DIRECTIONAL_LIGHTS),
        ("MAX_POINT_LIGHTS", MAX_POINT_LIGHTS),
        ("MAX_SKY_OCCLUDERS", MAX_SKY_OCCLUDERS),
        ("NUM_SHADOW_CASCADES", NUM_SHADOW_CASCADES),
    ] {
        assert_eq!(consts::uint(src, name), value, "{name}");
    }
}

// The light block: four 32-byte directional and eight 32-byte point records,
// the four scalars, then the float4 occluder array on its 16-byte boundary and
// the occluder count padded to a whole row.
#[test]
fn light_uniforms_layout_matches_msl() {
    assert_eq!(size_of::<DirectionalLightData>(), 32);
    assert_eq!(size_of::<PointLightData>(), 32);
    assert_eq!(offset_of!(LightUniforms, directional), 0);
    assert_eq!(offset_of!(LightUniforms, point), 128);
    assert_eq!(offset_of!(LightUniforms, num_directional), 384);
    assert_eq!(offset_of!(LightUniforms, num_point), 388);
    assert_eq!(offset_of!(LightUniforms, ambient_intensity), 392);
    assert_eq!(offset_of!(LightUniforms, num_local_lights), 396);
    assert_eq!(offset_of!(LightUniforms, sky_occluders), 400);
    assert_eq!(offset_of!(LightUniforms, num_sky_occluders), 528);
    assert_eq!(offset_of!(LightUniforms, _pad), 532);
    assert_eq!(size_of::<LightUniforms>(), 544);
}

#[test]
fn draw_flags_match_shaders() {
    let src = crate::render::shader::embedded::OBJECT_COMMON;
    for (name, value) in [
        ("DRAW_ENABLED", DrawArgsFlags::ENABLED),
        ("DRAW_CULLABLE", DrawArgsFlags::CULLABLE),
        ("DRAW_NO_HISTORY", DrawArgsFlags::NO_HISTORY),
        ("DRAW_PLANET_TILE", DrawArgsFlags::PLANET_TILE),
        ("DRAW_SHADOW_ONLY", DrawArgsFlags::SHADOW_ONLY),
        ("DRAW_BUCKET_SHIFT", DrawArgsFlags::BUCKET_SHIFT),
    ] {
        assert_eq!(consts::uint(src, name), value as usize, "{name}");
    }
}

// The SSR resolve's push block. `sky_rot` is a float4 array, so it needs
// the 16-byte boundary the matrix ahead of it already lands on.
#[test]
fn ssr_params_layout_matches_shaders() {
    assert_eq!(size_of::<SsrParams>(), 176);
    assert_eq!(offset_of!(SsrParams, intensity), 0);
    assert_eq!(offset_of!(SsrParams, max_distance), 4);
    assert_eq!(offset_of!(SsrParams, tan_half_fov_y), 8);
    assert_eq!(offset_of!(SsrParams, aspect), 12);
    assert_eq!(offset_of!(SsrParams, stride), 16);
    assert_eq!(offset_of!(SsrParams, thickness), 20);
    assert_eq!(offset_of!(SsrParams, prefilter_mip_count), 24);
    assert_eq!(offset_of!(SsrParams, pre_exposure), 28);
    assert_eq!(offset_of!(SsrParams, inv_view), 32);
    assert_eq!(offset_of!(SsrParams, sky_rot), 96);
    assert_eq!(offset_of!(SsrParams, scope), 144);
    assert_eq!(size_of::<SsrParams>() % 16, 0);
}

// The composite's environment block: five scalars padded to a row, the
// matrix and the rows on their 16-byte boundaries, then the scope.
#[test]
fn reflection_env_params_layout_matches_shaders() {
    assert_eq!(size_of::<ReflectionEnvParams>(), 176);
    assert_eq!(offset_of!(ReflectionEnvParams, intensity), 0);
    assert_eq!(offset_of!(ReflectionEnvParams, tan_half_fov_y), 4);
    assert_eq!(offset_of!(ReflectionEnvParams, aspect), 8);
    assert_eq!(offset_of!(ReflectionEnvParams, prefilter_mip_count), 12);
    assert_eq!(offset_of!(ReflectionEnvParams, pre_exposure), 16);
    assert_eq!(offset_of!(ReflectionEnvParams, _pad), 20);
    assert_eq!(offset_of!(ReflectionEnvParams, trace_offset), 24);
    assert_eq!(offset_of!(ReflectionEnvParams, inv_view), 32);
    assert_eq!(offset_of!(ReflectionEnvParams, sky_rot), 96);
    assert_eq!(offset_of!(ReflectionEnvParams, scope), 144);
}

// The reflection scope every reflection block carries: a float4, two
// scalars, then a float2 on its 8-byte boundary.
#[test]
fn reflection_scope_layout_matches_shaders() {
    assert_eq!(size_of::<ReflectionScopeGpu>(), 32);
    assert_eq!(offset_of!(ReflectionScopeGpu, rect), 0);
    assert_eq!(offset_of!(ReflectionScopeGpu, whole), 16);
    assert_eq!(offset_of!(ReflectionScopeGpu, prop), 20);
    assert_eq!(offset_of!(ReflectionScopeGpu, ramp), 24);
}

#[test]
fn ssao_params_layout_matches_shaders() {
    assert_eq!(size_of::<SsaoParams>(), 32);
    assert_eq!(offset_of!(SsaoParams, radius), 0);
    assert_eq!(offset_of!(SsaoParams, intensity), 4);
    assert_eq!(offset_of!(SsaoParams, tan_half_fov_y), 8);
    assert_eq!(offset_of!(SsaoParams, aspect), 12);
    assert_eq!(offset_of!(SsaoParams, reach), 16);
    assert_eq!(offset_of!(SsaoParams, fade_scale), 20);
    assert_eq!(offset_of!(SsaoParams, fade_bias), 24);
    assert_eq!(offset_of!(SsaoParams, _pad), 28);
}

#[test]
fn ssgi_params_layout_matches_shaders() {
    assert_eq!(size_of::<SsgiParams>(), 48);
    assert_eq!(offset_of!(SsgiParams, intensity), 0);
    assert_eq!(offset_of!(SsgiParams, max_distance), 4);
    assert_eq!(offset_of!(SsgiParams, tan_half_fov_y), 8);
    assert_eq!(offset_of!(SsgiParams, aspect), 12);
    assert_eq!(offset_of!(SsgiParams, thickness_per_depth), 16);
    assert_eq!(offset_of!(SsgiParams, history_valid), 20);
    assert_eq!(offset_of!(SsgiParams, rays), 24);
    assert_eq!(offset_of!(SsgiParams, frame), 28);
    assert_eq!(offset_of!(SsgiParams, levels), 32);
    assert_eq!(offset_of!(SsgiParams, gi_scale), 36);
    assert_eq!(offset_of!(SsgiParams, history_scale), 40);
    assert_eq!(offset_of!(SsgiParams, min_thickness), 44);
}

// The RT kernel's parameter block, with every vec3 padded to a float4.
#[test]
fn rt_params_layout_matches_shaders() {
    assert_eq!(size_of::<RtParams>(), 912);
    assert_eq!(offset_of!(RtParams, intensity), 0);
    assert_eq!(offset_of!(RtParams, max_distance), 4);
    assert_eq!(offset_of!(RtParams, tan_half_fov_y), 8);
    assert_eq!(offset_of!(RtParams, aspect), 12);
    assert_eq!(offset_of!(RtParams, prefilter_mip_count), 16);
    assert_eq!(offset_of!(RtParams, sun_shadows), 20);
    assert_eq!(offset_of!(RtParams, trace_divisor), 24);
    assert_eq!(offset_of!(RtParams, pre_exposure), 28);
    assert_eq!(offset_of!(RtParams, cam_pos), 32);
    assert_eq!(offset_of!(RtParams, sun_dir), 48);
    assert_eq!(offset_of!(RtParams, sun_color), 64);
    assert_eq!(offset_of!(RtParams, inv_view), 80);
    assert_eq!(offset_of!(RtParams, sky_rot), 144);
    assert_eq!(offset_of!(RtParams, level), 192);
    assert_eq!(offset_of!(RtParams, sky_listed), 816);
    assert_eq!(offset_of!(RtParams, _pad), 820);
    assert_eq!(offset_of!(RtParams, trace_offset), 824);
    assert_eq!(offset_of!(RtParams, frame), 832);
    assert_eq!(offset_of!(RtParams, ground), 848);
    assert_eq!(offset_of!(RtParams, scope), 880);
    assert_eq!(size_of::<RtParams>() % 16, 0);
}

#[test]
fn reflection_denoise_params_layout_matches_shaders() {
    assert_eq!(size_of::<ReflectionDenoiseParams>(), 128);
    assert_eq!(offset_of!(ReflectionDenoiseParams, reproject), 0);
    assert_eq!(offset_of!(ReflectionDenoiseParams, world_x), 64);
    assert_eq!(offset_of!(ReflectionDenoiseParams, trace_offset_x), 76);
    assert_eq!(offset_of!(ReflectionDenoiseParams, world_y), 80);
    assert_eq!(offset_of!(ReflectionDenoiseParams, trace_offset_y), 92);
    assert_eq!(offset_of!(ReflectionDenoiseParams, world_z), 96);
    assert_eq!(offset_of!(ReflectionDenoiseParams, trace_divisor), 108);
    assert_eq!(offset_of!(ReflectionDenoiseParams, tan_half_fov_y), 112);
    assert_eq!(offset_of!(ReflectionDenoiseParams, aspect), 116);
    assert_eq!(offset_of!(ReflectionDenoiseParams, history_valid), 120);
    assert_eq!(offset_of!(ReflectionDenoiseParams, history_scale), 124);
}

#[test]
fn level_layer_layout_matches_shaders() {
    assert_eq!(size_of::<LevelLayerGpu>(), 80);
    assert_eq!(offset_of!(LevelLayerGpu, shape), 0);
    assert_eq!(offset_of!(LevelLayerGpu, extent), 16);
    assert_eq!(offset_of!(LevelLayerGpu, body), 32);
    assert_eq!(offset_of!(LevelLayerGpu, surface), 48);
    assert_eq!(offset_of!(LevelLayerGpu, column), 64);
    let src = crate::render::shader::embedded::LEVEL_LAYER;
    assert_eq!(consts::uint(src, "LEVEL_LAYERS"), MAX_LEVEL_LAYERS);
}

#[test]
fn ground_bound_layout_matches_shaders() {
    assert_eq!(size_of::<GroundBoundGpu>(), 32);
    assert_eq!(offset_of!(GroundBoundGpu, sphere), 0);
    assert_eq!(offset_of!(GroundBoundGpu, camera), 16);
}

#[test]
fn reflection_miss_layout_matches_shaders() {
    assert_eq!(size_of::<ReflectionMissGpu>(), 64);
    assert_eq!(offset_of!(ReflectionMissGpu, pixel), 0);
    assert_eq!(offset_of!(ReflectionMissGpu, dir), 4);
    assert_eq!(offset_of!(ReflectionMissGpu, weight), 16);
    assert_eq!(offset_of!(ReflectionMissGpu, spread), 28);
    assert_eq!(offset_of!(ReflectionMissGpu, rest), 32);
    assert_eq!(offset_of!(ReflectionMissGpu, reach), 44);
    assert_eq!(offset_of!(ReflectionMissGpu, sunlit), 48);
    assert_eq!(offset_of!(ReflectionMissGpu, kind), 60);
}

#[test]
fn level_surfaces_layout_matches_shaders() {
    assert_eq!(size_of::<LevelSurfacesGpu>(), 624);
    assert_eq!(offset_of!(LevelSurfacesGpu, layers), 0);
    assert_eq!(offset_of!(LevelSurfacesGpu, waves), 320);
    assert_eq!(size_of::<LevelWavesGpu>(), 304);
    assert_eq!(offset_of!(LevelWavesGpu, anchor), 0);
    assert_eq!(offset_of!(LevelWavesGpu, shape), 16);
    assert_eq!(offset_of!(LevelWavesGpu, layers), 32);
    assert_eq!(offset_of!(LevelWavesGpu, inv_lengths), 48);
    assert_eq!(offset_of!(LevelWavesGpu, face_rows), 64);
    assert_eq!(offset_of!(LevelWavesGpu, face_offsets), 208);
    let src = crate::render::shader::embedded::LEVEL_WAVES;
    assert_eq!(consts::uint(src, "LEVEL_WAVE_FACES"), LEVEL_WAVE_FACES);
    assert_eq!(
        consts::uint(src, "LEVEL_WAVE_CASCADES"),
        crate::environment::water::ocean::MAX_OCEAN_CASCADES
    );
}

#[test]
fn gpu_object_data_layout_matches_shaders() {
    // `object_common.hlsl` spells each (vec3, scalar)
    // pair as one 16-byte lane; the four indices fill the lane between the
    // material block and the cull bounds.
    assert_eq!(size_of::<GpuObjectData>(), 176);
    assert_eq!(offset_of!(GpuObjectData, model), 0);
    assert_eq!(offset_of!(GpuObjectData, tint), 64);
    assert_eq!(offset_of!(GpuObjectData, roughness), 76);
    assert_eq!(offset_of!(GpuObjectData, emissive), 80);
    assert_eq!(offset_of!(GpuObjectData, metallic), 92);
    assert_eq!(offset_of!(GpuObjectData, albedo_index), 96);
    assert_eq!(offset_of!(GpuObjectData, normal_index), 100);
    assert_eq!(offset_of!(GpuObjectData, emissive_map_index), 104);
    assert_eq!(offset_of!(GpuObjectData, orm_map_index), 108);
    assert_eq!(offset_of!(GpuObjectData, bb_min), 112);
    assert_eq!(offset_of!(GpuObjectData, cull_distance), 124);
    assert_eq!(offset_of!(GpuObjectData, bb_max), 128);
    assert_eq!(offset_of!(GpuObjectData, alpha_cutoff), 140);
    assert_eq!(offset_of!(GpuObjectData, params_index), 144);
    assert_eq!(offset_of!(GpuObjectData, far_field), 148);
    assert_eq!(offset_of!(FarFieldTint, canopy), 0);
    assert_eq!(offset_of!(FarFieldTint, _pad), 4);
    assert_eq!(size_of::<FarFieldTint>(), 12);
    assert_eq!(offset_of!(GpuObjectData, tile_morph), 160);
    assert_eq!(offset_of!(GpuTileMorph, vertex_base), 0);
    assert_eq!(offset_of!(GpuTileMorph, seams), 4);
    assert_eq!(offset_of!(GpuTileMorph, level), 8);
    assert_eq!(offset_of!(GpuTileMorph, planet_tile), 12);
    assert_eq!(size_of::<GpuTileMorph>(), 16);
}

#[test]
fn tile_morph_view_layout_matches_shaders() {
    // `tile_morph_types.hlsl` declares it as two float4s.
    assert_eq!(size_of::<TileMorphView>(), 32);
    assert_eq!(offset_of!(TileMorphView, eye), 0);
    assert_eq!(offset_of!(TileMorphView, level0_range), 12);
    assert_eq!(offset_of!(TileMorphView, prev_eye), 16);
    assert_eq!(offset_of!(TileMorphView, coarsest_level), 28);
}

#[test]
fn shadow_pass_push_layout_matches_shaders() {
    // `shadow.hlsl` declares the view slot padded to a float4, then the morph view.
    assert_eq!(size_of::<ShadowPassPush>(), 48);
    assert_eq!(offset_of!(ShadowPassPush, cascade_idx), 0);
    assert_eq!(offset_of!(ShadowPassPush, _pad), 4);
    assert_eq!(offset_of!(ShadowPassPush, tile_morph), 16);
}

#[test]
fn shadow_uniforms_layout_matches_shaders() {
    // `light_types.hlsl` declares the scalars and pads as one float4 lane after
    // the splits, then the clouds' four float4s and the far shadow's lanes.
    assert_eq!(size_of::<ShadowUniforms>(), 448);
    assert_eq!(offset_of!(ShadowUniforms, light_vps), 0);
    assert_eq!(offset_of!(ShadowUniforms, cascade_splits), 256);
    assert_eq!(offset_of!(ShadowUniforms, active_cascades), 272);
    assert_eq!(offset_of!(ShadowUniforms, fade_start), 276);
    assert_eq!(offset_of!(ShadowUniforms, _pad), 280);
    assert_eq!(offset_of!(ShadowUniforms, clouds), 288);
    assert_eq!(offset_of!(ShadowUniforms, far), 352);
}

#[test]
fn far_shadow_lanes_layout_matches_shaders() {
    // `light_types.hlsl` declares a float4x4, a float4 and four scalars filling
    // the last 16-byte lane.
    assert_eq!(size_of::<FarShadowLanes>(), 96);
    assert_eq!(offset_of!(FarShadowLanes, light_vp), 0);
    assert_eq!(offset_of!(FarShadowLanes, center), 64);
    assert_eq!(offset_of!(FarShadowLanes, fade_start), 80);
    assert_eq!(offset_of!(FarShadowLanes, compare_offset), 84);
    assert_eq!(offset_of!(FarShadowLanes, texel), 88);
    assert_eq!(offset_of!(FarShadowLanes, _pad), 92);
}

#[test]
fn receiver_bounds_params_layout_matches_shaders() {
    // `shadow_receivers.hlsl` declares a float4x4, three float4s and four
    // scalars filling the last 16-byte lane.
    assert_eq!(size_of::<ReceiverBoundsParams>(), 128);
    assert_eq!(offset_of!(ReceiverBoundsParams, to_light_space), 0);
    assert_eq!(offset_of!(ReceiverBoundsParams, w_row), 64);
    assert_eq!(offset_of!(ReceiverBoundsParams, band_near), 80);
    assert_eq!(offset_of!(ReceiverBoundsParams, band_far), 96);
    assert_eq!(offset_of!(ReceiverBoundsParams, width), 112);
    assert_eq!(offset_of!(ReceiverBoundsParams, height), 116);
    assert_eq!(offset_of!(ReceiverBoundsParams, groups_x), 120);
    assert_eq!(offset_of!(ReceiverBoundsParams, serial), 124);
}

#[test]
fn receiver_bounds_layout_matches_shaders() {
    // Each band is two float4s; the bounds add the serial and three pads as one
    // 16-byte lane.
    assert_eq!(size_of::<ReceiverBand>(), 32);
    assert_eq!(offset_of!(ReceiverBand, lo), 0);
    assert_eq!(offset_of!(ReceiverBand, hi), 16);
    assert_eq!(size_of::<ReceiverBands>(), 128);
    assert_eq!(offset_of!(ReceiverBands, bands), 0);
    assert_eq!(size_of::<ReceiverBounds>(), 144);
    assert_eq!(offset_of!(ReceiverBounds, bands), 0);
    assert_eq!(offset_of!(ReceiverBounds, serial), 128);
    assert_eq!(offset_of!(ReceiverBounds, _pad), 132);
}

// The receiver reduction's band count, tile and empty bound, which the CPU
// sizes the partials by and reads the bounds back through.
#[test]
fn receiver_constants_match_shaders() {
    let src = crate::render::shader::embedded::SHADOW_RECEIVERS;
    assert_eq!(consts::uint(src, "RECEIVER_BANDS"), NUM_SHADOW_CASCADES);
    assert_eq!(consts::uint(src, "RECEIVER_TILE"), RECEIVER_TILE as usize);
    assert_eq!(consts::float(src, "RECEIVER_EMPTY"), RECEIVER_EMPTY);
    assert_eq!(
        consts::uint(src, "RECEIVER_MIN_LANES"),
        RECEIVER_MIN_LANES as usize
    );
    let group = crate::render::shader::programs::abi::receivers::REDUCE_GROUP.size;
    assert_eq!(consts::uint(src, "RECEIVER_GROUP"), group[0] as usize);
}

#[test]
fn receiver_bands_are_empty_until_a_surface_falls_in() {
    assert!(ReceiverBand::EMPTY.is_empty());
    let one = ReceiverBand {
        lo: [1.0, 2.0, 3.0, 4.0],
        hi: [1.0, 2.0, 3.0, 4.0],
    };
    assert!(!one.is_empty());
    assert_eq!(receiver_tiles(1600, 900), [25, 15]);
    assert_eq!(receiver_tiles(64, 65), [1, 2]);
}

#[test]
fn view_sample_layouts_match_shaders() {
    // `view_samples.hlsl` declares eight uints for the parameters,
    // and two floats and two uints for a cell.
    assert_eq!(size_of::<ViewSampleParams>(), 32);
    assert_eq!(offset_of!(ViewSampleParams, width), 0);
    assert_eq!(offset_of!(ViewSampleParams, height), 4);
    assert_eq!(offset_of!(ViewSampleParams, cell), 8);
    assert_eq!(offset_of!(ViewSampleParams, columns), 12);
    assert_eq!(offset_of!(ViewSampleParams, rows), 16);
    assert_eq!(offset_of!(ViewSampleParams, serial), 20);
    assert_eq!(offset_of!(ViewSampleParams, spot), 24);
    assert_eq!(size_of::<ViewSampleCell>(), 16);
    assert_eq!(offset_of!(ViewSampleCell, depth), 0);
    assert_eq!(offset_of!(ViewSampleCell, nearest), 4);
    assert_eq!(offset_of!(ViewSampleCell, texel), 8);
    assert_eq!(offset_of!(ViewSampleCell, serial), 12);
}

#[test]
fn view_sample_group_matches_shaders() {
    let src = crate::render::shader::embedded::VIEW_SAMPLES;
    assert_eq!(
        consts::uint(src, "VIEW_SAMPLE_GROUP"),
        VIEW_SAMPLE_GROUP as usize
    );
    let group = crate::render::shader::programs::abi::view::SAMPLE_GROUP.size;
    assert_eq!(group, [VIEW_SAMPLE_GROUP, VIEW_SAMPLE_GROUP, 1]);
}

// Every size the depth can take is cut into at most the cells the readback
// holds, by square cells as small as that allows.
#[test]
fn the_view_sample_grid_fits_the_readback_at_any_size() {
    for [w, h] in [
        [1, 1],
        [64, 64],
        [1600, 900],
        [1920, 1080],
        [3200, 1800],
        [7680, 4320],
        [16384, 16],
        [5, 9000],
    ] {
        let grid = ViewSampleGrid::over(w, h);
        assert!(grid.cells() <= VIEW_SAMPLE_CELLS, "{w}x{h}: {grid:?}");
        assert!(grid.columns * grid.cell >= w && grid.rows * grid.cell >= h);
        if grid.cell > 1 {
            let finer = (
                grid.cell - 1,
                w.div_ceil(grid.cell - 1),
                h.div_ceil(grid.cell - 1),
            );
            assert!(finer.1 as usize * finer.2 as usize > VIEW_SAMPLE_CELLS);
        }
    }
    assert_eq!(
        ViewSampleGrid::over(1920, 1080),
        ViewSampleGrid {
            cell: 46,
            columns: 42,
            rows: 24
        }
    );
}

#[test]
fn a_view_sample_lands_inside_its_cell_and_the_depth_and_unpacks_its_texel() {
    let grid = ViewSampleGrid::over(100, 50);
    let last = grid.cells() - 1;
    for serial in 0..64 {
        let spot = grid.spot(serial);
        assert!(spot[0] < grid.cell && spot[1] < grid.cell, "{spot:?}");
        let [x, y] = grid.sample(last, spot, 100, 50);
        assert!(x < 100 && y < 50);
        assert_eq!(grid.sample(0, spot, 100, 50), spot);
    }
    let cell = ViewSampleCell {
        texel: (7 << 16) + 300,
        ..ViewSampleCell::default()
    };
    assert_eq!(cell.nearest_texel(), [300, 7]);
}

// Successive measurements spread their samples over the whole cell rather
// than returning to a few spots.
#[test]
fn successive_view_samples_cover_their_cell() {
    let grid = ViewSampleGrid {
        cell: 8,
        columns: 1,
        rows: 1,
    };
    let mut seen = [[false; 8]; 8];
    for serial in 0..256 {
        let [x, y] = grid.spot(serial);
        seen[y as usize][x as usize] = true;
    }
    let covered = seen.iter().flatten().filter(|s| **s).count();
    assert!(covered >= 56, "{covered}");
    assert_ne!(grid.spot(1), grid.spot(2));
}

// Within a sweep from any serial, the spots land on every row and column of
// their cell.
#[test]
fn a_sweep_of_view_samples_lands_on_every_row_and_column() {
    for cell in 4..=128 {
        let grid = ViewSampleGrid {
            cell,
            columns: 1,
            rows: 1,
        };
        for start in (0..3_000u32).step_by(23).chain([u32::MAX - 40]) {
            let mut hit = [vec![false; cell as usize], vec![false; cell as usize]];
            for n in 0..grid.sweep() {
                let spot = grid.spot(start.wrapping_add(n));
                for (axis, at) in spot.into_iter().enumerate() {
                    hit[axis][at as usize] = true;
                }
            }
            for (axis, rows) in hit.iter().enumerate() {
                for (row, seen) in rows.iter().enumerate() {
                    assert!(
                        *seen,
                        "cell {cell} axis {axis} from {start}: row {row} missed"
                    );
                }
            }
        }
    }
}

#[test]
fn gpu_material_params_layout_matches_shaders() {
    // `main_bindless.hlsl` declares the row as two float4s.
    assert_eq!(size_of::<GpuMaterialParams>(), 32);
    assert_eq!(offset_of!(GpuMaterialParams, values), 0);
}

#[test]
fn text_vertex_layout_matches_shaders() {
    // The text vertex buffer is consumed through a vertex descriptor whose
    // attributes sit at offsets 0 (pos), 8 (uv), 16 (color) with a 32-byte
    // stride, matching the `TextVertexIn` attribute slots in
    // `shaders/text.hlsl`.
    assert_eq!(size_of::<TextVertex>(), 32);
    assert_eq!(offset_of!(TextVertex, pos), 0);
    assert_eq!(offset_of!(TextVertex, uv), 8);
    assert_eq!(offset_of!(TextVertex, color), 16);
    assert_eq!(offset_of!(TextVertex, mode), 28);
}

#[test]
fn line_vertex_layout_matches_shaders() {
    // Consumed through a vertex descriptor whose attributes sit at offsets
    // 0 (pos), 12 (edge), 16 (color) with a 32-byte stride, matching the
    // `LineVertexIn` attribute slots in `shaders/line.hlsl`.
    assert_eq!(size_of::<LineVertex>(), 32);
    assert_eq!(offset_of!(LineVertex, pos), 0);
    assert_eq!(offset_of!(LineVertex, edge), 12);
    assert_eq!(offset_of!(LineVertex, color), 16);
}

#[test]
fn active_lod_returns_lod0_when_no_alternates() {
    let obj = draw_object();
    assert_eq!(obj.active_lod(0.0), (obj.index_offset, obj.index_count));
    assert_eq!(obj.active_lod(1000.0), (obj.index_offset, obj.index_count));
}

#[test]
fn instance_draw_args_follow_the_records_instance_by_instance() {
    let mut a = sample_cluster(vec![crate::transform::IDENTITY; 2], Vec::new());
    a.index_offset = 30;
    let mut b = sample_cluster(vec![crate::transform::IDENTITY], Vec::new());
    b.index_count = 9;
    let clusters = [a, b];
    let args = instance_draw_args(&clusters);
    assert_eq!(args.len(), instance_object_records(&clusters, 4).len());
    assert_eq!(
        args.iter()
            .map(|d| (d.index_offset, d.index_count))
            .collect::<Vec<_>>(),
        [(30, 60), (30, 60), (0, 9)]
    );
    assert!(
        args.iter()
            .all(|d| d.flags == draw_args_flags(true, true, true))
    );
}

#[test]
fn instance_object_records_expand_clamp_and_transform_bounds() {
    use crate::gfx::frustum::transform_aabb;
    let translate = |x: f32| {
        let mut m = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        m[3][0] = x;
        m
    };
    // Cluster A: 2 instances, in-range texture/normal slots, unit-cube mesh.
    let mut a = sample_cluster(vec![translate(0.0), translate(10.0)], Vec::new());
    a.texture_slot = 3;
    a.normal_map_slot = 2;
    a.local_bb_min = [0.0, 0.0, 0.0];
    a.local_bb_max = [1.0, 1.0, 1.0];
    // Cluster B: 1 instance, out-of-range slots that must clamp to the pool.
    let mut b = sample_cluster(vec![translate(5.0)], Vec::new());
    b.texture_slot = 99;
    b.normal_map_slot = 99;
    b.local_bb_min = [0.0, 0.0, 0.0];
    b.local_bb_max = [2.0, 2.0, 2.0];

    // 8 real textures in the shared pool (flat-normal fallback at slot 8).
    let recs = instance_object_records(&[a, b], 8);
    // Cluster-then-instance order: 2 from A, then 1 from B.
    assert_eq!(recs.len(), 3);
    // Shared pool addressing: albedo and a real normal map both index the pool
    // by their own handle.
    assert_eq!(recs[0].albedo_index, 3);
    assert_eq!(recs[0].normal_index, 2);
    assert_eq!(recs[1].albedo_index, 3);
    // The second instance carries its own model + translated world AABB.
    assert_eq!(recs[1].model[3][0], 10.0);
    let (exp_min, exp_max) = transform_aabb([0.0; 3], [1.0, 1.0, 1.0], translate(10.0));
    assert_eq!(recs[1].bb_min, exp_min);
    assert_eq!(recs[1].bb_max, exp_max);
    // Out-of-range slots clamp to the last real texture (7).
    assert_eq!(recs[2].albedo_index, 7);
    assert_eq!(recs[2].normal_index, 7);
}

#[test]
fn instance_object_records_map_a_missing_normal_to_the_fallback() {
    // A cluster with no normal map addresses the flat-normal fallback slot
    // (one past the last real texture), so the shader samples flat (0,0,1).
    let mut c = sample_cluster(vec![[[0.0; 4]; 4]], Vec::new());
    c.texture_slot = 1;
    c.normal_map_slot = NO_NORMAL_MAP_SLOT;
    let recs = instance_object_records(&[c], 5);
    assert_eq!(recs[0].albedo_index, 1);
    assert_eq!(recs[0].normal_index, 5);
}

#[test]
fn pack_skinned_record_pads_and_transforms_bounds() {
    use crate::gfx::frustum::transform_aabb;
    let mut model = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    model[3][0] = 10.0;
    let obj = SkinnedDrawObject {
        vertex_base: 0,
        vertex_count: 10,
        index_offset: 0,
        index_count: 30,
        model,
        texture_slot: 5,
        normal_map_slot: 2,
        material: MaterialUniforms::DEFAULT,
        visible: true,
        joint_count: 4,
        local_bb_min: [-1.0, -1.0, -1.0],
        local_bb_max: [1.0, 1.0, 1.0],
        lod_alternates: Vec::new(),
    };
    let rec = pack_skinned_record(&obj, 5, 8 + 2);
    // Model is applied after skinning (the kernel deforms into model space).
    assert_eq!(rec.model, model);
    assert_eq!(rec.albedo_index, 5);
    assert_eq!(rec.normal_index, 8 + 2);
    // No distance cutoff for skinned (frustum + Hi-Z only).
    assert_eq!(rec.cull_distance, 0.0);
    // Bind-pose half-extent 1.0, padded x2 -> 2.0, then translated +10 on x.
    let (exp_min, exp_max) = transform_aabb([-2.0, -2.0, -2.0], [2.0, 2.0, 2.0], model);
    assert_eq!(rec.bb_min, exp_min);
    assert_eq!(rec.bb_max, exp_max);
    assert_eq!(rec.bb_min[0], 8.0);
    assert_eq!(rec.bb_max[0], 12.0);
}

#[test]
fn active_lod_picks_highest_passing_threshold() {
    let mut obj = draw_object();
    obj.lod_alternates = vec![
        LodSlice {
            index_offset: 100,
            index_count: 18,
            switch_distance: 10.0,
        },
        LodSlice {
            index_offset: 200,
            index_count: 9,
            switch_distance: 25.0,
        },
        LodSlice {
            index_offset: 300,
            index_count: 3,
            switch_distance: 60.0,
        },
    ];
    // Below the first threshold → LOD0.
    assert_eq!(obj.active_lod(5.0), (obj.index_offset, obj.index_count));
    // Just past the first → LOD1.
    assert_eq!(obj.active_lod(15.0), (100, 18));
    // Between LOD2 and LOD3 thresholds → LOD2.
    assert_eq!(obj.active_lod(40.0), (200, 9));
    // Past everything → LOD3.
    assert_eq!(obj.active_lod(120.0), (300, 3));
}

fn sample_cluster(
    instances: Vec<[[f32; 4]; 4]>,
    lod_alternates: Vec<LodSlice>,
) -> InstancedCluster {
    InstancedCluster {
        vertex_offset: 0,
        vertex_count: 0,
        index_offset: 0,
        index_count: 60,
        texture_slot: 0,
        normal_map_slot: 0,
        material: MaterialUniforms::DEFAULT,
        cluster_bb_min: [f32::NAN; 3],
        cluster_bb_max: [f32::NAN; 3],
        local_bb_min: [0.0; 3],
        local_bb_max: [0.0; 3],
        cull_distance: 0.0,
        instances,
        lod_alternates,
    }
}

#[test]
fn pack_object_record_stores_caller_pool_indices() {
    // The texture-pool indices are caller-supplied (per-backend addressing)
    // and copied verbatim into the record the shader fetches.
    let obj = draw_object();
    let rec = pack_object_record(&obj, 14, 15);
    assert_eq!(rec.albedo_index, 14);
    assert_eq!(rec.normal_index, 15);
}

#[test]
fn pack_object_record_copies_transform_material_and_bounds() {
    let obj = draw_object();
    let rec = pack_object_record(&obj, 6, 7);
    assert_eq!(rec.model, obj.model);
    assert_eq!(rec.tint, obj.material.tint);
    assert_eq!(rec.roughness, obj.material.roughness);
    assert_eq!(rec.emissive, obj.material.emissive);
    assert_eq!(rec.metallic, obj.material.metallic);
    assert_eq!(rec.alpha_cutoff, obj.material.alpha_cutoff);
    assert_eq!(rec.bb_min, obj.bb_min);
    assert_eq!(rec.bb_max, obj.bb_max);
    assert_eq!(rec.cull_distance, obj.cull_distance);
    assert_eq!(rec.params_index, obj.material.params_index);
    assert_eq!(rec.far_field, obj.material.far_field);
}

#[test]
fn pack_object_record_leaves_unset_maps_and_band_empty() {
    // The trailing index slots come straight from the material; the
    // sample material leaves the emissive + ORM map indices unset (0),
    // which the shader reads as "no map", and carries no far-field band.
    let rec = pack_object_record(&draw_object(), 0, 1);
    assert_eq!(rec.emissive_map_index, 0);
    assert_eq!(rec.orm_map_index, 0);
    assert_eq!(rec.far_field, FarFieldTint::NONE);
}

#[test]
fn a_terrain_material_carries_its_band_into_the_record() {
    let mut obj = draw_object();
    obj.material.far_field = FarFieldTint::of(0x0001_0201);
    assert_eq!(
        pack_object_record(&obj, 0, 1).far_field,
        obj.material.far_field
    );
}

#[test]
fn gpu_draw_args_layout_matches_shaders() {
    // The `GpuDrawArgs` struct in `cull.hlsl` and `cull_encode.metal` is
    // four tightly packed uints; the kernel reads garbage if the Rust
    // record drifts from it.
    assert_eq!(size_of::<GpuDrawArgs>(), 16);
    assert_eq!(offset_of!(GpuDrawArgs, index_count), 0);
    assert_eq!(offset_of!(GpuDrawArgs, index_offset), 4);
    assert_eq!(offset_of!(GpuDrawArgs, base_vertex), 8);
    assert_eq!(offset_of!(GpuDrawArgs, flags), 12);
}

#[test]
fn draw_args_flags_packs_cull_decision() {
    // A visible, resident, cullable object: both bits set.
    assert_eq!(
        draw_args_flags(true, true, true),
        DrawArgsFlags::ENABLED | DrawArgsFlags::CULLABLE
    );
    // Non-cullable (e.g. a room): enabled but never frustum-tested.
    assert_eq!(draw_args_flags(true, true, false), DrawArgsFlags::ENABLED);
    // Hidden or not-yet-streamed objects clear ENABLED so the kernel
    // resets their indirect command.
    assert_eq!(draw_args_flags(false, true, true), DrawArgsFlags::CULLABLE);
    assert_eq!(draw_args_flags(true, false, true), DrawArgsFlags::CULLABLE);
    assert_eq!(draw_args_flags(false, false, false), 0);
    // The history bit is packed by the caller, never by the cull-decision
    // helper, and collides with neither decision bit nor the bucket field.
    assert_eq!(draw_args_no_history(), 4);
    let flags =
        draw_args_flags(true, true, true) | draw_args_no_history() | draw_args_bucket_bits(3);
    assert_eq!(flags & DrawArgsFlags::NO_HISTORY, DrawArgsFlags::NO_HISTORY);
    assert_eq!(flags & DrawArgsFlags::ENABLED, DrawArgsFlags::ENABLED);
    assert_eq!(flags & DrawArgsFlags::CULLABLE, DrawArgsFlags::CULLABLE);
    assert_eq!((flags >> DrawArgsFlags::BUCKET_SHIFT) & 0xFF, 3);
}

// A planet tile's mark sits apart from every other bit the cull reads, so
// only a capture's scatter notices it.
#[test]
fn the_planet_tile_bit_collides_with_nothing() {
    assert_eq!(draw_args_planet_tile(false), 0);
    let tile = draw_args_planet_tile(true);
    let others = draw_args_flags(true, true, true)
        | draw_args_no_history()
        | DrawArgsFlags::FAR_BAND
        | draw_args_bucket_bits(63)
        | (DrawArgsFlags::ROUTE_MASK << DrawArgsFlags::ROUTE_SHIFT);
    assert_eq!(tile, 16);
    assert_eq!(tile & others, 0);
}

// The bucket rides bits 8..16 and never collides with the cull-decision bits,
// so the two ORed together survive a round trip through the cull kernels'
// shift + mask.
#[test]
fn bucket_bits_ride_above_the_cull_decision_bits() {
    assert_eq!(draw_args_bucket_bits(0), 0);
    assert_eq!(draw_args_bucket_bits(1), 1 << 8);
    assert_eq!(draw_args_bucket_bits(3), 3 << 8);
    // A bucket past the cap clamps to the last routable one.
    let last = u32::saturating_from(MAX_SHADER_BUCKETS - 1);
    assert_eq!(
        draw_args_bucket_bits(u32::saturating_from(MAX_SHADER_BUCKETS)),
        last << 8
    );
    assert_eq!(draw_args_bucket_bits(u32::MAX), last << 8);
    // Packed alongside the decision bits, each half reads back unchanged.
    let flags = draw_args_flags(true, true, true) | draw_args_bucket_bits(2);
    assert_eq!(flags & DrawArgsFlags::ENABLED, DrawArgsFlags::ENABLED);
    assert_eq!(flags & DrawArgsFlags::CULLABLE, DrawArgsFlags::CULLABLE);
    assert_eq!((flags >> DrawArgsFlags::BUCKET_SHIFT) & 0xFF, 2);
}

// One authored quality knob scales both shadow kinds: a spot slice is a
// quarter of the directional map, bounded so a very low or very high
// setting still allocates a usable array.
#[test]
fn a_spot_shadow_slice_is_a_bounded_quarter_of_the_directional_map() {
    assert_eq!(spot_shadow_slice_size(4096), 1024);
    assert_eq!(spot_shadow_slice_size(2048), 512);
    assert_eq!(spot_shadow_slice_size(1024), 256);
    // Clamped at both ends rather than scaling without limit.
    assert_eq!(spot_shadow_slice_size(64), 256, "floored");
    assert_eq!(spot_shadow_slice_size(u32::MAX), 1024, "ceilinged");
}

// Shadows off still allocates one slice, and views must not claim the
// cascade count the disabled array never got.
#[test]
fn an_empty_shadow_array_is_one_texel_and_one_slice() {
    let cascades = u32::saturating_from(NUM_SHADOW_CASCADES);
    let one = ShadowArrayExtent { size: 1, layers: 1 };
    assert_eq!(shadow_array_extent(0, cascades), one, "shadows off");
    assert_eq!(shadow_array_extent(512, 0), one, "no slices");
    assert_eq!(
        shadow_array_extent(2048, cascades),
        ShadowArrayExtent {
            size: 2048,
            layers: cascades
        }
    );
}

// A degenerate cluster AABB disables culling rather than culling
// everything: a non-finite bound cannot be compared against a frustum.
#[test]
fn a_cluster_is_cullable_only_with_finite_bounds() {
    let cluster = |min: [f32; 3], max: [f32; 3]| InstancedCluster {
        vertex_offset: 0,
        vertex_count: 0,
        index_offset: 0,
        index_count: 0,
        texture_slot: 0,
        normal_map_slot: 0,
        material: MaterialUniforms::DEFAULT,
        cluster_bb_min: min,
        cluster_bb_max: max,
        local_bb_min: [-1.0; 3],
        local_bb_max: [1.0; 3],
        cull_distance: 0.0,
        instances: Vec::new(),
        lod_alternates: Vec::new(),
    };
    assert!(cluster([-1.0; 3], [1.0; 3]).cullable());
    assert!(!cluster([f32::NAN; 3], [1.0; 3]).cullable());
    assert!(!cluster([-1.0; 3], [f32::INFINITY; 3]).cullable());
}

// With no alternates every distance picks the object's own slice, so a
// skinned mesh that declared one LOD renders the same however far it is.
#[test]
fn a_skinned_object_without_alternates_keeps_its_own_slice() {
    let obj = crate::test_support::skinned_draw_object();
    let expected = (obj.index_offset, obj.index_count);
    assert_eq!(obj.active_lod(0.0), expected);
    assert_eq!(obj.active_lod(1000.0), expected);
}
