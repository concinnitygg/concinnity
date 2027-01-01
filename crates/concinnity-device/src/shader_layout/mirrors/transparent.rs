//! The transparent pass's three producers, the ray-traced reflection resolve, and
//! the fog pair. `TransparentView` is declared by glass.hlsl, `glass_mesh.hlsl`
//! and water.hlsl alike, so all three are mirrored: they are separate
//! declarations that can drift apart. The water body and the fog froxel kernel
//! bind the shared `ShadowUniforms` from `light_types.hlsl`.

use concinnity_engine::gfx::render_types::{
    FogFroxelParams, FogParams, GroundBoundGpu, LevelLayerGpu, LevelSurfacesGpu, LevelWavesGpu,
    ReflectionMissGpu, RtGeomEntry, RtParams, ShadowUniforms,
};
use concinnity_engine::render::uniforms::wake::WaterWakeGpu;
use concinnity_engine::render::uniforms::{
    GlassMeshParams, GlassParams, ProbeSet, ProbeUniforms, TransparentView, WaterOceanGpu,
    WaterParams, WaterRippleGpu, WaterSeaFaceGpu, WaterSeaGpu, WaterShoreGpu, WaterWaveGpu,
};

use crate::shader_layout::mirror::{Case, everywhere, mirror};

pub(in crate::shader_layout) fn glass() -> Vec<Case> {
    vec![
        everywhere(mirror!(TransparentView => "TransparentView" {
            vp,
            inv_vp,
            camera_pos,
            viewport,
            time,
            prefilter_mip_count,
            sky_rot,
            sun_dir,
            sun_color,
            ambient,
            daylight,
        })),
        everywhere(mirror!(GlassParams => "GlassParams" {
            center,
            normal,
            tint,
            opacity,
            refraction_strength,
            fresnel_power,
            planar,
        })),
        everywhere(mirror!(ProbeUniforms => "ProbeUniforms" {
            box_min,
            box_max,
            probe_pos,
            blend_margin,
        })),
        everywhere(mirror!(ProbeSet => "ProbeSet" {
            count,
            mip_count,
            subject,
            ground,
            soft_light,
            [_pad] => ["_pad0", "_pad1", "_pad2"],
        })),
    ]
}

pub(in crate::shader_layout) fn glass_mesh() -> Vec<Case> {
    vec![
        everywhere(mirror!(TransparentView => "TransparentView" {
            vp,
            inv_vp,
            camera_pos,
            viewport,
            time,
            prefilter_mip_count,
            sky_rot,
            sun_dir,
            sun_color,
            ambient,
            daylight,
        })),
        everywhere(mirror!(GlassMeshParams => "GlassMeshParams" {
            model,
            last_model,
            tint,
            opacity,
            refraction_strength,
            fresnel_power,
            prefilter_mip_count,
        })),
    ]
}

pub(in crate::shader_layout) fn water() -> Vec<Case> {
    vec![
        everywhere(mirror!(TransparentView => "TransparentView" {
            vp,
            inv_vp,
            camera_pos,
            viewport,
            time,
            prefilter_mip_count,
            sky_rot,
            sun_dir,
            sun_color,
            ambient,
            daylight,
        })),
        everywhere(mirror!(WaterWaveGpu => "WaterWave" { dir_amp_k, motion, })),
        everywhere(mirror!(WaterRippleGpu => "WaterRipple" { shape, offset, })),
        everywhere(mirror!(WaterOceanGpu => "WaterOcean" {
            layers,
            inv_lengths,
            offsets,
        })),
        everywhere(mirror!(WaterParams => "WaterParams" {
            anchor,
            deep_color,
            shallow_color,
            depth_falloff,
            foam_width,
            foam_intensity,
            fresnel_power,
            roughness,
            refraction_strength,
            wave_count,
            displace_count,
            wind,
            wind_gust,
            waves,
            planar,
            ripples,
            ripple_warp,
            rest_bounds,
            grid,
            ocean,
            sea,
        })),
        everywhere(mirror!(WaterSeaFaceGpu => "WaterSeaFace" {
            rows,
            warp,
            ocean_offsets,
            ripple_offsets,
        })),
        everywhere(mirror!(WaterSeaGpu => "WaterSea" {
            up,
            tangent_u,
            tangent_v,
            shape,
            wind_map,
            faces,
            shore,
            wake,
        })),
        everywhere(mirror!(WaterWakeGpu => "WaterWake" { lookup, fade, })),
        everywhere(mirror!(WaterShoreGpu => "WaterShore" {
            planet_rows,
            continent_salts,
            continent_frequency,
            continent_scale,
            continent_offset,
            continent_octaves,
            noise_salts,
            noise,
            coast,
            beach,
            bounds,
            swell,
            lace,
            omegas,
            amplitudes,
            phases,
            cascade_wavelengths,
            table,
            lattice_cells,
            lattice_places,
        })),
        everywhere(mirror!(ShadowUniforms => "ShadowUniforms" {
            light_vps,
            cascade_splits,
            active_cascades,
            fade_start,
            [_pad] => ["_pad0", "_pad1"],
            clouds,
            far,
        })),
    ]
}

// The ray-traced reflection uniform, which the classify and the trace share.
fn rt_params() -> Case {
    everywhere(mirror!(RtParams => "RtParams" {
        intensity,
        max_distance,
        tan_half_fov_y,
        aspect,
        prefilter_mip_count,
        sun_shadows,
        trace_divisor,
        pre_exposure,
        cam_pos,
        sun_dir,
        sun_color,
        inv_view,
        sky_rot,
        level,
        sky_listed,
        _pad,
        trace_offset,
        frame,
        ground,
        [scope] => ["scope_rect", "scope_whole", "scope_prop", "scope_ramp"],
    }))
}

// The sphere a planet's ground stays under, which bounds a reflection ray's
// far reach.
fn ground_bound() -> Case {
    everywhere(mirror!(GroundBoundGpu => "GroundBound" {
        sphere,
        camera,
    }))
}

// The level surfaces and their waves, which the ray-traced passes meet
// analytically.
fn level_surfaces() -> Vec<Case> {
    vec![
        everywhere(mirror!(LevelSurfacesGpu => "LevelSurfaces" {
            layers,
            waves,
        })),
        everywhere(mirror!(LevelWavesGpu => "LevelWaves" {
            anchor,
            shape,
            layers,
            inv_lengths,
            face_rows,
            face_offsets,
        })),
    ]
}

// One level surface the ray-traced passes meet analytically.
fn level_layer() -> Case {
    everywhere(mirror!(LevelLayerGpu => "LevelLayer" {
        shape,
        extent,
        body,
        surface,
        column,
    }))
}

pub(in crate::shader_layout) fn rt_classify() -> Vec<Case> {
    let mut cases = vec![rt_params(), ground_bound(), level_layer()];
    cases.extend(level_surfaces());
    cases
}

pub(in crate::shader_layout) fn rt_reflections() -> Vec<Case> {
    let mut cases = level_surfaces();
    cases.extend([
        rt_params(),
        ground_bound(),
        level_layer(),
        everywhere(mirror!(RtGeomEntry => "RtGeomEntry" {
            index_offset,
            base_vertex,
            albedo_index,
            normal_index,
            [tint] => ["tint_r", "tint_g", "tint_b"],
            roughness,
            metallic,
            [emissive] => ["emissive_r", "emissive_g", "emissive_b"],
            model,
            emissive_map_index,
            far_canopy,
            orm_map_index,
            _pad,
        })),
        everywhere(mirror!(ReflectionMissGpu => "ReflectionMiss" {
            pixel,
            dir,
            weight,
            spread,
            rest,
            reach,
            sunlit,
            kind,
        })),
    ]);
    cases
}

pub(in crate::shader_layout) fn fog() -> Vec<Case> {
    vec![
        everywhere(mirror!(FogParams => "FogParams" {
            inv_vp,
            color,
            [cam_pos, _pad0] => ["cam_pos"],
            [sun_dir, _pad1] => ["sun_dir"],
            [sun_color, _pad2] => ["sun_color"],
            density,
            height_falloff,
            height_reference,
            max_distance,
            phase_g,
            ambient,
            viewport,
            inv_max_distance,
            pre_exposure,
            [_pad3] => ["_pad3b", "_pad3c"],
        })),
        everywhere(mirror!(FogFroxelParams => "FogFroxelParams" {
            view,
            [froxel_dims, _pad_align] => ["froxel_dims"],
            z_near,
            z_far,
            [_pad] => ["_pad0", "_pad1"],
        })),
        everywhere(mirror!(ShadowUniforms => "ShadowUniforms" {
            light_vps,
            cascade_splits,
            active_cascades,
            fade_start,
            [_pad] => ["_pad0", "_pad1"],
            clouds,
            far,
        })),
    ]
}
