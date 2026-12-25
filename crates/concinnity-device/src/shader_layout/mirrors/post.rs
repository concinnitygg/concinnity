//! The fullscreen post stack and the compute helpers beside it. These
//! params blocks carry no host-shape gate, so each is checked against every
//! target that compiles it.

use concinnity_engine::gfx::auto_exposure::ExposureMeasurement;
use concinnity_engine::gfx::render_types::{
    CompositeParams, PostProcessParams, ReceiverBands, ReceiverBounds, ReceiverBoundsParams,
    ReflectionDenoiseParams, ReflectionEnvParams, SsaoParams, SsgiParams, SsrParams,
    ViewSampleCell, ViewSampleParams,
};
use concinnity_engine::render::environment::atmosphere::AtmosphereParams;
use concinnity_engine::render::environment::clouds::{
    CloudLayerBlock, CloudParams, CloudWeatherBlock,
};
use concinnity_engine::render::uniforms::{
    AutoExposureParams, DaylightBlock, HizParams, TaaParams,
};

use crate::shader_layout::mirror::{Case, everywhere, mirror};

pub(in crate::shader_layout) fn atmosphere() -> Vec<Case> {
    vec![everywhere(mirror!(AtmosphereParams => "AtmosphereParams" {
        inv_vp,
        rayleigh,
        mie_scattering,
        mie_extinction,
        ozone,
        ground_albedo,
        radii,
        camera,
        view_ground,
        sun_direction,
        sun_illuminance,
        sun_disc,
        cam_pos,
        viewport,
        sky_rot,
        night,
        galactic_pole,
        galactic_center,
        moon_direction,
        moon_face,
        moon_up,
        galaxies,
        depth_inv_vp,
        surface_land,
        surface_water,
        surface_east,
        surface_share,
        clouds,
        eye,
        rayleigh_absorption,
    }))]
}

pub(in crate::shader_layout) fn clouds() -> Vec<Case> {
    vec![
        everywhere(mirror!(CloudParams => "CloudParams" {
            layers,
            to_fixed,
            camera,
            shell,
            march,
            target,
            scene,
            shadow_center,
            shadow_east,
            shadow_north,
            horizon,
            prev_view,
            prev_camera,
            panorama,
            weather,
            daylight,
        })),
        everywhere(mirror!(CloudLayerBlock => "CloudLayerBlock" {
            shell,
            scales,
            weather,
            weather_second,
            shape,
            detail,
            stretch,
        })),
        everywhere(mirror!(CloudWeatherBlock => "CloudWeatherBlock" {
            pole,
            seed,
            look,
            drift,
        })),
        everywhere(mirror!(DaylightBlock => "DaylightBlock" {
            center,
            camera_up,
            reach,
            body_dir,
            body_light,
            sea,
            knots,
        })),
    ]
}

pub(in crate::shader_layout) fn taa() -> Vec<Case> {
    vec![everywhere(mirror!(TaaParams => "TaaParams" {
        history_valid,
        reactive_max,
        lock_decay,
        history_scale,
        surface_valid,
    }))]
}

pub(in crate::shader_layout) fn bloom() -> Vec<Case> {
    vec![everywhere(
        mirror!(PostProcessParams => "PostProcessParams" {
            bloom_intensity,
            bloom_threshold,
            bloom_knee,
            exposure,
            vignette,
            lut_strength,
            hdr_output,
            pq_output,
            fxaa,
            [grade.saturation] => ["saturation"],
            [grade.contrast] => ["contrast"],
            [grade.balance] => ["balance_r", "balance_g", "balance_b"],
        }),
    )]
}

pub(in crate::shader_layout) fn composite() -> Vec<Case> {
    // The shader flattens the nested post block into its own leading floats, so
    // each member of it is checked through its path.
    vec![everywhere(mirror!(CompositeParams => "CompositeParams" {
        [post.bloom_intensity] => ["bloom_intensity"],
        [post.bloom_threshold] => ["bloom_threshold"],
        [post.bloom_knee] => ["bloom_knee"],
        [post.exposure] => ["exposure"],
        [post.vignette] => ["vignette"],
        [post.lut_strength] => ["lut_strength"],
        [post.hdr_output] => ["hdr_output"],
        [post.pq_output] => ["pq_output"],
        [post.fxaa] => ["fxaa"],
        [post.grade.saturation] => ["saturation"],
        [post.grade.contrast] => ["contrast"],
        [post.grade.balance] => ["balance_r", "balance_g", "balance_b"],
        fade,
        view_mode,
        depth_near,
        depth_far,
        reactive_valid,
        night_vision,
        night_nits,
    }))]
}

pub(in crate::shader_layout) fn ssao() -> Vec<Case> {
    vec![everywhere(mirror!(SsaoParams => "SsaoParams" {
        radius,
        intensity,
        tan_half_fov_y,
        aspect,
        reach,
        fade_scale,
        fade_bias,
        [_pad] => [],
    }))]
}

pub(in crate::shader_layout) fn ssr() -> Vec<Case> {
    vec![everywhere(mirror!(SsrParams => "SsrParams" {
        intensity,
        max_distance,
        tan_half_fov_y,
        aspect,
        stride,
        thickness,
        prefilter_mip_count,
        pre_exposure,
        inv_view,
        sky_rot,
        [scope] => ["scope_rect", "scope_whole", "scope_prop", "scope_ramp"],
    }))]
}

pub(in crate::shader_layout) fn ssgi() -> Vec<Case> {
    vec![everywhere(mirror!(SsgiParams => "SsgiParams" {
        intensity,
        max_distance,
        tan_half_fov_y,
        aspect,
        thickness_per_depth,
        history_valid,
        rays,
        frame,
        levels,
        gi_scale,
        history_scale,
        min_thickness,
    }))]
}

pub(in crate::shader_layout) fn reflection_env() -> Vec<Case> {
    vec![everywhere(
        mirror!(ReflectionEnvParams => "ReflectionEnvParams" {
            intensity,
            tan_half_fov_y,
            aspect,
            prefilter_mip_count,
            pre_exposure,
            _pad,
            trace_offset,
            inv_view,
            sky_rot,
            [scope] => ["scope_rect", "scope_whole", "scope_prop", "scope_ramp"],
        }),
    )]
}

pub(in crate::shader_layout) fn reflection_denoise() -> Vec<Case> {
    vec![everywhere(
        mirror!(ReflectionDenoiseParams => "ReflectionDenoiseParams" {
            reproject,
            world_x,
            trace_offset_x,
            world_y,
            trace_offset_y,
            world_z,
            trace_divisor,
            tan_half_fov_y,
            aspect,
            history_valid,
            history_scale,
        }),
    )]
}

pub(in crate::shader_layout) fn auto_exposure() -> Vec<Case> {
    vec![everywhere(
        mirror!(AutoExposureParams => "AutoExposureParams" {
            lum_log2_min,
            lum_log2_range,
            lum_to_bin_scale,
            pre_exposure,
        }),
    )]
}

pub(in crate::shader_layout) fn exposure_measurement() -> Vec<Case> {
    vec![everywhere(
        mirror!(ExposureMeasurement => "ExposureMeasurement" {
            mean_log_lum,
            highlight_log_lum,
            view_log_lum,
            lit_log_lum,
        }),
    )]
}

pub(in crate::shader_layout) fn shadow_receivers() -> Vec<Case> {
    vec![
        everywhere(mirror!(ReceiverBoundsParams => "ReceiverBoundsParams" {
            to_light_space,
            w_row,
            band_near,
            band_far,
            width,
            height,
            groups_x,
            serial,
        })),
        everywhere(mirror!(ReceiverBands => "ReceiverBands" { bands, })),
    ]
}

pub(in crate::shader_layout) fn shadow_receiver_bounds() -> Vec<Case> {
    vec![everywhere(mirror!(ReceiverBounds => "ReceiverBounds" {
        bands,
        serial,
        [_pad] => ["pad0", "pad1", "pad2"],
    }))]
}

pub(in crate::shader_layout) fn view_samples() -> Vec<Case> {
    vec![
        everywhere(mirror!(ViewSampleParams => "ViewSampleParams" {
            width,
            height,
            cell,
            columns,
            rows,
            serial,
            [spot] => ["spot_x", "spot_y"],
        })),
        everywhere(mirror!(ViewSampleCell => "ViewSampleCell" {
            depth,
            nearest,
            texel,
            serial,
        })),
    ]
}

pub(in crate::shader_layout) fn hiz() -> Vec<Case> {
    vec![everywhere(mirror!(HizParams => "HizParams" {
        dst_width,
        dst_height,
        src_mip,
        sample_count,
    }))]
}
