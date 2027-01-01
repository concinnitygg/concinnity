//! The sun's shadow a reflection-probe capture shades with: cascades fit around
//! the probe instead of the camera, drawn once for the capture and shared by
//! its six faces, so a probe bakes the same shadows wherever the camera is.
//!
//! The shaded passes pick a cascade by view depth. Every face looks out from
//! the probe through 90 degrees, so a point at view depth `d` lies within
//! `sqrt(3) * d` of it, and one sphere that size around the probe holds what
//! all six faces see out to `d`. The cascades are those spheres, one in the
//! next, and the far shadow and the clouds stay the frame's.

use crate::gfx::render_types::{NUM_SHADOW_CASCADES, ShadowUniforms};
use crate::render::shadow::csm::{cascade_fade_start, caster_extent, sphere_view_proj};
use crate::transform::IDENTITY;
use concinnity_core::math::vec3::normalize_clamped;

/// How many cascades a capture draws.
pub const CAPTURE_SHADOW_CASCADES: u32 = 3;

/// The edge of each of a capture's cascades in texels: at its far end, a
/// cascade's texels are no larger than the pixels of the faces sampling it.
pub const CAPTURE_SHADOW_MAP_SIZE: u32 = 1024;

const _: () = assert!(CAPTURE_SHADOW_CASCADES as usize <= NUM_SHADOW_CASCADES);

// How many times farther each cascade reaches than the one before it.
const SPLIT_RATIO: f32 = 4.0;

// How far from the eye a 90-degree face sees at view depth 1: its corners.
const FACE_CORNER: f32 = 1.732_050_8;

/// The shadow block a capture from `eye` shades with, lit from `to_light`, its
/// cascades reaching `reach`, and its far shadow and clouds those of `frame`.
pub(crate) fn capture_shadow_uniforms(
    frame: &ShadowUniforms,
    reach: f32,
    to_light: [f32; 3],
    eye: [f32; 3],
) -> ShadowUniforms {
    let to_light = normalize_clamped(to_light, 1e-6);
    let active = CAPTURE_SHADOW_CASCADES as usize;
    let mut light_vps = [IDENTITY; NUM_SHADOW_CASCADES];
    let mut cascade_splits = [-1.0; NUM_SHADOW_CASCADES];
    let mut split = reach;
    for (vp, far) in light_vps
        .iter_mut()
        .zip(&mut cascade_splits)
        .take(active)
        .rev()
    {
        *far = split;
        *vp = sphere_view_proj(
            to_light,
            eye,
            split * FACE_CORNER,
            caster_extent(reach),
            CAPTURE_SHADOW_MAP_SIZE,
        );
        split /= SPLIT_RATIO;
    }
    ShadowUniforms {
        light_vps,
        cascade_splits,
        active_cascades: CAPTURE_SHADOW_CASCADES,
        fade_start: cascade_fade_start(reach),
        ..*frame
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx::cubemap::face_dir;
    use crate::gfx::render_types::FarShadowLanes;
    use crate::render::probe::capture::PrefilterPlan;
    use crate::render::shadow::csm::empty_shadow_uniforms;
    use concinnity_core::math::vec3::{add, scale};

    const REACH: f32 = 80.0;
    const EYE: [f32; 3] = [310.0, 1.5, -42.0];
    const SUNS: [[f32; 3]; 4] = [
        [0.0, 1.0, 0.0],
        [-0.35, 0.82, 0.45],
        [1.0, 0.02, 0.0],
        [-0.6, 0.1, -0.7],
    ];

    fn capture(to_light: [f32; 3]) -> ShadowUniforms {
        capture_shadow_uniforms(&empty_shadow_uniforms(), REACH, to_light, EYE)
    }

    // The clip-space position of `p` in cascade `c`.
    fn clip(u: &ShadowUniforms, c: usize, p: [f32; 3]) -> [f32; 3] {
        let m = &u.light_vps[c];
        core::array::from_fn(|r| m[0][r] * p[0] + m[1][r] * p[1] + m[2][r] * p[2] + m[3][r])
    }

    // What makes one map serve the whole cube: whichever way a face looks and
    // wherever the sun stands, each cascade's light box holds every point the
    // face sees out to that cascade's split.
    #[test]
    fn every_cascade_holds_what_all_six_faces_see_of_it() {
        for sun in SUNS {
            let u = capture(sun);
            for c in 0..CAPTURE_SHADOW_CASCADES as usize {
                // Short of the edge by the texel the grid snap can move it.
                let depth = u.cascade_splits[c] * 0.998;
                for face in 0..6 {
                    for (x, y) in [
                        (-1.0, -1.0),
                        (1.0, -1.0),
                        (-1.0, 1.0),
                        (1.0, 1.0),
                        (0.0, 0.0),
                    ] {
                        let p = add(EYE, scale(face_dir(face, x, y), depth));
                        let [x, y, z] = clip(&u, c, p);
                        assert!(x.abs() <= 1.0 && y.abs() <= 1.0, "{sun:?} {c} {face}");
                        assert!((0.0..=1.0).contains(&z), "{sun:?} {c} {face}");
                    }
                }
            }
        }
    }

    // A cascade's texels are no coarser than the face pixels sampling it at its
    // split, so the map never shows in a capture.
    #[test]
    fn a_cascades_texels_match_the_faces_pixels() {
        let face = PrefilterPlan::RUNTIME.face_size() as f32;
        let map = CAPTURE_SHADOW_MAP_SIZE as f32;
        assert!(2.0 * FACE_CORNER / map <= 2.0 / face);
    }

    // The unused slot is never picked, the last cascade ends at the reach, and
    // the far shadow carries over.
    #[test]
    fn the_cascades_end_at_the_reach_and_keep_the_far_shadow() {
        let frame = ShadowUniforms {
            far: FarShadowLanes {
                center: [1.0, 2.0, 3.0, 4000.0],
                ..FarShadowLanes::OFF
            },
            ..empty_shadow_uniforms()
        };
        let u = capture_shadow_uniforms(&frame, REACH, SUNS[1], EYE);
        assert_eq!(u.cascade_splits, [5.0, 20.0, 80.0, -1.0]);
        assert_eq!(u.active_cascades, CAPTURE_SHADOW_CASCADES);
        assert_eq!(u.fade_start, cascade_fade_start(REACH));
        assert_eq!(u.far, frame.far);
    }
}
