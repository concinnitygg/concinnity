//! The depth range the cluster grid slices. The grid's exponential slices need a
//! finite far end, and the camera projection has none, so the far end follows
//! what the grid bins: it reaches exactly as far from the camera as the local
//! lights, the reflection probes' influence and the decals' boxes do.

use crate::gfx::render_types::GpuLight;
use crate::render::decal::DecalSet;
use crate::render::uniforms::ProbeUniforms;
use alloc::vec::Vec;
use concinnity_core::math::vec3::{length, sub};

/// The local lights' bounding spheres, kept from when the lights were packed so
/// every frame can place the far end of the cluster grid around its camera.
#[derive(Clone, Debug, Default)]
pub struct ClusterReach {
    spheres: Vec<([f32; 3], f32)>,
}

impl ClusterReach {
    /// The reach of the packed local lights.
    pub fn new(lights: &[GpuLight]) -> Self {
        Self {
            spheres: lights
                .iter()
                .map(|l| (l.position, l.range.max(0.0)))
                .collect(),
        }
    }

    /// The far end of the cluster grid for a camera at `cam_pos` whose near
    /// plane is `near`: the farthest any light sphere, probe influence (the
    /// box grown by its blend margin) or decal box reaches from the camera, capped by
    /// `view_distance` when the camera has one. Nothing the grid bins reaches
    /// past it, so slicing out there would only coarsen the slices that matter.
    /// Never below twice the near plane, which keeps the slicing ratio above 1
    /// when nothing is binned.
    pub fn range(
        &self,
        cam_pos: [f32; 3],
        near: f32,
        probes: &[ProbeUniforms],
        decals: &DecalSet,
        view_distance: Option<f32>,
    ) -> f32 {
        let lights = self
            .spheres
            .iter()
            .map(|&(center, radius)| length(sub(center, cam_pos)) + radius);
        let probes = probes.iter().map(|p| {
            let (lo, hi) = p.influence_bounds();
            farthest_corner(cam_pos, lo, hi)
        });
        let reach = lights
            .chain(probes)
            .fold(decals.reach_from(cam_pos), f32::max);
        let reach = view_distance.map_or(reach, |d| reach.min(d));
        reach.max(2.0 * near)
    }
}

/// Distance from `p` to the farthest point of the box `lo..hi`.
pub(crate) fn farthest_corner(p: [f32; 3], lo: [f32; 3], hi: [f32; 3]) -> f32 {
    let axis = |i: usize| (p[i] - lo[i]).abs().max((hi[i] - p[i]).abs());
    length([axis(0), axis(1), axis(2)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_core::approx::close_rel;

    const TOL: f32 = 1e-4;

    fn no_decals() -> DecalSet {
        DecalSet::new(0, 1)
    }

    fn light(position: [f32; 3], range: f32) -> GpuLight {
        GpuLight {
            position,
            range,
            ..GpuLight::ZERO
        }
    }

    fn probe(box_min: [f32; 3], box_max: [f32; 3]) -> ProbeUniforms {
        ProbeUniforms {
            box_min: [box_min[0], box_min[1], box_min[2], 1.0],
            box_max: [box_max[0], box_max[1], box_max[2], 0.0],
            probe_pos: [0.0; 4],
            blend_margin: [1.0, 0.6, 1.2, 0.0],
        }
    }

    // The farthest light sphere sets the range, whichever side of the camera
    // it is on.
    #[test]
    fn the_range_reaches_the_far_side_of_the_farthest_light() {
        let reach = ClusterReach::new(&[
            light([0.0, 0.0, -30.0], 5.0),
            light([40.0, 0.0, 0.0], 2.0),
            light([0.0, 0.0, 10.0], 1.0),
        ]);
        assert!(close_rel(
            reach.range([0.0; 3], 0.05, &[], &no_decals(), None),
            42.0,
            TOL
        ));
        // From another position the same lights reach differently.
        assert!(close_rel(
            reach.range([0.0, 0.0, 20.0], 0.05, &[], &no_decals(), None),
            55.0,
            TOL
        ));
    }

    #[test]
    fn a_probe_reaches_its_farthest_grown_corner() {
        let reach = ClusterReach::default();
        let p = probe([10.0, -2.0, -6.0], [20.0, 4.0, 6.0]);
        let margin = p.blend_margin();
        let corner = [20.0 + margin[0], 4.0 + margin[1], 6.0 + margin[2]];
        let expected = length(corner);
        assert!(close_rel(
            reach.range([0.0; 3], 0.05, &[p], &no_decals(), None),
            expected,
            TOL
        ));

        // Inside the box the range still covers the whole influence.
        let inside = [15.0, 0.0, 0.0];
        let expected = length(sub(
            [10.0 - margin[0], 4.0 + margin[1], 6.0 + margin[2]],
            inside,
        ));
        assert!(close_rel(
            reach.range(inside, 0.05, &[p], &no_decals(), None),
            expected,
            TOL
        ));
    }

    #[test]
    fn lights_and_probes_share_one_range() {
        let reach = ClusterReach::new(&[light([0.0, 0.0, -10.0], 2.0)]);
        let far_probe = probe([-1.0, -1.0, -101.0], [1.0, 1.0, -99.0]);
        let range = reach.range([0.0; 3], 0.05, &[far_probe], &no_decals(), None);
        assert!(range > 101.0, "{range}");
        let near_probe = probe([-1.0, -1.0, -3.0], [1.0, 1.0, -1.0]);
        assert!(close_rel(
            reach.range([0.0; 3], 0.05, &[near_probe], &no_decals(), None),
            12.0,
            TOL,
        ));
    }

    #[test]
    fn a_view_distance_caps_the_range() {
        let reach = ClusterReach::new(&[light([0.0, 0.0, -900.0], 50.0)]);
        assert!(close_rel(
            reach.range([0.0; 3], 0.1, &[], &no_decals(), None),
            950.0,
            TOL
        ));
        assert_eq!(
            reach.range([0.0; 3], 0.1, &[], &no_decals(), Some(300.0)),
            300.0
        );
        assert!(close_rel(
            reach.range([0.0; 3], 0.1, &[], &no_decals(), Some(5000.0)),
            950.0,
            TOL
        ));
    }

    // With nothing to bin, or nothing past the near plane, the slicing ratio
    // still stays above 1.
    #[test]
    fn the_range_keeps_a_floor_past_the_near_plane() {
        let empty = ClusterReach::default();
        assert_eq!(
            empty.range([3.0, 4.0, 5.0], 0.05, &[], &no_decals(), None),
            0.1
        );
        assert_eq!(
            empty.range([0.0; 3], 0.5, &[], &no_decals(), Some(0.2)),
            1.0
        );
        let tiny = ClusterReach::new(&[light([0.0, 0.0, -0.01], 0.01)]);
        assert_eq!(tiny.range([0.0; 3], 0.05, &[], &no_decals(), None), 0.1);
    }

    #[test]
    fn a_decal_reaches_its_farthest_box_corner() {
        use crate::render::decal::{DecalRecord, decal_model_matrix, invert_decal_model};
        let model = decal_model_matrix([0.0, 0.0, -60.0], [0.0; 3], [2.0; 3]);
        let mut decals = DecalSet::new(1, 1);
        decals
            .insert(DecalRecord {
                model,
                inv_model: invert_decal_model(model).unwrap(),
                texture_slot: 0,
                tint: [1.0; 4],
            })
            .unwrap();
        let reach = ClusterReach::new(&[light([0.0, 0.0, -10.0], 2.0)]);
        let expected = length([1.0, 1.0, 61.0]);
        assert!(close_rel(
            reach.range([0.0; 3], 0.05, &[], &decals, None),
            expected,
            TOL
        ));
    }

    // A light whose range is negative reaches no farther than its center.
    #[test]
    fn a_negative_range_counts_as_none() {
        let reach = ClusterReach::new(&[light([0.0, 0.0, -20.0], -5.0)]);
        assert!(close_rel(
            reach.range([0.0; 3], 0.05, &[], &no_decals(), None),
            20.0,
            TOL
        ));
    }
}
