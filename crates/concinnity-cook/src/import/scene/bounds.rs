// Axis-aligned boxes grown over the geometry a scene places.

use concinnity_core::math::vec3;
use concinnity_engine::transform::{Mat4, mat4_transform_point};

// The least and greatest corner of a box.
pub(super) type Bounds = ([f32; 3], [f32; 3]);

pub(super) fn include_point(bounds: &mut Option<Bounds>, p: [f32; 3]) {
    let (min, max) = bounds.get_or_insert((p, p));
    for i in 0..3 {
        min[i] = min[i].min(p[i]);
        max[i] = max[i].max(p[i]);
    }
}

// Grow `bounds` over `local` placed by `world`. All eight corners are placed, so
// any rotation or uneven scale is covered.
pub(super) fn include_box(bounds: &mut Option<Bounds>, local: Bounds, world: &Mat4) {
    for corner in corners(local) {
        include_point(bounds, mat4_transform_point(world, corner));
    }
}

// Distance from `p` to the corner of `bounds` farthest from it.
pub(super) fn farthest((min, max): Bounds, p: [f32; 3]) -> f32 {
    let reach = |i: usize| (p[i] - min[i]).abs().max((p[i] - max[i]).abs());
    vec3::length([reach(0), reach(1), reach(2)])
}

fn corners((min, max): Bounds) -> [[f32; 3]; 8] {
    std::array::from_fn(|i| {
        std::array::from_fn(|axis| {
            if i >> axis & 1 == 0 {
                min[axis]
            } else {
                max[axis]
            }
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_engine::transform::trs_matrix;

    #[test]
    fn a_box_grows_to_cover_every_point() {
        let mut bounds = None;
        include_point(&mut bounds, [1.0, 2.0, 3.0]);
        assert_eq!(bounds, Some(([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])));
        include_point(&mut bounds, [-1.0, 5.0, 0.0]);
        assert_eq!(bounds, Some(([-1.0, 2.0, 0.0], [1.0, 5.0, 3.0])));
    }

    #[test]
    fn the_corners_are_all_eight() {
        let c = corners(([0.0; 3], [1.0, 2.0, 3.0]));
        assert_eq!(c[0], [0.0; 3]);
        assert_eq!(c[7], [1.0, 2.0, 3.0]);
        for (i, a) in c.iter().enumerate() {
            assert!(c[i + 1..].iter().all(|b| a != b));
        }
    }

    #[test]
    fn the_farthest_corner_is_measured_from_inside_and_out() {
        let bounds = ([0.0; 3], [3.0, 4.0, 0.0]);
        assert_eq!(farthest(bounds, [0.0; 3]), 5.0);
        assert_eq!(farthest(bounds, [3.0, 4.0, 12.0]), 13.0);
    }

    #[test]
    fn a_placed_box_covers_its_turned_corners() {
        let mut bounds = None;
        let world = trs_matrix([10.0, 0.0, 0.0], [0.0, 180.0, 0.0], [2.0, 1.0, 1.0]);
        include_box(&mut bounds, ([0.0; 3], [1.0; 3]), &world);
        let (min, max) = bounds.unwrap();
        for (got, want) in min.iter().chain(&max).zip([8.0, 0.0, -1.0, 10.0, 1.0, 0.0]) {
            assert!((got - want).abs() < 1.0e-5, "{min:?} {max:?}");
        }
    }
}
