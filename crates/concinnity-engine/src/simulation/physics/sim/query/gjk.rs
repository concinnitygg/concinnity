// How far apart two shapes are, and along which direction. Every shape is a
// box rounded by a radius, so one support function serves all and the radii
// are subtracted at the end. The gap goes negative before the cores meet, so a
// sweep stops at a touch.

use crate::simulation::physics::ColliderShape;

use crate::simulation::physics::sim::collide::{Pose, support_vertex};
use crate::simulation::physics::sim::math::Vec3;

use super::simplex::closest_to_origin;

/// A shape as the distance query sees it: a box core, a rounding radius, and
/// where the pair of them sits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Support {
    /// Half-extents of the core box, in the shape's own frame.
    half: Vec3,
    /// How far the surface stands off the core.
    pub(crate) radius: f32,
    pub(crate) pose: Pose,
    /// What the core and radius were derived from, kept so a caller that
    /// needs the narrow phase does not have to carry the shape alongside.
    pub(crate) shape: ColliderShape,
}

impl Support {
    pub(crate) fn new(shape: &ColliderShape, pose: Pose) -> Self {
        let (half, radius) = match *shape {
            ColliderShape::Ball { radius } => (Vec3::ZERO, radius.abs()),
            ColliderShape::Capsule {
                half_height,
                radius,
            } => (
                Vec3::from_array([0.0, half_height.abs(), 0.0]),
                radius.abs(),
            ),
            ColliderShape::Cuboid { half_extents } => (Vec3::from_array(half_extents).abs(), 0.0),
        };
        Self {
            half,
            radius,
            pose,
            shape: *shape,
        }
    }

    /// The core point furthest along a world-space direction.
    fn core_support(&self, direction: Vec3) -> Vec3 {
        let local = self.pose.rotation.inverse_rotate(direction);
        self.pose.to_world(support_vertex(self.half, local))
    }

    /// Whether a world-space point is inside the rounded shape.
    pub(crate) fn contains(&self, point: Vec3) -> bool {
        let local = self.pose.to_local(point);
        let nearest = local.clamp(-self.half, self.half);
        (local - nearest).length_squared() <= self.radius * self.radius
    }
}

/// How far apart two shapes are, and which way they are apart.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Separation {
    /// Gap between the two surfaces. Negative when they overlap.
    pub(crate) gap: f32,
    /// Unit vector pointing from `b` toward `a`, or zero when the cores
    /// overlap and there is no direction to give.
    pub(crate) direction: Vec3,
    /// Closest point on `b`'s surface. Meaningless with a zero direction.
    pub(crate) on_b: Vec3,
}

impl Separation {
    /// Whether the cores overlap, leaving no separating direction to report.
    pub(crate) fn is_entangled(&self) -> bool {
        self.direction == Vec3::ZERO
    }
}

/// Support points past this many have stopped buying accuracy.
const MAX_ITERATIONS: usize = 32;

/// Relative slack on the distance bound. A support point that improves the
/// answer by less than this fraction is the answer.
const TOLERANCE: f32 = 1.0e-6;

/// The gap between two shapes, with the direction and witness point that go
/// with it.
///
/// Both shapes are convex, so the closest point on the Minkowski difference of
/// their cores to the origin is the whole answer, and that is what the
/// iteration below converges on.
pub(crate) fn separation(a: &Support, b: &Support) -> Separation {
    let radii = a.radius + b.radius;

    let mut cso = [Vec3::ZERO; 4];
    let mut witness_b = [Vec3::ZERO; 4];
    let start = (a.pose.position - b.pose.position).normalize_or(Vec3::X);
    (cso[0], witness_b[0]) = support(a, b, start);
    let mut count = 1usize;
    let mut closest = closest_to_origin(&cso[..count]);
    // Whether the last support point proved separation; without it the answer
    // is only an upper bound.
    let mut proven_apart = false;

    for _ in 0..MAX_ITERATIONS {
        let v = closest.point;
        let v_dot_v = v.length_squared();
        if closest.encloses_origin || v_dot_v <= f32::MIN_POSITIVE {
            return entangled(radii);
        }
        // The far side of the difference along -v bounds how much closer the
        // true answer can be than the simplex's.
        let (point, on_b) = support(a, b, -v);
        let bound = v.dot(point);
        proven_apart = bound > 0.0;
        // A support point that buys nothing, or one the simplex already
        // holds, means the iteration has arrived.
        if v_dot_v - bound <= TOLERANCE * v_dot_v || cso[..count].contains(&point) {
            break;
        }

        cso[count] = point;
        witness_b[count] = on_b;
        let next = closest_to_origin(&cso[..=count]);
        if next.encloses_origin {
            return entangled(radii);
        }
        // Each step has to bring the simplex closer. One that does not has
        // run into rounding, and taking it would trade the best answer so far
        // for a worse one the iteration may then cycle back from.
        if next.point.length_squared() >= v_dot_v {
            // It can also stop on an edge whose own point is too tilted to
            // prove the shapes apart. The face it reached may still do so.
            if !proven_apart && let Some(apart) = apart_along_face(a, b, &cso[..=count], v) {
                proven_apart = true;
                closest.point = apart;
            }
            break;
        }
        closest = next;
        // Keep only the vertices carrying the answer, so the simplex always
        // has room for the next support point.
        count = closest.count;
        let (mut kept_cso, mut kept_witness) = ([Vec3::ZERO; 4], [Vec3::ZERO; 4]);
        for i in 0..count {
            kept_cso[i] = cso[closest.keep[i]];
            kept_witness[i] = witness_b[closest.keep[i]];
            closest.keep[i] = i;
        }
        (cso, witness_b) = (kept_cso, kept_witness);
    }

    let core_distance = closest.point.length();
    if !proven_apart || core_distance <= f32::MIN_POSITIVE {
        return entangled(radii);
    }
    let direction = closest.point * (1.0 / core_distance);

    let mut on_b_core = Vec3::ZERO;
    for i in 0..closest.count {
        on_b_core += witness_b[closest.keep[i]] * closest.weights[i];
    }

    Separation {
        gap: core_distance - radii,
        direction,
        on_b: on_b_core + direction * b.radius,
    }
}

/// The vector from the origin to the plane that separates the cores along the
/// widest face of `simplex`, on the side `toward` points to, or `None` when no
/// such plane does.
fn apart_along_face(a: &Support, b: &Support, simplex: &[Vec3], toward: Vec3) -> Option<Vec3> {
    let mut widest = Vec3::ZERO;
    for (i, &p) in simplex.iter().enumerate() {
        for (j, &q) in simplex.iter().enumerate().skip(i + 1) {
            for &r in &simplex[j + 1..] {
                let normal = (q - p).cross(r - p);
                if normal.length_squared() > widest.length_squared() {
                    widest = normal;
                }
            }
        }
    }
    let side = if widest.dot(toward) < 0.0 { -1.0 } else { 1.0 };
    let direction = widest.normalize_or_zero() * side;
    let distance = direction.dot(support(a, b, -direction).0);
    (distance > 0.0).then(|| direction * distance)
}

/// The Minkowski-difference support point along `direction`, with the point
/// on `b`'s core that produced it.
fn support(a: &Support, b: &Support, direction: Vec3) -> (Vec3, Vec3) {
    let on_a = a.core_support(direction);
    let on_b = b.core_support(-direction);
    (on_a - on_b, on_b)
}

fn entangled(radii: f32) -> Separation {
    Separation {
        gap: -radii,
        direction: Vec3::ZERO,
        on_b: Vec3::ZERO,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::physics::sim::math::{Quat, vec3};
    use crate::simulation::physics::sim::test_poses::support_at;

    const BALL: ColliderShape = ColliderShape::Ball { radius: 0.5 };
    const CUBE: ColliderShape = ColliderShape::Cuboid {
        half_extents: [0.5, 0.5, 0.5],
    };
    const CAPSULE: ColliderShape = ColliderShape::Capsule {
        half_height: 0.5,
        radius: 0.25,
    };

    fn turned(shape: &ColliderShape, position: Vec3, euler_deg: [f32; 3]) -> Support {
        Support::new(
            shape,
            Pose {
                position,
                rotation: Quat::from_euler_deg(euler_deg),
            },
        )
    }

    #[test]
    fn two_balls_are_apart_by_the_gap_between_their_surfaces() {
        let a = support_at(&BALL, vec3(0.0, 3.0, 0.0));
        let b = support_at(&BALL, Vec3::ZERO);
        let s = separation(&a, &b);
        assert!((s.gap - 2.0).abs() < 1.0e-4, "{s:?}");
        assert!((s.direction - Vec3::Y).length() < 1.0e-4, "{s:?}");
        assert!((s.on_b - vec3(0.0, 0.5, 0.0)).length() < 1.0e-4, "{s:?}");
    }

    #[test]
    fn overlapping_balls_report_a_negative_gap_and_still_give_a_direction() {
        let s = separation(
            &support_at(&BALL, vec3(0.0, 0.6, 0.0)),
            &support_at(&BALL, Vec3::ZERO),
        );
        assert!((s.gap - (-0.4)).abs() < 1.0e-4, "{s:?}");
        assert!(!s.is_entangled(), "the cores are two distinct points");
        assert!((s.direction - Vec3::Y).length() < 1.0e-4, "{s:?}");
    }

    // Two boxes have no rounding, so an overlap is an overlap of the cores
    // themselves and there is no direction left to report.
    #[test]
    fn overlapping_boxes_report_themselves_entangled() {
        let s = separation(
            &support_at(&CUBE, vec3(0.0, 0.2, 0.0)),
            &support_at(&CUBE, Vec3::ZERO),
        );
        assert!(s.is_entangled(), "{s:?}");
        assert!(s.gap <= 0.0, "{s:?}");
    }

    // A small box buried in a much larger one is the case the iteration is
    // most likely to stall on, and a stall must read as an overlap rather
    // than as some direction it happened to be holding.
    #[test]
    fn a_box_buried_in_a_far_larger_one_is_entangled_whatever_the_disparity() {
        let slab = ColliderShape::Cuboid {
            half_extents: [3.0, 3.0, 0.5],
        };
        for offset in [0.0, 0.1, -0.2, 0.35] {
            let s = separation(
                &support_at(&CUBE, vec3(0.0, 0.0, offset)),
                &support_at(&slab, Vec3::ZERO),
            );
            assert!(s.is_entangled(), "offset {offset}: {s:?}");
        }
        // Clear of it again, and the direction comes back.
        let clear = separation(
            &support_at(&CUBE, vec3(0.0, 0.0, -2.0)),
            &support_at(&slab, Vec3::ZERO),
        );
        assert!(!clear.is_entangled(), "{clear:?}");
        assert!((clear.gap - 1.0).abs() < 1.0e-4, "{clear:?}");
    }

    // A capsule buried in a wall keeps a direction: the cores are a segment
    // and a box, and the segment is still outside the box.
    #[test]
    fn a_rounded_shape_overlapping_a_box_still_reports_which_way_out() {
        let slab = ColliderShape::Cuboid {
            half_extents: [3.0, 3.0, 0.5],
        };
        let s = separation(
            &support_at(&BALL, vec3(0.0, 0.0, -0.8)),
            &support_at(&slab, Vec3::ZERO),
        );
        assert!(!s.is_entangled(), "{s:?}");
        assert!((s.gap - (-0.2)).abs() < 1.0e-4, "{s:?}");
        assert!((s.direction + Vec3::Z).length() < 1.0e-4, "{s:?}");
    }

    #[test]
    fn a_box_and_a_ball_agree_with_the_distance_worked_out_by_hand() {
        // Ball center 3 up, box top face at 0.5, ball radius 0.5.
        let s = separation(
            &support_at(&BALL, vec3(0.0, 3.0, 0.0)),
            &support_at(&CUBE, Vec3::ZERO),
        );
        assert!((s.gap - 2.0).abs() < 1.0e-4, "{s:?}");
        assert!((s.on_b - vec3(0.0, 0.5, 0.0)).length() < 1.0e-4, "{s:?}");

        // Off the corner: the diagonal from the box corner to the ball center.
        let corner = separation(
            &support_at(&BALL, vec3(3.0, 3.0, 3.0)),
            &support_at(&CUBE, Vec3::ZERO),
        );
        let expected = (vec3(3.0, 3.0, 3.0) - vec3(0.5, 0.5, 0.5)).length() - 0.5;
        assert!((corner.gap - expected).abs() < 1.0e-3, "{corner:?}");
    }

    #[test]
    fn two_boxes_face_to_face_are_apart_by_the_gap_between_their_faces() {
        let s = separation(
            &support_at(&CUBE, vec3(0.0, 4.0, 0.0)),
            &support_at(&CUBE, Vec3::ZERO),
        );
        assert!((s.gap - 3.0).abs() < 1.0e-4, "{s:?}");
        assert!((s.direction - Vec3::Y).length() < 1.0e-3, "{s:?}");
    }

    #[test]
    fn a_capsule_is_measured_from_its_segment_not_its_center() {
        // Upright capsule: the cap reaches 0.75 above center.
        let s = separation(
            &support_at(&CAPSULE, vec3(0.0, 4.0, 0.0)),
            &support_at(&CUBE, Vec3::ZERO),
        );
        assert!((s.gap - (4.0 - 0.75 - 0.5)).abs() < 1.0e-4, "{s:?}");

        // Laid on its side, the same capsule reaches only 0.25 down.
        let sideways = separation(
            &turned(&CAPSULE, vec3(0.0, 4.0, 0.0), [0.0, 0.0, 90.0]),
            &support_at(&CUBE, Vec3::ZERO),
        );
        assert!(
            (sideways.gap - (4.0 - 0.25 - 0.5)).abs() < 1.0e-4,
            "{sideways:?}"
        );
    }

    #[test]
    fn two_crossed_capsules_are_apart_by_the_gap_between_their_segments() {
        let a = turned(&CAPSULE, vec3(0.0, 2.0, 0.0), [0.0, 0.0, 90.0]);
        let b = turned(&CAPSULE, Vec3::ZERO, [90.0, 0.0, 0.0]);
        let s = separation(&a, &b);
        assert!((s.gap - (2.0 - 0.5)).abs() < 1.0e-3, "{s:?}");
    }

    // The gap does not depend on which shape is asked about first, and the
    // direction simply turns around.
    #[test]
    fn swapping_the_pair_reverses_the_direction_and_keeps_the_gap() {
        for pair in [(BALL, CUBE), (CAPSULE, CUBE), (CAPSULE, BALL), (CUBE, CUBE)] {
            let a = turned(&pair.0, vec3(1.5, 2.5, 0.5), [10.0, 20.0, 30.0]);
            let b = turned(&pair.1, Vec3::ZERO, [0.0, 45.0, 0.0]);
            let forward = separation(&a, &b);
            let backward = separation(&b, &a);
            assert!(
                (forward.gap - backward.gap).abs() < 1.0e-3,
                "{pair:?}: {forward:?} {backward:?}"
            );
            assert!(
                (forward.direction + backward.direction).length() < 1.0e-3,
                "{pair:?}: {forward:?} {backward:?}"
            );
        }
    }

    // The witness point has to sit on the far shape's surface: a sweep uses it
    // as the contact point.
    #[test]
    fn the_witness_point_lands_on_the_far_shapes_surface() {
        for shape in [BALL, CUBE, CAPSULE] {
            let a = support_at(&BALL, vec3(0.0, 5.0, 0.0));
            let b = turned(&shape, Vec3::ZERO, [0.0, 30.0, 0.0]);
            let s = separation(&a, &b);
            assert!(b.contains(s.on_b + s.direction * -1.0e-3), "{shape:?}");
            assert!(!b.contains(s.on_b + s.direction * 1.0e-2), "{shape:?}");
        }
    }

    #[test]
    fn containment_answers_for_every_shape() {
        assert!(support_at(&BALL, Vec3::ZERO).contains(vec3(0.0, 0.4, 0.0)));
        assert!(!support_at(&BALL, Vec3::ZERO).contains(vec3(0.0, 0.6, 0.0)));
        assert!(support_at(&CUBE, Vec3::ZERO).contains(vec3(0.4, -0.4, 0.4)));
        assert!(!support_at(&CUBE, Vec3::ZERO).contains(vec3(0.6, 0.0, 0.0)));
        // The capsule reaches 0.75 up the y axis but only 0.25 out on x.
        assert!(support_at(&CAPSULE, Vec3::ZERO).contains(vec3(0.0, 0.7, 0.0)));
        assert!(!support_at(&CAPSULE, Vec3::ZERO).contains(vec3(0.0, 0.8, 0.0)));
        assert!(!support_at(&CAPSULE, Vec3::ZERO).contains(vec3(0.3, 0.0, 0.0)));
    }

    /// The gap between a ball and a box worked out in the box's own frame,
    /// where the nearest point of the box is a clamp.
    fn exact_ball_box_gap(center: Vec3, radius: f32, half: Vec3, pose: Pose) -> f32 {
        let local = pose.to_local(center);
        (local - local.clamp(-half, half)).length() - radius
    }

    // The ball's center is inside the top face's outline and 0.395 above it,
    // so a 0.4 ball dips 5 mm into the box. The center is built the way the
    // grid that found it built it: a literal 1.295 rounds one ulp lower and
    // takes a different path.
    #[test]
    fn a_ball_just_into_a_turned_box_overlaps_it() {
        let ball = ColliderShape::Ball { radius: 0.4 };
        let cuboid = ColliderShape::Cuboid {
            half_extents: [1.5, 0.5, 0.8],
        };
        let grid = |n: f32| (n - 5.5) * 0.37;
        let a = support_at(&ball, vec3(grid(6.0), grid(4.0), grid(9.0)));
        let b = turned(&cuboid, vec3(0.3, -0.2, 0.1), [20.0, 50.0, 70.0]);
        let exact = exact_ball_box_gap(a.pose.position, 0.4, vec3(1.5, 0.5, 0.8), b.pose);
        assert!(exact < 0.0, "{exact}");
        for s in [separation(&a, &b), separation(&b, &a)] {
            assert!(s.is_entangled() || s.gap < 0.0, "{s:?}");
            assert!((s.gap - exact).abs() < 1.0e-4, "{s:?} against {exact}");
        }
    }

    // A grid of ball centers around boxes turned about every axis at once,
    // checked against the closed form. Rounding lands support points on a
    // face the simplex already spans, which is where the descent has to hold
    // its answer rather than lose it.
    #[test]
    fn a_ball_and_a_turned_box_agree_with_the_closed_form_everywhere() {
        let radius = 0.4;
        let half = vec3(1.5, 0.5, 0.8);
        let ball = ColliderShape::Ball { radius };
        let cuboid = ColliderShape::Cuboid {
            half_extents: half.to_array(),
        };
        let turns = [
            [20.0, 50.0, 70.0],
            [35.0, -15.0, 110.0],
            [-60.0, 25.0, 5.0],
            [10.0, 80.0, -30.0],
            [45.0, 45.0, 45.0],
            [0.5, 89.5, 13.0],
        ];
        let grid = |n: i32| (n as f32 - 5.5) * 0.37;
        let (mut inside, mut apart) = (0, 0);
        for euler in turns {
            let b = turned(&cuboid, vec3(0.3, -0.2, 0.1), euler);
            for i in 0..12 {
                for j in 0..12 {
                    for k in 0..12 {
                        let a = support_at(&ball, vec3(grid(i), grid(j), grid(k)));
                        let exact = exact_ball_box_gap(a.pose.position, radius, half, b.pose);
                        for s in [separation(&a, &b), separation(&b, &a)] {
                            if s.is_entangled() {
                                // Only a center inside the box, or too near
                                // it for f32 to prove a separation, leaves no
                                // direction between the cores.
                                assert!(exact + radius < 1.0e-3, "{euler:?} {i} {j} {k}: {s:?}");
                            } else {
                                assert!(
                                    (s.gap - exact).abs() < 1.0e-4,
                                    "{euler:?} {i} {j} {k}: {s:?} against {exact}"
                                );
                            }
                        }
                        if exact < 0.0 {
                            inside += 1;
                        } else {
                            apart += 1;
                        }
                    }
                }
            }
        }
        assert!(
            inside > 100 && apart > 100,
            "{inside} overlapping, {apart} apart"
        );
    }

    // A capsule standing just clear of a floor a kilometer across, whose
    // corners are so far off that rounding there rivals the capsule's radius.
    // The diagonal is where the floor's two halves tie.
    #[test]
    fn a_capsule_standing_on_a_vast_floor_is_clear_of_it() {
        let half = vec3(500.0, 5.0, 500.0);
        let slab = ColliderShape::Cuboid {
            half_extents: half.to_array(),
        };
        for euler in [[0.0; 3], [12.0, 0.0, 0.0], [7.0, 33.0, -15.0]] {
            let up = Quat::from_euler_deg(euler).rotate(Vec3::Y);
            let floor = turned(&slab, up * -half.y, euler);
            for radius in [0.1, 0.3] {
                let capsule = ColliderShape::Capsule {
                    half_height: 0.5,
                    radius,
                };
                for step in -200..200 {
                    let x = step as f32 * 0.037;
                    for z in [x, -x, 0.4 * x + 1.3] {
                        let foot = floor.pose.rotation.rotate(vec3(x, 0.0, z));
                        let center = foot + up * (radius + 5.0e-4) + vec3(0.0, 0.5, 0.0);
                        let s = separation(&support_at(&capsule, center), &floor);
                        assert!(!s.is_entangled(), "{euler:?} {radius} {x} {z}: {s:?}");
                        assert!((s.gap - 5.0e-4).abs() < 1.0e-4, "{euler:?} {x} {z}: {s:?}");
                        assert!((s.direction - up).length() < 1.0e-3, "{x} {z}: {s:?}");
                    }
                }
            }
        }
    }

    // Two runs of the same query must land on the same bits: a query whose
    // answer drifted would take the whole simulation with it.
    #[test]
    fn the_same_query_returns_the_same_bits() {
        let a = turned(&CAPSULE, vec3(0.3, 2.7, -1.1), [15.0, 40.0, 5.0]);
        let b = turned(&CUBE, Vec3::ZERO, [0.0, 22.5, 0.0]);
        let first = separation(&a, &b);
        let second = separation(&a, &b);
        assert_eq!(first.gap.to_bits(), second.gap.to_bits());
        assert_eq!(first.direction.to_array(), second.direction.to_array());
    }
}
