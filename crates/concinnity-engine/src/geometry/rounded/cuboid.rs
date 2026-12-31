use alloc::vec::Vec;

use concinnity_core::math::vec3::normalize;
use concinnity_core::math::{atan2, sqrt};

use super::{Round, Triangles};
use crate::geometry::Vert;
use crate::geometry::primitives::{BOX_COLOR, build_box};

/// Build a box as [`build_box`] does, its edges and corners rounded by
/// `edge_radius` in `edge_segments` steps.
///
/// The radius is cut to the smallest half-extent, and the steps to 1 to 8.
pub(in crate::geometry) fn build_rounded_box(
    half_extents: [f32; 3],
    edge_radius: f32,
    edge_segments: u32,
) -> (Vec<Vert>, Vec<u16>) {
    let radius = half_extents.into_iter().fold(edge_radius, f32::min);
    if radius <= 0.0 {
        return build_box(half_extents);
    }
    let shape = RoundedBox {
        half: half_extents,
        round: Round::new(radius, edge_segments),
    };
    let mut out = Triangles::default();
    for axis in 0..3 {
        shape.faces(axis, &mut out);
        shape.edges(axis, &mut out);
    }
    for corner in 0..8 {
        shape.corner([0, 1, 2].map(|k| corner >> k & 1 == 1), &mut out);
    }
    out.finish()
}

// A point on the box: the corner it belongs to, by which axes are negative,
// and how many steps it leans toward each axis. The steps add up to a round's.
#[derive(Clone, Copy)]
struct Point {
    negative: [bool; 3],
    steps: [usize; 3],
}

struct RoundedBox {
    half: [f32; 3],
    round: Round,
}

impl RoundedBox {
    // The two flat faces across `axis`.
    fn faces(&self, axis: usize, out: &mut Triangles) {
        let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
        let mut steps = [0; 3];
        steps[axis] = self.round.steps;
        for back in [false, true] {
            let corners = [(true, true), (false, true), (false, false), (true, false)];
            let points = corners.map(|(on_b, on_c)| {
                let mut negative = [back; 3];
                (negative[b], negative[c]) = (on_b, on_c);
                Point { negative, steps }
            });
            self.quad(points, back, out);
        }
    }

    // The four rounds that run along `axis`.
    fn edges(&self, axis: usize, out: &mut Triangles) {
        let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
        for (on_b, on_c) in [(false, false), (true, false), (true, true), (false, true)] {
            let point = |step: usize, near: bool| {
                let (mut negative, mut steps) = ([near; 3], [0; 3]);
                (negative[b], negative[c]) = (on_b, on_c);
                (steps[b], steps[c]) = (self.round.steps - step, step);
                Point { negative, steps }
            };
            for s in 0..self.round.steps {
                let points = [
                    point(s, true),
                    point(s + 1, true),
                    point(s + 1, false),
                    point(s, false),
                ];
                self.quad(points, on_b != on_c, out);
            }
        }
    }

    // The eighth of a sphere at one corner.
    fn corner(&self, negative: [bool; 3], out: &mut Triangles) {
        let n = self.round.steps;
        let flip = negative.iter().filter(|&&on| on).count() % 2 == 1;
        let point = |x: usize, y: usize| Point {
            negative,
            steps: [x, y, n - x - y],
        };
        for x in 0..n {
            for y in 0..n - x {
                self.triangle([point(x + 1, y), point(x, y + 1), point(x, y)], flip, out);
                if x + y + 2 <= n {
                    let between = [point(x + 1, y), point(x + 1, y + 1), point(x, y + 1)];
                    self.triangle(between, flip, out);
                }
            }
        }
    }

    fn quad(&self, points: [Point; 4], flip: bool, out: &mut Triangles) {
        let face = nearest_face(&points);
        let [a, b, c, d] = points.map(|p| self.vertex(face, p));
        out.quad(if flip { [a, d, c, b] } else { [a, b, c, d] });
    }

    fn triangle(&self, points: [Point; 3], flip: bool, out: &mut Triangles) {
        let face = nearest_face(&points);
        let [a, b, c] = points.map(|p| self.vertex(face, p));
        out.add(if flip { [a, c, b] } else { [a, b, c] });
    }

    // `point` with the texture of the face across the axis `face`.
    fn vertex(&self, face: usize, Point { negative, steps }: Point) -> Vert {
        let Round { radius, sines, .. } = &self.round;
        let mut lean = steps.map(|s| sines[s]);
        // On a face or an edge the sines are already a unit vector.
        if !steps.contains(&0) {
            lean = normalize(lean);
        }
        let side = negative.map(|on| if on { -1.0 } else { 1.0 });
        // Adding zero turns a negative zero positive, so that corners compare
        // equal.
        let signed = |k: usize, v: f32| side[k] * v + 0.0;
        let core = self.half.map(|h| h - radius);
        let pos = core::array::from_fn(|k| {
            // Exact on the faces, whatever the sum would round to.
            let whole = steps[k] == self.round.steps;
            signed(
                k,
                if whole {
                    self.half[k]
                } else {
                    core[k] + radius * lean[k]
                },
            )
        });
        let normal = core::array::from_fn(|k| signed(k, lean[k]));

        // The round laid out flat: as far from the face as along the curve.
        let away = sqrt(
            (0..3)
                .filter(|&k| k != face)
                .map(|k| lean[k] * lean[k])
                .sum(),
        );
        let stretch = if away > 0.0 {
            radius * atan2(away, lean[face]) / away
        } else {
            0.0
        };
        let flat = |k: usize| signed(k, core[k] + stretch * lean[k]);
        let [hx, hy, hz] = self.half;
        let uv = match face {
            0 => [hz - side[0] * flat(2), hy - flat(1)],
            1 => [hx + flat(0), hz + side[1] * flat(2)],
            _ => [hx + side[2] * flat(0), hy - flat(1)],
        };
        (pos, normal, BOX_COLOR, uv)
    }
}

// The axis of the face `points` lean toward most. One halfway between faces
// goes to the first.
fn nearest_face(points: &[Point]) -> usize {
    let lean = |k: usize| points.iter().map(|p| p.steps[k]).sum::<usize>();
    (1..3).fold(0, |best, k| if lean(k) > lean(best) { k } else { best })
}
