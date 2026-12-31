use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::f32::consts::{FRAC_PI_2, TAU};

use concinnity_core::math::{cos, sin};

use super::{Round, Triangles};
use crate::geometry::Vert;
use crate::geometry::primitives::{
    CYLINDER_CAP_COLOR, CYLINDER_SIDE_COLOR, build_cylinder, repeats_around,
};

/// Build a cylinder as [`build_cylinder`] does, its two rims rounded by
/// `edge_radius` in `edge_segments` steps.
///
/// The radius is cut to the smaller of the cylinder's radius and half its
/// height, and the steps to 1 to 8.
///
/// # Errors
///
/// Returns an error if the tessellation exceeds the u16 index limit.
pub(in crate::geometry) fn build_rounded_cylinder(
    radius: f32,
    height: f32,
    segments: u32,
    edge_radius: f32,
    edge_segments: u32,
) -> Result<(Vec<Vert>, Vec<u16>), String> {
    let half_height = height / 2.0;
    let edge_radius = edge_radius.min(radius).min(half_height);
    if edge_radius <= 0.0 {
        return build_cylinder(radius, height, segments);
    }
    let round = Round::new(edge_radius, edge_segments);
    let steps = round.steps;
    let segments = segments.max(3) as usize;
    // Each end has a ring at both sides of its round, one between each two
    // steps, and a second one where the cap's texture meets the side's.
    let vert_count = segments.saturating_add(1).saturating_mul(2 * (steps + 2));
    if vert_count > 65536 {
        return Err(format!(
            "cylinder segments={segments} with edge_segments={steps} produces {vert_count} vertices, exceeding the u16 limit"
        ));
    }

    let shape = RoundedCylinder {
        radius,
        half_height,
        round,
        segments,
        around: repeats_around(radius),
    };
    // The caps' texture reaches to the middle of the round, or just past it.
    let join = steps.div_ceil(2);
    let cap = |up: f32| {
        let middle = Ring {
            radius: 0.0,
            along: 0.0,
            ..shape.ring(0, Surface::Cap, up)
        };
        let rings = (0..=join).map(|step| shape.ring(step, Surface::Cap, up));
        core::iter::once(middle).chain(rings).collect::<Vec<_>>()
    };
    let side = |up: f32| (join..=steps).map(move |step| (step, up));
    let mut bottom = cap(-1.0);
    bottom.reverse();
    let sides: Vec<Ring> = side(1.0)
        .chain(side(-1.0).rev())
        .map(|(step, up)| shape.ring(step, Surface::Side, up))
        .collect();

    let mut out = Triangles::default();
    for rings in [cap(1.0), sides, bottom] {
        for pair in rings.windows(2) {
            shape.band(&pair[0], &pair[1], &mut out);
        }
    }
    Ok(out.finish())
}

#[derive(Clone, Copy)]
enum Surface {
    Cap,
    Side,
}

// A level circle of vertices.
struct Ring {
    // 1 at the top end of the cylinder, -1 at the bottom.
    end: f32,
    radius: f32,
    y: f32,
    // The normal's parts away from the axis and up.
    normal: [f32; 2],
    surface: Surface,
    // How far along the profile the texture is: out from the middle of a cap,
    // or down from the top of the side.
    along: f32,
}

struct RoundedCylinder {
    radius: f32,
    half_height: f32,
    round: Round,
    segments: usize,
    // Texture repeats around the side.
    around: f32,
}

impl RoundedCylinder {
    // The ring `step` steps down from the cap at the top, where `up` is 1, or
    // up from the one at the bottom, where it is -1.
    fn ring(&self, step: usize, surface: Surface, up: f32) -> Ring {
        let Round {
            radius: edge,
            steps,
            ref sines,
        } = self.round;
        let (out, rise) = (sines[step], sines[steps - step]);
        let (core, core_height) = (self.radius - edge, self.half_height - edge);
        // Exact at both ends, whatever the sums would round to.
        let radius = if step == steps {
            self.radius
        } else {
            core + edge * out
        };
        let y = if step == 0 {
            self.half_height
        } else {
            core_height + edge * rise
        };
        let curve = |steps_away: usize| edge * FRAC_PI_2 * steps_away as f32 / steps as f32;
        let along = match surface {
            Surface::Cap => core + curve(step),
            Surface::Side => self.half_height - up * (core_height + curve(steps - step)),
        };
        Ring {
            end: up,
            radius,
            // Adding zero turns a negative zero positive.
            y: up * y + 0.0,
            normal: [out, up * rise + 0.0],
            surface,
            along,
        }
    }

    // The faces between a ring and the next one down.
    fn band(&self, upper: &Ring, lower: &Ring, out: &mut Triangles) {
        for i in 0..self.segments {
            let at = |ring, i| self.vertex(ring, i);
            out.quad([
                at(upper, i),
                at(upper, i + 1),
                at(lower, i + 1),
                at(lower, i),
            ]);
        }
    }

    fn vertex(&self, ring: &Ring, i: usize) -> Vert {
        // One past the last segment, where the side's texture ends on the first.
        let angle = (i % self.segments) as f32 / self.segments as f32 * TAU;
        let (x, z) = (cos(angle), sin(angle));
        let [out, up] = ring.normal;
        let pos = [x * ring.radius + 0.0, ring.y, z * ring.radius + 0.0];
        let normal = [x * out + 0.0, up, z * out + 0.0];
        let (color, uv) = match ring.surface {
            // Seen from below, the texture's v runs the other way.
            Surface::Cap => (
                CYLINDER_CAP_COLOR,
                [x * ring.along, z * ring.along * ring.end],
            ),
            Surface::Side => (
                CYLINDER_SIDE_COLOR,
                [
                    (1.0 - i as f32 / self.segments as f32) * self.around,
                    ring.along,
                ],
            ),
        };
        (pos, normal, color, uv)
    }
}
