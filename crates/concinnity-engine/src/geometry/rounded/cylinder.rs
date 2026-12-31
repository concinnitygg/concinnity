use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::f32::consts::TAU;

use concinnity_core::math::{cos, sin};

use super::{Ends, KeepsSharp, Ring, Round, Surface, Triangles};
use crate::geometry::Vert;
use crate::geometry::primitives::{
    CYLINDER_CAP_COLOR, CYLINDER_SIDE_COLOR, build_cylinder, repeats_around,
};

/// Build a cylinder as [`build_cylinder`] does, its two rims rounded by
/// `edge_radius` in `edge_segments` steps.
///
/// The radius is cut to the smaller of the cylinder's radius and half its
/// height, or its whole height where one cap keeps a sharp rim, and the steps
/// to 1 to 8.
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
    keeps_sharp: KeepsSharp<'_>,
) -> Result<(Vec<Vert>, Vec<u16>), String> {
    let half_height = height / 2.0;
    let cap = |y: f32| [[radius, y, 0.0], [0.0, y, radius], [-radius, y, 0.0]];
    let ends = Ends {
        half_height,
        sharp: [half_height, -half_height].map(|y| keeps_sharp(&cap(y))),
    };
    let edge_radius = edge_radius.min(radius).min(ends.room());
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

    let [mut cap, side, mut bottom] = round.rings(ends);
    // The middle of each cap.
    let middle = |end: f32| Ring {
        inset: radius,
        laid_out: radius,
        ..round.flat(end, ends)
    };
    cap.insert(0, middle(1.0));
    bottom.push(middle(-1.0));

    let shape = RoundedCylinder {
        radius,
        half_height,
        segments,
        around: repeats_around(radius),
    };
    let mut out = Triangles::default();
    for rings in [cap, side, bottom] {
        for pair in rings.windows(2) {
            shape.band(&pair[0], &pair[1], &mut out);
        }
    }
    Ok(out.finish())
}

struct RoundedCylinder {
    radius: f32,
    half_height: f32,
    segments: usize,
    // Texture repeats around the side.
    around: f32,
}

impl RoundedCylinder {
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
        let radius = self.radius - ring.inset;
        let pos = [x * radius + 0.0, ring.y, z * radius + 0.0];
        let normal = [x * out + 0.0, up, z * out + 0.0];
        let (color, uv) = match ring.surface {
            // Seen from below, the texture's v runs the other way.
            Surface::Cap => {
                let out = self.radius - ring.laid_out;
                (CYLINDER_CAP_COLOR, [x * out, z * out * ring.end])
            }
            Surface::Side => (
                CYLINDER_SIDE_COLOR,
                [
                    (1.0 - i as f32 / self.segments as f32) * self.around,
                    self.half_height - ring.laid_out,
                ],
            ),
        };
        (pos, normal, color, uv)
    }
}
