use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::{Ends, KeepsSharp, Ring, Round, Surface, Triangles};
use crate::geometry::Vert;
use crate::geometry::extrude::{
    BOTTOM_COLOR, SIDE_COLOR, TOP_COLOR, extrude_outline, extrude_sharp,
};
use crate::geometry::outline::{
    distinct_points, ear_clip, edge_normals, inset_outline, keeps_shape, miters, shrink_rates,
};

// The most of the inset that would close up an edge a radius may reach.
const MOST_OF_EDGE: f32 = 0.98;

// How often a radius that makes parts of the outline touch is halved.
const MAX_HALVINGS: usize = 8;

// The least of its drawn length an edge keeps in the caps' texture.
const MIN_TEXTURE: f32 = 0.25;

/// Extrude `profile` as [`build_extrude`](crate::geometry::build_extrude) does,
/// the rims where its sides meet its two caps rounded by `edge_radius` in
/// `edge_segments` steps.
///
/// The radius is cut to half the height, or all of it where one cap's rim stays
/// sharp, and to what the shortest edges have room for, then halved while parts
/// of the outline would touch. An outline with no room at all keeps sharp rims.
/// The steps are cut to 1 to 8.
///
/// The edges around a cap or a wall that `keeps_sharp` picks stay sharp.
///
/// # Errors
///
/// Returns an error where `build_extrude` does, or if the rounded mesh exceeds
/// the u16 index limit.
pub(in crate::geometry) fn build_rounded_extrude(
    profile: &[[f32; 2]],
    height: f32,
    corner_radius: f32,
    corner_segments: u32,
    edge_radius: f32,
    edge_segments: u32,
    keeps_sharp: KeepsSharp<'_>,
) -> Result<(Vec<Vert>, Vec<u16>), String> {
    let half_height = height / 2.0;
    let at = |[x, z]: [f32; 2], y: f32| [x, y, z];
    let fixed = |a: [f32; 2], b: [f32; 2]| {
        keeps_sharp(&[
            at(a, half_height),
            at(b, half_height),
            at(a, -half_height),
            at(b, -half_height),
        ])
    };
    let sharp_outline = extrude_outline(profile, height, corner_radius, corner_segments, fixed)?;
    let sharp = || extrude_sharp(&sharp_outline, height);
    if edge_radius <= 0.0 {
        return sharp();
    }
    let outline = distinct_points(&sharp_outline);
    let ends = Ends {
        half_height,
        sharp: [half_height, -half_height].map(|y| {
            let cap: Vec<[f32; 3]> = outline.iter().map(|&p| at(p, y)).collect();
            keeps_sharp(&cap)
        }),
    };
    let round = Round::new(edge_radius.min(ends.room()), edge_segments);

    // At each end a cap's point, then two for each side at every step, and two
    // more where the cap's texture meets the side's.
    let vert_count = outline.len().saturating_mul(2 * (2 * round.steps + 3));
    if vert_count > 65536 {
        return Err(format!(
            "extrude profile of {} points with edge_segments={} produces {vert_count} vertices, exceeding the u16 limit",
            outline.len(),
            round.steps
        ));
    }

    // Moving the edges in would part ones that touch, and leave a groove where
    // the sharp shape is refused.
    let whole_cap = ear_clip(&outline)?;

    let normals = edge_normals(&outline);
    let n = outline.len();
    let fixed: Vec<bool> = (0..n)
        .map(|i| fixed(outline[i], outline[(i + 1) % n]))
        .collect();
    let Some(miters) = miters(&normals, &fixed) else {
        return sharp();
    };
    let shrink = shrink_rates(&outline, &normals, &miters);
    let fastest = shrink.iter().copied().fold(f32::MIN_POSITIVE, f32::max);
    let shape = RoundedExtrude {
        texture_reach: texture_reach(&shrink),
        outline,
        normals,
        fixed,
        miters,
        ends,
        whole_cap,
    };
    let largest = round.radius.min(MOST_OF_EDGE / fastest);
    let fitted = core::iter::successors(Some(largest), |r| Some(r / 2.0))
        .take(MAX_HALVINGS + 1)
        .find_map(|radius| Some((radius, shape.cap(radius)?)));
    let Some((radius, cap)) = fitted else {
        return sharp();
    };
    Ok(shape.build(&Round { radius, ..round }, &cap))
}

// How far past each point the caps' texture may be laid out. An edge between
// concave corners shrinks there, and would turn around where it is short. Its
// neighbors share the limit, so the texture stays whole across the corner.
fn texture_reach(shrink: &[f32]) -> Vec<f32> {
    let n = shrink.len();
    let reach = |edge: usize| (1.0 - MIN_TEXTURE) / (-shrink[edge]).max(f32::MIN_POSITIVE);
    (0..n)
        .map(|point| reach((point + n - 1) % n).min(reach(point)))
        .collect()
}

struct RoundedExtrude {
    // Counter-clockwise, in X and Z.
    outline: Vec<[f32; 2]>,
    // Each edge's, facing out.
    normals: Vec<[f32; 2]>,
    // The edges whose walls keep sharp edges, which the round leaves in place.
    fixed: Vec<bool>,
    // How far each point moves out when every other edge moves out by 1.
    miters: Vec<[f32; 2]>,
    // How far past each point the caps' texture may be laid out.
    texture_reach: Vec<f32>,
    ends: Ends,
    // The triangles of a cap with a sharp rim.
    whole_cap: Vec<[usize; 3]>,
}

impl RoundedExtrude {
    // The triangles of the flat a round of `radius` leaves of a cap, or `None`
    // where the outline has no room for it.
    fn cap(&self, radius: f32) -> Option<Vec<[usize; 3]>> {
        let flat = inset_outline(&self.outline, &self.miters, radius);
        if keeps_shape(&self.outline, &flat) {
            ear_clip(&flat).ok()
        } else {
            None
        }
    }

    fn build(&self, round: &Round, cap: &[[usize; 3]]) -> (Vec<Vert>, Vec<u16>) {
        let mut out = Triangles::default();
        for end in [1.0, -1.0] {
            let ring = round.flat(end, self.ends);
            let cap = if self.ends.is_sharp(end) {
                &self.whole_cap
            } else {
                cap
            };
            for &[a, b, c] in cap {
                // A cap's normal has no part of the edge's.
                let [a, b, c] = [a, b, c].map(|p| self.vertex(&ring, p, p));
                // The outline runs clockwise seen from above.
                out.add(if end > 0.0 { [c, b, a] } else { [a, b, c] });
            }
        }
        for rings in round.rings(self.ends) {
            for pair in rings.windows(2) {
                self.band(&pair[0], &pair[1], &mut out);
            }
        }
        out.finish()
    }

    // The faces between a ring and the next one down.
    fn band(&self, upper: &Ring, lower: &Ring, out: &mut Triangles) {
        for edge in 0..self.outline.len() {
            let next = (edge + 1) % self.outline.len();
            let at = |ring, point| self.vertex(ring, point, edge);
            out.quad([
                at(lower, edge),
                at(upper, edge),
                at(upper, next),
                at(lower, next),
            ]);
        }
    }

    // A point of the outline on a ring, as a corner of the face over `edge`.
    fn vertex(&self, ring: &Ring, point: usize, edge: usize) -> Vert {
        let inset =
            |by: f32| [0, 1].map(|k| self.outline[point][k] - self.miters[point][k] * by + 0.0);
        let [x, z] = inset(ring.inset);
        let [nx, nz] = self.normals[edge];
        let [out, up] = match ring.surface {
            Surface::Side if self.fixed[edge] => [1.0, 0.0],
            _ => ring.normal,
        };
        let normal = [nx * out + 0.0, up, nz * out + 0.0];
        let (color, uv) = match ring.surface {
            Surface::Cap => {
                let least = ring.inset * MIN_TEXTURE - self.texture_reach[point];
                let [u, v] = inset(ring.laid_out.max(least));
                let color = if ring.end > 0.0 {
                    TOP_COLOR
                } else {
                    BOTTOM_COLOR
                };
                (color, [u, v * ring.end])
            }
            Surface::Side => {
                // Along the edge from its first point.
                let [from_x, from_z] = self.outline[edge];
                let u = (z - from_z) * nx - (x - from_x) * nz;
                (SIDE_COLOR, [u, self.ends.half_height + ring.laid_out])
            }
        };
        ([x, ring.y, z], normal, color, uv)
    }
}
