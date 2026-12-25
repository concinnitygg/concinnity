// The skin over a run of matching outlines, and the shading of its edges. The
// lathe, loft and sweep generators all build through it.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use concinnity_core::math::vec3::{add, cross, dot, length, normalize, scale, sub, try_normalize};
use concinnity_core::math::{SaturatingFrom, acos, cos, sin_cos};

use super::Piece;
use super::build::{MAX_VERTICES, check_vertex_count};
use crate::geometry::outline::{ear_clip, signed_area};
use crate::geometry::primitives::repeats_around;

const COLOR: [f32; 3] = [0.72, 0.70, 0.68];

// Below this a face has no direction of its own.
const MIN_AREA: f32 = 1e-12;

// One outline placed in space. Every ring of a skin has the same point count.
pub(super) type Ring = Vec<[f32; 3]>;

#[derive(Clone, Copy)]
struct Corner {
    pos: [f32; 3],
    uv: [f32; 2],
}

// Triangles before their corners are shaded and shared.
#[derive(Default)]
pub(super) struct Surface {
    triangles: Vec<[Corner; 3]>,
}

impl Surface {
    // Add a triangle, unless two of its corners meet. Adding zero turns a
    // negative zero positive, so equal positions have equal bits.
    #[expect(clippy::float_cmp, reason = "only corners at one position meet")]
    fn push(&mut self, corners: [Corner; 3]) {
        let [a, b, c] = corners.map(|c| Corner {
            pos: c.pos.map(|v| v + 0.0),
            uv: c.uv,
        });
        if a.pos != b.pos && b.pos != c.pos && c.pos != a.pos {
            self.triangles.push([a, b, c]);
        }
    }

    // Skin each ring to the next, and the last to the first when `closed`.
    // `uv` takes a ring and a point, each running one past its last where the
    // skin wraps around, and the outline edge whose face the corner is on.
    pub(super) fn skin(
        &mut self,
        rings: &[Ring],
        closed: bool,
        uv: impl Fn(usize, usize, usize) -> [f32; 2],
    ) {
        let spans = if closed { rings.len() } else { rings.len() - 1 };
        for r in 0..spans {
            let (near, far) = (&rings[r], &rings[(r + 1) % rings.len()]);
            let n = near.len();
            for p in 0..n {
                let q = (p + 1) % n;
                let a = Corner {
                    pos: near[p],
                    uv: uv(r, p, p),
                };
                let b = Corner {
                    pos: near[q],
                    uv: uv(r, p + 1, p),
                };
                let c = Corner {
                    pos: far[q],
                    uv: uv(r + 1, p + 1, p),
                };
                let d = Corner {
                    pos: far[p],
                    uv: uv(r + 1, p, p),
                };
                self.push([a, b, c]);
                self.push([a, c, d]);
            }
        }
    }

    // Fill the first and last rings, whose outlines are `first` and `last`.
    pub(super) fn cap(
        &mut self,
        rings: &[Ring],
        first: &[[f32; 2]],
        last: &[[f32; 2]],
    ) -> Result<(), String> {
        let (Some(start), Some(end)) = (rings.first(), rings.last()) else {
            return Ok(());
        };
        for (ring, outline, flip) in [(start, first, true), (end, last, false)] {
            let area = signed_area(outline);
            // A loft may close to a point or a line, which has nothing to fill.
            if area == 0.0 {
                continue;
            }
            // Ear clipping reads the outline counter-clockwise.
            let order: Vec<usize> = if area > 0.0 {
                (0..outline.len()).collect()
            } else {
                (0..outline.len()).rev().collect()
            };
            let ordered: Vec<[f32; 2]> = order.iter().map(|&i| outline[i]).collect();
            for t in ear_clip(&ordered)? {
                let [a, b, c] = t.map(|i| Corner {
                    pos: ring[order[i]],
                    uv: ordered[i],
                });
                self.push(if flip == (area > 0.0) {
                    [a, c, b]
                } else {
                    [a, b, c]
                });
            }
        }
        Ok(())
    }

    // The finished piece: faces turned outward, corners shaded with edges
    // sharper than `smooth_angle` degrees kept hard, equal corners shared.
    pub(super) fn finish(mut self, smooth_angle: f32) -> Result<Piece, String> {
        if self.volume() < 0.0 {
            for t in &mut self.triangles {
                t.swap(1, 2);
            }
        }
        self.turn_textures();
        if self.triangles.is_empty() {
            return Err("the outline encloses nothing".to_string());
        }
        let normals = self.normals(smooth_angle);
        let mut seen = BTreeMap::new();
        let (mut vertices, mut indices) = (Vec::new(), Vec::new());
        for (corner, normal) in self.triangles.iter().flatten().zip(normals) {
            let key = (
                corner.pos.map(f32::to_bits),
                normal.map(f32::to_bits),
                corner.uv.map(f32::to_bits),
            );
            let index = *seen.entry(key).or_insert_with(|| {
                vertices.push((corner.pos, normal, COLOR, corner.uv));
                vertices.len() - 1
            });
            indices.push(u16::saturating_from(index));
        }
        check_vertex_count(vertices.len())?;
        Ok((vertices, indices))
    }

    // Run v back on the faces whose texture is seen from behind, so that every
    // face reads a normal map the same way up. Faces wind counter-clockwise
    // from outside by now, and v runs down an image, so the texture is seen
    // from the front where it winds the other way.
    fn turn_textures(&mut self) {
        for t in &mut self.triangles {
            let [a, b, c] = t.map(|c| c.uv);
            let area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
            if area > 0.0 {
                for corner in t {
                    corner.uv[1] = 0.0 - corner.uv[1];
                }
            }
        }
    }

    fn volume(&self) -> f32 {
        // Measured from a corner of the surface, to keep the terms small.
        let Some(origin) = self.triangles.first().map(|t| t[0].pos) else {
            return 0.0;
        };
        self.triangles
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|c| sub(c.pos, origin));
                dot(a, cross(b, c))
            })
            .sum()
    }

    // One normal per corner: the faces around its position that turn less than
    // `smooth_angle` from its own, weighted by their angle there.
    fn normals(&self, smooth_angle: f32) -> Vec<[f32; 3]> {
        // A little under the limit, so an edge at exactly the angle is smooth.
        let limit = cos(smooth_angle.clamp(0.0, 180.0).to_radians()) - 1e-4;
        // `None` for a face too thin to have a normal.
        let faces: Vec<Option<[f32; 3]>> = self
            .triangles
            .iter()
            .map(|[a, b, c]| {
                let n = cross(sub(b.pos, a.pos), sub(c.pos, a.pos));
                try_normalize(n, MIN_AREA)
            })
            .collect();
        let mut around: BTreeMap<[u32; 3], Vec<(usize, f32)>> = BTreeMap::new();
        for (f, t) in self.triangles.iter().enumerate() {
            for k in 0..3 {
                let [at, next, prev] = [t[k].pos, t[(k + 1) % 3].pos, t[(k + 2) % 3].pos];
                let turn = dot(normalize(sub(next, at)), normalize(sub(prev, at)));
                around
                    .entry(at.map(f32::to_bits))
                    .or_default()
                    .push((f, acos(turn.clamp(-1.0, 1.0))));
            }
        }
        let mut out = Vec::with_capacity(self.triangles.len() * 3);
        for (f, t) in self.triangles.iter().enumerate() {
            for corner in t {
                let mut sum = [0.0; 3];
                for &(other, weight) in &around[&corner.pos.map(f32::to_bits)] {
                    // A face without a normal takes its neighbors'.
                    if let Some(near) = faces[other]
                        && faces[f].is_none_or(|own| dot(own, near) >= limit)
                    {
                        sum = add(sum, scale(near, weight));
                    }
                }
                let own = faces[f].unwrap_or([0.0, 1.0, 0.0]);
                out.push(try_normalize(sum, MIN_AREA).unwrap_or(own));
            }
        }
        out
    }
}

// Refuse a skin whose rings alone would pass the index limit, before building
// it.
pub(super) fn check_rings(rings: usize, points: usize) -> Result<(), String> {
    check_vertex_count(rings.saturating_mul(points).min(MAX_VERTICES * 2))
}

// The distance around `outline` up to each point, and back to the first.
pub(super) fn lengths_around(outline: &[[f32; 2]]) -> Vec<f32> {
    let mut total = 0.0;
    let mut out = vec![0.0];
    for (i, a) in outline.iter().enumerate() {
        let b = outline[(i + 1) % outline.len()];
        total += length([b[0] - a[0], b[1] - a[1], 0.0]);
        out.push(total);
    }
    out
}

// Turn an `[radius, y]` outline around the Y axis.
pub(super) fn lathe(
    outline: &[[f32; 2]],
    segments: u32,
    smooth_angle: f32,
) -> Result<Piece, String> {
    if let Some(i) = outline.iter().position(|p| p[0] < 0.0) {
        return Err(format!(
            "lathe `profile[{i}]` has a negative radius; keep the outline on one side of the axis"
        ));
    }
    let segments = segments.max(3) as usize;
    check_rings(segments, outline.len())?;
    let rings: Vec<Ring> = (0..segments)
        .map(|s| {
            let (sin, cos) = sin_cos(s as f32 / segments as f32 * core::f32::consts::TAU);
            outline
                .iter()
                .map(|&[r, y]| [r * cos, y, r * sin])
                .collect()
        })
        .collect();
    let radius = outline.iter().map(|p| p[0]).fold(0.0, f32::max);
    let around = repeats_around(radius) / segments as f32;
    let along = lengths_around(outline);
    let mut surface = Surface::default();
    let n = outline.len();
    // A face nearer level than upright takes the texture flat from above, as
    // wrapping it would pinch the texture toward the axis.
    let level: Vec<bool> = (0..n)
        .map(|p| {
            let (a, b) = (outline[p], outline[(p + 1) % n]);
            (b[0] - a[0]).abs() > (b[1] - a[1]).abs()
        })
        .collect();
    surface.skin(&rings, true, |r, p, edge| {
        if level[edge] {
            let [x, _, z] = rings[r % segments][p % n];
            [x, z]
        } else {
            [r as f32 * around, along[p]]
        }
    });
    surface.finish(smooth_angle)
}
