// Removes one solid from another. The surfaces keep the normals, colors and
// texture coordinates they had, those of the cut shape turned inward.

use std::collections::HashMap;
use std::ops::{Add, Mul};
use std::panic::{AssertUnwindSafe, catch_unwind};

use boolmesh::prelude::{Manifold, OpType, compute_boolean};
use concinnity_core::math::vec3::{add, cross, dot, normalize, sub};
use concinnity_core::math::{SaturatingFrom, narrow_f32};
use concinnity_engine::components::MeshShape;
use concinnity_engine::geometry::{Piece, Vert, build_shape};

// Corners nearer than this share of a piece's size are one point.
const WELD: f32 = 1e-5;
// The least share of a cut that has to lie inside the mesh. Less is rounding
// where the two only touch.
const MIN_SHARED: f64 = 1e-9;

// What a corner carries besides its position: normal, color, uv.
#[derive(Debug, Clone, Default, PartialEq)]
struct Attributes([f64; 8]);

impl Add for Attributes {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] + other.0[i]))
    }
}

impl Mul<f64> for Attributes {
    type Output = Self;
    fn mul(self, by: f64) -> Self {
        Self(self.0.map(|v| v * by))
    }
}

struct Solid {
    mesh: Manifold<Attributes>,
    min: [f32; 3],
    max: [f32; 3],
}

impl Solid {
    fn overlaps(&self, other: &Self) -> bool {
        (0..3).all(|k| self.min[k] < other.max[k] && other.min[k] < self.max[k])
    }
}

// `pieces` less every shape in `cuts`, in order. A piece a cut swallows whole
// is dropped.
pub(super) fn subtract(pieces: &[Piece], cuts: &[MeshShape]) -> Result<Vec<Piece>, String> {
    let mut solids = pieces
        .iter()
        .map(|p| solid(p, false).map_err(|e| format!("it can't be cut: {e}")))
        .collect::<Result<Vec<_>, _>>()?;
    for (i, cut) in cuts.iter().enumerate() {
        let failed = |e: String| format!("`cuts[{i}]` (`{}`): {e}", cut.generator);
        if cut.edge_radius > 0.0 {
            return Err(failed("a cut can't have an `edge_radius`".to_string()));
        }
        let mut reached = false;
        for cutter in &build_shape(cut).map_err(failed)? {
            let cutter = solid(cutter, true).map_err(failed)?;
            let mut left = Vec::with_capacity(solids.len());
            for solid in solids {
                if solid.overlaps(&cutter) {
                    reached = reached || meet(&solid, &cutter).map_err(failed)?;
                    left.extend(remove(&solid, &cutter).map_err(failed)?);
                } else {
                    left.push(solid);
                }
            }
            solids = left;
        }
        if solids.is_empty() {
            return Err(failed("it removes the whole mesh".to_string()));
        }
        if !reached {
            return Err(failed("it does not reach the mesh".to_string()));
        }
    }
    solids.iter().map(|s| piece(&s.mesh)).collect()
}

// Whether the solids share any space. Ones that only touch do not.
fn meet(solid: &Solid, cutter: &Solid) -> Result<bool, String> {
    let shared = combine(solid, cutter, OpType::Intersect)?;
    Ok(shared.is_some_and(|s| volume(&s) > volume(&cutter.mesh) * MIN_SHARED))
}

// `from` less `cutter`, or `None` when nothing is left.
fn remove(from: &Solid, cutter: &Solid) -> Result<Option<Solid>, String> {
    Ok(combine(from, cutter, OpType::Subtract)?.map(|mesh| {
        let (min, max) = bounds(mesh.ps.iter().map(|p| p.to_array().map(narrow_f32)));
        Solid { mesh, min, max }
    }))
}

// What `op` leaves of two solids, or `None` when that is nothing.
fn combine(a: &Solid, b: &Solid, op: OpType) -> Result<Option<Manifold<Attributes>>, String> {
    // The library asserts its own invariants, so a shape that breaks one is
    // reported like any other bad input.
    let result = catch_unwind(AssertUnwindSafe(|| compute_boolean(&a.mesh, &b.mesh, op)))
        .map_err(|_| "the cut could not be computed; try moving it slightly".to_string())?;
    match result {
        Ok(mesh) if mesh.hs.is_empty() => Ok(None),
        // How the library reports an empty result.
        Err(e) if e == "empty pos matrix" => Ok(None),
        other => other.map(Some),
    }
}

fn volume(mesh: &Manifold<Attributes>) -> f64 {
    let at = |i: usize| mesh.ps[mesh.hs[i].tail];
    // Measured from a corner of the mesh, to keep the terms small.
    let origin = at(0);
    (0..mesh.hs.len() / 3)
        .map(|f| [0, 1, 2].map(|k| at(f * 3 + k) - origin))
        .map(|[a, b, c]| a.dot(b.cross(c)) / 6.0)
        .sum()
}

fn solid((vertices, indices): &Piece, inward: bool) -> Result<Solid, String> {
    let points = weld(vertices);
    let positions: Vec<f64> = points.iter().flatten().map(|&v| f64::from(v)).collect();
    let mut corners: Vec<usize> = indices.iter().map(|&i| usize::from(i)).collect();
    // Some generators wind their faces inward; their normals tell which way
    // each one looks.
    for t in corners.as_chunks_mut::<3>().0 {
        let [a, b, c] = t.map(|i| vertices[i]);
        let shaded = add(add(a.1, b.1), c.1);
        if dot(cross(sub(b.0, a.0), sub(c.0, a.0)), shaded) < 0.0 {
            t.swap(1, 2);
        }
    }
    // An inward face looks the other way, so its texture's v runs back as well.
    let sign = if inward { -1.0 } else { 1.0 };
    let attributes: Vec<Attributes> = corners
        .iter()
        .map(|&i| {
            let (_, [nx, ny, nz], [r, g, b], [u, v]) = vertices[i];
            Attributes([nx * sign, ny * sign, nz * sign, r, g, b, u, v * sign].map(f64::from))
        })
        .collect();
    let mesh = catch_unwind(AssertUnwindSafe(|| {
        Manifold::new_with_values(&positions, &corners, &attributes)
    }))
    .ok()
    .and_then(Result::ok)
    .ok_or("the shape is not a closed solid")?;
    let (min, max) = bounds(points.into_iter());
    Ok(Solid { mesh, min, max })
}

fn bounds(points: impl Iterator<Item = [f32; 3]>) -> ([f32; 3], [f32; 3]) {
    points.fold(
        ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]),
        |(min, max), p| {
            (
                std::array::from_fn(|k| min[k].min(p[k])),
                std::array::from_fn(|k| max[k].max(p[k])),
            )
        },
    )
}

// Every vertex's position, those that all but meet moved onto the first of
// them. Generators and transforms round the two sides of an edge apart.
fn weld(vertices: &[Vert]) -> Vec<[f32; 3]> {
    let (min, max) = bounds(vertices.iter().map(|v| v.0));
    let size = (0..3).map(|k| max[k] - min[k]).fold(0.0, f32::max);
    let reach = (size * WELD).max(f32::MIN_POSITIVE);
    let mut cells: HashMap<[i32; 3], Vec<[f32; 3]>> = HashMap::new();
    vertices
        .iter()
        .map(|&(pos, ..)| {
            // Adding zero turns a negative zero positive.
            let pos = pos.map(|v| v + 0.0);
            let cell: [i32; 3] =
                std::array::from_fn(|k| i32::saturating_from((pos[k] - min[k]) / reach) / 2);
            let near = (0..27)
                .filter_map(|n| {
                    let at = [n % 3 - 1, n / 3 % 3 - 1, n / 9 - 1];
                    cells.get(&std::array::from_fn(|k| cell[k] + at[k]))
                })
                .flatten()
                .find(|p| (0..3).all(|k| (p[k] - pos[k]).abs() <= reach));
            if let Some(&p) = near {
                return p;
            }
            cells.entry(cell).or_default().push(pos);
            pos
        })
        .collect()
}

fn piece(mesh: &Manifold<Attributes>) -> Result<Piece, String> {
    let mut seen = HashMap::new();
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    for face in 0..mesh.hs.len() / 3 {
        let corners = [0, 1, 2].map(|k| {
            let i = face * 3 + k;
            let pos = mesh.ps[mesh.hs[i].tail].to_array().map(narrow_f32);
            let [nx, ny, nz, r, g, b, u, v] = mesh.vals[i].0.map(narrow_f32);
            (pos, normalize([nx, ny, nz]), [r, g, b], [u, v])
        });
        let [a, b, c] = corners.map(|c| c.0);
        #[expect(clippy::float_cmp, reason = "only corners at one position meet")]
        let flat = a == b || b == c || c == a;
        if flat {
            continue;
        }
        for corner in corners {
            let (pos, normal, color, uv) = corner;
            let key = [&pos[..], &normal, &color, &uv].concat();
            let key: Vec<u32> = key.into_iter().map(f32::to_bits).collect();
            let index = *seen.entry(key).or_insert_with(|| {
                vertices.push(corner);
                vertices.len() - 1
            });
            indices.push(u16::saturating_from(index));
        }
    }
    if vertices.len() > usize::from(u16::MAX) + 1 {
        return Err(format!(
            "the cut mesh has {} vertices, exceeding the u16 limit; use fewer segments or cuts",
            vertices.len()
        ));
    }
    Ok((vertices, indices))
}

#[cfg(test)]
mod tests;
