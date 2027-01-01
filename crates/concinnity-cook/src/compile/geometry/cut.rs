// Removes one solid from another. The surfaces keep the normals, colors and
// texture coordinates they had, those of the cut shape turned inward. The rims
// of a cut with an `edge_radius` are then rounded where they lie in a flat face.

mod fit;
mod rim;
mod ring;
mod round;
mod surface;

use std::collections::HashMap;
use std::ops::{Add, Mul};
use std::panic::{AssertUnwindSafe, catch_unwind};

use boolmesh::Vec3;
use boolmesh::prelude::{Manifold, OpType, compute_boolean};
use concinnity_core::math::vec3::{add, cross, dot, normalize, sub};
use concinnity_core::math::{SaturatingFrom, narrow_f32};
use concinnity_engine::components::MeshShape;
use concinnity_engine::geometry::{Piece, Vert, build_shape, check_edge_radius, edge_steps};

use rim::Why;
use round::{Counts, Tally, round};
use surface::Round;

// Corners nearer than this share of a piece's size are one point.
const WELD: f32 = 1e-5;
// The least share of a cut that has to lie inside the mesh. Less is rounding
// where the two only touch.
const MIN_SHARED: f64 = 1e-9;
// The most vertices a piece can index.
const MAX_VERTICES: usize = u16::MAX as usize + 1;

// What a corner carries: normal, color and uv. Where rims are to be rounded, also
// the mark of the solid it came from, the face's own normal, and the way each of
// u and v grows across it, which the thin faces a cut can leave no longer tell.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Attributes {
    seen: [f64; 8],
    mark: f64,
    // The face's normal and the growth of u and v.
    plane: [Vec3; 3],
}

impl Attributes {
    fn marked(mark: f64) -> Self {
        Self {
            mark,
            ..Self::default()
        }
    }

    fn mark(&self) -> i32 {
        i32::saturating_from(self.mark.round())
    }

    fn face(&self) -> Vec3 {
        self.plane[0].normalize_or_zero()
    }

    fn normal(&self) -> Vec3 {
        let [x, y, z, ..] = self.seen;
        Vec3::new(x, y, z).normalize_or_zero()
    }

    // The same surface `by` further along, with another normal and mark.
    fn moved(mut self, by: Vec3, normal: Vec3, mark: f64) -> Self {
        self.seen[6] += self.plane[1].dot(by);
        self.seen[7] += self.plane[2].dot(by);
        self.seen[..3].copy_from_slice(&normal.to_array());
        Self { mark, ..self }
    }
}

impl Add for Attributes {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self {
            seen: std::array::from_fn(|i| self.seen[i] + other.seen[i]),
            mark: self.mark + other.mark,
            plane: std::array::from_fn(|i| self.plane[i] + other.plane[i]),
        }
    }
}

impl Mul<f64> for Attributes {
    type Output = Self;
    fn mul(self, by: f64) -> Self {
        Self {
            seen: self.seen.map(|v| v * by),
            mark: self.mark * by,
            plane: self.plane.map(|v| v * by),
        }
    }
}

type Mesh = Manifold<Attributes>;

struct Solid {
    mesh: Mesh,
    min: [f32; 3],
    max: [f32; 3],
}

impl Solid {
    fn overlaps(&self, other: &Self) -> bool {
        (0..3).all(|k| self.min[k] < other.max[k] && other.min[k] < self.max[k])
    }
}

// `pieces` less every shape in `cuts`, in order, and warnings about the rims that
// could not be rounded. A piece a cut swallows whole is dropped.
pub(super) fn subtract(
    pieces: &[Piece],
    cuts: &[MeshShape],
) -> Result<(Vec<Piece>, Vec<String>), String> {
    for (i, cut) in cuts.iter().enumerate() {
        check_edge_radius(cut.edge_radius).map_err(|e| named(i, cut, &e))?;
    }
    if cuts.iter().all(|cut| cut.edge_radius <= 0.0) {
        let (solids, _) = make(pieces, cuts, false)?;
        return Ok((unmarked(&solids)?, Vec::new()));
    }
    let (sharp, rounds) = make(pieces, cuts, true)?;
    let mut tally = Tally::new();
    let rounded: Vec<Mesh> = sharp
        .iter()
        .map(|solid| round(&solid.mesh, &rounds, &mut tally))
        .collect();
    for (i, _) in cuts.iter().enumerate().filter(|c| c.1.edge_radius > 0.0) {
        tally.entry(i).or_default();
    }
    let warnings = tally
        .iter()
        .filter_map(|(&i, counts)| {
            let asked = f64::from(cuts[i].edge_radius);
            Some(named(i, &cuts[i], &flaws(counts, asked)?))
        })
        .collect();
    if tally.values().all(|counts| counts.rounded() == 0) {
        // Nothing to carry the marks for.
        let (solids, _) = make(pieces, cuts, false)?;
        return Ok((unmarked(&solids)?, warnings));
    }
    let rounded: Vec<Piece> = rounded.iter().map(piece).collect();
    let count: usize = rounded.iter().map(|(vertices, _)| vertices.len()).sum();
    if count > MAX_VERTICES {
        // Where the mesh is too large without the rounds, that is reported.
        unmarked(&sharp)?;
        return Err(format!(
            "rounding the rims of its cuts makes {count} vertices, exceeding the u16 limit; use fewer `edge_segments`, segments or cuts"
        ));
    }
    Ok((rounded, warnings))
}

// What to tell the author about the rims of one cut that lack the round they
// were to have, if any do.
fn flaws(counts: &Counts, asked: f64) -> Option<String> {
    let rims = counts.rims;
    let of = |count: usize| match (count, rims) {
        (1, 1) => "its rim".to_string(),
        _ => format!("{count} of its {rims} rims"),
    };
    let sharp = counts.sharp.iter().map(|(why, &count)| {
        let why = match why {
            Why::Curved => "the surface or the side of the cut is curved there",
            Why::Crosses => "the cut crosses an edge of the mesh there",
            Why::Meets => "another cut, or a copy of this one, meets it there",
            Why::Slanted => "the cut meets the surface at too flat an angle",
            Why::Pointed => "the cut has too pointed a corner",
            Why::Crowded => "there is no room for a round",
            Why::Failed => "the round could not be made; try another `edge_radius`",
        };
        let stay = if count == 1 { "stays" } else { "stay" };
        format!("{} {stay} sharp, as {why}", of(count))
    });
    let smaller = (counts.smaller > 0).then(|| {
        format!(
            "the round on {} is only {} instead of {}, as there is no room for more, or a cut that shares the rim asks for less",
            of(counts.smaller),
            short(counts.least),
            short(asked),
        )
    });
    let crossed = counts.crossed.then(|| {
        "the edges where it meets another cut, or a copy of itself, stay sharp, which is fine to leave; for a stepped hole with a round step, use one `lathe` with that round in its `profile`".to_string()
    });
    let none = (rims == 0 && !counts.crossed).then(|| {
        "it leaves no rim of its own to round, as it is inside the mesh or another cut covers it"
            .to_string()
    });
    let found: Vec<String> = sharp.chain(smaller).chain(crossed).chain(none).collect();
    (!found.is_empty()).then(|| found.join("; "))
}

// A length to three digits.
fn short(length: f64) -> f64 {
    format!("{length:.2e}").parse().unwrap_or(length)
}

fn named(i: usize, cut: &MeshShape, what: &str) -> String {
    format!("`cuts[{i}]` (`{}`): {what}", cut.generator)
}

// The solids the cuts leave, sharp, and the round each cutter's rims are to
// have. With `marks`, every corner tells which cutter it came from.
fn make(
    pieces: &[Piece],
    cuts: &[MeshShape],
    marks: bool,
) -> Result<(Vec<Solid>, Vec<Round>), String> {
    let mut solids = pieces
        .iter()
        .map(|p| solid(p, false, marks.then_some(0)).map_err(|e| format!("it can't be cut: {e}")))
        .collect::<Result<Vec<_>, _>>()?;
    let mut rounds = Vec::new();
    for (i, cut) in cuts.iter().enumerate() {
        let failed = |e: String| named(i, cut, &e);
        let sharp = MeshShape {
            edge_radius: 0.0,
            ..cut.clone()
        };
        let mut reached = false;
        for cutter in &build_shape(&sharp).map_err(failed)? {
            rounds.push(Round {
                cut: i,
                radius: f64::from(cut.edge_radius),
                steps: edge_steps(cut.edge_segments),
            });
            let cutter = solid(cutter, true, marks.then_some(rounds.len())).map_err(failed)?;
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
    Ok((solids, rounds))
}

// Whether the solids share any space. Ones that only touch do not.
fn meet(solid: &Solid, cutter: &Solid) -> Result<bool, String> {
    let shared = combine(&solid.mesh, &cutter.mesh, OpType::Intersect)?;
    Ok(shared.is_some_and(|s| volume(&s) > volume(&cutter.mesh) * MIN_SHARED))
}

// `from` less `cutter`, or `None` when nothing is left.
fn remove(from: &Solid, cutter: &Solid) -> Result<Option<Solid>, String> {
    Ok(
        combine(&from.mesh, &cutter.mesh, OpType::Subtract)?.map(|mesh| {
            let (min, max) = bounds(mesh.ps.iter().map(|p| p.to_array().map(narrow_f32)));
            Solid { mesh, min, max }
        }),
    )
}

// What `op` leaves of two solids, or `None` when that is nothing.
fn combine(a: &Mesh, b: &Mesh, op: OpType) -> Result<Option<Mesh>, String> {
    // The library asserts its own invariants, so a shape that breaks one is
    // reported like any other bad input.
    let result = catch_unwind(AssertUnwindSafe(|| compute_boolean(a, b, op)))
        .map_err(|_| "the cut could not be computed; try moving it slightly".to_string())?;
    match result {
        Ok(mesh) if mesh.hs.is_empty() => Ok(None),
        // How the library reports an empty result.
        Err(e) if e == "empty pos matrix" => Ok(None),
        other => other.map(Some),
    }
}

fn volume(mesh: &Mesh) -> f64 {
    let at = |i: usize| mesh.ps[mesh.hs[i].tail];
    // Measured from a corner of the mesh, to keep the terms small.
    let origin = at(0);
    (0..mesh.hs.len() / 3)
        .map(|f| [0, 1, 2].map(|k| at(f * 3 + k) - origin))
        .map(|[a, b, c]| a.dot(b.cross(c)) / 6.0)
        .sum()
}

fn solid(piece: &Piece, inward: bool, mark: Option<usize>) -> Result<Solid, String> {
    let (vertices, indices) = piece;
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
    let mut attributes: Vec<Attributes> = corners
        .iter()
        .map(|&i| {
            let (_, [nx, ny, nz], [r, g, b], [u, v]) = vertices[i];
            Attributes {
                seen: [nx * sign, ny * sign, nz * sign, r, g, b, u, v * sign].map(f64::from),
                ..Attributes::default()
            }
        })
        .collect();
    if let Some(mark) = mark {
        let faces = corners.as_chunks::<3>().0.iter();
        for (face, values) in faces.zip(attributes.as_chunks_mut::<3>().0) {
            let at = face.map(|i| Vec3::from_array(points[i].map(f64::from)));
            describe(at, f64::from(sign), mark, values);
        }
    }
    let mesh =
        closed_mesh(&positions, &corners, &attributes).ok_or("the shape is not a closed solid")?;
    let (min, max) = bounds(points.into_iter());
    Ok(Solid { mesh, min, max })
}

// Fills in what the corners of the face `at` carry for rounding.
fn describe(at: [Vec3; 3], sign: f64, mark: usize, values: &mut [Attributes; 3]) {
    let sides = [at[1] - at[0], at[2] - at[0]];
    let normal = sides[0].cross(sides[1]);
    let square = normal.length_squared().max(f64::MIN_POSITIVE);
    let grows = |k: usize| {
        let by = [1, 2].map(|i| values[i].seen[k] - values[0].seen[k]);
        (sides[1].cross(normal) * by[0] + normal.cross(sides[0]) * by[1]) / square
    };
    let plane = [normal * sign / square.sqrt(), grows(6), grows(7)];
    for value in values {
        value.mark = mark as f64;
        value.plane = plane;
    }
}

// The solid these faces enclose, or `None` when they leave it open.
fn closed_mesh(positions: &[f64], corners: &[usize], attributes: &[Attributes]) -> Option<Mesh> {
    catch_unwind(AssertUnwindSafe(|| {
        Manifold::new_with_values(positions, corners, attributes)
    }))
    .ok()?
    .ok()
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

// The solids as they are, refusing one with too many vertices.
fn unmarked(solids: &[Solid]) -> Result<Vec<Piece>, String> {
    let pieces: Vec<Piece> = solids.iter().map(|s| piece(&s.mesh)).collect();
    if let Some(count) = pieces.iter().map(|p| p.0.len()).find(|&n| n > MAX_VERTICES) {
        return Err(format!(
            "the cut mesh has {count} vertices, exceeding the u16 limit; use fewer segments or cuts"
        ));
    }
    Ok(pieces)
}

// Past `MAX_VERTICES` vertices, the indices no longer reach them all.
fn piece(mesh: &Mesh) -> Piece {
    let mut seen = HashMap::new();
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    for face in 0..mesh.hs.len() / 3 {
        let corners = [0, 1, 2].map(|k| {
            let i = face * 3 + k;
            let pos = mesh.ps[mesh.hs[i].tail].to_array().map(narrow_f32);
            let [nx, ny, nz, r, g, b, u, v] = mesh.vals[i].seen.map(narrow_f32);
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
    (vertices, indices)
}

#[cfg(test)]
mod tests;
