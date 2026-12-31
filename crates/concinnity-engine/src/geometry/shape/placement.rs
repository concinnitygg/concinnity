// Where a shape's copies sit: its own transform, its repeats and its mirror
// images.

use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use concinnity_core::math::vec3::{add, normalize};
use concinnity_core::math::{
    Quat, SaturatingFrom, quat_from_euler_yxz_deg, quat_mul, quat_normalize, quat_rotate, sin,
};

use super::build::check_vertex_count;
use super::{MeshRepeat, MeshShape, MirrorAxis, Piece};

// How near the mirror plane counts as on it, as a share of the piece's size.
const ON_PLANE: f32 = 1e-5;

pub(super) fn place(piece: &mut Piece, shape: &MeshShape) -> Result<(), String> {
    let MeshShape {
        position,
        rotation_deg,
        scale,
        ..
    } = *shape;
    if position
        .iter()
        .chain(&rotation_deg)
        .chain(&scale)
        .any(|v| !v.is_finite())
    {
        return Err("`position`, `rotation_deg` and `scale` must be finite".to_string());
    }
    if scale.contains(&0.0) {
        return Err("`scale` must not be 0 along any axis".to_string());
    }
    #[expect(clippy::float_cmp, reason = "the default scale leaves the shape alone")]
    let scaled = scale != [1.0; 3];
    if scaled {
        for (pos, normal, _, _) in &mut piece.0 {
            for k in 0..3 {
                pos[k] *= scale[k];
                normal[k] /= scale[k];
            }
            *normal = normalize(*normal);
        }
        if scale.iter().filter(|s| **s < 0.0).count() % 2 == 1 {
            reflect(piece);
        }
    }
    if (position, rotation_deg) != ([0.0; 3], [0.0; 3]) {
        move_by(piece, quat_from_euler_yxz_deg(rotation_deg), position);
    }
    Ok(())
}

// A turn about the origin, then a step.
type Move = (Quat, [f32; 3]);

// The moves that take the placed shape to each of its copies, the shape itself
// first. Refuses more than fit the index limit with `vertices` in each.
pub(super) fn copies(repeats: &[MeshRepeat], vertices: usize) -> Result<Vec<Vec<Move>>, String> {
    let mut copies = vec![Vec::new()];
    for repeat in repeats {
        if repeat.count == 0 {
            return Err(
                "`repeat` needs a `count` of at least 1, the original included".to_string(),
            );
        }
        if repeat
            .step
            .iter()
            .chain(&repeat.turn_deg)
            .any(|v| !v.is_finite())
        {
            return Err("`repeat` has a `step` or `turn_deg` that is not finite".to_string());
        }
        let total = vertices.saturating_mul(copies.len());
        check_vertex_count(total.saturating_mul(repeat.count as usize))?;
        let turn = quat_from_euler_yxz_deg(repeat.turn_deg);
        let (mut rotation, mut position) = ([0.0, 0.0, 0.0, 1.0], [0.0; 3]);
        let before = copies.clone();
        for _ in 1..repeat.count {
            rotation = quat_normalize(quat_mul(turn, rotation));
            position = add(quat_rotate(turn, position), repeat.step);
            for moves in &before {
                let mut moves = moves.clone();
                moves.push((rotation, position));
                copies.push(moves);
            }
        }
    }
    Ok(copies)
}

pub(super) fn move_along(piece: &mut Piece, moves: &[Move]) {
    for &(rotation, position) in moves {
        move_by(piece, rotation, position);
    }
}

// The planes a shape is mirrored across, met by the faces of one of its copies.
pub(super) struct MirrorPlanes<'a> {
    shape: &'a MeshShape,
    moves: &'a [Move],
    // The size of the copy.
    size: f32,
}

impl<'a> MirrorPlanes<'a> {
    pub(super) fn new(shape: &'a MeshShape, moves: &'a [Move], copy: &Piece) -> Self {
        Self {
            shape,
            moves,
            size: size(copy),
        }
    }

    // Whether one of the planes holds the flat face with these corners, given in
    // the generator's own space. Mirroring removes such a face.
    pub(super) fn hold(&self, face: &[[f32; 3]]) -> bool {
        let placed: Vec<[f32; 3]> = face.iter().map(|&p| self.place(p)).collect();
        (self.shape.mirror.iter()).any(|&axis| {
            placed
                .iter()
                .all(|&p| is_on_plane(p, across(axis), self.size))
        })
    }

    fn place(&self, point: [f32; 3]) -> [f32; 3] {
        let MeshShape {
            position,
            rotation_deg,
            scale,
            ..
        } = *self.shape;
        let scaled = core::array::from_fn(|k| point[k] * scale[k]);
        let turned = quat_rotate(quat_from_euler_yxz_deg(rotation_deg), scaled);
        (self.moves.iter()).fold(add(turned, position), |p, &(rotation, step)| {
            add(quat_rotate(rotation, p), step)
        })
    }
}

fn across(axis: MirrorAxis) -> usize {
    match axis {
        MirrorAxis::X => 0,
        MirrorAxis::Y => 1,
        MirrorAxis::Z => 2,
    }
}

// How far a piece reaches from the origin along an axis.
fn size(piece: &Piece) -> f32 {
    (piece.0.iter().flat_map(|v| v.0))
        .map(f32::abs)
        .fold(0.0, f32::max)
}

// Whether a point of a piece of this size counts as on the plane where axis `k`
// is 0.
fn is_on_plane(point: [f32; 3], k: usize, size: f32) -> bool {
    point[k].abs() <= size * ON_PLANE
}

// Add the mirror image of every piece, joined to it where the piece has a flat
// side on the mirror plane.
pub(super) fn mirror(
    pieces: Vec<Piece>,
    axis: MirrorAxis,
    smooth_angle: f32,
) -> Result<Vec<Piece>, String> {
    let k = across(axis);
    let mut out = Vec::with_capacity(pieces.len() * 2);
    for mut piece in pieces {
        let joined = open_at_plane(&mut piece, k, smooth_angle);
        let mut image = piece.clone();
        for (pos, normal, _, _) in &mut image.0 {
            pos[k] = 0.0 - pos[k];
            normal[k] = 0.0 - normal[k];
        }
        reflect(&mut image);
        if joined {
            check_vertex_count(piece.0.len() * 2)?;
            let base = u16::saturating_from(piece.0.len());
            piece.0.extend(image.0);
            piece
                .1
                .extend(image.1.into_iter().map(|i| base.saturating_add(i)));
            out.push(piece);
        } else {
            out.extend([piece, image]);
        }
    }
    check_vertex_count(out.iter().map(|(v, _)| v.len()).sum())?;
    Ok(out)
}

// Remove the faces of `piece` that lie on the plane where axis `k` is 0 and
// put the edge they leave exactly on it, shaded to run into its reflection.
// Reports whether there were any.
fn open_at_plane(piece: &mut Piece, k: usize, smooth_angle: f32) -> bool {
    let size = size(piece);
    let on_plane = |v: [f32; 3]| is_on_plane(v, k, size);
    let (vertices, indices) = piece;
    let kept: Vec<u16> = indices
        .as_chunks::<3>()
        .0
        .iter()
        .filter(|t| !t.iter().all(|&i| on_plane(vertices[usize::from(i)].0)))
        .flatten()
        .copied()
        .collect();
    if kept.is_empty() || kept.len() == indices.len() {
        return false;
    }

    // Two normals reflecting each other are the seam's angle apart.
    let tilt = sin((smooth_angle.clamp(0.0, 180.0) / 2.0).to_radians()) + 1e-4;
    let mut moved: Vec<Option<u16>> = vec![None; vertices.len()];
    let mut out = Vec::new();
    *indices = kept
        .into_iter()
        .map(|i| {
            let from = usize::from(i);
            *moved[from].get_or_insert_with(|| {
                let (mut pos, mut normal, color, uv) = vertices[from];
                if on_plane(pos) {
                    pos[k] = 0.0;
                    if normal[k].abs() <= tilt {
                        normal[k] = 0.0;
                        normal = normalize(normal);
                    }
                }
                out.push((pos, normal, color, uv));
                u16::saturating_from(out.len() - 1)
            })
        })
        .collect();
    *vertices = out;
    true
}

fn move_by((vertices, _): &mut Piece, rotation: Quat, position: [f32; 3]) {
    for (pos, normal, _, _) in vertices {
        *pos = add(quat_rotate(rotation, *pos), position);
        *normal = quat_rotate(rotation, *normal);
    }
}

// Finish reflecting a piece whose positions and normals are: its faces wind the
// other way, and its texture's v runs back so bumps still stand out.
fn reflect((vertices, indices): &mut Piece) {
    for (_, _, _, uv) in vertices {
        uv[1] = 0.0 - uv[1];
    }
    for t in indices.as_chunks_mut::<3>().0 {
        t.swap(1, 2);
    }
}
