//! Mesh payload baking: derive tangents from the UV gradient, build the
//! optional LOD alternate index lists, and serialize the packed mesh payload.
//! The shared tail every mesh generator's output runs through before it can be
//! played, whether the caller is the cook pipeline or a runtime bake.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::components::VertexData;
use crate::geometry::{Vert, compute_tangents};
use concinnity_core::math::sqrt;
use concinnity_core::math::vec3::{
    MIN_DIRECTION_LEN, add_assign, face_normal, normalize, try_normalize,
};

// Tangent-bearing vertex form the payload serializer packs:
// position, normal, tangent, color, uv.
type VertT = ([f32; 3], [f32; 3], [f32; 3], [f32; 3], [f32; 2]);

/// The unit normal of every vertex, given each one's position and authored
/// normal. A vertex with no usable authored normal takes the normalized sum of
/// the face normals of the triangles that share it, so a vertex the triangles
/// of one flat face own is flat-shaded and one shared across a curve is smooth.
///
/// # Errors
///
/// Returns an error if a triangle indexes past the vertex list.
pub fn vertex_normals(
    vertices: &[([f32; 3], Option<[f32; 3]>)],
    indices: &[u16],
) -> Result<Vec<[f32; 3]>, String> {
    let mut normals = alloc::vec![[0.0f32; 3]; vertices.len()];
    for (t, tri) in indices.as_chunks::<3>().0.iter().enumerate() {
        let corners = tri.map(usize::from);
        if corners.iter().any(|&c| c >= vertices.len()) {
            return Err(format!(
                "triangle {t} indexes past the {} vertices",
                vertices.len()
            ));
        }
        let [a, b, c] = corners.map(|c| vertices[c].0);
        let n = face_normal(a, b, c);
        for corner in corners {
            add_assign(&mut normals[corner], n);
        }
    }
    for (normal, (_, authored)) in normals.iter_mut().zip(vertices) {
        *normal = authored
            .and_then(|n| try_normalize(n, MIN_DIRECTION_LEN))
            .unwrap_or_else(|| normalize(*normal));
    }
    Ok(normals)
}

/// The generator-form vertices of raw `Mesh` geometry, with each normal
/// resolved by [`vertex_normals`].
///
/// # Errors
///
/// Returns an error if a triangle indexes past the vertex list.
pub fn vertices_from_data(data: &[VertexData], indices: &[u16]) -> Result<Vec<Vert>, String> {
    let placed: Vec<_> = data.iter().map(|v| (v.pos, v.normal)).collect();
    let normals = vertex_normals(&placed, indices)?;
    Ok(data
        .iter()
        .zip(normals)
        .map(|(v, n)| (v.pos, n, v.color, v.uv))
        .collect())
}

/// Bake generated geometry into a packed binary mesh payload.
///
/// `lod_levels` is the total count including LOD0 (clamped to `[1, 8]`); the
/// alternates are `levels - 1` decimated index lists via QEM vertex clustering
/// on the LOD0 vertex set, each paired with a switch distance. `lod_distances`
/// either gives explicit thresholds or, when empty, a default doubling
/// sequence derived from the bounding-sphere radius. `lod_levels = 1` (the
/// default) produces no trailer and emits the single-LOD payload.
///
/// # Errors
///
/// Returns an error if `lod_distances` is non-empty and does not hold one
/// distance per LOD alternate.
pub fn finish_mesh_payload(
    vertices: Vec<Vert>,
    indices: &[u16],
    lod_levels: u32,
    lod_distances: &[f32],
) -> Result<Vec<u8>, String> {
    let tangents = compute_tangents(&vertices, indices);
    let verts5: Vec<VertT> = vertices
        .into_iter()
        .zip(tangents)
        .map(|((pos, normal, color, uv), tangent)| (pos, normal, tangent, color, uv))
        .collect();
    let alternates = build_lod_alternates(lod_levels, lod_distances, &verts5, indices)?;
    crate::gfx::mesh_payload::serialize_with_lods(&verts5, indices, &alternates)
}

// Build the per-LOD `(switch_distance, indices)` list for a mesh. Returns an
// empty `Vec` when `lod_levels <= 1` so the payload writer emits a
// single-LOD blob.
fn build_lod_alternates(
    lod_levels: u32,
    lod_distances: &[f32],
    verts: &[VertT],
    indices: &[u16],
) -> Result<Vec<(f32, Vec<u16>)>, String> {
    let lod_levels = lod_levels.clamp(1, 8);
    if lod_levels <= 1 {
        return Ok(Vec::new());
    }
    let alt_count = (lod_levels - 1) as usize;

    // Explicit thresholds, or a default cascade derived from the
    // bounding-sphere radius that doubles per level, which keeps successive
    // LODs visibly apart when seen in the showcase's free-fly camera.
    if !lod_distances.is_empty() && lod_distances.len() != alt_count {
        return Err(format!(
            "lod_distances has {} entries but lod_levels = {} expects {}",
            lod_distances.len(),
            lod_levels,
            alt_count,
        ));
    }
    let positions: Vec<[f32; 3]> = verts.iter().map(|(p, _, _, _, _)| *p).collect();
    let radius = bounding_sphere_radius(&positions);
    let lod0_tri_count = indices.len() / 3;
    let mut out = Vec::with_capacity(alt_count);
    for level in 1..lod_levels {
        let target = crate::gfx::lod::target_tri_count_for_level(lod0_tri_count, level);
        let idx = crate::gfx::lod::decimate_by_qem(&positions, indices, target);
        // Drop LOD if the decimator collapsed everything (degenerate input);
        // remaining levels would also be empty so we stop early.
        if idx.is_empty() {
            break;
        }
        let distance = if lod_distances.is_empty() {
            crate::gfx::lod::default_distance_for_level(radius, level)
        } else {
            lod_distances[(level - 1) as usize]
        };
        out.push((distance, idx));
    }
    Ok(out)
}

/// Bounding-sphere radius around the mesh AABB center. Cheap upper bound on
/// the per-vertex distance to center, used to seed default LOD thresholds.
pub fn bounding_sphere_radius(positions: &[[f32; 3]]) -> f32 {
    if positions.is_empty() {
        return 1.0;
    }
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for p in positions {
        for k in 0..3 {
            mn[k] = mn[k].min(p[k]);
            mx[k] = mx[k].max(p[k]);
        }
    }
    let dx = mx[0] - mn[0];
    let dy = mx[1] - mn[1];
    let dz = mx[2] - mn[2];
    (0.5 * sqrt(dx * dx + dy * dy + dz * dz)).max(0.25)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{build_box, build_sphere};
    use crate::gfx::mesh_payload::deserialize_with_lods;

    #[test]
    fn single_lod_payload_carries_no_alternates() {
        let (verts, indices) = build_box([0.5, 0.5, 0.5]);
        let payload = finish_mesh_payload(verts, &indices, 1, &[]).unwrap();
        let (out, lod0, alternates) = deserialize_with_lods(&payload).unwrap();
        assert_eq!(out.len(), 24);
        assert_eq!(lod0.len(), 36);
        assert!(alternates.is_empty());
    }

    #[test]
    fn lod_levels_emit_decimated_alternates_with_rising_distances() {
        let (verts, indices) = build_sphere(1.0, 16, 24, false).unwrap();
        let payload = finish_mesh_payload(verts, &indices, 3, &[]).unwrap();
        let (_, lod0, alternates) = deserialize_with_lods(&payload).unwrap();
        assert_eq!(alternates.len(), 2);
        assert!(alternates[0].1.len() < lod0.len());
        assert!(alternates[1].1.len() <= alternates[0].1.len());
        assert!(alternates[0].0 > 0.0);
        assert!(alternates[1].0 > alternates[0].0);
    }

    #[test]
    fn lod_distance_count_must_match_lod_levels() {
        let (verts, indices) = build_box([0.5, 0.5, 0.5]);
        let err = finish_mesh_payload(verts, &indices, 3, &[10.0]).unwrap_err();
        assert!(err.contains("lod_distances"), "error was: {err}");
    }

    #[test]
    fn raw_vertices_take_the_normals_of_the_triangles_that_share_them() {
        let vd = |pos: [f32; 3]| VertexData {
            pos,
            color: [1.0; 3],
            uv: [0.0; 2],
            normal: None,
        };
        // Two triangles sharing the edge 0-1, one facing +Z and one +Y, so the
        // shared vertices average and the others stay flat.
        let data = [
            vd([0.0, 0.0, 0.0]),
            vd([1.0, 0.0, 0.0]),
            vd([0.0, 1.0, 0.0]),
            vd([0.0, 0.0, -1.0]),
        ];
        let verts = vertices_from_data(&data, &[0, 1, 2, 0, 1, 3]).unwrap();
        assert_eq!(verts[2].1, [0.0, 0.0, 1.0]);
        assert_eq!(verts[3].1, [0.0, 1.0, 0.0]);
        let shared = verts[0].1;
        assert!((shared[1] - shared[2]).abs() < 1e-6 && shared[1] > 0.7);
        assert_eq!(verts[1].2, [1.0; 3]);
    }

    #[test]
    fn an_authored_normal_replaces_the_derived_one_unless_it_has_no_direction() {
        let verts = [
            ([0.0, 0.0, 0.0], Some([0.0, 3.0, 0.0])),
            ([1.0, 0.0, 0.0], Some([0.0; 3])),
            ([0.0, 1.0, 0.0], Some([f32::NAN, 0.0, 0.0])),
        ];
        let normals = vertex_normals(&verts, &[0, 1, 2]).unwrap();
        assert_eq!(normals, [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]);
    }

    #[test]
    fn a_triangle_past_the_vertex_list_is_an_error() {
        let vd = VertexData {
            pos: [0.0; 3],
            color: [1.0; 3],
            uv: [0.0; 2],
            normal: None,
        };
        let err = vertices_from_data(&[vd.clone(), vd.clone(), vd], &[0, 1, 3]).unwrap_err();
        assert!(err.contains("triangle 0"), "{err}");
    }

    #[test]
    fn bounding_sphere_radius_covers_empty_small_and_boxed_inputs() {
        assert_eq!(bounding_sphere_radius(&[]), 1.0);
        // Degenerate extents clamp to the 0.25 floor.
        assert_eq!(bounding_sphere_radius(&[[0.0; 3]]), 0.25);
        assert_eq!(bounding_sphere_radius(&[[3.0; 3]]), 0.25);
        // A unit cube has a half-diagonal of sqrt(3)/2.
        let cube = [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]];
        assert!((bounding_sphere_radius(&cube) - (3.0f32).sqrt() / 2.0).abs() < 1e-6);
    }
}
