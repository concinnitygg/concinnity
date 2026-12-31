// Box, cylinder, plane, and sphere generators.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use concinnity_core::math::SaturatingFrom;

use super::Vert;
use concinnity_core::math::{cos, round, sin, sin_cos};

pub(super) const BOX_COLOR: [f32; 3] = [0.75, 0.74, 0.72];
pub(super) const CYLINDER_SIDE_COLOR: [f32; 3] = [0.70, 0.68, 0.66];
pub(super) const CYLINDER_CAP_COLOR: [f32; 3] = [0.60, 0.58, 0.56];

/// Texture repeats around a ring of `radius`: one a meter, made a whole number
/// so the texture meets itself. A ring too thin for one keeps its true length.
pub(super) fn repeats_around(radius: f32) -> f32 {
    let around = core::f32::consts::TAU * radius;
    let whole = round(around);
    if whole < 1.0 { around } else { whole }
}

// A box face: four corner positions, the outward normal, then the face width
// and height (used to scale UV tiling).
type BoxFace = ([f32; 3], [f32; 3], [f32; 3], [f32; 3], [f32; 3], f32, f32);

/// Build an axis-aligned box from half-extents `[x, y, z]`.
///
/// All six faces are included, wound CCW from the outside. Each face carries
/// its outward-facing normal. UV coordinates tile once across each face,
/// scaling with the face dimensions (one repeat per meter).
pub fn build_box(half_extents: [f32; 3]) -> (Vec<Vert>, Vec<u16>) {
    let [hx, hy, hz] = half_extents;

    let mut verts: Vec<Vert> = Vec::new();
    let mut idxs: Vec<u16> = Vec::new();

    let faces: &[BoxFace] = &[
        // +Y (top)
        (
            [-hx, hy, hz],
            [hx, hy, hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [0.0, 1.0, 0.0],
            hx * 2.0,
            hz * 2.0,
        ),
        // -Y (bottom)
        (
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, -hy, hz],
            [-hx, -hy, hz],
            [0.0, -1.0, 0.0],
            hx * 2.0,
            hz * 2.0,
        ),
        // +Z (front)
        (
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
            [0.0, 0.0, 1.0],
            hx * 2.0,
            hy * 2.0,
        ),
        // -Z (back)
        (
            [hx, -hy, -hz],
            [-hx, -hy, -hz],
            [-hx, hy, -hz],
            [hx, hy, -hz],
            [0.0, 0.0, -1.0],
            hx * 2.0,
            hy * 2.0,
        ),
        // +X (right)
        (
            [hx, -hy, hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [hx, hy, hz],
            [1.0, 0.0, 0.0],
            hz * 2.0,
            hy * 2.0,
        ),
        // -X (left)
        (
            [-hx, -hy, -hz],
            [-hx, -hy, hz],
            [-hx, hy, hz],
            [-hx, hy, -hz],
            [-1.0, 0.0, 0.0],
            hz * 2.0,
            hy * 2.0,
        ),
    ];

    for (a, b, c, d, normal, u_max, v_max) in faces {
        let base = u16::saturating_from(verts.len());
        verts.extend_from_slice(&[
            (*a, *normal, BOX_COLOR, [0.0, *v_max]),
            (*b, *normal, BOX_COLOR, [*u_max, *v_max]),
            (*c, *normal, BOX_COLOR, [*u_max, 0.0]),
            (*d, *normal, BOX_COLOR, [0.0, 0.0]),
        ]);
        idxs.extend_from_slice(&[base, base + 1, base + 2, base + 2, base + 3, base]);
    }

    (verts, idxs)
}

/// Build an upright cylinder from radius, height, and segment count.
///
/// Centered on the origin: bottom cap at y = -height/2, top cap at y = +height/2.
/// The texture repeats once a meter: around the sides in whole repeats, and
/// flat across the caps. `segments` is clamped to at least 3; a tessellation
/// past the u16 index limit is refused.
///
/// # Errors
///
/// Returns an error if the tessellation exceeds the u16 index limit.
pub fn build_cylinder(
    radius: f32,
    height: f32,
    segments: u32,
) -> Result<(Vec<Vert>, Vec<u16>), String> {
    let segments = segments.max(3) as usize;
    let vert_count = 4 * (segments + 1);
    if vert_count > 65536 {
        return Err(format!(
            "cylinder segments={segments} produces {vert_count} vertices, exceeding the u16 limit"
        ));
    }

    let half_h = height / 2.0;

    let mut verts: Vec<Vert> = Vec::new();
    let mut idxs: Vec<u16> = Vec::new();

    // sides: two rings (bottom then top)
    let around = repeats_around(radius);
    let side_base = u16::saturating_from(verts.len());
    for ring in 0..=1 {
        let y = if ring == 0 { -half_h } else { half_h };
        // One past the last segment, where the texture ends on the first.
        for i in 0..=segments {
            let t = i as f32 / segments as f32;
            let angle = (i % segments) as f32 / segments as f32 * core::f32::consts::TAU;
            let nx = cos(angle);
            let nz = sin(angle);
            let u = (1.0 - t) * around;
            let v = if ring == 0 { height } else { 0.0 };
            verts.push((
                [nx * radius, y, nz * radius],
                [nx, 0.0, nz],
                CYLINDER_SIDE_COLOR,
                [u, v],
            ));
        }
    }
    for i in 0..segments {
        let b = side_base + u16::saturating_from(i);
        let bn = b + 1;
        let t = b + u16::saturating_from(segments + 1);
        let tn = t + 1;
        idxs.extend_from_slice(&[b, bn, tn, tn, t, b]);
    }

    // top cap; normal = +Y
    let top_base = u16::saturating_from(verts.len());
    verts.push((
        [0.0, half_h, 0.0],
        [0.0, 1.0, 0.0],
        CYLINDER_CAP_COLOR,
        [0.0, 0.0],
    ));
    for i in 0..segments {
        let t = i as f32 / segments as f32;
        let angle = t * core::f32::consts::TAU;
        let x = cos(angle) * radius;
        let z = sin(angle) * radius;
        verts.push(([x, half_h, z], [0.0, 1.0, 0.0], CYLINDER_CAP_COLOR, [x, z]));
    }
    for i in 0..segments {
        let next = (i + 1) % segments;
        idxs.extend_from_slice(&[
            top_base,
            top_base + 1 + u16::saturating_from(next),
            top_base + 1 + u16::saturating_from(i),
        ]);
    }

    // bottom cap; normal = -Y
    let bot_base = u16::saturating_from(verts.len());
    verts.push((
        [0.0, -half_h, 0.0],
        [0.0, -1.0, 0.0],
        CYLINDER_CAP_COLOR,
        [0.0, 0.0],
    ));
    for i in 0..segments {
        let t = i as f32 / segments as f32;
        let angle = t * core::f32::consts::TAU;
        let x = cos(angle) * radius;
        let z = sin(angle) * radius;
        verts.push((
            [x, -half_h, z],
            [0.0, -1.0, 0.0],
            CYLINDER_CAP_COLOR,
            [x, -z],
        ));
    }
    for i in 0..segments {
        let next = (i + 1) % segments;
        idxs.extend_from_slice(&[
            bot_base,
            bot_base + 1 + u16::saturating_from(i),
            bot_base + 1 + u16::saturating_from(next),
        ]);
    }

    Ok((verts, idxs))
}

/// Build a flat horizontal plane from half-width and half-depth.
///
/// Lies in the XZ plane at Y = 0, facing up. UV tiles at one repeat per meter.
pub fn build_plane(half_width: f32, half_depth: f32) -> (Vec<Vert>, Vec<u16>) {
    let normal = [0.0f32, 1.0, 0.0];
    let color = [0.80f32, 0.79, 0.78];
    let w = half_width * 2.0;
    let d = half_depth * 2.0;

    let verts = alloc::vec![
        ([-half_width, 0.0, -half_depth], normal, color, [0.0, 0.0]),
        ([half_width, 0.0, -half_depth], normal, color, [w, 0.0]),
        ([half_width, 0.0, half_depth], normal, color, [w, d]),
        ([-half_width, 0.0, half_depth], normal, color, [0.0, d]),
    ];
    let idxs = alloc::vec![0u16, 1, 2, 2, 3, 0];

    (verts, idxs)
}

/// Build a UV sphere from radius, ring count, and segment count.
///
/// Centered on the origin; poles at Y = +/-radius. The texture repeats once a
/// meter, in whole repeats around the equator and drawn together toward the
/// poles. The normal at every point equals `normalize(pos)`. `rings` is
/// clamped to at least 2 and `segments` to at least 3; a tessellation past the
/// u16 index limit is refused. `wrap_once` stretches one repeat over the whole
/// ball instead, as a globe's map is drawn.
///
/// # Errors
///
/// Returns an error if the tessellation exceeds the u16 index limit.
pub fn build_sphere(
    radius: f32,
    rings: u32,
    segments: u32,
    wrap_once: bool,
) -> Result<(Vec<Vert>, Vec<u16>), String> {
    let rings = rings.max(2) as usize;
    let segments = segments.max(3) as usize;

    let vert_count = (rings + 1) * (segments + 1) + 2 * segments;
    if vert_count > 65536 {
        return Err(format!(
            "sphere rings={rings} segments={segments} produces {vert_count} vertices, exceeding the u16 limit"
        ));
    }

    let color = [0.82f32, 0.80, 0.78];
    let mut verts: Vec<Vert> = Vec::new();
    let mut idxs: Vec<u16> = Vec::new();

    // Texture repeats around the equator, and from pole to pole.
    let (around, down) = if wrap_once {
        (1.0, 1.0)
    } else {
        (repeats_around(radius), core::f32::consts::PI * radius)
    };
    // theta depends only on the segment, so the ring loop would otherwise
    // recompute the same sin/cos pair once per ring.
    let ring_angles: Vec<(f32, f32)> = (0..=segments)
        .map(|seg| {
            let theta = core::f32::consts::TAU * seg as f32 / segments as f32;
            sin_cos(theta)
        })
        .collect();

    for ring in 0..=rings {
        let phi = core::f32::consts::PI * (ring as f32 + 1.0) / (rings as f32 + 1.0);
        let (sin_phi, cos_phi) = sin_cos(phi);
        for (seg, &(sin_theta, cos_theta)) in ring_angles.iter().enumerate() {
            let nx = sin_phi * cos_theta;
            let ny = cos_phi;
            let nz = sin_phi * sin_theta;
            let u = (1.0 - seg as f32 / segments as f32) * around;
            let v = (ring as f32 + 1.0) / (rings as f32 + 1.0) * down;
            verts.push((
                [nx * radius, ny * radius, nz * radius],
                [nx, ny, nz],
                color,
                [u, v],
            ));
        }
    }

    // Each triangle at a pole takes the pole at its own middle, so the texture
    // is not swept around it.
    let mid_u = |seg: usize| (1.0 - (seg as f32 + 0.5) / segments as f32) * around;

    // north pole cap
    for seg in 0..segments {
        idxs.extend_from_slice(&[
            u16::saturating_from(verts.len()),
            u16::saturating_from(seg),
            u16::saturating_from(seg + 1),
        ]);
        verts.push((
            [0.0, radius, 0.0],
            [0.0, 1.0, 0.0],
            color,
            [mid_u(seg), 0.0],
        ));
    }

    // south pole cap
    let last_ring_start = u16::saturating_from((rings - 1) * (segments + 1));
    for seg in 0..segments {
        idxs.extend_from_slice(&[
            u16::saturating_from(verts.len()),
            last_ring_start + u16::saturating_from(seg + 1),
            last_ring_start + u16::saturating_from(seg),
        ]);
        verts.push((
            [0.0, -radius, 0.0],
            [0.0, -1.0, 0.0],
            color,
            [mid_u(seg), down],
        ));
    }

    // quads between adjacent rings
    for ring in 0..rings - 1 {
        let row0 = u16::saturating_from(ring * (segments + 1));
        let row1 = row0 + u16::saturating_from(segments + 1);
        for seg in 0..segments {
            let tl = row0 + u16::saturating_from(seg);
            let tr = row0 + u16::saturating_from(seg + 1);
            let bl = row1 + u16::saturating_from(seg);
            let br = row1 + u16::saturating_from(seg + 1);
            idxs.extend_from_slice(&[tl, bl, tr, tr, bl, br]);
        }
    }

    Ok((verts, idxs))
}

// No winding tests here: the primitives are not uniformly wound and the
// pipeline depends on their current index order. Re-validate the full render
// before changing any.

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_core::math::sqrt;

    // Structural invariants every generated mesh must hold.
    fn assert_well_formed((verts, idxs): &(Vec<Vert>, Vec<u16>)) {
        assert_eq!(idxs.len() % 3, 0, "index count is a multiple of three");
        assert!(
            idxs.iter().all(|&i| (i as usize) < verts.len()),
            "every index is in range"
        );
        for (_, [nx, ny, nz], _, _) in verts {
            let len = sqrt(nx * nx + ny * ny + nz * nz);
            assert!((len - 1.0).abs() < 1e-4, "normal length {len}");
        }
    }

    #[test]
    fn box_has_four_vertices_and_six_indices_per_face() {
        let mesh = build_box([1.0, 2.0, 3.0]);
        assert_eq!(mesh.0.len(), 24);
        assert_eq!(mesh.1.len(), 36);
        assert_well_formed(&mesh);
        for (_, normal, _, _) in &mesh.0 {
            let unit_axes = normal.iter().filter(|c| c.abs() == 1.0).count();
            let zeros = normal.iter().filter(|&&c| c == 0.0).count();
            assert_eq!((unit_axes, zeros), (1, 2), "{normal:?} is axis-aligned");
        }
    }

    #[test]
    fn plane_is_one_quad() {
        let mesh = build_plane(2.0, 3.0);
        assert_eq!(mesh.0.len(), 4);
        assert_eq!(mesh.1, [0, 1, 2, 2, 3, 0]);
        assert_well_formed(&mesh);
    }

    #[test]
    fn cylinder_clamps_segments_to_three() {
        let clamped = build_cylinder(1.0, 2.0, 0).unwrap();
        assert_eq!(clamped, build_cylinder(1.0, 2.0, 3).unwrap());
        assert_well_formed(&clamped);
        assert_well_formed(&build_cylinder(0.5, 4.0, 32).unwrap());
    }

    #[test]
    fn cylinder_refuses_more_vertices_than_u16_indices_reach() {
        assert!(build_cylinder(1.0, 1.0, 16_383).is_ok());
        let err = build_cylinder(1.0, 1.0, 16_384).unwrap_err();
        assert!(err.contains("u16"), "{err}");
    }

    // The texture meets itself around the side: no triangle spans more than its
    // own share of it, and the far edge is a whole number of repeats along.
    #[test]
    fn a_texture_wraps_a_cylinder_and_a_sphere_without_a_smear() {
        for (radius, repeats) in [(0.35, 2.0), (1.0, 6.0), (0.02, 0.125_663_7)] {
            let segments = 16;
            for (verts, idxs) in [
                build_cylinder(radius, 1.0, segments).unwrap(),
                build_sphere(radius, 8, segments, false).unwrap(),
            ] {
                let side = |i: u16| Some(verts[i as usize]).filter(|v| v.1[1].abs() < 0.999);
                let mut widest = 0.0_f32;
                for t in idxs.as_chunks::<3>().0 {
                    if let [Some(a), Some(b), Some(c)] = t.map(side) {
                        let u = [a.3[0], b.3[0], c.3[0]];
                        let span = u.into_iter().fold(f32::MIN, f32::max)
                            - u.into_iter().fold(f32::MAX, f32::min);
                        assert!(span < repeats / segments as f32 + 1e-4, "{span}");
                        widest = u.into_iter().fold(widest, f32::max);
                    }
                }
                assert!((widest - repeats).abs() < 1e-4, "{widest} vs {repeats}");
            }
        }
    }

    #[test]
    fn a_cylinders_caps_lie_flat_at_one_repeat_a_meter() {
        let (verts, _) = build_cylinder(0.8, 1.0, 12).unwrap();
        for (pos, _, _, uv) in verts.iter().filter(|v| v.1[1] != 0.0) {
            // Seen from below, the texture's v runs the other way.
            assert_eq!(*uv, [pos[0], pos[2] * pos[1].signum()]);
        }
    }

    #[test]
    fn a_picture_wraps_a_sphere_once_at_any_size() {
        for radius in [0.1, 3.0] {
            let (verts, _) = build_sphere(radius, 8, 16, true).unwrap();
            for k in 0..2 {
                let at = verts.iter().map(|v| v.3[k]);
                assert_eq!(at.clone().fold(f32::MAX, f32::min), 0.0);
                assert_eq!(at.fold(f32::MIN, f32::max), 1.0);
            }
        }
    }

    #[test]
    fn sphere_past_the_u16_limit_is_refused() {
        // (255 + 1) * (255 + 1) + 2 * 255 = 66046 vertices.
        assert!(build_sphere(1.0, 255, 255, false).is_err());
    }

    #[test]
    fn sphere_within_the_u16_limit_is_well_formed() {
        let mesh = build_sphere(1.0, 16, 24, false).expect("within the limit");
        assert_eq!(mesh.0.len(), 17 * 25 + 2 * 24);
        assert_well_formed(&mesh);
    }
}
