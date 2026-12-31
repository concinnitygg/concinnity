// Extrude a 2D profile in the XZ plane along Y into a closed mesh with flat
// caps and a flat quad per edge, with optional uniform corner rounding.
// Concave corners and ones too short for the radius stay sharp.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use concinnity_core::math::SaturatingFrom;

use super::Vert;
use super::outline::{check_outline, ear_clip, signed_area};
use concinnity_core::math::{acos, atan2, cos, sin, sqrt, tan};

pub(super) const TOP_COLOR: [f32; 3] = [0.78, 0.76, 0.74];
pub(super) const BOTTOM_COLOR: [f32; 3] = [0.66, 0.64, 0.62];
pub(super) const SIDE_COLOR: [f32; 3] = [0.72, 0.70, 0.68];

/// Extrude `profile` (an `[x, z]` polygon of at least 3 points, either
/// winding) by `height` along Y, optionally rounding convex corners with
/// `corner_radius` sampled at `corner_segments` arc points per corner.
///
/// # Errors
///
/// Returns an error if `profile` has fewer than 3 points, crosses itself or
/// encloses no area, `height` is not positive, `corner_radius` is negative, or the
/// mesh exceeds the u16 index limit.
pub fn build_extrude(
    profile: &[[f32; 2]],
    height: f32,
    corner_radius: f32,
    corner_segments: u32,
) -> Result<(Vec<Vert>, Vec<u16>), String> {
    let outline = extrude_outline(profile, height, corner_radius, corner_segments, |_, _| {
        false
    })?;
    extrude_sharp(&outline, height)
}

// Extrude an outline from [`extrude_outline`], its rims sharp.
//
// Ear clipping assumes that counter-clockwise outline; the top-cap triangle
// indices are emitted in reversed winding so the geometric normal still
// resolves to +Y.
pub(super) fn extrude_sharp(
    profile: &[[f32; 2]],
    height: f32,
) -> Result<(Vec<Vert>, Vec<u16>), String> {
    let n = profile.len();
    let total_verts = n * 6; // top n + bottom n + 4 per side wall * n walls
    if total_verts > 65536 {
        return Err(format!(
            "extrude profile of {n} points produces {total_verts} vertices, exceeding the u16 limit"
        ));
    }

    let half_h = height / 2.0;

    let mut verts: Vec<Vert> = Vec::new();
    let mut idxs: Vec<u16> = Vec::new();

    // Top cap (y = +half_h, normal +Y). Planar UV uses XZ directly.
    let top_base = u16::saturating_from(verts.len());
    for &[x, z] in profile {
        verts.push(([x, half_h, z], [0.0, 1.0, 0.0], TOP_COLOR, [x, z]));
    }
    let top_tris = ear_clip(profile)?;
    for &[a, b, c] in &top_tris {
        // Reversed winding so the face normal matches the per-vertex +Y.
        idxs.extend_from_slice(&[
            top_base + u16::saturating_from(c),
            top_base + u16::saturating_from(b),
            top_base + u16::saturating_from(a),
        ]);
    }

    // Bottom cap (y = -half_h, normal -Y). Original winding gives -Y face normal.
    let bot_base = u16::saturating_from(verts.len());
    for &[x, z] in profile {
        verts.push(([x, -half_h, z], [0.0, -1.0, 0.0], BOTTOM_COLOR, [x, -z]));
    }
    for &[a, b, c] in &top_tris {
        idxs.extend_from_slice(&[
            bot_base + u16::saturating_from(a),
            bot_base + u16::saturating_from(b),
            bot_base + u16::saturating_from(c),
        ]);
    }

    // Side walls. One flat-shaded quad per profile edge with its own normal.
    for i in 0..n {
        let p0 = profile[i];
        let p1 = profile[(i + 1) % n];
        let dx = p1[0] - p0[0];
        let dz = p1[1] - p0[1];
        let len = sqrt(dx * dx + dz * dz).max(1e-6);
        // Outward normal for CCW-math polygon: rotate edge direction -90° in XZ.
        let normal = [dz / len, 0.0, -dx / len];

        let base = u16::saturating_from(verts.len());
        verts.push(([p0[0], -half_h, p0[1]], normal, SIDE_COLOR, [0.0, 0.0]));
        verts.push(([p0[0], half_h, p0[1]], normal, SIDE_COLOR, [0.0, height]));
        verts.push(([p1[0], half_h, p1[1]], normal, SIDE_COLOR, [len, height]));
        verts.push(([p1[0], -half_h, p1[1]], normal, SIDE_COLOR, [len, 0.0]));
        idxs.extend_from_slice(&[base, base + 1, base + 2, base + 2, base + 3, base]);
    }

    Ok((verts, idxs))
}

// The counter-clockwise outline to extrude: a checked `profile`, its corners
// rounded but for those at the ends of a `fixed` edge.
pub(super) fn extrude_outline(
    profile: &[[f32; 2]],
    height: f32,
    corner_radius: f32,
    corner_segments: u32,
    fixed: impl Fn([f32; 2], [f32; 2]) -> bool,
) -> Result<Vec<[f32; 2]>, String> {
    check_outline(profile, "profile")?;
    if !height.is_finite() || height <= 0.0 {
        return Err(format!(
            "extrude height must be a positive number, got {height}"
        ));
    }
    round_corners_of(profile, corner_radius, corner_segments, |_| false, fixed)
}

// `profile` counter-clockwise (positive shoelace area), its convex corners
// rounded by `radius` in `segments` steps, but for those at a point `sharp`
// picks or at either end of an edge `fixed` does.
pub(super) fn round_corners_of(
    profile: &[[f32; 2]],
    radius: f32,
    segments: u32,
    sharp: impl Fn([f32; 2]) -> bool,
    fixed: impl Fn([f32; 2], [f32; 2]) -> bool,
) -> Result<Vec<[f32; 2]>, String> {
    if !radius.is_finite() || radius < 0.0 {
        return Err(format!("corner_radius must be non-negative, got {radius}"));
    }
    // More points than the index limit could never fit.
    let points = profile.len().saturating_mul(segments as usize);
    if radius > 0.0 && points > 65536 {
        return Err(format!(
            "corner_segments={segments} on {} corners exceeds the u16 limit",
            profile.len()
        ));
    }
    let mut profile = profile.to_vec();
    if signed_area(&profile) < 0.0 {
        profile.reverse();
    }
    if radius > 0.0 {
        profile = round_corners(&profile, radius, segments.max(1) as usize, sharp, fixed);
    }
    Ok(profile)
}

// Round each convex corner of a CCW-math polygon with the given radius.
//
// Concave (reflex) corners and corners where the tangent distance would
// exceed half the adjacent edge length are passed through unchanged. An edge
// that ends on a `fixed` one has no round there, so all its length is free.
fn round_corners(
    profile: &[[f32; 2]],
    radius: f32,
    segments: usize,
    sharp: impl Fn([f32; 2]) -> bool,
    fixed: impl Fn([f32; 2], [f32; 2]) -> bool,
) -> Vec<[f32; 2]> {
    let n = profile.len();
    let fixed: Vec<bool> = (0..n)
        .map(|i| {
            let (a, b) = (profile[i], profile[(i + 1) % n]);
            let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
            // A repeated point makes no face.
            sqrt(dx * dx + dz * dz) >= 1e-6 && fixed(a, b)
        })
        .collect();
    let free = |len: f32, past: usize| if fixed[past % n] { len } else { len * 0.5 };
    let mut out: Vec<[f32; 2]> = Vec::with_capacity(n * (segments + 1));
    for i in 0..n {
        let prev = profile[(i + n - 1) % n];
        let curr = profile[i];
        let next = profile[(i + 1) % n];
        let in_dx = curr[0] - prev[0];
        let in_dz = curr[1] - prev[1];
        let out_dx = next[0] - curr[0];
        let out_dz = next[1] - curr[1];
        let in_len = sqrt(in_dx * in_dx + in_dz * in_dz);
        let out_len = sqrt(out_dx * out_dx + out_dz * out_dz);
        let keep = sharp(curr) || fixed[(i + n - 1) % n] || fixed[i];
        if in_len < 1e-6 || out_len < 1e-6 || keep {
            out.push(curr);
            continue;
        }
        let in_ux = in_dx / in_len;
        let in_uz = in_dz / in_len;
        let out_ux = out_dx / out_len;
        let out_uz = out_dz / out_len;
        let cross = in_ux * out_uz - in_uz * out_ux;
        let dot = in_ux * out_ux + in_uz * out_uz;
        if cross < 1e-6 {
            // Straight or right turn (concave): no rounding for this corner.
            out.push(curr);
            continue;
        }
        let phi = acos(dot.clamp(-1.0, 1.0));
        let half_phi = phi / 2.0;
        let tan_half = tan(half_phi);
        if tan_half < 1e-6 {
            out.push(curr);
            continue;
        }
        let t = radius * tan_half;
        let max_t = free(in_len, i + n - 2).min(free(out_len, i + 1));
        if t > max_t {
            out.push(curr);
            continue;
        }
        let tin = [curr[0] - t * in_ux, curr[1] - t * in_uz];
        let tout = [curr[0] + t * out_ux, curr[1] + t * out_uz];
        // Arc center sits perpendicular-left of the incoming edge at radius r.
        let cx = tin[0] + radius * (-in_uz);
        let cz = tin[1] + radius * in_ux;
        let start = atan2(tin[1] - cz, tin[0] - cx);
        let mut delta = atan2(tout[1] - cz, tout[0] - cx) - start;
        while delta > core::f32::consts::PI {
            delta -= core::f32::consts::TAU;
        }
        while delta < -core::f32::consts::PI {
            delta += core::f32::consts::TAU;
        }
        for s in 0..=segments {
            let theta = start + delta * (s as f32 / segments as f32);
            out.push([cx + radius * cos(theta), cz + radius * sin(theta)]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extrude_square_produces_caps_and_walls() {
        let profile = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
        let (verts, idxs) = build_extrude(&profile, 2.0, 0.0, 8).unwrap();
        // Square: top + bottom (4 each) + 4 side walls (4 verts each) = 24 verts.
        assert_eq!(verts.len(), 24);
        assert_eq!(idxs.len() % 3, 0);
    }

    #[test]
    fn extrude_rejects_too_few_points_and_bad_scalars() {
        let tri = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        assert!(build_extrude(&tri[..2], 1.0, 0.0, 8).is_err());
        assert!(build_extrude(&tri, 0.0, 0.0, 8).is_err());
        assert!(build_extrude(&tri, f32::NAN, 0.0, 8).is_err());
        assert!(build_extrude(&tri, 1.0, -0.5, 8).is_err());
    }

    #[test]
    fn corner_rounding_adds_arc_points_on_convex_corners() {
        let square = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
        let sharp = build_extrude(&square, 1.0, 0.0, 4).unwrap().0.len();
        let rounded = build_extrude(&square, 1.0, 0.2, 4).unwrap().0.len();
        assert!(rounded > sharp, "rounded {rounded} <= sharp {sharp}");
    }

    // Either winding is accepted: a clockwise profile is normalized to the
    // orientation ear clipping assumes, so it extrudes to the same mesh as the
    // counter-clockwise one.
    #[test]
    fn a_clockwise_profile_extrudes_the_same_as_its_reverse() {
        let ccw = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
        let mut cw = ccw;
        cw.reverse();
        let (a, ai) = build_extrude(&ccw, 2.0, 0.0, 8).expect("ccw extrudes");
        let (b, bi) = build_extrude(&cw, 2.0, 0.0, 8).expect("cw extrudes");
        assert_eq!(a.len(), b.len());
        assert_eq!(ai.len(), bi.len());
    }

    // Indices are u16, so a profile whose extrusion would need more than
    // 65536 vertices is refused rather than silently wrapping.
    #[test]
    fn a_profile_too_large_for_u16_indices_is_refused() {
        let profile: Vec<[f32; 2]> = (0..11_000)
            .map(|i| {
                let a = i as f32 * core::f32::consts::TAU / 11_000.0;
                [cos(a), sin(a)]
            })
            .collect();
        let err = build_extrude(&profile, 1.0, 0.0, 4).expect_err("too many vertices");
        assert!(err.contains("u16 limit"), "{err}");
    }

    // Concave corners and corners where the radius does not fit are passed
    // through unrounded rather than failing the build or cutting the shape.
    #[test]
    fn rounding_skips_the_corners_it_cannot_round() {
        // An L: the reflex corner cannot be rounded, the convex ones can.
        let l_shape = [
            [0.0, 0.0],
            [2.0, 0.0],
            [2.0, 1.0],
            [1.0, 1.0],
            [1.0, 2.0],
            [0.0, 2.0],
        ];
        let sharp = build_extrude(&l_shape, 1.0, 0.0, 4).expect("sharp").0.len();
        let rounded = build_extrude(&l_shape, 1.0, 0.1, 4)
            .expect("rounded")
            .0
            .len();
        assert!(rounded > sharp, "the convex corners still round");

        // A radius far larger than any edge: every corner is left alone, so
        // the mesh matches the unrounded one.
        let huge = build_extrude(&l_shape, 1.0, 50.0, 4)
            .expect("an unroundable radius is not an error")
            .0
            .len();
        assert_eq!(huge, sharp, "no corner had room for the arc");
    }

    // A repeated point is a zero-length edge with no direction to round
    // against, so that corner is passed through.
    #[test]
    fn a_repeated_point_is_passed_through_rather_than_rounded() {
        let profile = [[0.0, 0.0], [2.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]];
        let (verts, idxs) =
            build_extrude(&profile, 1.0, 0.2, 4).expect("a degenerate edge is not an error");
        assert!(!verts.is_empty());
        assert_eq!(idxs.len() % 3, 0);
    }
}
