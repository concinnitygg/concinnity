// Runs the generator a shape names, then places, repeats and mirrors what it
// built.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use concinnity_core::math::SaturatingFrom;

use super::{MeshShape, Piece, loft, placement, surface, sweep};
use crate::geometry::extrude::round_corners_of;
use crate::geometry::outline::check_outline;
use crate::geometry::rounded::{build_rounded_box, build_rounded_cylinder, build_rounded_extrude};
use crate::geometry::{build_plane, build_room_geometry, build_sphere, water_grid};

// What u16 indices can address.
pub(super) const MAX_VERTICES: usize = 65536;

const DEFAULT_CORNER_SEGMENTS: u32 = 8;

/// Build `shape` as the separate pieces its copies make, each a closed solid
/// when the generator makes one.
///
/// # Errors
///
/// Returns an error if the generator is missing or unknown, its arguments do
/// not describe a shape, or the pieces together pass the u16 index limit.
pub fn build_shape(shape: &MeshShape) -> Result<Vec<Piece>, String> {
    let mut piece = generate(shape)?;
    check_edge_radius(shape)?;
    placement::place(&mut piece, shape)?;
    let mut pieces = vec![piece];
    for repeat in &shape.repeat {
        pieces = placement::repeat(&pieces, repeat)?;
    }
    for &axis in &shape.mirror {
        pieces = placement::mirror(pieces, axis, shape.smooth_angle)?;
    }
    Ok(pieces)
}

/// Every piece in one vertex and index list.
///
/// # Errors
///
/// Returns an error if the pieces together pass the u16 index limit.
pub fn join_pieces(mut pieces: Vec<Piece>) -> Result<Piece, String> {
    check_vertex_count(pieces.iter().map(|(v, _)| v.len()).sum())?;
    if pieces.len() == 1 {
        return Ok(pieces.remove(0));
    }
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    for (v, i) in pieces {
        let base = u16::saturating_from(vertices.len());
        vertices.extend(v);
        indices.extend(i.into_iter().map(|i| base.saturating_add(i)));
    }
    Ok((vertices, indices))
}

pub(super) fn check_vertex_count(count: usize) -> Result<(), String> {
    if count > MAX_VERTICES {
        return Err(format!(
            "the mesh has {count} vertices, exceeding the u16 limit of {MAX_VERTICES}; use fewer segments, subdivisions or copies"
        ));
    }
    Ok(())
}

fn check_edge_radius(shape: &MeshShape) -> Result<(), String> {
    let (generator, radius) = (shape.generator.as_str(), shape.edge_radius);
    if !radius.is_finite() || radius < 0.0 {
        return Err(format!("`edge_radius` must be non-negative, got {radius}"));
    }
    if radius > 0.0 && !matches!(generator, "box" | "cylinder" | "extrude") {
        return Err(format!(
            "the `{generator}` generator does not take `edge_radius`; `box`, `cylinder` and `extrude` do"
        ));
    }
    Ok(())
}

fn generate(shape: &MeshShape) -> Result<Piece, String> {
    match shape.generator.as_str() {
        "room" => Ok(build_room_geometry(
            shape.half_width.unwrap_or(8.0),
            shape.half_depth.unwrap_or(10.0),
            0.0,
            shape.ceiling_height.unwrap_or(3.5),
        )),
        "box" => Ok(build_rounded_box(
            shape.half_extents.unwrap_or([0.5; 3]),
            shape.edge_radius,
            shape.edge_segments,
        )),
        "cylinder" => build_rounded_cylinder(
            shape.radius.unwrap_or(0.5),
            shape.height.unwrap_or(1.0),
            shape.segments.unwrap_or(16),
            shape.edge_radius,
            shape.edge_segments,
        ),
        "plane" => Ok(build_plane(
            shape.half_width.unwrap_or(1.0),
            shape.half_depth.unwrap_or(1.0),
        )),
        "sphere" => build_sphere(
            shape.radius.unwrap_or(1.0),
            shape.rings.unwrap_or(12),
            shape.segments.unwrap_or(16),
            shape.wrap_once,
        ),
        "water_grid" => water_grid::build_water_grid(
            shape.half_width.unwrap_or(10.0),
            shape.half_depth.unwrap_or(10.0),
            shape.subdivisions.unwrap_or(64),
        ),
        "extrude" => build_rounded_extrude(
            profile(shape)?,
            shape.height.unwrap_or(1.0),
            shape.corner_radius.unwrap_or(0.0),
            shape.corner_segments.unwrap_or(DEFAULT_CORNER_SEGMENTS),
            shape.edge_radius,
            shape.edge_segments,
        ),
        "lathe" => surface::lathe(
            &lathe_outline(shape)?,
            shape.segments.unwrap_or(32),
            shape.smooth_angle,
        ),
        "loft" => loft::build(shape),
        "sweep" => {
            let outline = round_corners_of(
                checked_profile(shape)?,
                shape.corner_radius.unwrap_or(0.0),
                shape.corner_segments.unwrap_or(DEFAULT_CORNER_SEGMENTS),
                |_| false,
            )?;
            let steps = steps(shape);
            sweep::build(&outline, &shape.path, steps, shape.smooth_angle)
        }
        "" => Err("the shape needs a `generator`".to_string()),
        other => Err(format!("unknown mesh generator '{other}'")),
    }
}

fn profile(shape: &MeshShape) -> Result<&[[f32; 2]], String> {
    shape.profile.as_deref().ok_or_else(|| {
        format!(
            "the `{}` generator needs a `profile` of 2D points",
            shape.generator
        )
    })
}

fn checked_profile(shape: &MeshShape) -> Result<&[[f32; 2]], String> {
    let profile = profile(shape)?;
    check_outline(profile, "profile")?;
    Ok(profile)
}

// The `[radius, y]` outline to turn, its corners rounded but for those on the
// axis.
fn lathe_outline(shape: &MeshShape) -> Result<Vec<[f32; 2]>, String> {
    let profile = checked_profile(shape)?;
    if let Some(i) = profile.iter().position(|p| p[0] < 0.0) {
        return Err(format!(
            "lathe `profile[{i}]` has a negative radius; keep the outline on one side of the axis"
        ));
    }
    match shape.corner_radius {
        Some(radius) if radius != 0.0 => round_corners_of(
            profile,
            radius,
            shape.corner_segments.unwrap_or(DEFAULT_CORNER_SEGMENTS),
            |p| p[0] <= 0.0,
        ),
        _ => Ok(profile.to_vec()),
    }
}

// The steps between one section or path point and the next. More than the
// vertex limit could never fit, so a larger count is cut to it.
pub(super) fn steps(shape: &MeshShape) -> usize {
    (shape.subdivisions.unwrap_or(1) as usize).clamp(1, MAX_VERTICES)
}
