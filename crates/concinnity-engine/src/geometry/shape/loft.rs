// Skin a row of outlines standing along Z.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use super::build::steps;
use super::surface::{Ring, Surface, check_rings, lengths_around};
use super::{LoftSection, MeshShape, Piece};
use crate::geometry::outline::check_outline;

pub(super) fn build(shape: &MeshShape) -> Result<Piece, String> {
    let sections = &shape.sections;
    if sections.len() < 2 {
        return Err(format!(
            "the `loft` generator needs at least 2 `sections`, got {}",
            sections.len()
        ));
    }
    let outlines: Vec<Vec<[f32; 2]>> = sections
        .iter()
        .enumerate()
        .map(|(i, s)| section_outline(s, i, shape.profile.as_deref()))
        .collect::<Result<_, _>>()?;
    let points = outlines[0].len();
    if let Some((i, o)) = outlines.iter().enumerate().find(|(_, o)| o.len() != points) {
        return Err(format!(
            "`sections[{i}]` has {} points but the first has {points}; every section needs the same number",
            o.len()
        ));
    }
    if let Some(i) = (1..sections.len()).find(|&i| sections[i].z <= sections[i - 1].z) {
        return Err(format!(
            "`sections[{i}].z` must be greater than the section before it"
        ));
    }

    let steps = steps(shape);
    let spans = sections.len() - 1;
    check_rings(spans.saturating_mul(steps).saturating_add(1), points)?;
    let z: Vec<f32> = sections.iter().map(|s| s.z).collect();
    let tangents = (steps > 1).then(|| tangents(&z, &outlines));
    let mut rings: Vec<Ring> = Vec::with_capacity(spans * steps + 1);
    for span in 0..spans {
        for step in 0..steps {
            let t = step as f32 / steps as f32;
            let at = z[span] + (z[span + 1] - z[span]) * t;
            rings.push(
                (0..points)
                    .map(|p| {
                        let [x, y] = match (&tangents, step) {
                            (Some(m), 1..) => curve(&z, &outlines, m, span, p, t),
                            _ => outlines[span][p],
                        };
                        [x, y, at]
                    })
                    .collect(),
            );
        }
    }
    rings.push(
        outlines[spans]
            .iter()
            .map(|&[x, y]| [x, y, z[spans]])
            .collect(),
    );

    // The texture runs around the widest outline, so no section stretches it.
    let around = outlines
        .iter()
        .map(|o| lengths_around(o))
        .max_by(|a, b| a[points].total_cmp(&b[points]))
        .unwrap_or_default();
    let mut surface = Surface::default();
    surface.skin(&rings, false, |r, p, _| [around[p], rings[r][0][2]]);
    surface.cap(&rings, &outlines[0], &outlines[spans])?;
    surface.finish(shape.smooth_angle)
}

fn section_outline(
    section: &LoftSection,
    index: usize,
    profile: Option<&[[f32; 2]]>,
) -> Result<Vec<[f32; 2]>, String> {
    let points = if section.points.is_empty() {
        profile.ok_or_else(|| {
            format!("`sections[{index}]` has no `points` and the shape has no `profile`")
        })?
    } else {
        &section.points
    };
    // Checked before the scale, which may close the section to a point.
    check_outline(points, &format!("sections[{index}]"))?;
    let [sx, sy] = section.scale;
    let [ox, oy] = section.offset;
    let placed: Vec<[f32; 2]> = points
        .iter()
        .map(|[x, y]| [x * sx + ox, y * sy + oy])
        .collect();
    if !section.z.is_finite() || placed.iter().flatten().any(|c| !c.is_finite()) {
        return Err(format!(
            "`sections[{index}]` has a `z`, `scale` or `offset` that is not finite"
        ));
    }
    Ok(placed)
}

// The slope along Z of every point at every section, limited so the curve
// never swings past the outlines it runs through.
fn tangents(z: &[f32], outlines: &[Vec<[f32; 2]>]) -> Vec<Vec<[f32; 2]>> {
    let last = z.len() - 1;
    let slope = |i: usize, p: usize, k: usize| {
        (outlines[i + 1][p][k] - outlines[i][p][k]) / (z[i + 1] - z[i])
    };
    (0..=last)
        .map(|i| {
            (0..outlines[0].len())
                .map(|p| {
                    core::array::from_fn(|k| match i {
                        0 => slope(0, p, k),
                        i if i == last => slope(last - 1, p, k),
                        i => {
                            let (a, b) = (slope(i - 1, p, k), slope(i, p, k));
                            if a * b <= 0.0 {
                                return 0.0;
                            }
                            let (before, after) = (z[i] - z[i - 1], z[i + 1] - z[i]);
                            let (u, v) = (2.0 * after + before, after + 2.0 * before);
                            (u + v) / (u / a + v / b)
                        }
                    })
                })
                .collect()
        })
        .collect()
}

// The point `t` of the way along a span, on the cubic its slopes set.
fn curve(
    z: &[f32],
    outlines: &[Vec<[f32; 2]>],
    tangents: &[Vec<[f32; 2]>],
    span: usize,
    p: usize,
    t: f32,
) -> [f32; 2] {
    let width = z[span + 1] - z[span];
    let (t2, t3) = (t * t, t * t * t);
    core::array::from_fn(|k| {
        let (a, b) = (outlines[span][p][k], outlines[span + 1][p][k]);
        let (m, n) = (
            tangents[span][p][k] * width,
            tangents[span + 1][p][k] * width,
        );
        a * (2.0 * t3 - 3.0 * t2 + 1.0)
            + m * (t3 - 2.0 * t2 + t)
            + b * (3.0 * t2 - 2.0 * t3)
            + n * (t3 - t2)
    })
}
