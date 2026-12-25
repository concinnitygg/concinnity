// Carry an outline along a path, mitered where the path turns.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use concinnity_core::math::vec3::{add, cross, dot, length, normalize, scale, sub, try_normalize};
use concinnity_core::math::{Quat, atan2, quat_from_axis_angle, quat_rotate, sin_cos};

use super::Piece;
use super::surface::{Ring, Surface, check_rings, lengths_around};

// The least a corner's miter plane may face along the path: a turn of about 160
// degrees. Sharper ones would stretch the outline out of all proportion.
const MIN_MITER: f32 = 0.17;

// The outline's X (left of travel) and Y directions on one run of the path.
#[derive(Clone, Copy)]
struct Frame {
    along: [f32; 3],
    left: [f32; 3],
    up: [f32; 3],
}

pub(super) fn build(
    outline: &[[f32; 2]],
    path: &[[f32; 3]],
    steps: usize,
    smooth_angle: f32,
) -> Result<Piece, String> {
    if path.iter().flatten().any(|c| !c.is_finite()) {
        return Err("`path` has a point that is not finite".to_string());
    }
    let closed = path.len() > 3 && path.first() == path.last();
    let points = if closed {
        &path[..path.len() - 1]
    } else {
        path
    };
    if points.len() < 2 {
        return Err(format!(
            "the `sweep` generator needs a `path` of at least 2 points, got {}",
            path.len()
        ));
    }
    let runs = if closed {
        points.len()
    } else {
        points.len() - 1
    };
    check_rings(runs.saturating_mul(steps).saturating_add(1), outline.len())?;
    let points = curve(points, closed, steps);
    let frames = frames(&points, closed)?;
    let twist = if closed { closing_twist(&frames) } else { 0.0 };

    let mut rings: Vec<Ring> = Vec::with_capacity(points.len());
    let mut along = Vec::with_capacity(points.len() + 1);
    let mut distance = 0.0;
    for (i, &at) in points.iter().enumerate() {
        let after = frames[i.min(frames.len() - 1)];
        let before = match i.checked_sub(1) {
            Some(i) => frames[i],
            None if closed => frames[frames.len() - 1],
            None => after,
        };
        let miter = try_normalize(add(before.along, after.along), 1e-6).unwrap_or([0.0; 3]);
        let facing = dot(after.along, miter);
        if facing < MIN_MITER {
            return Err("`path` doubles back on itself too sharply to sweep along".to_string());
        }
        let turned = twist * i as f32 / points.len() as f32;
        rings.push(ring(outline, at, after, miter, facing, turned));
        along.push(distance);
        distance += length(sub(points[(i + 1) % points.len()], at));
    }
    along.push(distance);

    let around = lengths_around(outline);
    let mut surface = Surface::default();
    surface.skin(&rings, closed, |r, p, _| [around[p], along[r]]);
    if !closed {
        surface.cap(&rings, outline, outline)?;
    }
    surface.finish(smooth_angle)
}

// The outline at a path point, slid along the run onto the miter plane.
fn ring(
    outline: &[[f32; 2]],
    at: [f32; 3],
    frame: Frame,
    miter: [f32; 3],
    facing: f32,
    turned: f32,
) -> Ring {
    let (sin, cos) = sin_cos(turned);
    outline
        .iter()
        .map(|&[x, y]| {
            let (x, y) = (x * cos - y * sin, x * sin + y * cos);
            let flat = add(scale(frame.left, x), scale(frame.up, y));
            let slide = -dot(flat, miter) / facing;
            add(at, add(flat, scale(frame.along, slide)))
        })
        .collect()
}

// One frame per run of the path, each the last turned by no more than the path
// itself turns.
fn frames(points: &[[f32; 3]], closed: bool) -> Result<Vec<Frame>, String> {
    let runs = if closed {
        points.len()
    } else {
        points.len() - 1
    };
    let mut frames: Vec<Frame> = Vec::with_capacity(runs);
    for i in 0..runs {
        let step = sub(points[(i + 1) % points.len()], points[i]);
        let along = try_normalize(step, 1e-6)
            .ok_or_else(|| "`path` has two points in a row at the same place".to_string())?;
        frames.push(match frames.last() {
            None => first_frame(along),
            Some(last) => {
                let q = turn_between(last.along, along);
                Frame {
                    along,
                    left: quat_rotate(q, last.left),
                    up: quat_rotate(q, last.up),
                }
            }
        });
    }
    Ok(frames)
}

// The outline's Y points up, or along Z where the path itself runs up or down.
fn first_frame(along: [f32; 3]) -> Frame {
    let reference = if along[1].abs() > 0.99 {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let left = normalize(cross(reference, along));
    Frame {
        along,
        left,
        up: cross(along, left),
    }
}

fn turn_between(from: [f32; 3], to: [f32; 3]) -> Quat {
    let axis = cross(from, to);
    quat_from_axis_angle(axis, atan2(length(axis), dot(from, to)))
}

// How far a loop's frame has turned about the path once it is back at the
// start, which the rings share out so the skin closes.
fn closing_twist(frames: &[Frame]) -> f32 {
    let (first, last) = (frames[0], frames[frames.len() - 1]);
    let left = quat_rotate(turn_between(last.along, first.along), last.left);
    -atan2(dot(left, first.up), dot(left, first.left))
}

// The path with `steps` points for each run, on a curve through its own points.
fn curve(points: &[[f32; 3]], closed: bool, steps: usize) -> Vec<[f32; 3]> {
    if steps == 1 || points.len() < 3 {
        return points.to_vec();
    }
    let n = points.len();
    let slope = |i: usize| {
        if closed {
            return scale(sub(points[(i + 1) % n], points[(i + n - 1) % n]), 0.5);
        }
        match i {
            0 => sub(points[1], points[0]),
            i if i == n - 1 => sub(points[n - 1], points[n - 2]),
            i => scale(sub(points[i + 1], points[i - 1]), 0.5),
        }
    };
    let runs = if closed { n } else { n - 1 };
    let mut out = Vec::with_capacity(runs * steps + 1);
    for i in 0..runs {
        let j = (i + 1) % n;
        let (a, b, m, k) = (points[i], points[j], slope(i), slope(j));
        out.push(a);
        for step in 1..steps {
            let t = step as f32 / steps as f32;
            let (t2, t3) = (t * t, t * t * t);
            out.push(core::array::from_fn(|c| {
                a[c] * (2.0 * t3 - 3.0 * t2 + 1.0)
                    + m[c] * (t3 - 2.0 * t2 + t)
                    + b[c] * (3.0 * t2 - 2.0 * t3)
                    + k[c] * (t3 - t2)
            }));
        }
    }
    if !closed {
        out.push(points[n - 1]);
    }
    out
}
