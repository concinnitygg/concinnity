// 2D outlines: checking that one bounds an area, and filling it.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use concinnity_core::math::sqrt;

// The most points an outline may have. Every generator makes at least two
// vertices of each, so more could never fit the u16 index limit.
const MAX_POINTS: usize = 32768;

// The least area of an outline, as a share of its width squared.
const MIN_AREA: f64 = 1e-9;

// Points nearer than this share of the outline's size are one point.
const REPEAT: f32 = 1e-6;

// Below this an edge all but turns back along the one before it.
const MIN_MITER: f32 = 1e-6;

// The least of its length an edge keeps when its outline is inset.
const MIN_EDGE: f32 = 1e-3;

// Refuse an outline that does not bound a single area. One that touches itself
// passes, as does one with a repeated point.
pub(super) fn check_outline(points: &[[f32; 2]], name: &str) -> Result<(), String> {
    let n = points.len();
    if n < 3 {
        return Err(format!("`{name}` must have at least 3 points, got {n}"));
    }
    if n > MAX_POINTS {
        return Err(format!("`{name}` has {n} points, exceeding the u16 limit"));
    }
    if points.iter().flatten().any(|c| !c.is_finite()) {
        return Err(format!("`{name}` has a point that is not finite"));
    }
    if let Some((i, j)) = crossing(points) {
        return Err(format!(
            "`{name}` crosses itself: the edge from point {i} meets the edge from point {j}"
        ));
    }
    let width = points
        .iter()
        .flat_map(|p| [0, 1].map(|k| (f64::from(p[k]) - f64::from(points[0][k])).abs()))
        .fold(0.0, f64::max);
    if doubled_area(points).abs() <= width * width * MIN_AREA {
        return Err(format!("`{name}` encloses nothing"));
    }
    Ok(())
}

// Two edges of the closed outline that pass through each other.
fn crossing(points: &[[f32; 2]]) -> Option<(usize, usize)> {
    let edge = |i: usize| (points[i], points[(i + 1) % points.len()]);
    let apart = |s: f64, t: f64| (s < 0.0 && t > 0.0) || (s > 0.0 && t < 0.0);
    (0..points.len()).find_map(|i| {
        let (a, b) = edge(i);
        let j = (i + 1..points.len()).find(|&j| {
            let (c, d) = edge(j);
            apart(turn(a, b, c), turn(a, b, d)) && apart(turn(c, d, a), turn(c, d, b))
        })?;
        Some((i, j))
    })
}

// `outline` without the points that all but repeat the one before.
pub(super) fn distinct_points(outline: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let gap = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).abs().max((a[1] - b[1]).abs());
    let size = outline
        .iter()
        .map(|&p| gap(p, outline[0]))
        .fold(0.0, f32::max);
    let repeats = |a, b| gap(a, b) <= size * REPEAT;
    let mut out: Vec<[f32; 2]> = Vec::with_capacity(outline.len());
    for &p in outline {
        if out.last().is_none_or(|&last| !repeats(last, p)) {
            out.push(p);
        }
    }
    while out.len() > 1 && repeats(out[0], out[out.len() - 1]) {
        out.pop();
    }
    out
}

// The unit normal of each edge of a counter-clockwise outline, facing out.
pub(super) fn edge_normals(outline: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let n = outline.len();
    (0..n)
        .map(|i| {
            let (a, b) = (outline[i], outline[(i + 1) % n]);
            let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
            let len = sqrt(dx * dx + dy * dy).max(f32::MIN_POSITIVE);
            [dy / len, -dx / len]
        })
        .collect()
}

// How far each point moves out when every edge but the `fixed` ones moves out by
// 1. `None` when no distance would do, as where the outline turns straight back
// on itself.
pub(super) fn miters(normals: &[[f32; 2]], fixed: &[bool]) -> Option<Vec<[f32; 2]>> {
    let n = normals.len();
    (0..n)
        .map(|i| {
            let before = (i + n - 1) % n;
            let (a, b) = (normals[before], normals[i]);
            match (fixed[before], fixed[i]) {
                (true, true) => Some([0.0; 2]),
                (false, false) => {
                    let share = 1.0 + a[0] * b[0] + a[1] * b[1];
                    (share > MIN_MITER).then(|| [(a[0] + b[0]) / share, (a[1] + b[1]) / share])
                }
                // Along the edge that stays, until the other has moved by 1.
                (stays, _) => {
                    let turn = a[0] * b[1] - a[1] * b[0];
                    let along = if stays { [-a[1], a[0]] } else { [b[1], -b[0]] };
                    (turn.abs() > MIN_MITER).then(|| along.map(|v| v / turn))
                }
            }
        })
        .collect()
}

// The share of its length each edge loses when the points move in by `miters`.
// Negative for one that grows, as between two concave corners.
pub(super) fn shrink_rates(
    outline: &[[f32; 2]],
    normals: &[[f32; 2]],
    miters: &[[f32; 2]],
) -> Vec<f32> {
    let n = outline.len();
    (0..n)
        .map(|i| {
            let next = (i + 1) % n;
            let along = [-normals[i][1], normals[i][0]];
            let grown = |ends: &[[f32; 2]]| {
                (ends[next][0] - ends[i][0]) * along[0] + (ends[next][1] - ends[i][1]) * along[1]
            };
            grown(miters) / grown(outline)
        })
        .collect()
}

// `outline` with its points moved in by `inset` times their `miters`.
pub(super) fn inset_outline(
    outline: &[[f32; 2]],
    miters: &[[f32; 2]],
    inset: f32,
) -> Vec<[f32; 2]> {
    outline
        .iter()
        .zip(miters)
        .map(|(p, m)| [0, 1].map(|k| p[k] - m[k] * inset))
        .collect()
}

// Whether `inset` still has the shape of the counter-clockwise `outline` it was
// made from: each edge runs the same way, and no two meet. An edge that turned
// around, or two that touch, mean a part narrower than the inset.
pub(super) fn keeps_shape(outline: &[[f32; 2]], inset: &[[f32; 2]]) -> bool {
    let n = outline.len();
    let along = |points: &[[f32; 2]], i: usize| {
        let (a, b) = (points[i], points[(i + 1) % n]);
        [b[0] - a[0], b[1] - a[1]]
    };
    let dot = |a: [f32; 2], b: [f32; 2]| a[0] * b[0] + a[1] * b[1];
    (0..n).all(|i| {
        let was = along(outline, i);
        dot(was, along(inset, i)) > dot(was, was) * MIN_EDGE
    }) && signed_area(inset) > 0.0
        && !touches_itself(inset)
}

// Whether two edges that are not neighbors have a point in common.
fn touches_itself(points: &[[f32; 2]]) -> bool {
    let n = points.len();
    let edge = |i: usize| (points[i], points[(i + 1) % n]);
    let astride = |s: f64, t: f64| (s <= 0.0 && t >= 0.0) || (s >= 0.0 && t <= 0.0);
    (0..n).any(|i| {
        let (a, b) = edge(i);
        (i + 2..n).filter(|&j| (j + 1) % n != i).any(|j| {
            let (c, d) = edge(j);
            (0..2).all(|k| a[k].min(b[k]) <= c[k].max(d[k]) && c[k].min(d[k]) <= a[k].max(b[k]))
                && astride(turn(a, b, c), turn(a, b, d))
                && astride(turn(c, d, a), turn(c, d, b))
        })
    })
}

// Twice the area of the triangle, positive when it runs counter-clockwise.
fn turn(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f64 {
    let from_a = |p: [f32; 2]| [0, 1].map(|k| f64::from(p[k]) - f64::from(a[k]));
    let (b, c) = (from_a(b), from_a(c));
    b[0] * c[1] - b[1] * c[0]
}

fn doubled_area(points: &[[f32; 2]]) -> f64 {
    let Some(&first) = points.first() else {
        return 0.0;
    };
    points.windows(2).map(|e| turn(first, e[0], e[1])).sum()
}

// The area inside the outline, positive when it runs counter-clockwise.
pub(super) fn signed_area(points: &[[f32; 2]]) -> f64 {
    doubled_area(points) / 2.0
}

// Fill a counter-clockwise outline with triangles, by clipping its ears.
pub(super) fn ear_clip(points: &[[f32; 2]]) -> Result<Vec<[usize; 3]>, String> {
    let mut left: Vec<usize> = (0..points.len()).collect();
    let mut triangles = Vec::with_capacity(points.len().saturating_sub(2));
    while left.len() > 3 {
        let m = left.len();
        let corner = |i: usize| [left[(i + m - 1) % m], left[i], left[(i + 1) % m]];
        let area = |i: usize| {
            let [a, b, c] = corner(i).map(|p| points[p]);
            turn(a, b, c)
        };
        let is_ear = |i: usize| {
            let at = corner(i);
            area(i) > 0.0
                && !left
                    .iter()
                    .any(|j| !at.contains(j) && in_triangle(points[*j], at.map(|p| points[p])))
        };
        // Only a repeated point or a straight run keeps every ear from being
        // clipped, so drop a point that turns nowhere.
        let i = (0..m)
            .find(|&i| is_ear(i))
            .or_else(|| (0..m).find(|&i| area(i) == 0.0))
            .ok_or("the outline touches itself, so its ends can't be filled")?;
        triangles.push(corner(i));
        left.remove(i);
    }
    if let [a, b, c] = left[..] {
        triangles.push([a, b, c]);
    }
    Ok(triangles)
}

// Whether `p` lies inside the triangle or on its edge.
fn in_triangle(p: [f32; 2], [a, b, c]: [[f32; 2]; 3]) -> bool {
    let sides = [turn(a, b, p), turn(b, c, p), turn(c, a, p)];
    !(sides.iter().any(|&s| s < 0.0) && sides.iter().any(|&s| s > 0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    const L_SHAPE: [[f32; 2]; 6] = [
        [0.0, 0.0],
        [2.0, 0.0],
        [2.0, 1.0],
        [1.0, 1.0],
        [1.0, 2.0],
        [0.0, 2.0],
    ];

    // Every triangle turns the outline's way and together they cover it.
    fn assert_filled(points: &[[f32; 2]]) {
        check_outline(points, "profile").unwrap();
        let triangles = ear_clip(points).unwrap();
        assert_eq!(triangles.len(), points.len() - 2);
        let areas: Vec<f64> = triangles
            .iter()
            .map(|t| signed_area(&t.map(|i| points[i])))
            .collect();
        assert!(areas.iter().all(|&a| a >= 0.0), "{areas:?}");
        let filled: f64 = areas.iter().sum();
        assert!((filled - signed_area(points)).abs() < 1e-9, "{filled}");
    }

    #[test]
    fn a_concave_outline_fills_with_a_repeated_or_straight_point_anywhere() {
        assert_filled(&L_SHAPE);
        for at in 0..L_SHAPE.len() {
            let (a, b) = (L_SHAPE[at], L_SHAPE[(at + 1) % L_SHAPE.len()]);
            for extra in [a, [f32::midpoint(a[0], b[0]), f32::midpoint(a[1], b[1])]] {
                let mut points = L_SHAPE.to_vec();
                points.insert(at + 1, extra);
                assert_filled(&points);
            }
        }
    }

    #[test]
    fn an_outline_that_bounds_no_single_area_is_refused() {
        for (points, needle) in [
            (&[[0.0, 0.0], [1.0, 0.0]][..], "at least 3 points"),
            (&[[0.0, 0.0], [1.0, 0.0], [f32::NAN, 1.0]], "not finite"),
            (
                &[[-1.0, -1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, 1.0]],
                "crosses itself",
            ),
            // Its two loops differ in size, so its area is not 0.
            (
                &[[-1.0, -1.0], [2.0, 2.0], [2.0, -1.0], [-1.0, 1.0]],
                "crosses itself",
            ),
            (&[[5.0, 0.1], [5.0, 0.7], [5.0, 0.3]], "encloses nothing"),
            (&[[1.0, 1.0]; 4], "encloses nothing"),
        ] {
            let err = check_outline(points, "profile").unwrap_err();
            assert!(err.contains(needle), "{err}");
        }
    }
}
