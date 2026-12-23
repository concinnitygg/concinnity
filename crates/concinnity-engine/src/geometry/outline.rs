// 2D outlines: checking that one bounds an area, and filling it.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

// The most points an outline may have. Every generator makes at least two
// vertices of each, so more could never fit the u16 index limit.
const MAX_POINTS: usize = 32768;

// The least area of an outline, as a share of its width squared.
const MIN_AREA: f64 = 1e-9;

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
