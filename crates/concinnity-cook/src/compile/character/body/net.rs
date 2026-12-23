// Turns a distance field into triangles: one vertex in each grid cell the
// surface crosses, joined across every grid edge it crosses.

use concinnity_core::math::vec3::{add, length_sq, scale, sub};
use concinnity_core::math::{ceil, floor};
use rayon::prelude::*;

use super::field::Field;

// Grid points a part may be sampled at.
const MAX_SAMPLES: f64 = 24_000_000.0;

pub(super) struct Net {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub triangles: Vec<[usize; 3]>,
}

struct Grid {
    // Of the first sample. A multiple of the cell, so the grid is the same on
    // both sides of the middle.
    origin: [f32; 3],
    cell: f32,
    count: [usize; 3],
    values: Vec<f32>,
}

impl Grid {
    fn sample(field: &Field) -> Result<Self, String> {
        let cell = field.cell;
        let (min, max) = field.bounds();
        let low = min.map(|v| floor(v / cell) - 1.0);
        let steps: [f32; 3] = std::array::from_fn(|k| ceil(max[k] / cell) + 2.0 - low[k]);
        let samples: f64 = steps.iter().map(|&n| f64::from(n)).product();
        if samples.is_nan() || samples > MAX_SAMPLES {
            return Err("`detail` is too small for the size of the part".to_string());
        }
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "whole numbers above 0, whose product was just bounded"
        )]
        let count = steps.map(|n| n as usize);
        let origin = scale(low, cell);
        let layer = count[0] * count[1];
        let mut grid = Self {
            origin,
            cell,
            count,
            values: Vec::new(),
        };
        let values = (0..layer * count[2])
            .into_par_iter()
            .with_min_len(layer)
            .map(|i| {
                let at = grid.coordinate(i);
                let distance = field.distance(grid.point(at));
                // The outermost samples count as outside, which closes the net.
                let edge = (0..3).any(|k| at[k] == 0 || at[k] + 1 == count[k]);
                if edge { distance.max(cell) } else { distance }
            })
            .collect();
        grid.values = values;
        Ok(grid)
    }

    fn index(&self, [x, y, z]: [usize; 3]) -> usize {
        x + self.count[0] * (y + self.count[1] * z)
    }

    fn coordinate(&self, i: usize) -> [usize; 3] {
        let [nx, ny, _] = self.count;
        [i % nx, i / nx % ny, i / (nx * ny)]
    }

    fn point(&self, at: [usize; 3]) -> [f32; 3] {
        add(self.origin, at.map(|v| v as f32 * self.cell))
    }

    // The middle of the points where the surface crosses the edges of the cell
    // at `at`, or `None` where it does not.
    fn crossing(&self, at: [usize; 3]) -> Option<[f32; 3]> {
        let corner = |c: usize| [at[0] + (c & 1), at[1] + (c >> 1 & 1), at[2] + (c >> 2)];
        let values: [f32; 8] = std::array::from_fn(|c| self.values[self.index(corner(c))]);
        let mut sum = [0.0; 3];
        let mut crossed = 0.0;
        for a in 0..8 {
            for axis in [1, 2, 4] {
                let b = a | axis;
                if b == a || (values[a] < 0.0) == (values[b] < 0.0) {
                    continue;
                }
                let t = values[a] / (values[a] - values[b]);
                let (from, to) = (self.point(corner(a)), self.point(corner(b)));
                sum = add(sum, add(from, scale(sub(to, from), t)));
                crossed += 1.0;
            }
        }
        (crossed > 0.0).then(|| scale(sum, 1.0 / crossed))
    }
}

pub(super) fn build(field: &Field) -> Result<Net, String> {
    let grid = Grid::sample(field)?;
    let cells: Vec<(usize, [f32; 3])> = (0..grid.values.len())
        .into_par_iter()
        .filter_map(|i| {
            let at = grid.coordinate(i);
            let inside = (0..3).all(|k| at[k] + 1 < grid.count[k]);
            inside.then(|| grid.crossing(at)).flatten().map(|p| (i, p))
        })
        .collect();
    let settled: Vec<_> = cells.par_iter().map(|&(_, p)| field.settle(p)).collect();
    let (positions, normals): (Vec<_>, Vec<_>) = settled.into_iter().unzip();

    let mut vertex_of = vec![usize::MAX; grid.values.len()];
    for (vertex, &(cell, _)) in cells.iter().enumerate() {
        vertex_of[cell] = vertex;
    }
    let mut triangles = Vec::new();
    for &(cell, _) in &cells {
        let at = grid.coordinate(cell);
        let inside = grid.values[cell] < 0.0;
        for axis in 0..3 {
            let mut next = at;
            next[axis] += 1;
            if inside == (grid.values[grid.index(next)] < 0.0) {
                continue;
            }
            // The four cells around the edge. The outermost samples are all
            // outside, so there is always a cell before this one.
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let quad = [[0, 0], [1, 0], [1, 1], [0, 1]].map(|[du, dv]| {
                let mut around = at;
                around[u] -= du;
                around[v] -= dv;
                vertex_of[grid.index(around)]
            });
            push_quad(&mut triangles, &positions, quad, inside);
        }
    }
    Ok(Net {
        positions,
        normals,
        triangles,
    })
}

// Two triangles over `quad`, split along its shorter diagonal.
fn push_quad(
    triangles: &mut Vec<[usize; 3]>,
    positions: &[[f32; 3]],
    [a, b, c, d]: [usize; 4],
    outward: bool,
) {
    let across = |i: usize, j: usize| length_sq(sub(positions[i], positions[j]));
    let pair = if across(a, c) <= across(b, d) {
        [[a, b, c], [a, c, d]]
    } else {
        [[b, c, d], [b, d, a]]
    };
    for [i, j, k] in pair {
        triangles.push(if outward { [i, j, k] } else { [i, k, j] });
    }
}
