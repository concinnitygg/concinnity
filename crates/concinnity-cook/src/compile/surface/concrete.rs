// Concrete: cast against boards, mottled and speckled with fine aggregate and
// pocked with air pits. Wear cracks and stains it and bares its aggregate.

use super::field::{self, ellipse_inside, hash, nearest, smoothstep, texel, unit};
use super::look::Pattern;
use super::{Surface, Texel};

// The boards it was cast against, which run along u.
const BOARD_M: f32 = 0.5;
const SEAM_M: f32 = 0.003;
const HOLE_M: f32 = 0.035;
const HOLE_DEPTH_M: f32 = 0.0015;
const PEBBLE_M: f32 = 0.012;
const CRACK_M: f32 = 0.5;
const STAIN: [f32; 3] = [0.12, 0.105, 0.085];
// The darkest and lightest pebbles.
const PEBBLES: [[f32; 3]; 2] = [[0.15, 0.145, 0.14], [0.4, 0.37, 0.31]];

pub(super) fn surface(p: &Pattern, size: u32) -> Surface {
    let boards = p.cells(BOARD_M);
    let holes = p.cells(HOLE_M);
    let pebbles = p.cells(PEBBLE_M);
    // Two at least: one cell's edges would be the tile's own, in a straight grid.
    let cracks = p.cells(CRACK_M).max(2);
    Surface::sampled(size, |u, v| {
        let broad = p.noise(u, v, 0.33, 3, 1);
        let mottle = p.noise(u, v, 0.11, 3, 2);
        let speckle = p.noise(u, v, 0.005, 2, 3);
        // Where the trowel closed the face.
        let closed = smoothstep(-0.2, 0.9, p.noise(u, v, 0.3, 2, 4));

        // Each board sat a little proud of the next and left a fin between.
        let across = (v * boards as f32).fract();
        let seam = 1.0 - smoothstep(0.0, SEAM_M, across.min(1.0 - across) / boards as f32);
        let board = unit(hash(texel(v, boards), 1, p.seed)) - 0.5;
        let grain = p.streaks(u, v, [0.5, 0.008], 2, 5);

        let hole = nearest(u, v, holes, p.seed ^ 6);
        let wide = (0.22 + 0.2 * p.wear) * unit(hash(hole.id, 2, p.seed)).powi(8);
        let hole = field::pit(&hole, wide, 0.03 * speckle + 0.05 * mottle);

        let bend = |layer| 0.03 * p.noise(u, v, 0.13, 4, layer);
        let cell = nearest(u + bend(7), v + bend(8), cracks, p.seed ^ 9);
        let open = smoothstep(0.6, -0.4, p.noise(u, v, 0.4, 2, 10) + 0.7 - 1.2 * p.wear);
        let crack = p.wear.sqrt() * open * (1.0 - smoothstep(0.0, 0.007, cell.f2 - cell.f1));

        // The paste wears off its aggregate in patches.
        let bare = if p.wear > 0.0 {
            smoothstep(
                0.0,
                0.35,
                p.noise(u, v, 0.14, 4, 11) + 0.3 * mottle - 1.7 + 1.5 * p.wear,
            )
        } else {
            0.0
        };
        let pebble = nearest(u, v, pebbles, p.seed ^ 3);
        let girth = 0.32 + 0.22 * unit(hash(pebble.id, 4, p.seed));
        let round = smoothstep(0.0, 0.45, ellipse_inside(&pebble, girth, 0.7));

        let mut t = Texel {
            height: p.relief(
                0.0004 * broad
                    + 0.0003 * mottle
                    + 0.00015 * speckle * (1.0 - 0.6 * closed)
                    + 0.0003 * board
                    + 0.0003 * seam
                    + 0.00008 * grain,
            ) - HOLE_DEPTH_M * hole
                - 0.0012 * crack
                + bare * (0.001 * round - 0.0008),
            albedo: p.color,
            roughness: 0.84 + 0.05 * speckle - 0.06 * closed,
            metalness: 0.0,
        };
        t.shade(
            1.0 + 0.025 * broad + 0.05 * mottle + 0.1 * speckle + 0.06 * board + 0.03 * grain
                - 0.05 * seam
                + 0.02 * (closed - 0.5),
        );
        let damp = smoothstep(-0.1, 1.2, p.noise(u, v, 0.2, 4, 13));
        let run = smoothstep(
            0.1,
            1.1,
            p.streaks(u + 0.02 * mottle, v, [0.06, 0.8], 3, 14),
        );
        t.cover(STAIN, p.wear * (0.16 * damp + 0.16 * run));
        let tone = unit(hash(pebble.id, 3, p.seed));
        let stone: [f32; 3] =
            core::array::from_fn(|c| PEBBLES[0][c] + (PEBBLES[1][c] - PEBBLES[0][c]) * tone);
        t.shade(1.0 - 0.12 * bare * (1.0 - round));
        t.cover(stone, bare * round);
        t.roughness += 0.1 * bare * (1.0 - round) - 0.2 * bare * round;
        t.shade((1.0 - 0.5 * hole) * (1.0 - 0.6 * crack));
        t
    })
}
