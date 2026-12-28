// Tile: square glazed ceramic tiles with pillowed edges, each its own tone and
// set, in recessed grout. Wear dirties the grout, dulls and crazes the glaze,
// and cracks and chips some tiles.

use super::field::{grid_cell, hash, nearest, smoothstep, unit};
use super::look::Pattern;
use super::{Surface, Texel};

// A tile and one grout line.
const TILE_M: f32 = 0.2;
const GROUT_M: f32 = 0.004;
const GROUT_DEPTH_M: f32 = 0.0015;
// How far in from its edge a tile's face curves down, and by how much.
const PILLOW_M: f32 = 0.007;
const PILLOW_DROP_M: f32 = 0.0009;
const CHIP_DEPTH_M: f32 = 0.0008;
const CRAZE_M: f32 = 0.009;
const CRACK_M: f32 = 0.3;
const GLAZE_ROUGHNESS: f32 = 0.14;
const GROUT: [f32; 3] = [0.46, 0.45, 0.42];
const DIRT: [f32; 3] = [0.075, 0.062, 0.048];
// The fired body under the glaze.
const BISQUE: [f32; 3] = [0.5, 0.41, 0.32];

pub(super) fn surface(p: &Pattern, size: u32) -> Surface {
    let tiles = p.cells(TILE_M);
    // Drawn size against a real tile's.
    let scale = 1.0 / (tiles as f32 * TILE_M);
    let grout = GROUT_M * scale;
    // The glaze that averages to the color once the grout is laid.
    let grouted = 1.0 - (1.0 - grout * tiles as f32).powi(2);
    let glaze: [f32; 3] = core::array::from_fn(|c| {
        ((p.color[c] - grouted * GROUT[c]) / (1.0 - grouted)).max(0.5 * p.color[c])
    });
    let crazes = p.cells(CRAZE_M);
    // Two at least: one cell's edges would be the tile's own, in a straight grid.
    let cracks = p.cells(CRACK_M).max(2);
    // A lone tile's cracks would be every tile's, so only some of several crack.
    let several = tiles >= 2;

    Surface::sampled(size, |u, v| {
        let wave = p.noise(u, v, 0.07, 2, 1);
        let sand = p.noise(u, v, 0.004, 2, 2);
        let film = p.noise(u, v, 0.25, 4, 3);
        let cell = grid_cell(u, v, [tiles, tiles], 0.0, p.seed ^ 4);
        let roll = |k: u32| unit(hash(cell.id, k, p.seed));
        let vary = |k: u32| roll(k) - 0.5;
        let inside = cell.inside(0.003 * scale) - 0.5 * grout;
        let face = smoothstep(0.0, 0.0015 * scale, inside);
        let rim = 1.0 - (inside / (PILLOW_M * scale)).clamp(0.0, 1.0);

        // Wear: glaze knocked off the edges of some tiles, a crack through a
        // few, and a net of fine cracks in the glaze of others.
        let chip = if p.wear > 0.0 {
            let near = (1.0 - inside / (0.014 * scale)).max(0.0);
            face * smoothstep(
                0.0,
                0.12,
                p.noise(u, v, 0.03, 3, 5) - 2.4 + 1.2 * near + p.wear * (0.3 + roll(5)),
            )
        } else {
            0.0
        };
        let bend = |layer| 0.02 * p.noise(u, v, 0.1, 3, layer);
        let crack = if several && roll(6) < 0.12 * p.wear {
            let line = nearest(u + bend(6), v + bend(7), cracks, p.seed ^ 8);
            face * (1.0 - smoothstep(0.0, 0.008, line.f2 - line.f1))
        } else {
            0.0
        };
        let craze = if several && roll(7) < 0.25 * p.wear {
            let line = nearest(u + 0.2 * bend(9), v + 0.2 * bend(10), crazes, p.seed ^ 5);
            let patch = smoothstep(-0.5, 0.4, film + 2.0 * vary(8));
            face * patch * (1.0 - smoothstep(0.0, 0.16, line.f2 - line.f1))
        } else {
            0.0
        };

        let [x, y] = cell.at;
        let set = 0.0003 * vary(1) + 0.0005 * (vary(2) * (x - 0.5) + vary(3) * (y - 0.5));
        let top = set + 0.00012 * wave
            - PILLOW_DROP_M * rim * rim
            - CHIP_DEPTH_M * chip * (1.0 + 0.3 * sand)
            - 0.0004 * crack
            - 0.00005 * craze;
        let bed = 0.0003 * sand - GROUT_DEPTH_M * (1.0 + 0.4 * p.wear);
        let mut t = Texel {
            height: p.relief(face * top + (1.0 - face) * bed),
            albedo: glaze,
            roughness: GLAZE_ROUGHNESS + 0.04 * vary(4),
            metalness: 0.0,
        };
        t.shade(1.0 + 0.08 * vary(9) + 0.015 * wave);
        let warm = 0.04 * vary(10);
        t.albedo[0] *= 1.0 + warm;
        t.albedo[2] *= 1.0 - warm;

        // Scuffed dull, with dirt lying thickest against the grout.
        let scuff = p.wear * (0.1 + 0.25 * smoothstep(-0.4, 0.9, p.noise(u, v, 0.12, 3, 12)));
        let edge = 1.0 - smoothstep(0.0, 0.012 * scale, inside);
        t.cover(
            DIRT,
            p.wear * (0.12 * smoothstep(-0.2, 1.0, film) + 0.3 * edge),
        );
        t.roughness += scuff + 0.3 * p.wear * edge;
        t.shade((1.0 - 0.16 * craze) * (1.0 - 0.7 * crack));
        t.cover(BISQUE.map(|c| c * (1.0 + 0.15 * sand)), chip);
        t.roughness += (0.8 - t.roughness) * chip.max(crack);

        let dirty = p.wear * (0.55 + 0.25 * film);
        let joint = core::array::from_fn(|c| {
            (GROUT[c] + (DIRT[c] - GROUT[c]) * dirty) * (1.0 + 0.1 * sand)
        });
        t.cover(joint, 1.0 - face);
        t.roughness += (0.92 - t.roughness) * (1.0 - face);
        t
    })
}
