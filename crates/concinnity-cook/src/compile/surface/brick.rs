// Brick: clay bricks in a running bond along u, each its own tone and set, in
// recessed mortar. Wear chips, spalls and soots them and erodes the mortar.

use super::field::{self, grid_cell, hash, nearest, smoothstep, unit};
use super::look::Pattern;
use super::{Surface, Texel};

// A brick and one joint, along its course.
const BRICK_M: f32 = 0.225;
const COURSES_PER_BRICK: u32 = 3;
const JOINT_M: f32 = 0.010;
const JOINT_DEPTH_M: f32 = 0.003;
const SPALL_DEPTH_M: f32 = 0.003;
const PIT_M: f32 = 0.009;
const MORTAR: [f32; 3] = [0.4, 0.38, 0.33];
const SOOT: [f32; 3] = [0.05, 0.045, 0.04];

pub(super) fn surface(p: &Pattern, size: u32) -> Surface {
    let columns = p.cells(BRICK_M);
    // Even, so the bond repeats.
    let rows = (columns * COURSES_PER_BRICK).div_ceil(2) * 2;
    let grid = [columns, rows];
    // Drawn size against a real brick's.
    let scale = 1.0 / (columns as f32 * BRICK_M);
    let joint = JOINT_M * scale;
    // The clay that averages to the color once the mortar is laid.
    let mortar = 1.0 - (1.0 - joint * columns as f32) * (1.0 - joint * rows as f32);
    let clay: [f32; 3] = core::array::from_fn(|c| {
        ((p.color[c] - mortar * MORTAR[c]) / (1.0 - mortar)).max(0.5 * p.color[c])
    });
    let pits = p.cells(PIT_M);

    let mut surface = Surface::sampled(size, |u, v| {
        let broad = p.noise(u, v, 0.4, 3, 1);
        let sandy = p.noise(u, v, 0.012, 3, 2);
        // The marks of the wire that cut the clay.
        let drag = p.streaks(u, v, [0.09, 0.005], 2, 11);
        let grit = p.noise(u, v, 0.004, 2, 3);
        let cell = grid_cell(u, v, grid, 0.5, p.seed ^ 4);
        let roll = |k: u32| unit(hash(cell.id, k, p.seed));
        let vary = |k: u32| roll(k) - 0.5;

        // The face ends at a ragged arris, which wear chips back.
        let ragged = p.noise(u, v, 0.025, 3, 5);
        let chip = p.wear * smoothstep(0.1, 1.3, p.noise(u, v, 0.045, 3, 6));
        let inside =
            cell.inside(0.004 * scale) - 0.5 * joint + scale * (0.001 * ragged - 0.009 * chip);
        let face = smoothstep(0.0, 0.003 * scale, inside);

        let pit = nearest(u, v, pits, p.seed ^ 7);
        let deep = 0.45 * unit(hash(pit.id, 2, p.seed)).powi(6);
        let pit = field::pit(&pit, deep, 0.05 * grit);
        // Some faces have come away in a patch.
        let spall = if roll(4) < 0.3 * p.wear {
            face * smoothstep(-0.3, 0.0, p.noise(u, v, 0.07, 3, 8))
        } else {
            0.0
        };

        let [x, y] = cell.at;
        let set = 0.0012 * vary(1) + 0.0015 * (vary(2) * (x - 0.5) + vary(3) * (y - 0.5));
        let skin = 0.0005 * broad + 0.0005 * sandy + 0.0002 * grit + 0.0002 * drag - 0.001 * pit;
        let eroded = 1.0 + p.wear * (0.6 + 0.4 * ragged);
        let bed = 0.0005 * sandy + 0.0004 * grit - JOINT_DEPTH_M * eroded;
        let mut t = Texel {
            height: p.relief(
                face * (set + skin - SPALL_DEPTH_M * spall * (1.0 + 0.3 * sandy))
                    + (1.0 - face) * bed,
            ),
            albedo: clay,
            roughness: 0.82 + 0.05 * sandy + 0.04 * grit + 0.08 * spall,
            metalness: 0.0,
        };
        let tone = (0.2 + 0.12 * p.wear) * vary(5);
        t.shade(1.03 + tone + 0.07 * broad + 0.1 * sandy + 0.06 * grit + 0.03 * drag);
        let warm = 0.14 * vary(6);
        t.albedo[0] *= 1.0 + warm;
        t.albedo[2] *= 1.0 - warm;
        // Overfired, or stained through.
        if roll(7) < 0.25 * p.wear {
            t.shade(0.8);
        }
        // The paler clay under the fired face.
        let core = [1.15, 1.08, 1.0];
        t.cover(
            core::array::from_fn(|c| clay[c] * core[c] * (1.0 + 0.15 * sandy)),
            0.85 * spall,
        );
        t.shade(1.0 - 0.3 * pit * (1.0 - spall));
        t.cover(
            MORTAR.map(|c| c * (1.0 + 0.1 * grit + 0.08 * sandy + 0.08 * broad)),
            1.0 - face,
        );
        t.roughness += (0.94 - t.roughness) * (1.0 - face);
        let streak = smoothstep(0.3, 1.2, p.streaks(u + 0.02 * broad, v, [0.05, 0.6], 3, 9));
        let soot = smoothstep(-0.7, 1.0, p.noise(u, v, 0.35, 4, 10));
        t.cover(SOOT, p.wear * (0.6 * soot + 0.3 * streak));
        t
    });
    surface.darken_cavities();
    surface
}
