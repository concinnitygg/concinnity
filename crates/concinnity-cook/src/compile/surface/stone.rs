// Stone: rough rock in faint layers, cracked into blocks and pitted, stained
// and grown with lichen by wear.

use super::field::{hash, nearest, smoothstep, unit};
use super::look::Pattern;
use super::{Surface, Texel};
use core::f32::consts::TAU;

const BLOCK_M: f32 = 0.33;
const CRACK_DEPTH_M: f32 = 0.006;
const PIT_M: f32 = 0.022;
const LAYER_M: f32 = 0.16;
const STAIN: [f32; 3] = [0.17, 0.125, 0.075];
const LICHEN: [f32; 3] = [0.3, 0.31, 0.16];

pub(super) fn surface(p: &Pattern, size: u32) -> Surface {
    let blocks = p.cells(BLOCK_M);
    let layers = p.cells(LAYER_M);
    let pits = p.cells(PIT_M);
    let mut surface = Surface::sampled(size, |u, v| {
        let broad = p.noise(u, v, 0.33, 3, 1);
        let rough = p.noise(u, v, 0.07, 3, 2);
        let grit = p.noise(u, v, 0.011, 2, 3);
        // Bent, so the cracks are ragged rather than straight.
        let bend = |layer| 0.012 * p.noise(u, v, 0.11, 3, layer);
        let block = nearest(u + bend(4), v + bend(5), blocks, p.seed ^ 6);
        // Tight in places and gaping in others.
        let open = smoothstep(-0.9, 0.7, p.noise(u, v, 0.2, 2, 10));
        let solid = 1.0 - open * (1.0 - smoothstep(0.0, 0.02 + 0.05 * open, block.f2 - block.f1));
        let pit = nearest(u, v, pits, p.seed ^ 7);
        let deep = 0.42 * unit(hash(pit.id, 2, p.seed)).powi(3) * smoothstep(-0.6, 0.6, rough);
        let pit = 1.0 - smoothstep(0.4 * deep, deep + 1e-3, pit.f1 + 0.05 * grit);
        let layering = (TAU * layers as f32 * v + 1.6 * broad).sin();

        let mut t = Texel {
            height: p.relief(
                0.0035 * broad + 0.0024 * rough + 0.0006 * grit + 0.0012 * layering
                    - 0.0035 * pit
                    - CRACK_DEPTH_M * (1.0 - solid),
            ),
            albedo: p.color,
            roughness: 0.84 + 0.06 * rough + 0.05 * grit,
            metalness: 0.0,
        };
        let tone = 0.3 * (unit(hash(block.id, 1, p.seed)) - 0.5);
        t.shade(1.05 + tone + 0.1 * broad + 0.1 * rough + 0.09 * grit + 0.05 * layering);
        t.cover(
            STAIN,
            0.65 * p.wear * smoothstep(0.0, 1.1, p.noise(u, v, 0.25, 3, 8)),
        );
        // Lichen grows in crusts, ragged at the rim.
        let lichen = smoothstep(
            0.0,
            0.25,
            p.noise(u, v, 0.14, 4, 9) + 0.15 * grit - 1.25 + 0.7 * p.wear,
        );
        t.cover(
            LICHEN.map(|c| c * (1.0 + 0.2 * grit)),
            0.75 * p.wear.sqrt() * lichen,
        );
        t.shade((1.0 - 0.45 * pit) * (0.45 + 0.55 * solid));
        t
    });
    surface.darken_cavities();
    surface
}
