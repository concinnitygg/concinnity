// Plaster: broad trowel strokes and fine grain, with hairline cracks, stains
// and flaked patches from wear.

use super::field::{nearest, smoothstep};
use super::look::Pattern;
use super::{Surface, Texel};

const CRACK_M: f32 = 0.45;
const FLAKE_DEPTH_M: f32 = 0.0025;
const STAIN: [f32; 3] = [0.3, 0.22, 0.13];
// The coarse coat under the finish.
const UNDERCOAT: [f32; 3] = [0.31, 0.26, 0.2];

pub(super) fn surface(p: &Pattern, size: u32) -> Surface {
    let cracks = p.cells(CRACK_M);
    Surface::sampled(size, |u, v| {
        let broad = p.noise(u, v, 0.4, 3, 1);
        let trowel = p.streaks(u, v, [0.3, 0.06], 3, 2);
        let grit = p.noise(u, v, 0.006, 2, 3);

        let bend = |layer| 0.03 * p.noise(u, v, 0.13, 4, layer);
        let cell = nearest(u + bend(4), v + bend(5), cracks, p.seed ^ 6);
        // Cracks open in places rather than all round every cell.
        let open = smoothstep(0.6, -0.4, p.noise(u, v, 0.4, 2, 7) + 0.6 - 1.2 * p.wear);
        let crack = p.wear.sqrt() * open * (1.0 - smoothstep(0.0, 0.014, cell.f2 - cell.f1));
        let bare = p.noise(u, v, 0.33, 5, 8) - 1.75 + 1.1 * p.wear;
        let flake = if p.wear > 0.0 {
            smoothstep(0.0, 0.06, bare)
        } else {
            0.0
        };

        let mut t = Texel {
            height: p.relief(0.0022 * broad + 0.0012 * trowel)
                + 0.00012 * grit * (1.0 + 3.0 * flake)
                - 0.002 * crack
                - FLAKE_DEPTH_M * flake,
            albedo: p.color,
            roughness: 0.78 + 0.05 * trowel + 0.04 * grit,
            metalness: 0.0,
        };
        t.shade(1.0 + 0.05 * broad + 0.05 * trowel + 0.03 * grit);
        let damp = smoothstep(-0.1, 1.2, p.noise(u, v, 0.4, 4, 9));
        let run = smoothstep(0.2, 1.2, p.streaks(u, v, [0.08, 0.7], 3, 10));
        t.cover(STAIN, p.wear * (0.35 * damp + 0.25 * run));
        t.cover(UNDERCOAT.map(|c| c * (1.0 + 0.2 * grit)), flake);
        t.shade(1.0 - 0.6 * crack);
        t.roughness += 0.15 * flake;
        t
    })
}
