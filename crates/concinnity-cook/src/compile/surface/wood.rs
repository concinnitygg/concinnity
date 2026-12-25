// Wood: planks along v with their own tone and grain, gaps between them and
// joints across them, graying and splitting with wear.

use super::field::{hash, smoothstep, texel, unit};
use super::look::Pattern;
use super::{Surface, Texel};
use core::f32::consts::TAU;

const PLANK_M: f32 = 0.2;
// Half the width of the gap between planks, and its depth.
const GAP_M: f32 = 0.006;
const GAP_DEPTH_M: f32 = 0.006;
// Weathered wood, which wear fades toward.
const GRAY: [f32; 3] = [0.24, 0.215, 0.18];

pub(super) fn surface(p: &Pattern, size: u32) -> Surface {
    let planks = p.cells(PLANK_M);
    Surface::sampled(size, |u, v| {
        let x = u * planks as f32;
        let across = x.fract();
        let id = hash(texel(u, planks), 0, p.seed);
        let vary = |k: u32| unit(hash(id, k, p.seed)) - 0.5;
        // Each plank is cut from its own stretch of grain.
        let layer = id & 0xffff_ff00;
        let grain = p.streaks(u, v, [0.03, 0.7], 3, layer ^ 1);
        let fine = p.streaks(u, v, [0.006, 0.17], 2, layer ^ 2);
        let bend = p.streaks(u, v, [0.3, 0.5], 2, layer ^ 3);
        let rings = 0.5 + 0.5 * (TAU * (across * 4.0 + bend * 1.3)).sin();

        // The gap beside the plank, and the joint where its end meets the next.
        let edge = across.min(1.0 - across) / planks as f32;
        let end = ((v + vary(1)).rem_euclid(1.0) - 0.5).abs();
        let gap = smoothstep(0.0, GAP_M, edge) * smoothstep(0.0, GAP_M * 0.6, end);
        let split = p.wear * smoothstep(0.75, 1.3, p.streaks(u, v, [0.016, 0.6], 2, layer ^ 4));

        let mut t = Texel {
            height: p.relief(0.0009 * grain + 0.0004 * fine - 0.0007 * rings - 0.003 * split)
                - GAP_DEPTH_M * (1.0 - gap),
            albedo: p.color,
            roughness: 0.55 + 0.05 * fine,
            metalness: 0.0,
        };
        let warm = 0.2 * vary(2);
        t.shade((1.0 + 0.45 * vary(3)) * (1.12 + 0.12 * grain + 0.09 * fine - 0.2 * rings));
        t.albedo[0] *= 1.0 + warm;
        t.albedo[2] *= 1.0 - warm;
        let gray = p.wear * smoothstep(-0.9, 0.9, p.noise(u, v, 0.33, 3, 5) + 0.4 * grain);
        t.cover(
            GRAY.map(|c| c * (1.0 + 0.12 * grain - 0.15 * rings)),
            0.7 * gray,
        );
        t.shade((1.0 - 0.6 * split) * (0.12 + 0.88 * gap));
        t.roughness += 0.25 * gray + 0.25 * (1.0 - gap);
        t
    })
}
