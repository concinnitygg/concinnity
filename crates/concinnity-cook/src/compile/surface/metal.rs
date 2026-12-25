// Metal: painted steel whose paint chips to bare metal and rust, streaked with
// grime, by wear.

use super::field::smoothstep;
use super::look::Pattern;
use super::{Surface, Texel};

const PAINT_M: f32 = 0.0012;
const STEEL: [f32; 3] = [0.5, 0.48, 0.45];
const RUST: [f32; 3] = [0.25, 0.085, 0.028];
const GRIME: [f32; 3] = [0.085, 0.07, 0.052];

pub(super) fn surface(p: &Pattern, size: u32) -> Surface {
    Surface::sampled(size, |u, v| {
        let broad = p.noise(u, v, 0.33, 3, 1);
        // The orange peel sprayed paint dries with.
        let peel = p.noise(u, v, 0.012, 2, 2);
        let grit = p.noise(u, v, 0.007, 2, 3);
        let flake = p.noise(u, v, 0.2, 5, 4) + 0.25 * p.noise(u, v, 0.03, 3, 5);
        // Nothing chips when new; about a quarter has gone when fully worn.
        let bare = flake - 1.9 + 1.35 * p.wear;
        let chip = if p.wear > 0.0 {
            smoothstep(0.0, 0.07, bare)
        } else {
            0.0
        };
        // Rust eats in from the paint's edge and stains the paint beside it.
        let rust = smoothstep(0.1, 0.9, 1.0 - bare + 0.6 * p.noise(u, v, 0.05, 3, 6));
        let stain = p.wear * smoothstep(-0.3, 0.05, bare);
        let streak = p.wear * smoothstep(0.2, 1.1, p.streaks(u, v, [0.035, 0.7], 3, 7));
        let grime = p.wear * smoothstep(-0.3, 1.1, p.noise(u, v, 0.33, 4, 8));

        let mut t = Texel {
            height: p.relief(0.00006 * peel + 0.0006 * chip * rust * grit) - PAINT_M * chip,
            albedo: p.color,
            roughness: 0.32 + 0.03 * peel + 0.04 * broad,
            metalness: chip * (1.0 - rust),
        };
        t.shade(1.0 + 0.04 * broad + 0.03 * peel);
        t.cover(GRIME, 0.55 * grime);
        t.cover(
            RUST.map(|c| c * 0.8),
            0.35 * streak + 0.35 * stain * (1.0 - streak),
        );
        t.roughness += 0.3 * grime + 0.2 * streak + 0.15 * stain;
        let under =
            core::array::from_fn(|c| STEEL[c] + (RUST[c] * (1.0 + 0.3 * grit) - STEEL[c]) * rust);
        t.cover(under, chip);
        t.roughness += (0.38 + 0.5 * rust - t.roughness) * chip;
        t
    })
}
