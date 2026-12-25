// Fabric: a plain weave of threads, each its own shade, over soft creases,
// faded and soiled by wear.

use super::field::{hash, smoothstep, texel, unit};
use super::look::Pattern;
use super::{Surface, Texel};
use core::f32::consts::PI;

const THREAD_M: f32 = 0.006;
const THREAD_RISE_M: f32 = 0.0011;
// Texels a thread needs to be drawn at all.
const MIN_THREAD_TEXELS: u32 = 4;
const SOIL: [f32; 3] = [0.11, 0.085, 0.055];

pub(super) fn surface(p: &Pattern, size: u32) -> Surface {
    // Even, so the weave alternates across the tile's edge.
    let threads = (p.cells(THREAD_M).min(size / MIN_THREAD_TEXELS) / 2).max(1) * 2;
    Surface::sampled(size, |u, v| {
        let (i, j) = (texel(u, threads), texel(v, threads));
        let (x, y) = ((u * threads as f32).fract(), (v * threads as f32).fract());
        // Whichever thread is on top here: round across, and dipping under its
        // neighbors at the ends of its run.
        let warp_on_top = (i + j).is_multiple_of(2);
        let (across, along, id) = if warp_on_top {
            (x, y, hash(i, 1, p.seed))
        } else {
            (y, x, hash(j, 2, p.seed))
        };
        let round = (PI * across).sin().max(0.0).sqrt();
        let bow = (PI * along).sin().max(0.0);
        let rise = round * (0.55 + 0.45 * bow);
        let slub = p.noise(u, v, 0.05, 3, 3);
        let crease = p.noise(u, v, 0.33, 2, 4);
        let fuzz = p.noise(u, v, 0.003, 1, 5);

        let mut t = Texel {
            height: p.relief(THREAD_RISE_M * rise + 0.0002 * slub + 0.004 * crease),
            albedo: p.color,
            roughness: 0.88 + 0.05 * fuzz,
            metalness: 0.0,
        };
        let thread = 0.25 * (unit(id) - 0.5);
        t.shade((0.62 + 0.62 * rise) * (1.0 + thread + 0.07 * slub + 0.06 * fuzz));
        let fade = p.wear * smoothstep(-0.5, 1.0, p.noise(u, v, 0.4, 3, 6) + 0.3 * crease);
        let gray = p.color.iter().sum::<f32>() / 3.0;
        t.cover(
            p.color
                .map(|c| (0.45 * c + 0.55 * gray) * 1.35 * (0.62 + 0.62 * rise)),
            0.6 * fade,
        );
        t.cover(
            SOIL,
            0.5 * p.wear * smoothstep(0.3, 1.0, p.noise(u, v, 0.28, 4, 7)),
        );
        t
    })
}
