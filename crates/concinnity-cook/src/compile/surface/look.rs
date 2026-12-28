// The ready-made looks: what they share, and which one draws a surface.

use super::field::{fbm, fbm_stretched};
use super::{Surface, TILE_METERS, brick, concrete, fabric, metal, plaster, stone, tile, wood};
use concinnity_engine::components::{SurfaceKind, SurfaceLook};

/// A look's fields, resolved to what the patterns draw with.
pub(super) struct Pattern {
    pub(super) color: [f32; 3],
    /// In [0, 1].
    pub(super) wear: f32,
    pub(super) seed: u32,
    // Drawn size against the usual.
    size: f32,
}

impl Pattern {
    fn new(look: &SurfaceLook) -> Self {
        Self {
            color: look
                .color
                .unwrap_or_else(|| default_color(look.look))
                .map(|c| c.clamp(0.0, 1.0)),
            wear: look.wear.clamp(0.0, 1.0),
            seed: look.seed.wrapping_mul(0x2545_f491) ^ 0x51ed_270b,
            size: look.size.clamp(0.25, 4.0),
        }
    }

    /// Lattice cells across a tile for features usually `meters` apart, a
    /// whole number so the tile repeats.
    pub(super) fn cells(&self, meters: f32) -> u32 {
        super::field::cells(meters * self.size)
    }

    /// Fractal noise around 0, mostly within +/-1, its broadest features
    /// `meters` apart. `layer` tells a pattern's noises apart.
    pub(super) fn noise(&self, u: f32, v: f32, meters: f32, octaves: u32, layer: u32) -> f32 {
        centered(fbm(u, v, self.cells(meters), octaves, self.seed ^ layer))
    }

    /// [`Self::noise`] with its own spacing along u and v.
    pub(super) fn streaks(
        &self,
        u: f32,
        v: f32,
        meters: [f32; 2],
        octaves: u32,
        layer: u32,
    ) -> f32 {
        let cells = meters.map(|m| self.cells(m));
        centered(fbm_stretched(u, v, cells, octaves, self.seed ^ layer))
    }

    /// Meters of relief for features usually `meters` tall.
    pub(super) fn relief(&self, meters: f32) -> f32 {
        // Large patterns stay shallow, so a tile's relief reads as texture.
        meters * self.size.min(1.0) * TILE_METERS
    }
}

// Fractal noise averages a half and strays about a quarter either way.
fn centered(noise: f32) -> f32 {
    (noise - 0.5) * 4.0
}

/// The linear albedo a look has when none is authored.
fn default_color(kind: SurfaceKind) -> [f32; 3] {
    match kind {
        SurfaceKind::Wood => [0.27, 0.15, 0.075],
        SurfaceKind::Stone => [0.33, 0.3, 0.25],
        SurfaceKind::Metal => [0.05, 0.17, 0.19],
        SurfaceKind::Fabric => [0.3, 0.08, 0.06],
        SurfaceKind::Plaster => [0.62, 0.57, 0.48],
        SurfaceKind::Brick => [0.265, 0.155, 0.12],
        SurfaceKind::Concrete => [0.35, 0.345, 0.33],
        SurfaceKind::Tile => [0.72, 0.7, 0.64],
    }
}

/// The tile of `look`, `size` texels across.
pub(super) fn surface(look: &SurfaceLook, size: u32) -> Surface {
    let p = Pattern::new(look);
    match look.look {
        SurfaceKind::Wood => wood::surface(&p, size),
        SurfaceKind::Stone => stone::surface(&p, size),
        SurfaceKind::Metal => metal::surface(&p, size),
        SurfaceKind::Fabric => fabric::surface(&p, size),
        SurfaceKind::Plaster => plaster::surface(&p, size),
        SurfaceKind::Brick => brick::surface(&p, size),
        SurfaceKind::Concrete => concrete::surface(&p, size),
        SurfaceKind::Tile => tile::surface(&p, size),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KINDS: [SurfaceKind; 8] = [
        SurfaceKind::Wood,
        SurfaceKind::Stone,
        SurfaceKind::Metal,
        SurfaceKind::Fabric,
        SurfaceKind::Plaster,
        SurfaceKind::Brick,
        SurfaceKind::Concrete,
        SurfaceKind::Tile,
    ];

    fn drawn(kind: SurfaceKind, edit: impl Fn(&mut SurfaceLook)) -> Surface {
        let mut look = SurfaceLook {
            look: kind,
            ..SurfaceLook::default()
        };
        edit(&mut look);
        surface(&look, 128)
    }

    #[test]
    fn a_new_surface_averages_to_its_color() {
        let color = [0.3, 0.2, 0.1];
        for kind in KINDS {
            let s = drawn(kind, |l| {
                l.wear = 0.0;
                l.color = Some(color);
            });
            for (c, want) in color.into_iter().enumerate() {
                let mean = s.albedo.iter().map(|a| a[c]).sum::<f32>() / s.albedo.len() as f32;
                assert!((mean - want).abs() < 0.12 * want, "{kind:?} {c}: {mean}");
            }
        }
    }

    // The step across the wrap is like the steps inside the tile, in both
    // directions and at sizes that do not divide it.
    #[test]
    fn every_look_repeats_without_a_seam() {
        for kind in KINDS {
            for size in [0.7, 1.0, 3.0] {
                let s = drawn(kind, |l| l.size = size);
                let n = s.size;
                let at = |x: usize, y: usize| s.height[y * n + x];
                let step = |k: usize, along_u: bool| -> f32 {
                    (0..n)
                        .map(|i| {
                            let j = (k + 1) % n;
                            if along_u {
                                (at(k, i) - at(j, i)).abs()
                            } else {
                                (at(i, k) - at(i, j)).abs()
                            }
                        })
                        .sum()
                };
                for along_u in [true, false] {
                    let across = step(n - 1, along_u);
                    let inside = (0..n - 1).map(|k| step(k, along_u)).fold(0.0, f32::max);
                    assert!(
                        across <= inside * 1.2,
                        "{kind:?} {size}: {across} vs {inside}"
                    );
                }
            }
        }
    }

    #[test]
    fn wear_and_the_seed_change_every_look() {
        for kind in KINDS {
            let base = drawn(kind, |_| ());
            assert_ne!(
                base.albedo,
                drawn(kind, |l| l.wear = 1.0).albedo,
                "{kind:?}"
            );
            assert_ne!(base.height, drawn(kind, |l| l.seed = 9).height, "{kind:?}");
        }
    }

    // Paint is not metal; what shows where it chips is.
    #[test]
    fn only_worn_metal_shows_bare_metal() {
        let bare = |kind, wear| {
            let s = drawn(kind, |l| l.wear = wear);
            s.shine.iter().filter(|[_, metal]| *metal > 0.5).count()
        };
        assert_eq!(bare(SurfaceKind::Metal, 0.0), 0);
        assert!(bare(SurfaceKind::Metal, 0.8) > 0);
        assert_eq!(bare(SurfaceKind::Stone, 0.8), 0);
    }
}
