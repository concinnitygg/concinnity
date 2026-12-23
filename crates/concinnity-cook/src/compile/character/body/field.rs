// A part's surface: its shapes melted into one distance field.

use concinnity_core::math::vec3::{normalize_or, scale, sub};

use super::binding::Weights;
use super::shape::{Sample, Shape};

// The distance the slope of the field is measured over, in cells.
const SLOPE_STEP: f32 = 0.25;
// Steps that carry a rough surface point onto the surface.
const SETTLE_STEPS: usize = 4;

// A shape, with its mirror image when it has one.
pub(super) struct Blended {
    pub shape: Shape,
    pub mirrored: Option<Shape>,
}

pub(super) struct Field {
    pub shapes: Vec<Blended>,
    pub blend: f32,
    pub cell: f32,
}

impl Field {
    // The box the surface lies in.
    pub(super) fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for shape in self.shapes.iter().flat_map(Blended::each) {
            let (low, high) = shape.bounds();
            for k in 0..3 {
                // Blending bulges a surface by less than twice its reach.
                min[k] = min[k].min(low[k] - 2.0 * self.blend);
                max[k] = max[k].max(high[k] + 2.0 * self.blend);
            }
        }
        (min, max)
    }

    pub(super) fn distance(&self, p: [f32; 3]) -> f32 {
        let mut distance = f32::INFINITY;
        for blended in &self.shapes {
            // Both sides of a mirrored shape join each other first, so that
            // the result is the same on either side.
            let mut own = f32::INFINITY;
            for shape in blended.each() {
                // Too far to show through what is already there. The margin
                // covers the slack in a stretched shape's distance.
                if shape.distance_to_bounds(p) > distance + 2.0 * self.blend {
                    continue;
                }
                own = blend(own, shape.sample(p).distance, self.blend);
            }
            distance = blend(distance, own, self.blend);
        }
        distance
    }

    // The way out of the surface at `p`, as long as the field is steep there.
    fn slope(&self, p: [f32; 3]) -> [f32; 3] {
        let step = self.cell * SLOPE_STEP;
        std::array::from_fn(|k| {
            let (mut low, mut high) = (p, p);
            low[k] -= step;
            high[k] += step;
            (self.distance(high) - self.distance(low)) / (2.0 * step)
        })
    }

    // The point of the surface near `p`, and its normal.
    pub(super) fn settle(&self, start: [f32; 3]) -> ([f32; 3], [f32; 3]) {
        let mut p = start;
        for _ in 0..SETTLE_STEPS {
            let slope = self.slope(p);
            let steepness = slope.iter().map(|v| v * v).sum::<f32>().max(0.25);
            let next = sub(p, scale(slope, self.distance(p) / steepness));
            // Stay in the neighborhood: a crease can throw a step far off.
            p = std::array::from_fn(|k| next[k].clamp(start[k] - self.cell, start[k] + self.cell));
        }
        (p, normalize_or(self.slope(p), 1e-6, [0.0, 1.0, 0.0]))
    }

    // The share each of `joints` has of the surface at `p`.
    pub(super) fn weights(&self, p: [f32; 3], joints: usize) -> Weights {
        let mut weights = vec![0.0; joints];
        let mut nearest: Option<Sample> = None;
        for shape in self.shapes.iter().flat_map(Blended::each) {
            let sample = shape.sample(p);
            let amount = nearest.map_or(1.0, |so_far| {
                // Joints share a wider band than the surfaces blend over, so
                // that the skin between two limbs stretches instead of folding.
                let reach = self
                    .blend
                    .max(0.5 * so_far.radius.min(sample.radius))
                    .max(1e-6);
                (0.5 + 0.5 * (so_far.distance - sample.distance) / reach).clamp(0.0, 1.0)
            });
            if amount > 0.0 {
                shape.binding.mix(p, sample.radius, amount, &mut weights);
            }
            if nearest.is_none_or(|so_far| sample.distance < so_far.distance) {
                nearest = Some(sample);
            }
        }
        weights
    }
}

impl Blended {
    fn each(&self) -> impl Iterator<Item = &Shape> {
        std::iter::once(&self.shape).chain(&self.mirrored)
    }
}

// The nearer of two surfaces, rounded over where they pass within `reach`.
fn blend(a: f32, b: f32, reach: f32) -> f32 {
    let near = a.min(b);
    if reach <= 0.0 || !(a.is_finite() && b.is_finite()) {
        return near;
    }
    let overlap = (reach - (a - b).abs()).max(0.0);
    near - overlap * overlap / (4.0 * reach)
}
