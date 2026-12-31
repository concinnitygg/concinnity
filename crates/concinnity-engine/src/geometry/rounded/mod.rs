// The box and cylinder with their edges rounded. The round takes material away
// inside the bounds of the sharp shape.

mod cuboid;
mod cylinder;

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::f32::consts::FRAC_PI_2;

use concinnity_core::math::{SaturatingFrom, sin};

use super::Vert;

pub(super) use cuboid::build_rounded_box;
pub(super) use cylinder::build_rounded_cylinder;

const MAX_STEPS: u32 = 8;

// A quarter circle from one flat face to the next.
struct Round {
    radius: f32,
    steps: usize,
    // The sine at each step; read backward, the cosine.
    sines: Vec<f32>,
}

impl Round {
    fn new(radius: f32, steps: u32) -> Self {
        let steps = steps.clamp(1, MAX_STEPS) as usize;
        let sines = (0..=steps)
            .map(|step| sin(step as f32 / steps as f32 * FRAC_PI_2))
            .collect();
        Self {
            radius,
            steps,
            sines,
        }
    }
}

// Collects triangles, sharing the vertices they have in common.
#[derive(Default)]
struct Triangles {
    vertices: Vec<Vert>,
    indices: Vec<u16>,
    seen: BTreeMap<[u32; 8], u16>,
}

impl Triangles {
    // Add a triangle, counterclockwise from outside. One with two corners in
    // the same place, where a flat face has no width left, is left out.
    #[expect(clippy::float_cmp, reason = "only corners at one position meet")]
    fn add(&mut self, corners: [Vert; 3]) {
        let [a, b, c] = corners.map(|v| v.0);
        if a == b || b == c || c == a {
            return;
        }
        for vertex in corners {
            let ([x, y, z], [nx, ny, nz], _, [u, v]) = vertex;
            let next = u16::saturating_from(self.vertices.len());
            let key = [x, y, z, nx, ny, nz, u, v].map(f32::to_bits);
            let index = *self.seen.entry(key).or_insert(next);
            if index == next {
                self.vertices.push(vertex);
            }
            self.indices.push(index);
        }
    }

    fn quad(&mut self, [a, b, c, d]: [Vert; 4]) {
        self.add([a, b, c]);
        self.add([c, d, a]);
    }

    fn finish(self) -> (Vec<Vert>, Vec<u16>) {
        (self.vertices, self.indices)
    }
}
