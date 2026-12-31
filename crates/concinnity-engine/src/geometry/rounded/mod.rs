// The box, cylinder and extrusion with their edges rounded. The round takes
// material away inside the bounds of the sharp shape.

mod cuboid;
mod cylinder;
mod extrude;

use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::f32::consts::FRAC_PI_2;

use concinnity_core::math::{SaturatingFrom, sin};

use super::Vert;

pub(super) use cuboid::build_rounded_box;
pub(super) use cylinder::build_rounded_cylinder;
pub(super) use extrude::build_rounded_extrude;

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

#[derive(Clone, Copy)]
enum Surface {
    Cap,
    Side,
}

// A level line around an upright shape, on one of its two rounded rims.
struct Ring {
    // 1 at the top end of the shape, -1 at the bottom.
    end: f32,
    // How far in from the side it lies.
    inset: f32,
    y: f32,
    // The normal's parts away from the side and up.
    normal: [f32; 2],
    surface: Surface,
    // Where the texture is with the round laid out flat: an inset on a cap, a
    // height on the side.
    laid_out: f32,
}

impl Round {
    // The rings from the flat of the top cap to that of the bottom one, in the
    // three bands that each have a texture: the cap, the side, the other cap.
    fn rings(&self, half_height: f32) -> [Vec<Ring>; 3] {
        // The caps' texture reaches to the middle of the round, or just past it.
        let join = self.steps.div_ceil(2);
        let cap = |end: f32| (0..=join).map(move |s| self.ring(s, Surface::Cap, end, half_height));
        let side = |end: f32| {
            (join..=self.steps).map(move |s| self.ring(s, Surface::Side, end, half_height))
        };
        [
            cap(1.0).collect(),
            side(1.0).chain(side(-1.0).rev()).collect(),
            cap(-1.0).rev().collect(),
        ]
    }

    // The ring `step` steps from the cap toward the side.
    fn ring(&self, step: usize, surface: Surface, end: f32, half_height: f32) -> Ring {
        let (out, rise) = (self.sines[step], self.sines[self.steps - step]);
        let core_height = half_height - self.radius;
        // Exact on the cap, whatever the sum would round to.
        let y = if step == 0 {
            half_height
        } else {
            core_height + self.radius * rise
        };
        let curve = |steps: usize| self.radius * FRAC_PI_2 * steps as f32 / self.steps as f32;
        Ring {
            end,
            inset: self.radius * (1.0 - out),
            // Adding zero turns a negative zero positive.
            y: end * y + 0.0,
            normal: [out, end * rise + 0.0],
            surface,
            laid_out: match surface {
                Surface::Cap => self.radius - curve(step),
                Surface::Side => end * (core_height + curve(self.steps - step)),
            },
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
