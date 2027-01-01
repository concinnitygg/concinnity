// The box, cylinder and extrusion with their edges rounded. The round takes
// material away inside the bounds of the sharp shape.

mod cuboid;
mod cylinder;
mod extrude;

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use core::f32::consts::FRAC_PI_2;

use concinnity_core::math::{SaturatingFrom, sin};

use super::Vert;

pub(super) use cuboid::build_rounded_box;
pub(super) use cylinder::build_rounded_cylinder;
pub(super) use extrude::build_rounded_extrude;

const MAX_STEPS: u32 = 8;

// Whether the flat face with these corners keeps the edges around it sharp.
pub(super) type KeepsSharp<'a> = &'a dyn Fn(&[[f32; 3]]) -> bool;

/// The number of faces across a rounded edge that `edge_segments` asks for.
pub fn edge_steps(edge_segments: u32) -> usize {
    edge_segments.clamp(1, MAX_STEPS) as usize
}

// A quarter circle from one flat face to the next.
struct Round {
    radius: f32,
    steps: usize,
    // The sine at each step; read backward, the cosine.
    sines: Vec<f32>,
}

impl Round {
    fn new(radius: f32, steps: u32) -> Self {
        let steps = edge_steps(steps);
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

// The two ends of an upright shape.
#[derive(Clone, Copy)]
struct Ends {
    half_height: f32,
    // Whether the top and the bottom keep a sharp rim.
    sharp: [bool; 2],
}

impl Ends {
    fn is_sharp(self, end: f32) -> bool {
        self.sharp[usize::from(end < 0.0)]
    }

    // The largest round the height has room for.
    fn room(self) -> f32 {
        let rounds = self.sharp.iter().filter(|&&sharp| !sharp).count();
        2.0 * self.half_height / rounds as f32
    }

    // The sharp rim of an end.
    fn sharp_ring(self, surface: Surface, end: f32) -> Ring {
        let y = end * self.half_height;
        let (normal, laid_out) = match surface {
            Surface::Cap => ([0.0, end], 0.0),
            Surface::Side => ([1.0, 0.0], y),
        };
        Ring {
            end,
            inset: 0.0,
            y,
            normal,
            surface,
            laid_out,
        }
    }
}

impl Round {
    // The rings from the flat of the top cap to that of the bottom one, in the
    // three bands that each have a texture: the cap, the side, the other cap.
    fn rings(&self, ends: Ends) -> [Vec<Ring>; 3] {
        // The caps' texture reaches to the middle of the round, or just past it.
        let join = self.steps.div_ceil(2);
        let rim = |surface: Surface, end: f32| -> Vec<Ring> {
            if ends.is_sharp(end) {
                return vec![ends.sharp_ring(surface, end)];
            }
            let steps = match surface {
                Surface::Cap => 0..=join,
                Surface::Side => join..=self.steps,
            };
            steps
                .map(|s| self.ring(s, surface, end, ends.half_height))
                .collect()
        };
        let [cap, mut side] = [Surface::Cap, Surface::Side].map(|surface| rim(surface, 1.0));
        let [mut bottom, lower] = [Surface::Cap, Surface::Side].map(|surface| rim(surface, -1.0));
        side.extend(lower.into_iter().rev());
        bottom.reverse();
        [cap, side, bottom]
    }

    // The ring around the flat of a cap.
    fn flat(&self, end: f32, ends: Ends) -> Ring {
        if ends.is_sharp(end) {
            ends.sharp_ring(Surface::Cap, end)
        } else {
            self.ring(0, Surface::Cap, end, ends.half_height)
        }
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
