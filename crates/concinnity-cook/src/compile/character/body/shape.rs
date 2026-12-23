// One authored shape as a distance field: a run of round cones, squashed along
// the axes, and the joints it hands its surface to.

use concinnity_core::math::vec3::{add, dot, length, lerp, scale, sub};
use concinnity_core::math::{self, narrow_f32};
use concinnity_engine::components::BodyShape;

use super::binding::Binding;

// Straight pieces a curved run is cut into between two of its points.
const CURVE_STEPS: u16 = 6;
// The least a stretch may be, and the shortest distance with a direction.
const MIN_SIZE: f32 = 1e-4;

// A sphere sweeping from `a` to `b` while its radius changes.
struct Cone {
    a: [f32; 3],
    b: [f32; 3],
    ra: f32,
    rb: f32,
}

// What a shape is at a point: the distance to its surface, negative inside,
// and its radius where it is nearest.
#[derive(Clone, Copy)]
pub(super) struct Sample {
    pub distance: f32,
    pub radius: f32,
}

pub(super) struct Shape {
    // In the shape's stretched space, where every cross-section is round.
    cones: Vec<Cone>,
    inverse_stretch: [f32; 3],
    min: [f32; 3],
    max: [f32; 3],
    pub binding: Binding,
}

impl Shape {
    // `binding` has to come from the shape's own joints.
    pub(super) fn new(shape: &BodyShape, binding: Binding) -> Result<Self, String> {
        let points = &shape.points;
        if points.is_empty() {
            return Err("`points` is empty".to_string());
        }
        if shape.radii.len() != 1 && shape.radii.len() != points.len() {
            return Err(format!(
                "`radii` has {} entries for {} points; give one for each, or a single one",
                shape.radii.len(),
                points.len()
            ));
        }
        let finite = points.iter().flatten().all(|v| v.is_finite());
        if !finite || !shape.radii.iter().all(|r| r.is_finite() && *r > 0.0) {
            return Err("`points` must be finite, and `radii` above 0".to_string());
        }
        if !shape
            .stretch
            .iter()
            .all(|s| s.is_finite() && *s >= MIN_SIZE)
        {
            return Err(format!("`stretch` must be {MIN_SIZE} or more"));
        }
        let inverse_stretch = shape.stretch.map(|s| 1.0 / s);
        let radius = |i: usize| shape.radii.get(i).copied().unwrap_or(shape.radii[0]);
        let run: Vec<_> = (0..points.len()).map(|i| (points[i], radius(i))).collect();
        let run = curve(&run);

        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for (p, r) in &run {
            for k in 0..3 {
                min[k] = min[k].min(p[k] - r * shape.stretch[k]);
                max[k] = max[k].max(p[k] + r * shape.stretch[k]);
            }
        }
        let place = |p: [f32; 3]| hadamard(p, inverse_stretch);
        let cone = |a: &([f32; 3], f32), b: &([f32; 3], f32)| Cone {
            a: place(a.0),
            b: place(b.0),
            ra: a.1,
            rb: b.1,
        };
        let cones = if let [only] = run.as_slice() {
            vec![cone(only, only)]
        } else {
            run.windows(2).map(|w| cone(&w[0], &w[1])).collect()
        };
        Ok(Self {
            cones,
            inverse_stretch,
            min,
            max,
            binding,
        })
    }

    pub(super) fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        (self.min, self.max)
    }

    // No more than the distance from `p` to the shape.
    pub(super) fn distance_to_bounds(&self, p: [f32; 3]) -> f32 {
        length(std::array::from_fn(|k| {
            (self.min[k] - p[k]).max(p[k] - self.max[k]).max(0.0)
        }))
    }

    pub(super) fn sample(&self, p: [f32; 3]) -> Sample {
        let q = hadamard(p, self.inverse_stretch);
        let mut nearest = Sample {
            distance: f32::INFINITY,
            radius: MIN_SIZE,
        };
        for cone in &self.cones {
            let sample = cone.sample(q, self.inverse_stretch);
            if sample.distance < nearest.distance {
                nearest = sample;
            }
        }
        nearest
    }
}

impl Cone {
    fn sample(&self, p: [f32; 3], inverse_stretch: [f32; 3]) -> Sample {
        let axis = sub(self.b, self.a);
        let len = length(axis);
        let taper = self.ra - self.rb;
        // Where one end's sphere holds the other's, that sphere is the shape.
        let t = if len <= taper.abs() + f32::EPSILON {
            if taper >= 0.0 { 0.0 } else { 1.0 }
        } else {
            let to = sub(p, self.a);
            let along = dot(to, axis) / len;
            let across = math::sqrt((dot(to, to) - along * along).max(0.0));
            // The surface leans by the taper, so the sphere that touches it
            // nearest `p` sits that much farther along.
            let sin = taper / len;
            let cos = math::sqrt(1.0 - sin * sin);
            ((along - across * sin / cos) / len).clamp(0.0, 1.0)
        };
        let radius = math::lerp(self.ra, self.rb, t);
        let out = sub(p, lerp(self.a, self.b, t));
        let reach = length(out);
        // Undo the stretch: how fast the field grows along its own gradient
        // turns its value back into a length.
        let growth = if reach > MIN_SIZE {
            length(hadamard(scale(out, 1.0 / reach), inverse_stretch))
        } else {
            inverse_stretch.into_iter().fold(0.0, f32::max)
        };
        Sample {
            distance: (reach - radius) / growth,
            radius: radius / growth,
        }
    }
}

fn hadamard(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2]]
}

// `run` bent into a smooth curve through its points. One or two are straight.
fn curve(run: &[([f32; 3], f32)]) -> Vec<([f32; 3], f32)> {
    if run.len() < 3 {
        return run.to_vec();
    }
    let last = run.len() - 1;
    // Past an end the run goes on as it was going.
    let beyond = |end: ([f32; 3], f32), before: ([f32; 3], f32)| {
        (sub(scale(end.0, 2.0), before.0), 2.0 * end.1 - before.1)
    };
    let mut out = Vec::with_capacity(last * usize::from(CURVE_STEPS) + 1);
    for i in 0..last {
        let (from, to) = (run[i], run[i + 1]);
        let before = if i == 0 { beyond(from, to) } else { run[i - 1] };
        let after = if i + 1 == last {
            beyond(to, from)
        } else {
            run[i + 2]
        };
        for step in 0..CURVE_STEPS {
            let t = f32::from(step) / f32::from(CURVE_STEPS);
            let w = catmull_rom(t);
            let point = [before, from, to, after]
                .iter()
                .zip(w)
                .fold([0.0; 3], |sum, (k, w)| add(sum, scale(k.0, w)));
            let radius = before.1 * w[0] + from.1 * w[1] + to.1 * w[2] + after.1 * w[3];
            // The curve may overshoot, which for a radius would pinch or bulge.
            let radius = radius.clamp(from.1.min(to.1), from.1.max(to.1));
            out.push((point, radius));
        }
    }
    out.push(run[last]);
    out
}

fn catmull_rom(t: f32) -> [f32; 4] {
    let t = f64::from(t);
    let (t2, t3) = (t * t, t * t * t);
    [
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        0.5 * (t3 - t2),
    ]
    .map(narrow_f32)
}
