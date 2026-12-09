//! One glTF animation sampler, evaluated under its own interpolation mode and
//! resampled onto keys the runtime's linear playback reproduces.

use concinnity_core::math::{Quat, quat_normalize};
use concinnity_engine::transform::quat_slerp;
use gltf::animation::Interpolation;

// Seconds before a STEP key at which the held value is keyed again, so linear
// playback jumps at the key instead of drifting toward it.
const STEP_EDGE: f32 = 1.0e-4;

// Longest gap, in seconds, between the keys a CUBICSPLINE segment is cut into.
const CUBIC_KEY_SPACING: f32 = 1.0 / 60.0;

// A sampler's keys. Each value is `width` floats; a CUBICSPLINE key stores an
// in-tangent, a value and an out-tangent.
pub(super) struct Curve {
    times: Vec<f32>,
    values: Vec<f32>,
    width: usize,
    interpolation: Interpolation,
    // The values are quaternions, which interpolate on the sphere.
    rotation: bool,
}

impl Curve {
    // `None` when the keys are empty, out of order, or disagree in number with
    // the values.
    pub(super) fn new(
        times: Vec<f32>,
        values: Vec<f32>,
        width: usize,
        interpolation: Interpolation,
    ) -> Option<Self> {
        let per_key = match interpolation {
            Interpolation::CubicSpline => 3,
            Interpolation::Linear | Interpolation::Step => 1,
        };
        let usable = width > 0
            && !times.is_empty()
            && times.iter().all(|t| t.is_finite())
            && times.is_sorted()
            && values.len() == times.len() * width * per_key;
        usable.then_some(Self {
            times,
            values,
            width,
            interpolation,
            rotation: false,
        })
    }

    // As `new`, for quaternion values.
    pub(super) fn rotation(
        times: Vec<f32>,
        values: Vec<f32>,
        interpolation: Interpolation,
    ) -> Option<Self> {
        Some(Self {
            rotation: true,
            ..Self::new(times, values, 4, interpolation)?
        })
    }

    // Value `part` of key `i`: the in-tangent, value and out-tangent of a
    // CUBICSPLINE key are parts 0, 1 and 2.
    fn part(&self, i: usize, part: usize) -> &[f32] {
        let start = (i * 3 + part) * self.width;
        &self.values[start..start + self.width]
    }

    fn value(&self, i: usize) -> &[f32] {
        match self.interpolation {
            Interpolation::CubicSpline => self.part(i, 1),
            Interpolation::Linear | Interpolation::Step => {
                &self.values[i * self.width..(i + 1) * self.width]
            }
        }
    }

    // The times at which linear playback needs a key to follow the curve.
    pub(super) fn key_times(&self) -> Vec<f32> {
        let mut out = vec![self.times[0]];
        for i in 1..self.times.len() {
            let (a, b) = (self.times[i - 1], self.times[i]);
            match self.interpolation {
                Interpolation::Linear => {}
                Interpolation::Step => {
                    if self.value(i - 1) != self.value(i) {
                        let edge = (b - STEP_EDGE).max(f32::midpoint(a, b));
                        out.push(edge.min(b.next_down()));
                    }
                }
                Interpolation::CubicSpline => {
                    let mut k = 1u16;
                    loop {
                        let t = a + f32::from(k) * CUBIC_KEY_SPACING;
                        // Leave no sliver of a segment before the next key.
                        if t >= b - 0.5 * CUBIC_KEY_SPACING || k == u16::MAX {
                            break;
                        }
                        out.push(t);
                        k += 1;
                    }
                }
            }
            out.push(b);
        }
        out
    }

    // The curve at time `t`, held at its end values outside its keys.
    pub(super) fn sample(&self, t: f32) -> Vec<f32> {
        let after = self.times.partition_point(|&k| k <= t);
        if after == 0 {
            return self.value(0).to_vec();
        }
        let i = after - 1;
        if after == self.times.len() {
            return self.value(i).to_vec();
        }
        let span = self.times[after] - self.times[i];
        let f = (t - self.times[i]) / span;
        match self.interpolation {
            Interpolation::Step => self.value(i).to_vec(),
            Interpolation::Linear => self.linear(i, f),
            Interpolation::CubicSpline => self.cubic(i, f, span),
        }
    }

    fn linear(&self, i: usize, f: f32) -> Vec<f32> {
        let (a, b) = (self.value(i), self.value(i + 1));
        if self.rotation {
            return quat_slerp(quat(a), quat(b), f).to_vec();
        }
        a.iter().zip(b).map(|(a, b)| a + (b - a) * f).collect()
    }

    // The Hermite segment after key `i`, `f` of the way along its `span`
    // seconds.
    fn cubic(&self, i: usize, f: f32, span: f32) -> Vec<f32> {
        let (f2, f3) = (f * f, f * f * f);
        let (from, to) = (self.part(i, 1), self.part(i + 1, 1));
        let (leaving, arriving) = (self.part(i, 2), self.part(i + 1, 0));
        let out: Vec<f32> = (0..self.width)
            .map(|c| {
                (2.0 * f3 - 3.0 * f2 + 1.0) * from[c]
                    + span * (f3 - 2.0 * f2 + f) * leaving[c]
                    + (3.0 * f2 - 2.0 * f3) * to[c]
                    + span * (f3 - f2) * arriving[c]
            })
            .collect();
        if self.rotation {
            return quat_normalize(quat(&out)).to_vec();
        }
        out
    }
}

// The first four floats of `v` as a quaternion.
pub(super) fn quat(v: &[f32]) -> Quat {
    v.first_chunk().copied().unwrap_or([0.0, 0.0, 0.0, 1.0])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar(times: &[f32], values: &[f32], interpolation: Interpolation) -> Curve {
        Curve::new(times.to_vec(), values.to_vec(), 1, interpolation).expect("usable curve")
    }

    #[test]
    fn a_linear_curve_keeps_its_keys_and_interpolates_between_them() {
        let c = scalar(&[0.5, 1.0], &[2.0, 4.0], Interpolation::Linear);
        assert_eq!(c.key_times(), [0.5, 1.0]);
        assert_eq!(c.sample(0.75), [3.0]);
        // Outside the keys the end values hold.
        assert_eq!(c.sample(0.0), [2.0]);
        assert_eq!(c.sample(9.0), [4.0]);
    }

    #[test]
    fn a_step_curve_is_keyed_just_before_each_change() {
        let c = scalar(&[0.0, 1.0, 2.0], &[5.0, 7.0, 7.0], Interpolation::Step);
        let times = c.key_times();
        // The second gap changes nothing, so it needs no extra key.
        assert_eq!(times.len(), 4);
        assert!(times[1] < 1.0 && times[1] > 0.999);
        assert_eq!(c.sample(times[1]), [5.0]);
        assert_eq!(c.sample(1.0), [7.0]);
    }

    #[test]
    fn a_step_key_too_late_for_the_edge_offset_still_gets_a_distinct_key() {
        let c = scalar(&[0.0, 8192.0], &[0.0, 1.0], Interpolation::Step);
        let times = c.key_times();
        assert!(times[1] < times[2]);
        assert_eq!(c.sample(times[1]), [0.0]);
    }

    #[test]
    fn a_cubic_curve_follows_its_tangents() {
        // Flat tangents ease in and out; the midpoint is exact by symmetry.
        let eased = scalar(
            &[0.0, 1.0],
            &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            Interpolation::CubicSpline,
        );
        assert!((eased.sample(0.5)[0] - 0.5).abs() < 1e-6);
        assert!((eased.sample(0.25)[0] - 0.15625).abs() < 1e-6);
        // Tangents are per second, so they scale by the two second span.
        let pushed = scalar(
            &[0.0, 2.0],
            &[0.0, 0.0, 4.0, 0.0, 0.0, 0.0],
            Interpolation::CubicSpline,
        );
        assert!((pushed.sample(1.0)[0] - 1.0).abs() < 1e-6);

        let times = eased.key_times();
        assert_eq!((times[0], times[times.len() - 1]), (0.0, 1.0));
        assert!(times.windows(2).all(|w| w[1] > w[0] && w[1] - w[0] < 0.026));
    }

    #[test]
    fn rotations_interpolate_along_the_shorter_arc_at_unit_length() {
        let half = std::f32::consts::FRAC_1_SQRT_2;
        // Identity to a quarter turn about Z, written with the sign flipped.
        let values = vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -half, -half];
        let c = Curve::rotation(vec![0.0, 1.0], values, Interpolation::Linear).expect("curve");
        let q = c.sample(0.5);
        let eighth = std::f32::consts::FRAC_PI_8;
        assert!((q[2] - eighth.sin()).abs() < 1e-5 && (q[3] - eighth.cos()).abs() < 1e-5);

        let mut cubic = vec![0.0; 24];
        cubic[7] = 1.0;
        cubic[18] = half;
        cubic[19] = half;
        let c = Curve::rotation(vec![0.0, 1.0], cubic, Interpolation::CubicSpline).expect("curve");
        let len: f32 = c.sample(0.3).iter().map(|x| x * x).sum();
        assert!((len - 1.0).abs() < 1e-5);
    }

    #[test]
    fn unusable_keys_make_no_curve() {
        let make = |times: &[f32], values: &[f32], mode| {
            Curve::new(times.to_vec(), values.to_vec(), 1, mode)
        };
        assert!(make(&[], &[], Interpolation::Linear).is_none());
        assert!(make(&[1.0, 0.0], &[0.0, 0.0], Interpolation::Linear).is_none());
        assert!(make(&[0.0, f32::NAN], &[0.0, 0.0], Interpolation::Linear).is_none());
        assert!(make(&[0.0, 1.0], &[0.0], Interpolation::Step).is_none());
        assert!(make(&[0.0, 1.0], &[0.0, 0.0], Interpolation::CubicSpline).is_none());
    }
}
