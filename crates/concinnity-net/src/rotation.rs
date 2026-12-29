use concinnity_core::math::{SaturatingFrom, narrow_f32};
use serde::{Deserialize, Serialize};

use crate::thing::InvalidThing;

// The largest of a unit quaternion's four parts is left out, since the other
// three give it. None of those can pass 1/sqrt(2), so 12 bits cover that range.
const PART_BITS: usize = 12;
const PART_MAX: f64 = 2047.0;
const PART_RANGE: f64 = std::f64::consts::FRAC_1_SQRT_2;

// A quaternion shorter than this has no direction worth keeping.
const LEAST_LENGTH: f64 = 0.001;

// Rounding moves a rotation by at most this, as a distance between quaternions.
const NEAR: f64 = 2.0 * PART_RANGE / PART_MAX;

/// A unit rotation in 5 bytes, within 0.08 degrees.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "[u8; 5]", into = "[u8; 5]")]
pub(crate) struct Rotation([u8; 5]);

impl Rotation {
    /// Takes a quaternion of any length but zero.
    pub(crate) fn new(quat: [f32; 4]) -> Result<Self, InvalidThing> {
        let quat = unit(quat).ok_or(InvalidThing::Rotation)?;
        let mut largest = 0;
        for i in 1..4 {
            if quat[i].abs() > quat[largest].abs() {
                largest = i;
            }
        }
        // A quaternion and its negative are the same rotation.
        let sign = quat[largest].signum();
        let mut bits = u64::saturating_from(largest);
        for i in (0..4).filter(|&i| i != largest) {
            let part = (quat[i] * sign / PART_RANGE * PART_MAX).round();
            let part = part.clamp(-PART_MAX, PART_MAX) + PART_MAX;
            bits = bits << PART_BITS | u64::saturating_from(part);
        }
        // Lowest byte first. The 38 bits leave the other three empty.
        let mut bytes = [0; 5];
        for (byte, value) in bytes.iter_mut().zip(bits.to_le_bytes()) {
            *byte = value;
        }
        Ok(Self(bytes))
    }

    /// The unit quaternion, as `[x, y, z, w]`.
    pub(crate) fn quat(self) -> [f32; 4] {
        self.wide().map(narrow_f32)
    }

    /// Whether `quat` is the same rotation, as far as this can tell.
    pub(crate) fn is_near(self, quat: [f32; 4]) -> bool {
        let ours = self.wide();
        unit(quat).is_some_and(|quat| {
            let off = |sign: f64| -> f64 {
                let parts = ours.iter().zip(quat);
                parts.map(|(a, b)| (a - b * sign).powi(2)).sum()
            };
            off(1.0).min(off(-1.0)) <= NEAR * NEAR
        })
    }

    fn wide(self) -> [f64; 4] {
        let bytes = self.0.iter().rev();
        let mut bits = bytes.fold(0, |bits, byte| bits << 8 | u64::from(*byte));
        let largest = usize::saturating_from(bits >> (3 * PART_BITS));
        let mut quat = [0.0; 4];
        let mut kept = 0.0;
        for i in (0..4).rev().filter(|&i| i != largest) {
            let part = f64::from(u32::saturating_from(bits & ((1 << PART_BITS) - 1)));
            quat[i] = (part - PART_MAX) / PART_MAX * PART_RANGE;
            kept += quat[i] * quat[i];
            bits >>= PART_BITS;
        }
        if let Some(part) = quat.get_mut(largest) {
            *part = (1.0 - kept).max(0.0).sqrt();
        }
        quat
    }
}

impl Default for Rotation {
    fn default() -> Self {
        Self::new([0.0, 0.0, 0.0, 1.0]).unwrap_or(Self([0; 5]))
    }
}

impl From<Rotation> for [u8; 5] {
    fn from(rotation: Rotation) -> Self {
        rotation.0
    }
}

impl TryFrom<[u8; 5]> for Rotation {
    type Error = InvalidThing;

    fn try_from(bytes: [u8; 5]) -> Result<Self, InvalidThing> {
        let rotation = Self(bytes);
        // Longer than a unit when the kept parts leave no room for the last.
        let length: f64 = rotation.wide().iter().map(|x| x * x).sum();
        let has_spare_bits = bytes[4] >> (3 * PART_BITS + 2 - 32) != 0;
        if has_spare_bits || length > 1.0 + 1e-9 {
            return Err(InvalidThing::Rotation);
        }
        Ok(rotation)
    }
}

/// The unit quaternion `t` of the way from one to another, the short way round.
pub(crate) fn turn(from: [f32; 4], to: [f32; 4], t: f32) -> [f32; 4] {
    let t = f64::from(t);
    let dot: f64 = from
        .iter()
        .zip(to)
        .map(|(a, b)| f64::from(*a) * f64::from(b))
        .sum();
    let angle = dot.abs().min(1.0).acos();
    // So close that the sines below would divide zero by zero.
    let (a, b) = if angle < 1e-4 {
        (1.0 - t, t)
    } else {
        (((1.0 - t) * angle).sin(), (t * angle).sin())
    };
    let b = b * dot.signum();
    let mixed = std::array::from_fn(|i| narrow_f32(a * f64::from(from[i]) + b * f64::from(to[i])));
    // Never fails: at most a quarter turn apart, the two cannot cancel out.
    unit(mixed).map_or(from, |quat| quat.map(narrow_f32))
}

// `None` for a quaternion with no length, or one that is not finite.
fn unit(quat: [f32; 4]) -> Option<[f64; 4]> {
    let quat = quat.map(f64::from);
    let length = quat.iter().map(|x| x * x).sum::<f64>().sqrt();
    (length.is_finite() && length >= LEAST_LENGTH).then(|| quat.map(|x| x / length))
}

#[cfg(test)]
mod tests {
    use concinnity_core::math::{quat_from_axis_angle, quat_from_euler_yxz_deg};

    use super::*;

    fn degrees_between(a: [f32; 4], b: [f32; 4]) -> f64 {
        let off = |sign: f32| -> f64 {
            let parts = a.iter().zip(b);
            parts.map(|(a, b)| f64::from(a - b * sign).powi(2)).sum()
        };
        2.0 * off(1.0).min(off(-1.0)).sqrt().to_degrees()
    }

    #[test]
    fn a_rotation_keeps_its_precision_whatever_its_sign_or_length() {
        for step in 0..500_u16 {
            let step = f32::from(step);
            let quat = quat_from_euler_yxz_deg([step * 7.3, step * 31.7, step * 3.1]);
            let rotation = Rotation::new(quat).unwrap();
            let off = degrees_between(quat, rotation.quat());
            assert!(off < 0.08, "{off} degrees off at {quat:?}");
            assert_eq!(Rotation::new(quat.map(|x| x * -3.0)), Ok(rotation));
            assert!(rotation.is_near(quat.map(|x| -x)));
            assert_eq!(Rotation::try_from(rotation.0), Ok(rotation));
        }
    }

    #[test]
    fn what_is_not_a_rotation_is_refused() {
        for bad in [0.0, f32::NAN, f32::INFINITY] {
            assert_eq!(
                Rotation::new([bad; 4]),
                Err(InvalidThing::Rotation),
                "{bad}"
            );
        }
        assert_eq!(Rotation::new([f32::MAX; 4]), Rotation::new([1.0; 4]));
        // Kept parts too long for a unit rotation, and bits never used.
        for bad in [[0; 5], [0xfe, 0xef, 0xff, 0xfe, 0x0f], [255; 5]] {
            assert_eq!(Rotation::try_from(bad), Err(InvalidThing::Rotation));
        }
    }

    #[test]
    fn a_turn_takes_the_short_way_at_an_even_pace() {
        let about_x = |degrees: f32| quat_from_axis_angle([1.0, 0.0, 0.0], degrees.to_radians());
        // From 170 to 190 degrees, and between two signs of one rotation.
        let to = about_x(190.0);
        for to in [to, to.map(|x| -x)] {
            let off = degrees_between(turn(about_x(170.0), to, 0.25), about_x(175.0));
            assert!(off < 0.001, "{off}");
        }
        let half = turn(about_x(0.0), about_x(180.0), 0.5);
        assert!(
            degrees_between(half, about_x(90.0)).min(degrees_between(half, about_x(-90.0))) < 0.001
        );
        let same = turn(to, to.map(|x| -x), 0.5);
        assert!(degrees_between(same, to) < 0.001);
    }
}
