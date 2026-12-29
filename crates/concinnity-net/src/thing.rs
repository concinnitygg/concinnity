use concinnity_core::math::{SaturatingFrom, narrow_f32};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// How many things one world can hold.
pub const MAX_THINGS: usize = 4096;

/// The most bytes one thing can carry.
pub const MAX_THING_BYTES: usize = 256;

/// How far from the origin a thing can be on each axis, in meters.
pub const MAX_DISTANCE: f32 = 1_000_000.0;

/// How fast a thing can move along each axis, in meters a second.
pub const MAX_SPEED: f32 = 10_000.0;

// Steps to a meter, and to a meter a second.
const POSITION_STEPS: f32 = 1024.0;
const VELOCITY_STEPS: f32 = 256.0;

// How many steps off still counts as the same place.
const NEAR: f64 = 0.75;

/// The number of one thing in the world, below [`MAX_THINGS`]. A number can be
/// used again once its thing has been removed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "u16")]
pub struct ThingId(u16);

impl ThingId {
    /// The thing numbered `number`.
    ///
    /// # Errors
    ///
    /// When `number` is [`MAX_THINGS`] or more.
    pub fn new(number: u16) -> Result<Self, InvalidThing> {
        if usize::from(number) < MAX_THINGS {
            Ok(Self(number))
        } else {
            Err(InvalidThing::Number)
        }
    }

    /// The number.
    pub fn get(self) -> u16 {
        self.0
    }

    pub(crate) fn index(self) -> usize {
        usize::from(self.0)
    }

    pub(crate) fn from_index(index: usize) -> Option<Self> {
        Self::new(u16::try_from(index).ok()?).ok()
    }
}

impl TryFrom<u16> for ThingId {
    type Error = InvalidThing;

    fn try_from(number: u16) -> Result<Self, InvalidThing> {
        Self::new(number)
    }
}

/// One thing in the world, as it is at one moment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Thing<'a> {
    /// In meters. Shared to the nearest 1/1024.
    pub position: [f32; 3],
    /// In meters a second. Shared to the nearest 1/256.
    pub velocity: [f32; 3],
    /// A quaternion, as `[x, y, z, w]`. It need not be normalized. Shared to
    /// within 0.08 degrees.
    pub rotation: [f32; 4],
    /// Anything else about it, at most [`MAX_THING_BYTES`]. The crate only
    /// carries these, and does not smooth them.
    pub bytes: &'a [u8],
}

/// A thing that cannot be shared.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum InvalidThing {
    /// Its number is too high.
    #[error("a thing's number has to be below {MAX_THINGS}")]
    Number,
    /// Its position or velocity is not finite, or too large.
    #[error("a thing's position or velocity is out of range")]
    Motion,
    /// Its rotation is not finite, or has no length.
    #[error("a thing's rotation is not a rotation")]
    Rotation,
    /// It carries too many bytes.
    #[error("a thing carries at most {MAX_THING_BYTES} bytes")]
    TooManyBytes,
}

/// A position and velocity in whole steps, so both are always finite.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RawMotion")]
pub(crate) struct Motion {
    position: [i32; 3],
    velocity: [i32; 3],
}

// A motion off the wire, not yet known to be in range.
#[derive(Deserialize)]
struct RawMotion {
    position: [i32; 3],
    velocity: [i32; 3],
}

impl TryFrom<RawMotion> for Motion {
    type Error = InvalidThing;

    fn try_from(raw: RawMotion) -> Result<Self, InvalidThing> {
        let within = |v: [i32; 3], most: f32, steps: f32| {
            let most = to_steps(most, steps).unsigned_abs();
            v.iter().all(|x| x.unsigned_abs() <= most)
        };
        if within(raw.position, MAX_DISTANCE, POSITION_STEPS)
            && within(raw.velocity, MAX_SPEED, VELOCITY_STEPS)
        {
            Ok(Self {
                position: raw.position,
                velocity: raw.velocity,
            })
        } else {
            Err(InvalidThing::Motion)
        }
    }
}

impl Motion {
    pub(crate) fn new(position: [f32; 3], velocity: [f32; 3]) -> Result<Self, InvalidThing> {
        let within = |v: [f32; 3], most: f32| v.iter().all(|x| x.abs() <= most);
        if !within(position, MAX_DISTANCE) || !within(velocity, MAX_SPEED) {
            return Err(InvalidThing::Motion);
        }
        Ok(Self {
            position: position.map(|x| to_steps(x, POSITION_STEPS)),
            velocity: velocity.map(|x| to_steps(x, VELOCITY_STEPS)),
        })
    }

    /// Whether moving to `position` and `velocity` is too little to share.
    /// Reaches past the rounding, so that jitter cannot tip it back and forth.
    pub(crate) fn is_near(&self, position: [f32; 3], velocity: [f32; 3]) -> bool {
        let is_near = |ours: [i32; 3], theirs: [f32; 3], steps: f32| {
            let mut pairs = ours.iter().zip(theirs);
            pairs.all(|(a, b)| (f64::from(b) * f64::from(steps) - f64::from(*a)).abs() <= NEAR)
        };
        // Coming to a full stop always counts.
        let has_stopped = !self.is_at_rest() && velocity.iter().all(|x| x.abs() == 0.0);
        !has_stopped
            && is_near(self.position, position, POSITION_STEPS)
            && is_near(self.velocity, velocity, VELOCITY_STEPS)
    }

    pub(crate) fn position(&self) -> [f32; 3] {
        self.position.map(|x| from_steps(x, POSITION_STEPS))
    }

    pub(crate) fn velocity(&self) -> [f32; 3] {
        self.velocity.map(|x| from_steps(x, VELOCITY_STEPS))
    }

    pub(crate) fn is_at_rest(&self) -> bool {
        self.velocity == [0; 3]
    }
}

fn to_steps(value: f32, steps: f32) -> i32 {
    i32::saturating_from((f64::from(value) * f64::from(steps)).round())
}

fn from_steps(value: i32, steps: f32) -> f32 {
    narrow_f32(f64::from(value) / f64::from(steps))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_motion_is_finite_and_in_range() {
        let at = |x: f32, speed: f32| Motion::new([x, 0.0, 0.0], [0.0, speed, 0.0]);
        let motion = at(-1.5, 2.25).unwrap();
        assert_eq!(motion.position(), [-1.5, 0.0, 0.0]);
        assert_eq!(motion.velocity(), [0.0, 2.25, 0.0]);
        assert!(at(MAX_DISTANCE, -MAX_SPEED).is_ok());
        for bad in [f32::NAN, f32::INFINITY, -MAX_DISTANCE * 1.01] {
            assert_eq!(at(bad, 0.0), Err(InvalidThing::Motion), "{bad}");
            assert_eq!(at(0.0, bad), Err(InvalidThing::Motion), "{bad}");
        }
    }
}
