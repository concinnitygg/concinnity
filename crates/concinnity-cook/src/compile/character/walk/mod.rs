//! Makes a looping walk for a humanoid skeleton. The feet are placed first, to
//! match the ground passing under them, and the legs are bent to reach them.

mod gait;
mod pose;
mod posing;

#[cfg(test)]
mod tests;

use concinnity_core::math::vec3::{add, length, sub};
use concinnity_core::math::{
    self, Quat, cos, quat_from_axis_angle, quat_mul, quat_rotate, rem_euclid, sin_cos,
};
use concinnity_engine::components::{AnimationTrack, Keyframe, SkeletonJoint};

use gait::{Foot, FootPose, Gait};
use pose::Rest;

/// The `generator` name of the walk.
pub(crate) const WALK: &str = "walk";

/// Speeds a walk can be made for.
pub(crate) const SPEEDS: std::ops::RangeInclusive<f32> = 0.2..=4.0;

const X: [f32; 3] = [1.0, 0.0, 0.0];
const Y: [f32; 3] = [0.0, 1.0, 0.0];
const Z: [f32; 3] = [0.0, 0.0, 1.0];

// Keyframes in one cycle.
const KEYS: u16 = 32;
// The share of its full length a leg may straighten to.
const STRAIGHT: f32 = 0.995;
// The most the pelvis rises and falls about its mean, in leg lengths.
const MOST_BOB: f32 = 0.04;
// How far apart the feet land, as a share of how they stand.
const TRACK_WIDTH: f32 = 0.7;

/// A generated clip.
pub(crate) struct Walk {
    pub duration: f32,
    pub tracks: Vec<AnimationTrack>,
}

struct Leg {
    // Phase of the cycle the leg is at when the clip starts.
    offset: f32,
    thigh: usize,
    shin: usize,
    foot: usize,
    toe: Option<usize>,
    shape: Foot,
    // Thigh and shin.
    lengths: [f32; 2],
}

struct Arm {
    // 1 on the left, -1 on the right.
    side: f32,
    offset: f32,
    upper: usize,
    lower: usize,
    hand: Option<usize>,
}

struct Walker {
    rest: Rest,
    hips: usize,
    legs: [Leg; 2],
    arms: Vec<Arm>,
    // Joints from the hips to the head, with each one's share of the turn from
    // the pelvis to the shoulders, and of the forward lean.
    trunk: Vec<(usize, f32, f32)>,
    gait: Gait,
    height: Height,
}

// How far the pelvis is above where it rests. It rises over each standing leg
// and sinks between them, twice a cycle.
#[derive(Clone, Copy, Default)]
struct Height {
    mean: f32,
    // Of the rise and fall, as the cosine and the sine part.
    bob: [f32; 2],
}

impl Height {
    fn bob_at(bob: [f32; 2], cycle: f32) -> f32 {
        let (sin, cos) = sin_cos(2.0 * std::f32::consts::TAU * cycle);
        bob[0] * cos + bob[1] * sin
    }

    fn at(self, cycle: f32) -> f32 {
        self.mean + Self::bob_at(self.bob, cycle)
    }
}

/// Make a walk at `speed` for `skeleton`. With `travel` the clip carries the
/// root forward; without, the walk stays in place.
///
/// # Errors
///
/// Returns which joint the skeleton lacks, or why its legs cannot walk.
pub(crate) fn walk(skeleton: &[SkeletonJoint], speed: f32, travel: bool) -> Result<Walk, String> {
    if !SPEEDS.contains(&speed) {
        return Err(format!(
            "`walk_speed` must be from {} to {}",
            SPEEDS.start(),
            SPEEDS.end()
        ));
    }
    let walker = Walker::new(skeleton, speed)?;
    let mut tracks: Vec<AnimationTrack> = Vec::new();
    for key in 0..=KEYS {
        let cycle = f32::from(key) / f32::from(KEYS);
        // The last key is the first again, so the loop closes exactly.
        let mut poses = walker.pose(f32::from(key % KEYS) / f32::from(KEYS));
        if travel {
            walker.carry(&mut poses, cycle);
        }
        if tracks.is_empty() {
            tracks = poses
                .iter()
                .map(|(joint, _)| AnimationTrack {
                    joint: *joint,
                    keyframes: Vec::new(),
                })
                .collect();
        }
        let time = cycle * walker.gait.duration;
        for (track, (_, pose)) in tracks.iter_mut().zip(poses) {
            track.keyframes.push(Keyframe { time, pose });
        }
    }
    Ok(Walk {
        duration: walker.gait.duration,
        tracks,
    })
}

impl Walker {
    fn new(skeleton: &[SkeletonJoint], speed: f32) -> Result<Self, String> {
        let rest = Rest::new(skeleton);
        let need = |name: &str| {
            rest.find(name)
                .ok_or_else(|| format!("a walk needs a joint named '{name}' in the skeleton"))
        };
        let hips = need("hips")?;
        let leg = |side: &str, offset: f32| -> Result<Leg, String> {
            let [thigh, shin, foot] =
                ["thigh", "shin", "foot"].map(|name| need(&format!("{name}_{side}")));
            Leg::new(&rest, [thigh?, shin?, foot?], side, offset)
        };
        let legs = [leg("l", 0.0)?, leg("r", 0.5)?];
        let arm = |side: &str, sign: f32, offset: f32| {
            Some(Arm {
                side: sign,
                offset,
                upper: rest.find(&format!("upper_arm_{side}"))?,
                lower: rest.find(&format!("forearm_{side}"))?,
                hand: rest.find(&format!("hand_{side}")),
            })
        };
        let arms = [arm("l", 1.0, 0.0), arm("r", -1.0, 0.5)];
        let trunk = [
            ("spine", 0.33, 0.5),
            ("chest", 0.67, 1.0),
            ("upper_chest", 1.0, 1.0),
            ("neck", 0.6, 0.8),
            ("head", 0.4, 0.0),
        ];
        let trunk = trunk
            .into_iter()
            .filter_map(|(name, twist, lean)| Some((rest.find(name)?, twist, lean)))
            .collect();
        let gait = Gait::new(rest.at(legs[0].thigh)[1], speed);
        let mut walker = Self {
            arms: arms.into_iter().flatten().collect(),
            rest,
            hips,
            legs,
            trunk,
            gait,
            height: Height::default(),
        };
        walker.height = walker.height()?;
        Ok(walker)
    }

    // The highest smooth path for the pelvis that keeps both feet in reach, so
    // the legs are as straight as the steps allow.
    fn height(&self) -> Result<Height, String> {
        let mut limits = [0.0; KEYS as usize];
        for (key, limit) in (0..KEYS).zip(&mut limits) {
            let cycle = f32::from(key) / f32::from(KEYS);
            let [left, right] = &self.legs;
            *limit = self.limit(left, cycle)?.min(self.limit(right, cycle)?);
        }
        let keys = f32::from(KEYS);
        let mut bob = [0.0; 2];
        for (key, limit) in (0..KEYS).zip(limits) {
            let (sin, cos) = sin_cos(2.0 * std::f32::consts::TAU * f32::from(key) / keys);
            bob[0] += 2.0 / keys * limit * cos;
            bob[1] += 2.0 / keys * limit * sin;
        }
        let most = MOST_BOB * self.gait.leg;
        let size = math::sqrt(bob[0] * bob[0] + bob[1] * bob[1]);
        let bob = bob.map(|part| part * (most / size.max(most)));
        let mean = (0..KEYS)
            .zip(limits)
            .map(|(key, limit)| limit - Height::bob_at(bob, f32::from(key) / keys))
            .fold(0.0, f32::min);
        Ok(Height { mean, bob })
    }

    // How far the pelvis can be above its rest before `leg` overreaches.
    fn limit(&self, leg: &Leg, cycle: f32) -> Result<f32, String> {
        let hip = self.hip(leg, cycle);
        let ankle = self.ankle(leg, cycle).0;
        let reach = STRAIGHT * (leg.lengths[0] + leg.lengths[1]);
        let across = sub(hip, ankle);
        let left = reach * reach - across[0] * across[0] - across[2] * across[2];
        if left <= 0.0 {
            return Err("the skeleton's legs are too short to walk on".to_string());
        }
        Ok(ankle[1] + math::sqrt(left) - hip[1])
    }

    // 1 at `phase` of the cycle, -1 half a cycle away.
    fn wave(cycle: f32, phase: f32) -> f32 {
        cos(std::f32::consts::TAU * (cycle - phase))
    }

    // The pelvis turns its leading hip forward and leans over the standing leg.
    fn pelvis_turn(&self, cycle: f32) -> Quat {
        let yaw = -5.0 * self.gait.vigor * Self::wave(cycle, 0.0);
        let roll = 2.5 * self.gait.vigor * Self::wave(cycle, 0.3);
        quat_mul(turn(Y, yaw), turn(Z, roll))
    }

    fn pelvis_at(&self, cycle: f32) -> [f32; 3] {
        let step = self.gait.stride * 0.5;
        let sway = 0.03 * step * Self::wave(cycle, 0.3);
        add(self.rest.at(self.hips), [sway, self.height.at(cycle), 0.0])
    }

    fn hip(&self, leg: &Leg, cycle: f32) -> [f32; 3] {
        let from_hips = sub(self.rest.at(leg.thigh), self.rest.at(self.hips));
        let turned = quat_rotate(self.pelvis_turn(cycle), from_hips);
        add(self.pelvis_at(cycle), turned)
    }

    fn ankle(&self, leg: &Leg, cycle: f32) -> ([f32; 3], FootPose) {
        let foot = self
            .gait
            .foot(&leg.shape, rem_euclid(cycle + leg.offset, 1.0));
        let x = self.rest.at(leg.foot)[0] * TRACK_WIDTH;
        let ahead = self.rest.at(leg.thigh)[2] + foot.ankle[0];
        ([x, foot.ankle[1], ahead], foot)
    }
}

impl Leg {
    fn new(
        rest: &Rest,
        [thigh, shin, foot]: [usize; 3],
        side: &str,
        offset: f32,
    ) -> Result<Self, String> {
        let [hip, knee, ankle] = [thigh, shin, foot].map(|j| rest.at(j));
        let lengths = [length(sub(knee, hip)), length(sub(ankle, knee))];
        if ankle[1] < 0.0 || lengths.iter().any(|l| *l < 1e-4) || hip[1] <= ankle[1] {
            return Err(format!(
                "a walk needs 'foot_{side}' below 'shin_{side}' and 'thigh_{side}', standing on the mesh's origin"
            ));
        }
        let toe = rest.find(&format!("toe_{side}"));
        // Without a toe joint the foot turns on a point the length of an
        // ordinary foot ahead of the ankle.
        let ball = toe.map_or([0.16 * hip[1], 0.0], |toe| {
            let toe = rest.at(toe);
            [toe[2] - ankle[2], toe[1]]
        });
        Ok(Self {
            offset,
            thigh,
            shin,
            foot,
            toe,
            shape: Foot {
                ankle: ankle[1],
                heel: [-0.4 * ball[0], 0.0],
                ball,
            },
            lengths,
        })
    }
}

fn turn(axis: [f32; 3], degrees: f32) -> Quat {
    quat_from_axis_angle(axis, degrees.to_radians())
}
