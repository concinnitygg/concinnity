// Where the feet and the pelvis are through one walking cycle. A phase runs
// from 0 to 1, starting where the foot's heel comes down.

use concinnity_core::math::{self, sin_cos, smoothstep};

// Standard gravity, which sets how a stride grows with speed and leg length.
const GRAVITY: f32 = 9.81;
// The part of the cycle a foot spends on the ground.
const STANCE: f32 = 0.6;
// Where on the ground the foot is halfway through its stance, ahead of the
// hips, in leg lengths. The heel leaves the ground long before the toes, so the
// foot trails farther than it leads.
const LEAD: f32 = -0.08;
// How high a swinging foot is carried, in leg lengths.
const CLEARANCE: f32 = 0.04;
// How fast a foot moves back as it lands, as a share of the ground's speed. At
// 1 the foot would swing well past where it lands, and the leg cannot reach.
const LANDING: f32 = 0.3;
// Foot pitch in degrees at phases of the cycle, toes up above 0: down on the
// heel, flat, off the ball of the foot, then drawn up for the next step.
const FOOT_PITCH: [(f32, f32); 8] = [
    (0.0, 17.0),
    (0.1, 0.0),
    (0.32, 0.0),
    (0.48, -17.0),
    (0.62, -48.0),
    (0.72, -42.0),
    (0.87, 4.0),
    (1.0, 17.0),
];

// A foot's shape, seen from the side: z ahead of the ankle, y above the ground.
#[derive(Clone, Copy)]
pub(super) struct Foot {
    // Height of the ankle.
    pub ankle: f32,
    // The back of the sole.
    pub heel: [f32; 2],
    // Where the foot bends onto its toes.
    pub ball: [f32; 2],
}

pub(super) struct Gait {
    // Hip height above the ground.
    pub leg: f32,
    // Ground one cycle covers.
    pub stride: f32,
    // Seconds one cycle takes.
    pub duration: f32,
    // How lively the walk is: 1 at an easy pace.
    pub vigor: f32,
}

#[derive(Clone, Copy)]
pub(super) struct FootPose {
    // Of the ankle, relative to the ground under the hips: z ahead, y up.
    pub ankle: [f32; 2],
    // Degrees, toes up above 0.
    pub pitch: f32,
    pub toe_pitch: f32,
}

impl Gait {
    pub(super) fn new(leg: f32, speed: f32) -> Self {
        // Legs of any length move alike at the same share of this speed.
        let pace = speed / math::sqrt(GRAVITY * leg);
        let step = (1.1 * math::sqrt(pace)).min(0.85) * leg;
        let stride = 2.0 * step;
        Self {
            leg,
            stride,
            duration: stride / speed,
            vigor: (pace / 0.48).clamp(0.4, 1.4),
        }
    }

    pub(super) fn foot(&self, foot: &Foot, phase: f32) -> FootPose {
        let reach = 0.5 * STANCE * self.stride;
        let swing = (phase - STANCE) / (1.0 - STANCE);
        let (along, lift) = if swing <= 0.0 {
            // Carried back by the ground at walking speed.
            (reach - phase * self.stride, 0.0)
        } else {
            let drift = -self.stride * (1.0 - STANCE);
            let rise = swing * (1.0 - swing);
            (
                hermite(-reach, reach, drift, LANDING * drift, swing),
                16.0 * rise * rise * CLEARANCE * self.leg,
            )
        };
        let pitch = curve(&FOOT_PITCH, phase);
        // The toes stay flat until they are clear of the ground.
        let toe_pitch = pitch
            * if pitch < 0.0 {
                smoothstep(0.12, 0.65, swing)
            } else {
                1.0
            };
        let pivot = if pitch < 0.0 { foot.ball } else { foot.heel };
        let (sin, cos) = sin_cos(pitch.to_radians());
        let arm = [-pivot[0], foot.ankle - pivot[1]];
        FootPose {
            ankle: [
                LEAD * self.leg + along + pivot[0] + arm[0] * cos - arm[1] * sin,
                lift + pivot[1] + arm[0] * sin + arm[1] * cos,
            ],
            pitch,
            toe_pitch,
        }
    }
}

fn hermite(a: f32, b: f32, slope_a: f32, slope_b: f32, t: f32) -> f32 {
    let (t2, t3) = (t * t, t * t * t);
    a * (2.0 * t3 - 3.0 * t2 + 1.0)
        + slope_a * (t3 - 2.0 * t2 + t)
        + b * (3.0 * t2 - 2.0 * t3)
        + slope_b * (t3 - t2)
}

// A smooth loop through `keys` that never passes beyond two neighbors. The last
// key repeats the first, one cycle on.
fn curve(keys: &[(f32, f32)], t: f32) -> f32 {
    let spans = keys.len() - 1;
    let i = keys[1..spans].iter().filter(|k| k.0 <= t).count();
    let secant = |i: usize| {
        let (a, b) = (keys[i % spans], keys[i % spans + 1]);
        (b.1 - a.1) / (b.0 - a.0)
    };
    // The harmonic mean of the slopes on either side, or level at a turn.
    let slope = |i: usize| {
        let (before, after) = (secant(i + spans - 1), secant(i));
        if before * after > 0.0 {
            2.0 * before * after / (before + after)
        } else {
            0.0
        }
    };
    let (a, b) = (keys[i], keys[i + 1]);
    let width = b.0 - a.0;
    hermite(
        a.1,
        b.1,
        slope(i) * width,
        slope(i + 1) * width,
        (t - a.0) / width,
    )
}
