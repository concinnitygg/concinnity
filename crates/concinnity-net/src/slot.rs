use concinnity_core::math::{lerp_array, narrow_f32};

use crate::message::Change;
use crate::rotation::{Rotation, turn};
use crate::thing::{MAX_THING_BYTES, Motion, Thing};
use crate::timing::UPDATE_INTERVAL;

// Enough to cover the time between what is shown and the newest update.
const MAX_STATES: usize = 6;

// The longest movement to draw out when updates went missing, in seconds.
const MAX_GLIDE: f64 = 5.0 * UPDATE_INTERVAL.as_secs_f64();

/// What a client knows of one number: what is shown for it now, and what it
/// becomes in the updates still ahead of playback.
#[derive(Debug, Default)]
pub(crate) struct Slot {
    /// The newest update that touched it. Anything older is out of date.
    newest: u64,
    // Oldest first. Past `len` they are spares that keep their buffers.
    states: [State; MAX_STATES],
    len: usize,
    // Whether playback has reached the first state.
    is_shown: bool,
    told: Told,
    // Whether the bytes shown changed since the caller was told of the thing.
    has_new_bytes: bool,
}

#[derive(Debug, Default)]
struct State {
    /// The host's time, in seconds.
    time: f64,
    is_here: bool,
    life: u32,
    motion: Motion,
    rotation: Rotation,
    bytes: Vec<u8>,
}

impl State {
    fn is(&self, change: &Change<'_>) -> bool {
        match *change {
            Change::Moved(motion) => self.is_here && self.motion == motion,
            Change::Turned(motion, rotation) => {
                self.is_here && self.motion == motion && self.rotation == rotation
            }
            Change::Set {
                life,
                motion,
                rotation,
                bytes,
            } => {
                self.is_here
                    && self.life == life
                    && self.motion == motion
                    && self.rotation == rotation
                    && self.bytes == bytes
            }
            Change::Removed => !self.is_here,
        }
    }
}

/// What the caller was last told of a number.
#[derive(Debug, Default, PartialEq)]
enum Told {
    // They may still have what the app started with, or what an earlier
    // connection left.
    #[default]
    Nothing,
    Here {
        life: u32,
    },
    Gone,
}

/// What the caller has to be told next.
pub(crate) enum News {
    Set,
    Removed,
}

impl Slot {
    /// Takes in what an update says of this number. Returns `false` when no
    /// working host would say it.
    pub(crate) fn update(&mut self, number: u64, time: f64, change: Change<'_>) -> bool {
        if number <= self.newest {
            return true;
        }
        self.newest = number;
        let is_sound = match change {
            Change::Moved(_) | Change::Turned(..) => {
                self.states().last().is_some_and(|state| state.is_here)
            }
            Change::Set { bytes, .. } => bytes.len() <= MAX_THING_BYTES,
            Change::Removed => true,
        };
        if !is_sound {
            return false;
        }
        // Drawing a repeat would send a thing with a velocity off and back.
        if self.states().last().is_some_and(|last| last.is(&change)) {
            return true;
        }
        if self.len == MAX_STATES {
            self.drop_first();
        }
        let (before, after) = self.states.split_at_mut(self.len);
        let (last, Some(next)) = (before.last(), after.first_mut()) else {
            return true;
        };
        next.time = last.map_or(time, |last| last.time.max(time));
        next.is_here = change != Change::Removed;
        match change {
            Change::Moved(motion) | Change::Turned(motion, _) => {
                next.motion = motion;
                if let Some(last) = last {
                    next.life = last.life;
                    next.rotation = match change {
                        Change::Turned(_, rotation) => rotation,
                        _ => last.rotation,
                    };
                    next.bytes.clone_from(&last.bytes);
                }
            }
            Change::Set {
                life,
                motion,
                rotation,
                bytes,
            } => {
                next.life = life;
                next.motion = motion;
                next.rotation = rotation;
                next.bytes.clear();
                next.bytes.extend_from_slice(bytes);
            }
            Change::Removed => {}
        }
        self.len += 1;
        true
    }

    /// Moves on to what is shown at `at`.
    pub(crate) fn advance(&mut self, at: f64) {
        while let [_, next, ..] = self.states()
            && next.time <= at
        {
            self.drop_first();
        }
        let has_begun = self.states().first().is_some_and(|state| state.time <= at);
        self.is_shown |= has_begun;
    }

    /// The thing as shown at `at`, if there is one.
    pub(crate) fn thing(&self, at: f64) -> Option<Thing<'_>> {
        let state = self.shown().filter(|state| state.is_here)?;
        let next = self.states().get(1);
        let next = next.filter(|next| next.is_here && next.life == state.life);
        let (mut position, mut velocity) = (state.motion.position(), state.motion.velocity());
        let mut rotation = state.rotation.quat();
        if let Some(next) = next {
            (position, velocity) = glide(state, next, at);
            rotation = turn(rotation, next.rotation.quat(), turned(state, next, at));
        }
        Some(Thing {
            position,
            velocity,
            rotation,
            bytes: &state.bytes,
        })
    }

    /// What the caller has not been told yet. Call it until it is `None`,
    /// because a thing that took over a number brings two pieces of news.
    pub(crate) fn news(&mut self) -> Option<News> {
        let state = self.shown()?;
        let (is_here, life) = (state.is_here, state.life);
        let is_replaced = match self.told {
            // Whatever they have under this number is from an earlier life.
            Told::Nothing => life > 0,
            Told::Here { life: told } => life != told,
            Told::Gone => false,
        };
        if self.told != Told::Gone && (!is_here || is_replaced) {
            self.told = Told::Gone;
            return Some(News::Removed);
        }
        let told = Told::Here { life };
        if !is_here || (self.told == told && !self.has_new_bytes) {
            return None;
        }
        self.told = told;
        self.has_new_bytes = false;
        Some(News::Set)
    }

    fn states(&self) -> &[State] {
        self.states.get(..self.len).unwrap_or_default()
    }

    fn shown(&self) -> Option<&State> {
        self.states().first().filter(|_| self.is_shown)
    }

    fn drop_first(&mut self) {
        if let [first, next, ..] = self.states() {
            self.has_new_bytes |= first.bytes != next.bytes;
        }
        self.states.rotate_left(1);
        self.len = self.len.saturating_sub(1);
    }
}

// The position and velocity at `at` on a curve from one state to the next that
// leaves and arrives at their velocities.
fn glide(from: &State, to: &State, at: f64) -> ([f32; 3], [f32; 3]) {
    // Nothing is sent for a thing at rest, so it has only just set off. After
    // a long gap, the same is assumed of a thing that was moving.
    let longest = if from.motion.is_at_rest() {
        UPDATE_INTERVAL.as_secs_f64()
    } else {
        MAX_GLIDE
    };
    let start = from.time.max(to.time - longest);
    let (p0, v0) = (from.motion.position(), from.motion.velocity());
    if at <= start {
        return (p0, v0);
    }
    let (p1, v1) = (to.motion.position(), to.motion.velocity());
    let span = narrow_f32(to.time - start);
    let t = progress(start, to.time, at);
    let straight = lerp_array(p0, p1, t * t * (3.0 - 2.0 * t));
    let leave = t * (1.0 - t) * (1.0 - t) * span;
    let arrive = t * t * (t - 1.0) * span;
    let position = std::array::from_fn(|i| straight[i] + leave * v0[i] + arrive * v1[i]);
    (position, lerp_array(v0, v1, t))
}

// How far a thing has turned at `at` from one state to the next. A thing can
// turn on the spot, so its velocity says nothing about how long that took.
fn turned(from: &State, to: &State, at: f64) -> f32 {
    let start = if to.time - from.time > MAX_GLIDE {
        to.time - UPDATE_INTERVAL.as_secs_f64()
    } else {
        from.time
    };
    progress(start, to.time, at)
}

// How far `at` is from `start` to `end`, from 0 to 1.
fn progress(start: f64, end: f64, at: f64) -> f32 {
    if at <= start {
        return 0.0;
    }
    narrow_f32(((at - start) / (end - start)).clamp(0.0, 1.0))
}
