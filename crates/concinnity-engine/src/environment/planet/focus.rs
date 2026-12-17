//! What a planet world's ground is kept under, the body its camera follows or
//! the camera itself, and how that moves from tick to tick.

use super::{PATCH_HALF_WIDTH, PlanetFrame, Rebase};
use crate::components::{Camera3D, CameraProbe};
use crate::ecs::PipelineContext;
use crate::protocol::{SimBlend, SimTiming};
use concinnity_core::math::narrow_f32;
use concinnity_core::math::vec3::{add, length, scale, sub};

// The least time between two measured positions, in ticks.
const MIN_INTERVAL: f32 = 0.5;

// How high over the ground a fast focus must be, now and for the next second,
// to pass over it.
const PASSING_HEIGHT: f32 = 128.0;
const PASSING_LOOKAHEAD: u32 = 60;

/// Where what the camera follows stands, or the camera where it follows
/// nothing.
pub(super) fn focus_position(ctx: &PipelineContext<'_>) -> Option<[f32; 3]> {
    ctx.query::<CameraProbe>()
        .find_map(|probe| probe.followed.position(ctx))
        .or_else(|| ctx.query::<Camera3D>().next().map(|c| c.position))
}

/// The focus's measured motion, carried through moves of the simulated frame.
#[derive(Debug, Default)]
pub(super) struct FocusMotion {
    last: Option<[f32; 3]>,
    // Ticks from `last` to the next position observed.
    elapsed: f32,
    // Where between two ticks the latest frame was drawn.
    alpha: f32,
    // The latest three velocities measured, in meters per tick.
    velocities: [[f32; 3]; 3],
}

impl FocusMotion {
    /// Measure the motion to `position`, where the latest frame left the
    /// focus.
    pub(super) fn observe(&mut self, position: [f32; 3]) {
        if let Some(last) = self.last {
            if self.elapsed < MIN_INTERVAL {
                return;
            }
            self.velocities.rotate_left(1);
            self.velocities[2] = scale(sub(position, last), 1.0 / self.elapsed);
        }
        self.last = Some(position);
        self.elapsed = 0.0;
    }

    /// Count the ticks of a frame about to run.
    pub(super) fn advance(&mut self, timing: &SimTiming, blend: &SimBlend) {
        self.elapsed += narrow_f32(f64::from(timing.ticks)) + blend.alpha - self.alpha;
        self.alpha = blend.alpha;
    }

    /// Follow a move of the simulated frame.
    pub(super) fn rebase(&mut self, rebase: &Rebase) {
        self.last = self.last.map(|p| rebase.apply_point(p));
        self.velocities = self.velocities.map(|v| rebase.apply_vector(v));
    }

    /// Where a focus at `position` will be in `ticks`.
    pub(super) fn ahead(&self, position: [f32; 3], ticks: u32) -> [f32; 3] {
        add(
            position,
            scale(self.velocity(), narrow_f32(f64::from(ticks))),
        )
    }

    /// Whether a focus at `position` of `frame` needs no ground: it leaves a
    /// patch behind within `ticks`, too high to come down to one soon.
    pub(super) fn passes_over(&self, frame: &PlanetFrame, position: [f32; 3], ticks: u32) -> bool {
        let high = |p| frame.height_over_ground(p) > PASSING_HEIGHT;
        length(sub(self.ahead(position, ticks), position)) > PATCH_HALF_WIDTH
            && high(position)
            && high(self.ahead(position, PASSING_LOOKAHEAD))
    }

    // The median of the latest velocities, which one jump to a new place
    // leaves as it was.
    fn velocity(&self) -> [f32; 3] {
        let [a, b, c] = self.velocities;
        core::array::from_fn(|i| a[i].min(b[i]).max(a[i].max(b[i]).min(c[i])))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::cook::Camera3D as Camera3DArgs;
    use crate::components::{Followed, Transform};
    use crate::ecs::World;

    fn frame(ticks: u32, alpha: f32) -> (SimTiming, SimBlend) {
        (
            SimTiming {
                ticks,
                ..SimTiming::default()
            },
            SimBlend {
                alpha,
                ..SimBlend::default()
            },
        )
    }

    fn advance(motion: &mut FocusMotion, ticks: u32, alpha: f32) {
        let (timing, blend) = frame(ticks, alpha);
        motion.advance(&timing, &blend);
    }

    // A focus moving 2 m a tick along +X, drawn over `frames`.
    fn moved(frames: &[(u32, f32)]) -> (FocusMotion, [f32; 3]) {
        let mut motion = FocusMotion::default();
        let mut ticks = 0;
        let mut at = [0.0; 3];
        for &(count, alpha) in frames {
            advance(&mut motion, count, alpha);
            ticks += count;
            at[0] = 2.0 * (narrow_f32(f64::from(ticks)) + alpha);
            motion.observe(at);
        }
        (motion, at)
    }

    #[test]
    fn the_focus_is_what_the_camera_follows_while_it_is_there() {
        let mut world = World::new();
        assert_eq!(focus_position(&world.context()), None);
        world.push(Camera3D::bake(Camera3DArgs {
            position: [1.0, 2.0, 3.0],
            ..Default::default()
        }));
        assert_eq!(focus_position(&world.context()), Some([1.0, 2.0, 3.0]));
        let body = world.push(Transform {
            position: [7.0, 0.0, 0.0],
            ..Default::default()
        });
        world.push(CameraProbe {
            followed: Followed::Prop(body),
            pivot: [0.0; 3],
            desired: [0.0; 3],
            clearance: None,
        });
        assert_eq!(focus_position(&world.context()), Some([7.0, 0.0, 0.0]));
        world.despawn(body);
        assert_eq!(focus_position(&world.context()), Some([1.0, 2.0, 3.0]));
    }

    #[test]
    fn steady_motion_is_led_however_frames_fall() {
        let quarters = [(0, 0.25), (0, 0.5), (0, 0.75), (1, 0.0)].repeat(3);
        for frames in [&[(1, 0.5); 8][..], &[(2, 0.25); 8], &quarters] {
            let (motion, at) = moved(frames);
            let ahead = motion.ahead(at, 10);
            assert!((ahead[0] - at[0] - 20.0).abs() < 1e-3, "{ahead:?}");
            assert_eq!([ahead[1], ahead[2]], [at[1], at[2]]);
        }
    }

    // Set down somewhere else, a focus at rest is not led on past it, and a
    // moving one keeps the lead it had.
    #[test]
    fn a_jump_is_not_motion() {
        let mut motion = FocusMotion::default();
        for x in [0.0, 0.0, 0.0, 4.0, 4.0, 4.0] {
            motion.observe([x, 0.0, 0.0]);
            assert_eq!(motion.ahead([x, 0.0, 0.0], 10), [x, 0.0, 0.0]);
            advance(&mut motion, 1, 0.0);
        }
        let (mut motion, at) = moved(&[(1, 0.0); 4]);
        for step in 1..5_u8 {
            advance(&mut motion, 1, 0.0);
            let x = at[0] + 900.0 + 2.0 * f32::from(step);
            motion.observe([x, 0.0, 0.0]);
            assert!((motion.ahead([x, 0.0, 0.0], 10)[0] - x - 20.0).abs() < 1e-2);
        }
    }

    // Only a focus both high and fast passes over the ground, and one diving at
    // it does not.
    #[test]
    fn only_a_high_fast_focus_passes_over_the_ground() {
        let planet = PlanetFrame {
            shape: crate::components::Planet {
                octaves: 1,
                amplitude: 0.0,
                ..Default::default()
            }
            .shape(),
            frame: crate::environment::planet::LocalFrame::AUTHORED,
        };
        let passes = |height: f32, velocity: [f32; 3]| {
            let motion = FocusMotion {
                velocities: [velocity; 3],
                ..Default::default()
            };
            motion.passes_over(&planet, [0.0, height, 0.0], 10)
        };
        assert!(passes(500.0, [8.0, 0.0, 0.0]));
        assert!(!passes(500.0, [4.0, 0.0, 0.0]), "slow");
        assert!(!passes(100.0, [8.0, 0.0, 0.0]), "low");
        assert!(!passes(500.0, [0.0, -8.0, 0.0]), "diving");
    }

    // A quarter turn about +Y takes +X to -Z, and the motion with it.
    #[test]
    fn a_frame_move_turns_the_motion() {
        let (mut motion, at) = moved(&[(1, 0.0); 4]);
        let half = core::f32::consts::FRAC_1_SQRT_2;
        let rebase = Rebase {
            rotation: [0.0, half, 0.0, half],
            translation: [100.0, 0.0, 0.0],
        };
        motion.rebase(&rebase);
        let mut at = rebase.apply_point(at);
        for _ in 0..4 {
            let ahead = motion.ahead(at, 10);
            assert!((ahead[2] - at[2] + 20.0).abs() < 1e-3, "{ahead:?}");
            assert!((ahead[0] - at[0]).abs() < 1e-3, "{ahead:?}");
            advance(&mut motion, 1, 0.0);
            at[2] -= 2.0;
            motion.observe(at);
        }
    }
}
