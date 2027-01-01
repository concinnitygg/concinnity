use crate::ecs::SkinnedMeshHandle;
use crate::gfx::render_types::SkinnedIndex;
use crate::transform::{Mat4, Transform};
use concinnity_core::math::{self, sin_cos};

// Seconds for the eased travel speed to close half the gap to its target.
const SPEED_HALF_LIFE: f32 = 0.12;
// Speeds below this snap to zero so the idle state is exactly at rest.
const SPEED_EPSILON: f32 = 0.01;

/// What a character controller asks of its rig. `PhysicsSystem` turns it into
/// the rig's facing and travel each tick.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RigSteer {
    /// The ground direction to face and travel along, unit length, or zero to
    /// stand still.
    pub heading: [f32; 3],
    /// The travel speed to ease toward, in units per second.
    pub target_speed: f32,
    /// The fastest the body turns to face the heading, in radians per second.
    /// The travel takes the heading at once.
    pub turn_speed: f32,
    /// Whether the capsule travels at the eased speed itself. Otherwise the
    /// clips' root motion moves it.
    pub direct: bool,
}

// Rotate `current` toward `desired` by at most `max_step` radians along the
// shorter arc. A turn within reach ends on exactly `desired`, so a finished one
// holds still; until then angles wrap and the result is not normalized.
fn turn_toward(current: f32, desired: f32, max_step: f32) -> f32 {
    let diff = math::shortest_turn(current, desired, core::f32::consts::TAU);
    if diff.abs() <= max_step {
        desired
    } else {
        current + diff.clamp(-max_step, max_step)
    }
}

/// Runtime-only link between a skinned mesh and its character capsule.
///
/// The renderer puts one `CharacterRig` on the entity of each `SkinnedMesh`
/// that declares a `capsule`, carrying the authored model transform and capsule
/// dimensions. `PhysicsSystem` creates the kinematic capsule from it, then
/// each frame consumes the target's `RootMotionEvent` events, resolves the
/// displacement against the scene, and writes the new `position` back here;
/// The renderer moves the rendered mesh to follow. The one-frame
/// producer/consumer hand-offs are invisible at animation rates.
///
/// Not authored in .jsonl files: it has no `args`.
#[derive(Debug, Clone)]
pub struct CharacterRig {
    /// The `SkinnedMesh` resource this rig moves.
    pub target: SkinnedMeshHandle,
    /// Index of the mesh's skinned draw object in the render backend.
    pub skinned_index: SkinnedIndex,
    /// The mesh's authored model matrix. Root-motion deltas are mapped
    /// through its rotation/scale, and the moved mesh keeps its orientation.
    pub base_model: Mat4,
    /// The yaw of the authored rotation in radians, already part of
    /// `base_model`.
    pub base_yaw: f32,
    /// Current mesh-origin position in world space. Seeded to the authored
    /// position; overwritten by `PhysicsSystem` as the capsule moves.
    pub position: [f32; 3],
    /// Capsule half-height (cylindrical section) in world units.
    pub half_height: f32,
    /// Capsule radius in world units.
    pub radius: f32,
    /// Runtime facing yaw in radians, applied on top of the authored
    /// rotation (about world Y). Turned toward `travel_yaw` each physics
    /// tick; `0` keeps the authored facing. [`place`](Self::place) sets both.
    pub yaw: f32,
    /// The yaw the character travels along, measured like `yaw`. It takes the
    /// steer's heading at once and keeps the last one while there is none, so
    /// a reversal goes straight back while the body still turns.
    pub travel_yaw: f32,
    /// The facing the mesh is drawn at: `yaw` blended between the last two
    /// physics ticks.
    pub drawn_yaw: f32,
    /// What a character controller asks of the rig, read every physics tick.
    pub steer: RigSteer,
    /// The eased travel speed in units per second, advanced toward the
    /// steer's target each physics tick.
    pub speed: f32,
    /// One-shot takeoff velocity in units per second. Consumed by
    /// `PhysicsSystem` on the next step: applied if the capsule is grounded,
    /// discarded either way.
    pub jump_velocity: f32,
    /// Whether the capsule rested on ground after the last move.
    pub grounded: bool,
    /// Set whenever `position` or `drawn_yaw` changes;
    /// cleared by the renderer once the render transform caught up.
    pub moved: bool,
}

impl CharacterRig {
    /// A rig at its authored placement. `base_model` is the mesh's model
    /// matrix; its translation column doubles as the starting position.
    pub fn new(
        target: SkinnedMeshHandle,
        skinned_index: SkinnedIndex,
        base_model: Mat4,
        half_height: f32,
        radius: f32,
    ) -> Self {
        Self {
            target,
            skinned_index,
            base_model,
            base_yaw: 0.0,
            position: [base_model[3][0], base_model[3][1], base_model[3][2]],
            half_height,
            radius,
            yaw: 0.0,
            travel_yaw: 0.0,
            drawn_yaw: 0.0,
            steer: RigSteer::default(),
            speed: 0.0,
            jump_velocity: 0.0,
            grounded: false,
            moved: false,
        }
    }

    /// The rig with `base_yaw`, for a mesh authored turned by it.
    #[must_use]
    pub fn with_base_yaw(mut self, base_yaw: f32) -> Self {
        self.base_yaw = base_yaw;
        self
    }

    /// Where the character stands and faces, as an upright transform: its
    /// authored yaw plus the runtime one, in degrees, at unit scale.
    pub fn placement(&self) -> Transform {
        Transform {
            position: self.position,
            rotation_deg: [0.0, (self.base_yaw + self.yaw).to_degrees(), 0.0],
            ..Transform::default()
        }
    }

    /// Stand the character at `placement`'s position, facing its yaw. Its
    /// pitch, roll and scale are ignored: a character stays upright.
    #[expect(clippy::float_cmp, reason = "an unwritten yaw keeps the exact facing")]
    pub fn place(&mut self, placement: &Transform) {
        let yaw_deg = placement.rotation_deg[1];
        if yaw_deg != self.placement().rotation_deg[1] {
            self.yaw = yaw_deg.to_radians() - self.base_yaw;
        }
        self.position = placement.position;
        self.travel_yaw = self.yaw;
        self.drawn_yaw = self.yaw;
        self.moved = true;
    }

    /// Advance the travel, the facing and the eased speed one tick of `dt`
    /// seconds toward the steer. Returns the velocity the capsule travels at
    /// itself: along `travel_yaw` at the eased speed in direct drive,
    /// otherwise zero.
    #[expect(clippy::float_cmp, reason = "zero heading is no input")]
    pub fn steer_tick(&mut self, dt: f32) -> [f32; 3] {
        let steer = self.steer;
        if steer.heading != [0.0; 3] {
            // The authored yaw has already turned the front part of the way.
            let [x, _, z] = steer.heading;
            self.travel_yaw = math::heading_of([-x, 0.0, -z]) - self.base_yaw;
        }
        self.yaw = turn_toward(self.yaw, self.travel_yaw, steer.turn_speed * dt);
        let decay = 1.0 - math::half_life_decay(dt, SPEED_HALF_LIFE);
        self.speed += (steer.target_speed - self.speed) * decay;
        if self.speed < SPEED_EPSILON && steer.target_speed == 0.0 {
            self.speed = 0.0;
        }
        if steer.direct {
            let [x, _, z] = self.travel_front();
            [x * self.speed, 0.0, z * self.speed]
        } else {
            [0.0; 3]
        }
    }

    // The level unit direction the character travels: its mesh's front, local
    // +Z, turned by the authored yaw and the travel one.
    fn travel_front(&self) -> [f32; 3] {
        turn_by(self.base_yaw + self.travel_yaw, [0.0, 0.0, 1.0])
    }

    /// The drawn model matrix: the authored rotation/scale, turned by the
    /// blended facing `drawn_yaw`, at the live position.
    pub fn model(&self) -> Mat4 {
        let mut m = self.base_model;
        for col in m.iter_mut().take(3) {
            let turned = turn_by(self.drawn_yaw, [col[0], col[1], col[2]]);
            col[0] = turned[0];
            col[1] = turned[1];
            col[2] = turned[2];
        }
        m[3][0] = self.position[0];
        m[3][1] = self.position[1];
        m[3][2] = self.position[2];
        m
    }

    /// Map a mesh-local displacement into world space through the authored
    /// rotation/scale (the linear part of `base_model`) and `travel_yaw`, so
    /// a clip walking along local +Z travels the steered way.
    pub fn world_delta(&self, local: [f32; 3]) -> [f32; 3] {
        let m = &self.base_model;
        turn_by(
            self.travel_yaw,
            [
                m[0][0] * local[0] + m[1][0] * local[1] + m[2][0] * local[2],
                m[0][1] * local[0] + m[1][1] * local[1] + m[2][1] * local[2],
                m[0][2] * local[0] + m[1][2] * local[1] + m[2][2] * local[2],
            ],
        )
    }
}

// Rotate a world-space vector by `yaw` about world Y.
fn turn_by(yaw: f32, v: [f32; 3]) -> [f32; 3] {
    let (s, c) = sin_cos(yaw);
    [v[0] * c + v[2] * s, v[1], v[2] * c - v[0] * s]
}

/// The facing `alpha` of the way from `previous` to `current` along the
/// shorter arc. Alpha 1 is exactly `current`.
pub(crate) fn blend_yaw(previous: f32, current: f32, alpha: f32) -> f32 {
    if alpha >= 1.0 {
        return current;
    }
    previous + math::shortest_turn(previous, current, core::f32::consts::TAU) * alpha
}

#[cfg(test)]
mod tests {
    use super::*;

    fn standing_rig() -> CharacterRig {
        CharacterRig::new(
            SkinnedMeshHandle::new(1),
            SkinnedIndex(0),
            crate::transform::IDENTITY,
            0.5,
            0.3,
        )
    }

    #[test]
    fn turn_toward_takes_the_short_arc_and_clamps() {
        // A quarter turn limited to 0.1 rad advances exactly 0.1.
        let stepped = turn_toward(0.0, core::f32::consts::FRAC_PI_2, 0.1);
        assert!((stepped - 0.1).abs() < 1e-6);
        // Reachable within the step: lands exactly on the target.
        assert_eq!(turn_toward(0.0, 0.05, 0.1), 0.05);
        // Wrap-around: from just below +pi to just above -pi is a short hop
        // forward across the seam, not a full turn back.
        let across = turn_toward(3.0, -3.0, 0.2);
        assert!(across > 3.0, "{across} should cross the seam forward");
    }

    // Each tick turns the facing by at most the turn rate and eases the speed;
    // direct drive travels along the heading at once, at the eased speed.
    #[test]
    fn a_tick_turns_toward_the_heading_and_eases_the_speed() {
        let mut rig = standing_rig();
        rig.steer = RigSteer {
            heading: [1.0, 0.0, 0.0],
            target_speed: 2.0,
            turn_speed: 6.0,
            direct: true,
        };
        let dt = 1.0 / 60.0;
        let drive = rig.steer_tick(dt);
        assert!(
            (rig.yaw - 0.1).abs() < 1e-6,
            "turned 6 rad/s for a tick: {}",
            rig.yaw
        );
        let eased = 2.0 * (1.0 - math::half_life_decay(dt, SPEED_HALF_LIFE));
        assert!((rig.speed - eased).abs() < 1e-6, "{}", rig.speed);
        assert!((drive[0] - eased).abs() < 1e-6, "{drive:?}");
        assert!(drive[2].abs() < 1e-6, "{drive:?}");

        for _ in 0..60 {
            rig.steer_tick(dt);
        }
        assert!(
            (rig.yaw - core::f32::consts::FRAC_PI_2).abs() < 1e-6,
            "settles facing +X: {}",
            rig.yaw
        );
    }

    // Whichever way it was authored to face, a steered character turns its
    // front, local +Z, to the heading and travels that way in either drive.
    #[test]
    fn a_steered_character_walks_front_first() {
        let heading = [0.6, 0.0, -0.8];
        for authored in [0.0, 90.0, 180.0, -135.0] {
            let placed = Transform {
                rotation_deg: [0.0, authored, 0.0],
                ..Transform::default()
            };
            let mut rig = CharacterRig::new(
                SkinnedMeshHandle::new(1),
                SkinnedIndex(0),
                placed.model_matrix(),
                0.5,
                0.3,
            )
            .with_base_yaw(f32::to_radians(authored));
            rig.steer = RigSteer {
                heading,
                target_speed: 2.0,
                turn_speed: 6.0,
                direct: true,
            };
            let mut drive = [0.0; 3];
            for _ in 0..120 {
                drive = rig.steer_tick(1.0 / 60.0);
            }
            rig.drawn_yaw = rig.yaw;
            let front = rig.model()[2];
            let clip = rig.world_delta([0.0, 0.0, 1.0]);
            for i in 0..3 {
                assert!(
                    (front[i] - heading[i]).abs() < 1e-4,
                    "{authored}: {front:?}"
                );
                assert!((clip[i] - heading[i]).abs() < 1e-4, "{authored}: {clip:?}");
                let traveled = heading[i] * rig.speed;
                assert!((drive[i] - traveled).abs() < 1e-3, "{authored}: {drive:?}");
            }
        }
    }

    // Reversing again and again keeps the character on the line it walks, in
    // either drive, while its body turns no faster than the turn rate.
    #[test]
    fn reversals_stay_on_one_line_while_the_body_turns() {
        let dt = 1.0 / 60.0;
        for direct in [true, false] {
            let mut rig = standing_rig();
            let mut sideways = 0.0f32;
            for leg in 0_u8..6 {
                let way = if leg % 2 == 0 { -1.0 } else { 1.0 };
                rig.steer = RigSteer {
                    heading: [0.0, 0.0, way],
                    target_speed: 6.0,
                    turn_speed: 10.0,
                    direct,
                };
                for _ in 0..30 {
                    let before = rig.yaw;
                    let drive = rig.steer_tick(dt);
                    let clip = rig.world_delta([0.0, 0.0, 0.1]);
                    let step = if direct { drive.map(|v| v * dt) } else { clip };
                    assert!(step[2] * way > 0.0, "travels the new way: {step:?}");
                    let turned = math::shortest_turn(before, rig.yaw, core::f32::consts::TAU);
                    assert!(turned.abs() < 10.0 * dt + 1e-5, "{turned}");
                    sideways += step[0];
                    assert!(sideways.abs() < 1e-4, "leg {leg}: {sideways}");
                }
            }
        }
    }

    // With the input let go mid-turn, the body turns the rest of the way and
    // holds still there; placed mid-turn, it keeps the facing it was given.
    #[test]
    fn a_turn_finishes_without_input_unless_the_rig_is_placed() {
        let dt = 1.0 / 60.0;
        let mut rig = standing_rig();
        rig.steer = RigSteer {
            heading: [1.0, 0.0, 0.0],
            turn_speed: 10.0,
            ..RigSteer::default()
        };
        rig.steer_tick(dt);
        rig.steer.heading = [0.0; 3];

        let mut placed = rig.clone();
        placed.place(&rig.placement());
        placed.steer_tick(dt);
        assert_eq!(placed.yaw, rig.yaw);

        for _ in 0..30 {
            rig.steer_tick(dt);
        }
        assert!((rig.yaw - core::f32::consts::FRAC_PI_2).abs() < 1e-6);
        assert_eq!(rig.yaw, rig.travel_yaw);
    }

    // Root-motion drive leaves travel to the clips, and an idle rig eases to
    // an exact stop.
    #[test]
    fn root_motion_drive_travels_nothing_and_idle_comes_to_rest() {
        let mut rig = standing_rig();
        rig.speed = 1.0;
        for _ in 0..120 {
            assert_eq!(rig.steer_tick(1.0 / 60.0), [0.0; 3]);
        }
        assert_eq!(rig.speed, 0.0);
        assert_eq!(rig.yaw, 0.0, "no heading keeps the facing");
    }

    // The blend takes the shorter arc, across the seam at +-pi too.
    #[test]
    fn blend_yaw_takes_the_short_arc() {
        assert_eq!(blend_yaw(0.2, 0.6, 0.0), 0.2);
        assert_eq!(blend_yaw(0.2, 0.6, 1.0), 0.6);
        assert!((blend_yaw(0.2, 0.6, 0.5) - 0.4).abs() < 1e-6);
        let across = blend_yaw(3.0, -3.0, 0.5);
        let half = (core::f32::consts::TAU - 6.0) / 2.0;
        assert!((across - (3.0 + half)).abs() < 1e-5, "{across}");
    }

    // The model matrix draws the blended facing, while root motion maps
    // through the travel one.
    #[test]
    fn the_model_draws_the_blended_facing() {
        let mut rig = standing_rig();
        rig.travel_yaw = core::f32::consts::FRAC_PI_2;
        let m = rig.model();
        assert!(
            (m[2][2] - 1.0).abs() < 1e-6,
            "still drawn at the old facing"
        );
        let d = rig.world_delta([0.0, 0.0, -1.0]);
        assert!((d[0] + 1.0).abs() < 1e-4, "{d:?}");
    }

    #[test]
    fn world_delta_maps_through_rotation_and_scale() {
        // 90-degree yaw + uniform scale 2: local +Z becomes world +X, doubled.
        let pose = crate::simulation::animation::skeleton::JointPose {
            translation: [5.0, 0.0, 1.0],
            rotation_deg: [0.0, 90.0, 0.0],
            scale: [2.0, 2.0, 2.0],
        };
        let rig = CharacterRig::new(
            SkinnedMeshHandle::new(1),
            SkinnedIndex(0),
            pose.to_matrix(),
            0.5,
            0.3,
        );
        assert_eq!(rig.position, [5.0, 0.0, 1.0]);
        let d = rig.world_delta([0.0, 0.0, 1.0]);
        assert!((d[0] - 2.0).abs() < 1e-4, "{d:?}");
        assert!(d[1].abs() < 1e-4 && d[2].abs() < 1e-4, "{d:?}");
    }

    #[test]
    fn yaw_turns_the_front_about_the_vertical() {
        // Yaw pi/2: travel along the front, local +Z, becomes world +X.
        let mut rig = CharacterRig::new(
            SkinnedMeshHandle::new(1),
            SkinnedIndex(0),
            crate::transform::IDENTITY,
            0.5,
            0.3,
        );
        rig.travel_yaw = core::f32::consts::FRAC_PI_2;
        rig.drawn_yaw = rig.travel_yaw;
        let d = rig.world_delta([0.0, 0.0, 1.0]);
        assert!((d[0] - 1.0).abs() < 1e-4, "{d:?}");
        assert!(d[1].abs() < 1e-4 && d[2].abs() < 1e-4, "{d:?}");
        // The model matrix turns the same way.
        let m = rig.model();
        assert!(
            (m[2][0] - 1.0).abs() < 1e-4 && m[2][2].abs() < 1e-4,
            "{m:?}"
        );
        // Yaw composes on top of the authored rotation: with a 90-degree
        // authored yaw as well, the front ends up at world -Z (180 total).
        let pose = crate::simulation::animation::skeleton::JointPose {
            translation: [0.0; 3],
            rotation_deg: [0.0, 90.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        };
        let mut rig = CharacterRig::new(
            SkinnedMeshHandle::new(1),
            SkinnedIndex(0),
            pose.to_matrix(),
            0.5,
            0.3,
        );
        rig.travel_yaw = core::f32::consts::FRAC_PI_2;
        let d = rig.world_delta([0.0, 0.0, 1.0]);
        assert!((d[2] + 1.0).abs() < 1e-4, "{d:?}");
        assert!(d[0].abs() < 1e-4 && d[1].abs() < 1e-4, "{d:?}");
    }

    #[test]
    fn model_replaces_translation_only() {
        let pose = crate::simulation::animation::skeleton::JointPose {
            translation: [1.0, 2.0, 3.0],
            rotation_deg: [0.0, 45.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        };
        let mut rig = CharacterRig::new(
            SkinnedMeshHandle::new(1),
            SkinnedIndex(0),
            pose.to_matrix(),
            0.5,
            0.3,
        );
        rig.position = [9.0, 2.0, -4.0];
        let m = rig.model();
        assert_eq!([m[3][0], m[3][1], m[3][2]], [9.0, 2.0, -4.0]);
        // Rotation/scale columns untouched.
        assert_eq!(m[0], rig.base_model[0]);
        assert_eq!(m[1], rig.base_model[1]);
        assert_eq!(m[2], rig.base_model[2]);
    }
}
