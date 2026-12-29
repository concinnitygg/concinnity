// The character-rig drive: one kinematic capsule per `CharacterRig`, turned and
// eased toward its steer and moved each tick by its `RootMotionEvent`
// displacement, its direct drive and gravity, with the blended position written
// back for rendering.

use alloc::vec::Vec;

use crate::simulation::physics::{
    BodyHandle, CharacterCapsule, CharacterMoveInput, LayerMask, Simulation,
};

use crate::components::{CharacterRig, RootMotionEvent};
use crate::ecs::{Entity, EventCursor, PipelineContext, SkinnedMeshHandle};
use crate::simulation::animation::character_rig::blend_yaw;
use concinnity_core::math::vec3::{add, length, scale, sub};

use super::interp::PointInterp;

// How far apart, in meters, rounding may leave one position carried through
// the same frame moves twice, once move by move and once composed.
const CARRY_SLACK: f32 = 0.002;

// Physics-side state for one rig.
#[derive(Debug)]
pub(crate) struct RigPhysics {
    pub target: SkinnedMeshHandle,
    // The entity carrying the rig component, re-found by `target` if it moves.
    entity: Entity,
    pub handle: BodyHandle,
    // The capsule the tick's move is resolved against, resized when the rig
    // component's dimensions change.
    shape: CharacterCapsule,
    // Current vertical velocity (world units/second).
    pub vy: f32,
    // Authoritative simulated capsule center with its render blend snapshots.
    center: PointInterp,
    // The rig's facing after its last tick. A component facing that differs
    // was turned externally and is adopted with no blend.
    ticked_yaw: f32,
    // The rig's facing before its last tick, the start of the render blend.
    previous_yaw: f32,
    // The rig position written back last frame. A component position that
    // differs was moved externally and is adopted with no blend.
    written_pos: Option<[f32; 3]>,
}

impl RigPhysics {
    // Carry the rig's capsule snapshots into another frame. `live` is the rig
    // component's position, already carried: it stands for the one last written
    // back when only rounding tells them apart, so an unmoved rig keeps its
    // motion while one moved from outside since is still seen as moved.
    pub(crate) fn rebase(
        &mut self,
        rebase: &crate::environment::planet::Rebase,
        live: Option<[f32; 3]>,
    ) {
        self.center.rebase(rebase);
        self.written_pos = self.written_pos.map(|p| {
            let carried = rebase.apply_point(p);
            live.filter(|&at| length(sub(at, carried)) <= CARRY_SLACK)
                .unwrap_or(carried)
        });
    }

    // The entity carrying this rig's component, looked up by `target` only when
    // the recorded one no longer carries it.
    pub(crate) fn resolve(&mut self, ctx: &PipelineContext<'_>) -> Option<Entity> {
        if ctx
            .get::<CharacterRig>(self.entity)
            .is_some_and(|r| r.target == self.target)
        {
            return Some(self.entity);
        }
        let (entity, _) = ctx
            .query_with_entity::<CharacterRig>()
            .find(|(_, r)| r.target == self.target)?;
        self.entity = entity;
        Some(entity)
    }
}

// Capsule center for a rig's mesh-origin position: the capsule stands on
// the origin (the mesh's feet).
fn center_of(rig: &CharacterRig) -> [f32; 3] {
    [
        rig.position[0],
        rig.position[1] + rig.half_height + rig.radius,
        rig.position[2],
    ]
}

// Create one kinematic capsule per published `CharacterRig`, filling the
// caller's list so its reserved capacity survives.
pub(crate) fn init_rigs(
    world: &mut Simulation,
    ctx: &PipelineContext<'_>,
    mask: LayerMask,
    rigs: &mut Vec<RigPhysics>,
) {
    rigs.extend(
        ctx.query_with_entity::<CharacterRig>()
            .filter_map(|(entity, rig)| {
                let center = center_of(rig);
                Some(RigPhysics {
                    target: rig.target,
                    entity,
                    handle: world.add_character(rig.half_height, rig.radius, center, mask)?,
                    shape: CharacterCapsule::new(rig.half_height, rig.radius),
                    vy: 0.0,
                    center: PointInterp::new(center),
                    ticked_yaw: rig.yaw,
                    previous_yaw: rig.yaw,
                    written_pos: Some(rig.position),
                })
            }),
    );
}

// Add the root-motion displacements published since last frame (by
// AnimationSystem, which runs after physics; the events queue holds them for
// one cycle) to `pending`, one summed entry per rig. They wait there until a
// tick takes them, so a frame that runs no tick loses none.
pub(crate) fn gather_motions(
    ctx: &PipelineContext<'_>,
    cursor: &mut EventCursor,
    pending: &mut Vec<RootMotionEvent>,
) {
    let Some(ev) = ctx.events::<RootMotionEvent>() else {
        return;
    };
    for motion in ev.read(cursor) {
        match pending.iter_mut().find(|m| m.target == motion.target) {
            Some(sum) => sum.delta = add(sum.delta, motion.delta),
            None => pending.push(*motion),
        }
    }
}

// Remove the capsule of every rig whose entity is gone.
pub(crate) fn reap_rigs(
    world: &mut Simulation,
    ctx: &PipelineContext<'_>,
    rigs: &mut Vec<RigPhysics>,
) {
    rigs.retain_mut(|rig_body| {
        let alive = rig_body.resolve(ctx).is_some();
        if !alive {
            world.remove_body(rig_body.handle);
        }
        alive
    });
}

// Adopt externally moved rig components before the frame's ticks run: a
// position that differs from the one written back last frame was not ours,
// so the capsule snaps to it with no blend across the jump, at rest, and
// drops the root motion and the jump still waiting for a tick. The body is teleported, so
// it neither pushes nor triggers anything between the two places. A facing
// that differs from the last tick's is drawn at once too.
#[expect(
    clippy::float_cmp,
    reason = "change detection: any other facing was written from outside"
)]
pub(crate) fn sync_rigs(
    world: &mut Simulation,
    ctx: &mut PipelineContext<'_>,
    rigs: &mut [RigPhysics],
    pending: &mut Vec<RootMotionEvent>,
) {
    for rig_body in rigs.iter_mut() {
        let Some(rig) = rig_body
            .resolve(ctx)
            .and_then(|e| ctx.get_mut::<CharacterRig>(e))
        else {
            continue;
        };
        if rig_body.ticked_yaw != rig.yaw {
            rig_body.ticked_yaw = rig.yaw;
            rig_body.previous_yaw = rig.yaw;
        }
        if rig_body.written_pos != Some(rig.position) {
            let center = center_of(rig);
            rig_body.center.snap(center);
            world.teleport_body(rig_body.handle, center, [0.0; 3]);
            rig_body.previous_yaw = rig.yaw;
            rig_body.vy = 0.0;
            rig.speed = 0.0;
            rig.jump_velocity = 0.0;
            pending.retain(|m| m.target != rig_body.target);
        }
    }
}

// Advance every rig capsule one fixed tick: the steer's turn and direct drive,
// the root-motion displacement and gravity, resolved against the scene. A rig
// with no motion still settles under gravity.
pub(crate) fn tick_rigs(
    world: &mut Simulation,
    ctx: &mut PipelineContext<'_>,
    rigs: &mut [RigPhysics],
    motions: &[RootMotionEvent],
    dt: f32,
    gravity: f32,
    mask: LayerMask,
) {
    for rig_body in rigs.iter_mut() {
        let Some(entity) = rig_body.resolve(ctx) else {
            continue;
        };
        let Some(rig) = ctx.get_mut::<CharacterRig>(entity) else {
            continue;
        };
        let mut local = [0.0f32; 3];
        for motion in motions.iter().filter(|m| m.target == rig_body.target) {
            local = add(local, motion.delta);
        }
        // Root-motion displacement plus the steer's direct drive.
        rig_body.previous_yaw = rig.yaw;
        let drive = rig.steer_tick(dt);
        rig_body.ticked_yaw = rig.yaw;
        let displacement = add(rig.world_delta(local), scale(drive, dt));
        // A one-shot jump only takes off from the ground; discard it either
        // way so a press cannot latch until the next landing.
        if rig.jump_velocity > 0.0 {
            if rig.grounded {
                rig_body.vy = rig.jump_velocity;
            }
            rig.jump_velocity = 0.0;
        }
        rig_body.vy -= gravity * dt;
        let center = rig_body.center.current();
        let desired = [
            displacement[0],
            displacement[1] + rig_body.vy * dt,
            displacement[2],
        ];
        rig_body.shape.resize(rig.half_height, rig.radius);
        let moved = world.move_character(
            &rig_body.shape,
            &CharacterMoveInput {
                center,
                desired,
                dt,
                exclude: rig_body.handle,
                mask,
            },
        );
        let new_center = add(center, moved.translation);
        world.set_kinematic_translation(rig_body.handle, new_center);
        if moved.grounded && rig_body.vy < 0.0 {
            rig_body.vy = 0.0;
        }
        rig.grounded = moved.grounded;
        rig_body.center.push(new_center);
    }
}

// Write each rig's blended capsule position and facing back to its component
// for the render follow.
#[expect(
    clippy::float_cmp,
    reason = "change detection: write only a moved pose"
)]
pub(crate) fn publish_rigs(ctx: &mut PipelineContext<'_>, rigs: &mut [RigPhysics], alpha: f32) {
    for rig_body in rigs.iter_mut() {
        let Some(entity) = rig_body.resolve(ctx) else {
            continue;
        };
        let Some(rig) = ctx.get_mut::<CharacterRig>(entity) else {
            continue;
        };
        let center = rig_body.center.sample(alpha);
        let new_pos = [
            center[0],
            center[1] - rig.half_height - rig.radius,
            center[2],
        ];
        rig_body.written_pos = Some(new_pos);
        if new_pos != rig.position {
            rig.position = new_pos;
            rig.moved = true;
        }
        let drawn_yaw = blend_yaw(rig_body.previous_yaw, rig.yaw, alpha);
        if drawn_yaw != rig.drawn_yaw {
            rig.drawn_yaw = drawn_yaw;
            rig.moved = true;
        }
    }
}
