//! Runtime entity spawn: instantiate a copy of an existing placement at a new
//! transform and give it the components and (optionally) the Lifetime the copy
//! needs to live in the world.
//!
//! What a copy's draw slot is comes from a host, through the `clone_slot` /
//! `acquire_slot` seams: a slot index is a renderer's to allocate, and it is
//! the one thing here that is. Everything else (which components a copy
//! carries, when a Spawner is due, when a Lifetime is up) is the world's, so
//! it lives with the world.

use crate::gfx::render_types::{DrawIndex, SkinnedIndex};
use concinnity_core::memory::InlineVec;

use crate::components::{
    BodyDynamics, Collider, GlobalTransform, Identity, Lifetime, MeshRenderer, ModelRenderer,
    Pickup, PropInstance, RenderHandle, SkeletonPose, SpawnRequest, SpawnedFrom, Spawner,
    Transform,
};
use crate::ecs::asset_id::AssetId;
use crate::ecs::{Entity, FrameVec, PipelineContext};
use crate::render::frame::queues::ActiveRenderQueues;

/// Make the entity a copy will be built on ahead of its [`SpawnRequest`], at
/// `transform`, so it can be addressed and moved before the copy exists. `None`
/// in a world with no renderer, where nothing creates copies.
pub fn reserve_copy(ctx: &mut PipelineContext<'_>, transform: Transform) -> Option<Entity> {
    ActiveRenderQueues::get(ctx.resources)?;
    let entity = ctx.components.spawn();
    ctx.insert(entity, transform);
    Some(entity)
}

// Where the copy `request` asks for goes. `None` when its reserved entity has
// been despawned, so there is nothing left to copy into.
fn placement(ctx: &PipelineContext<'_>, request: &SpawnRequest) -> Option<Transform> {
    match request.entity {
        Some(entity) => ctx.get::<Transform>(entity).copied(),
        None => Some(request.transform),
    }
}

// The copy's entity, placed at `transform`: the reserved one, or a new one.
fn placed_entity(
    ctx: &mut PipelineContext<'_>,
    request: &SpawnRequest,
    transform: Transform,
) -> Entity {
    request.entity.unwrap_or_else(|| {
        let entity = ctx.components.spawn();
        ctx.insert(entity, transform);
        entity
    })
}

/// Instantiate the runtime copy of `template`'s renderable `request` asks for:
/// clone each of its backend draw slots at the copy's placement through
/// `clone_slot`, then build an entity carrying the cloned slots, a copy of the
/// template's renderer, the placement, and an optional Lifetime.
///
/// `clone_slot(src_draw_idx, model)` returns the new backend slot index (a
/// vacated slot reused, or a freshly appended one); it is the seam a host wires
/// to its own allocator. When the request has a name the new entity is identified by it
/// (see `PipelineContext::identify`) so it can later be addressed like an
/// authored placement; transient spawns (a Spawner's churn) have none. Returns the
/// copy's entity, or None when the template has no draw slots to copy, a clone
/// fails, or the request's reserved entity is gone.
pub fn spawn_from_template(
    ctx: &mut PipelineContext<'_>,
    template: Entity,
    request: &SpawnRequest,
    mut clone_slot: impl FnMut(DrawIndex, [[f32; 4]; 4]) -> Option<DrawIndex>,
) -> Option<Entity> {
    let src_slots: InlineVec<DrawIndex> =
        ctx.get::<RenderHandle>(template).map(|h| h.draws.clone())?;
    if src_slots.is_empty() {
        return None;
    }
    let transform = placement(ctx, request)?;
    let model = transform.model_matrix();
    let mut draws = InlineVec::new();
    for src in src_slots {
        draws.push(clone_slot(src, model)?);
    }

    // Copy whichever renderer the template carries so the new entity is a
    // first-class renderable for every system that joins on it, plus its
    // physics components so the physics system builds it a body.
    let mesh_renderer = ctx.get::<MeshRenderer>(template).cloned();
    let model_renderer = ctx.get::<ModelRenderer>(template).cloned();
    let collider = ctx.get::<Collider>(template).cloned();
    let body_dynamics = ctx.get::<BodyDynamics>(template).copied();
    let pickup = ctx.get::<Pickup>(template).is_some();
    let prop_instance = ctx.get::<PropInstance>(template).is_some();
    // A copy of a copy came from the placement the first one did.
    let spawned_from = ctx
        .get::<SpawnedFrom>(template)
        .copied()
        .or_else(|| ctx.get::<Identity>(template).map(|i| SpawnedFrom(i.id())));

    let entity = placed_entity(ctx, request, transform);
    ctx.insert(entity, GlobalTransform(model));
    ctx.insert(entity, RenderHandle { draws });
    if let Some(renderer) = mesh_renderer {
        ctx.insert(entity, renderer);
    } else if let Some(renderer) = model_renderer {
        ctx.insert(entity, renderer);
    }
    if let Some(collider) = collider {
        ctx.insert(entity, collider);
    }
    if let Some(spawned_from) = spawned_from {
        ctx.insert(entity, spawned_from);
    }
    if let Some(body_dynamics) = body_dynamics {
        ctx.insert(entity, body_dynamics);
    }
    if pickup {
        ctx.insert(entity, Pickup);
    }
    if prop_instance {
        ctx.insert(entity, PropInstance);
    }
    if let Some(secs) = request.lifetime_secs {
        ctx.insert(entity, Lifetime { remaining: secs });
    }
    if let Some(name) = request.name {
        ctx.identify(entity, name);
    }
    Some(entity)
}

/// Instantiate the runtime copy of a skinned `template` (a `SkinnedMesh`'s
/// `SkeletonPose` entity) `request` asks for.
///
/// Unlike the static path, a skinned instance is not a cloned draw slot: it
/// claims one of the template's pre-reserved hidden bind-pose copies through
/// `acquire_slot`, which reveals it and returns its skinned index. The new
/// entity carries its own `SkeletonPose` (so an animation system drives it, keyed
/// on the shared mesh id, in lockstep with the template), a Transform (so the
/// per-frame model push can move it), and an optional Lifetime. When the request
/// has a name the instance is identified by it so it can be addressed (e.g.
/// despawned). Returns the copy's entity, or None when the template is not
/// skinned, its instance pool is exhausted, or the request's reserved entity is
/// gone.
pub fn spawn_skinned_from_template(
    ctx: &mut PipelineContext<'_>,
    template: Entity,
    request: &SpawnRequest,
    mut acquire_slot: impl FnMut(SkinnedIndex, [[f32; 4]; 4]) -> Option<SkinnedIndex>,
) -> Option<Entity> {
    let transform = placement(ctx, request)?;
    let template_pose = ctx.get::<SkeletonPose>(template)?;
    let model = transform.model_matrix();
    let skinned_index = acquire_slot(template_pose.skinned_index, model)?;
    let pose = template_pose.clone_for_slot(skinned_index);

    let prop_instance = ctx.get::<PropInstance>(template).is_some();

    let entity = placed_entity(ctx, request, transform);
    ctx.insert(entity, pose);
    if prop_instance {
        ctx.insert(entity, PropInstance);
    }
    if let Some(secs) = request.lifetime_secs {
        ctx.insert(entity, Lifetime { remaining: secs });
    }
    if let Some(name) = request.name {
        ctx.identify(entity, name);
    }
    Some(entity)
}

/// Advance every Spawner's clock by `dt` and return the transient copies now
/// due, in frame scratch, for the caller to spawn.
///
/// A spawner emits one copy per whole `interval` elapsed (so a long frame that
/// crosses several intervals catches up), up to [`Spawner::MAX_PER_TICK`], at
/// the spawner entity's own Transform. A non-positive interval is inert (never spawns). A zero
/// `lifetime` means the copy is not auto-removed; otherwise it carries that
/// countdown.
pub fn tick_spawners<'a>(ctx: &mut PipelineContext<'a>, dt: f32) -> FrameVec<'a, SpawnRequest> {
    let frame = ctx.frame;
    // Advance every spawner's clock in place, recording only the ones that
    // crossed at least one interval this step (template, lifetime, and how many
    // copies are due). Every spawner could fire, so the reservation is exact.
    let mut fired = frame.vec::<(Entity, AssetId, f32, u32)>(ctx.query::<Spawner>().len());
    for (entity, spawner) in ctx.query_mut_with_entity::<Spawner>() {
        let count = spawner.advance(dt);
        if count > 0 {
            fired.push((entity, spawner.template, spawner.lifetime, count));
        }
    }
    // Resolve each fired spawner's placement (its Transform) now that the mutable
    // Spawner borrow is released, and expand to one request per copy.
    let mut due = frame.vec::<SpawnRequest>(
        fired
            .iter()
            .map(|&(.., count)| count as usize)
            .sum::<usize>(),
    );
    for &(entity, template, lifetime, count) in &fired {
        let transform = ctx.get::<Transform>(entity).copied().unwrap_or_default();
        for _ in 0..count {
            due.push(SpawnRequest {
                template,
                name: None,
                entity: None,
                transform,
                lifetime_secs: (lifetime > 0.0).then_some(lifetime),
            });
        }
    }
    due
}

/// Decrement every Lifetime by `dt` and return the entities whose countdown
/// reached zero this step, in frame scratch, for the caller to despawn.
///
/// Entities still alive keep their decremented remaining. Returning the expired
/// list (rather than despawning inline, which would mutate storage
/// mid-iteration) lets the caller route each expiry through the same despawn
/// cascade a `DespawnRequest` uses.
pub fn tick_lifetimes<'a>(ctx: &mut PipelineContext<'a>, dt: f32) -> FrameVec<'a, Entity> {
    let mut expired = ctx.frame.vec::<Entity>(ctx.query::<Lifetime>().len());
    for (entity, life) in ctx.query_mut_with_entity::<Lifetime>() {
        life.remaining -= dt;
        if life.remaining <= 0.0 {
            expired.push(entity);
        }
    }
    expired
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    use crate::ecs::{SkinnedMeshHandle, World};
    use crate::render::slots::draw_slot::DrawSlotAllocator;
    use crate::render::slots::skinned_pool::SkinnedInstancePool;
    use crate::simulation::animation::skeleton::Skeleton;

    // Build an isolated PipelineContext over a fresh world, mirroring the
    // despawn tests, so the spawn/despawn loop can run without a backend.
    fn run<R>(body: impl FnOnce(&mut PipelineContext<'_>) -> R) -> R {
        body(&mut World::new().context())
    }

    #[test]
    fn spawned_copy_carries_the_template_physics_components() {
        run(|ctx| {
            let template = ctx.components.spawn();
            ctx.insert(template, Transform::default());
            ctx.insert(
                template,
                MeshRenderer {
                    mesh: None,
                    material: None,
                    cull_distance: 0.0,
                },
            );
            ctx.insert(
                template,
                RenderHandle {
                    draws: [DrawIndex(0)].into(),
                },
            );
            ctx.insert(
                template,
                Collider(crate::components::PropCollider {
                    radius: 0.4,
                    ..Default::default()
                }),
            );
            ctx.insert(
                template,
                BodyDynamics {
                    mass: 2.5,
                    ..Default::default()
                },
            );
            ctx.insert(template, Pickup);
            ctx.identify(template, AssetId(9));

            let mut alloc = DrawSlotAllocator::with_len(1);
            let spawned =
                spawn_from_template(ctx, template, &SpawnRequest::default(), |_src, _model| {
                    Some(alloc.allocate().slot())
                })
                .expect("spawn");

            assert_eq!(
                ctx.get::<Collider>(spawned).map(|c| c.0.radius),
                Some(0.4),
                "the collider is copied"
            );
            assert_eq!(
                ctx.get::<BodyDynamics>(spawned).map(|b| b.mass),
                Some(2.5),
                "the dynamic-body parameters are copied"
            );
            assert!(ctx.get::<Pickup>(spawned).is_some(), "the tag is copied");
            assert_eq!(
                ctx.get::<SpawnedFrom>(spawned).map(|from| from.0),
                Some(AssetId(9)),
                "the copy names its template"
            );
            ctx.identify(spawned, AssetId(10));
            let again =
                spawn_from_template(ctx, spawned, &SpawnRequest::default(), |_src, _model| {
                    Some(alloc.allocate().slot())
                })
                .expect("spawn from the copy");
            assert_eq!(
                ctx.get::<SpawnedFrom>(again).map(|from| from.0),
                Some(AssetId(9)),
                "a copy of the copy names the same one"
            );
        });
    }

    #[test]
    fn freed_draw_slot_is_reused_by_the_next_spawn() {
        run(|ctx| {
            // A template placement occupying draw slot 0.
            let template = ctx.components.spawn();
            ctx.insert(template, Transform::default());
            ctx.insert(
                template,
                MeshRenderer {
                    mesh: None,
                    material: None,
                    cull_distance: 0.0,
                },
            );
            ctx.insert(
                template,
                RenderHandle {
                    draws: [DrawIndex(0)].into(),
                },
            );

            // The backend starts with one live slot (the template's).
            let mut alloc = DrawSlotAllocator::with_len(1);

            // First spawn appends a fresh slot past the template's.
            let first = spawn_from_template(
                ctx,
                template,
                &SpawnRequest {
                    name: Some(AssetId(1)),
                    lifetime_secs: Some(0.5),
                    ..SpawnRequest::default()
                },
                |_src, _model| Some(alloc.allocate().slot()),
            )
            .expect("first spawn");
            let first_slot = ctx.get::<RenderHandle>(first).unwrap().draws.clone();
            assert_eq!(
                first_slot,
                vec![DrawIndex(1)],
                "first spawn appended slot 1"
            );

            // Its Lifetime expires; the expiry frees the slot like a despawn's
            // retire -> free does, then despawns the entity.
            let expired = tick_lifetimes(ctx, 1.0);
            assert_eq!(&*expired, &[first], "the short-lived spawn expired");
            let freed: Vec<DrawIndex> = ctx.get::<RenderHandle>(first).unwrap().draws.to_vec();
            for slot in &freed {
                alloc.free(*slot);
            }
            ctx.despawn(first);
            assert!(ctx.get::<RenderHandle>(first).is_none(), "first despawned");

            // The next spawn reuses the freed slot instead of growing the vec.
            let second = spawn_from_template(
                ctx,
                template,
                &SpawnRequest {
                    name: Some(AssetId(2)),
                    ..SpawnRequest::default()
                },
                |_src, _model| Some(alloc.allocate().slot()),
            )
            .expect("second spawn");
            let second_slot = ctx.get::<RenderHandle>(second).unwrap().draws.clone();
            assert_eq!(
                second_slot, freed,
                "the freed draw slot must be recycled by the next spawn"
            );
        });
    }

    #[test]
    fn skinned_spawn_claims_and_recycles_a_pooled_slot() {
        run(|ctx| {
            // A skinned template at draw slot 0 with two pre-reserved hidden
            // copies (slots 1 and 2) in the pool.
            let template = ctx.components.spawn();
            ctx.insert(
                template,
                SkeletonPose::new(
                    SkinnedMeshHandle::new(10),
                    SkinnedIndex(0),
                    Skeleton::new(Vec::new()),
                ),
            );
            let mut pool = SkinnedInstancePool::new();
            pool.reserve(SkinnedIndex(0), SkinnedIndex(1));
            pool.reserve(SkinnedIndex(0), SkinnedIndex(2));

            // The spawn claims a pooled copy and the new entity points at it.
            let first = spawn_skinned_from_template(
                ctx,
                template,
                &SpawnRequest {
                    name: Some(AssetId(11)),
                    lifetime_secs: Some(0.5),
                    ..SpawnRequest::default()
                },
                |template_idx, _model| pool.acquire(template_idx),
            )
            .expect("first skinned spawn");
            let first_slot = ctx.get::<SkeletonPose>(first).unwrap().skinned_index;
            assert_eq!(
                ctx.get::<SkeletonPose>(first).unwrap().mesh_id,
                SkinnedMeshHandle::new(10),
                "the instance shares the template's mesh id so it animates with it"
            );

            // Its Lifetime expires; the expiry releases the slot to the pool like
            // a despawn's retire does, then despawns the entity.
            let expired = tick_lifetimes(ctx, 1.0);
            assert_eq!(&*expired, &[first]);
            pool.release(first_slot);
            ctx.despawn(first);

            // The next spawn recycles the freed slot instead of a fresh one.
            let second = spawn_skinned_from_template(
                ctx,
                template,
                &SpawnRequest::default(),
                |template_idx, _model| pool.acquire(template_idx),
            )
            .expect("second skinned spawn");
            assert_eq!(
                ctx.get::<SkeletonPose>(second).unwrap().skinned_index,
                first_slot,
                "the freed skinned slot must be recycled by the next spawn"
            );
        });
    }

    // A copy is placed by its own Transform, never by the template's rig.
    #[test]
    fn a_skinned_copy_of_a_character_has_no_rig() {
        use crate::components::CharacterRig;
        run(|ctx| {
            let (mesh, index) = (SkinnedMeshHandle::new(10), SkinnedIndex(0));
            let template = ctx.components.spawn();
            ctx.insert(
                template,
                SkeletonPose::new(mesh, index, Skeleton::new(Vec::new())),
            );
            ctx.insert(
                template,
                CharacterRig::new(mesh, index, crate::transform::IDENTITY, 0.6, 0.3),
            );
            let copy = spawn_skinned_from_template(
                ctx,
                template,
                &SpawnRequest::default(),
                |_template, _model| Some(SkinnedIndex(1)),
            )
            .expect("a skinned copy");
            assert!(ctx.get::<CharacterRig>(copy).is_none());
            assert!(ctx.get::<Transform>(copy).is_some());
        });
    }

    #[test]
    fn skinned_spawn_with_exhausted_pool_returns_none() {
        run(|ctx| {
            let template = ctx.components.spawn();
            ctx.insert(
                template,
                SkeletonPose::new(
                    SkinnedMeshHandle::new(10),
                    SkinnedIndex(0),
                    Skeleton::new(Vec::new()),
                ),
            );
            // A template that reserved no instances has nothing to claim.
            let mut pool = SkinnedInstancePool::new();
            let spawned = spawn_skinned_from_template(
                ctx,
                template,
                &SpawnRequest::default(),
                |template_idx, _model| pool.acquire(template_idx),
            );
            assert!(spawned.is_none(), "an exhausted pool drops the spawn");
        });
    }

    #[test]
    fn spawn_identifies_the_named_instance() {
        run(|ctx| {
            let template = ctx.components.spawn();
            ctx.insert(template, Transform::default());
            ctx.insert(
                template,
                RenderHandle {
                    draws: [DrawIndex(0)].into(),
                },
            );
            let mut alloc = DrawSlotAllocator::with_len(1);

            let spawned = spawn_from_template(
                ctx,
                template,
                &SpawnRequest {
                    name: Some(AssetId(42)),
                    ..SpawnRequest::default()
                },
                |_src, _model| Some(alloc.allocate().slot()),
            )
            .expect("spawn");

            assert_eq!(ctx.entity_of(AssetId(42)), Some(spawned));
            assert_eq!(
                ctx.get::<Identity>(spawned).map(|i| i.id()),
                Some(AssetId(42))
            );
        });
    }

    #[test]
    fn spawner_emits_one_copy_per_interval_elapsed() {
        run(|ctx| {
            let spawner = ctx.components.spawn();
            ctx.insert(
                spawner,
                Transform {
                    position: [1.0, 2.0, 3.0],
                    ..Transform::default()
                },
            );
            ctx.insert(
                spawner,
                Spawner {
                    template: AssetId(7),
                    interval: 1.0,
                    lifetime: 2.0,
                    elapsed: 0.0,
                    count: 0,
                },
            );

            // Below the interval: nothing due, but the clock advances.
            assert!(tick_spawners(ctx, 0.5).is_empty());
            // Crossing the interval emits one, carrying the lifetime + template
            // and the spawner's own position.
            let due = tick_spawners(ctx, 0.6);
            assert_eq!(due.len(), 1);
            assert_eq!(due[0].template, AssetId(7));
            assert_eq!(due[0].lifetime_secs, Some(2.0));
            assert_eq!(due[0].transform.position, [1.0, 2.0, 3.0]);
            // A long frame crossing several intervals catches up.
            assert_eq!(tick_spawners(ctx, 2.5).len(), 2);
            assert_eq!(ctx.get::<Spawner>(spawner).unwrap().count, 3);
        });
    }

    #[test]
    fn spawner_with_nonpositive_interval_is_inert() {
        run(|ctx| {
            let spawner = ctx.components.spawn();
            ctx.insert(spawner, Transform::default());
            ctx.insert(
                spawner,
                Spawner {
                    template: AssetId(7),
                    interval: 0.0,
                    lifetime: 0.0,
                    elapsed: 0.0,
                    count: 0,
                },
            );
            assert!(tick_spawners(ctx, 100.0).is_empty());
        });
    }

    #[test]
    fn tick_only_expires_elapsed_lifetimes() {
        run(|ctx| {
            let short = ctx.components.spawn();
            ctx.insert(short, Lifetime { remaining: 0.1 });
            let long = ctx.components.spawn();
            ctx.insert(long, Lifetime { remaining: 5.0 });

            let expired = tick_lifetimes(ctx, 0.2);
            assert_eq!(&*expired, &[short], "only the short lifetime expired");
            // The survivor's clock advanced but it is still alive.
            assert_eq!(ctx.get::<Lifetime>(long).unwrap().remaining, 4.8);
        });
    }
}
