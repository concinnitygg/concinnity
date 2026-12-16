//! Live addition and removal of a `Prop`. A new prop is placed the way the
//! world's load places one and draws by copying the draw slots of a running
//! prop that shows the same mesh or model; its own material and view-distance
//! cutoff are then written onto the copies. A removed prop's draw slots are
//! retired and it is despawned with its descendants.
//!
//! A copied draw is never culled, and a backend that cannot reuse the slots the
//! world was built with leaves a removed prop's slots idle.

use alloc::vec::Vec;
use core::fmt;

use concinnity_core::memory::InlineVec;

use crate::components::{
    GlobalTransform, Hidden, MeshRenderer, ModelRenderer, Prop, PropInstance, RenderHandle,
    Transform,
};
use crate::ecs::asset_id::AssetId;
use crate::ecs::{Entity, World, decompose};
use crate::gfx::render_types::DrawIndex;
use crate::render::frame::queues::ActiveRenderQueues;
use crate::render::spawn::{despawn_subtree, record_clone_static};

use super::{draw, has_queue};

/// Why a prop cannot be added or removed live.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlacementError {
    /// The world has no renderer to record draws into.
    NoRenderer,
    /// The prop is parented to another placement.
    Parented,
    /// The prop belongs to a Scene.
    InScene,
    /// The template draws nothing.
    NoDraws,
    /// The prop's material does not load.
    UnknownMaterial,
    /// The prop's material draws in another pass than the template's.
    OtherPass,
    /// The renderer cannot rewrite the copied draws.
    CannotRewrite,
    /// The id already names a live entity, or no id is left to mint.
    IdTaken,
}

impl fmt::Display for PlacementError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NoRenderer => "the world has no renderer",
            Self::Parented => "it has a parent",
            Self::InScene => "it belongs to a scene",
            Self::NoDraws => "the prop it copies draws nothing",
            Self::UnknownMaterial => "its material does not load",
            Self::OtherPass => "its material draws in another pass",
            Self::CannotRewrite => "the renderer cannot rewrite its draws",
            Self::IdTaken => "its id is taken",
        })
    }
}

/// A running prop whose draws a copy of `prop` can take: one showing the same
/// mesh or model, with draws and not hidden.
pub fn template(world: &World, prop: &Prop) -> Option<Entity> {
    let shows = |entity: Entity| match prop.model {
        Some(model) => world
            .get::<ModelRenderer>(entity)
            .is_some_and(|r| r.model == model.id()),
        None => {
            prop.mesh.is_some()
                && world
                    .get::<MeshRenderer>(entity)
                    .is_some_and(|r| r.mesh == prop.mesh)
        }
    };
    world
        .query_with_entity::<PropInstance>()
        .map(|(entity, _)| entity)
        .find(|&entity| {
            shows(entity)
                && world.get::<Hidden>(entity).is_none()
                && draws_of(world, entity).is_some_and(|draws| !draws.is_empty())
        })
}

/// Add `prop` to the running world, drawn by copies of `template`'s draws, and
/// identify it as `id`, or a freshly minted id when `None`. Nothing is touched
/// when it is refused.
///
/// # Errors
///
/// Returns why the prop cannot be added live.
pub fn add_prop(
    world: &mut World,
    prop: &Prop,
    template: Entity,
    id: Option<AssetId>,
) -> Result<(AssetId, Entity), PlacementError> {
    if prop.parent.is_some() {
        return Err(PlacementError::Parented);
    }
    if prop.scene.is_some() {
        return Err(PlacementError::InScene);
    }
    if !has_queue(world) {
        return Err(PlacementError::NoRenderer);
    }
    let sources = draws_of(world, template).unwrap_or_default();
    if sources.is_empty() {
        return Err(PlacementError::NoDraws);
    }
    let material = new_material(world, prop, template)?;
    let cull_distance = template_cull_distance(world, template) != Some(prop.cull_distance);
    if (material.is_some() || cull_distance) && !draw::is_available(world) {
        return Err(PlacementError::CannotRewrite);
    }
    if id.is_some_and(|id| world.entity_of(id).is_some()) {
        return Err(PlacementError::IdTaken);
    }

    // Spawns the way `simulation::spawn::spawn_from_template` does; keep the
    // two in step.
    let mut ctx = world.context();
    let id = match id {
        Some(id) => id,
        None => ctx.mint_id().map_err(|_| PlacementError::IdTaken)?,
    };
    let transform = Transform {
        position: prop.position,
        rotation_deg: prop.rotation_deg,
        scale: prop.scale,
    };
    let model = transform.model_matrix();
    let draws: InlineVec<DrawIndex> = ActiveRenderQueues::with(ctx.resources, |queues| {
        sources
            .iter()
            .map(|&src| record_clone_static(&mut queues.ops, &mut queues.slots, src, model))
            .collect()
    })
    .ok_or(PlacementError::NoRenderer)?;
    let entity = ctx.components.spawn();
    decompose::place(&mut ctx, entity, prop);
    ctx.insert(entity, GlobalTransform(model));
    ctx.insert(entity, RenderHandle { draws });
    ctx.identify(entity, id);

    // Both were asked above, so neither refuses here.
    if let Some(material) = material {
        draw::apply_material(world, entity, material);
    }
    if cull_distance {
        draw::apply_cull_distance(world, entity, prop.cull_distance);
    }
    Ok((id, entity))
}

/// Remove `entity` and its descendants from the running world, retiring their
/// draw slots. Returns the retired slots.
///
/// # Errors
///
/// Returns [`PlacementError::NoRenderer`] when they own draws and the world has
/// no renderer to retire them in.
pub fn remove(world: &mut World, entity: Entity) -> Result<Vec<DrawIndex>, PlacementError> {
    let mut ctx = world.context();
    let subtree = crate::render::spawn::collect_subtree(&ctx, entity);
    let retired: Vec<DrawIndex> = subtree
        .iter()
        .filter_map(|&e| ctx.get::<RenderHandle>(e))
        .flat_map(|h| h.draws.iter().copied())
        .collect();
    match ActiveRenderQueues::take(ctx.resources) {
        Some(mut queues) => {
            despawn_subtree(&mut ctx, &mut queues.ops, &mut queues.slots, entity);
            ActiveRenderQueues::put(ctx.resources, queues);
        }
        None if retired.is_empty() => {
            for e in subtree {
                ctx.despawn(e);
            }
        }
        None => return Err(PlacementError::NoRenderer),
    }
    Ok(retired)
}

// The material a copy of `template` must be rewritten to so it draws `prop`'s:
// `None` when the copies already draw it, or the prop is drawn from a model.
fn new_material(
    world: &World,
    prop: &Prop,
    template: Entity,
) -> Result<Option<draw::DrawMaterial>, PlacementError> {
    if prop.model.is_some() {
        return Ok(None);
    }
    let want = draw::material_of(world, prop.material).ok_or(PlacementError::UnknownMaterial)?;
    let have = draw::drawn_material(world, template).ok_or(PlacementError::UnknownMaterial)?;
    if want.handle() == have.handle() {
        return Ok(None);
    }
    if !have.swappable_with(&want) {
        return Err(PlacementError::OtherPass);
    }
    Ok(Some(want))
}

fn template_cull_distance(world: &World, template: Entity) -> Option<f32> {
    world
        .get::<MeshRenderer>(template)
        .map(|r| r.cull_distance)
        .or_else(|| {
            world
                .get::<ModelRenderer>(template)
                .map(|r| r.cull_distance)
        })
}

fn draws_of(world: &World, entity: Entity) -> Option<InlineVec<DrawIndex>> {
    world.get::<RenderHandle>(entity).map(|h| h.draws.clone())
}

#[cfg(test)]
mod tests;
