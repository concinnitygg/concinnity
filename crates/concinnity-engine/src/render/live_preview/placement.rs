//! Live addition and removal of a `Prop`. A new prop is placed the way the
//! world's load places one and draws by copying the draw slots of a running
//! prop that shows the same mesh or model; its own material and view-distance
//! cutoff are then written onto the copies. A removed prop's draw slots are
//! retired and it is despawned with its descendants.
//!
//! A prop whose mesh or model no running prop draws draws meshes placed for it
//! in the renderer's headroom instead, through draws of its own: one for a
//! mesh, one per sub-mesh for a model.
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
use crate::ecs::{Entity, MaterialHandle, World, decompose};
use crate::gfx::render_types::DrawIndex;
use crate::render::backend::{MeshDraw, PlacedMesh};
use crate::render::frame::queues::{ActiveRenderQueues, RenderQueues};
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
    check_placeable(world, prop, id)?;
    let sources = draws_of(world, template).unwrap_or_default();
    if sources.is_empty() {
        return Err(PlacementError::NoDraws);
    }
    let material = new_material(world, prop, template)?;
    let cull_distance = template_cull_distance(world, template) != Some(prop.cull_distance);
    if (material.is_some() || cull_distance) && !draw::is_available(world) {
        return Err(PlacementError::CannotRewrite);
    }
    let (id, entity) = spawn(world, prop, id, |queues, model| {
        sources
            .iter()
            .map(|&src| record_clone_static(&mut queues.ops, &mut queues.slots, src, model))
            .collect()
    })?;

    // Both were asked above, so neither refuses here.
    if let Some(material) = material {
        draw::apply_material(world, entity, material);
    }
    if cull_distance {
        draw::apply_cull_distance(world, entity, prop.cull_distance);
    }
    Ok((id, entity))
}

/// One part of a prop drawing meshes of its own: a mesh
/// [`DrawStreaming::place_live_mesh`](crate::render::backend::DrawStreaming::place_live_mesh)
/// placed, and the material it draws with. A prop drawing a mesh has one part
/// under its own material; one drawing a model has a part per sub-mesh, under
/// the sub-mesh's.
#[derive(Debug, Clone)]
pub struct DrawnPart {
    /// The placed geometry.
    pub mesh: PlacedMesh,
    /// The material it draws with; `None` draws the default.
    pub material: Option<MaterialHandle>,
}

/// Whether `prop` can be added live as `id` drawing meshes of its own under
/// `materials`, one per part, the checks [`add_prop_drawing`] makes: ask
/// before placing its meshes, so a refusal leaves the headroom untouched.
///
/// # Errors
///
/// Returns why the prop cannot be added live.
pub fn check_drawing(
    world: &World,
    prop: &Prop,
    materials: impl IntoIterator<Item = Option<MaterialHandle>>,
    id: Option<AssetId>,
) -> Result<(), PlacementError> {
    check_placeable(world, prop, id)?;
    for material in materials {
        drawing_material(world, material)?;
    }
    Ok(())
}

/// Add `prop` to the running world drawing `parts`, a draw for each under the
/// part's material and the prop's view-distance cutoff. Identify it as `id`,
/// or a freshly minted id when `None`. Nothing is touched when it is refused;
/// [`check_drawing`] asks the same before the meshes are placed.
///
/// # Errors
///
/// Returns why the prop cannot be added live.
pub fn add_prop_drawing(
    world: &mut World,
    prop: &Prop,
    parts: &[DrawnPart],
    id: Option<AssetId>,
) -> Result<(AssetId, Entity), PlacementError> {
    check_placeable(world, prop, id)?;
    let draws = parts
        .iter()
        .map(|part| {
            let entry = drawing_material(world, part.material)?.entry();
            Ok(MeshDraw {
                mesh: part.mesh.clone(),
                model: [[0.0; 4]; 4],
                texture_slot: entry.albedo_slot,
                normal_map_slot: entry.normal_map_slot,
                material: entry.uniforms,
                shader_bucket: entry.shader_bucket,
                cull_distance: prop.cull_distance,
            })
        })
        .collect::<Result<Vec<_>, PlacementError>>()?;
    spawn(world, prop, id, |queues, model| {
        draws
            .into_iter()
            .map(|mut draw| {
                draw.model = model;
                let dst = queues.slots.allocate_draw();
                queues.ops.record_fallible(move |backend| {
                    backend
                        .add_mesh_draw(&draw, dst)
                        .map_err(|e| e.context(format_args!("live prop: draw {}", dst.slot())))
                });
                dst.slot()
            })
            .collect()
    })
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

// Whether `prop` can be placed live as `id`: it has no parent and no Scene,
// the world has a renderer to record its draws, and `id` names no entity.
fn check_placeable(world: &World, prop: &Prop, id: Option<AssetId>) -> Result<(), PlacementError> {
    if prop.parent.is_some() {
        return Err(PlacementError::Parented);
    }
    if prop.scene.is_some() {
        return Err(PlacementError::InScene);
    }
    if !has_queue(world) {
        return Err(PlacementError::NoRenderer);
    }
    if id.is_some_and(|id| world.entity_of(id).is_some()) {
        return Err(PlacementError::IdTaken);
    }
    Ok(())
}

// The material a part of a prop added live with meshes of its own draws with.
// A runtime draw reaches only the passes every draw takes: the backends gather
// see-through glass once at startup and route ground-shading Shaders by the
// loaded ones, so a material needing either is refused. A transparent one that
// is not see-through is routed like an opaque one, so a runtime draw takes it.
fn drawing_material(
    world: &World,
    material: Option<MaterialHandle>,
) -> Result<draw::DrawMaterial, PlacementError> {
    let material = draw::material_of(world, material).ok_or(PlacementError::UnknownMaterial)?;
    if !material.plain_pass() {
        return Err(PlacementError::OtherPass);
    }
    Ok(material)
}

// Spawn `prop` as `id`, or a freshly minted id, with the draws `record` records
// for its model matrix. Spawns the way `simulation::spawn::spawn_from_template`
// does; keep the two in step.
fn spawn(
    world: &mut World,
    prop: &Prop,
    id: Option<AssetId>,
    record: impl FnOnce(&mut RenderQueues, [[f32; 4]; 4]) -> InlineVec<DrawIndex>,
) -> Result<(AssetId, Entity), PlacementError> {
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
    let draws = ActiveRenderQueues::with(ctx.resources, |queues| record(queues, model))
        .ok_or(PlacementError::NoRenderer)?;
    let entity = ctx.components.spawn();
    decompose::place(&mut ctx, entity, prop);
    ctx.insert(entity, GlobalTransform(model));
    ctx.insert(entity, RenderHandle { draws });
    ctx.identify(entity, id);
    Ok((id, entity))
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
