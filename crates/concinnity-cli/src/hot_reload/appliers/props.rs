//! A `Prop`. An edit to its transform, its material or its view-distance
//! cutoff applies to the running placement and its draws. An added prop draws
//! by copying a running prop that shows the same mesh or model; one whose mesh
//! no running prop draws has the mesh placed in the renderer's headroom for a
//! draw of its own. A removed one retires its draws, unless another entry names
//! it.

use concinnity_cook::authoring::registry::RegisteredType;
use concinnity_core::math::SaturatingFrom;
use concinnity_engine::components::{Children, ProceduralMesh, Prop, RenderHandle, Transform};
use concinnity_engine::ecs::asset_id::AssetId;
use concinnity_engine::ecs::{Entity, MaterialHandle, World};
use concinnity_engine::gfx::render_types::DrawIndex;
use concinnity_engine::render::backend::LiveMesh;
use concinnity_engine::render::live_preview::draw::{self, DrawMaterial};
use concinnity_engine::render::live_preview::placement;
use concinnity_engine::resource::{MaterialNames, MeshSources};

use super::mesh_draws::NewMesh;
use super::{Addition, Edit, Removal, changed_fields, meshes, names};
use crate::hot_reload::world_diff::is_anonymous;

const TRANSFORM: [&str; 3] = ["position", "rotation_deg", "scale"];
const MATERIAL: &str = "material";
const CULL_DISTANCE: &str = "cull_distance";

pub(super) fn apply(edit: &mut Edit<'_>) -> Result<(), String> {
    let fields = changed_fields(&edit.old.args, &edit.new.args);
    if let Some(field) = fields
        .iter()
        .find(|f| !TRANSFORM.contains(&f.as_str()) && *f != MATERIAL && *f != CULL_DISTANCE)
    {
        return Err(format!("its `{field}` changed"));
    }
    let changed = |field: &str| fields.iter().any(|f| f == field);
    let prop: Prop = edit
        .live_ids
        .component(edit.built, edit.built_id)
        .ok_or("the saved world has no such prop")?;
    let entity = edit
        .world
        .entity_of(edit.live_id)
        .ok_or("the running world has no such prop")?;

    // Everything that can refuse is asked before the world is touched.
    let material = if changed(MATERIAL) {
        Some(new_material(edit.world, edit.built, entity, prop.material)?)
    } else {
        None
    };
    let draws_change = material.is_some() || changed(CULL_DISTANCE);
    if draws_change && !(draw::is_available(edit.world) && has_draws(edit.world, entity)) {
        return Err("the renderer cannot rewrite its draws".to_string());
    }

    if TRANSFORM.iter().any(|f| changed(f)) {
        let transform = edit
            .world
            .get_mut::<Transform>(entity)
            .ok_or("the running prop has no transform")?;
        *transform = Transform {
            position: prop.position,
            rotation_deg: prop.rotation_deg,
            scale: prop.scale,
        };
    }
    if let Some(material) = material
        && !draw::apply_material(edit.world, entity, material)
    {
        return Err("the renderer did not rewrite its draws".to_string());
    }
    if changed(CULL_DISTANCE) && !draw::apply_cull_distance(edit.world, entity, prop.cull_distance)
    {
        return Err("the renderer did not rewrite its draws".to_string());
    }
    Ok(())
}

pub(super) fn add(add: &mut Addition<'_>) -> Result<(), String> {
    let prop: Prop = add
        .live_ids
        .component(add.built, add.built_id)
        .ok_or("the saved world has no such prop")?;
    let Some(template) = placement::template(add.world, &prop) else {
        return add_drawing(add, &prop);
    };
    let (_, entity) = placement::add_prop(add.world, &prop, template, Some(add.live_id))
        .map_err(|e| e.to_string())?;
    if let Some(mesh_draws) = add.mesh_draws.as_mut() {
        mesh_draws.copy(&draws_of(add.world, template), &draws_of(add.world, entity));
    }
    Ok(())
}

// Add `prop`, whose mesh no running prop draws: the mesh as the save compiled
// it is placed in the renderer's headroom, and the prop draws it.
fn add_drawing(add: &mut Addition<'_>, prop: &Prop) -> Result<(), String> {
    if prop.model.is_some() {
        return Err("no running prop draws its model".to_string());
    }
    let handle = prop.mesh.ok_or("it draws no mesh")?;
    // Asked before the mesh is placed, so a refusal leaves the headroom as it was.
    placement::check_drawing(add.world, prop, Some(add.live_id)).map_err(|e| e.to_string())?;
    let geometry = meshes::compiled(add.built, add.assets, handle)?;
    let backend = crate::api::handoff::render_handoff(add.world)
        .backend
        .ok_or("no renderer to take its mesh")?;
    if backend
        .scene()
        .is_some_and(|scene| scene.draw.runtime_reserve_full())
    {
        return Err("the renderer has no draw left for it".to_string());
    }
    let placed = backend
        .place_live_mesh(LiveMesh {
            verts: &geometry.vertices,
            idxs: &geometry.indices,
            lod_alternates: &geometry.lod_alternates,
        })
        .map_err(|e| format!("its mesh does not fit: {e}"))?;
    let (_, entity) = placement::add_prop_drawing(add.world, prop, placed, Some(add.live_id))
        .map_err(|e| e.to_string())?;
    if let Some(mesh_draws) = add.mesh_draws.as_mut() {
        let asset = &add.assets[geometry.entry];
        let declared = AssetId(u32::saturating_from(geometry.entry));
        let source = match asset.asset_type {
            RegisteredType::ProceduralMesh => add
                .live_ids
                .component::<ProceduralMesh>(add.built, declared)
                .map(|args| NewMesh::Procedural {
                    name: asset.id.clone(),
                    args,
                }),
            _ => add
                .built
                .resource::<MeshSources>()
                .and_then(|sources| sources.0.get(handle.index()))
                .filter(|source| !source.source.is_empty())
                .cloned()
                .map(NewMesh::File),
        };
        if let Some(source) = source {
            mesh_draws.track(source, draws_of(add.world, entity));
        }
    }
    Ok(())
}

pub(super) fn remove(removal: &mut Removal<'_>) -> Result<(), String> {
    if !is_anonymous(removal.old)
        && let Some(user) = removal
            .assets
            .iter()
            .find(|a| names(&a.args, &removal.old.id))
    {
        return Err(format!(
            "{} '{}' names it",
            user.asset_type.as_str(),
            user.id
        ));
    }
    // Something already despawned it at runtime.
    let Some(entity) = removal.world.entity_of(removal.live_id) else {
        return Ok(());
    };
    if removal
        .world
        .get::<Children>(entity)
        .is_some_and(|c| !c.0.is_empty())
    {
        return Err("other placements are parented to it".to_string());
    }
    let retired = placement::remove(removal.world, entity).map_err(|e| e.to_string())?;
    if let Some(mesh_draws) = removal.mesh_draws.as_mut() {
        mesh_draws.forget(&retired);
    }
    Ok(())
}

fn draws_of(world: &World, entity: Entity) -> Vec<DrawIndex> {
    world
        .get::<RenderHandle>(entity)
        .map_or_default(|h| h.draws.to_vec())
}

// The material the prop's draws take on, when swapping to it only rewrites them.
fn new_material(
    world: &World,
    built: &World,
    entity: Entity,
    handle: Option<MaterialHandle>,
) -> Result<DrawMaterial, String> {
    let handle = handle.ok_or("its material was cleared")?;
    let name = built
        .resource::<MaterialNames>()
        .and_then(|names| names.0.get(handle.index()).copied())
        .ok_or("its material has no name")?;
    let material = draw::material(built, AssetId(name)).ok_or("its material does not load")?;
    let drawn = draw::drawn_material(world, entity).ok_or("it draws from a model")?;
    if !drawn.swappable_with(&material) {
        return Err("its new material draws in another pass".to_string());
    }
    Ok(material)
}

fn has_draws(world: &World, entity: Entity) -> bool {
    !draws_of(world, entity).is_empty()
}
