//! A `Prop`. An edit to its transform, its material or its view-distance
//! cutoff applies to the running placement and its draws. An added prop draws
//! by copying a running prop that shows the same mesh or model; one whose mesh
//! or model no running prop draws has each mesh it shows placed in the
//! renderer's headroom, for draws of its own. A removed one retires its draws,
//! unless another entry names it.

use concinnity_cook::authoring::registry::RegisteredType;
use concinnity_cook::authoring::world::WorldJsonlAsset;
use concinnity_core::math::SaturatingFrom;
use concinnity_engine::components::{
    Children, Model, ProceduralMesh, Prop, RenderHandle, Transform,
};
use concinnity_engine::ecs::asset_id::AssetId;
use concinnity_engine::ecs::{Entity, MaterialHandle, MeshHandle, World};
use concinnity_engine::gfx::render_types::DrawIndex;
use concinnity_engine::render::backend::LiveMesh;
use concinnity_engine::render::live_preview::draw::{self, DrawMaterial};
use concinnity_engine::render::live_preview::placement::{self, DrawnPart};
use concinnity_engine::resource::{MaterialNames, MeshSources};

use super::sources::NewMesh;
use super::{Addition, Edit, LiveIds, Removal, changed_fields, meshes, names};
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
    let copies = draws_of(add.world, template).len();
    reserve_draws(add, copies)?;
    let (_, entity) = placement::add_prop(add.world, &prop, template, Some(add.live_id))
        .map_err(|e| e.to_string())?;
    *add.queued_draws += copies;
    if let Some(sources) = add.sources.as_mut() {
        sources.copy(&draws_of(add.world, template), &draws_of(add.world, entity));
    }
    Ok(())
}

// Add `prop`, whose mesh or model no running prop draws: each mesh it draws,
// as the save compiled it, is placed in the renderer's headroom, and the prop
// draws them.
fn add_drawing(add: &mut Addition<'_>, prop: &Prop) -> Result<(), String> {
    let parts = parts(add.built, add.built_id, prop)?;
    // Asked before any mesh is placed, so a refusal leaves the headroom as it was.
    placement::check_drawing(
        add.world,
        prop,
        parts.iter().map(|part| part.material),
        Some(add.live_id),
    )
    .map_err(|e| e.to_string())?;
    let geometry = parts
        .iter()
        .map(|part| meshes::compiled(add.built, add.assets, part.mesh))
        .collect::<Result<Vec<_>, _>>()?;
    reserve_draws(add, parts.len())?;
    let backend = crate::api::handoff::render_handoff(add.world)
        .backend
        .ok_or("no renderer to take its meshes")?;
    let mut drawn = Vec::with_capacity(parts.len());
    for (part, geometry) in parts.iter().zip(&geometry) {
        let mesh = backend
            .place_live_mesh(LiveMesh {
                verts: &geometry.vertices,
                idxs: &geometry.indices,
                lod_alternates: &geometry.lod_alternates,
            })
            .map_err(|e| format!("its mesh does not fit: {e}"))?;
        drawn.push(DrawnPart {
            mesh,
            material: part.material,
        });
    }
    let (_, entity) = placement::add_prop_drawing(add.world, prop, &drawn, Some(add.live_id))
        .map_err(|e| e.to_string())?;
    *add.queued_draws += drawn.len();
    if let Some(sources) = add.sources.as_mut() {
        for ((part, geometry), draw) in parts.iter().zip(&geometry).zip(draws_of(add.world, entity))
        {
            if let Some(source) = new_mesh(add.built, add.assets, add.live_ids, part.mesh, geometry)
            {
                sources.track(source, vec![draw]);
            }
        }
    }
    Ok(())
}

// Whether the renderer's runtime reserve holds `draws` more beside those the
// additions before this one in the save queued.
fn reserve_draws(add: &mut Addition<'_>, draws: usize) -> Result<(), String> {
    let wanted = *add.queued_draws + draws;
    let full = crate::api::handoff::render_handoff(add.world)
        .backend
        .and_then(|backend| backend.scene())
        .is_some_and(|scene| scene.draw.runtime_reserve_left() < wanted);
    if full {
        return Err("the renderer has no draws left for it".to_string());
    }
    Ok(())
}

// One mesh a prop added with draws of its own shows, and its material.
struct Part {
    mesh: MeshHandle,
    material: Option<MaterialHandle>,
}

// What `prop`, the saved entry `built_id` of `built`, draws: its mesh under its
// material, or each sub-mesh of its model under the sub-mesh's.
fn parts(built: &World, built_id: AssetId, prop: &Prop) -> Result<Vec<Part>, String> {
    if prop.model.is_none() {
        let mesh = prop.mesh.ok_or("it draws no mesh")?;
        return Ok(vec![Part {
            mesh,
            material: prop.material,
        }]);
    }
    // The prop as compiled names its model by the compiled world's id.
    let model = built
        .get_by_id::<Prop>(built_id)
        .and_then(|p| p.model)
        .and_then(|model| built.get_by_id::<Model>(model.id()))
        .ok_or("the saved world has no such model")?;
    model
        .meshes
        .iter()
        .map(|sub| {
            Ok(Part {
                mesh: sub.mesh.ok_or("a part of its model has no mesh")?,
                material: sub.material,
            })
        })
        .collect()
}

// Where the geometry of `handle`, which a draw added live shows, comes from,
// so a later reload of it reaches that draw.
fn new_mesh(
    built: &World,
    assets: &[WorldJsonlAsset],
    live_ids: LiveIds<'_>,
    handle: MeshHandle,
    geometry: &meshes::Geometry,
) -> Option<NewMesh> {
    let asset = &assets[geometry.entry];
    let declared = AssetId(u32::saturating_from(geometry.entry));
    match asset.asset_type {
        RegisteredType::ProceduralMesh => live_ids
            .component::<ProceduralMesh>(built, declared)
            .map(|args| NewMesh::Procedural {
                name: asset.id.clone(),
                args: Box::new(args),
            }),
        _ => built
            .resource::<MeshSources>()
            .and_then(|sources| sources.0.get(handle.index()))
            .filter(|source| !source.source.is_empty())
            .cloned()
            .map(NewMesh::File),
    }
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
    if let Some(sources) = removal.sources.as_mut() {
        sources.forget(&retired);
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
