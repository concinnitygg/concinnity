//! An edited `Prop`: its transform, its material and its view-distance cutoff
//! apply to the running placement and its draws.

use concinnity_engine::components::{Prop, RenderHandle, Transform};
use concinnity_engine::ecs::asset_id::AssetId;
use concinnity_engine::ecs::{Entity, MaterialHandle, World};
use concinnity_engine::render::live_preview::draw::{self, DrawMaterial};
use concinnity_engine::resource::MaterialNames;

use super::{Edit, changed_fields};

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
    let prop = edit
        .built
        .get_by_id::<Prop>(edit.id)
        .ok_or("the saved world has no such prop")?;
    let entity = edit
        .world
        .entity_of(edit.id)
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
    world
        .get::<RenderHandle>(entity)
        .is_some_and(|handle| !handle.draws.is_empty())
}
