//! A `Material`. An edit to its Shader parameters rewrites the one renderer row
//! every draw of it reads; the rest is baked into each draw, so it applies only
//! while every draw of it belongs to a mesh-backed prop. An added one lands past
//! the running world's materials, at the handle the save compiled it to.

use concinnity_cook::authoring::registry::RegisteredType;
use concinnity_cook::authoring::world::WorldJsonlAsset;
use concinnity_engine::components::{Material, MaterialParams, MeshRenderer};
use concinnity_engine::ecs::{Entity, MaterialHandle, World};
use concinnity_engine::render::live_preview::{draw, material};
use concinnity_engine::resource::MaterialTable;

use super::{Addition, Edit, names};

pub(super) fn apply(edit: &mut Edit<'_>) -> Result<(), String> {
    let handle = draw::material_handle(edit.built, edit.built_id)
        .ok_or("the saved world did not load it")?;
    let new = decoded(edit.built, handle).ok_or("the saved world did not load it")?;
    let old = decoded(edit.world, handle).ok_or("the running world did not load it")?;
    let params = new.params.slots().map(f32::to_bits) != old.params.slots().map(f32::to_bits);
    if !drawn_fields_differ(&old, &new) {
        return if !params || material::apply_params(edit.world, edit.live_id, new.params.slots()) {
            Ok(())
        } else {
            Err("the renderer cannot rewrite its parameters".to_string())
        };
    }

    // Everything that can refuse is asked before the world is touched.
    if let Some(user) = other_user(edit.assets, &edit.new.id) {
        return Err(format!(
            "{} '{}' draws with it",
            user.asset_type.as_str(),
            user.id
        ));
    }
    let entities = drawn_with(edit.world, handle);
    if !entities.is_empty() && !draw::is_available(edit.world) {
        return Err("the renderer cannot rewrite its draws".to_string());
    }
    let replacement = draw::material(edit.built, edit.built_id).ok_or("it does not load")?;
    for &entity in &entities {
        let drawn = draw::drawn_material(edit.world, entity).ok_or("a draw of it is gone")?;
        if !drawn.swappable_with(&replacement) {
            return Err("it now draws in another pass".to_string());
        }
    }

    let bytes = edit
        .built
        .resource::<MaterialTable>()
        .and_then(|table| table.data_bytes(handle.index()))
        .map(<[u8]>::to_vec)
        .ok_or("the saved world did not load it")?;
    if let Some(entry) = edit
        .world
        .resource_mut::<MaterialTable>()
        .and_then(|table| table.0.get_mut(handle.index()))
    {
        entry.data_bytes = bytes;
    }
    for entity in entities {
        if !draw::apply_material(edit.world, entity, replacement) {
            return Err("the renderer did not rewrite a draw of it".to_string());
        }
    }
    if params && !material::apply_params(edit.world, edit.live_id, new.params.slots()) {
        return Err("the renderer cannot rewrite its parameters".to_string());
    }
    Ok(())
}

pub(super) fn add(add: &mut Addition<'_>) -> Result<(), String> {
    let handle =
        draw::material_handle(add.built, add.built_id).ok_or("the saved world did not load it")?;
    let bytes = add
        .built
        .resource::<MaterialTable>()
        .and_then(|table| table.data_bytes(handle.index()))
        .map(<[u8]>::to_vec)
        .ok_or("the saved world did not load it")?;
    let running = add
        .world
        .resource::<MaterialTable>()
        .map_or(0, MaterialTable::len);
    if running != handle.index() {
        return Err("the running world holds its handle".to_string());
    }
    material::add(add.world, add.live_id, bytes).map_err(|e| e.to_string())?;
    Ok(())
}

fn decoded(world: &World, handle: MaterialHandle) -> Option<Material> {
    world.resource::<MaterialTable>()?.material(handle.index())
}

// Whether `old` and `new` differ in anything baked into the draws: everything
// but the Shader parameters.
fn drawn_fields_differ(old: &Material, new: &Material) -> bool {
    let without_params = |m: &Material| {
        let mut m = m.clone();
        m.params = MaterialParams::default();
        serde_json::to_value(m).ok()
    };
    without_params(old) != without_params(new)
}

// The first entry other than a mesh-backed prop that names the material
// `name`. Those draw it from records a per-draw rewrite never reaches.
fn other_user<'a>(assets: &'a [WorldJsonlAsset], name: &str) -> Option<&'a WorldJsonlAsset> {
    assets.iter().find(|asset| {
        asset.id != name
            && names(&asset.args, name)
            && !(asset.asset_type == RegisteredType::Prop && is_null(asset.args.get("model")))
    })
}

fn is_null(value: Option<&serde_json::Value>) -> bool {
    value.is_none_or(serde_json::Value::is_null)
}

// The running entities whose draws use the material at `handle`.
fn drawn_with(world: &World, handle: MaterialHandle) -> Vec<Entity> {
    world
        .query_with_entity::<MeshRenderer>()
        .filter(|(_, renderer)| renderer.material == Some(handle))
        .map(|(entity, _)| entity)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn asset(id: &str, ty: RegisteredType, args: serde_json::Value) -> WorldJsonlAsset {
        WorldJsonlAsset {
            id: id.to_string(),
            asset_type: ty,
            args,
        }
    }

    #[test]
    fn only_a_mesh_backed_prop_may_share_a_rewritten_material() {
        let steel = asset("steel", RegisteredType::Material, json!({"roughness": 0.4}));
        let plain = asset("Prop#0", RegisteredType::Prop, json!({"material": "steel"}));
        assert!(other_user(&[steel.clone(), plain.clone()], "steel").is_none());

        let modeled = asset(
            "Prop#1",
            RegisteredType::Prop,
            json!({"model": "chair", "material": "steel"}),
        );
        let model = asset(
            "chair",
            RegisteredType::Model,
            json!({"meshes": [{"mesh": "seat", "material": "steel"}]}),
        );
        for user in [modeled, model] {
            let assets = [steel.clone(), plain.clone(), user.clone()];
            assert_eq!(other_user(&assets, "steel").map(|a| &a.id), Some(&user.id));
        }
    }

    #[test]
    fn the_shader_parameters_are_not_baked_into_draws() {
        let old = Material::default();
        let mut new = old.clone();
        new.params = MaterialParams::Slots([2.0; 8]);
        assert!(!drawn_fields_differ(&old, &new));
        new.roughness = 0.9;
        assert!(drawn_fields_differ(&old, &new));
    }
}
