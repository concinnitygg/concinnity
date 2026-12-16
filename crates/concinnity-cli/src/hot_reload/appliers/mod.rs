//! What an edited world entry does to the running world, by its asset type.
//! Each applier brings one changed entry's entity or resource up to the world
//! the save compiled, or refuses with the reason, which leaves the entry to a
//! full reload. A type with no applier always reloads.

mod lights;
mod materials;
mod meshes;
mod props;
mod stories;

#[cfg(test)]
mod tests;

use concinnity_cook::authoring::registry::RegisteredType;
use concinnity_cook::authoring::world::WorldJsonlAsset;
use concinnity_engine::ecs::World;
use concinnity_engine::ecs::asset_id::AssetId;
use concinnity_engine::render::world_load::source_maps::ProceduralMeshSourceMap;

/// One changed entry, and what applying it reaches.
pub(super) struct Edit<'a> {
    /// The running world.
    pub(super) world: &'a mut World,
    /// The world the save compiled. Its asset ids and resource handles are the
    /// running world's.
    pub(super) built: &'a World,
    /// The entry's asset id in both worlds.
    pub(super) id: AssetId,
    /// The entry as the running world was built from it.
    pub(super) old: &'a WorldJsonlAsset,
    /// The entry as saved.
    pub(super) new: &'a WorldJsonlAsset,
    /// Every entry as saved.
    pub(super) assets: &'a [WorldJsonlAsset],
    /// The renderer's procedural meshes and the draws showing them, when it
    /// captured them.
    pub(super) procedural_meshes: Option<&'a mut ProceduralMeshSourceMap>,
}

/// Apply one changed entry, or say why it cannot be applied.
pub(super) type Apply = fn(&mut Edit<'_>) -> Result<(), String>;

const APPLIERS: &[(RegisteredType, Apply)] = &[
    (RegisteredType::Prop, props::apply),
    (RegisteredType::Material, materials::apply),
    (RegisteredType::DirectionalLight, lights::directional),
    (RegisteredType::VolumetricFog, lights::fog),
    (RegisteredType::ProceduralMesh, meshes::apply),
    (RegisteredType::Story, stories::apply),
];

/// The applier for entries of type `ty`, if it has one.
pub(super) fn applier(ty: RegisteredType) -> Option<Apply> {
    APPLIERS
        .iter()
        .find(|(registered, _)| *registered == ty)
        .map(|&(_, apply)| apply)
}

// The top-level args that differ between `old` and `new`, sorted.
fn changed_fields(old: &serde_json::Value, new: &serde_json::Value) -> Vec<String> {
    let empty = serde_json::Map::new();
    let old = old.as_object().unwrap_or(&empty);
    let new = new.as_object().unwrap_or(&empty);
    let mut fields: Vec<String> = old
        .keys()
        .chain(new.keys())
        .filter(|k| old.get(*k) != new.get(*k))
        .cloned()
        .collect();
    fields.sort_unstable();
    fields.dedup();
    fields
}
