//! What a changed world entry does to the running world, by its asset type.
//! Each applier brings one edited, added or removed entry's entity or resource
//! up to the world the save compiled, or refuses with the reason, which leaves
//! the entry to a full reload. A type with no applier always reloads.

mod behaviors;
mod lights;
mod local_lights;
mod materials;
mod meshes;
mod models;
mod props;
mod skinned;
mod sources;
mod stories;
mod textures;

#[cfg(test)]
mod tests;

use concinnity_cook::authoring::registry::RegisteredType;
use concinnity_cook::authoring::world::WorldJsonlAsset;
use concinnity_core::math::SaturatingFrom;
use concinnity_engine::ecs::asset_fields::AssetFields;
use concinnity_engine::ecs::asset_id::AssetId;
use concinnity_engine::ecs::{ComponentSlot, World};

pub(super) use sources::Sources;

/// The running world's asset id for each saved entry, by its id in the world
/// the save compiled, which is its position. The two differ once an entry is
/// added or removed, so a value carried from the compile into the running
/// world takes the running world's ids through [`component`](Self::component).
#[derive(Clone, Copy)]
pub(super) struct LiveIds<'a>(pub(super) &'a [AssetId]);

impl LiveIds<'_> {
    /// The running world's id for the entry the compile knows as `built`.
    pub(super) fn of(self, built: AssetId) -> Option<AssetId> {
        self.0.get(usize::saturating_from(built.0)).copied()
    }

    /// The compiled world's `C` on entry `built_id`, each reference it holds
    /// renamed to the running world's id.
    pub(super) fn component<C: ComponentSlot + AssetFields + Clone>(
        self,
        built: &World,
        built_id: AssetId,
    ) -> Option<C> {
        let mut component = built.get_by_id::<C>(built_id)?.clone();
        component.remap_ids(&mut |id| self.of(id).unwrap_or(id));
        Some(component)
    }
}

/// One edited entry, and what applying it reaches.
pub(super) struct Edit<'a> {
    /// The running world.
    pub(super) world: &'a mut World,
    /// The world the save compiled. Its resource handles are the running
    /// world's; its asset ids are not, so a component copied out of it goes
    /// through [`LiveIds::component`].
    pub(super) built: &'a World,
    /// The entry's asset id in `built`.
    pub(super) built_id: AssetId,
    /// The entry's asset id in `world`.
    pub(super) live_id: AssetId,
    /// The running world's id for each entry.
    pub(super) live_ids: LiveIds<'a>,
    /// The entry as the running world was built from it.
    pub(super) old: &'a WorldJsonlAsset,
    /// The entry as saved.
    pub(super) new: &'a WorldJsonlAsset,
    /// Every entry as saved.
    pub(super) assets: &'a [WorldJsonlAsset],
    /// Which draws show each mesh, when the renderer captured them.
    pub(super) sources: Option<Sources<'a>>,
}

/// One added entry.
pub(super) struct Addition<'a> {
    pub(super) world: &'a mut World,
    /// The world the save compiled, whose payloads an addition may read.
    pub(super) built: &'a mut World,
    /// The entry's asset id in `built`.
    pub(super) built_id: AssetId,
    /// The id the running world gives it.
    pub(super) live_id: AssetId,
    pub(super) live_ids: LiveIds<'a>,
    /// Every entry as saved.
    pub(super) assets: &'a [WorldJsonlAsset],
    pub(super) sources: Option<Sources<'a>>,
    /// The draws the additions before it in this save queued, which the
    /// renderer's runtime reserve does not count until they replay.
    pub(super) queued_draws: &'a mut usize,
}

impl Addition<'_> {
    /// The entry as saved.
    pub(super) fn entry(&self) -> &WorldJsonlAsset {
        &self.assets[usize::saturating_from(self.built_id.0)]
    }

    /// The entry's component as the save compiled it, its references renamed
    /// to the running world's ids.
    pub(super) fn component<C: ComponentSlot + AssetFields + Clone>(&self) -> Result<C, String> {
        self.live_ids
            .component(self.built, self.built_id)
            .ok_or_else(|| "the saved world has no such entry".to_string())
    }
}

/// One removed entry.
pub(super) struct Removal<'a> {
    pub(super) world: &'a mut World,
    /// The entry's asset id in `world`.
    pub(super) live_id: AssetId,
    pub(super) old: &'a WorldJsonlAsset,
    /// Every entry as saved.
    pub(super) assets: &'a [WorldJsonlAsset],
    pub(super) sources: Option<Sources<'a>>,
}

/// Apply one edited entry, or say why it cannot be applied.
pub(super) type Apply = fn(&mut Edit<'_>) -> Result<(), String>;
/// Add one entry, or say why it cannot be added.
pub(super) type Add = fn(&mut Addition<'_>) -> Result<(), String>;
/// Remove one entry, or say why it cannot be removed.
pub(super) type Remove = fn(&mut Removal<'_>) -> Result<(), String>;

// What applies each kind of change to one asset type.
struct Appliers {
    edit: Option<Apply>,
    add: Option<Add>,
    remove: Option<Remove>,
}

const fn edits(edit: Apply) -> Appliers {
    Appliers {
        edit: Some(edit),
        add: None,
        remove: None,
    }
}

const fn edits_and_adds(edit: Apply, add: Add) -> Appliers {
    Appliers {
        edit: Some(edit),
        add: Some(add),
        remove: None,
    }
}

const fn adds(add: Add) -> Appliers {
    Appliers {
        edit: None,
        add: Some(add),
        remove: None,
    }
}

const APPLIERS: &[(RegisteredType, Appliers)] = &[
    (
        RegisteredType::Prop,
        Appliers {
            edit: Some(props::apply),
            add: Some(props::add),
            remove: Some(props::remove),
        },
    ),
    (
        RegisteredType::Material,
        edits_and_adds(materials::apply, materials::add),
    ),
    (RegisteredType::DirectionalLight, edits(lights::directional)),
    (RegisteredType::VolumetricFog, edits(lights::fog)),
    (
        RegisteredType::ProceduralMesh,
        edits_and_adds(meshes::apply, meshes::add),
    ),
    (RegisteredType::Mesh, adds(meshes::add)),
    (RegisteredType::File, adds(meshes::add)),
    (RegisteredType::Texture, adds(textures::add)),
    (RegisteredType::Model, adds(models::add)),
    (RegisteredType::Story, edits(stories::apply)),
    (RegisteredType::PointLight, adds(local_lights::add_point)),
    (RegisteredType::SpotLight, adds(local_lights::add_spot)),
    (RegisteredType::RectAreaLight, adds(local_lights::add_area)),
    (RegisteredType::SkinnedMesh, adds(skinned::add_mesh)),
    (RegisteredType::Animation, adds(skinned::add_clip)),
    (RegisteredType::AnimationGraph, adds(skinned::add_graph)),
    (RegisteredType::Behavior, adds(behaviors::add)),
    (RegisteredType::Variables, adds(behaviors::add_variables)),
];

fn appliers(ty: RegisteredType) -> Option<&'static Appliers> {
    APPLIERS
        .iter()
        .find(|(registered, _)| *registered == ty)
        .map(|(_, appliers)| appliers)
}

/// The applier for edits to entries of type `ty`, if it has one.
pub(super) fn applier(ty: RegisteredType) -> Option<Apply> {
    appliers(ty).and_then(|a| a.edit)
}

/// What adds an entry of type `ty`, if anything does.
pub(super) fn adder(ty: RegisteredType) -> Option<Add> {
    appliers(ty).and_then(|a| a.add)
}

/// What removes an entry of type `ty`, if anything does.
pub(super) fn remover(ty: RegisteredType) -> Option<Remove> {
    appliers(ty).and_then(|a| a.remove)
}

// Whether `value` holds the string `name` anywhere.
fn names(value: &serde_json::Value, name: &str) -> bool {
    match value {
        serde_json::Value::String(s) => s == name,
        serde_json::Value::Array(items) => items.iter().any(|v| names(v, name)),
        serde_json::Value::Object(map) => map.values().any(|v| names(v, name)),
        _ => false,
    }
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
