//! Live edits of a world's Materials. A loaded Material's Shader parameters live
//! in the renderer's material parameter table, one row per material, rather than
//! in any draw, so a change rewrites that one row and every draw of the material
//! reads the new values from then on. A Material added live lands past the
//! loaded ones, in a row the table reserved for it. The world's decoded
//! `MaterialTable` is kept in step, so a later decode of a material agrees with
//! what is drawn.

use alloc::vec::Vec;
use core::fmt;

use concinnity_core::math::SaturatingFrom;

use crate::components::{Material, MaterialParams};
use crate::ecs::asset_id::AssetId;
use crate::ecs::{MaterialHandle, World};
use crate::gfx::render_types::MATERIAL_PARAM_COUNT;
use crate::render::material_entry;
use crate::render::material_params::{self, MaterialParamRows};
use crate::resource::{MaterialNames, MaterialTable, ResourceEntry, TextureTable};

use super::draw::material_handle;
use super::{has_queue, with_ops};

/// Whether the running world has a renderer to send a parameter change to.
pub fn is_available(world: &World) -> bool {
    has_queue(world)
}

/// Set the `params` of the `Material` asset interned as `name`. `false` when
/// the world has no renderer or loaded no material under that name (only a dev
/// session records material identities), which leaves the world untouched.
pub fn apply_params(world: &mut World, name: AssetId, params: [f32; MATERIAL_PARAM_COUNT]) -> bool {
    let Some(handle) = material_handle(world, name) else {
        return false;
    };
    if !is_available(world) {
        return false;
    }
    if let Some(entry) = world
        .resource_mut::<MaterialTable>()
        .and_then(|table| table.0.get_mut(handle.index()))
        && let Ok(mut mat) = postcard::from_bytes::<Material>(&entry.data_bytes)
    {
        mat.params = MaterialParams::Slots(params);
        if let Ok(bytes) = postcard::to_allocvec(&mat) {
            entry.data_bytes = bytes;
        }
    }
    let row = material_params::row_of(Some(handle));
    with_ops(world, |ops| {
        ops.record(move |backend| {
            backend.set_material_params(row, params);
        });
    })
    .is_some()
}

/// Why a material cannot be added live.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddError {
    /// The world has no renderer to send its parameters to.
    NoRenderer,
    /// The renderer's parameter table has no row left for it.
    NoRow,
    /// It names a texture the world did not load.
    UnknownTexture,
    /// Its baked bytes do not decode.
    Malformed,
}

impl fmt::Display for AddError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NoRenderer => "the world has no renderer",
            Self::NoRow => "no parameter row is left for it",
            Self::UnknownTexture => "it names a texture the world did not load",
            Self::Malformed => "its baked bytes do not decode",
        })
    }
}

/// Add the material baked as `data_bytes` to the running world as the
/// `Material` asset interned as `name`, at the handle past every loaded
/// material's. Nothing is touched when it is refused.
///
/// # Errors
///
/// Returns why the material cannot be added live.
pub fn add(
    world: &mut World,
    name: AssetId,
    data_bytes: Vec<u8>,
) -> Result<MaterialHandle, AddError> {
    if !is_available(world) {
        return Err(AddError::NoRenderer);
    }
    let handle = MaterialHandle::new(u32::saturating_from(
        world
            .resource::<MaterialTable>()
            .map_or(0, MaterialTable::len),
    ));
    let row = material_params::row_of(Some(handle));
    if world
        .resource::<MaterialParamRows>()
        .is_none_or(|rows| row as usize >= rows.0)
    {
        return Err(AddError::NoRow);
    }
    let material: Material = postcard::from_bytes(&data_bytes).map_err(|_| AddError::Malformed)?;
    let textures = world
        .resource::<TextureTable>()
        .map_or(0, TextureTable::len);
    material_entry::of(handle, &material, textures).map_err(|_| AddError::UnknownTexture)?;

    if world.resource::<MaterialTable>().is_none() {
        world.insert_resource(MaterialTable::default());
    }
    if let Some(table) = world.resource_mut::<MaterialTable>() {
        table.append(ResourceEntry {
            data_bytes,
            ..Default::default()
        });
    }
    if world.resource::<MaterialNames>().is_none() {
        world.insert_resource(MaterialNames::default());
    }
    if let Some(names) = world.resource_mut::<MaterialNames>() {
        names.0.push(name.0);
    }
    let params = material.params.slots();
    with_ops(world, |ops| {
        ops.record(move |backend| backend.set_material_params(row, params));
    });
    Ok(handle)
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use super::super::test_support::Fixture;
    use super::*;
    use crate::render::backend::recording::Call;
    use crate::resource::{MaterialNames, ResourceEntry};

    const PARAMS: [f32; MATERIAL_PARAM_COUNT] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

    // Two loaded materials: names 10 and 20 at handles 0 and 1.
    fn world() -> World {
        let mut world = World::new();
        let entry = |roughness| ResourceEntry {
            payload: None,
            baked: Vec::new(),
            data_bytes: postcard::to_allocvec(&Material {
                roughness,
                ..Default::default()
            })
            .expect("serializes"),
        };
        world.insert_resource(MaterialTable(vec![entry(0.25), entry(0.75)]));
        world.insert_resource(MaterialNames(vec![10, 20]));
        world
    }

    fn decoded(world: &World, handle: usize) -> Material {
        let table = world.resource::<MaterialTable>().expect("table");
        postcard::from_bytes(&table.0[handle].data_bytes).expect("decodes")
    }

    fn baked(m: &Material) -> Vec<u8> {
        postcard::to_allocvec(m).expect("serializes")
    }

    // An added material lands past the loaded ones, under its name, and its
    // parameters go to the row reserved for it.
    #[test]
    fn an_added_material_lands_past_the_loaded_ones() {
        let mut f = Fixture::new(world());
        f.world.insert_resource(MaterialParamRows(4));
        let glass = Material {
            params: MaterialParams::Slots(PARAMS),
            ..Default::default()
        };
        let handle = add(&mut f.world, AssetId(30), baked(&glass)).expect("a row is left");
        assert_eq!(handle, MaterialHandle::new(2));
        assert_eq!(material_handle(&f.world, AssetId(30)), Some(handle));
        assert_eq!(decoded(&f.world, 2).params.slots(), PARAMS);
        assert_eq!(
            f.replay(),
            vec![Call::SetMaterialParams {
                row: 3,
                params: PARAMS
            }]
        );
    }

    #[test]
    fn a_material_with_no_row_left_or_a_missing_texture_is_refused() {
        let mut f = Fixture::new(world());
        let plain = baked(&Material::default());
        assert_eq!(
            add(&mut f.world, AssetId(30), plain.clone()),
            Err(AddError::NoRow),
            "a world that reserved no rows"
        );
        f.world.insert_resource(MaterialParamRows(3));
        assert_eq!(
            add(&mut f.world, AssetId(30), plain),
            Err(AddError::NoRow),
            "rows 1 and 2 are the loaded materials'"
        );
        f.world.insert_resource(MaterialParamRows(8));
        let textured = Material {
            albedo: Some(crate::ecs::TextureHandle::new(5)),
            ..Default::default()
        };
        assert_eq!(
            add(&mut f.world, AssetId(30), baked(&textured)),
            Err(AddError::UnknownTexture)
        );
        assert_eq!(
            f.world.resource::<MaterialTable>().map(MaterialTable::len),
            Some(2),
            "nothing was added"
        );
        assert!(f.replay().is_empty());
    }

    #[test]
    fn a_change_rewrites_the_materials_row() {
        let mut f = Fixture::new(world());
        assert!(apply_params(&mut f.world, AssetId(20), PARAMS));
        assert_eq!(
            f.replay(),
            vec![Call::SetMaterialParams {
                row: 2,
                params: PARAMS
            }]
        );
    }

    // The decoded table follows the edit and nothing else in the material moves.
    #[test]
    fn the_decoded_table_follows_the_change() {
        let mut f = Fixture::new(world());
        assert!(apply_params(&mut f.world, AssetId(10), PARAMS));
        let mat = decoded(&f.world, 0);
        assert_eq!(mat.params.slots(), PARAMS);
        assert_eq!(mat.roughness, 0.25);
        assert_eq!(
            decoded(&f.world, 1).params.slots(),
            [0.0; MATERIAL_PARAM_COUNT]
        );
    }

    #[test]
    fn a_world_without_a_renderer_takes_nothing() {
        let mut world = world();
        assert!(!is_available(&world));
        assert!(!apply_params(&mut world, AssetId(10), PARAMS));
        assert_eq!(
            decoded(&world, 0).params.slots(),
            [0.0; MATERIAL_PARAM_COUNT]
        );
    }

    #[test]
    fn a_material_the_world_never_loaded_takes_nothing() {
        let mut f = Fixture::new(world());
        assert!(!apply_params(&mut f.world, AssetId(99), PARAMS));
        assert!(f.replay().is_empty());
    }
}
