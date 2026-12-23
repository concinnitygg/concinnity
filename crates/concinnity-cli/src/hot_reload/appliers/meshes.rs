//! Mesh sources. An edited `ProceduralMesh`'s generator runs again and the new
//! geometry goes to every draw showing it, the way a file-backed mesh reload
//! does. An added `Mesh`, `ProceduralMesh` or mesh-kind `File` takes the handle
//! the save compiled it to and draws nothing until a prop does; that prop reads
//! its geometry from the save.

use concinnity_cook::authoring::resource_type::mesh_source_block;
use concinnity_cook::authoring::world::WorldJsonlAsset;
use concinnity_core::math::SaturatingFrom;
use concinnity_engine::components::{File, ProceduralMesh};
use concinnity_engine::ecs::asset_id::AssetId;
use concinnity_engine::ecs::{MeshHandle, PayloadLocator, World};
use concinnity_engine::gfx::mesh_payload::{self, Vertex};
use concinnity_engine::render::backend::GeometryRebuild;
use concinnity_engine::render::world_load::source_maps::ProceduralMeshSourceMap;
use concinnity_engine::resource::{MeshBlock, MeshTable, RuntimeMeshPayloads};

use super::{Addition, Edit};
use crate::hot_reload::apply::{self, MeshSlots, Tally};
use crate::hot_reload::handle_order;
use crate::hot_reload::state::DecodedMesh;

pub(super) fn apply(edit: &mut Edit<'_>) -> Result<(), String> {
    let meshes = &mut *edit
        .sources
        .as_mut()
        .ok_or("no renderer captured its draws")?
        .procedural;
    // A mesh no draw shows has nothing to update.
    let Some(entry_idx) = meshes.entries.iter().position(|e| e.name == edit.new.id) else {
        return Ok(());
    };
    let backend = crate::api::handoff::render_handoff(edit.world)
        .backend
        .ok_or("no renderer to take its geometry")?;
    regenerate(meshes, entry_idx, &edit.new.args, backend)?;
    if let Some(args) = edit
        .live_ids
        .component::<ProceduralMesh>(edit.built, edit.built_id)
    {
        meshes.entries[entry_idx].args = args;
    }
    Ok(())
}

pub(super) fn add(add: &mut Addition<'_>) -> Result<(), String> {
    let entry = add.entry();
    if mesh_source_block(entry.asset_type, &entry.args).is_none() {
        return Err("it is not a mesh".to_string());
    }
    // Meshes the running world baked at start hold the handles past its
    // loaded ones, which the save hands out again.
    if add
        .world
        .resource::<RuntimeMeshPayloads>()
        .is_some_and(|baked| !baked.is_empty())
    {
        return Err("the running world baked meshes past its loaded ones".to_string());
    }
    Ok(())
}

/// A mesh's geometry as the save compiled it: its vertices, LOD0's indices and
/// each LOD alternate's switch distance and indices.
pub(super) struct Geometry {
    /// The index in the saved entries of the entry declaring the mesh.
    pub(super) entry: usize,
    pub(super) vertices: Vec<Vertex>,
    pub(super) indices: Vec<u16>,
    pub(super) lod_alternates: Vec<(f32, Vec<u16>)>,
}

/// The geometry `built`, the world the save compiled from `assets`, holds for
/// the mesh at `handle`.
pub(super) fn compiled(
    built: &mut World,
    assets: &[WorldJsonlAsset],
    handle: MeshHandle,
) -> Result<Geometry, String> {
    let entry = *handle_order::mesh_sources(assets)
        .get(handle.index())
        .ok_or("the saved world has no such mesh")?;
    let asset = &assets[entry];
    let id = AssetId(u32::saturating_from(entry));
    let locator: Option<PayloadLocator> = match mesh_source_block(asset.asset_type, &asset.args) {
        Some(MeshBlock::Mesh) => built
            .resource::<MeshTable>()
            .and_then(|table| table.locator(handle.index())),
        Some(MeshBlock::ProceduralMesh) => built
            .get_by_id::<ProceduralMesh>(id)
            .and_then(|m| m.locator.clone()),
        Some(MeshBlock::File) => built.get_by_id::<File>(id).and_then(|f| f.locator.clone()),
        _ => None,
    };
    let locator = locator.ok_or("its geometry was not compiled")?;
    let bytes = built
        .context()
        .read_payload(&locator)
        .map_err(|e| format!("its geometry does not read: {e}"))?
        .to_vec();
    let (vertices, indices, lod_alternates) = mesh_payload::deserialize_with_lods(&bytes)
        .map_err(|e| format!("its geometry does not decode: {e}"))?;
    Ok(Geometry {
        entry,
        vertices,
        indices,
        lod_alternates,
    })
}

// Run the generator over `args` and send the geometry to every draw of the
// mesh at `entry_idx`.
pub(super) fn regenerate(
    meshes: &ProceduralMeshSourceMap,
    entry_idx: usize,
    args: &serde_json::Value,
    backend: &mut dyn GeometryRebuild,
) -> Result<(), String> {
    let payload = concinnity_cook::compile::mesh::compile_procedural_mesh_payload(args)
        .map_err(|e| format!("its generator failed: {e}"))?;
    let (vertices, indices, lod_alternates) = mesh_payload::deserialize_with_lods(&payload)
        .map_err(|e| format!("its geometry does not decode: {e}"))?;
    let mesh = DecodedMesh {
        entry_idx,
        vertices,
        indices,
        lod_alternates,
    };
    let mut tally = Tally::new(0);
    let applied = apply::static_meshes(
        backend,
        std::slice::from_ref(&mesh),
        |idx| {
            meshes.entries.get(idx).map(|e| MeshSlots {
                name: format!("ProceduralMesh '{}'", e.name),
                draws: &e.draw_indices,
            })
        },
        &mut tally,
    );
    if applied.is_empty() {
        return Err("the renderer refused its geometry".to_string());
    }
    Ok(())
}
