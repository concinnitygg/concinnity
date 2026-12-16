//! An edited `ProceduralMesh`: its generator runs again and the new geometry
//! goes to every draw showing it, the way a file-backed mesh reload does.

use concinnity_engine::components::ProceduralMesh;
use concinnity_engine::gfx::mesh_payload;
use concinnity_engine::render::backend::GeometryRebuild;
use concinnity_engine::render::world_load::source_maps::ProceduralMeshSourceMap;

use super::Edit;
use crate::hot_reload::apply::{self, MeshSlots, Tally};
use crate::hot_reload::state::DecodedMesh;

pub(super) fn apply(edit: &mut Edit<'_>) -> Result<(), String> {
    let meshes = &mut *edit
        .mesh_draws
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

// Run the generator over `args` and send the geometry to every draw of the
// mesh at `entry_idx`.
pub(super) fn regenerate(
    meshes: &ProceduralMeshSourceMap,
    entry_idx: usize,
    args: &serde_json::Value,
    backend: &mut dyn GeometryRebuild,
) -> Result<(), String> {
    let payload = concinnity_cook::compile::mesh::compile_mesh_payload(args)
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
