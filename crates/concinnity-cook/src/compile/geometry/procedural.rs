// Compiles a ProceduralMesh: its shape, less its cuts, packed as one mesh.

use concinnity_engine::components::ProceduralMesh;
use concinnity_engine::geometry::{build_shape, join_pieces};
use serde::Deserialize;

use super::cut;

pub(crate) fn compile_procedural_mesh_payload(args: &serde_json::Value) -> Result<Vec<u8>, String> {
    let mesh = ProceduralMesh::deserialize(args).map_err(|e| e.to_string())?;
    let mut pieces = build_shape(&mesh.shape)?;
    if !mesh.cuts.is_empty() {
        pieces = cut::subtract(&pieces, &mesh.cuts)
            .map_err(|e| format!("the `{}` mesh: {e}", mesh.shape.generator))?;
    }
    let (vertices, indices) = join_pieces(pieces)?;
    concinnity_engine::bake::mesh::finish_mesh_payload(
        vertices,
        &indices,
        mesh.lod_levels,
        &mesh.lod_distances,
    )
}
