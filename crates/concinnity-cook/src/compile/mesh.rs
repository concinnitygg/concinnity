//! Build-time mesh payload entry points. Both are pure geometry, so they
//! delegate straight to `crate::compile::geometry`.

/// Compile a Mesh component's JSON args into a packed binary payload.
///
/// # Errors
///
/// Returns an error if the args are malformed or do not build valid geometry.
pub fn compile_mesh_payload(args: &serde_json::Value) -> Result<Vec<u8>, String> {
    crate::compile::geometry::compile_mesh_payload(args)
}

/// Compile a `ProceduralMesh` component's JSON args into a packed binary payload.
///
/// # Errors
///
/// Returns an error if the args are malformed, or the shape or one of its cuts
/// does not build valid geometry.
pub fn compile_procedural_mesh_payload(args: &serde_json::Value) -> Result<Vec<u8>, String> {
    crate::compile::geometry::compile_procedural_mesh_payload(args)
}
