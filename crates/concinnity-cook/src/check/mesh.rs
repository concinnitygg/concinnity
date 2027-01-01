use crate::authoring::registry::RegisteredType;
use crate::world_builder::Diagnostic;

pub(crate) fn check(ty: &str, name: &str, args: &serde_json::Value) -> Result<(), Diagnostic> {
    // A `.glb`-sourced Mesh has no inline vertices yet: the build's desugar
    // pass fills them in later. Skip the compile-time check; full validation
    // happens when desugar reads the GLB.
    let source = args.get("source").and_then(|v| v.as_str()).unwrap_or("");
    if !source.is_empty() {
        return Ok(());
    }
    // Full compile catches unknown generators and structural errors. Pure
    // geometry math, no I/O, so the check needs no asset search root.
    let compiled = if ty == RegisteredType::ProceduralMesh.as_str() {
        crate::compile::mesh::compile_procedural_mesh(args).map(|(_, warnings)| warnings)
    } else {
        crate::compile::mesh::compile_mesh_payload(args).map(|_| Vec::new())
    };
    let warnings =
        compiled.map_err(|e| Diagnostic::asset(ty, name, format!("mesh compile error: {e}")))?;
    for warning in warnings {
        tracing::warn!("Asset '{name}': {warning}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glb_sourced_mesh_skips_the_compile_check() {
        // A file-backed Mesh has no inline geometry yet; the check is skipped.
        let args = serde_json::json!({ "source": "model.glb", "primitive_index": 0 });
        assert!(check("Mesh", "m", &args).is_ok());
    }

    #[test]
    fn valid_generator_compiles_clean() {
        let args = serde_json::json!({ "generator": "sphere", "radius": 1.0 });
        assert!(check("ProceduralMesh", "m", &args).is_ok());
    }

    #[test]
    fn unknown_generator_maps_to_a_compile_error() {
        let args = serde_json::json!({ "generator": "definitely_not_real" });
        let err = check("ProceduralMesh", "m", &args).unwrap_err().to_string();
        assert!(err.contains("mesh compile error"), "got: {err}");
    }
}
