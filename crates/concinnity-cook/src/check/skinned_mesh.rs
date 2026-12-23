// A `SkinnedMesh`'s generated body: the shapes, joints and sizes it is built
// from. The mesh itself is left to the build.

use crate::world_builder::Diagnostic;

pub(crate) fn check(name: &str, args: &serde_json::Value) -> Result<(), Diagnostic> {
    if args.get("body").is_none_or(serde_json::Value::is_null) {
        return Ok(());
    }
    let failed = |e: String| Diagnostic::asset("SkinnedMesh", name, e);
    let mesh = crate::compile::geometry::skinned_mesh_args(args).map_err(failed)?;
    let inline = !mesh.mesh.vertices.is_empty() || !mesh.mesh.indices.is_empty();
    if inline || !mesh.mesh.source.is_empty() {
        return Err(failed(
            "`body` generates the mesh; remove `source`, `vertices` and `indices`".to_string(),
        ));
    }
    let body = mesh.body.unwrap_or_default();
    crate::compile::character::body::check(&body, &mesh.skeleton).map_err(failed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mesh_has_one_origin() {
        let body = serde_json::json!({"rig": "humanoid"});
        assert!(check("hero", &serde_json::json!({ "body": body })).is_ok());
        for (other, value) in [
            ("source", serde_json::json!("hero.glb")),
            ("indices", serde_json::json!([0, 1, 2])),
        ] {
            let args = serde_json::json!({ "body": body, other: value });
            let err = check("hero", &args).unwrap_err().to_string();
            assert!(err.contains("remove `source`"), "got: {err}");
        }
    }

    #[test]
    fn a_body_that_cannot_be_built_is_reported() {
        let args = serde_json::json!({ "body": {"rig": "horse"} });
        let err = check("hero", &args).unwrap_err().to_string();
        assert!(err.contains("unknown rig 'horse'"), "got: {err}");
    }
}
