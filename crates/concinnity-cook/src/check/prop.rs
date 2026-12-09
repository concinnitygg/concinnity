/// Check a `Prop`'s authored args.
use crate::world_builder::Diagnostic;
pub(crate) fn check(name: &str, args: &serde_json::Value) -> Result<(), Diagnostic> {
    let has_model = !args
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .is_empty();
    let has_mesh = !args
        .get("mesh")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .is_empty();
    let has_prefab = !args
        .get("prefab")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .is_empty();
    if has_prefab && (has_model || has_mesh) {
        return Err(Diagnostic::asset(
            "Prop",
            name,
            "setting 'prefab' rules out 'model' and 'mesh'",
        ));
    }
    super::physics::check_collider_shape("Prop", name, args)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_only_passes() {
        assert!(check("p", &serde_json::json!({ "model": "m" })).is_ok());
    }

    #[test]
    fn prefab_only_passes() {
        assert!(check("p", &serde_json::json!({ "prefab": "pf" })).is_ok());
    }

    #[test]
    fn prefab_with_model_conflicts() {
        let err = check("p", &serde_json::json!({ "prefab": "pf", "model": "m" }))
            .unwrap_err()
            .to_string();
        assert!(err.contains("rules out"), "got: {err}");
    }

    #[test]
    fn prefab_with_mesh_conflicts() {
        let err = check("p", &serde_json::json!({ "prefab": "pf", "mesh": "m" }))
            .unwrap_err()
            .to_string();
        assert!(err.contains("rules out"), "got: {err}");
    }

    // Such a prop only places its children.
    #[test]
    fn a_prop_with_no_source_passes() {
        assert!(check("p", &serde_json::json!({})).is_ok());
        assert!(check("p", &serde_json::json!({ "model": null })).is_ok());
    }
}
