//! The compile-free half of the pipeline: resolve every asset's type and args
//! and run the structural checks, without producing a payload.

use crate::world_builder::Diagnostic;
use concinnity_host::store::source::Root;
use concinnity_host::thread::asset_id;

use crate::asset_api::{self, AssetRequest};
use crate::authoring::registry::{AssetOrigin, RegisteredType};
use crate::world_builder::WorldValidationError;

/// Validate a single asset's type and generator without running the full build
/// pipeline. Called by the server on each `world_add` so the LLM gets per-asset
/// feedback without waiting for a running app to load it.
///
/// Checks:
///
/// - asset type is registered (via `asset_api::create_asset_def`)
/// - per-type structural checks via `crate::check`
///
/// Shader assets are not compiled here; use the `validate_shader` tool for that.
///
/// # Errors
///
/// Returns an error if the type is unknown or not authorable, or the args fail
/// its checks.
pub fn validate_asset(
    asset_type: &str,
    name: &str,
    args: &serde_json::Value,
) -> Result<(), WorldValidationError> {
    check_one(asset_type, name, args).map_err(|e| WorldValidationError::new(vec![e]))
}

fn check_one(asset_type: &str, name: &str, args: &serde_json::Value) -> Result<(), Diagnostic> {
    // Single-asset validation has no surrounding world to intern against, so it
    // resolves through throwaway tables the caller's are restored over. With no
    // world there are no handles, so a resource reference falls back to the
    // interner (parses without resolving to a real slot, which single-asset
    // validation never needs).
    let _build = asset_id::BuildScope::fresh();
    let registered = RegisteredType::parse(asset_type);

    // Build-only types are valid in a .jsonl file; they are consumed by expansion
    // functions before the runtime asset registry sees them.
    if registered.is_some_and(|t| t.registration().origin == AssetOrigin::BuildOnly) {
        return Ok(());
    }

    // A resource asset never builds a component def; validate it as a known type
    // with a structural check instead of routing through `create_asset_def`.
    if let Some(resource) = registered.filter(|t| t.is_resource()) {
        crate::check::check_asset(resource, name, args)?;
        return Ok(());
    }

    let req = AssetRequest {
        asset_type: asset_type.to_string(),
        args: Some(args.clone()),
    };
    asset_api::create_asset_def(&req)
        .map_err(|e| Diagnostic::asset(asset_type, name, e.to_string()))?;

    if let Some(registered) = registered {
        crate::check::check_asset(registered, name, args)?;
    }

    Ok(())
}

/// Validate a .jsonl file without running compilation. Runs the full front half
/// of the pipeline (load, expand, semantic checks) plus a per-asset type/args
/// resolution, but stops short of compiling payloads: intended for fast
/// server-side pre-deploy checks where shader compilation is not needed.
/// `root` is the root every relative path resolves under; presets are looked
/// up by name under it.
///
/// # Errors
///
/// Returns every problem found if the world fails validation or an asset's
/// args do not resolve.
pub fn validate_world_jsonl(
    content: &str,
    root: Option<&Root>,
) -> Result<(), WorldValidationError> {
    let loaded = crate::build_only::prepare_world(crate::authoring::world::WorldSource::text(
        content, root,
    ))?;

    let mut errors: Vec<Diagnostic> = Vec::new();
    for asset in &loaded.assets {
        // A resource asset does not build a component def, so skip the component
        // resolution for it.
        if asset.asset_type.is_resource() {
            continue;
        }
        let req = AssetRequest {
            asset_type: asset.asset_type.as_str().to_string(),
            args: Some(asset.args.clone()),
        };
        if let Err(e) = asset_api::create_asset_def(&req) {
            errors.push(Diagnostic::asset(
                asset.asset_type.as_str(),
                &asset.id,
                e.to_string(),
            ));
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(WorldValidationError::new(errors))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The visual_novel demo world (in concinnity-infra/worlds) exercises
    // Sprite + Screen + KeyBinding together. Validating it here catches asset
    // registration / pipeline regressions before we ship the world.
    #[test]
    fn visual_novel_world_validates() {
        // Inline a representative subset of the world so the test stays
        // hermetic (no infra path lookup needed). Covers: an initial Screen,
        // a Sprite under that screen's prefix, a TextLabel under it, a
        // HitRegion showing another Screen, and a KeyBinding to
        // toggle a third (modal) Screen.
        let world = r#"["GraphicsConfig",{"$id":"gfx"}]
["Font",{"$id":"f","size_px":20}]
["Screen",{"$id":"title_menu","initial":true}]
["Sprite",{"$id":"title_menu_bg","x":0,"y":0,"width":640,"height":360,"tint":[0.1,0.1,0.1,1]}]
["TextLabel",{"$id":"title_menu_lbl","font":"f","content":"Start","x":260,"y":160}]
["HitRegion",{"$id":"title_menu_btn","x":260,"y":156,"width":120,"height":40,"label":"title_menu_lbl","action":{"show": "vn_page_1"}}]
["Screen",{"$id":"vn_page_1"}]
["TextLabel",{"$id":"vn_page_1_text","font":"f","content":"hello","x":40,"y":40}]
["HitRegion",{"$id":"vn_page_1_next","x":0,"y":0,"width":640,"height":360,"action":{"show": "title_menu"}}]
["Screen",{"$id":"pause_menu"}]
["Sprite",{"$id":"pause_menu_dim","x":0,"y":0,"width":640,"height":360,"tint":[0,0,0,0.6]}]
["KeyBinding",{"$id":"esc","key":"Escape","action":{"toggle": "pause_menu"}}]
"#;
        validate_world_jsonl(world, None).expect("visual_novel-shaped world should validate");
    }

    #[test]
    fn validate_asset_accepts_build_time_expansion_types() {
        // Build-only types are expanded before the runtime registry sees
        // them, so they validate structurally regardless of args.
        let build_only: Vec<RegisteredType> = RegisteredType::all()
            .iter()
            .copied()
            .filter(|t| t.registration().origin == AssetOrigin::BuildOnly)
            .collect();
        assert!(build_only.contains(&RegisteredType::MainMenu));
        assert!(build_only.contains(&RegisteredType::Slider));
        for ty in build_only {
            validate_asset(ty.as_str(), "x", &serde_json::json!({}))
                .unwrap_or_else(|e| panic!("{} should validate: {e}", ty.as_str()));
        }
    }

    // A resource-only type never builds a component def, so it is validated
    // through the structural check alone rather than `create_asset_def`.
    #[test]
    fn validate_asset_routes_resource_only_types_past_the_component_registry() {
        validate_asset("AudioClip", "clip", &serde_json::json!({"source": "a.wav"}))
            .expect("a source-backed AudioClip validates");
        let err = validate_asset("Texture", "tex", &serde_json::json!({"generator": "nope"}))
            .expect_err("an unknown texture generator is rejected");
        assert!(err.to_string().contains("nope"), "got: {err}");
    }

    // A type that resolves through `create_asset_def` still has to satisfy its
    // structural check, and a clean asset returns Ok.
    #[test]
    fn validate_asset_runs_the_structural_check_after_type_resolution() {
        validate_asset("Scene", "day", &serde_json::json!({})).expect("a Scene validates");
        // An InstancedProp resolves as a type but has no list of instances.
        let err = validate_asset("InstancedProp", "empty_prop", &serde_json::json!({}))
            .expect_err("an instance-less InstancedProp is rejected");
        assert!(err.to_string().contains("empty_prop"), "got: {err}");
    }

    #[test]
    fn validate_asset_unknown_type_mentions_the_asset_name() {
        let err =
            validate_asset("Bogus", "my_thing", &serde_json::json!({})).expect_err("unknown type");
        assert!(err.to_string().contains("my_thing"), "got: {err}");
    }

    #[test]
    fn validate_asset_bad_args_mention_the_asset_name() {
        // `generator` must be a string; a number fails args deserialization.
        let err = validate_asset(
            "ProceduralMesh",
            "bad_mesh",
            &serde_json::json!({"generator": 5}),
        )
        .expect_err("bad args");
        assert!(err.to_string().contains("bad_mesh"), "got: {err}");
    }

    // The per-asset resolution pass reports every asset that fails, not just
    // the first, and a clean world returns Ok.
    #[test]
    fn validate_world_jsonl_collects_every_resolution_failure() {
        let world = concat!(
            r#"["ProceduralMesh",{"$id":"first","generator":"box"}]"#,
            "\n",
            r#"["AudioClip",{"$id":"clip","source":"a.wav"}]"#,
            "\n",
        );
        validate_world_jsonl(world, None).expect("a resolvable world validates");

        // Args of the wrong shape survive the structural world checks and are
        // rejected when the def is built.
        let bad = concat!(
            r#"["PointLight",{"$id":"t1","intensity":"soon"}]"#,
            "\n",
            r#"["PointLight",{"$id":"t2","intensity":"later"}]"#,
            "\n",
        );
        let err = validate_world_jsonl(bad, None).expect_err("mistyped args do not resolve");
        let failed: Vec<_> = err
            .diagnostics()
            .iter()
            .filter_map(Diagnostic::asset_ref)
            .map(|a| (a.type_name.as_str(), a.name.as_str()))
            .collect();
        assert_eq!(
            failed,
            [("PointLight", "t1"), ("PointLight", "t2")],
            "got: {err}"
        );
    }

    #[test]
    fn validate_asset_rejects_a_malformed_action() {
        let err = validate_asset(
            "HitRegion",
            "warp",
            &serde_json::json!({"action": "teleport"}),
        )
        .expect_err("malformed action");
        let asset = err.diagnostics().first().and_then(Diagnostic::asset_ref);
        assert_eq!(
            asset.map(|a| (a.type_name.as_str(), a.name.as_str())),
            Some(("HitRegion", "warp")),
            "got: {err}"
        );
        validate_asset(
            "HitRegion",
            "go",
            &serde_json::json!({"action": {"story": "start"}}),
        )
        .expect("a well-formed action validates");
    }

    // A MainMenu item's action is read with the menu, so the menu and the
    // item are what the failure names, with what is wrong with the action.
    #[test]
    fn validate_world_jsonl_reports_a_bad_menu_item_action() {
        let world =
            r#"["MainMenu",{"$id":"m","items":[{"label":"Go","action":{"story":"dance"}}]}]"#;
        let msg = validate_world_jsonl(world, None)
            .expect_err("unknown story verb")
            .to_string();
        for needle in ["MainMenu 'm'", "items[0].action", "dance"] {
            assert!(msg.contains(needle), "{needle} in: {msg}");
        }
    }
}
