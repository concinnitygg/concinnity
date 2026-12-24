//! Semantic validation of an expanded world: per-asset arg checks, cross-asset
//! reference checks, and world-shape rules (`crate::check::shape`). Structural
//! validation (name/type present, known type, unique names) happens earlier in
//! `crate::authoring::world::load_world`.
//!
//! Most checks here are pure JSON-shape validation. A few asset types validate
//! by running their compiler (mesh generators, texture generators,
//! cubemap/environment-map sources); those live in the four modules below and
//! run in the same collection pass as the pure ones.

pub(crate) mod animation;
pub(crate) mod animation_graph;
pub(crate) mod asset_refs;
pub(crate) mod audio;
pub mod behavior;
mod bindings;
pub(crate) mod cloud;
pub(crate) mod cross_reference;
pub(crate) mod cubemap_texture;
pub(crate) mod environment_map;
pub mod fault;
pub(crate) mod instanced_prop;
pub(crate) mod mesh;
pub(crate) mod physics;
/// `Planet` argument checks.
pub(crate) mod planet;
pub(crate) mod planet_ground;
/// `Prop` argument checks.
pub(crate) mod prop;
/// `Screenshot` checks.
pub(crate) mod screenshot;
/// `SdfVolume` argument checks.
pub(crate) mod sdf_volume;
/// `Shader` argument checks.
pub(crate) mod shader;

use crate::world_builder::Diagnostic;
pub use shader::is_shader_extension;
use std::collections::HashSet;
pub(crate) mod shape;
pub(crate) mod skinned_mesh;
/// `Spawner` argument checks.
pub(crate) mod spawner;
/// `Terrain` argument checks.
pub(crate) mod terrain;
/// `TextLabel` argument checks.
pub(crate) mod text_label;
pub(crate) mod texture;
pub(crate) mod unknown_fields;
pub(crate) mod voxel_chunk;
pub(crate) mod voxel_world;
pub(crate) mod water_surface;

use crate::authoring::registry::RegisteredType;
use crate::authoring::world::WorldJsonlAsset;

// The pure per-asset checks: JSON-shape validation that runs no compiler.
fn check_authored_asset(
    asset_type: RegisteredType,
    name: &str,
    args: &serde_json::Value,
) -> Result<(), Diagnostic> {
    match asset_type {
        RegisteredType::AnimationGraph => animation_graph::check(name, args),
        RegisteredType::SkinnedMesh => skinned_mesh::check(name, args),
        RegisteredType::Behavior => behavior::check(name, args),
        RegisteredType::Variables => behavior::check_variables(name, args),
        RegisteredType::Shader => shader::check(name, args),
        RegisteredType::Prop => prop::check(name, args),
        RegisteredType::Planet => planet::check(name, args),
        RegisteredType::PlanetGround => planet_ground::check(name, args),
        RegisteredType::Terrain => {
            terrain::warn(name, args);
            Ok(())
        }
        RegisteredType::SdfVolume => sdf_volume::check(name, args),
        RegisteredType::VoxelChunk => voxel_chunk::check(name, args),
        RegisteredType::VoxelWorld => voxel_world::check(name, args),
        RegisteredType::InstancedProp => instanced_prop::check(name, args),
        RegisteredType::TriggerVolume => physics::check(name, args),
        RegisteredType::AudioEmitter => audio::check_emitter(name, args),
        RegisteredType::AudioCue => audio::check_cue(name, args),
        RegisteredType::PropBody => {
            physics::warn_prop_body(name, args);
            audio::check_prop_body(name, args)
        }
        RegisteredType::Spawner => spawner::check(name, args),
        RegisteredType::TextLabel => text_label::check(name, args),
        RegisteredType::Screenshot => screenshot::check(name, args),
        _ => Ok(()),
    }
}

// The per-asset checks that validate by running the asset's compiler.
fn check_compiled_asset(
    asset_type: RegisteredType,
    name: &str,
    args: &serde_json::Value,
) -> Result<(), Diagnostic> {
    match asset_type {
        RegisteredType::Texture => texture::check(name, args),
        RegisteredType::CubemapTexture => cubemap_texture::check(name, args),
        RegisteredType::EnvironmentMap => environment_map::check(name, args),
        RegisteredType::Mesh | RegisteredType::ProceduralMesh => {
            mesh::check(asset_type.as_str(), name, args)
        }
        _ => Ok(()),
    }
}

// The full per-asset check: the pure checks plus the compile-backed ones.
pub(crate) fn check_asset(
    asset_type: RegisteredType,
    name: &str,
    args: &serde_json::Value,
) -> Result<(), Diagnostic> {
    check_authored_asset(asset_type, name, args)?;
    check_compiled_asset(asset_type, name, args)
}

/// Run all semantic validation on a fully expanded world. Collects every
/// problem found (per-asset arg errors, unresolved cross-references, and
/// graphics-rule violations) so the caller can report them in a single pass.
pub(crate) fn check_world(assets: &[WorldJsonlAsset]) -> Result<(), Vec<Diagnostic>> {
    let mut errors: Vec<Diagnostic> = Vec::new();

    // Names must still be unique after expansion and injection: a duplicate
    // here means a generated or injected asset silently aliased another (the
    // authored world's uniqueness was already checked before expansion).
    let mut seen_names: HashSet<&str> = HashSet::default();
    for asset in assets {
        if !seen_names.insert(asset.id.as_str()) {
            errors.push(Diagnostic::asset(
                asset.asset_type.as_str(),
                &asset.id,
                "duplicate name after build-time expansion: a generated or injected \
                 asset collides with another; rename one of them",
            ));
        }
    }

    // The world's declared variable table, if it declares one. Behaviors are
    // checked against it rather than in isolation, so a `set` resolves to the
    // variable's declared type and a misspelled name is caught here.
    let declared_vars = assets
        .iter()
        .find(|a| a.asset_type == RegisteredType::Variables)
        .map_or_default(|a| behavior::DeclaredVars::from_args(&a.args));

    for asset in assets {
        let checked = if asset.asset_type == RegisteredType::Behavior {
            behavior::check_with_vars(&asset.id, &asset.args, &declared_vars)
        } else {
            check_authored_asset(asset.asset_type, &asset.id, &asset.args)
        };
        if let Err(e) = checked {
            errors.push(e);
        }
        if let Err(e) = check_compiled_asset(asset.asset_type, &asset.id, &asset.args) {
            errors.push(e);
        }
    }

    if let Err(ref_errors) = cross_reference::validate_cross_references(assets) {
        errors.extend(ref_errors);
    }

    bindings::check_bindings(assets, &declared_vars, &mut errors);
    animation::check_generated(assets, &mut errors);
    shape::check_shape(assets, &mut errors);
    check_material_params(assets, &mut errors);
    screenshot::check_unique_files(assets, &mut errors);
    water_surface::check_sea_swell(assets, &mut errors);
    cloud::check_layers(assets, &mut errors);
    planet_ground::check_squares(assets, &mut errors);

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

// Every name in a Material's `params` must be one its Shader lists.
fn check_material_params(assets: &[WorldJsonlAsset], errors: &mut Vec<Diagnostic>) {
    for asset in assets
        .iter()
        .filter(|a| a.asset_type == RegisteredType::Material)
    {
        if let Err(messages) = crate::authoring::material_params::slots(&asset.args, assets) {
            errors.extend(
                messages
                    .into_iter()
                    .map(|m| Diagnostic::asset(asset.asset_type.as_str(), &asset.id, m)),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::asset;

    #[test]
    fn a_full_render_stack_passes_graphics_rules() {
        let assets = vec![
            asset("win", RegisteredType::Window, serde_json::json!({})),
            asset(
                "scene_shader",
                RegisteredType::Shader,
                serde_json::json!({"fragment": "x.hlsl"}),
            ),
        ];
        assert!(check_world(&assets).is_ok());
    }

    #[test]
    fn per_asset_and_cross_reference_errors_both_collected() {
        // InstancedProp with no instances (per-asset error) plus a Material
        // with a missing albedo texture (cross-reference error).
        let assets = vec![
            asset(
                "bad_prop",
                RegisteredType::InstancedProp,
                serde_json::json!({}),
            ),
            asset(
                "bad_mat",
                RegisteredType::Material,
                serde_json::json!({"albedo":"ghost"}),
            ),
        ];
        let errs = check_world(&assets).unwrap_err();
        assert!(errs.iter().any(|e| e.to_string().contains("bad_prop")));
        assert!(errs.iter().any(|e| e.to_string().contains("ghost")));
    }

    // Every per-asset and cross-reference failure names the asset it is about.
    #[test]
    fn check_failures_name_their_assets() {
        let assets = vec![
            asset(
                "bad_prop",
                RegisteredType::InstancedProp,
                serde_json::json!({}),
            ),
            asset(
                "bad_mat",
                RegisteredType::Material,
                serde_json::json!({"albedo":"ghost"}),
            ),
        ];
        let errs = check_world(&assets).unwrap_err();
        let mut named: Vec<_> = errs
            .iter()
            .filter_map(Diagnostic::asset_ref)
            .map(|a| (a.type_name.as_str(), a.name.as_str()))
            .collect();
        named.sort_unstable();
        named.dedup();
        assert_eq!(
            named,
            [("InstancedProp", "bad_prop"), ("Material", "bad_mat")],
            "{errs:?}"
        );
    }

    // The composed pass surfaces a compile-backed error (unknown texture
    // generator) alongside a pure one (InstancedProp with no instances) -- both check sets
    // run in one collection.
    #[test]
    fn composed_checks_collect_pure_and_compile_backed_errors() {
        let assets = vec![
            asset(
                "bad_prop",
                RegisteredType::InstancedProp,
                serde_json::json!({}),
            ),
            asset(
                "bad_tex",
                RegisteredType::Texture,
                serde_json::json!({"generator": "not_a_generator"}),
            ),
        ];
        let errs = check_world(&assets).unwrap_err();
        assert!(errs.iter().any(|e| e.to_string().contains("bad_prop")));
        assert!(
            errs.iter()
                .any(|e| e.to_string().contains("not_a_generator"))
        );
    }

    // Each compile-backed asset type reaches its own check.
    #[test]
    fn check_asset_routes_compile_backed_types() {
        let args = serde_json::json!({"source": "studio.png"});
        let err = check_asset(RegisteredType::CubemapTexture, "c", &args)
            .unwrap_err()
            .to_string();
        assert!(err.contains("Radiance .hdr"), "{err}");

        let args = serde_json::json!({"generator": "aurora"});
        let err = check_asset(RegisteredType::EnvironmentMap, "e", &args)
            .unwrap_err()
            .to_string();
        assert!(err.contains("unknown EnvironmentMap generator"), "{err}");
    }

    #[test]
    fn check_asset_runs_both_check_sets() {
        // A pure check arm.
        assert!(check_asset(RegisteredType::InstancedProp, "p", &serde_json::json!({})).is_err());
        // A compile-backed arm.
        assert!(
            check_asset(
                RegisteredType::Texture,
                "t",
                &serde_json::json!({"generator": "not_a_generator"})
            )
            .is_err()
        );
        // A type neither set knows is fine.
        assert!(check_asset(RegisteredType::Window, "w", &serde_json::json!({})).is_ok());
    }
}
