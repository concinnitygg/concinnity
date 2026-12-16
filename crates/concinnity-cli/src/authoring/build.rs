//! Shared in-memory build orchestration

use concinnity_core::math::{SaturatingFrom, narrow_f32};
use std::path::Path;
use std::sync::Arc;

use concinnity_cook::WorldSource;
use concinnity_cook::authoring::registry::RegisteredType;
use concinnity_cook::authoring::world::WorldJsonlAsset;
pub(crate) use concinnity_cook::build_compiled;
use concinnity_cook::build_only::LoadedWorld;
use concinnity_engine::ecs::World;
use concinnity_engine::protocol::{BlobMeshBounds, BlobSceneGroups};
use concinnity_engine::resource::{
    ColorLutSources, EnvironmentMapSourceInfo, EnvironmentMapSources, MaterialNames, MeshSource,
    MeshSources, TextureSource, TextureSources,
};
use concinnity_host::store::blob::BlobData;
use concinnity_host::thread::asset_id::{self, BuildScope, BuildTables};

use crate::build_status::{BuildStatus, Verbosity};
use crate::status::{CookLines, Reporter};

// Load, validate, and fetch any missing sources for a world, ready for
// `concinnity_cook::build_compiled`. Shared front half of every in-memory build.
pub(crate) fn prepare(source: WorldSource<'_>) -> std::io::Result<LoadedWorld> {
    // A world named without a root builds under the open project's.
    let root = crate::project::content_root();
    let source = WorldSource {
        root: source.root.or(root.as_deref()),
        ..source
    };
    let loaded = concinnity_cook::prepare_world(source)
        .map_err(|errs| crate::authoring::report_validation_errors(errs.diagnostics()))?;

    Ok(loaded)
}

// The first declared ColorLut's authored `source` path (non-empty), or `None`.
// Dev-only; feeds the hot-reload watcher.
fn scan_color_lut_source(assets: &[WorldJsonlAsset]) -> Option<String> {
    assets
        .iter()
        .find(|a| a.asset_type == RegisteredType::ColorLut)
        .and_then(|a| a.args.get("source").and_then(|v| v.as_str()))
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

// The first declared file-backed EnvironmentMap's re-bake inputs, or `None` (a
// procedural `generator` has no file to watch). The face-size / sample defaults
// mirror the EnvironmentMap schema defaults in `concinnity-engine/src/components/environment_map.rs`.
fn scan_environment_map_source(assets: &[WorldJsonlAsset]) -> Option<EnvironmentMapSourceInfo> {
    let a = assets
        .iter()
        .find(|a| a.asset_type == RegisteredType::EnvironmentMap)?;
    let generator = a
        .args
        .get("generator")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let source = a.args.get("source").and_then(|v| v.as_str()).unwrap_or("");
    if !generator.is_empty() || source.is_empty() {
        return None;
    }
    let u32_arg = |key: &str, default: u32| {
        a.args
            .get(key)
            .and_then(serde_json::Value::as_u64)
            .map_or(default, u32::saturating_from)
    };
    Some(EnvironmentMapSourceInfo {
        source: source.to_string(),
        prefilter_face_size: u32_arg("prefilter_face_size", 512),
        irradiance_face_size: u32_arg("irradiance_face_size", 8),
        prefilter_samples: u32_arg("prefilter_samples", 1024),
        prefilter_clamp: a
            .args
            .get("prefilter_clamp")
            .and_then(serde_json::Value::as_f64)
            .map_or(12.0, narrow_f32),
    })
}

/// Compile a prepared world's expanded entries and assemble them into an
/// in-memory World, ready to run without touching any blob files on disk.
pub(crate) fn world_from_assets(assets: Vec<WorldJsonlAsset>) -> std::io::Result<World> {
    // Capture the hot-reload sources for the first ColorLut and EnvironmentMap before
    // `build_compiled` consumes the asset list.
    let color_lut_source = scan_color_lut_source(&assets);
    let environment_map_source = scan_environment_map_source(&assets);

    let mut result = build_compiled(
        assets,
        crate::project::content_root().as_deref(),
        crate::cook_platform().into(),
    )?;

    // The material name catalog, read before the result is taken apart below.
    let material_names =
        MaterialNames(result.resource_names(concinnity_engine::ecs::ResourceKind::Material));

    let payload_sections: Vec<Option<Vec<u8>>> = result.payloads.into_iter().map(Some).collect();
    let mut world = concinnity_runtime::world_from(BlobData::new(payload_sections));
    // Identify every entity as it is minted, matching the shipped runtime's
    // `load_blob`, so any asset id resolves to its entity.
    for def in &result.defs {
        let mut component = def.component().map_err(|e| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Asset construction failed: {e}"),
            )
        })?;
        if let Some(locator) = &def.payload {
            component.inject_locator(locator.clone());
        }
        world.add(component, def.name);
    }
    // Load the compiled resource stream into its per-kind tables, exactly as the
    // shipped runtime's `load_blob` does, so the in-memory `cn run -f` world reads
    // audio clips and textures by handle too.
    concinnity_engine::resource::install_tables(&mut world, &mut result.resources);
    world.insert_resource(BlobSceneGroups(result.scene_groups));
    world.insert_resource(BlobMeshBounds(result.mesh_bounds));
    if let Some(budget) = result.physics_budget {
        world.insert_resource(concinnity_engine::protocol::WorldPhysicsBudget(budget));
    }
    // Dev-only source catalogs for the hot-reload watcher (see the scan above).
    world.insert_resource(ColorLutSources(color_lut_source));
    world.insert_resource(EnvironmentMapSources(environment_map_source));
    // Dev-only: the texture source catalog, so the renderer's hot-reload
    // capture and the runtime spawn-by-name path can map a texture handle back to
    // its file / name. Not present in the shipped `load_blob` path.
    world.insert_resource(TextureSources(
        result
            .texture_sources
            .iter()
            .map(|t| TextureSource {
                name_id: t.name_id,
                source: t.source.clone(),
                image_index: t.image_index,
            })
            .collect(),
    ));
    // Dev-only: the material name catalog, so the live draw seam can resolve a
    // material an edit names to the handle it was compiled at.
    world.insert_resource(material_names);
    // Dev-only: the mesh source catalog, so the renderer's hot-reload capture
    // can map a mesh handle back to the `.glb`/`.fbx` that backs it.
    world.insert_resource(MeshSources(
        result
            .mesh_sources
            .iter()
            .map(|m| MeshSource {
                source: m.source.clone(),
                primitive_index: m.primitive_index,
                lod_levels: m.lod_levels,
                lod_distances: m.lod_distances.clone(),
            })
            .collect(),
    ));
    Ok(world)
}

/// Run the full in-memory pipeline on .jsonl text, returning a
/// ready-to-run World without touching any blob files on disk.
pub(crate) fn build_world_from_str<'a>(
    source: impl Into<WorldSource<'a>>,
) -> std::io::Result<World> {
    Ok(build_world_and_shadows(source)?.0)
}

/// `build_world_from_str`, plus the pre-merge args of every generated asset the
/// world patches. An authored line over a generated asset is a sparse patch, so
/// a tool that re-derives one asset's effective args from its line alone needs
/// the baseline the patch merges over.
pub(crate) fn build_world_and_shadows<'a>(
    source: impl Into<WorldSource<'a>>,
) -> std::io::Result<(World, Vec<concinnity_cook::build_only::ShadowedAsset>)> {
    let loaded = prepare(source.into())?;
    let shadowed = loaded.shadowed.clone();
    Ok((world_from_assets(loaded.assets)?, shadowed))
}

/// Read a .jsonl file from disk and run the full in-memory pipeline on it,
/// returning a ready-to-run World and the expanded entries it was built from.
/// An entry's position in the list is its entity's `AssetId`.
pub(crate) fn build_world_and_assets(
    world_path: &Path,
) -> std::io::Result<(World, Vec<WorldJsonlAsset>)> {
    let loaded = prepare_path(world_path)?;
    let assets = loaded.assets.clone();
    Ok((world_from_assets(loaded.assets)?, assets))
}

/// Run `build` under name tables of its own, leaving the calling thread's in
/// place, and return what it built with the tables it interned.
pub(crate) fn isolated<T>(
    build: impl FnOnce() -> std::io::Result<T>,
) -> std::io::Result<(T, Arc<BuildTables>)> {
    let scope = BuildScope::fresh();
    let built = build()?;
    let tables = asset_id::current_tables();
    drop(scope);
    Ok((built, tables))
}

fn prepare_path(world_path: &Path) -> std::io::Result<LoadedWorld> {
    let content = std::fs::read_to_string(world_path)?;
    let root = crate::project::content_root();
    prepare(WorldSource::file(&content, world_path, root.as_deref()))
}

// Compile the file at `json_path` into the project's state tree, showing
// the build's status as it runs and printing every validation error before
// failing. The CLI commands that rebuild a .jsonl file go through here.
pub(crate) fn build_world_file(json_path: &Path) -> std::io::Result<()> {
    build_world_file_as(json_path, json_path, Verbosity::Normal, &Reporter::none()).map(drop)
}

// `build_world_file` with the world named `shown` in the status, for a build
// of a staged copy that stands in for it, reporting its stages to `status`.
// Returns the expanded entries it cooked.
pub(crate) fn build_world_file_as(
    json_path: &Path,
    shown: &Path,
    verbosity: Verbosity,
    status: &Reporter,
) -> std::io::Result<Vec<WorldJsonlAsset>> {
    build_world(json_path, shown, verbosity, crate::cook_targets(), status)
}

// `build_world_file` for only `targets`, for an export whose player carries
// fewer backends than this `cn`.
pub(crate) fn build_world_file_for(
    json_path: &Path,
    targets: concinnity_core::platform::PlatformSet,
) -> std::io::Result<()> {
    build_world(
        json_path,
        json_path,
        Verbosity::Normal,
        targets,
        &Reporter::none(),
    )
    .map(drop)
}

fn build_world(
    json_path: &Path,
    shown: &Path,
    verbosity: Verbosity,
    targets: concinnity_core::platform::PlatformSet,
    status: &Reporter,
) -> std::io::Result<Vec<WorldJsonlAsset>> {
    let tree = crate::project::require()?;
    let content = std::fs::read_to_string(json_path)?;
    let board = BuildStatus::start(&shown.display().to_string(), targets, verbosity);
    let source = WorldSource::file(&content, json_path, Some(tree.content_root()));
    let loaded = match concinnity_cook::prepare_world(source) {
        Ok(loaded) => loaded,
        Err(errs) => {
            board.fail_validation(errs.diagnostics());
            return Err(crate::authoring::validation_failed(errs.diagnostics()));
        }
    };
    board.loaded(&loaded);
    let assets = loaded.assets.clone();
    let lines = CookLines::new(status.clone());
    let report = |p: concinnity_cook::BuildProgress<'_>| {
        board.progress(p);
        lines.apply(p);
    };
    match concinnity_cook::build_loaded(&tree, loaded, targets, Some(&report)) {
        Ok(built) => {
            board.finish(&built);
            Ok(assets)
        }
        Err(e) => {
            board.fail();
            Err(e.into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_host::thread::asset_id;

    #[test]
    fn prepare_accepts_a_valid_world() {
        let loaded = prepare("[\"PhysicsConfig\",{\"$id\":\"phys\"}]\n".into()).unwrap();
        assert!(loaded.assets.iter().any(|a| a.id == "phys"));
        assert!(loaded.authored.contains(&"phys".to_string()));
    }

    #[test]
    fn prepare_rejects_an_invalid_world() {
        assert!(prepare("[\"NotARealAssetType\",{\"$id\":\"odd\"}]\n".into()).is_err());
        assert!(prepare("{ not json\n".into()).is_err());
    }

    fn asset(json: &serde_json::Value) -> WorldJsonlAsset {
        WorldJsonlAsset::from_value(json).expect("typed asset")
    }

    #[test]
    fn the_lut_scan_takes_the_first_source() {
        let assets = [asset(
            &serde_json::json!({"type":"ColorLut","args":{"$id":"grade","source":"luts/warm.cube"}}),
        )];
        assert_eq!(
            scan_color_lut_source(&assets),
            Some("luts/warm.cube".to_string())
        );

        // Only the first is used: the runtime binds handle 0.
        let assets = [
            asset(&serde_json::json!({"type":"ColorLut","args":{"$id":"a","source":"first.cube"}})),
            asset(
                &serde_json::json!({"type":"ColorLut","args":{"$id":"b","source":"second.cube"}}),
            ),
        ];
        assert_eq!(
            scan_color_lut_source(&assets),
            Some("first.cube".to_string())
        );
    }

    // Nothing to watch: no LUT at all, or one with no authored source path.
    #[test]
    fn the_lut_scan_yields_nothing_without_a_source() {
        assert_eq!(scan_color_lut_source(&[]), None);
        let no_source = [asset(
            &serde_json::json!({"type":"ColorLut","args":{"$id":"grade"}}),
        )];
        assert_eq!(scan_color_lut_source(&no_source), None);
        let empty = [asset(
            &serde_json::json!({"type":"ColorLut","args":{"$id":"grade","source":""}}),
        )];
        assert_eq!(scan_color_lut_source(&empty), None);
        let other_kind = [asset(
            &serde_json::json!({"type":"EnvironmentMap","args":{"$id":"sky","source":"x.hdr"}}),
        )];
        assert_eq!(scan_color_lut_source(&other_kind), None);
    }

    // A file-backed environment map carries its re-bake inputs so the watcher
    // can reproduce the original bake; unset ones fall back to the schema
    // defaults rather than zero.
    #[test]
    fn the_environment_map_scan_defaults_the_unset_bake_inputs() {
        let assets = [asset(
            &serde_json::json!({"type":"EnvironmentMap","args":{"$id":"sky","source":"studio.hdr"}}),
        )];
        let info = scan_environment_map_source(&assets).expect("a file-backed map");
        assert_eq!(info.source, "studio.hdr");
        assert_eq!(info.prefilter_face_size, 512);
        assert_eq!(info.irradiance_face_size, 8);
        assert_eq!(info.prefilter_samples, 1024);
        assert_eq!(info.prefilter_clamp, 12.0);
    }

    #[test]
    fn the_environment_map_scan_carries_the_authored_bake_inputs() {
        let assets = [asset(&serde_json::json!({
            "type":"EnvironmentMap","args":{
                "$id":"sky",
                "source":"studio.hdr",
                "prefilter_face_size": 256,
                "irradiance_face_size": 16,
                "prefilter_samples": 64,
                "prefilter_clamp": 4.5
            }
        }))];
        let info = scan_environment_map_source(&assets).expect("a file-backed map");
        assert_eq!(info.prefilter_face_size, 256);
        assert_eq!(info.irradiance_face_size, 16);
        assert_eq!(info.prefilter_samples, 64);
        assert_eq!(info.prefilter_clamp, 4.5);
    }

    // A procedural map has no file behind it, so there is nothing to watch --
    // even when a stale `source` is still authored alongside the generator.
    #[test]
    fn the_environment_map_scan_skips_a_procedural_map() {
        let generated = [asset(&serde_json::json!({
            "type":"EnvironmentMap","args":{"$id":"sky","generator":"sky"}
        }))];
        assert!(scan_environment_map_source(&generated).is_none());

        let both = [asset(&serde_json::json!({
            "type":"EnvironmentMap","args":{"$id":"sky","generator":"sky","source":"studio.hdr"}
        }))];
        assert!(scan_environment_map_source(&both).is_none());

        assert!(scan_environment_map_source(&[]).is_none());
        let no_source = [asset(
            &serde_json::json!({"type":"EnvironmentMap","args":{"$id":"sky"}}),
        )];
        assert!(scan_environment_map_source(&no_source).is_none());
    }

    // The assembled world publishes both dev-only source catalogs, which is
    // what seeds the hot-reload watcher.
    #[test]
    fn the_assembled_world_publishes_the_watcher_source_catalogs() {
        let loaded = prepare("[\"PhysicsConfig\",{\"$id\":\"phys\"}]\n".into()).unwrap();
        let world = world_from_assets(loaded.assets).unwrap();
        assert!(
            world
                .resource::<ColorLutSources>()
                .is_some_and(|s| s.0.is_none()),
            "a world with no LUT publishes an empty catalog, not none at all"
        );
        assert!(world.resource::<EnvironmentMapSources>().is_some());
    }

    #[test]
    fn world_from_assets_assembles_an_in_memory_world() {
        let loaded = prepare("[\"PhysicsConfig\",{\"$id\":\"phys\"}]\n".into()).unwrap();
        let expanded = loaded.assets.len();
        let world = world_from_assets(loaded.assets).unwrap();
        // Every expanded asset landed as a component on an entity of its own,
        // identified so its id resolves to it; nothing was dropped on the way
        // through compile + assembly.
        let identified = world
            .query::<concinnity_engine::components::Identity>()
            .count();
        assert_eq!(identified, expanded);
        assert_eq!(world.component_count(), 2 * expanded);
        let index = world
            .resource::<concinnity_engine::ecs::EntityById>()
            .expect("assembly identifies every entity");
        assert_eq!(index.len(), expanded);
    }

    #[test]
    fn build_world_from_str_assembles_an_in_memory_world() {
        // The string path must produce the same assembled world as the
        // file-backed path.
        let world = build_world_from_str("[\"PhysicsConfig\",{\"$id\":\"phys\"}]\n").unwrap();
        assert!(world.component_count() >= 1);
    }

    #[test]
    fn build_world_from_missing_path_is_not_found() {
        let err = build_world_and_assets(Path::new("/no/such/concinnity-world-xyz.jsonl"))
            .map(drop)
            .expect_err("a missing world path must error");
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);
    }

    // The in-memory build records each compiled Material's identity, dense by
    // the handle cook assigned it, so the live draw seam can resolve a
    // material an edit names against the running world.
    #[test]
    fn an_in_memory_build_records_its_material_identities() {
        crate::test_support::isolate_state_dir();
        let world = build_world_from_str(concat!(
            "[\"Material\",{\"$id\":\"steel\",\"roughness\":0.4}]\n",
            "[\"Material\",{\"$id\":\"glass\",\"transparent\":true}]\n",
        ))
        .expect("a material-only world compiles");
        let names = world
            .resource::<MaterialNames>()
            .expect("the catalog is installed");
        assert_eq!(
            names.0,
            vec![asset_id::intern("steel").0, asset_id::intern("glass").0,],
            "declaration order is handle order"
        );
    }
}
