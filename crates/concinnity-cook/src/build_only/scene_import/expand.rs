// Build-time expansion: SceneImport -> Texture / Material / Mesh / Model /
// Prop / InstancedProp / lights / Camera3D. The heavy lifting (parsing, triangulation, transform
// composition) lives in `crate::import::scene`; this pass reads the import's
// args, threads them through, and substitutes each SceneImport entry with its
// generated entry list. The result is content-addressed by source contents +
// options, so an unchanged source skips the parse entirely on a rebuild.

use crate::world_builder::Diagnostic;
use std::collections::{HashMap, HashSet};
use std::path::Path;

use crate::authoring::registry::RegisteredType;
use crate::authoring::registry::build_only::SceneImport;
use crate::build_only::expand::{ExpandReport, asset_name, registered_type, schema_args};
use crate::build_only::membership::scope_to_scene;
use crate::import::scene::{ImportOptions, SceneExpansion, expand_scene, sanitize_name};

// The kind an expansion's entries carry in the build segment, which is what
// keeps them out of the payloads sharing that file.
const EXPANSION: crate::cache::CacheEntryKind = crate::cache::CacheEntryKind::Expansion;

// Replace every SceneImport asset with the asset entries its source file
// expands to. Generated names are prefixed with the import's (unique) asset
// name, so they only meet a hand-authored asset when the user declared a patch
// of a generated entry in a .jsonl file; the authored fields win and the rest
// keep the generated values (`shadow::merge_args`). The same name held by a
// different type cannot be such a patch, so it stays a hard error. The
// Camera3D is emitted only when the world declares no camera of its own (yours
// always wins) and `emit_camera` is not disabled.
pub(crate) fn expand_scene_imports(
    assets: &mut Vec<serde_json::Value>,
    report: &mut ExpandReport,
    root: Option<&Path>,
) -> Result<(), Diagnostic> {
    if !assets
        .iter()
        .any(|v| registered_type(v) == Some(RegisteredType::SceneImport))
    {
        return Ok(());
    }

    // A user-declared camera always wins the runtime's first-Camera3D query, so
    // an import frames its own camera only when the world declares none.
    // CameraShot expands to a Camera3D later, so it counts as a declared camera
    // here even though it hasn't expanded yet.
    let world_has_camera = assets.iter().any(|v| {
        matches!(
            registered_type(v),
            Some(RegisteredType::Camera3D | RegisteredType::CameraShot)
        )
    });
    // Track whether a framed camera has already been emitted so two imports
    // don't each add a competing one.
    let mut camera_emitted = false;

    // The assets the world declares itself, by name, with the type each one
    // holds: a generated entry landing on one of these is the user's override.
    let authored: HashMap<String, RegisteredType> = assets
        .iter()
        .filter(|v| registered_type(v) != Some(RegisteredType::SceneImport))
        .filter_map(|v| Some((asset_name(v), registered_type(v)?)))
        .filter(|(n, _)| !n.is_empty())
        .collect();
    // Names emitted by earlier imports. Two imports generating the same name is
    // a conflict between them, not an override, so it stays an error.
    let mut taken: HashSet<String> = HashSet::new();

    let mut result: Vec<serde_json::Value> = Vec::new();
    // Shadow hits found while draining: the authored patch line may not be in
    // `result` yet, so the merges apply after the rebuild.
    let mut merges: Vec<(String, serde_json::Value)> = Vec::new();
    for value in assets.drain(..) {
        if registered_type(&value) != Some(RegisteredType::SceneImport) {
            result.push(value);
            continue;
        }

        let import_name = asset_name(&value);
        let import: SceneImport =
            schema_args(RegisteredType::SceneImport, &import_name, value.get("args"))?;
        if import.source.is_empty() {
            return Err(Diagnostic::asset(
                "SceneImport",
                &import_name,
                "missing `source`",
            ));
        }

        let scale = import.light_intensity_scale;
        if !scale.is_finite() || scale < 0.0 {
            return Err(Diagnostic::asset(
                "SceneImport",
                &import_name,
                format!("`light_intensity_scale` must be 0 or more, not {scale}"),
            ));
        }

        let opts = ImportOptions {
            name_prefix: sanitize_name(&import_name),
            texture_max_size: import.texture_max_size,
            emissive_map_strength: import.emissive_map_strength,
            light_intensity_scale: scale,
            emit_camera: import.emit_camera && !world_has_camera && !camera_emitted,
        };

        // Stamped outside `expand_one`: the generated entries are cached by
        // source contents + options, which do not include the scene.
        let SceneExpansion {
            mut entries,
            dropped,
        } = expand_one(&import.source, &opts, root)
            .map_err(|e| Diagnostic::asset("SceneImport", &import_name, e.to_string()))?;
        for feature in dropped {
            tracing::warn!("'{}': {feature}", import.source);
        }
        scope_to_scene(&mut entries, &import.scene);

        for entry in entries {
            if !resolve_entry(&entry, &authored, &mut taken, &import_name, report)? {
                let name = asset_name(&entry);
                let args = entry.get("args").cloned().unwrap_or(serde_json::json!({}));
                merges.push((name, args));
                continue;
            }
            if registered_type(&entry) == Some(RegisteredType::Camera3D) {
                camera_emitted = true;
            }
            result.push(entry);
        }
    }

    for (name, template_args) in &merges {
        crate::build_only::shadow::merge_into_authored(&mut result, name, template_args);
    }
    *assets = result;
    Ok(())
}

// Whether one generated entry should be emitted, recording the outcome so every
// generated asset is accounted for. `false` means the world declares its own
// patch of the entry, which the caller merges the generated args under.
fn resolve_entry(
    entry: &serde_json::Value,
    authored: &HashMap<String, RegisteredType>,
    taken: &mut HashSet<String>,
    import_name: &str,
    report: &mut ExpandReport,
) -> Result<bool, Diagnostic> {
    let name = asset_name(entry);
    if !name.is_empty() && !taken.insert(name.clone()) {
        return Err(Diagnostic::asset(
            "SceneImport",
            import_name,
            format!(
                "generated asset name '{name}' collides with an asset generated by \
             another import; rename one of the imports"
            ),
        ));
    }

    if let Some(&authored_type) = authored.get(&name) {
        if registered_type(entry) != Some(authored_type) {
            return Err(Diagnostic::asset(
                "SceneImport",
                import_name,
                format!(
                    "generated asset '{}' ({}) collides with your {} asset of \
                 the same name; rename that asset or the import",
                    name,
                    type_of(entry),
                    authored_type.as_str()
                ),
            ));
        }
        let args = entry.get("args").cloned().unwrap_or(serde_json::json!({}));
        report.record_shadowed(&name, authored_type, import_name, args);
        return Ok(false);
    }

    if !name.is_empty()
        && let Some(asset_type) = registered_type(entry)
    {
        report.record_generated(&name, asset_type, import_name);
    }
    Ok(true)
}

// The entry's declared type as written, for listings and messages.
fn type_of(v: &serde_json::Value) -> String {
    v.get("type")
        .and_then(|t| t.as_str())
        .unwrap_or("?")
        .to_string()
}

// Expand one import, served from the content-addressed cache when the source
// file and options are unchanged. The cache stores the generated JSON entry
// list with the features it leaves out, so a rebuild of an unchanged import
// never re-parses the (potentially very large) source file. Best-effort: a
// corrupt or absent entry falls back to a fresh expansion.
fn expand_one(
    source: &str,
    opts: &ImportOptions,
    root: Option<&Path>,
) -> std::io::Result<SceneExpansion> {
    let key_args = serde_json::json!({
        "prefix": opts.name_prefix,
        "texture_max_size": opts.texture_max_size,
        "emissive_map_strength": opts.emissive_map_strength,
        "light_intensity_scale": opts.light_intensity_scale,
        "emit_camera": opts.emit_camera,
    });
    let key = crate::cache::expand_key(source, &key_args, root);

    if let Some(bytes) = crate::cache::load(EXPANSION, &key)
        && let Ok(expansion) = serde_json::from_slice(&bytes)
    {
        return Ok(expansion);
    }

    let expansion = expand_scene(source, opts, root)?;
    if let Ok(bytes) = serde_json::to_vec(&expansion) {
        crate::cache::store(EXPANSION, &key, &bytes);
    }
    Ok(expansion)
}

#[cfg(test)]
mod tests {
    use super::*;

    // A world with no SceneImport is left untouched.
    #[test]
    fn passes_through_without_imports() {
        let mut assets = vec![serde_json::json!({"type":"Logger","args":{"$id":"x"}})];
        let mut report = ExpandReport::default();
        expand_scene_imports(&mut assets, &mut report, None).unwrap();
        assert_eq!(assets.len(), 1);
        assert_eq!(assets[0]["type"], "Logger");
    }

    #[test]
    fn missing_source_is_an_error() {
        let mut assets = vec![serde_json::json!({
            "type": "SceneImport", "args": {"$id": "scene"}
        })];
        let mut report = ExpandReport::default();
        let err = expand_scene_imports(&mut assets, &mut report, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("missing `source`"));
    }

    // An import with no args at all is the same missing-source failure.
    #[test]
    fn an_import_without_args_is_a_missing_source() {
        let mut assets = vec![serde_json::json!({"type":"SceneImport","args":{"$id":"scene"}})];
        let mut report = ExpandReport::default();
        let err = expand_scene_imports(&mut assets, &mut report, None)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("SceneImport 'scene': missing `source`"),
            "{err}"
        );
    }

    // A field of the wrong shape fails the build naming the import and the
    // field, where it used to fall back to a default.
    #[test]
    fn malformed_fields_name_the_import_and_the_field() {
        for (args, field) in [
            (serde_json::json!({"source": 4}), "`source`"),
            (
                serde_json::json!({"source": "a.glb", "texture_max_size": -1}),
                "`texture_max_size`",
            ),
            (
                serde_json::json!({"source": "a.glb", "emit_camera": "no"}),
                "`emit_camera`",
            ),
            (
                serde_json::json!({"source": "a.glb", "emissive_map_strength": [3]}),
                "`emissive_map_strength`",
            ),
        ] {
            let mut assets = vec![
                serde_json::json!({"type": "SceneImport", "args": crate::authoring::world::args_with_id(args, "scene")}),
            ];
            let mut report = ExpandReport::default();
            let err = expand_scene_imports(&mut assets, &mut report, None)
                .unwrap_err()
                .to_string();
            assert!(
                err.starts_with("SceneImport 'scene': invalid args: "),
                "{err}"
            );
            assert!(err.contains(field), "{err}");
        }
    }

    #[test]
    fn unsupported_source_format_is_an_error() {
        let mut assets = vec![serde_json::json!({
            "type": "SceneImport", "args": {"$id": "scene", "source": "thing.txt"}
        })];
        let mut report = ExpandReport::default();
        let err = expand_scene_imports(&mut assets, &mut report, None)
            .unwrap_err()
            .to_string();
        // The import name is included so the user knows which entry failed.
        assert!(err.contains("scene"));
        assert!(err.contains(".txt"));
    }

    // A one-triangle text `.gltf` plus the `geo.bin` it references, so a full
    // expansion runs without a binary fixture in the repo.
    fn triangle_gltf(dir: &Path) -> String {
        let mut json = crate::import::glb::test_fixtures::static_triangle_json();
        json["buffers"][0]["uri"] = "geo.bin".into();
        std::fs::write(
            dir.join("geo.bin"),
            crate::import::glb::test_fixtures::static_triangle_bin(),
        )
        .unwrap();
        let path = dir.join("tri.gltf");
        std::fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();
        path.to_string_lossy().into_owned()
    }

    fn scene_import(name: &str, source: &str, extra: &serde_json::Value) -> serde_json::Value {
        let mut args = serde_json::json!({"source": source});
        for (k, v) in extra.as_object().cloned().unwrap_or_default() {
            args[k] = v;
        }
        serde_json::json!({"type": "SceneImport", "args": crate::authoring::world::args_with_id(args, name)})
    }

    // The import is replaced by its generated entries, every one prefixed with
    // the import's name and recorded against it, and the surrounding assets
    // keep their place.
    #[test]
    fn an_import_expands_in_place_and_records_what_it_generated() {
        let dir = tempfile::tempdir().unwrap();
        let source = triangle_gltf(dir.path());
        let mut assets = vec![
            serde_json::json!({"type":"GraphicsConfig","args":{"$id":"gfx"}}),
            scene_import("bistro", &source, &serde_json::json!({})),
        ];
        let mut report = ExpandReport::default();
        expand_scene_imports(&mut assets, &mut report, None).unwrap();

        assert_eq!(assets[0]["args"]["$id"], "gfx");
        assert!(
            !assets
                .iter()
                .any(|v| registered_type(v) == Some(RegisteredType::SceneImport))
        );
        let names: Vec<String> = assets.iter().skip(1).map(asset_name).collect();
        assert!(
            names.iter().all(|n| n.starts_with("bistro_")),
            "unprefixed entries: {names:?}"
        );
        assert!(names.contains(&"bistro_mat_default".to_string()));
        assert!(names.contains(&"bistro_prim_0".to_string()));
        assert!(names.contains(&"bistro_model_0".to_string()));
        // Every generated entry is accounted for in the report.

        assert_eq!(report.generated.len(), names.len());
        assert!(report.generated.iter().all(|g| g.generated_by == "bistro"));
    }

    // The framed camera is the import's own: it is emitted only when the world
    // declares no camera, and never twice across two imports.
    #[test]
    fn the_framed_camera_yields_to_the_world_and_to_earlier_imports() {
        let dir = tempfile::tempdir().unwrap();
        let source = triangle_gltf(dir.path());
        let cameras = |assets: &[serde_json::Value]| {
            assets
                .iter()
                .filter(|v| registered_type(v) == Some(RegisteredType::Camera3D))
                .count()
        };

        let mut alone = vec![scene_import("a", &source, &serde_json::json!({}))];
        expand_scene_imports(&mut alone, &mut ExpandReport::default(), None).unwrap();
        assert_eq!(cameras(&alone), 1);

        // Two imports: only the first frames a camera.
        let mut pair = vec![
            scene_import("a", &source, &serde_json::json!({})),
            scene_import("b", &source, &serde_json::json!({})),
        ];
        expand_scene_imports(&mut pair, &mut ExpandReport::default(), None).unwrap();
        assert_eq!(cameras(&pair), 1);

        // A CameraShot has not expanded to its Camera3D yet, but still counts
        // as the world's own camera.
        let mut authored = vec![
            serde_json::json!({"type":"CameraShot","args":{"$id":"cam"}}),
            scene_import("a", &source, &serde_json::json!({})),
        ];
        expand_scene_imports(&mut authored, &mut ExpandReport::default(), None).unwrap();
        assert_eq!(cameras(&authored), 0);

        // Or the import can decline to frame one at all.
        let mut declined = vec![scene_import(
            "a",
            &source,
            &serde_json::json!({"emit_camera": false}),
        )];
        expand_scene_imports(&mut declined, &mut ExpandReport::default(), None).unwrap();
        assert_eq!(cameras(&declined), 0);
    }

    // The import's texture budget reaches every Texture entry it generates.
    // `emissive_map_strength` rides along in the same options (the FBX importer
    // is the one that consumes it), so it is set here too.
    #[test]
    fn import_options_reach_the_generated_textures() {
        let dir = tempfile::tempdir().unwrap();
        let mut json = crate::import::glb::test_fixtures::static_triangle_json();
        json["buffers"][0]["uri"] = "geo.bin".into();
        json["images"] = serde_json::json!([{"uri": "albedo.png"}]);
        std::fs::write(
            dir.path().join("geo.bin"),
            crate::import::glb::test_fixtures::static_triangle_bin(),
        )
        .unwrap();
        let source = dir.path().join("tex.gltf");
        std::fs::write(&source, serde_json::to_vec(&json).unwrap()).unwrap();

        let mut assets = vec![scene_import(
            "bistro",
            &source.to_string_lossy(),
            &serde_json::json!({"texture_max_size": 128, "emissive_map_strength": 5.0}),
        )];
        let mut report = ExpandReport::default();
        expand_scene_imports(&mut assets, &mut report, None).unwrap();

        let tex = assets
            .iter()
            .find(|v| registered_type(v) == Some(RegisteredType::Texture))
            .expect("a Texture entry per glTF image");
        assert_eq!(asset_name(tex), "bistro_tex_0");
        assert_eq!(tex["args"]["max_size"], 128);
        assert_eq!(tex["args"]["image_index"], 0);
    }

    // Run twice over one file, so a cached expansion cannot answer for another
    // scale.
    #[test]
    fn the_light_scale_reaches_the_imported_lights() {
        let dir = tempfile::tempdir().unwrap();
        let mut json = crate::import::glb::test_fixtures::static_triangle_json();
        json["buffers"][0]["uri"] = "geo.bin".into();
        json["extensionsUsed"] = serde_json::json!(["KHR_lights_punctual"]);
        json["extensions"] = serde_json::json!({
            "KHR_lights_punctual": {"lights": [{"type": "point", "intensity": 800.0}]}
        });
        json["nodes"][0]["extensions"] = serde_json::json!({"KHR_lights_punctual": {"light": 0}});
        std::fs::write(
            dir.path().join("geo.bin"),
            crate::import::glb::test_fixtures::static_triangle_bin(),
        )
        .unwrap();
        let source = dir.path().join("lit.gltf");
        std::fs::write(&source, serde_json::to_vec(&json).unwrap()).unwrap();

        for (extra, want) in [
            (serde_json::json!({}), 800.0),
            (serde_json::json!({"light_intensity_scale": 0.125}), 100.0),
        ] {
            let mut assets = vec![scene_import("lit", &source.to_string_lossy(), &extra)];
            expand_scene_imports(&mut assets, &mut ExpandReport::default(), None).unwrap();
            let light = assets
                .iter()
                .find(|v| registered_type(v) == Some(RegisteredType::PointLight))
                .expect("a PointLight per glTF point light");
            assert_eq!(light["args"]["intensity"], want);
        }
    }

    #[test]
    fn a_negative_light_scale_is_an_error() {
        let mut assets = vec![scene_import(
            "lit",
            "a.glb",
            &serde_json::json!({"light_intensity_scale": -1.0}),
        )];
        let err = expand_scene_imports(&mut assets, &mut ExpandReport::default(), None)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("SceneImport 'lit': `light_intensity_scale` must be 0 or more"),
            "{err}"
        );
    }

    // A generated entry landing on an authored asset of another type is a hard
    // error, reported from the middle of a real expansion.
    #[test]
    fn a_type_clash_during_expansion_aborts_the_import() {
        let dir = tempfile::tempdir().unwrap();
        let source = triangle_gltf(dir.path());
        let mut assets = vec![
            serde_json::json!({"type":"Sprite","args":{"$id":"bistro_mat_default"}}),
            scene_import("bistro", &source, &serde_json::json!({})),
        ];
        let mut report = ExpandReport::default();
        let err = expand_scene_imports(&mut assets, &mut report, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("bistro_mat_default"), "{err}");
        assert!(err.contains("Sprite"), "{err}");
    }

    // An entry with no name claims nothing and is recorded against nothing, but
    // is still emitted.
    #[test]
    fn a_nameless_entry_is_emitted_without_being_recorded() {
        let entry = serde_json::json!({"type": "Material"});
        let mut report = ExpandReport::default();
        let mut taken = HashSet::new();
        assert!(resolve_entry(&entry, &authored_map(&[]), &mut taken, "b", &mut report).unwrap());
        assert!(report.generated.is_empty());
        assert!(taken.is_empty());
    }

    // The user's edited copy of a generated entry wins; the generated one is
    // dropped from the world and recorded as shadowed.
    #[test]
    fn an_authored_copy_replaces_the_generated_entry_in_the_world() {
        let dir = tempfile::tempdir().unwrap();
        let source = triangle_gltf(dir.path());
        let mut assets = vec![
            serde_json::json!({
                "type":"Material","args":{"$id":"bistro_mat_default","roughness":0.1}
            }),
            scene_import("bistro", &source, &serde_json::json!({})),
        ];
        let mut report = ExpandReport::default();
        expand_scene_imports(&mut assets, &mut report, None).unwrap();

        let mats: Vec<&serde_json::Value> = assets
            .iter()
            .filter(|v| asset_name(v) == "bistro_mat_default")
            .collect();
        assert_eq!(mats.len(), 1);
        assert_eq!(mats[0]["args"]["roughness"], 0.1);
        assert_eq!(report.shadowed.len(), 1);
        assert_eq!(report.shadowed[0].name, "bistro_mat_default");
    }

    fn authored_map(pairs: &[(&str, RegisteredType)]) -> HashMap<String, RegisteredType> {
        pairs.iter().map(|(n, t)| (n.to_string(), *t)).collect()
    }

    fn resolve(
        entry: &serde_json::Value,
        authored: &HashMap<String, RegisteredType>,
        report: &mut ExpandReport,
    ) -> Result<bool, Diagnostic> {
        let mut taken = HashSet::new();
        resolve_entry(entry, authored, &mut taken, "bistro", report)
    }

    // Nothing authored claims the name: the generated entry is emitted and
    // recorded against the import that produced it.
    #[test]
    fn a_generated_entry_is_emitted_and_recorded() {
        let entry = serde_json::json!({"type": "Material", "args": {"$id": "bistro_mat_wood"}});
        let mut report = ExpandReport::default();
        assert!(resolve(&entry, &authored_map(&[]), &mut report).unwrap());
        assert!(report.shadowed.is_empty());
        assert_eq!(report.generated.len(), 1);
        assert_eq!(report.generated[0].name, "bistro_mat_wood");
        assert_eq!(report.generated[0].asset_type, RegisteredType::Material);
        assert_eq!(report.generated[0].generated_by, "bistro");
    }

    // The user copied the generated entry into a .jsonl file to edit it: their
    // copy wins, the generated one is dropped, and the skip is recorded so the
    // asset is still accounted for.
    #[test]
    fn an_authored_copy_shadows_the_generated_entry() {
        let entry = serde_json::json!({"type": "Material", "args": {"$id": "bistro_mat_wood"}});
        let authored = authored_map(&[("bistro_mat_wood", RegisteredType::Material)]);
        let mut report = ExpandReport::default();
        assert!(!resolve(&entry, &authored, &mut report).unwrap());
        assert!(report.generated.is_empty());
        assert_eq!(report.shadowed.len(), 1);
        assert_eq!(report.shadowed[0].name, "bistro_mat_wood");
        assert_eq!(report.shadowed[0].asset_type, RegisteredType::Material);
        assert_eq!(report.shadowed[0].generated_by, "bistro");
    }

    // Shadowing matches on the exact type: the same type is the user's copy,
    // while an entry whose type does not parse cannot be.
    #[test]
    fn shadowing_matches_the_exact_type() {
        let entry = serde_json::json!({"type": "Camera3D", "args": {"$id": "bistro_cam"}});
        let authored = authored_map(&[("bistro_cam", RegisteredType::Camera3D)]);
        let mut report = ExpandReport::default();
        assert!(!resolve(&entry, &authored, &mut report).unwrap());
        assert_eq!(report.shadowed.len(), 1);
        assert_eq!(report.shadowed[0].asset_type, RegisteredType::Camera3D);

        let inexact = serde_json::json!({"type": "camera_3d", "args": {"$id": "bistro_cam"}});
        let mut report = ExpandReport::default();
        assert!(resolve(&inexact, &authored, &mut report).is_err());
        assert!(report.shadowed.is_empty());
    }

    // A same-name asset of a different type cannot be a copy of the generated
    // entry, so it is an accident worth reporting rather than an override.
    #[test]
    fn a_same_name_different_type_asset_is_an_error() {
        let entry = serde_json::json!({"type": "Material", "args": {"$id": "bistro_mat_wood"}});
        let authored = authored_map(&[("bistro_mat_wood", RegisteredType::Sprite)]);
        let mut report = ExpandReport::default();
        let err = resolve(&entry, &authored, &mut report)
            .unwrap_err()
            .to_string();
        // Both types and the import are named so the conflict is actionable.
        assert!(err.contains("bistro_mat_wood"), "{err}");
        assert!(err.contains("Material"), "{err}");
        assert!(err.contains("Sprite"), "{err}");
        assert!(err.contains("bistro"), "{err}");
        assert!(report.shadowed.is_empty());
        assert!(report.generated.is_empty());
    }

    // Two imports generating the same name is a conflict between them, not a
    // user override, so it stays a hard error.
    #[test]
    fn two_imports_generating_the_same_name_is_an_error() {
        let entry = serde_json::json!({"type": "Material", "args": {"$id": "shared_mat"}});
        let authored = authored_map(&[]);
        let mut report = ExpandReport::default();
        let mut taken = HashSet::new();
        assert!(resolve_entry(&entry, &authored, &mut taken, "first", &mut report).unwrap());
        let err = resolve_entry(&entry, &authored, &mut taken, "second", &mut report)
            .unwrap_err()
            .to_string();
        assert!(err.contains("another import"), "{err}");
        assert!(err.contains("shared_mat"), "{err}");
    }

    #[test]
    fn type_of_reads_the_declared_type_as_written() {
        let v = serde_json::json!({"type": "Material", "args": {"$id": "m"}});
        assert_eq!(type_of(&v), "Material");
        assert_eq!(type_of(&serde_json::json!({"name": "m"})), "?");
        let c = serde_json::json!({"type": "Camera_3D"});
        assert_eq!(type_of(&c), "Camera_3D");
    }
}
