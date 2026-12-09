//! The world-file reload passes. [`read_world`] re-reads the on-disk source
//! once, and each pass diffs its entries against the captured state. The
//! `ProceduralMesh` and `VolumetricFog` passes apply the changes through the
//! backend and return what they did for the drive to log; the `Story` pass
//! returns the changed graphs for the caller to hand over.

use concinnity_cook::authoring::registry::RegisteredType;
use concinnity_cook::authoring::world::{entry_type, take_entry_id};
use concinnity_engine::components::{ProceduralMesh, Story, VolumetricFog};
use concinnity_engine::gfx::mesh_payload;
use concinnity_engine::render::world_load::source_maps::ProceduralMeshSourceMap;
use concinnity_engine::render::{backend, environment::volumetric_fog};
use std::path::Path;

use super::apply::{self, Tally};
use super::state::DecodedMesh;

// The world file re-read from disk and expanded the way the build expands it,
// so generated entries match what the running world was built from. `None`
// (logged) when it cannot be read or expanded: the passes then have nothing to
// apply and the running world stays as it is.
pub(super) fn read_world(path: &Path) -> Option<Vec<serde_json::Value>> {
    let expanded = std::fs::read_to_string(path).and_then(|content| {
        concinnity_cook::build_only::expand_world_from_str(concinnity_cook::WorldSource::file(
            &content,
            path,
            crate::project::content_root().as_deref(),
        ))
    });
    expanded
        .inspect_err(|e| {
            tracing::error!(
                "world hot-reload: failed to load '{}': {e} (kept the running world)",
                path.display(),
            );
        })
        .ok()
}

// Per-reload tally for the volumetric-fog path. Counts are surfaced separately
// so a single info! line per asset class keeps the log readable.
#[derive(Default, Debug)]
pub(crate) struct FogReloadResult {
    // True when the resolved `Option<FogSettings>` differed from what was
    // last pushed; the trait call fired and the dedupe state advanced.
    pub updated: bool,
}

// Push the first `VolumetricFog` the world's `entries` declare through
// [`RenderBackend::update_fog_settings`]. Disabled / missing assets push
// `None`. Each authored asset runs through the same clamp chain as init:
// [`concinnity_engine::components::VolumetricFog::from_args`] (asset-side
// floors) then
// [`concinnity_engine::render::environment::volumetric_fog::FogSettings::resolve`]
// (gfx-side ceilings), so a reload cannot land out-of-range values.
//
// `last_pushed` is the dedupe state owned by the caller; the function
// compares the freshly-resolved value against it and only fires the trait
// call (and reports `updated = true`) on a real change. Backend-agnostic:
// rides on the `update_fog_settings` trait, which has a default no-op on
// backends that have not yet implemented runtime fog mutation.
pub(super) fn reload_volumetric_fog(
    entries: &[serde_json::Value],
    last_pushed: &mut Option<volumetric_fog::FogSettings>,
    backend: &mut dyn backend::RenderBackend,
) -> FogReloadResult {
    let mut result = FogReloadResult::default();

    // First declared VolumetricFog wins; mirrors the graphics init drain. A
    // missing entry or one with `enabled = false` resolves to `None`, which
    // disables the pass.
    let mut resolved: Option<volumetric_fog::FogSettings> = None;
    for entry in entries {
        if entry_type(entry) != Some(RegisteredType::VolumetricFog) {
            continue;
        }
        let args = entry
            .get("args")
            .cloned()
            .unwrap_or(serde_json::Value::Null);
        let parsed: VolumetricFog = match serde_json::from_value(args) {
            Ok(p) => p,
            Err(e) => {
                tracing::warn!(
                    "VolumetricFog hot-reload: failed to parse args: {} (kept previous state)",
                    e,
                );
                return result;
            }
        };
        // Apply the build-side validator, exactly as a rebuild would at bake.
        let clamped = concinnity_cook::authoring::validate::volumetric_fog(parsed);
        resolved = volumetric_fog::resolve_asset(&clamped);
        break;
    }

    if resolved != *last_pushed {
        backend.update_fog_settings(resolved);
        *last_pushed = resolved;
        result.updated = true;
    }
    result
}

// Per-reload tally for the procedural-mesh path. Counts are surfaced separately
// so a single info! line per asset class keeps the log readable.
#[derive(Default, Debug)]
pub(crate) struct ProceduralMeshReloadResult {
    // Procedural meshes whose args differed from the captured snapshot and
    // whose regenerated geometry was pushed to the backend (in-place
    // `update_mesh_geometry` or batched `rebuild_static_geometry`).
    pub regenerated: usize,
    // Procedural meshes whose args matched the snapshot: nothing pushed.
    pub unchanged: usize,
    // Procedural meshes whose generator returned an error (left at the
    // pre-reload geometry).
    pub failed: usize,
}

// Diff every captured `ProceduralMesh` against the generator args the world's
// `entries` give it, regenerate the ones that differ, and apply them the way a
// file-backed `Mesh` reload is applied. Updates the captured args on success so
// a subsequent reload diffs against the post-edit state.
pub(super) fn reload_procedural_meshes(
    entries: &[serde_json::Value],
    procedural_meshes: &mut ProceduralMeshSourceMap,
    backend: &mut dyn backend::GeometryRebuild,
) -> ProceduralMeshReloadResult {
    let mut result = ProceduralMeshReloadResult::default();

    // Build a name -> entry map from the new JSONL for O(N) per-entry lookup:
    // the parsed component (typed equality against the captured init state,
    // so both sides see identical filled-in defaults) plus the raw args JSON
    // the regen compile consumes.
    let mut new_args_by_name: std::collections::HashMap<
        String,
        (ProceduralMesh, serde_json::Value),
    > = std::collections::HashMap::new();
    for entry in entries {
        if entry_type(entry) != Some(RegisteredType::ProceduralMesh) {
            continue;
        }
        let mut entry = entry.clone();
        let Some(name) = take_entry_id(&mut entry) else {
            continue;
        };
        let raw_args = entry
            .get("args")
            .cloned()
            .unwrap_or(serde_json::Value::Null);
        let parsed: ProceduralMesh = match serde_json::from_value(raw_args.clone()) {
            Ok(p) => p,
            Err(e) => {
                tracing::warn!(
                    "ProceduralMesh hot-reload: failed to parse '{}' args: {} \
                         (kept old geometry)",
                    name,
                    e
                );
                continue;
            }
        };
        new_args_by_name.insert(name, (parsed, raw_args));
    }

    let mut regenerated: Vec<DecodedMesh> = Vec::new();
    for (entry_idx, entry) in procedural_meshes.entries.iter().enumerate() {
        let Some((new_args, raw_args)) = new_args_by_name.get(&entry.name) else {
            // No matching entry in the new JSONL: treat as removed-from-jsonl.
            // We deliberately do not destroy the existing draws here: a Prop
            // referencing this mesh is still rendering through its draw slot.
            result.unchanged += 1;
            continue;
        };
        if new_args == &entry.args {
            result.unchanged += 1;
            continue;
        }

        // Regenerate from the new args.
        let payload = match concinnity_cook::compile::mesh::compile_mesh_payload(raw_args) {
            Ok(b) => b,
            Err(e) => {
                tracing::warn!(
                    "ProceduralMesh hot-reload: regen failed for '{}': {} (kept old geometry)",
                    entry.name,
                    e
                );
                result.failed += 1;
                continue;
            }
        };
        let (vertices, indices, lod_alternates) =
            match mesh_payload::deserialize_with_lods(&payload) {
                Ok(t) => t,
                Err(e) => {
                    tracing::warn!(
                        "ProceduralMesh hot-reload: deserialize failed for '{}': {} \
                         (kept old geometry)",
                        entry.name,
                        e
                    );
                    result.failed += 1;
                    continue;
                }
            };

        regenerated.push(DecodedMesh {
            entry_idx,
            vertices,
            indices,
            lod_alternates,
        });
    }

    let mut tally = Tally::new(result.failed);
    let map_entries = &procedural_meshes.entries;
    let applied = apply::static_meshes(
        backend,
        &regenerated,
        |idx| {
            map_entries.get(idx).map(|e| apply::MeshSlots {
                name: format!("ProceduralMesh '{}'", e.name),
                draws: &e.draw_indices,
            })
        },
        &mut tally,
    );
    result.regenerated = tally.reloaded;
    result.failed = tally.failed;

    // A refused mesh keeps its captured args, so the next reload still sees the
    // pending edit.
    for idx in applied {
        if let Some(entry) = procedural_meshes.entries.get_mut(idx)
            && let Some((new_args, _)) = new_args_by_name.remove(&entry.name)
        {
            entry.args = new_args;
        }
    }

    result
}

// Return every compiled `Story` in the world's `entries` whose graph changed
// since the last pass. The expansion behind them includes the StoryImport pass,
// so the graphs match what a fresh `cn run -f` would compile; `cn run -f` only,
// where the interner is warm and re-interning the generated names yields the
// ids the running world already carries. `snapshots` is the caller-owned name
// -> compiled-args map used to skip unchanged stories (a save of one story's
// `.md` must not re-render the others); it starts empty, so the first pass
// after a `.md` event hands over every story once.
//
// Limits, by design: the pass re-reads the graph only. Stage furniture is
// fixed at init, so a story whose widest menu grew renders (and accepts
// clicks for) only the buttons the world was built with, and a new image or
// audio file needs a restart (the sprite atlas pool and clip cache are
// init-time; a swapped-in id that was never pooled falls back with a warn).
pub(super) fn reload_stories(
    entries: &[serde_json::Value],
    snapshots: &mut std::collections::HashMap<String, serde_json::Value>,
) -> Vec<Story> {
    let mut out = Vec::new();
    for entry in entries {
        if entry.get("type").and_then(|t| t.as_str()) != Some("Story") {
            continue;
        }
        let mut entry = entry.clone();
        let Some(name) = take_entry_id(&mut entry) else {
            continue;
        };
        let args = entry
            .get("args")
            .cloned()
            .unwrap_or(serde_json::Value::Null);
        if snapshots.get(&name) == Some(&args) {
            continue;
        }
        match concinnity_cook::authoring::from_authored::<Story>(&args) {
            Ok(story) => {
                snapshots.insert(name, args);
                out.push(story);
            }
            Err(e) => {
                tracing::error!(
                    "story hot-reload: failed to parse compiled story '{}': {} \
                     (kept the running story)",
                    name,
                    e,
                );
            }
        }
    }
    out
}
