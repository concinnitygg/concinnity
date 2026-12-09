//! Filesystem watcher: subscribes to the parent directories of every captured
//! source path and raises the matching reload signal on a relevant change.

use concinnity_cook::authoring::world::parse_entry;
use concinnity_cook::build_only::include::resolve_includes;
use concinnity_engine::ecs::asset_id::AssetId;
use concinnity_runtime::live_edit::hot_reload_sources::HotReloadSources;
use notify::{Event, EventKind, RecursiveMode, Watcher};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::files::FileIndex;
use super::signals::ReloadSignals;
use super::watch_dirs::WatchDirs;

// Spawn the watcher. Only modify/create/remove events of relevant extensions
// raise a signal.
pub(super) fn spawn_watcher(
    sources: &HotReloadSources,
    world_jsonl_path: Option<&Path>,
    signals: Arc<ReloadSignals>,
) -> Option<notify::RecommendedWatcher> {
    // Procedural meshes are generated, not sourced from a file, so they have no
    // directory to watch.
    let HotReloadSources {
        map,
        color_lut,
        environment_map,
        meshes,
        skinned_meshes,
        procedural_meshes: _,
        shaders,
        shader_overrides: _,
        sdf_fields,
    } = sources;
    let shader_files = super::shader::file_index(shaders);
    let sdf_files = super::sdf::file_index(sdf_fields);
    let mut watcher = match notify::recommended_watcher(move |res: notify::Result<Event>| {
        let event = match res {
            Ok(e) => e,
            Err(e) => {
                tracing::debug!("asset hot-reload watcher error: {e}");
                return;
            }
        };
        route_event(&event, &shader_files, &sdf_files, &signals);
    }) {
        Ok(w) => w,
        Err(e) => {
            tracing::warn!("asset hot-reload: failed to create notify watcher: {e}");
            return None;
        }
    };

    // Build the unique-dir set across textures + the optional LUT + the
    // optional EnvironmentMap so the watcher subscribes to each path at most
    // once.
    let root = crate::project::content_root().unwrap_or_else(|| PathBuf::from("."));
    let mut dirs: BTreeSet<PathBuf> = map.watch_dirs(&root).into_iter().collect();
    if let Some(lut) = color_lut
        && let Some(parent) = Path::new(&lut.resolved_path).parent()
        && !parent.as_os_str().is_empty()
    {
        dirs.insert(parent.to_path_buf());
    }
    if let Some(env_map) = environment_map
        && let Some(parent) = Path::new(&env_map.resolved_path).parent()
        && !parent.as_os_str().is_empty()
    {
        dirs.insert(parent.to_path_buf());
    }
    for dir in meshes.watch_dirs(&root) {
        dirs.insert(dir);
    }
    for dir in skinned_meshes.watch_dirs(&root) {
        dirs.insert(dir);
    }
    for dir in shaders.watch_dirs(&root) {
        dirs.insert(dir);
    }
    for dir in sdf_fields.watch_dirs(&root) {
        dirs.insert(dir);
    }
    if let Some(path) = world_jsonl_path {
        if let Some(parent) = path.parent() {
            // An empty parent means the path was already a bare filename in
            // CWD; subscribe to "." in that case so the same `notify` events
            // fire as for any directoried path.
            let dir = if parent.as_os_str().is_empty() {
                PathBuf::from(".")
            } else {
                parent.to_path_buf()
            };
            dirs.insert(dir);
        }
        // The world's StoryImport sources: a `.md` save in one of these
        // directories re-expands the stories in place.
        dirs.extend(story_source_dirs(path));
    }
    let mut any_watched = false;
    for dir in dirs {
        match watcher.watch(&dir, RecursiveMode::NonRecursive) {
            Ok(()) => {
                tracing::info!(
                    "asset hot-reload: watching {} for asset source changes",
                    dir.display()
                );
                any_watched = true;
            }
            Err(e) => {
                tracing::warn!(
                    "asset hot-reload: failed to watch {} ({}); assets sourced from \
                     that directory will need a manual `reload-assets` to refresh",
                    dir.display(),
                    e
                );
            }
        }
    }
    if any_watched {
        Some(watcher)
    } else {
        // None of the directories could be watched (likely a packaged binary
        // run from outside its checkout). The `reload-shaders` verb still works.
        None
    }
}

// The reload pass a filesystem change kicks. Each save is routed to the
// narrowest pass that can serve it: the backend asset payloads (textures, IBL,
// meshes, skinned, animations) do not live in the .jsonl file, which carries
// only Prop transforms and the asset-graph topology, and a shader save needs a
// recompile plus a pipeline rebuild but no texture or mesh decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ReloadKind {
    // `.hlsl`: recompile the Shaders and SdfVolumes reading the file.
    Shaders,
    // `.jsonl`: the running file or one it includes.
    World,
    // `.md`: re-expand the world's StoryImports and hand the fresh graphs to
    // the running story system.
    Stories,
    // `.glb` / `.png` / `.hdr` / `.cube` and the rest: decode the payloads
    // again, and the animation graph alongside them.
    Assets,
}

// The pass `event` kicks, or `None` when it is not a change worth reloading
// for. Pure, so the routing is decided the same way whether it comes from a
// live notify callback or a test.
pub(super) fn classify_event(event: &Event) -> Option<ReloadKind> {
    if !is_asset_event(event) {
        return None;
    }
    let has_ext = |matches: fn(&str) -> bool| {
        event
            .paths
            .iter()
            .any(|p| p.extension().and_then(|e| e.to_str()).is_some_and(matches))
    };
    Some(if has_ext(is_shader_extension) {
        ReloadKind::Shaders
    } else if has_ext(|e| e.eq_ignore_ascii_case("jsonl")) {
        ReloadKind::World
    } else if has_ext(|e| e.eq_ignore_ascii_case("md")) {
        ReloadKind::Stories
    } else {
        ReloadKind::Assets
    })
}

// Raise the reload signals `event` calls for. No event is skipped for arriving
// soon after another: it may be the last write of a save, and signals raised
// before a frame takes them merge.
pub(super) fn route_event(
    event: &Event,
    shader_files: &FileIndex<AssetId>,
    sdf_files: &FileIndex<String>,
    signals: &ReloadSignals,
) {
    let Some(kind) = classify_event(event) else {
        return;
    };
    match kind {
        // Marks just the Shaders and SdfVolumes reading the file.
        ReloadKind::Shaders => {
            let shaders = shader_files.to_recompile(&event.paths);
            let volumes = sdf_files.to_recompile(&event.paths);
            if shaders.is_empty() && volumes.is_empty() {
                return;
            }
            signals.mark_shaders(shaders);
            signals.mark_sdf_volumes(volumes);
        }
        ReloadKind::World => signals.request_world(),
        ReloadKind::Stories => signals.request_stories(),
        ReloadKind::Assets => {
            signals.request_assets();
            signals.request_animations();
        }
    }
    tracing::debug!(
        "asset hot-reload: detected change to {:?}, scheduling {kind:?} reload",
        event.paths
    );
}

// The parent directories of every StoryImport source declared in the world
// file or a file it includes, so the watcher hears `.md` saves. A malformed
// line is skipped like the build would reject it later.
pub(super) fn story_source_dirs(world_jsonl_path: &Path) -> BTreeSet<PathBuf> {
    let mut dirs = BTreeSet::new();
    let Ok(content) = std::fs::read_to_string(world_jsonl_path) else {
        return dirs;
    };
    let lines: Vec<serde_json::Value> = content
        .lines()
        .filter_map(|line| parse_entry(line.trim()).ok())
        .collect();
    let world_file = Some(world_jsonl_path);
    let root = crate::project::content_root();
    let entries = resolve_includes(lines.clone(), world_file, root.as_deref()).unwrap_or(lines);
    for entry in entries {
        if entry.get("type").and_then(|t| t.as_str()) != Some("StoryImport") {
            continue;
        }
        let Some(source) = entry
            .get("args")
            .and_then(|a| a.get("source"))
            .and_then(|s| s.as_str())
        else {
            continue;
        };
        let path = concinnity_host::store::source::resolve(source, root.as_deref());
        let parent = path.parent().unwrap_or_else(|| Path::new(""));
        dirs.insert(if parent.as_os_str().is_empty() {
            PathBuf::from(".")
        } else {
            parent.to_path_buf()
        });
    }
    dirs
}

// Filter notify events down to those that should kick a reload. We don't
// peek at the exact path against the map here because notify often reports
// paths via temp files / rename sidecars; a coarse extension match is good
// enough. `.cube` covers ColorLut sources, `.hdr` covers EnvironmentMap sources,
// `.jsonl` covers the world file, `.md` covers StoryImport sources, `.bin`
// covers a text `.gltf`'s external buffers, alongside the texture / mesh
// extensions.
pub(super) fn is_asset_event(event: &Event) -> bool {
    if !matches!(
        event.kind,
        EventKind::Modify(_) | EventKind::Create(_) | EventKind::Remove(_)
    ) {
        return false;
    }
    event.paths.iter().any(|p| {
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
        matches!(
            ext.to_ascii_lowercase().as_str(),
            "png" | "jpg" | "jpeg" | "glb" | "gltf" | "bin" | "cube" | "hdr" | "jsonl" | "md"
        ) || is_shader_extension(ext)
    })
}

// The engine's own sources are handled by a separate watcher in each backend's
// `hot_reload`; the asset watcher here only subscribes to the parent
// directories of *captured* Shader files, so the two never observe the same
// file.
pub(super) use concinnity_cook::check::is_shader_extension;
