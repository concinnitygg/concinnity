//! Filesystem watcher: subscribes to the parent directories of every captured
//! source path and raises the matching reload signal on a relevant change.

use concinnity_engine::ecs::asset_id::AssetId;
use concinnity_runtime::live_edit::hot_reload_sources::HotReloadSources;
use notify::{Event, EventKind, RecursiveMode, Watcher};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, PoisonError, RwLock};

use super::files::{FileIndex, normalize};
use super::signals::ReloadSignals;
use super::watch_dirs::WatchDirs;
use super::world_files::{WorldFiles, world_files};

// The story sources the running world reads, which a `.md` save must be one of
// to reload it. Updated as the world file's entries change.
type StoryFiles = Arc<RwLock<BTreeSet<PathBuf>>>;

// Spawn the watcher. Only modify/create/remove events of relevant extensions
// raise a signal.
pub(super) fn spawn_watcher(
    sources: &HotReloadSources,
    world_jsonl_path: Option<&Path>,
    signals: Arc<ReloadSignals>,
) -> Option<DirWatch> {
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
    let stories = StoryFiles::default();
    let read_stories = Arc::clone(&stories);
    let watcher = match notify::recommended_watcher(move |res: notify::Result<Event>| {
        let event = match res {
            Ok(e) => e,
            Err(e) => {
                tracing::debug!("asset hot-reload watcher error: {e}");
                return;
            }
        };
        let is_story = |path: &Path| {
            read_stories
                .read()
                .unwrap_or_else(PoisonError::into_inner)
                .contains(&normalize(path))
        };
        route_event(&event, &shader_files, &sdf_files, &is_story, &signals);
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
    let mut watch = DirWatch {
        watcher,
        dirs: BTreeSet::new(),
        stories,
    };
    watch.add(dirs);
    if let Some(path) = world_jsonl_path {
        watch.track(world_files(path, crate::project::content_root().as_deref()));
    }
    // None of the directories could be watched (likely a packaged binary run
    // from outside its checkout). The `reload-shaders` verb still works.
    (!watch.dirs.is_empty()).then_some(watch)
}

// A live watcher and the directories it is subscribed to. Events stop when it
// drops.
pub(super) struct DirWatch {
    watcher: notify::RecommendedWatcher,
    dirs: BTreeSet<PathBuf>,
    stories: StoryFiles,
}

impl DirWatch {
    // Watch what the world file reads, as its entries now name it.
    pub(super) fn track(&mut self, files: WorldFiles) {
        self.add(files.dirs);
        *self.stories.write().unwrap_or_else(PoisonError::into_inner) = files.stories;
    }

    // Subscribe to each of `dirs` not already watched. One that cannot be
    // watched is left out, so a later call tries it again.
    pub(super) fn add(&mut self, dirs: BTreeSet<PathBuf>) {
        for dir in dirs {
            if self.dirs.contains(&dir) {
                continue;
            }
            match self.watcher.watch(&dir, RecursiveMode::NonRecursive) {
                Ok(()) => {
                    tracing::info!(
                        "asset hot-reload: watching {} for asset source changes",
                        dir.display()
                    );
                    self.dirs.insert(dir);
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
    // `.jsonl`, or a `.md` story source the world expands: the running file,
    // one it includes or a story it imports.
    World,
    // `.glb` / `.png` / `.hdr` / `.cube` and the rest: decode the payloads
    // again, and the animation graph alongside them.
    Assets,
}

// The pass `event` kicks, or `None` when it is not a change worth reloading
// for. A `.md` file counts only when `is_story` says the world reads it, so a
// note saved beside the world reloads nothing. Pure, so the routing is decided
// the same way whether it comes from a live notify callback or a test.
pub(super) fn classify_event(
    event: &Event,
    is_story: impl Fn(&Path) -> bool,
) -> Option<ReloadKind> {
    if !is_asset_event(event) {
        return None;
    }
    let ext_is = |path: &Path, matches: fn(&str) -> bool| {
        path.extension()
            .and_then(|e| e.to_str())
            .is_some_and(matches)
    };
    let is_md = |e: &str| e.eq_ignore_ascii_case("md");
    let mut paths = event
        .paths
        .iter()
        .filter(|p| !ext_is(p, is_md) || is_story(p))
        .peekable();
    paths.peek()?;
    let has_ext = |matches: fn(&str) -> bool| paths.clone().any(|p| ext_is(p, matches));
    Some(if has_ext(is_shader_extension) {
        ReloadKind::Shaders
    } else if has_ext(|e| e.eq_ignore_ascii_case("jsonl") || e.eq_ignore_ascii_case("md")) {
        ReloadKind::World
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
    is_story: &impl Fn(&Path) -> bool,
    signals: &ReloadSignals,
) {
    let Some(kind) = classify_event(event, is_story) else {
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

// Filter notify events to those that should trigger a reload, by extension.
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
