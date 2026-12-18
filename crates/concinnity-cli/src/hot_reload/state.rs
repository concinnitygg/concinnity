//! `AssetHotReloadState` (the debug-owned reload catalog + in-flight decode
//! handles + live watcher) plus the off-thread decode result types, the ECS
//! side-effect bundle, and `run_frame`, the per-frame entry the debug drive
//! calls. Built from `HotReloadSources` (captured in the lib at init).

use concinnity_engine::bake::texture::TextureImage;
use concinnity_engine::components::SkeletonJoint;
use concinnity_engine::gfx::mesh_payload;
use concinnity_engine::gfx::render_types::SkinnedIndex;
use concinnity_engine::render::backend::RenderBackend;
use concinnity_engine::render::world_load::source_maps::{
    ColorLutSource, EnvironmentMapSource, MeshSourceMap, ProceduralMeshSourceMap,
    SkinnedMeshSourceMap, TextureSourceMap,
};
use concinnity_engine::simulation::animation::skeleton;
use concinnity_runtime::live_edit::hot_reload_sources::HotReloadSources;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use super::decode::{poll_pending_assets, poll_pending_envmap, reload_assets};
use super::sdf::SdfReload;
use super::shader::ShaderReload;
use super::signals::ReloadSignals;
use super::watch_dirs::WatchDirs;
use super::watcher::{DirWatch, spawn_watcher};
use super::world_files::world_files;

// A worker result still in flight: the receiving end of the channel a
// background reload thread sends its decoded payload on, `None` when idle.
type Inflight<T> = Mutex<Option<std::sync::mpsc::Receiver<T>>>;

fn running<T>(slot: &Inflight<T>) -> bool {
    slot.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .is_some()
}

// One decoded `Texture` ready for the render thread to push through the
// `update_texture_slot` backend call. Computed off-thread by the
// `cn-asset-reload` worker so the (sometimes seconds-long) decode never blocks
// the render loop.
#[derive(Debug)]
pub(crate) struct DecodedTexture {
    pub slot: usize,
    // RGBA8 with its mip chain, built on the decode worker.
    pub image: TextureImage,
    // Source path retained for error logging when the GPU upload fails.
    pub source: String,
}

// One decoded `ColorLut` ready for the render thread to push through
// `update_color_lut`.
#[derive(Debug)]
pub(crate) struct DecodedColorLut {
    pub size: u32,
    pub data: Vec<u8>,
    pub source: String,
}

// One decoded static `Mesh`, applied in place per draw slot or by a geometry
// rebuild when a size changed. `entry_idx` indexes its source map.
#[derive(Debug)]
pub(crate) struct DecodedMesh {
    pub entry_idx: usize,
    pub vertices: Vec<mesh_payload::Vertex>,
    pub indices: Vec<u16>,
    pub lod_alternates: Vec<(f32, Vec<u16>)>,
}

// One decoded `SkinnedMesh`, ready for the render thread to dispatch into
// `update_skinned_mesh_geometry`. `entry_idx` indexes into
// `state.skinned_meshes.entries` so the applier can look up the slot's
// init-time `vertex_base` / `vertex_count` / `index_count` / `joint_count`
// and reject shape changes that need a pipeline rebuild.
#[derive(Debug)]
pub(crate) struct DecodedSkinnedMesh {
    pub entry_idx: usize,
    pub vertices: Vec<mesh_payload::SkinnedVertex>,
    pub indices: Vec<u16>,
    pub skeleton: Vec<SkeletonJoint>,
}

// Output of one off-thread decode pass: every captured source the worker
// successfully re-read from disk plus a count of the ones that failed (logged
// individually as they happened). The render thread drains this in
// [`poll_pending_assets`] and dispatches each item through the matching
// backend call.
#[derive(Debug, Default)]
pub(crate) struct DecodedAssetBatch {
    pub textures: Vec<DecodedTexture>,
    pub color_lut: Option<DecodedColorLut>,
    pub meshes: Vec<DecodedMesh>,
    pub skinned_meshes: Vec<DecodedSkinnedMesh>,
    // Number of source entries that failed to decode (logged per-entry in
    // the worker; tallied here so the apply pass can include them in the
    // summary line).
    pub decode_failures: usize,
}

// Shared `cn run -f`-only state: the source map, the optional LUT entry, the
// reload signals `run_frame` takes at frame start, and the live watcher handle.
pub(crate) struct AssetHotReloadState {
    pub map: TextureSourceMap,
    // Singleton `ColorLut`, when the world declared one with a `source` path.
    // Reloaded alongside the texture map by [`reload_assets`].
    pub color_lut: Option<ColorLutSource>,
    // Singleton `EnvironmentMap`, when the world declared one with a
    // `source` path (procedural `generator` declarations are skipped).
    // Reloaded alongside the texture map by [`reload_assets`].
    pub environment_map: Option<EnvironmentMapSource>,
    // File-backed `Mesh` assets, one entry per Mesh asset (an entry may map
    // to many draw slots when several `Prop`s share the same Mesh).
    pub meshes: MeshSourceMap,
    // File-backed `SkinnedMesh` assets, one entry per skinned draw slot.
    // Each entry carries the slot's vertex region + joint count so the
    // reload helper can reject size-changing reloads and skeleton-shape
    // changes before pushing to the backend.
    pub skinned_meshes: SkinnedMeshSourceMap,
    // `ProceduralMesh` assets whose generator args can be re-applied from a
    // live the `.jsonl` file. No file watcher of their own: the trigger is the
    // .jsonl reload signal.
    pub procedural_meshes: ProceduralMeshSourceMap,
    // Every world `Shader`'s files, the compiles in flight, and the overrides
    // shared with the streaming pump. The asset watcher marks the Shaders a
    // save touches (separate from the texture / mesh / LUT batch path so a
    // shader save does not also kick a 43-texture re-decode).
    pub shaders: ShaderReload,
    // Every SdfVolume's field and the compiles in flight, marked by the same
    // watcher branch as the Shaders.
    pub sdf_fields: SdfReload,
    // Path to the .jsonl file the renderer was initialized from, when
    // known. Used both as a watch-dir source (its parent directory joins
    // the texture / model / HDRI / LUT dirs) and as the file the
    // the `.jsonl` file reload pass re-reads from disk. `None` when init came
    // from a stream / blob and no on-disk path exists to watch.
    pub world_jsonl_path: Option<PathBuf>,
    // The driver's reload signals, raised by the `notify` watcher and the
    // `reload-assets` verb and taken by [`run_frame`].
    pub signals: Arc<ReloadSignals>,
    // In-flight EnvironmentMap convolution, picked up by `poll_pending_envmap`.
    pub env_map_inflight: Inflight<Result<Vec<u8>, String>>,
    // In-flight asset decode batch, picked up by `poll_pending_assets`.
    pub asset_batch_inflight: Inflight<DecodedAssetBatch>,
    // Skeleton-shape changes for the next step to apply to `SkeletonPose`
    // components.
    pub pending_skeleton_updates: Vec<PendingSkeletonUpdate>,
    // The live watcher; a world or story save subscribes it to any new
    // directories. Events are delivered via the closure registered at
    // construction.
    watcher: Option<DirWatch>,
}

// One skeleton-shape update from a skinned reload, applied to the matching
// `SkeletonPose`.
#[derive(Debug)]
pub(crate) struct PendingSkeletonUpdate {
    // Backend slot the new skeleton belongs to. Used to find the matching
    // `SkeletonPose` (which carries the same `skinned_index`).
    pub skinned_index: SkinnedIndex,
    // Fresh skeleton built from the re-imported `.glb`'s joint defs.
    pub new_skeleton: skeleton::Skeleton,
}

impl std::fmt::Debug for AssetHotReloadState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let env_inflight = self.env_map_inflight.try_lock().is_ok_and(|g| g.is_some());
        let batch_inflight = self
            .asset_batch_inflight
            .try_lock()
            .is_ok_and(|g| g.is_some());
        f.debug_struct("AssetHotReloadState")
            .field("entries", &self.map.entries.len())
            .field("color_lut", &self.color_lut.is_some())
            .field("environment_map", &self.environment_map.is_some())
            .field("meshes", &self.meshes.entries.len())
            .field("skinned_meshes", &self.skinned_meshes.entries.len())
            .field("procedural_meshes", &self.procedural_meshes.entries.len())
            .field("shaders", &self.shaders.catalog.len())
            .field("sdf_fields", &self.sdf_fields.catalog.len())
            .field("world_jsonl_path", &self.world_jsonl_path)
            .field("signals", &self.signals)
            .field("env_map_inflight", &env_inflight)
            .field("asset_batch_inflight", &batch_inflight)
            .field("watcher", &self.watcher.is_some())
            .finish_non_exhaustive()
    }
}

impl AssetHotReloadState {
    // Whether a decode, convolution or compile is still running.
    pub(crate) fn busy(&self) -> bool {
        self.decoding() || self.shaders.busy() || self.sdf_fields.busy()
    }

    // Whether an asset decode or environment map convolution is still running.
    fn decoding(&self) -> bool {
        running(&self.asset_batch_inflight) || running(&self.env_map_inflight)
    }

    // Build the state from the captured sources and spawn a best-effort `notify`
    // watcher over their directories.
    pub(crate) fn from_sources(
        sources: HotReloadSources,
        world_jsonl_path: Option<PathBuf>,
        signals: Arc<ReloadSignals>,
    ) -> Self {
        let watcher = if sources.is_empty() && world_jsonl_path.is_none() {
            None
        } else {
            spawn_watcher(&sources, world_jsonl_path.as_deref(), Arc::clone(&signals))
        };
        Self {
            watcher,
            ..Self::unwatched(sources, world_jsonl_path, signals)
        }
    }

    // The same state with no file watcher: only explicit `signals` requests
    // trigger its reload passes.
    pub(super) fn unwatched(
        sources: HotReloadSources,
        world_jsonl_path: Option<PathBuf>,
        signals: Arc<ReloadSignals>,
    ) -> Self {
        let HotReloadSources {
            map,
            color_lut,
            environment_map,
            meshes,
            skinned_meshes,
            procedural_meshes,
            shaders,
            shader_overrides,
            sdf_fields,
        } = sources;
        Self {
            map,
            color_lut,
            environment_map,
            meshes,
            skinned_meshes,
            procedural_meshes,
            shaders: ShaderReload::new(shaders, shader_overrides),
            sdf_fields: SdfReload::new(sdf_fields),
            world_jsonl_path,
            signals,
            env_map_inflight: Mutex::new(None),
            asset_batch_inflight: Mutex::new(None),
            pending_skeleton_updates: Vec::new(),
            watcher: None,
        }
    }

    // Subscribe the watcher to any folder a save of the world file added an
    // include, a story source, a texture's image or a skinned mesh's file in.
    pub(crate) fn watch_world_dirs(&mut self) {
        if let (Some(watch), Some(path)) = (self.watcher.as_mut(), self.world_jsonl_path.as_deref())
        {
            let root = crate::project::content_root();
            watch.track(world_files(path, root.as_deref()));
            let root = root.unwrap_or_else(|| PathBuf::from("."));
            let mut dirs = self.map.watch_dirs(&root);
            dirs.extend(self.skinned_meshes.watch_dirs(&root));
            watch.add(dirs.into_iter().collect());
        }
    }

    // Take ownership of any skeleton-shape updates queued by the most
    // recent [`poll_pending_assets`] pass. Drained by
    // `GraphicsSystem::step` so the ECS-owned `SkeletonPose` components
    // can be rebuilt with the new joint hierarchy.
    pub(crate) fn drain_pending_skeleton_updates(&mut self) -> Vec<PendingSkeletonUpdate> {
        std::mem::take(&mut self.pending_skeleton_updates)
    }
}

// ECS effects of a reload pass, applied to the `World` once the system borrow is
// released.
pub(crate) struct FrameHotReloadEffects {
    pub skeleton_updates: Vec<PendingSkeletonUpdate>,
}

// Run every reload pass for one frame and return the ECS effects for the caller
// to apply.
pub(crate) fn run_frame(
    state: &mut AssetHotReloadState,
    backend: &mut dyn RenderBackend,
) -> FrameHotReloadEffects {
    let mut effects = FrameHotReloadEffects {
        skeleton_updates: Vec::new(),
    };

    // Asset-payload poll. Pick up any completed off-thread work first so a
    // fresh `reload_assets` below finds the in-flight slots empty. Cheap when
    // nothing is in flight (a Mutex lock + `None` check).
    poll_pending_envmap(state, backend);
    poll_pending_assets(state, backend);
    // Skeleton-shape changes queued by `poll_pending_assets` are applied to the
    // ECS-owned `SkeletonPose` components by the caller.
    effects.skeleton_updates = state.drain_pending_skeleton_updates();
    // Left raised while a decode runs, so it starts again once that one lands.
    // Taken before the pass (success or failure) so a bad source file does not
    // loop forever.
    if !state.decoding() && state.signals.take_assets() {
        // Spawns up to two worker threads (asset decode + envmap convolution);
        // results land on a later frame via the poll calls above.
        reload_assets(state);
    }

    // World Shader and SdfVolume field reload: start a compile for every
    // subject a save touched, then swap in whichever compiles have finished.
    // The compile and the pipeline build run on a worker and a failed build is
    // never swapped in, so neither a slow compile nor a typo stalls or breaks
    // the live frame.
    let pending_shaders = state.signals.take_shaders();
    let mut reload_reports = Vec::new();
    if !pending_shaders.is_empty() {
        reload_reports = state
            .shaders
            .request(&pending_shaders, backend.pipeline_builder().as_ref());
    }
    let pending_volumes = state.signals.take_sdf_volumes();
    if !pending_volumes.is_empty() {
        reload_reports.extend(
            state
                .sdf_fields
                .request(&pending_volumes, backend.pipeline_builder().as_ref()),
        );
    }
    reload_reports.extend(state.shaders.poll(backend));
    reload_reports.extend(state.sdf_fields.poll(backend));
    super::report::report(&reload_reports);

    effects
}
