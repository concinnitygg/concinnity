//! Per-frame drive of the asset / shader / .jsonl hot-reload passes, shared by
//! every dev session. `cn run -f` runs the driver as its own per-frame hook; a
//! `Session` runs it from inside `ApiHook::tick`,
//! which layers what only the API needs (runtime spawns, camera motion) around
//! it. Each session constructs exactly one driver, so a reload is never applied
//! twice.

use concinnity_engine::components::SkeletonPose;
use concinnity_engine::ecs::World;
use concinnity_engine::gfx::render_types::SkinnedIndex;
use concinnity_engine::simulation::animation::{AnimationSystem, skeleton};
use concinnity_runtime::live_edit;
use std::path::PathBuf;
use std::sync::Arc;

use super::appliers::Sources;
use super::signals::ReloadSignals;
use super::state::{AssetHotReloadState, FrameHotReloadEffects, run_frame};
use super::world_reload::WorldReload;
use crate::frame_hook::FrameHook;
use crate::run::Replacement;

pub(crate) struct HotReloadDriver {
    // Reload catalog + filesystem watcher + in-flight decode handles. Armed
    // from the sources graphics init parked, on the first tick that
    // finds them, and re-armed whenever a fresh capture appears, so the catalog
    // never goes stale against the current backend slots.
    pub(super) state: Option<AssetHotReloadState>,
    // The reload requests every armed state's watcher and the `reload-assets`
    // tool call raise. One per driver, kept across re-arms.
    signals: Arc<ReloadSignals>,
    // The session's .jsonl path, watched from every arm. `None` watches no
    // file.
    world_path: Option<PathBuf>,
    // How a save of that file reaches the running world.
    world_file: Option<WorldReload>,
    // A world a save compiled to restart with, until the run loop takes it.
    replacement: Option<Replacement>,
}

impl HotReloadDriver {
    pub(crate) fn new() -> Self {
        Self {
            state: None,
            signals: Arc::default(),
            world_path: None,
            world_file: None,
            replacement: None,
        }
    }

    // Watch the .jsonl file at `path`, and bring each save of it to the
    // running world.
    pub(crate) fn with_world_path(mut self, path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        self.world_file = Some(WorldReload::new(path.clone()));
        self.world_path = Some(path);
        self
    }

    // The driver's reload signals, for the `reload-assets` verb. `None` until a
    // tick arms the state; the same signals across re-arms.
    pub(crate) fn signals(&self) -> Option<Arc<ReloadSignals>> {
        self.state.as_ref().map(|_| Arc::clone(&self.signals))
    }

    // Whether a save renamed the running world's entries since the last call.
    pub(crate) fn take_renamed(&mut self) -> bool {
        self.world_file
            .as_mut()
            .is_some_and(WorldReload::take_renamed)
    }

    // Rebuild the reload state from a freshly captured source catalog.
    // Dropping the previous state stops its watcher and abandons any
    // in-flight decode aimed at the replaced world's slots.
    pub(crate) fn arm(&mut self, sources: live_edit::hot_reload_sources::HotReloadSources) {
        let state = AssetHotReloadState::from_sources(
            sources,
            self.world_path.clone(),
            Arc::clone(&self.signals),
        );
        self.state = Some(state);
    }

    // Run the reload passes once for this frame and apply their ECS
    // side-effects. A world with no parked backend (or no captured sources)
    // is a cheap no-op.
    pub(crate) fn drive(&mut self, world: &mut World) {
        // Arm (or re-arm after a world rebuild) from the init-parked sources.
        if let Some(sources) =
            world.remove_resource::<live_edit::hot_reload_sources::HotReloadSources>()
        {
            self.arm(sources);
        }
        if let Some(world_file) = self.world_file.as_mut() {
            world_file.adopt(world);
        }
        let seen = self.signals.seen();
        if let Some(anim) = world.system_mut::<AnimationSystem>() {
            super::animation::reload_clips_if_pending(anim, &self.signals);
        }
        let Some(state) = self.state.as_mut() else {
            self.signals.settle(seen);
            return;
        };
        let Some(backend) = crate::api::handoff::render_handoff(world).backend else {
            return;
        };
        let effects = run_frame(state, backend);
        apply_effects(world, effects);
        if state.signals.take_world()
            && let Some(world_file) = self.world_file.as_mut()
        {
            let sources = Sources {
                files: &mut state.meshes,
                skinned: &mut state.skinned_meshes,
                procedural: &mut state.procedural_meshes,
                textures: &mut state.map,
            };
            self.replacement = world_file.reload(world, Some(sources));
            // After the reload, so a source file it added has its folder watched.
            state.watch_world_dirs();
        }
        if !state.busy() {
            self.signals.settle(seen);
        }
    }
}

impl FrameHook for HotReloadDriver {
    fn tick(&mut self, world: &mut World) {
        self.drive(world);
    }

    fn take_replacement(&mut self) -> Option<Replacement> {
        self.replacement.take()
    }
}

// Apply the ECS side-effects one reload pass produced, once the system borrow
// is released.
pub(crate) fn apply_effects(world: &mut World, effects: FrameHotReloadEffects) {
    // Splice any skeleton-shape changes into the ECS-owned `SkeletonPose`
    // components so `AnimationSystem` produces right-sized output going
    // forward.
    if !effects.skeleton_updates.is_empty() {
        let index_to_new: std::collections::HashMap<SkinnedIndex, skeleton::Skeleton> = effects
            .skeleton_updates
            .into_iter()
            .map(|u| (u.skinned_index, u.new_skeleton))
            .collect();
        let mut applied = 0usize;
        for pose in world.query_mut::<SkeletonPose>() {
            if let Some(new_skel) = index_to_new.get(&pose.skinned_index) {
                pose.skeleton = new_skel.clone();
                pose.joint_matrices = pose.skeleton.bind_skinning_matrices();
                pose.updated = true;
                applied += 1;
            }
        }
        tracing::info!(
            "asset hot-reload: applied skeleton-shape change to {} SkeletonPose component(s)",
            applied
        );
    }
}
