//! Per-frame drive of the asset / shader / .jsonl hot-reload passes, shared by
//! every dev session. `cn run -f` runs the driver as its own per-frame hook; a
//! `Session` runs it from inside `ApiHook::tick`,
//! which layers what only the API needs (runtime spawns, camera motion) around
//! it. Each session constructs exactly one driver, so a reload is never applied
//! twice.

use concinnity_engine::components::{SkeletonPose, StoryReload};
use concinnity_engine::ecs::World;
use concinnity_engine::gfx::render_types::SkinnedIndex;
use concinnity_engine::simulation::animation::{AnimationSystem, skeleton};
use concinnity_runtime::live_edit;
use std::path::PathBuf;
use std::sync::Arc;

use super::signals::ReloadSignals;
use super::state::{AssetHotReloadState, FrameHotReloadEffects, run_frame};
use crate::frame_hook::FrameHook;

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
}

impl HotReloadDriver {
    pub(crate) fn new() -> Self {
        Self {
            state: None,
            signals: Arc::default(),
            world_path: None,
        }
    }

    // Watch the .jsonl file at `path`.
    pub(crate) fn with_world_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.world_path = Some(path.into());
        self
    }

    // The driver's reload signals, for the `reload-assets` verb. `None` until a
    // tick arms the state; the same signals across re-arms.
    pub(crate) fn signals(&self) -> Option<Arc<ReloadSignals>> {
        self.state.as_ref().map(|_| Arc::clone(&self.signals))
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
        let seen = self.signals.seen();
        if let Some(anim) = world.system_mut::<AnimationSystem>() {
            super::animation::reload_clips_if_pending(anim, &self.signals);
        }
        let Some(state) = self.state.as_mut() else {
            self.signals.settle(seen);
            return;
        };
        let handoff = crate::api::handoff::render_handoff(world);
        let (Some(backend), Some(fog)) = (handoff.backend, handoff.fog) else {
            return;
        };
        let effects = run_frame(state, backend, fog);
        let landed = !state.busy();
        apply_effects(world, effects);
        if landed {
            self.signals.settle(seen);
        }
    }
}

impl FrameHook for HotReloadDriver {
    fn tick(&mut self, world: &mut World) {
        self.drive(world);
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

    // Hand freshly re-compiled story graphs to the story system, which swaps
    // them in while keeping the play position. The drive runs before the
    // world step, so the swap lands the same frame.
    for story in effects.story_updates {
        world
            .events_mut::<StoryReload>()
            .send(StoryReload { story });
    }
}
