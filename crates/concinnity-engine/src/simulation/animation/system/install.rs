//! Taking a world's clips and graphs into their target buckets: every one at
//! init, and later the ones a live edit adds.

use alloc::collections::BTreeMap;

use super::{AnimationReloadEntry, AnimationSystem, TargetMode, TargetState, graph};
use crate::components::Animation;
use crate::ecs::{PipelineContext, SkinnedMeshHandle, World};
use crate::simulation::animation::flat_blend::{ClipEntry, FlatState};
use crate::simulation::animation::skinned_mesh_map::{SkinnedMeshNameIndex, SkinnedMeshSkinIndex};

/// Play the `Animation` and `AnimationGraph` components pushed into the running
/// `world` since its animation system last took them, and let the animation
/// verbs name a skinned mesh added since. False when the world runs no
/// animation system.
pub fn install_added(world: &mut World) -> bool {
    let Some(running) = world.system_mut::<AnimationSystem>() else {
        return false;
    };
    let mut system = core::mem::take(running);
    system.install(&mut world.context());
    if let Some(slot) = world.system_mut::<AnimationSystem>() {
        *slot = system;
    }
    true
}

impl AnimationSystem {
    // Drain the world's clips and graphs into their targets' buckets. How a
    // bucket's clips combine is the graph's if one targets it, a weighted
    // blend otherwise.
    pub(super) fn install(&mut self, ctx: &mut PipelineContext<'_>) {
        // Published by the renderer, which loaded the skinned meshes before
        // this system inits. The correlation web itself is keyed by the
        // authored `target` handles directly.
        self.name_index = ctx.resource::<SkinnedMeshNameIndex>().cloned();
        let fading = self.install_clips(ctx);
        // Graphs take ownership of their target's bucket; each publishes an
        // `AnimationParams` component seeded with its declared defaults.
        let graphs = graph::install_graphs(&mut self.targets, ctx, &self.clip_slots);
        // Graph buckets own their weights.
        for (target, first) in fading {
            if let Some(TargetState {
                clips,
                mode: TargetMode::Flat(flat),
            }) = self.targets.get_mut(&target)
            {
                flat.fade_in(clips, first, self.clip_secs);
            }
        }
        tracing::info!(
            "AnimationSystem: {} clip(s) across {} target mesh(es); {} graph(s) installed; {} \
             file-backed clip(s) captured for hot-reload",
            self.targets.values().map(|t| t.clips.len()).sum::<usize>(),
            self.targets.len(),
            graphs,
            self.reload_entries.len()
        );
    }

    // Append each clip to its target's bucket. Returns the buckets that took
    // one, each with the position of its first new clip.
    fn install_clips(
        &mut self,
        ctx: &mut PipelineContext<'_>,
    ) -> BTreeMap<SkinnedMeshHandle, usize> {
        let skin_index = ctx
            .resource::<SkinnedMeshSkinIndex>()
            .cloned()
            .unwrap_or_default();
        let mut taken = BTreeMap::new();
        for (id, anim) in ctx.drain_with_ids::<Animation>() {
            let Some(target) = anim.target else {
                tracing::warn!("AnimationSystem: Animation has no target SkinnedMesh, ignored");
                continue;
            };
            let fade_in_secs = anim.fade_in_secs.max(0.0);
            let state = self.targets.entry(target).or_insert_with(|| TargetState {
                clips: alloc::vec::Vec::new(),
                mode: TargetMode::Flat(FlatState::default()),
            });
            let clip_index = state.clips.len();
            taken.entry(target).or_insert(clip_index);
            state.clips.push(ClipEntry {
                clip: anim.to_clip(),
                declared_weight: anim.weight,
                fade_in_secs,
            });
            if let Some(id) = id {
                self.clip_slots.insert(id, (target, clip_index));
            }
            if let TargetMode::Flat(flat) = &mut state.mode {
                // A clip plays at its declared weight unless it fades in.
                flat.push_clip(if fade_in_secs > 0.0 { 0.0 } else { anim.weight });
            }
            if self.capture_sources && !anim.source.is_empty() {
                self.reload_entries.push(AnimationReloadEntry {
                    target,
                    clip_index,
                    skin_index: skin_index.get(target),
                    animation_index: anim.animation_index,
                    sample_rate: anim.sample_rate,
                    weight: anim.weight,
                    looping: anim.looping,
                    source: anim.source,
                    animation_name: anim.animation_name,
                });
            }
        }
        taken
    }
}

#[cfg(test)]
mod tests;
