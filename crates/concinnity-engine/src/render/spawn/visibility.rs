//! Runtime show/hide: switch a subtree's draw and skinned slots off and on
//! without despawning anything. Driven by the `VisibilityRequest` events
//! `SpawnSystem` drains each step. The Hidden tag records the state, and the
//! scene-switch visibility snapshot skips tagged entities, so a scene jump
//! never relights a hidden entity.

use crate::components::{Hidden, RenderHandle, SkeletonPose};
use crate::ecs::{Entity, PipelineContext};
use crate::gfx::render_types::DrawIndex;
use crate::render::frame::ops::RenderOps;

pub(super) fn set_subtree_visibility(
    ctx: &mut PipelineContext<'_>,
    ops: &mut RenderOps,
    root: Entity,
    visible: bool,
) {
    for entity in super::despawn::collect_subtree(ctx, root) {
        if visible {
            ctx.remove::<Hidden>(entity);
        } else if ctx.get::<Hidden>(entity).is_none() {
            ctx.insert(entity, Hidden);
        }
        // Clone the slot list out so the immutable borrow ends before the
        // next entity's tag toggle.
        let slots: concinnity_core::memory::InlineVec<DrawIndex> = ctx
            .get::<RenderHandle>(entity)
            .map_or_default(|h| h.draws.clone());
        for slot in slots {
            ops.record(move |backend| backend.update_visibility(slot, visible));
        }
        if let Some(slot) = ctx.get::<SkeletonPose>(entity).map(|p| p.skinned_index) {
            ops.record(move |backend| backend.update_skinned_visibility(slot, visible));
        }
    }
}
