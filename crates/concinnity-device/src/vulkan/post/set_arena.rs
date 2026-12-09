//! Descriptor sets for the shared fullscreen post passes, allocated per frame
//! rather than per pass.
//!
//! The pattern this replaces is a pool and a pre-wired set per frame in flight
//! owned by every effect, plus a `rewire_*` for each input that can change which
//! image it points at. That is where a Vulkan post pass grew its bulk and its
//! coupling: an effect had to be told about every other effect that might own its
//! scene input. A set allocated at encode time is written from what the pass
//! actually holds this frame, so there is nothing to rewire and no effect has to
//! know about another.
//!
//! One pool per frame in flight, reset when the frame comes round again. The
//! reset is safe without a fence of its own: `begin_frame` is called from the top
//! of the frame, after that slot's fence wait, so every set the pool handed out
//! last time round has retired.

use ash::vk;
use concinnity_engine::render::backend::error::RenderResult;

use crate::vulkan::descriptor_layout::PoolSizes;
use crate::vulkan::error::map_vk_result;
use crate::vulkan::owned::VkDevice;
use crate::vulkan::resources::source_set_bindings;
use crate::vulkan::set_pool::{PooledSet, SetPool};

// Sets one frame's post passes may allocate: one per draw. A frame with every
// pass on draws at most 27 (bloom's chain 11, SSGI 8, SSAO, the reflection
// composite and the glass layers 2 each, TAA and the SSR resolve 1 each), so
// this is about double that.
const SETS_PER_FRAME: u32 = 48;

// Sources one set may hold, each an image and a sampler. The widest post pass
// binds a handful, so eight covers every one of them.
const SOURCES_PER_SET: u32 = 8;

// A per-frame descriptor pool ring for the shared post passes.
pub(in crate::vulkan) struct PostSetArena {
    // One pool per frame in flight.
    pools: Vec<SetPool>,
}

impl PostSetArena {
    // A pool per frame in flight.
    pub(in crate::vulkan) fn new(device: &VkDevice, frames: usize) -> RenderResult<Self> {
        let sizes = PoolSizes::default()
            .sets(&source_set_bindings(SOURCES_PER_SET), SETS_PER_FRAME)
            .build();
        let mut pools = Vec::with_capacity(frames.max(1));
        for _ in 0..frames.max(1) {
            let pool = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .pool_sizes(&sizes)
                        .max_sets(SETS_PER_FRAME),
                )
                .map_err(|e| map_vk_result(e, "post descriptor pool"))?;
            pools.push(pool);
        }
        Ok(Self { pools })
    }

    // Reclaim frame slot `frame`'s sets. Called from the top of the frame, after
    // that slot's fence wait, which is what makes the reclaim legal.
    pub(in crate::vulkan) fn begin_frame(&mut self, frame: usize) {
        let slot = frame % self.pools.len();
        // SAFETY: the caller waited on this frame slot's fence, so every submission that bound a
        // set from its pool has completed.
        if let Err(e) = unsafe { self.pools[slot].reset() } {
            tracing::error!("post descriptor pool: {e}");
        }
    }

    // One set of `layout` from `frame`'s pool.
    pub(in crate::vulkan) fn alloc(
        &self,
        frame: usize,
        layout: vk::DescriptorSetLayout,
    ) -> RenderResult<PooledSet> {
        self.pools[frame % self.pools.len()].alloc_one(layout)
    }
}
