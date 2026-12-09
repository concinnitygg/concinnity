//! Descriptor pools and the sets allocated from them. A set is freed with its
//! pool, so each [`PooledSet`] holds a share of the pool it came from: the pool
//! retires only once its [`SetPool`] and its last set are gone, and a recorded
//! bind that borrows a set proves the set is live.

use ash::vk;
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use std::sync::{Arc, Mutex, PoisonError};

use super::error::map_vk_result;
use super::owned::{OwnedDescriptorPool, VkDevice};

struct PoolInner {
    device: VkDevice,
    pool: OwnedDescriptorPool,
    // Vulkan requires external synchronization over a pool's allocations.
    allocating: Mutex<()>,
}

// Allocates descriptor sets. Not `Clone`, so `reset` is the only other thing
// that can touch the pool, and it takes `&mut self`.
pub(in crate::vulkan) struct SetPool {
    inner: Arc<PoolInner>,
}

// One descriptor set, alive for as long as this value is.
pub(in crate::vulkan) struct PooledSet {
    handle: vk::DescriptorSet,
    _pool: Arc<PoolInner>,
}

// Pass encoders allocate and bind on worker threads, and `VkContext`'s
// `unsafe impl Send` would hide a thread-unsafe field.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<SetPool>();
    assert_send_sync::<PooledSet>();
};

impl SetPool {
    // Take ownership of a pool created from `device`.
    pub(in crate::vulkan) fn new(device: &VkDevice, handle: vk::DescriptorPool) -> Self {
        Self {
            inner: Arc::new(PoolInner {
                device: device.clone(),
                pool: OwnedDescriptorPool::new(device, handle),
                allocating: Mutex::new(()),
            }),
        }
    }

    // `count` sets of `layout`.
    pub(in crate::vulkan) fn alloc(
        &self,
        layout: vk::DescriptorSetLayout,
        count: usize,
    ) -> RenderResult<Vec<PooledSet>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let handles = self.alloc_handles(&vec![layout; count])?;
        Ok(handles.into_iter().map(|h| self.share(h)).collect())
    }

    // `N` sets of `layout`.
    pub(in crate::vulkan) fn alloc_array<const N: usize>(
        &self,
        layout: vk::DescriptorSetLayout,
    ) -> RenderResult<[PooledSet; N]> {
        self.alloc(layout, N)?.try_into().map_err(|sets: Vec<_>| {
            RenderError::Other(format!(
                "the descriptor pool returned {} sets of {N}",
                sets.len()
            ))
        })
    }

    // One set of `layout`.
    pub(in crate::vulkan) fn alloc_one(
        &self,
        layout: vk::DescriptorSetLayout,
    ) -> RenderResult<PooledSet> {
        self.alloc_handles(&[layout])?
            .first()
            .map(|&h| self.share(h))
            .ok_or_else(|| RenderError::Other("the descriptor pool returned no set".to_string()))
    }

    // Free every set allocated so far, for reuse. Refused while any is still held.
    //
    // # Safety
    // No submission that binds a set from this pool may be in flight.
    pub(in crate::vulkan) unsafe fn reset(&mut self) -> RenderResult<()> {
        let inner = Arc::get_mut(&mut self.inner).ok_or_else(|| {
            RenderError::Other("descriptor pool reset while its sets are held".to_string())
        })?;
        // SAFETY: the pool belongs to this device, `get_mut` proves no set from it is held and no
        // other thread can reach it, and the caller guarantees none is in flight.
        unsafe {
            inner
                .device
                .reset_descriptor_pool(inner.pool.handle(), vk::DescriptorPoolResetFlags::empty())
        }
        .map_err(|e| map_vk_result(e, "reset descriptor pool"))
    }

    fn alloc_handles(
        &self,
        layouts: &[vk::DescriptorSetLayout],
    ) -> RenderResult<Vec<vk::DescriptorSet>> {
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.inner.pool.handle())
            .set_layouts(layouts);
        let _allocating = self
            .inner
            .allocating
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        // SAFETY: the info and the slice it borrows are live for the call, each handle it names
        // belongs to this device, and the lock is the pool's external synchronization.
        unsafe { self.inner.device.allocate_descriptor_sets(&info) }
            .map_err(|e| map_vk_result(e, "allocate descriptor sets"))
    }

    fn share(&self, handle: vk::DescriptorSet) -> PooledSet {
        PooledSet {
            handle,
            _pool: Arc::clone(&self.inner),
        }
    }
}

impl PooledSet {
    // The raw handle, for the calls that still take one. Borrowing `self` ties
    // its use to the set being alive.
    pub(in crate::vulkan) fn handle(&self) -> vk::DescriptorSet {
        self.handle
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan::owned::OwnedSetLayout;
    use crate::vulkan::test_gpu::{TestDevice, test_device};

    // A one-binding layout, and a pool with room for `max_sets` sets of it.
    fn pool(gpu: &TestDevice, max_sets: u32) -> (OwnedSetLayout, SetPool) {
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let layout = gpu
            .device
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
            )
            .expect("set layout");
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(max_sets)];
        let pool = gpu
            .device
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .pool_sizes(&sizes)
                    .max_sets(max_sets),
            )
            .expect("descriptor pool");
        (layout, pool)
    }

    #[test]
    fn a_pool_retires_only_after_its_last_set_on_gpu() {
        let Some(gpu) = test_device(2) else {
            return;
        };
        let (layout, pool) = pool(&gpu, 2);
        let [first, second] = pool.alloc_array(layout.handle()).expect("sets");
        drop(pool);
        assert_eq!(gpu.device.retired_len(), 0);
        drop(first);
        assert_eq!(gpu.device.retired_len(), 0);
        drop(second);
        assert_eq!(gpu.device.retired_len(), 1);
    }

    #[test]
    fn reset_is_refused_while_a_set_is_held_on_gpu() {
        let Some(gpu) = test_device(2) else {
            return;
        };
        let (layout, mut pool) = pool(&gpu, 1);
        let set = pool.alloc_one(layout.handle()).expect("set");
        // SAFETY: nothing is ever submitted to this device.
        assert!(unsafe { pool.reset() }.is_err());
        drop(set);
        // SAFETY: nothing is ever submitted to this device.
        unsafe { pool.reset() }.expect("reset");
        pool.alloc_one(layout.handle())
            .expect("the set is reusable");
    }

    #[test]
    fn alloc_hands_out_distinct_sets_and_none_for_zero_on_gpu() {
        let Some(gpu) = test_device(2) else {
            return;
        };
        let (layout, pool) = pool(&gpu, 3);
        assert!(pool.alloc(layout.handle(), 0).expect("no sets").is_empty());
        let sets = pool.alloc(layout.handle(), 3).expect("sets");
        assert_eq!(sets.len(), 3);
        for (i, a) in sets.iter().enumerate() {
            assert!(sets[i + 1..].iter().all(|b| a.handle() != b.handle()));
        }
    }
}
