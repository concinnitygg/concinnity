//! Spot shadow pass: one depth-only render per shadow-casting spot light into
//! its layer of the spot shadow array. Structurally the cascade pass with a
//! different projection source -- each slice is a `ShadowView` drawn by the
//! same depth-only scope and GPU-driven pipeline, with a per-slice
//! descriptor set whose `ShadowUniforms` holds that spot's light-space matrix in
//! slot 0 rather than the CSM cascade set.
//!
//! The matrices change only with the lights, so usually just the depth
//! contents refresh. `spot_shadow.render_mask` (from `SpotShadowScheduler`)
//! picks which slices redraw; a skipped slice keeps the depth it last rendered,
//! which stays correct until a caster moves.

use ash::vk;
use concinnity_core::math::SaturatingFrom;
use concinnity_engine::gfx::render_types::{ShadowUniforms, SpotShadowData};
use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::{shadow::csm, shadow::spot};

use super::shadow::ShadowView;
use super::upload_static_records;
use crate::vulkan::allocator::{DeviceAllocator, PooledBuffer};
use crate::vulkan::context::{SpotShadowState, VkContext};
use crate::vulkan::descriptor_layout::{PoolSizes, shadow_global_set};
use crate::vulkan::owned::VkDevice;
use crate::vulkan::record::Recorder;
use crate::vulkan::set_writes::SetWrites;
use crate::vulkan::texture::GpuImage;

// Everything `build_spot_shadow` needs from init. Grouped so the builder takes
// one parameter instead of a nine-argument list.
pub(in crate::vulkan) struct SpotShadowBuild<'a> {
    pub alloc: &'a DeviceAllocator,
    pub instance: &'a ash::Instance,
    pub device: &'a VkDevice,
    pub physical_device: vk::PhysicalDevice,
    // The depth array, already created with one layer per slice (or the 1x1
    // fallback when there are none).
    pub map: GpuImage,
    // The one-UBO layout the shadow vertex shader binds at set 0.
    pub set_layout: vk::DescriptorSetLayout,
    pub slice_size: u32,
    pub spot_shadows: &'a [SpotShadowData],
    // The slices there is room for, at least one per shadowed spot.
    pub slices: usize,
}

// Build the spot shadow resources: per-slice views, the `SpotShadowData`
// storage buffer the forward pass indexes, and one `ShadowUniforms` slot per
// slice with a descriptor set pointing at it. Only the depth contents change
// per frame.
pub(in crate::vulkan) fn build_spot_shadow(
    b: SpotShadowBuild<'_>,
) -> RenderResult<SpotShadowState> {
    let SpotShadowBuild {
        alloc,
        instance,
        device,
        physical_device,
        map,
        set_layout,
        slice_size,
        spot_shadows,
        slices: capacity,
    } = b;
    debug_assert!(spot_shadows.len() <= capacity, "a slice per shadowed spot");

    let slices = if capacity == 0 {
        Vec::new()
    } else {
        map.aux_views.clone()
    };

    // The per-slice projections the forward pass reads, never empty: without a
    // shadowed spot the shader never indexes it (every `shadow_index` is -1) but
    // the descriptor must still be valid.
    let slots = capacity.max(1);
    let data_buffer = alloc.create_buffer(
        (slots * size_of::<SpotShadowData>()) as u64,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    // One `ShadowUniforms` per slice, its matrix in `light_vps[0]`, padded to the
    // minimum UBO offset alignment.
    // SAFETY: a property query on a live handle; it only reads.
    let align = unsafe { instance.get_physical_device_properties(physical_device) }
        .limits
        .min_uniform_buffer_offset_alignment
        .max(1);
    let stride = (size_of::<ShadowUniforms>() as u64).div_ceil(align) * align;
    let ubo = alloc.create_buffer(
        stride * slots as u64,
        vk::BufferUsageFlags::UNIFORM_BUFFER,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;

    // The pass's own descriptor pool: one single-UBO set per slice. Kept
    // separate from the shared pool so the slice count does not have to be
    // threaded into the main pool sizing.
    let set_count = u32::saturating_from(slots);
    let pool_sizes = PoolSizes::default()
        .sets(&shadow_global_set(), set_count)
        .build();
    let descriptor_pool = device
        .create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .pool_sizes(&pool_sizes)
                .max_sets(set_count),
        )
        .map_err(|e| crate::vulkan::error::map_vk_result(e, "spot shadow descriptor pool"))?;

    let sets = descriptor_pool.alloc(set_layout, slots)?;
    for (i, set) in sets.iter().enumerate() {
        SetWrites::new(set)
            .buffer(
                0,
                vk::DescriptorType::UNIFORM_BUFFER,
                ubo.buffer(),
                i as u64 * stride,
                size_of::<ShadowUniforms>() as u64,
            )
            .apply(device);
    }

    let mut state = SpotShadowState {
        map,
        slices,
        slice_size,
        data_buffer,
        ubo,
        ubo_stride: stride,
        sets,
        frusta: Vec::new(),
        render_mask: 0,
    };
    state.rewrite(spot_shadows);
    Ok(state)
}

// Each slice's `ShadowUniforms`: the spot's matrix in `light_vps[0]`.
fn slice_uniforms(spot_shadows: &[SpotShadowData]) -> Vec<ShadowUniforms> {
    spot_shadows
        .iter()
        .map(|sd| {
            let mut u = csm::empty_shadow_uniforms();
            u.light_vps[0] = sd.light_vp;
            u.active_cascades = 1;
            u
        })
        .collect()
}

impl SpotShadowState {
    // Write the slices' projections, which set how many slices are live. The
    // caller has drained the GPU: both buffers are single, read by every
    // in-flight frame.
    pub(in crate::vulkan) fn rewrite(&mut self, spot_shadows: &[SpotShadowData]) {
        upload_static_records(&self.data_buffer, spot_shadows);
        upload_strided(&self.ubo, &slice_uniforms(spot_shadows), self.ubo_stride);
        self.frusta = spot_shadows.iter().map(spot::slice_frustum).collect();
    }
}

// As `upload_static_records`, but places record `i` at `i * stride` so each slot can
// back its own uniform-buffer descriptor.
fn upload_strided<T: Copy>(buffer: &PooledBuffer, records: &[T], stride: u64) {
    for (i, r) in records.iter().enumerate() {
        buffer.write_val(i * usize::saturating_from(stride), r);
    }
}

impl VkContext {
    // One depth-only pass per scheduled spot slice: cull against its frustum, then
    // draw its lists through the bindless shadow pipeline. Empty slices still
    // clear.
    pub(in crate::vulkan) fn encode_spot_shadow_pass(&self, rec: &Recorder<'_>, frame_idx: usize) {
        if self.spot_shadow.count() == 0 {
            return;
        }
        let views = self.cull.spot_views.get(frame_idx);
        let gpu_driven = self.shadow_views_drawable() && views.is_some();

        // Cull every refreshed slice before opening any scope (Vulkan
        // disallows compute inside one).
        if gpu_driven {
            self.encode_spot_culls(rec, frame_idx);
        }

        let sz = self.spot_shadow.slice_size;
        for slice in self.spot_shadow.refreshed_slices() {
            Self::begin_shadow_slice(rec, self.spot_shadow.slices[slice as usize], sz);
            if gpu_driven && let Some(view) = views.and_then(|v| v.get(slice as usize)) {
                self.draw_shadow_view(
                    rec,
                    self.frame_casters(frame_idx),
                    ShadowView {
                        uniforms_set: &self.spot_shadow.sets[slice as usize],
                        // Every spot slice carries its own matrix in `light_vps[0]`.
                        vp_index: 0,
                        view,
                        pipeline: self.cull.shadow_bindless_pipeline.as_ref(),
                    },
                );
            }
            rec.end_rendering();
        }
    }
}
