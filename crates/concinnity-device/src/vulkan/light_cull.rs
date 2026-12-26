//! Clustered binning compute pass. Once per frame, before the Main pass, bins
//! the scene's local lights (the `GpuLight` SSBO at global set 0 binding 9) into
//! per-cluster light lists, the reflection probes' influence boxes into
//! per-cluster probe masks and the decals' boxes into per-cluster decal masks,
//! over a screen-tiled, exponential-depth froxel grid. The forward, SSR and
//! transparent passes then shade from only a fragment's cluster's lights and
//! blend only its cluster's probes, and the forward pass stamps only its
//! cluster's decals. Mirrors
//! `src/metal/light_cull.rs`.

use ash::vk;
use concinnity_core::math::SaturatingFrom;
use concinnity_engine::gfx::render_types::{CLUSTER_COUNT, CLUSTER_LIST_LEN, ClusterParams};
use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::decal::MAX_DECALS;
use concinnity_engine::render::shader::programs::abi::light_cull::CLUSTER_GROUP;
use concinnity_engine::render::uniforms::GpuDecal;

use super::allocator::{DeviceAllocator, PooledBuffer};
use super::context::VkContext;
use super::descriptor_layout::{Binding, PoolSizes};
use super::pipeline_desc::compute_pipeline;
use super::resources::create_descriptor_set_layout;
use super::set_writes::SetWrites;
use crate::vulkan::builtin_shaders::CompileProgram;
use crate::vulkan::owned::{OwnedPipeline, OwnedPipelineLayout, OwnedSetLayout, VkDevice};
use crate::vulkan::record::Recorder;
use crate::vulkan::set_pool::PooledSet;

// Byte size of the per-cluster list buffer: CLUSTER_LIST_LEN u32, every
// cluster's light list, then every cluster's probe masks, then every cluster's
// decal mask.
pub(in crate::vulkan) fn cluster_list_size() -> vk::DeviceSize {
    vk::DeviceSize::from(CLUSTER_LIST_LEN) * size_of::<u32>() as vk::DeviceSize
}

// Bindings of the probe and decal records in the kernel's set.
const PROBE_RECORDS_BINDING: u32 = 3;
const DECAL_RECORDS_BINDING: u32 = 4;

// Clustered lighting: the binning pipeline, cluster lists and `ClusterParams`
// buffers. Always present since the forward shaders bind 10 and 11; the kernel
// runs only when something needs binning.
pub(in crate::vulkan) struct LightCullState {
    pub pipeline: OwnedPipeline,
    pub pipeline_layout: OwnedPipelineLayout,
    pub set_layout: OwnedSetLayout,
    // One compute set per frame in flight (each pointing at that frame's
    // `ClusterParams` UBO, probe records and decal records).
    pub sets: Vec<PooledSet>,
    // Per-cluster light lists, probe masks and decal masks. Device-local; written
    // by the kernel and read at global set 0 binding 11.
    pub cluster_buffer: PooledBuffer,
    // Per-frame `ClusterParams` UBOs (host-visible, persistently mapped), bound
    // at global set 0 binding 10 for the main camera.
    pub params_buffers: Vec<PooledBuffer>,
    // A single `use_clusters = 0` copy, written once at init. The planar +
    // probe re-renders bind this at binding 10 so they fall back to iterating
    // every local light (their viewpoint differs from the main camera's grid).
    pub unclustered_buffer: PooledBuffer,
    // Per-frame copies of the decal table (host-visible, persistently mapped),
    // which the kernel bins and global set 0 binding 25 shades from.
    pub decal_records: Vec<PooledBuffer>,
}

impl LightCullState {
    // Point frame `frame`'s kernel set at that frame's probe records. Called
    // when the set is first wired and whenever the frame's records buffer is
    // replaced; the caller guarantees no submission still reads the set.
    pub(in crate::vulkan) fn write_probe_records(
        &self,
        device: &VkDevice,
        frame: usize,
        records: vk::DescriptorBufferInfo,
    ) {
        write_probe_records(device, &self.sets[frame], records);
    }

    // Destroy every owned GPU object. Called from `VkContext::drop` after
    // `wait_idle`.
    pub(in crate::vulkan) fn destroy(&mut self, _device: &VkDevice) {
        self.cluster_buffer = PooledBuffer::null();
        self.params_buffers.clear();
        self.unclustered_buffer = PooledBuffer::null();
        self.decal_records.clear();
    }
}

// Descriptor set layout for the light-cull kernel: the `ClusterParams` UBO, the
// per-scene `GpuLight` SSBO, the per-cluster list SSBO and the frame's probe
// and decal record SSBOs.
pub(in crate::vulkan) fn light_cull_set_bindings() -> [Binding; 5] {
    use vk::DescriptorType as T;
    let compute = vk::ShaderStageFlags::COMPUTE;
    [
        (0, T::UNIFORM_BUFFER, compute),
        (1, T::STORAGE_BUFFER, compute),
        (2, T::STORAGE_BUFFER, compute),
        (PROBE_RECORDS_BINDING, T::STORAGE_BUFFER, compute),
        (DECAL_RECORDS_BINDING, T::STORAGE_BUFFER, compute),
    ]
}

// What one binning set reads and writes: the grid's `ClusterParams` UBO, the
// per-scene `GpuLight` SSBO, the per-cluster lists the kernel fills, the probe
// records it bins (written separately when they are not known yet) and the
// decal records.
pub(in crate::vulkan) struct LightCullInputs {
    pub params: vk::Buffer,
    pub lights: vk::Buffer,
    pub lists: vk::Buffer,
    pub probe_records: Option<vk::Buffer>,
    pub decal_records: vk::Buffer,
}

// Point a binning set's probe records at `records`.
pub(in crate::vulkan) fn write_probe_records(
    device: &VkDevice,
    set: &PooledSet,
    records: vk::DescriptorBufferInfo,
) {
    SetWrites::new(set)
        .buffer(
            PROBE_RECORDS_BINDING,
            vk::DescriptorType::STORAGE_BUFFER,
            records.buffer,
            records.offset,
            records.range,
        )
        .apply(device);
}

// Point a binning set (one allocated with `LightCullState::set_layout`) at `inputs`.
pub(in crate::vulkan) fn write_light_cull_set(
    device: &VkDevice,
    set: &PooledSet,
    inputs: &LightCullInputs,
) {
    let mut writes = SetWrites::new(set)
        .uniform_buffer(0, inputs.params, vk::WHOLE_SIZE)
        .storage_buffer(1, inputs.lights, vk::WHOLE_SIZE)
        .storage_buffer(2, inputs.lists, cluster_list_size())
        .storage_buffer(DECAL_RECORDS_BINDING, inputs.decal_records, vk::WHOLE_SIZE);
    if let Some(records) = inputs.probe_records {
        writes = writes.storage_buffer(PROBE_RECORDS_BINDING, records, vk::WHOLE_SIZE);
    }
    writes.apply(device);
}

// Build the whole clustered-lighting state. `local_light_buffer` is the
// per-scene `GpuLight` SSBO the kernel bins. Every set's probe records are
// written by `write_probe_records` once the probe set exists.
pub(in crate::vulkan) fn build_light_cull(
    alloc: &DeviceAllocator,
    device: &VkDevice,
    frames: usize,
    local_light_buffer: vk::Buffer,
    hot_reload: bool,
) -> RenderResult<LightCullState> {
    // Per-cluster light lists: device-local, written by compute, read by the
    // fragment stage.
    let cluster_buffer = alloc.create_buffer(
        cluster_list_size(),
        vk::BufferUsageFlags::STORAGE_BUFFER,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;

    // Per-frame `ClusterParams` UBOs, persistently mapped.
    let params_size = size_of::<ClusterParams>() as vk::DeviceSize;
    let mut params_buffers = Vec::with_capacity(frames);
    for _ in 0..frames {
        params_buffers.push(alloc.create_buffer(
            params_size,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?);
    }

    // The static `use_clusters = 0` copy the planar / probe global sets bind.
    let unclustered_buffer = alloc.create_buffer(
        params_size,
        vk::BufferUsageFlags::UNIFORM_BUFFER,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    unclustered_buffer.write_val(0, &ClusterParams::ZERO);

    // Per-frame copies of the decal table. A copy is read only up to the
    // frame's `num_decals`, which stays 0 until the frame uploads the table.
    let mut decal_records = Vec::with_capacity(frames);
    for _ in 0..frames {
        decal_records.push(alloc.create_buffer(
            (size_of::<GpuDecal>() * MAX_DECALS) as vk::DeviceSize,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?);
    }

    let set_layout = create_descriptor_set_layout(device, &light_cull_set_bindings())?;
    let set_layouts = [set_layout.handle()];
    let layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
    let pipeline_layout = device
        .create_pipeline_layout(&layout_info)
        .map_err(|e| super::error::map_vk_result(e, "light cull pipeline layout"))?;

    let spirv = super::builtin_shaders::LIGHT_CULL.compile(hot_reload)?;
    let pipeline = compute_pipeline(device, pipeline_layout.handle(), &spirv, "light cull")?;

    // One compute set per frame, each pointing at that frame's params UBO.
    let f = u32::saturating_from(frames);
    let sizes = PoolSizes::default()
        .sets(&light_cull_set_bindings(), f)
        .build();
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(f)
        .pool_sizes(&sizes);
    let descriptor_pool = device
        .create_descriptor_pool(&pool_info)
        .map_err(|e| super::error::map_vk_result(e, "light cull descriptor pool"))?;
    let sets = descriptor_pool.alloc(set_layout.handle(), frames)?;

    for (i, set) in sets.iter().enumerate() {
        write_light_cull_set(
            device,
            set,
            &LightCullInputs {
                params: params_buffers[i].buffer(),
                lights: local_light_buffer,
                lists: cluster_buffer.buffer(),
                probe_records: None,
                decal_records: decal_records[i].buffer(),
            },
        );
    }

    Ok(LightCullState {
        pipeline,
        pipeline_layout,
        set_layout,
        sets,
        cluster_buffer,
        params_buffers,
        unclustered_buffer,
        decal_records,
    })
}

impl VkContext {
    // Write this frame's live `ClusterParams` into its UBO. The `use_clusters = 0`
    // copy the planar / probe passes bind was filled once at init.
    pub(in crate::vulkan) fn write_cluster_params(&self, frame_idx: usize, params: &ClusterParams) {
        self.light_cull.params_buffers[frame_idx].write_val(0, params);
    }

    // Bring frame `frame_idx`'s copy of the decal table up to date, when a
    // change has left it behind. The caller has waited on the frame's fence.
    pub(in crate::vulkan) fn upload_decal_records(&mut self, frame_idx: usize) {
        let textures = u32::saturating_from(self.scene.textures.len());
        let Some(buf) = self.light_cull.decal_records.get(frame_idx) else {
            return;
        };
        if let Some(rows) = self.state.decals.take_upload(frame_idx, textures) {
            buf.write_slice(0, rows);
        }
    }

    // Dispatch the main camera's clustered binning pass, into `cluster_buffer`.
    // The graph orders the write before the forward pass's read.
    pub(in crate::vulkan) fn encode_light_cull(&self, rec: &Recorder<'_>, frame_idx: usize) {
        if let Some(set) = self.light_cull.sets.get(frame_idx) {
            self.bin_clusters(rec, set);
        }
    }

    // Dispatch the binning kernel through `set`. One invocation per cluster;
    // the kernel builds the cluster's world-space AABB and tests each local
    // light's sphere, each probe's influence box and each decal's box against
    // it, writing the surviving indices and masks into the set's lists.
    pub(in crate::vulkan) fn bin_clusters(&self, rec: &Recorder<'_>, set: &PooledSet) {
        let layout = &self.light_cull.pipeline_layout;
        rec.bind_pipeline(vk::PipelineBindPoint::COMPUTE, &self.light_cull.pipeline);
        rec.bind_descriptor_sets(vk::PipelineBindPoint::COMPUTE, layout, 0, [set], &[]);
        // One invocation per cluster.
        rec.dispatch_threads([CLUSTER_COUNT, 1, 1], CLUSTER_GROUP);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cluster_list_size_covers_every_list() {
        assert_eq!(
            cluster_list_size(),
            vk::DeviceSize::from(CLUSTER_LIST_LEN) * 4
        );
    }
}
