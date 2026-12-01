//! The scene's geometry and the records the cull and the passes read: one
//! object record and one draw-args entry per cull record, and the variant
//! block. The records are packed each frame into memory kept across frames and
//! written through the queue, which orders the write before the frame's work.

use concinnity_core::fanout::FanOutTiming;
use concinnity_engine::gfx::render_types::{
    GpuCullVariants, GpuDrawArgs, GpuObjectData, InstancedCluster, instance_draw_args,
    instance_object_records,
};
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::backend::init::SceneData;
use concinnity_engine::render::scene_state::SceneState;
use concinnity_engine::render::shader::world_pipelines::ShaderRoutes;
use concinnity_engine::render::temporal::model_history::HistoryMode;

use super::READ_BACK;
use crate::record_pack::{RecordPacker, RecordSource, pack_scene_records};

/// The scene's buffers and the memory its records are packed in.
pub(in crate::webgpu) struct SceneBuffers {
    /// Every static mesh's vertices, read as vertex input and as storage.
    pub(in crate::webgpu) vertices: wgpu::Buffer,
    /// Every static mesh's indices.
    pub(in crate::webgpu) indices: wgpu::Buffer,
    /// One object record per cull record.
    pub(in crate::webgpu) objects: wgpu::Buffer,
    /// One draw-args entry per cull record.
    pub(in crate::webgpu) draw_args: wgpu::Buffer,
    /// The variant block the cull routes records through.
    pub(in crate::webgpu) variants: wgpu::Buffer,
    records: Vec<GpuObjectData>,
    args: Vec<GpuDrawArgs>,
    packer: RecordPacker,
    texture_count: u32,
}

/// What one frame's records are packed from.
pub(in crate::webgpu) struct RecordFrame<'a> {
    /// The scene's draws.
    pub(in crate::webgpu) state: &'a SceneState,
    /// The world shaders' variant routes.
    pub(in crate::webgpu) routes: ShaderRoutes,
    /// The variant block, seen from the frame's view.
    pub(in crate::webgpu) variants: &'a GpuCullVariants,
    /// Where the camera is, which picks each draw's LOD.
    pub(in crate::webgpu) cam_pos: [f32; 3],
    /// Whether the records keep a model history.
    pub(in crate::webgpu) history: HistoryMode,
    /// The clusters whose instances take a LOD slice each frame, if any do.
    pub(in crate::webgpu) lod_clusters: Option<&'a [InstancedCluster]>,
}

impl SceneBuffers {
    /// The buffers for `scene`, whose textures fill a pool of `texture_count`
    /// before its fallbacks. The instance tail is written here once, since
    /// instances never move.
    ///
    /// # Errors
    ///
    /// Returns an error if a buffer made mapped cannot be filled.
    pub(in crate::webgpu) fn new(
        device: &wgpu::Device,
        scene: &SceneData<'_>,
        texture_count: u32,
    ) -> RenderResult<Self> {
        let n = scene.cull_records();
        let mut records = vec![bytemuck::Zeroable::zeroed(); n];
        let mut args = vec![bytemuck::Zeroable::zeroed(); n];
        let tail = scene.draw_objects.len();
        let clusters = &scene.instanced_clusters;
        for (slot, record) in records
            .iter_mut()
            .skip(tail)
            .zip(instance_object_records(clusters, texture_count))
        {
            *slot = record;
        }
        for (slot, arg) in args.iter_mut().skip(tail).zip(instance_draw_args(clusters)) {
            *slot = arg;
        }
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | READ_BACK;
        Ok(Self {
            vertices: init_buffer(
                device,
                "scene vertices",
                bytemuck::cast_slice(scene.vertices),
                wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE,
            )?,
            indices: init_buffer(
                device,
                "scene indices",
                bytemuck::cast_slice(scene.indices),
                wgpu::BufferUsages::INDEX,
            )?,
            objects: records_buffer(device, "scene objects", &records, storage)?,
            draw_args: records_buffer(device, "scene draw args", &args, storage)?,
            variants: records_buffer(
                device,
                "scene cull variants",
                &[GpuCullVariants::default()],
                storage,
            )?,
            records,
            args,
            packer: RecordPacker::default(),
            texture_count,
        })
    }

    /// Pack `frame`'s records and queue their writes, with its variant block.
    /// Returns the static draws' packing time.
    pub(in crate::webgpu) fn upload(
        &mut self,
        queue: &wgpu::Queue,
        frame: &RecordFrame<'_>,
    ) -> FanOutTiming {
        let source = RecordSource {
            state: frame.state,
            packer: &self.packer,
            routes: frame.routes,
            texture_count: self.texture_count,
            // Glass leaves the opaque pass only for ray-traced refraction,
            // which the web has none of.
            mesh_glass_active: false,
        };
        let packing = pack_scene_records(
            &source,
            &mut self.records,
            &mut self.args,
            frame.cam_pos,
            frame.history,
            frame.lod_clusters,
        );
        // The instance tail is written at init; its draw args change only
        // where clusters pick LOD slices.
        let len = self.records.len();
        let draw = &frame.state.draw;
        let instances = draw.n_objects.min(len)..draw.runtime_record_base().min(len);
        for range in [0..instances.start, instances.end..len] {
            write_range(queue, &self.objects, &self.records, range.clone());
            write_range(queue, &self.draw_args, &self.args, range);
        }
        if frame.lod_clusters.is_some() {
            write_range(queue, &self.draw_args, &self.args, instances);
        }
        queue.write_buffer(&self.variants, 0, bytemuck::bytes_of(frame.variants));
        packing
    }

    /// The records as packed, objects then draw args.
    #[cfg(test)]
    pub(in crate::webgpu) fn packed(&self) -> (&[GpuObjectData], &[GpuDrawArgs]) {
        (&self.records, &self.args)
    }

    /// The cull records the buffers hold.
    pub(in crate::webgpu) fn records(&self) -> usize {
        self.records.len()
    }
}

// A buffer holding `items`, with room for one where there are none, since
// WebGPU binds no empty buffer.
fn records_buffer<T: bytemuck::NoUninit + bytemuck::Zeroable>(
    device: &wgpu::Device,
    label: &str,
    items: &[T],
    usage: wgpu::BufferUsages,
) -> RenderResult<wgpu::Buffer> {
    if items.is_empty() {
        return init_buffer(device, label, bytemuck::bytes_of(&T::zeroed()), usage);
    }
    init_buffer(device, label, bytemuck::cast_slice(items), usage)
}

// Queue the write of `items[range]` into `buffer` at their place.
fn write_range<T: bytemuck::NoUninit>(
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    items: &[T],
    range: std::ops::Range<usize>,
) {
    if let Some(items) = items.get(range.clone()).filter(|items| !items.is_empty()) {
        let offset = (range.start * size_of::<T>()) as u64;
        queue.write_buffer(buffer, offset, bytemuck::cast_slice(items));
    }
}

// A buffer holding `bytes`, padded to a whole number of 16-byte rows and at
// least one, as a storage binding wants, written in place rather than through
// a copy of the bytes.
fn init_buffer(
    device: &wgpu::Device,
    label: &str,
    bytes: &[u8],
    usage: wgpu::BufferUsages,
) -> RenderResult<wgpu::Buffer> {
    let size = bytes.len().max(1).next_multiple_of(16);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size as u64,
        usage,
        mapped_at_creation: true,
    });
    // A buffer made mapped starts zeroed, so only the bytes need writing.
    buffer
        .get_mapped_range_mut(..)
        .map_err(|e| RenderError::Other(format!("WebGPU: {label}: {e}")))?
        .slice(..bytes.len())
        .copy_from_slice(bytes);
    buffer.unmap();
    Ok(buffer)
}
