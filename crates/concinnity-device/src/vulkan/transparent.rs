//! The engine's `PassId::Transparent` slot on the Vulkan backend: one render
//! pass, drawn after the SSR resolve and before TAA, with two producers -- glass
//! panes (`glass.rs`) and water surfaces (`water.rs`). Each contributes records
//! built once at init (a water record's params are rewritten each frame as its
//! waves move); the pass snapshots the pre-transparent scene, orders every
//! record of both producers back-to-front by camera distance, and draws them into
//! the post-SSR scene image (`SsrResources::output` when SSR is on, else
//! `hdr_resolve_images[frame]`), alpha-blending over it. Downstream TAA / bloom /
//! composite pick the translucent geometry up unchanged.
//!
//! One pass rather than one per producer, mirroring the Metal and DirectX
//! backends: the scene snapshot the refraction taps is a full render-resolution
//! HDR image and a copy of it every frame, so a second one would be pure waste;
//! and a single ordering over both producers is what puts a pane standing in a
//! pool on the correct side of the water.
//!
//! The producers also share every descriptor set layout and pipeline layout,
//! because `glass.hlsl` and `water.hlsl` declare the same bindings on purpose:
//! the view set (0) carries the per-frame view UBO plus the snapshot and main
//! depth, the params set (1) one record's uniforms plus its planar reflection
//! target, the global set (2) is the forward one the probe / sky taps read, and
//! the RT variants add the trace's geometry (3) and the bindless pool (4).
//!
//! Same uniform layouts, back-to-front ordering and manual depth-occlusion test
//! as the DirectX and Metal hosts.

use ash::vk;
use concinnity_core::math::SaturatingFrom;
use concinnity_engine::components::GlassPanel;
use concinnity_engine::gfx::mesh_payload::Vertex;
use concinnity_engine::gfx::render_types::{DrawIndex, ReflectionDenoiseParams, RtParams};
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::buffers::align_up;
use concinnity_engine::render::frame::plan::EffectBlocks;
use concinnity_engine::render::post::glass_reflection::{
    self, GLASS_LAYERS, GlassHistory, GlassLayerInputs,
};
use concinnity_engine::render::post::trace_block::{glass_params, prepass_origin};
use concinnity_engine::render::temporal::reactive_mask::ReactiveWrite;
pub(in crate::vulkan) use concinnity_engine::render::uniforms::TransparentView;
// `TransparentView` (the per-frame view UBO) is a GPU-free layout struct that
// lives in `core::render`; re-export it so the encode path and the graph's
// view builder can keep naming it through this module.
use concinnity_engine::render::environment::atmosphere::AtmosphereParams;
use concinnity_engine::render::transparent::producer::{
    self, TraceBuild, TransparentProducers, WaterParamsSink,
};
use concinnity_engine::render::transparent::water_pipelines::WaterTraces;
use concinnity_engine::render::transparent::{SeeThroughMesh, TransparentFramePlan};
use concinnity_engine::render::uniforms::{GlassMeshParams, WaterParams};
use std::sync::Mutex;

use super::allocator::{DeviceAllocator, PooledBuffer};
use super::context::{HDR_FORMAT, VkContext};
use super::descriptor_layout::{Binding, PoolSizes};
use super::pipeline_desc::{Blend, Depth, GraphicsPipelineDesc};
use super::pipeline_env::VkPipelineEnv;
use super::post::post_device::{PostPipeline, PostTarget, VkPostDevice, post_extent};
use super::reactive_mask;
use super::rendering::{
    Attachment, ColorAttachments, ImageUse, PassFormats, RenderTargets, Transition,
};
use super::resources::create_descriptor_set_layout;
use super::set_writes::SetWrites;
use super::static_buffer::upload_static_buffer;
use super::texture::{
    GpuImage, GpuUploadContext, ImageSpec, create_hdr_snapshot, create_image, create_image_view,
    upload_color_lut, upload_texture,
};
use super::water_sim::OceanViews;
use super::wire_cache::WireCache;
use crate::vulkan::depth;
use crate::vulkan::owned::{OwnedPipeline, OwnedPipelineLayout, OwnedSetLayout, VkDevice};
use crate::vulkan::record::Recorder;
use crate::vulkan::set_pool::{PooledSet, SetPool};

// The live acceleration-structure handles for the transparent RT descriptor
// ring: `None` at init when RT is off, then re-pointed each frame.
#[derive(Clone, Copy)]
pub(in crate::vulkan) struct TransparentRtInputs {
    pub tlas: vk::AccelerationStructureKHR,
    pub geom_buffer: vk::Buffer,
    pub geom_size: vk::DeviceSize,
    pub deformed_verts: vk::Buffer,
    pub skinned_indices: vk::Buffer,
}

// The handles re-pointed into one frame's transparent RT set. Compared frame to
// frame so a frame that rebuilt nothing rewrites nothing; `skinned_indices` is
// null until the first skinned rebuild.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::vulkan) struct TransparentRtDynamic {
    pub tlas: vk::AccelerationStructureKHR,
    pub geom_buffer: vk::Buffer,
    pub geom_size: vk::DeviceSize,
    pub deformed: vk::Buffer,
    pub skinned_indices: vk::Buffer,
}

pub(in crate::vulkan) use concinnity_engine::render::transparent::Producer;

// Per-record GPU state: the static world-space quad (glass) or origin-centered
// grid (water) VB + IB and one params UBO + descriptor set per frame slot. A
// record whose params move (a water surface's waves) writes this frame's copy
// while the GPU may still read the previous one.
pub(in crate::vulkan) struct RecordBuffers {
    vertex_buffer: PooledBuffer,
    index_buffer: PooledBuffer,
    index_count: u32,
    params_ubos: Vec<PooledBuffer>,
    params_sets: Vec<PooledSet>,
}

impl WaterParamsSink for RecordBuffers {
    fn write_water_params(&self, frame_idx: usize, params: &WaterParams) {
        if let Some(ubo) = self.params_ubos.get(frame_idx) {
            ubo.write_slice(0, bytemuck::bytes_of(params));
        }
    }
}

pub(in crate::vulkan) type TransparentRecord = producer::TransparentRecord<RecordBuffers>;
pub(in crate::vulkan) type Producers = TransparentProducers<OwnedPipeline, RecordBuffers>;
pub(in crate::vulkan) type TransparentProducer =
    producer::TransparentProducer<OwnedPipeline, RecordBuffers>;
pub(in crate::vulkan) type ShapePipelines = producer::ShapePipelines<OwnedPipeline>;
pub(in crate::vulkan) type ProducerPipelines = producer::ProducerPipelines<OwnedPipeline>;

// What the producers' pipelines build over: the pass's layout, and the trace
// layouts when the device traces. The textured one exists only when the
// bindless pool is live and the device could spare a fifth descriptor set.
#[derive(Clone, Copy)]
pub(in crate::vulkan) struct TransparentLayouts {
    pub layout: vk::PipelineLayout,
    pub rt_flat: Option<vk::PipelineLayout>,
    pub rt_textured: Option<vk::PipelineLayout>,
}

// The layouts the producers build over: the pass's own, and `rt`'s trace pair.
fn transparent_layouts(
    layout: &OwnedPipelineLayout,
    rt: Option<&TransparentRt>,
) -> TransparentLayouts {
    TransparentLayouts {
        layout: layout.handle(),
        rt_flat: rt.map(|r| r.layout_flat.handle()),
        rt_textured: rt
            .and_then(|r| r.layout_textured.as_ref())
            .map(OwnedPipelineLayout::handle),
    }
}

// Every producer's pipelines, rebuilt together on a shader reload.
pub(in crate::vulkan) struct TransparentPipelines {
    glass: Option<ProducerPipelines>,
    water: Option<ProducerPipelines>,
    glass_mesh: Option<TracedGlassPipelines>,
}

// The geometry, uniform payload and per-record state one producer hands over for
// a `TransparentRecord`. Keeps the buffer uploads and the descriptor write in
// one place instead of once per producer.
#[derive(Clone, Copy)]
pub(in crate::vulkan) struct RecordUpload<'a> {
    pub vertices: &'a [Vertex],
    pub indices: &'a [u16],
    pub params: &'a [u8],
    pub visible: bool,
    pub center: [f32; 3],
    pub planar_slot: Option<usize>,
}

// The descriptor plumbing a record needs: the pool + layout its params sets come
// from, how many frame slots it keeps a copy for, the planar target it samples
// (or the 1x1 stand-in), and the linear sampler bound alongside.
#[derive(Clone, Copy)]
pub(in crate::vulkan) struct RecordDescriptors<'a> {
    pub device: &'a VkDevice,
    pub frames: usize,
    pub pool: &'a SetPool,
    pub params_set_layout: vk::DescriptorSetLayout,
    pub planar_view: vk::ImageView,
    pub sampler: vk::Sampler,
    pub ocean: Option<OceanViews>,
}

// Upload one record's static geometry, device-local and staged once (host-visible
// is system RAM on a discrete GPU, crossed every draw), and its params into every
// frame's UBO, then write one descriptor set per frame.
pub(in crate::vulkan) fn upload_record(
    gpu: &GpuUploadContext<'_>,
    descriptors: RecordDescriptors<'_>,
    upload: RecordUpload<'_>,
) -> RenderResult<TransparentRecord> {
    let alloc = gpu.alloc;
    let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let static_buffer = |bytes: &[u8], usage| {
        upload_static_buffer(alloc, gpu.device, gpu.command_pool, gpu.queue, bytes, usage)
    };
    let vertex_buffer = static_buffer(
        bytemuck::cast_slice(upload.vertices),
        vk::BufferUsageFlags::VERTEX_BUFFER,
    )?;
    let index_buffer = static_buffer(
        bytemuck::cast_slice(upload.indices),
        vk::BufferUsageFlags::INDEX_BUFFER,
    )?;

    let frames = descriptors.frames.max(1);
    let mut params_ubos = Vec::with_capacity(frames);
    for _ in 0..frames {
        let ubo = alloc.create_buffer(
            upload.params.len() as u64,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            host,
        )?;
        ubo.write_slice(0, upload.params);
        params_ubos.push(ubo);
    }

    let params_sets = descriptors
        .pool
        .alloc(descriptors.params_set_layout, frames)?;
    for (set, ubo) in params_sets.iter().zip(&params_ubos) {
        write_params_set(
            descriptors.device,
            set,
            ParamsSetTargets {
                buffer: ubo.buffer(),
                offset: 0,
                size: upload.params.len() as u64,
                planar_view: descriptors.planar_view,
                sampler: descriptors.sampler,
                ocean: descriptors.ocean,
            },
        );
    }

    Ok(TransparentRecord {
        gpu: RecordBuffers {
            vertex_buffer,
            index_buffer,
            index_count: u32::saturating_from(upload.indices.len()),
            params_ubos,
            params_sets,
        },
        visible: upload.visible,
        center: upload.center,
        planar_slot: upload.planar_slot,
    })
}

// The see-through glass mesh producer, ray-traced only and inert while RT is
// off (those meshes then render opaque). Its meshes draw from the shared scene
// buffers with per-frame LOD and params, so the encoder rebuilds the list and
// writes each mesh's params into this frame's slice of the ring every frame.
pub(in crate::vulkan) struct GlassMeshProducer {
    // The textured pair is `Some` only when the bindless pool is live, matching
    // the other producers.
    pipelines: TracedGlassPipelines,
    // Indices into `VkContext::draw.objects` of every see-through mesh,
    // precomputed at init. The objects stay IN `draw.objects` -- a slot is a key
    // into the cull / prev-model / RT parallel arrays -- this only marks which to
    // reroute.
    object_indices: Vec<usize>,
    // Per-frame params ring: one host-mapped buffer per frame slot holding one
    // `params_stride`-aligned `GlassMeshParams` block per mesh.
    params_buffers: Vec<PooledBuffer>,
    params_stride: u64,
    // One params descriptor set per (frame, mesh), written once at init to point
    // at that block. Indexed `frame * object_indices.len() + slot`.
    params_sets: Vec<PooledSet>,
}

// One see-through mesh's draw for this frame: the shared-buffer slice its
// `DrawObject` resolved to, the params set covering its block of this frame's
// ring, and its world-space center for the back-to-front sort.
struct GlassMeshDraw {
    index_offset: u32,
    index_count: u32,
    base_vertex: i32,
    // Index into the producer's `params_sets`.
    params_set: usize,
    center: [f32; 3],
}

impl GlassMeshProducer {
    // Allocate the params ring and one set per (frame, mesh) from this producer's
    // own pool. The planar binding gets the 1x1 stand-in: meshes never sample it,
    // but the shared layout declares it.
    pub(in crate::vulkan) fn new(
        ctx: &ProducerCtx<'_>,
        pipelines: TracedGlassPipelines,
        object_indices: Vec<usize>,
    ) -> RenderResult<Self> {
        let device = &ctx.env.device;
        let count = object_indices.len();
        let frames = ctx.frames;
        let params_stride = align_up(
            size_of::<GlassMeshParams>() as u64,
            ctx.ubo_offset_alignment,
        );

        let mut params_buffers = Vec::with_capacity(frames);
        for _ in 0..frames {
            params_buffers.push(ctx.alloc.create_buffer(
                params_stride * count.max(1) as u64,
                vk::BufferUsageFlags::UNIFORM_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?);
        }

        let set_count = frames * count;
        let sets_needed = u32::saturating_from(set_count);
        let sizes = PoolSizes::default()
            .sets(&params_set_bindings(), sets_needed)
            .build();
        let pool = device
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(sets_needed.max(1))
                    .pool_sizes(&sizes),
            )
            .map_err(|e| super::error::map_vk_result(e, "glass mesh descriptor pool"))?;
        let params_sets = pool.alloc(ctx.params_set_layout, set_count)?;
        for frame in 0..frames {
            for slot in 0..count {
                write_params_set(
                    device,
                    &params_sets[frame * count + slot],
                    ParamsSetTargets {
                        buffer: params_buffers[frame].buffer(),
                        offset: slot as u64 * params_stride,
                        size: size_of::<GlassMeshParams>() as u64,
                        planar_view: ctx.stand_in_view,
                        sampler: ctx.sampler,
                        ocean: None,
                    },
                );
            }
        }

        Ok(Self {
            pipelines,
            object_indices,
            params_buffers,
            params_stride,
            params_sets,
        })
    }

    // Pick the frame's pipeline. Same all-or-nothing gate as the other producers:
    // `rt_textured_ready` requires every live producer's textured pipeline, so
    // this is never asked for one it lacks.
    fn pipeline(&self, textured: bool) -> &OwnedPipeline {
        if textured {
            self.pipelines
                .shade_textured
                .as_ref()
                .expect("rt_textured_ready gated the frame on every producer's textured pipeline")
        } else {
            &self.pipelines.shade_flat
        }
    }

    // The reflection pre-pass pipeline, under the same gate as `pipeline`.
    fn reflection_pipeline(&self, textured: bool) -> &OwnedPipeline {
        if textured {
            self.pipelines
                .reflection_textured
                .as_ref()
                .expect("rt_textured_ready gated the frame on every producer's textured pipeline")
        } else {
            &self.pipelines.reflection_flat
        }
    }
}

// A traced glass producer's pipelines: the shading pair and the reflection
// pre-pass pair, each textured variant `Some` only with the bindless pool.
pub(in crate::vulkan) struct TracedGlassPipelines {
    pub shade_flat: OwnedPipeline,
    pub shade_textured: Option<OwnedPipeline>,
    pub reflection_flat: OwnedPipeline,
    pub reflection_textured: Option<OwnedPipeline>,
}

// Per-pixel RT reflection state shared by both producers: the flat and
// textured pipeline layouts, the `RtParams` ring, and the set-3 RT descriptors.
struct TransparentRt {
    _set_layout: OwnedSetLayout,
    layout_flat: OwnedPipelineLayout,
    // The textured layout is `Some` only when the bindless texture pool is live
    // (the same gate the bindless static + RT-reflection passes use).
    layout_textured: Option<OwnedPipelineLayout>,

    // Per-frame RtParams UBO ring (host-mapped). The encoder fills this
    // frame's slot (sun + ray tunables) before binding, mirroring
    // `encode_rt_reflections`.
    params_buffers: Vec<PooledBuffer>,

    // Per-frame RT descriptor ring (set 3). Static bindings (RtParams UBO, the
    // shared static verts / indices) are written once; the TLAS / geom table /
    // deformed verts / skinned indices (bindings 1/2/5/6) are re-pointed every
    // frame by `wire_dynamic` because a dynamic rebuild fresh-allocates them.
    sets: Vec<PooledSet>,

    // 1-element dummy SSBO bound to the skinned vertex/index bindings (5/6) when
    // the scene carries no skinned geometry (the accel data's skinned-index handle
    // is then `vk::Buffer::null()`), so the descriptor stays valid. Mirrors the
    // RT-reflection pass's dummy.
    dummy_ssbo: PooledBuffer,

    // What each frame's dynamic bindings (1/2/5/6) already point at, so a frame
    // whose acceleration structures did not move skips four descriptor writes,
    // one of them an acceleration-structure write.
    wired_accel: WireCache<TransparentRtDynamic>,
}

// Engine-side transparent-pass resources. Built only when the world declared at
// least one `GlassPanel` or `WaterSurface`; `VkContext::transparent` stays
// `None` otherwise and the Transparent pass is omitted from the frame graph.
pub(in crate::vulkan) struct TransparentResources {
    pipeline_layout: OwnedPipelineLayout,
    _view_set_layout: OwnedSetLayout,
    _params_set_layout: OwnedSetLayout,

    // Per-frame `TransparentView` UBO ring. Host-mapped; the encoder writes this
    // frame's view before binding.
    view_ubos: Vec<PooledBuffer>,
    view_sets: Vec<FrameViewSets>,

    // Pre-transparent HDR scene snapshot for the refraction tap. The encoder
    // copies the scene image into this at the head of the pass; sized to render
    // dims, recreated by `rebuild` on resize. Single image shared across frames
    // (the same single-shared-snapshot pattern as the raymarch pass).
    snapshot: GpuImage,

    producers: TransparentProducers<OwnedPipeline, RecordBuffers>,
    glass_mesh: Option<GlassMeshProducer>,
    // This frame's plan, reused frame to frame. Locked once by the encoder.
    plan: Mutex<TransparentFramePlan<GlassMeshDraw>>,

    rt: Option<TransparentRt>,

    // The glass reflection pre-pass: the reduced layers while the trace divisor
    // is above 1, and the 1x1 empty layer the first one peels behind.
    reflection: Option<GlassReflectionLayers>,
    // Accumulates those layers over frames. `Some` only when glass can trace.
    pub(in crate::vulkan) accumulate: Option<PostPipeline>,
    // The divisor the layers were built at, and what each frame slot's view
    // sets were last written with, so a new divisor rewrites each slot once,
    // past its own fence.
    reflection_divisor: u32,
    wired_reflection: WireCache<ReflectionWire>,
    // What each frame slot's view sets' air bindings name.
    wired_air: WireCache<AirWire>,
    air_stand_in: AirStandIn,
    // The snapshot's sampler, which the air stand-in reads through as well.
    scene_sampler: vk::Sampler,
    empty_layer: GpuImage,
}

fn rt_set_bindings() -> [Binding; 7] {
    use vk::DescriptorType as T;
    let frag = vk::ShaderStageFlags::FRAGMENT;
    [
        (0, T::UNIFORM_BUFFER, frag),
        (1, T::ACCELERATION_STRUCTURE_KHR, frag),
        (2, T::STORAGE_BUFFER, frag),
        (3, T::STORAGE_BUFFER, frag),
        (4, T::STORAGE_BUFFER, frag),
        (5, T::STORAGE_BUFFER, frag),
        (6, T::STORAGE_BUFFER, frag),
    ]
}

impl TransparentRt {
    // Write the per-frame static RT bindings: the RtParams UBO (0) + the shared
    // static verts (3) + u32 indices (4). The TLAS / geom table / skinned buffers
    // (1/2/5/6) are filled by `wire_dynamic`. Called once at init.
    fn wire_static(&self, device: &VkDevice, vertex_buffer: vk::Buffer, index_buffer: vk::Buffer) {
        for (set, params) in self.sets.iter().zip(&self.params_buffers) {
            SetWrites::new(set)
                .uniform_buffer(0, params.buffer(), size_of::<RtParams>() as vk::DeviceSize)
                .apply(device);
        }
        self.rewire_geometry(device, vertex_buffer, index_buffer);
    }

    // Re-point every frame's shared static verts (3) + u32 indices (4) at the
    // given buffers. Called by `wire_static`, and again on its own when an asset
    // hot-reload replaces the shared geometry buffers under the pass.
    fn rewire_geometry(
        &self,
        device: &VkDevice,
        vertex_buffer: vk::Buffer,
        index_buffer: vk::Buffer,
    ) {
        for set in &self.sets {
            SetWrites::new(set)
                .storage_buffer(3, vertex_buffer, vk::WHOLE_SIZE)
                .storage_buffer(4, index_buffer, vk::WHOLE_SIZE)
                .apply(device);
        }
    }

    // Re-point one frame's TLAS (1), geometry table (2), deformed verts (5) and
    // skinned indices (6) at the live handles; this frame's set is fence-gated,
    // and nothing is written when they are unchanged. Null skinned indices bind
    // the 1-element dummy.
    fn wire_dynamic(&mut self, device: &VkDevice, frame_idx: usize, dynamic: TransparentRtDynamic) {
        if !self.wired_accel.changed(frame_idx, dynamic) {
            return;
        }
        let TransparentRtDynamic {
            tlas,
            geom_buffer,
            geom_size,
            deformed,
            skinned_indices,
        } = dynamic;
        let sidx_buffer = if skinned_indices == vk::Buffer::null() {
            self.dummy_ssbo.buffer()
        } else {
            skinned_indices
        };
        SetWrites::new(&self.sets[frame_idx])
            .acceleration_structure(1, tlas)
            .storage_buffer(2, geom_buffer, geom_size)
            .storage_buffer(5, deformed, vk::WHOLE_SIZE)
            .storage_buffer(6, sidx_buffer, vk::WHOLE_SIZE)
            .apply(device);
    }

    fn destroy(&mut self, _device: &VkDevice) {
        self.params_buffers.clear();
        self.dummy_ssbo = PooledBuffer::null();
    }
}

// The descriptor set layouts the RT pipeline layouts reference: the shared view /
// params / global sets (0/1/2) plus the bindless texture pool set that gates the
// textured hit-shading variant.
#[derive(Clone, Copy)]
struct RtSetLayouts {
    view: vk::DescriptorSetLayout,
    params: vk::DescriptorSetLayout,
    global: vk::DescriptorSetLayout,
    bindless: Option<vk::DescriptorSetLayout>,
}

// Build the RT pipeline layouts and descriptor ring when the device can trace.
// Sets 0-2 match the base path; the RT geometry rides set 3 and the textured
// variant's bindless pool set 4.
fn build_transparent_rt(
    alloc: &DeviceAllocator,
    instance: &ash::Instance,
    device: &VkDevice,
    physical_device: vk::PhysicalDevice,
    frames: usize,
    layouts: RtSetLayouts,
    geometry: TransparentRtGeometry,
) -> RenderResult<TransparentRt> {
    let set_layout = create_descriptor_set_layout(device, &rt_set_bindings())?;

    let flat_layouts = [
        layouts.view,
        layouts.params,
        layouts.global,
        set_layout.handle(),
    ];
    let layout_flat = device
        .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&flat_layouts))
        .map_err(|e| super::error::map_vk_result(e, "transparent rt flat pipeline layout"))?;
    // The textured variant binds five sets, but Vulkan only guarantees four, so a
    // device reporting exactly four falls back to the flat trace.
    // SAFETY: a property query on a live handle; it only reads.
    let max_bound_sets = unsafe { instance.get_physical_device_properties(physical_device) }
        .limits
        .max_bound_descriptor_sets;
    let layout_textured = match layouts.bindless {
        Some(bsl) if max_bound_sets >= 5 => {
            let set_layouts = [
                layouts.view,
                layouts.params,
                layouts.global,
                set_layout.handle(),
                bsl,
            ];
            Some(
                device
                    .create_pipeline_layout(
                        &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts),
                    )
                    .map_err(|e| {
                        super::error::map_vk_result(e, "transparent rt textured pipeline layout")
                    })?,
            )
        }
        _ => None,
    };

    // Per-frame RtParams UBO ring (host-mapped).
    let params_size = size_of::<RtParams>() as vk::DeviceSize;
    let mut params_buffers = Vec::with_capacity(frames);
    for _ in 0..frames {
        params_buffers.push(alloc.create_buffer(
            params_size,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?);
    }

    // Pool: one set per frame.
    let f = u32::saturating_from(frames);
    let pool_sizes = PoolSizes::default().sets(&rt_set_bindings(), f).build();
    let pool = device
        .create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .pool_sizes(&pool_sizes)
                .max_sets(f),
        )
        .map_err(|e| super::error::map_vk_result(e, "transparent rt descriptor pool"))?;
    let sets = pool.alloc(set_layout.handle(), frames)?;

    // 1-element dummy SSBO for the skinned-index binding when there is no skinned
    // geometry.
    let dummy_ssbo = alloc.create_buffer(
        16,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;

    let mut rt = TransparentRt {
        _set_layout: set_layout,
        layout_flat,
        layout_textured,
        params_buffers,
        sets,
        dummy_ssbo,
        wired_accel: WireCache::new(frames),
    };
    rt.wire_static(device, geometry.vertex_buffer, geometry.index_buffer);
    if let Some(inputs) = geometry.rt_inputs {
        for i in 0..frames {
            rt.wire_dynamic(
                device,
                i,
                TransparentRtDynamic {
                    tlas: inputs.tlas,
                    geom_buffer: inputs.geom_buffer,
                    geom_size: inputs.geom_size,
                    deformed: inputs.deformed_verts,
                    skinned_indices: inputs.skinned_indices,
                },
            );
        }
    }
    Ok(rt)
}

const REFLECTION_DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;

// What the glass reflection pre-pass renders a layer to: the reflection and its
// hits over a depth.
const REFLECTION_FORMATS: PassFormats =
    PassFormats::colors([HDR_FORMAT; 2]).with_depth(REFLECTION_DEPTH_FORMAT);

// The reduced glass reflection pre-pass targets. Both layers draw in turn into
// one set: the traced reflection (rgb) and the surface's distance from the
// camera (a), how far behind it each reflection appears (r) and how far that
// moved with the surface (gba), and the depth. Each then accumulates into
// `history`, which the glass draws read.
struct GlassReflectionLayers {
    layer: GpuImage,
    hits: GpuImage,
    depth: GpuImage,
    extent: vk::Extent2D,
    history: GlassHistory<PostTarget>,
}

impl GlassReflectionLayers {
    // The targets of a `render`-sized frame traced at `divisor`.
    fn new(post: &VkPostDevice<'_>, render: vk::Extent2D, divisor: u32) -> RenderResult<Self> {
        let extent = vk::Extent2D {
            width: (render.width / divisor).max(1),
            height: (render.height / divisor).max(1),
        };
        let image = |format: vk::Format, usage: vk::ImageUsageFlags, aspect| -> RenderResult<_> {
            let pooled = create_image(
                post.alloc,
                &ImageSpec {
                    width: extent.width,
                    height: extent.height,
                    format,
                    tiling: vk::ImageTiling::OPTIMAL,
                    usage,
                    mem_props: vk::MemoryPropertyFlags::DEVICE_LOCAL,
                    samples: vk::SampleCountFlags::TYPE_1,
                },
            )?;
            let view = create_image_view(post.device, pooled.image(), format, aspect)?;
            Ok(GpuImage::from_pooled(pooled, view))
        };
        let color = || {
            image(
                HDR_FORMAT,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
                vk::ImageAspectFlags::COLOR,
            )
        };
        let depth = image(
            REFLECTION_DEPTH_FORMAT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            vk::ImageAspectFlags::DEPTH,
        )?;
        Ok(Self {
            layer: color()?,
            hits: color()?,
            depth,
            extent,
            history: GlassHistory::new(post, divisor, post_extent(render))?,
        })
    }
}

// The reflection images a frame slot's view sets bind.
#[derive(Clone, Copy, PartialEq)]
struct ReflectionWire {
    scene: [vk::ImageView; 2],
    first: vk::ImageView,
}

// One frame's set-0 variants, differing only in the reflection layers bound at
// 3 / 4: the scene pass reads both layers, and each pre-pass layer reads the
// layer it peels behind (the empty layer for the first).
struct FrameViewSets {
    scene: PooledSet,
    layers: [PooledSet; 2],
}

impl FrameViewSets {
    const COUNT: usize = 3;

    fn alloc(pool: &SetPool, layout: vk::DescriptorSetLayout) -> RenderResult<Self> {
        let [scene, first, second] = pool.alloc_array::<{ Self::COUNT }>(layout)?;
        Ok(Self {
            scene,
            layers: [first, second],
        })
    }
}

// Set 0: view UBO (0), scene snapshot (1), main depth (2), the glass reflection
// layers (3, 4) and the snapshot sampler (5); then the atmosphere block (7),
// its transmittance and multiple-scattering tables (8, 9), aerial volume (10)
// and sampler (11). The view UBO is also vertex-visible.
fn view_set_bindings() -> [Binding; 11] {
    use vk::DescriptorType as T;
    let frag = vk::ShaderStageFlags::FRAGMENT;
    [
        (0, T::UNIFORM_BUFFER, vk::ShaderStageFlags::VERTEX | frag),
        (1, T::SAMPLED_IMAGE, frag),
        (2, T::SAMPLED_IMAGE, frag),
        (3, T::SAMPLED_IMAGE, frag),
        (4, T::SAMPLED_IMAGE, frag),
        (5, T::SAMPLER, frag),
        (7, T::UNIFORM_BUFFER, frag),
        (8, T::SAMPLED_IMAGE, frag),
        (9, T::SAMPLED_IMAGE, frag),
        (10, T::SAMPLED_IMAGE, frag),
        (11, T::SAMPLER, frag),
    ]
}

/// What the view sets' air bindings (7..11) name: the atmosphere's block, its
/// two tables and aerial volume in `layout`, and their sampler.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::vulkan) struct AirWire {
    pub(in crate::vulkan) block: vk::Buffer,
    pub(in crate::vulkan) transmittance: vk::ImageView,
    pub(in crate::vulkan) multiscatter: vk::ImageView,
    pub(in crate::vulkan) aerial: vk::ImageView,
    pub(in crate::vulkan) layout: vk::ImageLayout,
    pub(in crate::vulkan) sampler: vk::Sampler,
}

// Point a view set's air bindings at `air`.
fn write_view_set_air(device: &VkDevice, set: &PooledSet, air: AirWire) {
    SetWrites::new(set)
        .uniform_buffer(7, air.block, size_of::<AtmosphereParams>() as u64)
        .sampled_image_in(8, air.transmittance, air.layout)
        .sampled_image_in(9, air.multiscatter, air.layout)
        .sampled_image_in(10, air.aerial, air.layout)
        .sampler(11, air.sampler)
        .apply(device);
}

// What the air bindings hold in a world without an atmosphere, where the
// view's air flag is off and nothing reads them: a zeroed block, the empty
// layer for the tables and a one-texel volume.
struct AirStandIn {
    block: PooledBuffer,
    volume: GpuImage,
}

// Set 1: the record's params UBO (0), its planar target and sampler (1, 2), the
// oceans' displacement and slope arrays and sampler (3-5), and a sea's wake (6).
// Water's vertex stage reads the UBO and 3-6.
fn params_set_bindings() -> [Binding; 7] {
    use vk::DescriptorType as T;
    let frag = vk::ShaderStageFlags::FRAGMENT;
    let both = vk::ShaderStageFlags::VERTEX | frag;
    [
        (0, T::UNIFORM_BUFFER, both),
        (1, T::SAMPLED_IMAGE, frag),
        (2, T::SAMPLER, frag),
        (3, T::SAMPLED_IMAGE, both),
        (4, T::SAMPLED_IMAGE, both),
        (5, T::SAMPLER, both),
        (6, T::SAMPLED_IMAGE, both),
    ]
}

fn create_descriptor_pool(
    device: &VkDevice,
    frames: usize,
    records: usize,
) -> RenderResult<SetPool> {
    // One view set per frame per `FrameViewSets` slot.
    // One params set per record per frame slot.
    let v = u32::saturating_from(frames * FrameViewSets::COUNT);
    let r = u32::saturating_from(records * frames);
    let sizes = PoolSizes::default()
        .sets(&view_set_bindings(), v)
        .sets(&params_set_bindings(), r)
        .build();
    let info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(v + r)
        .pool_sizes(&sizes);
    device
        .create_descriptor_pool(&info)
        .map_err(|e| super::error::map_vk_result(e, "transparent descriptor pool"))
}

// The images one view set points at: the shared scene snapshot (binding 1),
// this frame's main depth (2) and the two reflection layers (3, 4).
#[derive(Clone, Copy)]
struct ViewSetImages {
    snapshot_view: vk::ImageView,
    depth_view: vk::ImageView,
    reflection: [vk::ImageView; 2],
}

// Write the view set's resolution-independent bindings once: the view UBO (0)
// and the snapshot's sampler (5).
fn write_view_set_statics(
    device: &VkDevice,
    set: &PooledSet,
    view_ubo: vk::Buffer,
    sampler: vk::Sampler,
) {
    SetWrites::new(set)
        .uniform_buffer(0, view_ubo, size_of::<TransparentView>() as u64)
        .sampler(5, sampler)
        .apply(device);
}

// Write the view set's images, which a resize replaces.
fn write_view_set_images(device: &VkDevice, set: &PooledSet, inputs: ViewSetImages) {
    SetWrites::new(set)
        .sampled_image(1, inputs.snapshot_view)
        .sampled_image(2, inputs.depth_view)
        .sampled_image(3, inputs.reflection[0])
        .sampled_image(4, inputs.reflection[1])
        .apply(device);
}

// What one params set points at: the uniform block at `offset` in `buffer`, the
// planar target (or the 1x1 stand-in) and its sampler, and the oceans' arrays
// and wake where the world has water.
#[derive(Clone, Copy)]
struct ParamsSetTargets {
    buffer: vk::Buffer,
    offset: u64,
    size: u64,
    planar_view: vk::ImageView,
    sampler: vk::Sampler,
    ocean: Option<OceanViews>,
}

fn write_params_set(device: &VkDevice, set: &PooledSet, t: ParamsSetTargets) {
    let writes = SetWrites::new(set)
        .buffer(
            0,
            vk::DescriptorType::UNIFORM_BUFFER,
            t.buffer,
            t.offset,
            t.size,
        )
        .sampled_image(1, t.planar_view)
        .sampler(2, t.sampler);
    let writes = match t.ocean {
        Some(o) => writes
            .sampled_image_in(3, o.displacement, vk::ImageLayout::GENERAL)
            .sampled_image_in(4, o.slopes, vk::ImageLayout::GENERAL)
            .sampler(5, o.sampler)
            .sampled_image_in(6, o.wake, vk::ImageLayout::GENERAL),
        None => writes,
    };
    writes.apply(device);
}

// Which attributes of the standard engine `Vertex` a transparent vertex stage
// fetches. Panes are pre-transformed into world space and water grids carry
// their frame in the wave sum, so neither reads anything but the position; a
// see-through mesh is local-space and shades off the stored normal.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::vulkan) enum TransparentVertexInput {
    Position,
    PositionAndNormal,
}

// Build one transparent pipeline: two-sided, no depth attachment (the fragments
// test occlusion themselves), alpha blended into the scene target.
pub(in crate::vulkan) fn create_transparent_pipeline(
    device: &VkDevice,
    layout: vk::PipelineLayout,
    vert_spv: &[u8],
    frag_spv: &[u8],
    vertex_input: TransparentVertexInput,
) -> RenderResult<OwnedPipeline> {
    let shaders = TransparentShaders {
        vert_spv,
        frag_spv,
        vertex_input,
    };
    transparent_pipeline(device, layout, shaders, TransparentOutput::Scene)
}

// Build one glass reflection pre-pass pipeline: the transparent pipeline's
// stages, overwriting a reflection layer and depth-tested (write test, writing) against
// the layer's depth attachment, so each layer keeps the nearest surface it
// accepts.
pub(in crate::vulkan) fn create_glass_reflection_pipeline(
    device: &VkDevice,
    layout: vk::PipelineLayout,
    vert_spv: &[u8],
    frag_spv: &[u8],
    vertex_input: TransparentVertexInput,
) -> RenderResult<OwnedPipeline> {
    let shaders = TransparentShaders {
        vert_spv,
        frag_spv,
        vertex_input,
    };
    transparent_pipeline(device, layout, shaders, TransparentOutput::ReflectionLayer)
}

// A transparent pipeline's two stages and the vertex attributes its vertex
// stage fetches.
#[derive(Clone, Copy)]
struct TransparentShaders<'a> {
    vert_spv: &'a [u8],
    frag_spv: &'a [u8],
    vertex_input: TransparentVertexInput,
}

// What a transparent pipeline draws into.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TransparentOutput {
    // Straight-alpha blended over the scene, with no depth attachment.
    Scene,
    // Overwriting a glass reflection layer, depth-tested against its attachment.
    ReflectionLayer,
}

fn transparent_pipeline(
    device: &VkDevice,
    layout: vk::PipelineLayout,
    shaders: TransparentShaders<'_>,
    output: TransparentOutput,
) -> RenderResult<OwnedPipeline> {
    let TransparentShaders {
        vert_spv,
        frag_spv,
        vertex_input,
    } = shaders;
    let binding = [vk::VertexInputBindingDescription {
        binding: 0,
        stride: u32::saturating_from(size_of::<Vertex>()),
        input_rate: vk::VertexInputRate::VERTEX,
    }];
    let attr = |location: u32, offset: u32| vk::VertexInputAttributeDescription {
        location,
        binding: 0,
        format: vk::Format::R32G32B32_SFLOAT,
        offset,
    };
    // Normal sits at byte 12 of `Vertex`, after the position.
    let attributes: &[vk::VertexInputAttributeDescription] = match vertex_input {
        TransparentVertexInput::Position => &[attr(0, 0)],
        TransparentVertexInput::PositionAndNormal => &[attr(0, 0), attr(1, 12)],
    };
    // The scene pass has no depth attachment (the fragment shader does the manual
    // occlusion test); a reflection layer keeps its nearest surface. Either
    // target is single-sample regardless of the main pass's MSAA.
    // The scene pass also max-blends the reactive mask when it carries one.
    let (targets, depth, formats): (&[Blend], Depth, PassFormats) = match output {
        TransparentOutput::Scene => (
            device.writer_targets().blends(),
            Depth::Off,
            device.writer_targets().formats(HDR_FORMAT),
        ),
        TransparentOutput::ReflectionLayer => {
            (&[Blend::Opaque; 2], Depth::write(), REFLECTION_FORMATS)
        }
    };
    GraphicsPipelineDesc {
        depth,
        vertex_bindings: &binding,
        vertex_attributes: attributes,
        ..GraphicsPipelineDesc::fullscreen(vert_spv, frag_spv, layout, formats, targets)
    }
    .build(device, "transparent")
}

// The Vulkan device handles the transparent build + rebuild need: the instance,
// logical + physical device, and the transient command pool + queue used for the
// one-shot snapshot layout transition.
#[derive(Clone, Copy)]
pub(in crate::vulkan) struct TransparentDeviceCtx<'a> {
    pub alloc: &'a DeviceAllocator,
    pub instance: &'a ash::Instance,
    pub device: &'a VkDevice,
    pub physical_device: vk::PhysicalDevice,
    pub command_pool: vk::CommandPool,
    pub queue: vk::Queue,
}

// The non-resource build config: the render dims + ring depth + MSAA sample
// count, the per-frame global descriptor set layout bound as set 2, and the
// hot-reload shader source toggle.
#[derive(Clone, Copy)]
pub(in crate::vulkan) struct TransparentBuildConfig {
    pub frames: usize,
    pub msaa_samples: vk::SampleCountFlags,
    pub width: u32,
    pub height: u32,
    // The per-frame global descriptor set layout (ViewUniforms, IBL cubes, probe
    // set). Bound as set 2 so the fragment shaders reflect the probe set / sky
    // prefilter cube; the pipeline layout must reference it even though the pass
    // reads only bindings 5, 7, 8, 10, 11, 17 and 19.
    pub global_set_layout: vk::DescriptorSetLayout,
    pub hot_reload: bool,
    // Per-axis divisor of the glass reflection pre-pass; 1 traces in place.
    pub reflection_divisor: u32,
}

// The post-SSR scene target and main-depth views per frame slot, and the linear
// sampler the snapshot and planar targets are read through.
#[derive(Clone, Copy)]
pub(in crate::vulkan) struct TransparentSceneTargets<'a> {
    pub depth_views: &'a [vk::ImageView],
    pub sampler: vk::Sampler,
}

// The world's transparent content, each record's planar slot (`None` keeps the
// probe cube), and the mirror target views; a slotless record binds the
// snapshot as a stand-in it never samples.
#[derive(Clone, Copy)]
pub(in crate::vulkan) struct TransparentContent<'a> {
    pub glass_panels: &'a [GlassPanel],
    pub glass_planar_slots: &'a [Option<usize>],
    pub water_surfaces: &'a [concinnity_engine::environment::water::WaterBody],
    pub water_planar_slots: &'a [Option<usize>],
    // The simulated oceans' arrays, `None` for a world with no water.
    pub ocean: Option<OceanViews>,
    pub planar_target_views: &'a [vk::ImageView],
    // Indices into the context's draw objects of every see-through material.
    // Empty when no material opted in; those meshes then render opaque.
    pub seethrough_mesh_indices: &'a [usize],
}

// RT reflection inputs, built whenever the device can trace so RT can be turned
// on later: the shared geometry, the initial handles (`None` when RT is off at
// launch), and the bindless layout for textured hit shading.
#[derive(Clone, Copy)]
pub(in crate::vulkan) struct TransparentRtSetup {
    pub rt_capable: bool,
    pub vertex_buffer: vk::Buffer,
    pub index_buffer: vk::Buffer,
    pub rt_inputs: Option<TransparentRtInputs>,
    pub bindless_set_layout: Option<vk::DescriptorSetLayout>,
}

// The shared static geometry the trace reads plus the initial acceleration-
// structure handles.
#[derive(Clone, Copy)]
struct TransparentRtGeometry {
    vertex_buffer: vk::Buffer,
    index_buffer: vk::Buffer,
    rt_inputs: Option<TransparentRtInputs>,
}

// What a producer module needs to build its pipelines and records: the shared
// pipeline layouts, the descriptor pool + params layout its
// records allocate from, the planar stand-in, the sampler, and the shader
// assembly inputs.
#[derive(Clone, Copy)]
pub(in crate::vulkan) struct ProducerCtx<'a> {
    pub alloc: &'a DeviceAllocator,
    pub env: &'a VkPipelineEnv,
    pub layouts: TransparentLayouts,
    pub pool: &'a SetPool,
    pub params_set_layout: vk::DescriptorSetLayout,
    // The resolution-independent 1x1 image a params set's planar binding holds
    // when its record samples no mirror.
    pub stand_in_view: vk::ImageView,
    pub planar_target_views: &'a [vk::ImageView],
    pub sampler: vk::Sampler,
    // The simulated oceans' arrays every record's set points at, `None` for a
    // world with no water.
    pub ocean: Option<OceanViews>,
    // Where records stage their static geometry.
    pub command_pool: vk::CommandPool,
    pub queue: vk::Queue,
    pub hot_reload: bool,
    // Ring depth, for the per-frame params copies of every record and of the
    // mesh producer.
    pub frames: usize,
    // The device's `minUniformBufferOffsetAlignment`, which the mesh producer's
    // per-mesh params blocks must be spaced by.
    pub ubo_offset_alignment: u64,
}

impl<'a> ProducerCtx<'a> {
    // The upload path a record's static geometry is staged through.
    pub(in crate::vulkan) fn gpu(&self) -> GpuUploadContext<'a> {
        GpuUploadContext {
            alloc: self.alloc,
            device: &self.env.device,
            command_pool: self.command_pool,
            queue: self.queue,
        }
    }

    // The descriptor plumbing for one record, resolving its planar slot to the
    // mirror target it samples (or the stand-in).
    pub(in crate::vulkan) fn record_descriptors(
        &self,
        planar_slot: Option<usize>,
    ) -> RecordDescriptors<'a> {
        RecordDescriptors {
            device: &self.env.device,
            frames: self.frames,
            pool: self.pool,
            params_set_layout: self.params_set_layout,
            planar_view: planar_slot
                .and_then(|s| self.planar_target_views.get(s).copied())
                .unwrap_or(self.stand_in_view),
            sampler: self.sampler,
            ocean: self.ocean,
        }
    }
}

// The resized post-SSR scene target + per-frame depth views a `rebuild` re-points
// into. `planar_target_views` are the resized per-distinct-plane mirror target
// views (the planar set is rebuilt just before this), re-pointed into each
// slotted record's binding 1.
#[derive(Clone, Copy)]
pub(in crate::vulkan) struct TransparentRebuildTargets<'a> {
    pub depth_views: &'a [vk::ImageView],
    pub planar_target_views: &'a [vk::ImageView],
    // Per-axis divisor of the glass reflection pre-pass; 1 traces in place.
    pub reflection_divisor: u32,
}

impl TransparentResources {
    // The record-holding producers, for the water hooks.
    pub(in crate::vulkan) fn producers(&self) -> &Producers {
        &self.producers
    }

    // The record-holding producers, mutably, for the hooks that rebase or
    // reshape the water.
    pub(in crate::vulkan) fn producers_mut(&mut self) -> &mut Producers {
        &mut self.producers
    }

    // Build the shared layouts, each live producer's pipelines + records, the
    // per-frame view ring and the scene snapshot. Called from `VkContext::new`
    // when the world declares any `GlassPanel` or `WaterSurface`.
    pub(in crate::vulkan) fn new(
        ctx: TransparentDeviceCtx<'_>,
        post: &VkPostDevice<'_>,
        config: TransparentBuildConfig,
        scene: TransparentSceneTargets<'_>,
        content: TransparentContent<'_>,
        rt_setup: TransparentRtSetup,
    ) -> RenderResult<Self> {
        let TransparentDeviceCtx {
            alloc,
            instance,
            device,
            physical_device,
            command_pool,
            queue,
        } = ctx;
        let TransparentBuildConfig {
            frames,
            msaa_samples,
            width,
            height,
            global_set_layout,
            hot_reload,
            reflection_divisor,
        } = config;
        let TransparentSceneTargets {
            depth_views,
            sampler,
        } = scene;
        let TransparentRtSetup {
            rt_capable,
            vertex_buffer,
            index_buffer,
            rt_inputs,
            bindless_set_layout,
        } = rt_setup;
        let view_set_layout = create_descriptor_set_layout(device, &view_set_bindings())?;
        let params_set_layout = create_descriptor_set_layout(device, &params_set_bindings())?;
        let set_layouts = [
            view_set_layout.handle(),
            params_set_layout.handle(),
            global_set_layout,
        ];
        let pipeline_layout = {
            let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
            device
                .create_pipeline_layout(&info)
                .map_err(|e| super::error::map_vk_result(e, "transparent pipeline layout"))?
        };

        // The shared RT layouts + descriptor ring, when the device is RT-capable. A
        // failure here leaves `rt` `None` and every producer keeps the probe /
        // planar path (mirrors DirectX's graceful fallback).
        let rt = if rt_capable {
            match build_transparent_rt(
                alloc,
                instance,
                device,
                physical_device,
                frames,
                RtSetLayouts {
                    view: view_set_layout.handle(),
                    params: params_set_layout.handle(),
                    global: global_set_layout,
                    bindless: bindless_set_layout,
                },
                TransparentRtGeometry {
                    vertex_buffer,
                    index_buffer,
                    rt_inputs,
                },
            ) {
                Ok(rt) => Some(rt),
                Err(e) => {
                    tracing::warn!(
                        "transparent RT setup failed ({e}); using the probe / planar path"
                    );
                    None
                }
            }
        } else {
            None
        };

        let snapshot = create_hdr_snapshot(alloc, device, command_pool, queue, width, height)?;

        // Per-frame view UBO ring (HOST_VISIBLE | HOST_COHERENT, mapped).
        let view_size = size_of::<TransparentView>() as u64;
        let mut view_ubos = Vec::with_capacity(frames);
        for _ in 0..frames {
            view_ubos.push(alloc.create_buffer(
                view_size,
                vk::BufferUsageFlags::UNIFORM_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?);
        }

        let records = content.glass_panels.len() + content.water_surfaces.len();
        let descriptor_pool = create_descriptor_pool(device, frames, records)?;
        let view_sets = (0..frames)
            .map(|_| FrameViewSets::alloc(&descriptor_pool, view_set_layout.handle()))
            .collect::<RenderResult<Vec<_>>>()?;
        let upload = GpuUploadContext {
            alloc,
            device,
            command_pool,
            queue,
        };
        let empty_layer = upload_texture(&upload, 1, 1, &[0u8; 4])?;
        let air_stand_in = AirStandIn {
            block: alloc.create_buffer(
                size_of::<AtmosphereParams>() as u64,
                vk::BufferUsageFlags::UNIFORM_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?,
            volume: upload_color_lut(&upload, 1, &[0u8; 4])?,
        };
        air_stand_in
            .block
            .write_val(0, &<AtmosphereParams as bytemuck::Zeroable>::zeroed());

        let env = VkPipelineEnv::new(device, msaa_samples);
        let producer_ctx = ProducerCtx {
            alloc,
            env: &env,
            layouts: transparent_layouts(&pipeline_layout, rt.as_ref()),
            pool: &descriptor_pool,
            params_set_layout: params_set_layout.handle(),
            stand_in_view: empty_layer.view,
            planar_target_views: content.planar_target_views,
            sampler,
            ocean: content.ocean,
            command_pool,
            queue,
            hot_reload,
            frames,
            // SAFETY: a property query on a live handle; it only reads.
            ubo_offset_alignment: unsafe {
                instance.get_physical_device_properties(physical_device)
            }
            .limits
            .min_uniform_buffer_offset_alignment,
        };
        let glass = if content.glass_panels.is_empty() {
            None
        } else {
            Some(super::glass::build_glass_producer(
                producer_ctx,
                content.glass_panels,
                content.glass_planar_slots,
            )?)
        };
        let water = if content.water_surfaces.is_empty() {
            None
        } else {
            Some(super::water::build_water_producer(
                producer_ctx,
                content.water_surfaces,
                content.water_planar_slots,
            )?)
        };

        // The see-through mesh producer, built when a material opts in and the RT
        // layouts exist. A compile failure is logged and the meshes stay opaque.
        let glass_mesh = match (
            content.seethrough_mesh_indices.is_empty(),
            producer_ctx.layouts.rt_flat,
        ) {
            (false, Some(flat_layout)) => match super::glass::build_glass_mesh_producer(
                producer_ctx,
                flat_layout,
                content.seethrough_mesh_indices,
            ) {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!(
                        "see-through glass mesh pipeline build failed ({e}); \
                             those meshes render opaque"
                    );
                    None
                }
            },
            _ => None,
        };

        let mut me = Self {
            pipeline_layout,
            _view_set_layout: view_set_layout,
            _params_set_layout: params_set_layout,
            view_ubos,
            view_sets,
            snapshot,
            producers: TransparentProducers { glass, water },
            glass_mesh,
            plan: Mutex::default(),
            rt,
            reflection: None,
            accumulate: None,
            reflection_divisor,
            wired_reflection: WireCache::new(frames),
            wired_air: WireCache::new(frames),
            air_stand_in,
            scene_sampler: sampler,
            empty_layer,
        };
        if me.glass_traces() {
            me.accumulate = Some(glass_reflection::build_pipeline(post)?);
        }
        me.reflection =
            me.build_reflection_layers(post, vk::Extent2D { width, height }, reflection_divisor)?;
        for (sets, ubo) in me.view_sets.iter().zip(&me.view_ubos) {
            for set in [&sets.scene, &sets.layers[0], &sets.layers[1]] {
                write_view_set_statics(device, set, ubo.buffer(), sampler);
            }
        }
        me.write_view_sets(device, depth_views);
        for frame in 0..frames {
            me.wire_air(device, frame, None);
        }
        Ok(me)
    }

    // Point frame slot `frame`'s view sets' air bindings at `air`, the
    // atmosphere's for this frame, or the stand-ins without one, when they
    // moved since that slot was last written. The slot's fence has passed.
    pub(in crate::vulkan) fn wire_air(
        &mut self,
        device: &VkDevice,
        frame: usize,
        air: Option<AirWire>,
    ) {
        let air = air.unwrap_or_else(|| AirWire {
            block: self.air_stand_in.block.buffer(),
            transmittance: self.empty_layer.view,
            multiscatter: self.empty_layer.view,
            aerial: self.air_stand_in.volume.view,
            layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            sampler: self.scene_sampler,
        });
        if !self.wired_air.changed(frame, air) {
            return;
        }
        if let Some(sets) = self.view_sets.get(frame) {
            for set in [&sets.scene, &sets.layers[0], &sets.layers[1]] {
                write_view_set_air(device, set, air);
            }
        }
    }

    // Whether a glass producer can trace.
    fn glass_traces(&self) -> bool {
        self.producers
            .glass
            .as_ref()
            .is_some_and(|p| p.pipelines.reflection_flat.is_some())
            || self.glass_mesh.is_some()
    }

    // The reduced reflection layers for a `render`-sized frame at `divisor`, or
    // `None` when glass traces in place: a divisor of 1, or no glass producer
    // that can trace.
    fn build_reflection_layers(
        &self,
        post: &VkPostDevice<'_>,
        render: vk::Extent2D,
        divisor: u32,
    ) -> RenderResult<Option<GlassReflectionLayers>> {
        if divisor <= 1 || self.accumulate.is_none() {
            return Ok(None);
        }
        GlassReflectionLayers::new(post, render, divisor).map(Some)
    }

    // The reduced glass reflection's accumulation, while it has one.
    pub(in crate::vulkan) fn glass_history(&mut self) -> Option<&mut GlassHistory<PostTarget>> {
        self.reflection.as_mut().map(|r| &mut r.history)
    }

    // Write the images of every frame's set-0 variants. The scene pass reads both
    // reflection layers (the snapshot stands in while there are none, which the
    // shaders never read then); the first pre-pass layer peels behind the empty
    // layer and the second behind the first.
    fn write_view_sets(&mut self, device: &VkDevice, depth_views: &[vk::ImageView]) {
        let wire = self.reflection_wire();
        for (i, sets) in self.view_sets.iter().enumerate() {
            let depth_view = depth_views[i.min(depth_views.len().saturating_sub(1))];
            self.write_frame_view_sets(device, sets, depth_view, wire);
        }
        for frame in 0..self.view_sets.len() {
            self.wired_reflection.changed(frame, wire);
        }
    }

    // The reflection images the view sets bind: the accumulations this frame
    // writes, which the scene pass reads, and the first of them, which the second
    // pre-pass layer peels behind.
    fn reflection_wire(&self) -> ReflectionWire {
        let empty = self.empty_layer.view;
        let current = self.reflection.as_ref().map(|r| r.history.current());
        match current {
            Some(Ok([first, second])) => ReflectionWire {
                scene: [first.view(), second.view()],
                first: first.view(),
            },
            _ => ReflectionWire {
                scene: [self.snapshot.view; 2],
                first: empty,
            },
        }
    }

    fn write_frame_view_sets(
        &self,
        device: &VkDevice,
        sets: &FrameViewSets,
        depth_view: vk::ImageView,
        wire: ReflectionWire,
    ) {
        let empty = self.empty_layer.view;
        let inputs = |reflection| ViewSetImages {
            snapshot_view: self.snapshot.view,
            depth_view,
            reflection,
        };
        write_view_set_images(device, &sets.scene, inputs(wire.scene));
        write_view_set_images(device, &sets.layers[0], inputs([empty; 2]));
        write_view_set_images(device, &sets.layers[1], inputs([wire.first, empty]));
    }

    // True when every live producer built its RT pipelines, so the RT choice is per
    // frame rather than per producer and the planar mirrors it skips are never
    // still needed.
    pub(in crate::vulkan) fn rt_pipelines_ready(&self) -> bool {
        self.rt.is_some() && self.producers.traces(false)
    }

    // The see-through meshes this pass was built over, or an empty slice when
    // the world declared none.
    pub(in crate::vulkan) fn seethrough_mesh_indices(&self) -> &[usize] {
        self.glass_mesh
            .as_ref()
            .map_or_default(|p| p.object_indices.as_slice())
    }

    // True when the see-through mesh pipelines are built, so the Layer 2 reroute
    // can engage as soon as RT is live. Independent of `rt.accel`, because the
    // init-time BLAS build has to exclude the meshes it will reroute before the
    // acceleration structure it gates on exists.
    pub(in crate::vulkan) fn mesh_pipelines_ready(&self) -> bool {
        self.glass_mesh.is_some()
    }

    // Every producer's pipelines from the sources `hot_reload` selects, each
    // with exactly the trace variants it has live, so a reload never changes
    // which variants the pass can pick.
    pub(in crate::vulkan) fn build_pipelines(
        &self,
        env: &VkPipelineEnv,
        hot_reload: bool,
    ) -> RenderResult<TransparentPipelines> {
        let layouts = transparent_layouts(&self.pipeline_layout, self.rt.as_ref());
        let glass = self
            .producers
            .glass
            .as_ref()
            .map(|p| {
                let trace = TraceBuild::matching(p.pipelines.shape.flat_rt.is_some());
                super::glass::build_glass_pipelines(env, layouts, trace, hot_reload)
            })
            .transpose()?;
        let water = self
            .producers
            .water
            .as_ref()
            .map(|p| {
                let traces = WaterTraces::matching(&p.pipelines);
                super::water::build_water_pipelines(env, layouts, traces, hot_reload)
            })
            .transpose()?;
        let glass_mesh = match (&self.glass_mesh, layouts.rt_flat) {
            (Some(_), Some(flat)) => Some(super::glass::build_glass_mesh_pipelines(
                env,
                flat,
                layouts.rt_textured,
                hot_reload,
            )?),
            _ => None,
        };
        Ok(TransparentPipelines {
            glass,
            water,
            glass_mesh,
        })
    }

    // Install pipelines `build_pipelines` made.
    pub(in crate::vulkan) fn swap_pipelines(&mut self, built: TransparentPipelines) {
        let TransparentPipelines {
            glass,
            water,
            glass_mesh,
        } = built;
        if let (Some(live), Some(p)) = (self.producers.glass.as_mut(), glass) {
            live.pipelines = p;
        }
        if let (Some(live), Some(p)) = (self.producers.water.as_mut(), water) {
            live.pipelines = p;
        }
        if let (Some(live), Some(p)) = (self.glass_mesh.as_mut(), glass_mesh) {
            live.pipelines = p;
        }
    }

    // True when every live producer built its textured pipeline. All or nothing:
    // the encoder binds one pipeline layout for the whole pass.
    fn rt_textured_ready(&self) -> bool {
        self.rt
            .as_ref()
            .is_some_and(|r| r.layout_textured.is_some())
            && self.producers.traces(true)
            && self
                .glass_mesh
                .as_ref()
                .is_none_or(|p| p.pipelines.shade_textured.is_some())
    }

    // Re-point this frame's transparent RT descriptor set at the live TLAS +
    // geometry handles. A no-op when the RT pipelines are absent. Called from
    // `VkContext::rt_dynamic_update` alongside the RT-reflection pass's re-point,
    // so the transparent traces sample the same per-frame acceleration structure.
    pub(in crate::vulkan) fn wire_rt_dynamic(
        &mut self,
        device: &VkDevice,
        frame_idx: usize,
        dynamic: TransparentRtDynamic,
    ) {
        if let Some(rt) = self.rt.as_mut() {
            rt.wire_dynamic(device, frame_idx, dynamic);
        }
    }

    // Forget what the transparent RT sets' acceleration-structure bindings point
    // at, so the next frame rewires them. A no-op when the RT pipelines are
    // absent.
    pub(in crate::vulkan) fn forget_rt_dynamic(&mut self) {
        if let Some(rt) = self.rt.as_mut() {
            rt.wired_accel.reset();
        }
    }

    // Re-point the transparent RT set's shared static verts + indices at new
    // buffers, after an asset hot-reload replaced the shared geometry buffers. A
    // no-op when the RT pipelines are absent.
    pub(in crate::vulkan) fn wire_rt_geometry(
        &self,
        device: &VkDevice,
        vertex_buffer: vk::Buffer,
        index_buffer: vk::Buffer,
    ) {
        if let Some(rt) = self.rt.as_ref() {
            rt.rewire_geometry(device, vertex_buffer, index_buffer);
        }
    }

    // True when a visible water surface holds a planar slot, so the mirror
    // re-render has a consumer this frame even while the trace is live. Water
    // takes the mirror over its own trace (see `water.hlsl`), so this is what
    // `planar_pass_needed` reads; glass is deliberately not counted.
    pub(in crate::vulkan) fn water_planar_slot_live(&self) -> bool {
        self.producers.water_planar_slot_live()
    }

    // True when any pane or water record is visible. Mesh visibility is asked
    // separately by `VkContext::transparent_enabled`.
    pub(in crate::vulkan) fn any_visible(&self) -> bool {
        self.producers.any_visible()
    }

    // The static producer a draw-order entry names. Mesh entries never reach
    // here: they resolve to a per-frame draw, not a record.
    fn producer(&self, kind: Producer) -> &TransparentProducer {
        self.producers
            .producer(kind)
            .expect("the draw order only names live static producers")
    }

    // Recreate the snapshot at new render dims and re-point every
    // view set's snapshot (1) and depth (2), after the resize rebuilt the targets.
    pub(in crate::vulkan) fn rebuild(
        &mut self,
        ctx: TransparentDeviceCtx<'_>,
        post: &VkPostDevice<'_>,
        render: vk::Extent2D,
        targets: TransparentRebuildTargets<'_>,
    ) -> RenderResult<()> {
        let TransparentDeviceCtx {
            alloc,
            device,
            command_pool,
            queue,
            ..
        } = ctx;
        let TransparentRebuildTargets {
            depth_views,
            planar_target_views,
            reflection_divisor,
        } = targets;
        let old = std::mem::replace(
            &mut self.snapshot,
            create_hdr_snapshot(
                alloc,
                device,
                command_pool,
                queue,
                render.width,
                render.height,
            )?,
        );
        drop(old);

        self.reflection = None;
        self.reflection = self.build_reflection_layers(post, render, reflection_divisor)?;
        self.reflection_divisor = reflection_divisor;
        self.write_view_sets(device, depth_views);

        // Re-point each slotted record's planar binding (binding 1) at its slot's
        // resized target. Slotless records and the mesh sets hold the
        // resolution-independent stand-in, which a resize leaves in place.
        for producer in [self.producers.glass.as_ref(), self.producers.water.as_ref()]
            .into_iter()
            .flatten()
        {
            for r in &producer.records {
                if let Some(&view) = r.planar_slot.and_then(|s| planar_target_views.get(s)) {
                    for set in &r.gpu.params_sets {
                        SetWrites::new(set).sampled_image(1, view).apply(device);
                    }
                }
            }
        }
        Ok(())
    }

    // Rebuild the glass reflection layers at `divisor` for a `width` x
    // `height` render. The replaced layers wait out the frames in flight on
    // their own; every view set naming them is rewritten per frame slot by
    // `rewire_reflection_views`.
    pub(in crate::vulkan) fn set_reflection_divisor(
        &mut self,
        post: &VkPostDevice<'_>,
        (width, height): (u32, u32),
        divisor: u32,
    ) -> RenderResult<()> {
        if divisor == self.reflection_divisor {
            return Ok(());
        }
        self.reflection =
            self.build_reflection_layers(post, vk::Extent2D { width, height }, divisor)?;
        self.reflection_divisor = divisor;
        Ok(())
    }

    // Rewrite frame slot `frame`'s view sets when the reflection layers this
    // frame writes are not the ones that slot last named. The slot's fence has passed.
    pub(in crate::vulkan) fn rewire_reflection_views(
        &mut self,
        device: &VkDevice,
        frame: usize,
        depth_view: vk::ImageView,
    ) {
        let wire = self.reflection_wire();
        if !self.wired_reflection.changed(frame, wire) {
            return;
        }
        if let Some(sets) = self.view_sets.get(frame) {
            self.write_frame_view_sets(device, sets, depth_view, wire);
        }
    }

    // Destroy every owned GPU resource.
    pub(in crate::vulkan) fn destroy(&mut self, device: &VkDevice) {
        if let Some(mut rt) = self.rt.take() {
            rt.destroy(device);
        }
        self.producers = TransparentProducers {
            glass: None,
            water: None,
        };
        self.glass_mesh = None;
        self.reflection = None;
        self.accumulate = None;
        self.empty_layer = GpuImage::null();
        self.air_stand_in.volume = GpuImage::null();
        self.view_ubos.clear();
        self.snapshot = GpuImage::null();
    }
}

impl VkContext {
    // Whether a material opts into see-through glass and the mesh pipelines built,
    // regardless of RT being live: the BLAS build must exclude these meshes before
    // the acceleration structure exists.
    pub(in crate::vulkan) fn seethrough_meshes_enabled(&self) -> bool {
        self.transparent
            .as_ref()
            .is_some_and(TransparentResources::mesh_pipelines_ready)
    }

    // Whether see-through meshes draw here this frame: pipelines built and the pass
    // can trace. Otherwise they render opaque in the main pass.
    pub(in crate::vulkan) fn mesh_glass_active(&self) -> bool {
        self.seethrough_meshes_enabled() && self.rt_transparent_active()
    }

    // Whether a see-through mesh is visible and its pipelines are built, whether
    // or not the pass can trace this frame. The graph's Transparent node takes
    // the mesh producer only when both hold, so a world whose glass is all
    // hidden or evicted does not schedule it.
    pub(in crate::vulkan) fn see_through_mesh_visible(&self) -> bool {
        self.seethrough_meshes_enabled()
            && self.transparent.as_ref().is_some_and(|t| {
                t.seethrough_mesh_indices().iter().any(|&i| {
                    self.state
                        .draw
                        .objects
                        .get(i)
                        .is_some_and(|o| o.visible && o.resident)
                })
            })
    }

    // Build this frame's see-through mesh draws and write their params. Each mesh
    // picks its LOD slice by camera distance exactly as the opaque passes do.
    fn collect_mesh_draws(
        &self,
        transparent: &TransparentResources,
        frame_idx: usize,
        cam: [f32; 3],
        draws: &mut Vec<GlassMeshDraw>,
    ) {
        let Some(producer) = transparent.glass_mesh.as_ref() else {
            return;
        };
        let count = producer.object_indices.len();
        let Some(ring) = producer.params_buffers.get(frame_idx) else {
            return;
        };
        let prefilter_mip_count = self.scene.prefilter_mip_count as f32;

        for (slot, &idx) in producer.object_indices.iter().enumerate() {
            let Some(obj) = self.state.draw.objects.get(idx) else {
                continue;
            };
            // The flag is re-read rather than trusted from the init list, so this
            // producer and the opaque-pass skip decide from the same live
            // predicate and cannot disagree about which meshes are rerouted.
            if !obj.visible || !obj.resident || obj.material.see_through == 0 {
                continue;
            }
            let last_model = self
                .state
                .see_through
                .last_model(DrawIndex::from_usize(idx), obj.model);
            let mesh = SeeThroughMesh::new(obj, last_model, cam, prefilter_mip_count);
            ring.write_val(
                usize::saturating_from(slot as u64 * producer.params_stride),
                &mesh.params,
            );
            draws.push(GlassMeshDraw {
                index_offset: u32::saturating_from(mesh.index_offset),
                index_count: u32::saturating_from(mesh.index_count),
                base_vertex: mesh.base_vertex,
                params_set: frame_idx * count + slot,
                center: mesh.center,
            });
        }
    }

    // Assemble the per-frame transparent view from the frame's jittered VP (the
    // matrix the main pass rasterized the depth buffer with, so a transparent
    // record's clip-space depth matches the stored main-depth) + camera position.
    // Mirrors `directx::graph_exec::build_transparent_view`.
    pub(in crate::vulkan) fn build_transparent_view(
        &self,
        vp: [[f32; 4]; 4],
        cam_pos: [f32; 3],
        time: f32,
    ) -> TransparentView {
        TransparentView::new(
            &self.pass_camera(vp, cam_pos, time),
            self.state.lights.uniforms(),
            &self.state.view.daylight,
        )
        .with_air(self.atmosphere.as_ref().is_some_and(|a| a.params.is_some()))
    }

    // Encode the transparent pass between `SsrResolve` and `TaaResolve`: snapshot
    // the scene for refraction, then draw every visible pane and surface
    // back-to-front. Leaves the scene SHADER_READ_ONLY and the depth an attachment.
    pub(in crate::vulkan) fn encode_transparent(
        &self,
        rec: &Recorder<'_>,
        frame_idx: usize,
        view: &TransparentView,
        // Holds the frame's RT reflection block, which the per-pixel trace shares
        // with the RT-reflection resolve, and what the reduced glass reflection
        // reprojects its history by; only consumed on the RT path.
        effects: &EffectBlocks,
        mask: ReactiveWrite,
    ) -> RenderResult<bool> {
        let Some(transparent) = self.transparent.as_ref() else {
            return Ok(false);
        };
        let rt_params = effects.rt.as_ref();
        let cam = [view.camera_pos[0], view.camera_pos[1], view.camera_pos[2]];

        // Trace per pixel when `rt_transparent_active`, the same predicate the graph
        // uses to skip planar mirrors. The textured variant also needs the bindless pool.
        let rt_live = self.rt_transparent_active();
        let textured =
            rt_live && self.cull.bindless_pipeline.is_some() && transparent.rt_textured_ready();

        // This frame's see-through mesh draws. Empty unless RT is live: the
        // per-pixel trace is the feature, and with RT off those meshes rasterize
        // opaque in the main pass instead.
        let mut plan = transparent
            .plan
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        plan.begin(rt_live, textured);
        if rt_live {
            self.collect_mesh_draws(transparent, frame_idx, cam, plan.meshes_mut());
        }
        plan.order_draws(&transparent.producers, |d| d.center, cam);
        if plan.order().is_empty() {
            return Ok(false);
        }
        let order = plan.order();
        let mesh_draws = plan.meshes();

        // The glass reflection pre-pass runs when RT is live, the reduced layers
        // exist, and a traced glass surface draws this frame.
        let reflection = match (
            &transparent.reflection,
            &transparent.accumulate,
            rt_params,
            &effects.reflection_denoise,
        ) {
            (Some(layers), Some(accumulate), Some(rt), Some(denoise))
                if plan.reflection_prepass(true) =>
            {
                Some(GlassReflectionFrame {
                    layers,
                    accumulate,
                    denoise,
                    origin: prepass_origin(rt),
                })
            }
            _ => None,
        };

        let extent = self.targets.render_extent;
        let scene = self.post_scene_image(frame_idx);
        let scene_image = scene.image;
        let snapshot = transparent.snapshot.image;

        // Upload this frame's view UBO.
        transparent
            .view_ubos
            .get(frame_idx)
            .ok_or_else(|| RenderError::Other("transparent: view_ubos index OOB".to_string()))?
            .write_val(0, view);

        // On the RT path, upload this frame's RtParams (sun + ray tunables) into the
        // shared RtParams ring: the plan's block, which `encode_rt_reflections`
        // binds too.
        if rt_live {
            let rt = transparent.rt.as_ref().ok_or_else(|| {
                RenderError::Other("transparent rt_live but rt pipelines missing".to_string())
            })?;
            let params = rt_params.ok_or_else(|| {
                RenderError::Other("transparent rt_live without an RT reflection block".to_string())
            })?;
            // Traced glass reads the reduced layers back only when the pre-pass
            // below fills them this frame; otherwise it traces in place.
            let params = glass_params(params, reflection.is_some());
            rt.params_buffers[frame_idx].write_val(0, &params);
        }

        // 1) Copy the scene into the refraction snapshot. The scene waits on its
        // last writer and readers; the snapshot's contents are replaced.
        rec.transition(&[
            Transition::color(scene_image, ImageUse::Sampled, ImageUse::TransferSrc),
            Transition::color(snapshot, ImageUse::Sampled, ImageUse::TransferDst).discarding(),
        ]);
        let region = vk::ImageCopy::default()
            .src_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .dst_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            });
        rec.copy_image(
            scene_image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            snapshot,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            std::slice::from_ref(&region),
        );

        // 2) Close the snapshot for the fragment read. The scene stays a copy
        // source until the pass opens it. Main depth is already sampled here:
        // the graph transitions it once for the whole decoration run.
        rec.transition(&[Transition::color(
            snapshot,
            ImageUse::TransferDst,
            ImageUse::Sampled,
        )]);

        // Every producer shares every set layout, so one pipeline layout binds the
        // view / global / RT sets for the whole pass and only the pipeline changes
        // across the draw loop.
        let layout = match (rt_live, transparent.rt.as_ref()) {
            (true, Some(r)) if textured => r
                .layout_textured
                .as_ref()
                .expect("textured implies a textured layout"),
            (true, Some(r)) => &r.layout_flat,
            _ => &transparent.pipeline_layout,
        };
        let frame = TransparentFrame {
            rec,
            frame_idx,
            layout,
            rt_live,
            textured,
            order,
            mesh_draws,
        };

        if let Some(reflection) = &reflection {
            self.encode_glass_reflection_layers(transparent, reflection, &frame)?;
        }

        // 3) The pass: load the scene color, draw each visible record
        // back-to-front, STORE. The negative-height viewport matches the main
        // pass so the manual depth test + refraction taps line up at pixel
        // coordinates.
        let pass = reactive_mask::WriterPass {
            scene,
            scene_from: ImageUse::TransferSrc,
            mask: self.targets.reactive_mask_images.get(frame_idx),
            write: mask,
            extent,
        };
        self.hw.device.writer_targets().render(rec, pass, |rec| {
            set_flipped_viewport(rec, extent, [0.0; 2]);
            self.bind_transparent_sets(
                transparent,
                &frame,
                &transparent.view_sets[frame_idx].scene,
            );
            let mut bound: Option<vk::Pipeline> = None;
            let mut bind = |pipeline: &OwnedPipeline| {
                if bound != Some(pipeline.handle()) {
                    rec.bind_pipeline(vk::PipelineBindPoint::GRAPHICS, pipeline);
                    bound = Some(pipeline.handle());
                }
            };
            let record_frame = producer::RecordFrame {
                rt_live,
                textured,
                daylight: &self.state.view.daylight,
            };
            for &(kind, i) in order {
                if kind == Producer::GlassMesh {
                    bind(
                        transparent
                            .glass_mesh
                            .as_ref()
                            .expect("the draw order only names live producers")
                            .pipeline(textured),
                    );
                    let drawn = self.draw_transparent_entry(transparent, &frame, kind, i, None);
                    self.content.transparent_draw(false, drawn);
                    continue;
                }
                let p = transparent.producer(kind);
                let index_count = p.records.get(i).map_or(0, |r| r.gpu.index_count);
                for draw in p
                    .record_draws(i, record_frame, index_count)
                    .into_iter()
                    .flatten()
                {
                    bind(draw.pipeline);
                    let drawn = self.draw_transparent_entry(
                        transparent,
                        &frame,
                        kind,
                        i,
                        Some(draw.indices),
                    );
                    self.content
                        .transparent_draw(kind == Producer::Water, drawn);
                }
            }
        });

        Ok(true)
    }

    // Draw the traced glass into the two reduced reflection layers: each layer
    // clears the shared targets, draws every glass surface behind the layer bound
    // at set-0 binding 3, keeping the nearest, and accumulates over frames before
    // the next peels behind it. Water traces in place and is skipped.
    fn encode_glass_reflection_layers(
        &self,
        transparent: &TransparentResources,
        reflection: &GlassReflectionFrame<'_>,
        frame: &TransparentFrame<'_>,
    ) -> RenderResult<()> {
        let layers = reflection.layers;
        let colors = [&layers.layer, &layers.hits];
        let clear = vk::ClearValue {
            color: vk::ClearColorValue { float32: [0.0; 4] },
        };
        let post = self.post_device(frame.frame_idx);
        for layer in 0..GLASS_LAYERS {
            let [reflection_in, hits_in] = colors.map(|c| {
                Transition::color(c.image, ImageUse::Sampled, ImageUse::ColorAttachment)
                    .discarding()
            });
            frame.rec.transition(&[
                reflection_in,
                hits_in,
                Transition::depth(
                    layers.depth.image,
                    ImageUse::DepthAttachment,
                    ImageUse::DepthAttachment,
                )
                .discarding(),
            ]);
            frame.rec.begin_rendering(&RenderTargets {
                area: vk::Rect2D::default().extent(layers.extent),
                colors: ColorAttachments::new(colors.map(|c| Attachment::cleared(c.view, clear))),
                depth: Some(Attachment {
                    store: false,
                    ..Attachment::cleared(layers.depth.view, depth::CLEAR_VALUE)
                }),
            });
            set_flipped_viewport(frame.rec, layers.extent, reflection.origin);
            self.bind_transparent_sets(
                transparent,
                frame,
                &transparent.view_sets[frame.frame_idx].layers[layer],
            );
            for &(kind, i) in frame.order {
                let pipeline = match kind {
                    Producer::GlassMesh => transparent
                        .glass_mesh
                        .as_ref()
                        .map(|m| m.reflection_pipeline(frame.textured)),
                    _ => transparent
                        .producer(kind)
                        .reflection_pipeline(frame.textured),
                };
                let Some(pipeline) = pipeline else {
                    continue;
                };
                frame
                    .rec
                    .bind_pipeline(vk::PipelineBindPoint::GRAPHICS, pipeline);
                self.draw_transparent_entry(transparent, frame, kind, i, None);
            }
            frame.rec.end_rendering();
            let to_read = colors
                .map(|c| Transition::color(c.image, ImageUse::ColorAttachment, ImageUse::Sampled));
            frame.rec.transition(&to_read);
            layers.history.encode(
                &post,
                frame.rec,
                reflection.accumulate,
                layer,
                &GlassLayerInputs {
                    reflection: layers.layer.view,
                    hits: layers.hits.view,
                    params: reflection.denoise,
                },
            )?;
        }
        Ok(())
    }

    // Bind the sets every transparent draw shares: `view_set` at 0, the frame's
    // global set at 2, and while RT is live the RT geometry at 3 and (textured)
    // the bindless pool at 4.
    fn bind_transparent_sets(
        &self,
        transparent: &TransparentResources,
        frame: &TransparentFrame<'_>,
        view_set: &PooledSet,
    ) {
        let bind = |index: u32, set: &PooledSet| {
            frame.rec.bind_descriptor_sets(
                vk::PipelineBindPoint::GRAPHICS,
                frame.layout,
                index,
                [set],
                &[],
            );
        };
        bind(0, view_set);
        // The per-frame global set (set 2): the fragment shaders reflect its probe
        // set / cube array (bindings 7 / 8) + sky prefilter cube (binding 5).
        bind(2, &self.descriptors.global_sets[frame.frame_idx]);
        if frame.rt_live {
            let r = transparent
                .rt
                .as_ref()
                .expect("rt_live implies the RT pipelines");
            // set 3: this frame's RT geometry (TLAS + geom table + the static +
            // skinned vertex/index buffers).
            bind(3, &r.sets[frame.frame_idx]);
            if frame.textured {
                // set 4: the bindless albedo/normal pool for textured hit shading
                // (the same set the main bindless pass binds).
                bind(4, &self.cull.bindless_sets[frame.frame_idx]);
            }
        }
    }

    // Bind one draw-order entry's params set and geometry and draw it under the
    // bound pipeline. A mesh draws its DrawObject slice of the shared scene
    // buffers; a pane or water surface draws its record's own pair, `indices`
    // of it or all of it. Returns the indices drawn.
    fn draw_transparent_entry(
        &self,
        transparent: &TransparentResources,
        frame: &TransparentFrame<'_>,
        kind: Producer,
        i: usize,
        indices: Option<std::ops::Range<u32>>,
    ) -> u32 {
        let rec = frame.rec;
        let index_count;
        if kind == Producer::GlassMesh {
            let Some(meshes) = transparent.glass_mesh.as_ref() else {
                return 0;
            };
            let d = &frame.mesh_draws[i];
            // The mesh's params set matches set 1 of `frame.layout`.
            rec.bind_descriptor_sets(
                vk::PipelineBindPoint::GRAPHICS,
                frame.layout,
                1,
                [&meshes.params_sets[d.params_set]],
                &[],
            );
            let vertex_buffer = self.geometry.vertex_buffer.buffer();
            rec.bind_vertex_buffers(0, &[vertex_buffer], &[0]);
            rec.bind_index_buffer(
                self.geometry.index_buffer.buffer(),
                0,
                vk::IndexType::UINT32,
            );
            rec.draw_indexed(d.index_count, 1, d.index_offset, d.base_vertex, 0);
            index_count = d.index_count;
        } else {
            let r = &transparent.producer(kind).records[i];
            // The record's per-frame params set matches set 1 of `frame.layout`.
            rec.bind_descriptor_sets(
                vk::PipelineBindPoint::GRAPHICS,
                frame.layout,
                1,
                [&r.gpu.params_sets[frame.frame_idx]],
                &[],
            );
            let vertex_buffer = r.gpu.vertex_buffer.buffer();
            rec.bind_vertex_buffers(0, &[vertex_buffer], &[0]);
            rec.bind_index_buffer(r.gpu.index_buffer.buffer(), 0, vk::IndexType::UINT16);
            let indices = indices.unwrap_or(0..r.gpu.index_count);
            index_count = indices.end - indices.start;
            rec.draw_indexed(index_count, 1, indices.start, 0, 0);
        }
        self.inc_draw_calls(1);
        index_count
    }
}

// What the glass reflection pre-pass runs with, on a frame it runs.
struct GlassReflectionFrame<'a> {
    layers: &'a GlassReflectionLayers,
    accumulate: &'a PostPipeline,
    denoise: &'a ReflectionDenoiseParams,
    // Where the layers' viewport sits (`prepass_origin`).
    origin: [f32; 2],
}

// One frame's transparent recording state, shared by the reflection pre-pass
// and the scene pass.
struct TransparentFrame<'a> {
    rec: &'a Recorder<'a>,
    frame_idx: usize,
    layout: &'a OwnedPipelineLayout,
    rt_live: bool,
    textured: bool,
    order: &'a [(Producer, usize)],
    mesh_draws: &'a [GlassMeshDraw],
}

// Set the negative-height viewport the main pass rasterizes with over `extent`,
// so the fragment positions and the manual depth test line up at pixel
// coordinates, moved to `origin`, plus a scissor over the whole `extent`.
fn set_flipped_viewport(rec: &Recorder<'_>, extent: vk::Extent2D, origin: [f32; 2]) {
    let vp = vk::Viewport {
        x: origin[0],
        y: origin[1] + extent.height as f32,
        width: extent.width as f32,
        height: -(extent.height as f32),
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let scissor = vk::Rect2D::default().extent(extent);
    rec.set_viewport(&vp);
    rec.set_scissor(&scissor);
}
