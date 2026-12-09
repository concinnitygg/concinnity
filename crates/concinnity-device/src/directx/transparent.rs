//! The engine's `PassId::Transparent` slot on the D3D12 backend: one pass, drawn
//! after the SSR resolve and before TAA, with three producers -- glass panes
//! (`glass.rs`), water surfaces (`water.rs`), and see-through glass meshes
//! (`glass.rs` as well, since a mesh is the same material family as a pane). The
//! pass snapshots the pre-transparent scene, orders every record of every
//! producer back-to-front by camera distance, and draws them into the post-SSR
//! scene target with straight-alpha blending.
//!
//! The pane and water producers contribute records built once at init; a water
//! record's params are rewritten each frame as its waves move. The mesh
//! producer cannot: a see-through mesh draws from the SHARED scene vertex / index
//! buffers at the offsets its `DrawObject` carries, and both those offsets (LOD
//! picks per frame) and its params (model matrix, material tint) change at
//! runtime. So it owns only its pipelines plus a per-frame params ring, and the
//! encoder rebuilds its draw list each frame.
//!
//! One pass rather than one per producer, mirroring the Metal backend: the scene
//! snapshot the refraction taps is a full render-resolution HDR image and a copy
//! of it every frame, so a second one would be pure waste; and a single ordering
//! over both producers is what puts a pane standing in a pool on the correct side
//! of the water.
//!
//! The producers also share their root signatures, because `glass.hlsl`,
//! `water.hlsl` and `glass_mesh.hlsl` declare the same registers on purpose.
//! There are two: the base signature (probe / planar reflection) and the RT
//! one, which adds the ray-tracing SRVs at t4..t12. Both bind the probe set at
//! t20..t22, clear of those SRVs. Which one runs is a per-frame choice, not a
//! per-producer one -- see `DxContext::rt_transparent_active`.
//!
//! The shaders are the shared `shaders/glass.hlsl`, `shaders/glass_mesh.hlsl`
//! and `shaders/water.hlsl`, compiled through `builtin_shaders`; the ray-traced
//! fragments need shader model 6.5 for their inline ray query, the base pairs
//! 6.0. The mesh producer is ray-traced only -- the per-pixel trace is what
//! makes it see-through rather than the opaque reflective glass the main pass
//! draws -- so it runs only under the RT root signature and is inert while RT
//! is off.

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::components::GlassPanel;
use concinnity_engine::gfx::mesh_payload::Vertex;
use concinnity_engine::gfx::render_types::{DrawIndex, ReflectionDenoiseParams, RtParams};
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::depth::DEPTH_CLEAR;
use concinnity_engine::render::environment::atmosphere::AtmosphereParams;
use concinnity_engine::render::frame::plan::EffectBlocks;
use concinnity_engine::render::post::device::PostExtent;
use concinnity_engine::render::post::glass_reflection::{self, GlassHistory, GlassLayerInputs};
use concinnity_engine::render::post::trace_block::{glass_params, prepass_origin};
use concinnity_engine::render::temporal::reactive_mask::ReactiveWrite;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::allocator::{DeviceAllocator, PooledBuffer};
use super::com;
use crate::directx::context::{DxContext, align256, dump_on_err};
use crate::directx::descriptor_slot::{DescriptorTables, SrvSlot};
use crate::directx::error::map_hresult;
use crate::directx::init::heap_layout::GLASS_REFLECTION_TARGETS;
use crate::directx::pipeline::main_input_layout;
use crate::directx::pipeline_env::DxPipelineEnv;
use crate::directx::post::descriptors::{PostDescriptors, PostSrvRun};
use crate::directx::post::post_device::{DxPostDevice, PostPipeline, PostTarget};
use crate::directx::pso::{Blend, Depth, GraphicsPso, Raster};
use crate::directx::root_sig::{Range, RootSig, SamplerState, Visibility};
use crate::directx::texture::{
    HDR_FORMAT, create_hdr_resolve_target, create_main_depth_texture, create_rt_target,
    transition_barrier, upload_buffer, write_format_rtv,
};

// RtParams push size, shared with the RT-reflection resolve.
const RT_PARAMS_UBO_SIZE: u64 = size_of::<RtParams>() as u64;

// `TransparentView` (the per-frame view cbuffer) is a GPU-free layout struct
// that lives in `core::render`; re-export it so the encode path and the
// graph's view builder can keep naming it through this module.
use concinnity_engine::render::transparent::producer::{
    self, TraceBuild, TransparentProducers, WaterParamsSink,
};
use concinnity_engine::render::transparent::{SeeThroughMesh, TransparentFramePlan};
pub(in crate::directx) use concinnity_engine::render::uniforms::TransparentView;
use concinnity_engine::render::uniforms::{GlassMeshParams, WaterParams};
use std::sync::Mutex;

pub(in crate::directx) use concinnity_engine::render::transparent::Producer;

// One drawable record's GPU state: a static world-space (glass) or
// origin-centered grid (water) VB + IB plus a per-record uniform CBV. Built
// once at init; only a water record's params change afterwards, rewritten into
// the frame slot's block each frame.
pub(in crate::directx) struct RecordBuffers {
    #[expect(
        dead_code,
        reason = "held to keep the GPU memory alive; the encoder binds through vertex_buffer_view"
    )]
    vertex_buffer: PooledBuffer,
    vertex_buffer_view: D3D12_VERTEX_BUFFER_VIEW,
    #[expect(
        dead_code,
        reason = "held to keep the GPU memory alive; the encoder binds through index_buffer_view"
    )]
    index_buffer: PooledBuffer,
    index_buffer_view: D3D12_INDEX_BUFFER_VIEW,
    index_count: u32,
    // One 256-aligned params block per frame slot, persistently mapped, so a
    // record whose params move (a water surface's waves) writes this frame's
    // block while the GPU may still read the previous one.
    #[expect(
        dead_code,
        reason = "held to keep the GPU memory alive; the encoder binds through params_cbuffer_gva"
    )]
    params_cbuffer: PooledBuffer,
    params_cbuffer_gva: u64,
    params_ptr: *mut u8,
    params_block: u64,
    frames: usize,
}

pub(in crate::directx) type TransparentRecord = producer::TransparentRecord<RecordBuffers>;
pub(in crate::directx) type Producers = TransparentProducers<ID3D12PipelineState, RecordBuffers>;
pub(in crate::directx) type TransparentProducer =
    producer::TransparentProducer<ID3D12PipelineState, RecordBuffers>;
pub(in crate::directx) type ShapePsos = producer::ShapePipelines<ID3D12PipelineState>;
pub(in crate::directx) type ProducerPipelines = producer::ProducerPipelines<ID3D12PipelineState>;

// Upload one record's static geometry and its params into every frame slot's
// block of its CBV buffer, which stays persistently mapped for the producers
// whose params move.
pub(in crate::directx) fn upload_record(
    alloc: &DeviceAllocator,
    upload: RecordUpload<'_>,
) -> RenderResult<TransparentRecord> {
    Ok(TransparentRecord {
        gpu: RecordBuffers::upload(alloc, &upload)?,
        visible: upload.visible,
        center: upload.center,
        planar_slot: upload.planar_slot,
    })
}

// The geometry, uniform payload and per-record state one producer hands over for
// a `TransparentRecord`. Keeps the buffer uploads in one place instead of once
// per producer.
#[derive(Clone, Copy)]
pub(in crate::directx) struct RecordUpload<'a> {
    pub vertices: &'a [Vertex],
    pub indices: &'a [u16],
    pub params: &'a [u8],
    pub visible: bool,
    pub center: [f32; 3],
    pub planar_slot: Option<usize>,
}

impl RecordBuffers {
    fn upload(alloc: &DeviceAllocator, upload: &RecordUpload<'_>) -> RenderResult<Self> {
        let vbytes = bytemuck::cast_slice(upload.vertices);
        let ibytes = bytemuck::cast_slice(upload.indices);
        let vertex_buffer = upload_buffer(
            alloc,
            vbytes,
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
        )?;
        let index_buffer = upload_buffer(alloc, ibytes, D3D12_RESOURCE_STATE_INDEX_BUFFER)?;
        let vertex_buffer_view = D3D12_VERTEX_BUFFER_VIEW {
            BufferLocation: com::gpu_va(&vertex_buffer),
            SizeInBytes: u32::saturating_from(vbytes.len()),
            StrideInBytes: u32::saturating_from(size_of::<Vertex>()),
        };
        let index_buffer_view = D3D12_INDEX_BUFFER_VIEW {
            BufferLocation: com::gpu_va(&index_buffer),
            SizeInBytes: u32::saturating_from(ibytes.len()),
            Format: DXGI_FORMAT_R16_UINT,
        };

        let frames = alloc.frames_in_flight().max(1);
        let params_block = align256(upload.params.len() as u64);
        let params_cbuffer = alloc.alloc_buffer(
            params_block * frames as u64,
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )?;
        let mut p = std::ptr::null_mut::<std::ffi::c_void>();
        // SAFETY: the resource is a live CPU-visible buffer, and the out-parameter is a live local
        // that receives the mapping.
        unsafe { params_cbuffer.Map(0, None, Some(&raw mut p)) }
            .map_err(|e| map_hresult(e.code(), "map transparent params cb"))?;
        let params_ptr = p.cast::<u8>();
        for frame in 0..frames {
            // SAFETY: the mapping covers an UPLOAD-heap buffer created to hold one block per
            // frame slot, so `frame`'s block starts inside it.
            let block = unsafe { params_ptr.add(frame * usize::saturating_from(params_block)) };
            // SAFETY: `frame`'s block holds the payload, and the source is a separate allocation,
            // so the ranges cannot overlap. Persistently mapped, never unmapped.
            unsafe {
                std::ptr::copy_nonoverlapping(upload.params.as_ptr(), block, upload.params.len());
            }
        }
        let params_cbuffer_gva = com::gpu_va(&params_cbuffer);

        Ok(Self {
            vertex_buffer,
            vertex_buffer_view,
            index_buffer,
            index_buffer_view,
            index_count: u32::saturating_from(upload.indices.len()),
            params_cbuffer,
            params_cbuffer_gva,
            params_ptr,
            params_block,
            frames,
        })
    }

    // The GPU address of the params block for frame slot `frame_idx`.
    fn params_gva(&self, frame_idx: usize) -> u64 {
        self.params_cbuffer_gva + (frame_idx % self.frames) as u64 * self.params_block
    }
}

// A water record's params, which only the water producer writes: its records
// were uploaded from a `WaterParams`, so each block holds exactly one.
impl WaterParamsSink for RecordBuffers {
    fn write_water_params(&self, frame_idx: usize, params: &WaterParams) {
        let bytes = bytemuck::bytes_of(params);
        let offset = (frame_idx % self.frames) * usize::saturating_from(self.params_block);
        // SAFETY: `offset` is `frame_idx`'s block of the persistent mapping, which holds one
        // block per frame slot.
        let block = unsafe { self.params_ptr.add(offset) };
        // SAFETY: this water record's upload sized the block (256-aligned) for one `WaterParams`,
        // and the source is a separate live value, so the ranges cannot overlap.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), block, bytes.len()) };
    }
}

// Every producer's PSOs, rebuilt together on a shader reload.
pub(in crate::directx) struct TransparentPipelines {
    glass: Option<ProducerPipelines>,
    water: Option<ProducerPipelines>,
    glass_mesh: Option<TracedGlassPsos>,
}

// A traced glass producer's PSOs: the shading pair and the reflection
// pre-pass pair.
pub(in crate::directx) struct TracedGlassPsos {
    pub shade_flat: ID3D12PipelineState,
    pub shade_textured: ID3D12PipelineState,
    pub reflection_flat: ID3D12PipelineState,
    pub reflection_textured: ID3D12PipelineState,
}

// The see-through glass mesh producer, ray-traced only and inert while RT is
// off. Its meshes draw from the shared scene buffers with per-frame offsets and
// params, so `collect_mesh_draws` rebuilds the list every frame.
pub(in crate::directx) struct GlassMeshProducer {
    // The shading and reflection pre-pass pairs, flat and textured.
    psos: TracedGlassPsos,
    // Indices into `DxContext::draw.objects` of every see-through mesh,
    // precomputed at init so the per-frame collect does not rescan all objects.
    // The objects stay IN `draw.objects` -- a slot is a key into the cull /
    // prev-model / RT parallel arrays -- this only marks which to reroute.
    object_indices: Vec<usize>,
    // Per-frame params ring: one 256-aligned `GlassMeshParams` block per mesh per
    // frame slot, persistently mapped. Sized at init from `object_indices`, which
    // never grows (a material edit can only flip an existing slot's flag).
    params_ring: Vec<PooledBuffer>,
    params_ptrs: Vec<*mut u8>,
}

// One see-through mesh's draw for this frame: the shared-buffer slice its
// `DrawObject` resolved to, the GPU address of its params block in this frame's
// ring, and its world-space center for the back-to-front sort.
struct GlassMeshDraw {
    index_offset: u32,
    index_count: u32,
    base_vertex: i32,
    params_gva: u64,
    center: [f32; 3],
}

impl GlassMeshProducer {
    // Allocate the per-frame params ring (one 256-aligned block per mesh per
    // frame slot, persistently mapped) and take ownership of the pipelines.
    pub(in crate::directx) fn new(
        alloc: &DeviceAllocator,
        psos: TracedGlassPsos,
        object_indices: Vec<usize>,
    ) -> RenderResult<Self> {
        let block = align256(size_of::<GlassMeshParams>() as u64);
        let ring_size = block * object_indices.len().max(1) as u64;
        let frames = alloc.frames_in_flight();
        let mut params_ring: Vec<PooledBuffer> = Vec::with_capacity(frames);
        let mut params_ptrs: Vec<*mut u8> = Vec::with_capacity(frames);
        for _ in 0..frames {
            let buf = alloc.alloc_buffer(
                ring_size,
                D3D12_HEAP_TYPE_UPLOAD,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            )?;
            let mut ptr = std::ptr::null_mut::<std::ffi::c_void>();
            // SAFETY: the resource is a live CPU-visible buffer, and the out-parameter is a live
            // local that receives the mapping.
            unsafe { buf.Map(0, None, Some(&raw mut ptr)) }
                .map_err(|e| map_hresult(e.code(), "map glass mesh params ring"))?;
            params_ptrs.push(ptr.cast::<u8>());
            params_ring.push(buf);
        }
        Ok(Self {
            psos,
            object_indices,
            params_ring,
            params_ptrs,
        })
    }

    // Pick the frame's pipeline; the mesh producer always holds both variants.
    fn pipeline(&self, textured: bool) -> &ID3D12PipelineState {
        if textured {
            &self.psos.shade_textured
        } else {
            &self.psos.shade_flat
        }
    }

    // The reflection pre-pass PSO, under the same gate as `pipeline`.
    fn reflection_pipeline(&self, textured: bool) -> &ID3D12PipelineState {
        if textured {
            &self.psos.reflection_textured
        } else {
            &self.psos.reflection_flat
        }
    }
}

// The transparent pass, when the world declares panes, water or see-through
// material: both root signatures, the view and RtParams rings, the scene
// snapshot, and each live producer.
pub(in crate::directx) struct TransparentResources {
    root_sig: ID3D12RootSignature,
    producers: TransparentProducers<ID3D12PipelineState, RecordBuffers>,
    glass_mesh: Option<GlassMeshProducer>,
    // This frame's plan, reused frame to frame. Locked once by the encoder.
    plan: Mutex<TransparentFramePlan<GlassMeshDraw>>,

    // Per-frame view UBO (single 256-byte block), persistently mapped.
    view_ubo_resources: Vec<PooledBuffer>,
    view_ubo_ptrs: Vec<*mut u8>,

    // Pre-transparent scene snapshot. `encode_transparent` copies the scene
    // target into this each frame before the draws so refraction reads a stable
    // copy instead of the attachment being written.
    scene_copy: ID3D12Resource,
    scene_copy_srv_cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
    scene_copy_srv_gpu: SrvSlot,
    // Main-depth SRV (shared with the decal pass); bound at t1 for the manual
    // occlusion test.
    depth_srv_gpu: SrvSlot,

    // RT state, present only with DXR and every RT pipeline compiled: one root
    // signature for both producers' flat and textured PSOs, chosen per frame.
    rt_root_sig: Option<ID3D12RootSignature>,
    rt_params_ubo_resources: Vec<PooledBuffer>,
    rt_params_ubo_ptrs: Vec<*mut u8>,

    // The glass reflection pre-pass: its fixed render-target slots, the
    // windows over its layers, the reduced layers while the trace divisor is
    // above 1, and that divisor, kept so a resize rebuilds the layers at the
    // same one.
    reflection_slots: GlassReflectionSlots,
    reflection_windows: GlassReflectionWindows,
    reflection: Option<GlassReflectionLayers>,
    reflection_divisor: u32,
    // Accumulates those layers over frames. `Some` only when glass can trace.
    pub(in crate::directx) accumulate: Option<PostPipeline>,

    // The null table of four the air's root table holds in a world without an
    // atmosphere, where the view's air flag is off and nothing reads it.
    air_stand_in: AirStandIn,
}

// A zeroed atmosphere block, and four null views in the air table's shapes:
// three 2D tables and a volume.
struct AirStandIn {
    block: PooledBuffer,
    _run: PostSrvRun,
    table: SrvSlot,
}

impl AirStandIn {
    fn new(
        device: &ID3D12Device,
        alloc: &DeviceAllocator,
        post: &PostDescriptors,
    ) -> RenderResult<Self> {
        let size = align256(size_of::<AtmosphereParams>() as u64);
        let block = alloc.alloc_buffer(
            size,
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )?;
        let mut ptr = std::ptr::null_mut::<std::ffi::c_void>();
        // SAFETY: the resource is a live CPU-visible buffer, and the out-parameter is a live
        // local that receives the mapping.
        unsafe { block.Map(0, None, Some(&raw mut ptr)) }
            .map_err(|e| map_hresult(e.code(), "map air stand-in block"))?;
        // SAFETY: the mapping covers the buffer's `size` bytes, which nothing else writes.
        unsafe { std::ptr::write_bytes(ptr.cast::<u8>(), 0, usize::saturating_from(size)) };
        let run = post.allocate_srv_run(4)?;
        let table = run
            .gpu(0)
            .ok_or_else(|| RenderError::Other("air stand-in past its descriptor run".into()))?;
        let view = |dimension, anonymous| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            ViewDimension: dimension,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: anonymous,
        };
        let flat = view(
            D3D12_SRV_DIMENSION_TEXTURE2D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MipLevels: 1,
                    ..Default::default()
                },
            },
        );
        let volume = view(
            D3D12_SRV_DIMENSION_TEXTURE3D,
            D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_SRV {
                    MipLevels: 1,
                    ..Default::default()
                },
            },
        );
        for (i, desc) in [flat, flat, flat, volume].iter().enumerate() {
            let Some(cpu) = run.cpu(i) else {
                continue;
            };
            // SAFETY: the view descriptor is live for the call, a null resource makes a null
            // view, and the destination handle addresses a slot of the run this context reserved.
            unsafe { device.CreateShaderResourceView(None, Some(std::ptr::from_ref(desc)), cpu) };
        }
        Ok(Self {
            block,
            _run: run,
            table,
        })
    }
}

// The mapped ring pointers stay alive with their buffers and are written on
// the render thread only.
// SAFETY: sharing `&TransparentResources` hands out the pointer values but no way to dereference
// them; every write goes through a `&mut self` method on the context.
unsafe impl Sync for TransparentResources {}

// Root-signature layout (binds 1:1 with the `CN_BACKEND_DIRECTX` declarations
// in glass.hlsl and water.hlsl, which are deliberately identical):
//   [0] root CBV   TransparentView (per-frame)
//   [1] root CBV   GlassParams / WaterParams (per-record)
//   [2] table   scene-copy SRV  (Texture2D<float4>)
//   [3] table   scene depth SRV (Texture2D[MS]<float>)
//   [4] table   sky prefilter cube SRV
//   [5] table   reflection-probe cube array
//   [6] root CBV   ProbeSet
//   [7] table   planar reflection resolve SRV (per record)
//   [8] root SRV   reflection-probe records
//   [9] root CBV   ClusterParams (the main camera's cluster grid)
//   [10] root SRV   per-cluster light lists and probe masks
//   [11] table   the cascaded shadow map and the sky irradiance cube
//   [12] root CBV   ShadowUniforms
//   [13] table   the simulated oceans' displacement and slope arrays,
//                     and a planet sea's wake
//   [14] table   the clouds' shadow map
//   static samplers: linear clamp ; cube mip-linear clamp ; shadow compare ;
//   anisotropic wrap (every stage)
//
// The params are visible to every stage: the water vertex stage reads its wave table out
// of the params block, where the glass vertex stage reads only the view.
// Root parameter index of the per-record planar resolve table: the one before
// the probe records in the base signature and before the reflection layers in
// the RT one, so each builder asserts its own length against the constants
// rather than the encoder repeating a literal that can drift.
const PLANAR_ROOT_BASE: u32 = 7;
const PLANAR_ROOT_RT: u32 = 15;
// Root parameter index of the RT signature's glass reflection layer table.
const GLASS_REFLECTION_ROOT_RT: u32 = 16;
// Root parameter index of the probe records root SRV (t21), followed in both
// signatures by the cluster grid's params CBV (b6) and lists SRV (t22).
const PROBE_RECORDS_ROOT_BASE: u32 = 8;
const PROBE_RECORDS_ROOT_RT: u32 = 17;
// Root parameter index of the water body's light table (t13..t14: the shadow
// map and the irradiance cube, the heap's two leading global SRVs), followed in
// both signatures by the shadow uniforms CBV (b3).
const BODY_LIGHT_ROOT_BASE: u32 = 11;
const BODY_LIGHT_ROOT_RT: u32 = 20;
// Root parameter index of the oceans' array table (t15..t17, the wake's field
// last), last in both signatures and visible to every stage: the water's
// vertex stage displaces by it.
const OCEAN_ROOT_BASE: u32 = 13;
const OCEAN_ROOT_RT: u32 = 22;
// Root parameter index of the clouds' shadow map (t18).
const CLOUD_SHADOW_ROOT_BASE: u32 = 14;
const CLOUD_SHADOW_ROOT_RT: u32 = 23;
// Root parameter index of the far shadow map (t19).
const FAR_SHADOW_ROOT_BASE: u32 = 15;
const FAR_SHADOW_ROOT_RT: u32 = 24;
// Root parameter index of the atmosphere's block (b2), followed in both
// signatures by its table of four (t23..t26: transmittance, multiple
// scattering, the unread sky view and the aerial volume), last in both.
const AIR_ROOT_BASE: u32 = 16;
const AIR_ROOT_RT: u32 = 25;

fn create_transparent_root_signature(device: &ID3D12Device) -> RenderResult<ID3D12RootSignature> {
    use Visibility::{All, Pixel};
    use concinnity_engine::render::shader::programs::abi::transparent::dx as t;
    let sig = RootSig::new()
        .cbv(t::VIEW, All) // [0] TransparentView
        .cbv(t::PARAMS, All) // [1] per-record params
        .srv_table(t::SCENE_COLOR, 1, Pixel) // [2] scene copy
        .srv_table(t::SCENE_DEPTH, 1, Pixel) // [3] depth
        // [4] sky prefilter cube, the fallback where no probe covers
        .srv_table(t::PREFILTER_CUBE, 1, Pixel)
        // [5] probe cubes, box-projected when ProbeSet.count > 0
        .srv_table(t::PROBE_CUBES, 1, Pixel)
        .cbv(t::PROBE_SET, Pixel) // [6]
        // [7] planar resolve: a valid SRV is always bound (the scene snapshot
        // stands in for records with no planar slot); sampled only when `planar > 0.5`.
        .srv_table(t::PLANAR_REFLECTION, 1, Pixel)
        .srv(t::PROBE_RECORDS, Pixel) // [8]
        .cbv(t::CLUSTER, Pixel) // [9]
        .srv(t::CLUSTER_LIST, Pixel) // [10]
        .srv_table(t::SHADOW_MAP, 2, Pixel) // [11] shadow map + irradiance cube
        .cbv(t::SHADOW, Pixel) // [12]
        .srv_table(t::OCEAN_DISPLACEMENT, 3, All) // [13] ocean arrays + a sea's wake
        .srv_table(t::CLOUD_SHADOW, 1, Pixel) // [14]
        .srv_table(t::FAR_SHADOW_MAP, 1, Pixel) // [15]
        .cbv(t::ATMOSPHERE, Pixel) // [16]
        .srv_table(t::TRANSMITTANCE, 4, Pixel) // [17] the air's tables
        .static_sampler(SamplerState::LinearClamp, t::POST_SAMPLER, Pixel)
        .static_sampler(SamplerState::LinearClamp, t::CUBE_SAMPLER, Pixel)
        .static_sampler(SamplerState::ShadowCompare, t::SHADOW_SAMPLER, Pixel)
        .static_sampler(SamplerState::AnisotropicWrap, t::OCEAN_SAMPLER, All)
        .static_sampler(SamplerState::LinearClamp, t::AIR_SAMPLER, Pixel)
        .input_layout();
    debug_assert_eq!(sig.len() - 11, PLANAR_ROOT_BASE);
    debug_assert_eq!(sig.len() - 10, PROBE_RECORDS_ROOT_BASE);
    debug_assert_eq!(sig.len() - 7, BODY_LIGHT_ROOT_BASE);
    debug_assert_eq!(sig.len() - 5, OCEAN_ROOT_BASE);
    debug_assert_eq!(sig.len() - 4, CLOUD_SHADOW_ROOT_BASE);
    debug_assert_eq!(sig.len() - 3, FAR_SHADOW_ROOT_BASE);
    debug_assert_eq!(sig.len() - 2, AIR_ROOT_BASE);
    sig.build(device, "transparent root sig")
}

// PSO for a transparent producer. Writes the single-sample post-SSR scene target
// with src-alpha / inv-src-alpha blending, and the reactive mask beside it. No
// depth attachment (the fragment shader does the manual occlusion test) and no
// face culling (both shaders are two-sided). Standard 5-attribute vertex layout
// shared with the main pass.
pub(in crate::directx) fn create_transparent_pso(
    device: &ID3D12Device,
    root_sig: &ID3D12RootSignature,
    vs: &[u8],
    ps: &[u8],
) -> RenderResult<ID3D12PipelineState> {
    transparent_pso(device, root_sig, vs, ps, TransparentOutput::Scene)
}

// The glass reflection pre-pass PSO: the transparent PSO's stages, overwriting
// a reflection layer and its hits and depth-tested (write test, writing) against
// its `D32_FLOAT` depth, so each layer keeps the nearest surface it accepts.
pub(in crate::directx) fn create_glass_reflection_pso(
    device: &ID3D12Device,
    root_sig: &ID3D12RootSignature,
    vs: &[u8],
    ps: &[u8],
) -> RenderResult<ID3D12PipelineState> {
    transparent_pso(device, root_sig, vs, ps, TransparentOutput::ReflectionLayer)
}

// What a transparent PSO draws into.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TransparentOutput {
    // Straight-alpha blended over the scene, with no depth target.
    Scene,
    // Overwriting a glass reflection layer, depth-tested against its target.
    ReflectionLayer,
}

fn transparent_pso(
    device: &ID3D12Device,
    root_sig: &ID3D12RootSignature,
    vs: &[u8],
    ps: &[u8],
    output: TransparentOutput,
) -> RenderResult<ID3D12PipelineState> {
    let (blend, depth_format, depth) = match output {
        TransparentOutput::Scene => (Blend::AlphaOver, DXGI_FORMAT_UNKNOWN, Depth::Off),
        TransparentOutput::ReflectionLayer => {
            (Blend::Opaque, DXGI_FORMAT_D32_FLOAT, Depth::write())
        }
    };
    let layout = main_input_layout();
    let pso = GraphicsPso::new(root_sig, vs, ps)
        .input_layout(&layout)
        .target(HDR_FORMAT, blend);
    let pso = match output {
        TransparentOutput::Scene => crate::directx::reactive_mask::mask_target(pso),
        TransparentOutput::ReflectionLayer => pso.target(HDR_FORMAT, blend),
    };
    pso.depth(depth_format, depth)
        .raster(Raster {
            depth_clip: false,
            ..Raster::default()
        })
        .build(device, "transparent")
}

// Root signature for the RT PSOs (binds 1:1 with the `CN_BACKEND_DIRECTX`
// declarations the RT producers take from `transparent_rt.hlsl`, plus their own):
//   [0]  root CBV   TransparentView (per-frame, vertex + pixel)
//   [1]  root CBV   GlassParams / WaterParams (per-record, every stage)
//   [2]  table   scene-copy SRV
//   [3]  table   scene depth SRV
//   [4]  table   sky prefilter cube SRV
//   [5]  table   reflection-probe cube array
//   [6]  root CBV   ProbeSet
//   [7]  root CBV   RtParams
//   [8]  root SRV   scene TLAS
//   [9]  root SRV   vertex buffer (raw)
//   [10] root SRV   index buffer (u32, raw)
//   [11] root SRV   geometry table (structured)
//   [12] root SRV   deformed skinned verts (raw)
//   [13] root SRV   skinned indices (raw)
//   [14] table   bindless texture pool (textured PSOs only)
//   [15] table   this record's planar reflection resolve
//   [16] table   the glass reflection layers (one window of
//                      `GlassReflectionWindows` per pass)
//   [17] root SRV   reflection-probe records
//   [18] root CBV   ClusterParams (the main camera's cluster grid)
//   [19] root SRV   per-cluster light lists and probe masks
//   [20] table   the cascaded shadow map and the sky irradiance cube
//   [21] root CBV   ShadowUniforms
//   [22] table   the simulated oceans' displacement and slope arrays,
//                     and a planet sea's wake
//   [23] table   the clouds' shadow map
//   static samplers: linear-clamp, linear-repeat, cube linear-clamp,
//                    shadow compare, anisotropic wrap (every stage)
//
// [15] is what the base signature carries at [7]: the water fragment samples its
// mirror plane in place of tracing wherever it has one, so the resolve has to
// reach the RT PSOs too. Glass never reads it on this path; the encoder still
// binds the table for every draw so no PSO runs under an unset root parameter.
fn create_transparent_rt_root_signature(
    device: &ID3D12Device,
) -> RenderResult<ID3D12RootSignature> {
    use Visibility::{All, Pixel};
    use concinnity_engine::render::shader::programs::abi::transparent::dx as t;
    let sig = RootSig::new()
        .cbv(t::VIEW, All) // [0] TransparentView (vertex reads vp)
        .cbv(t::PARAMS, All) // [1] per-record params (water's vertex reads it)
        .srv_table(t::SCENE_COLOR, 1, Pixel) // [2] scene copy
        .srv_table(t::SCENE_DEPTH, 1, Pixel) // [3] depth
        .srv_table(t::PREFILTER_CUBE, 1, Pixel) // [4]
        .srv_table(t::PROBE_CUBES, 1, Pixel) // [5]
        .cbv(t::PROBE_SET, Pixel) // [6]
        .cbv(t::RT_PARAMS, Pixel) // [7]
        .srv(t::SCENE_TLAS, Pixel) // [8]
        .srv(t::VERTICES, Pixel) // [9]
        .srv(t::INDICES, Pixel) // [10]
        .srv(t::GEOMETRY, Pixel) // [11]
        .srv(t::SKINNED_VERTICES, Pixel) // [12]
        .srv(t::SKINNED_INDICES, Pixel) // [13]
        .table(&[Range::bindless_srv(t::TEX_POOL)], Pixel) // [14]
        .srv_table(t::PLANAR_REFLECTION, 1, Pixel) // [15]
        .srv_table(t::GLASS_REFLECTION, 2, Pixel) // [16] both reflection layers
        .srv(t::PROBE_RECORDS, Pixel) // [17]
        .cbv(t::CLUSTER, Pixel) // [18]
        .srv(t::CLUSTER_LIST, Pixel) // [19]
        .srv_table(t::SHADOW_MAP, 2, Pixel) // [20] shadow map + irradiance cube
        .cbv(t::SHADOW, Pixel) // [21]
        .srv_table(t::OCEAN_DISPLACEMENT, 3, All) // [22] ocean arrays + a sea's wake
        .srv_table(t::CLOUD_SHADOW, 1, Pixel) // [23]
        .srv_table(t::FAR_SHADOW_MAP, 1, Pixel) // [24]
        .cbv(t::ATMOSPHERE, Pixel) // [25]
        .srv_table(t::TRANSMITTANCE, 4, Pixel) // [26] the air's tables
        .static_sampler(SamplerState::LinearClamp, t::POST_SAMPLER, Pixel) // scene / depth
        .static_sampler(SamplerState::LinearWrap, t::POOL_SAMPLER, Pixel) // hit albedo / normal map
        // The prefilter and probe cubes.
        .static_sampler(SamplerState::LinearClamp, t::CUBE_SAMPLER, Pixel)
        .static_sampler(SamplerState::ShadowCompare, t::SHADOW_SAMPLER, Pixel)
        .static_sampler(SamplerState::AnisotropicWrap, t::OCEAN_SAMPLER, All) // ocean arrays
        .static_sampler(SamplerState::LinearClamp, t::AIR_SAMPLER, Pixel) // the air's tables
        .input_layout();
    debug_assert_eq!(sig.len() - 12, PLANAR_ROOT_RT);
    debug_assert_eq!(sig.len() - 11, GLASS_REFLECTION_ROOT_RT);
    debug_assert_eq!(sig.len() - 10, PROBE_RECORDS_ROOT_RT);
    debug_assert_eq!(sig.len() - 7, BODY_LIGHT_ROOT_RT);
    debug_assert_eq!(sig.len() - 5, OCEAN_ROOT_RT);
    debug_assert_eq!(sig.len() - 4, CLOUD_SHADOW_ROOT_RT);
    debug_assert_eq!(sig.len() - 3, FAR_SHADOW_ROOT_RT);
    debug_assert_eq!(sig.len() - 2, AIR_ROOT_RT);
    sig.build(device, "transparent rt root sig")
}

// The per-frame RtParams upload ring, built alongside the RT root signature.
type RtParamsRing = (Vec<PooledBuffer>, Vec<*mut u8>);

fn build_rt_params_ring(alloc: &DeviceAllocator) -> RenderResult<RtParamsRing> {
    let params_size = align256(RT_PARAMS_UBO_SIZE);
    let frames = alloc.frames_in_flight();
    let mut resources: Vec<PooledBuffer> = Vec::with_capacity(frames);
    let mut ptrs: Vec<*mut u8> = Vec::with_capacity(frames);
    for _ in 0..frames {
        let buf = alloc.alloc_buffer(
            params_size,
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )?;
        let mut ptr = std::ptr::null_mut::<std::ffi::c_void>();
        // SAFETY: the resource is a live CPU-visible buffer, and the out-parameter is a live local
        // that receives the mapping.
        unsafe { buf.Map(0, None, Some(&raw mut ptr)) }
            .map_err(|e| map_hresult(e.code(), "map transparent rt params ubo"))?;
        ptrs.push(ptr.cast::<u8>());
        resources.push(buf);
    }
    Ok((resources, ptrs))
}

// Write the scene-copy SRV (single-sample HDR Texture2D). Mirrors the raymarch
// scene-snapshot SRV; kept local so `resize_to` can re-point the descriptor.
fn write_scene_copy_srv(
    device: &ID3D12Device,
    scene_copy: &ID3D12Resource,
    srv_cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: HDR_FORMAT,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            },
        },
    };
    // SAFETY: the view descriptor and the resource it names are live for the call, and the
    // destination handle addresses a slot this context reserved for the view in a heap it owns.
    unsafe { device.CreateShaderResourceView(scene_copy, Some(&raw const desc), srv_cpu) };
}

// The glass reflection pre-pass's fixed render-target slots: the RTVs of the
// layer and its hits, and the DSV. A command list copies them when it records
// them, so a rebuild rewriting them never races a frame in flight.
#[derive(Clone, Copy)]
pub(in crate::directx) struct GlassReflectionSlots {
    pub rtv: [D3D12_CPU_DESCRIPTOR_HANDLE; GLASS_REFLECTION_TARGETS],
    pub dsv: D3D12_CPU_DESCRIPTOR_HANDLE,
}

// SRVs the glass reflection reads through: the three two-descriptor windows,
// then the layer and its hits.
const GLASS_REFLECTION_SRVS: usize = 8;

// The glass reflection's SRVs. The RT signature's t11..t12 table points at one
// two-descriptor window: `empty` for the first layer's pass, both null, and
// otherwise the accumulations this frame writes. A null SRV reads as zero,
// which is the empty layer the first one peels behind. Shader-visible, so a
// rebuild writes a fresh run from the post block and the old one waits out the
// frames in flight.
struct GlassReflectionWindows {
    run: PostSrvRun,
    empty: SrvSlot,
    // A window over both layers' accumulations per ring slot.
    history: [SrvSlot; 2],
    // The layer and its hits, which the accumulation reads.
    targets: [SrvSlot; GLASS_REFLECTION_TARGETS],
}

impl GlassReflectionWindows {
    // A fresh run over `layers`. With none every descriptor is null; the shaders
    // then see `trace_divisor` 1 and never read them.
    fn new(post: &DxPostDevice<'_>, layers: Option<&GlassReflectionLayers>) -> RenderResult<Self> {
        let run = post.descriptors.allocate_srv_run(GLASS_REFLECTION_SRVS)?;
        let at = |i: usize| {
            run.gpu(i).ok_or_else(|| {
                RenderError::Other("glass reflection view past its descriptor run".into())
            })
        };
        let (empty, history, targets) = (at(0)?, [at(2)?, at(4)?], [at(6)?, at(7)?]);
        let windows = Self {
            run,
            empty,
            history,
            targets,
        };
        windows.write(post.device, layers);
        Ok(windows)
    }

    fn write(&self, device: &ID3D12Device, layers: Option<&GlassReflectionLayers>) {
        let mut contents = [None; GLASS_REFLECTION_SRVS];
        if let Some(l) = layers {
            let history = l.history.slots().iter().flatten();
            for (view, target) in contents[2..6].iter_mut().zip(history) {
                *view = Some(target.resource());
            }
            contents[6] = Some(&l.layer);
            contents[7] = Some(&l.hits);
        }
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: HDR_FORMAT,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MipLevels: 1,
                    ..Default::default()
                },
            },
        };
        for (i, resource) in contents.into_iter().enumerate() {
            let Some(cpu) = self.run.cpu(i) else {
                continue;
            };
            // SAFETY: the view descriptor and the resource it names (or none, for a null view) are
            // live for the call, and the destination handle addresses a slot of this run.
            unsafe { device.CreateShaderResourceView(resource, Some(&raw const desc), cpu) };
        }
    }

    // The window over the accumulations `layers` writes this frame.
    fn current(&self, layers: &GlassReflectionLayers) -> SrvSlot {
        self.history
            .get(layers.history.write_slot())
            .copied()
            .unwrap_or(self.empty)
    }
}

// The reduced glass reflection pre-pass targets. Both layers draw in turn into
// one set: the traced reflection (rgb) and the surface's distance from the
// camera (a), how far behind it each reflection appears (r) and how far that
// moved with the surface (gba), and the depth. Each then accumulates into
// `history`, which the glass draws read.
pub(in crate::directx) struct GlassReflectionLayers {
    layer: ID3D12Resource,
    hits: ID3D12Resource,
    _depth: ID3D12Resource,
    extent: (u32, u32),
    history: GlassHistory<PostTarget>,
}

impl GlassReflectionLayers {
    // The targets of a `width` x `height` render traced at `divisor`.
    fn new(
        post: &DxPostDevice<'_>,
        slots: &GlassReflectionSlots,
        (width, height): (u32, u32),
        divisor: u32,
    ) -> RenderResult<Self> {
        let (w, h) = ((width / divisor).max(1), (height / divisor).max(1));
        let target = |rtv| {
            let target = create_rt_target(post.device, w, h, HDR_FORMAT)?;
            write_format_rtv(post.device, &target, rtv, HDR_FORMAT);
            RenderResult::Ok(target)
        };
        let [layer_rtv, hits_rtv] = slots.rtv;
        Ok(Self {
            history: GlassHistory::new(post, divisor, PostExtent { width, height })?,
            layer: target(layer_rtv)?,
            hits: target(hits_rtv)?,
            _depth: create_main_depth_texture(post.device, w, h, slots.dsv, 1, false)?,
            extent: (w, h),
        })
    }
}

// The device handles the transparent build submits against.
#[derive(Clone, Copy)]
pub(in crate::directx) struct TransparentDeviceCtx<'a> {
    pub alloc: &'a DeviceAllocator,
    // What the glass reflection accumulates through, and where its
    // shader-visible SRVs come from.
    pub post: &'a DxPostDevice<'a>,
}

// Render-target build config: render dimensions and the shader hot-reload
// toggle.
#[derive(Clone, Copy)]
pub(in crate::directx) struct TransparentBuildConfig {
    pub width: u32,
    pub height: u32,
    pub hot_reload: bool,
    // Per-axis divisor of the glass reflection pre-pass; 1 traces in place.
    pub reflection_divisor: u32,
}

// GPU descriptor handles for the scene snapshot (CPU + GPU SRV) and the
// main-depth SRV the transparent fragments sample.
#[derive(Clone, Copy)]
pub(in crate::directx) struct TransparentSceneTargets {
    pub scene_copy_srv_cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
    pub scene_copy_srv_gpu: SrvSlot,
    pub depth_srv_gpu: SrvSlot,
    pub reflection_slots: GlassReflectionSlots,
}

// The world's transparent content: the pane and water assets with their
// per-record planar slot assignment (aligned with each slice; `None` records
// keep the probe/sky reflection, from `assign_planar_slots`, which numbers water
// first), plus the draw slots carrying a see-through material. A mesh has no
// planar slot -- it is curved, and the RT trace it takes is sharper than a
// mirror render anyway.
#[derive(Clone, Copy)]
pub(in crate::directx) struct TransparentContent<'a> {
    pub glass_panels: &'a [GlassPanel],
    pub glass_planar_slots: &'a [Option<usize>],
    pub water_surfaces: &'a [concinnity_engine::environment::water::WaterBody],
    pub water_planar_slots: &'a [Option<usize>],
    // Indices into the context's draw objects of every see-through material.
    // Empty when no material opted in; those meshes then render opaque.
    pub seethrough_mesh_indices: &'a [usize],
}

impl TransparentResources {
    // The record-holding producers, for the water hooks.
    pub(in crate::directx) fn producers(&self) -> &Producers {
        &self.producers
    }

    // The record-holding producers, mutably, for the hooks that rebase or
    // reshape the water.
    pub(in crate::directx) fn producers_mut(&mut self) -> &mut Producers {
        &mut self.producers
    }

    // Build the shared root signatures, each live producer's pipelines + records,
    // the per-frame view ring, and the scene snapshot. Called from
    // `DxContext::new` when the world declares any `GlassPanel` or `WaterSurface`.
    pub(in crate::directx) fn new(
        device_ctx: TransparentDeviceCtx<'_>,
        config: TransparentBuildConfig,
        scene: TransparentSceneTargets,
        content: TransparentContent<'_>,
        env: &DxPipelineEnv,
    ) -> RenderResult<Self> {
        let info_queue = env.info_queue.as_ref();
        let TransparentDeviceCtx { alloc, post } = device_ctx;
        let device = alloc.device();
        let TransparentBuildConfig {
            width,
            height,
            hot_reload,
            reflection_divisor,
        } = config;
        let TransparentSceneTargets {
            scene_copy_srv_cpu,
            scene_copy_srv_gpu,
            depth_srv_gpu,
            reflection_slots,
        } = scene;
        let root_sig = dump_on_err(info_queue, create_transparent_root_signature(device))?;

        // RT reflection state: built when the GPU supports DXR, regardless of
        // whether RT is on at launch (a live toggle selects it with no rebuild). A
        // DXC failure leaves it None and the base probe/planar path runs.
        let rt = if crate::directx::raytrace::raytracing_supported(device) {
            match dump_on_err(info_queue, create_transparent_rt_root_signature(device))
                .and_then(|sig| build_rt_params_ring(alloc).map(|ring| (sig, ring)))
            {
                Ok((sig, ring)) => Some((sig, ring)),
                Err(e) => {
                    tracing::warn!(
                        "transparent RT reflection setup failed ({e}); \
                         using the probe/planar path"
                    );
                    None
                }
            }
        } else {
            None
        };
        let (rt_root_sig, rt_params_ubo_resources, rt_params_ubo_ptrs) = match rt {
            Some((sig, (res, ptrs))) => (Some(sig), res, ptrs),
            None => (None, Vec::new(), Vec::new()),
        };

        let glass = if content.glass_panels.is_empty() {
            None
        } else {
            Some(super::glass::build_glass_producer(
                super::glass::GlassBuild {
                    alloc,
                    env,
                    root_sig: &root_sig,
                    rt_root_sig: rt_root_sig.as_ref(),
                    hot_reload,
                },
                content.glass_panels,
                content.glass_planar_slots,
            )?)
        };
        let water = if content.water_surfaces.is_empty() {
            None
        } else {
            Some(super::water::build_water_producer(
                super::water::WaterBuild {
                    alloc,
                    env,
                    root_sig: &root_sig,
                    rt_root_sig: rt_root_sig.as_ref(),
                    hot_reload,
                },
                content.water_surfaces,
                content.water_planar_slots,
            )?)
        };

        // The see-through mesh producer, built only when a material opted in AND
        // the pass has an RT root signature: the trace is the whole feature, so
        // without DXR there is nothing to build and those meshes stay opaque. A
        // shader-compile failure is non-fatal for the same reason -- it is logged
        // and the meshes keep the Layer 1 opaque-reflective look.
        let glass_mesh = match (content.seethrough_mesh_indices.is_empty(), &rt_root_sig) {
            (false, Some(sig)) => {
                match super::glass::build_glass_mesh_producer(
                    super::glass::GlassMeshBuild {
                        alloc,
                        env,
                        rt_root_sig: sig,
                        hot_reload,
                    },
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
                }
            }
            _ => None,
        };

        // Per-frame view UBO ring.
        let view_size = align256(size_of::<TransparentView>() as u64);
        let frames = alloc.frames_in_flight();
        let mut view_ubo_resources: Vec<PooledBuffer> = Vec::with_capacity(frames);
        let mut view_ubo_ptrs: Vec<*mut u8> = Vec::with_capacity(frames);
        for _ in 0..frames {
            let buf = alloc.alloc_buffer(
                view_size,
                D3D12_HEAP_TYPE_UPLOAD,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            )?;
            let mut ptr = std::ptr::null_mut::<std::ffi::c_void>();
            // SAFETY: the resource is a live CPU-visible buffer, and the out-parameter is a live
            // local that receives the mapping.
            unsafe { buf.Map(0, None, Some(&raw mut ptr)) }
                .map_err(|e| map_hresult(e.code(), "map transparent view ubo"))?;
            view_ubo_ptrs.push(ptr.cast::<u8>());
            view_ubo_resources.push(buf);
        }

        // Pre-transparent scene snapshot. Created in PIXEL_SHADER_RESOURCE;
        // `encode_transparent` flips it to COPY_DEST for the snapshot copy and
        // back each frame.
        let scene_copy = create_hdr_resolve_target(device, width.max(1), height.max(1))?;
        write_scene_copy_srv(device, &scene_copy, scene_copy_srv_cpu);

        let mut me = Self {
            root_sig,
            producers: TransparentProducers { glass, water },
            plan: Mutex::default(),
            glass_mesh,
            view_ubo_resources,
            view_ubo_ptrs,
            scene_copy,
            scene_copy_srv_cpu,
            scene_copy_srv_gpu,
            depth_srv_gpu,
            rt_root_sig,
            rt_params_ubo_resources,
            rt_params_ubo_ptrs,
            reflection_slots,
            reflection_windows: GlassReflectionWindows::new(post, None)?,
            reflection: None,
            accumulate: None,
            reflection_divisor,
            air_stand_in: AirStandIn::new(device, alloc, post.descriptors)?,
        };
        if me.glass_traces() {
            me.accumulate = Some(glass_reflection::build_pipeline(post)?);
            me.rebuild_reflection_layers(post, (width, height), reflection_divisor)?;
        }
        Ok(me)
    }

    // Whether a glass producer can trace.
    fn glass_traces(&self) -> bool {
        self.producers
            .glass
            .as_ref()
            .is_some_and(|p| p.pipelines.reflection_flat.is_some())
            || self.glass_mesh.is_some()
    }

    // The reduced glass reflection's accumulation, while it has one.
    pub(in crate::directx) fn glass_history(&mut self) -> Option<&mut GlassHistory<PostTarget>> {
        self.reflection.as_mut().map(|r| &mut r.history)
    }

    // Take a new glass reflection divisor, rebuilding the layers at it.
    // Returns the replaced layers, which a frame in flight may still sample,
    // for the caller to retire.
    pub(in crate::directx) fn set_reflection_divisor(
        &mut self,
        post: &DxPostDevice<'_>,
        render: (u32, u32),
        divisor: u32,
    ) -> RenderResult<Option<GlassReflectionLayers>> {
        if divisor == self.reflection_divisor {
            return Ok(None);
        }
        let replaced = self.rebuild_reflection_layers(post, render, divisor)?;
        self.reflection_divisor = divisor;
        Ok(replaced)
    }

    // Build the reduced reflection layers for a `render`-sized frame at
    // `divisor` and fresh windows over them, then swap both in; no layers when
    // glass traces in place (a divisor of 1, or no glass producer that can
    // trace). Nothing is replaced if a build fails. Returns the replaced
    // layers.
    fn rebuild_reflection_layers(
        &mut self,
        post: &DxPostDevice<'_>,
        render: (u32, u32),
        divisor: u32,
    ) -> RenderResult<Option<GlassReflectionLayers>> {
        let layers = (divisor > 1 && self.accumulate.is_some())
            .then(|| GlassReflectionLayers::new(post, &self.reflection_slots, render, divisor))
            .transpose()?;
        self.reflection_windows = GlassReflectionWindows::new(post, layers.as_ref())?;
        Ok(std::mem::replace(&mut self.reflection, layers))
    }

    // Every producer's PSOs from the sources `hot_reload` selects, each with
    // exactly the trace variants it has live, so a reload never changes which
    // variants the pass can pick.
    pub(in crate::directx) fn build_pipelines(
        &self,
        env: &DxPipelineEnv,
        hot_reload: bool,
    ) -> RenderResult<TransparentPipelines> {
        let rt_root_sig = self.rt_root_sig.as_ref();
        let glass = self
            .producers
            .glass
            .as_ref()
            .map(|p| {
                let trace = TraceBuild::matching(p.pipelines.shape.flat_rt.is_some());
                super::glass::build_glass_pipelines(
                    env,
                    &self.root_sig,
                    rt_root_sig,
                    trace,
                    hot_reload,
                )
            })
            .transpose()?;
        let water = self
            .producers
            .water
            .as_ref()
            .map(|p| {
                let traces = super::water::WaterTraces::matching(&p.pipelines);
                super::water::build_water_pipelines(
                    env,
                    &self.root_sig,
                    rt_root_sig,
                    traces,
                    hot_reload,
                )
            })
            .transpose()?;
        let glass_mesh = match (&self.glass_mesh, rt_root_sig) {
            (Some(_), Some(sig)) => Some(super::glass::build_glass_mesh_pipelines(
                env, sig, hot_reload,
            )?),
            _ => None,
        };
        Ok(TransparentPipelines {
            glass,
            water,
            glass_mesh,
        })
    }

    // Install PSOs `build_pipelines` made.
    pub(in crate::directx) fn swap_pipelines(&mut self, built: TransparentPipelines) {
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
            live.psos = p;
        }
    }

    // True when the per-pixel RT pipelines are built (DXR-capable GPU + the DXC
    // compile + RT root sig succeeded) for every live producer. Single-sources
    // the "the transparent pass can trace" half of
    // `DxContext::rt_transparent_active`: gating on the whole set is what keeps
    // the RT choice a per-frame one rather than a per-producer one, so the planar
    // mirror render the graph skips is never one a producer still needs.
    pub(in crate::directx) fn rt_pipelines_ready(&self) -> bool {
        self.rt_root_sig.is_some() && self.producers.traces(false)
    }

    // True when every live producer also built its textured RT pipeline, so the
    // whole pass can take the bindless hit-shading variant. Like the flat gate
    // this is all-or-nothing across producers: the two variants are built against
    // the same root signature but the textured one additionally reads the pool
    // table, and a per-producer split would leave one drawing under a pipeline
    // the encoder's bind sequence does not match.
    pub(in crate::directx) fn rt_textured_ready(&self) -> bool {
        self.producers.traces(true)
    }

    // Recreate the scene snapshot and the glass reflection layers at new
    // render-target dimensions. The caller has idled the device, so the
    // replaced layers drop here. Mirrors `RaymarchResources::resize_to`.
    pub(in crate::directx) fn resize_to(
        &mut self,
        post: &DxPostDevice<'_>,
        width: u32,
        height: u32,
    ) -> RenderResult<()> {
        self.scene_copy = create_hdr_resolve_target(post.device, width.max(1), height.max(1))?;
        write_scene_copy_srv(post.device, &self.scene_copy, self.scene_copy_srv_cpu);
        self.rebuild_reflection_layers(post, (width, height), self.reflection_divisor)
            .map(drop)
    }

    // True when a visible water surface holds a planar slot, so the mirror still
    // has a consumer while the trace is live; glass does not count.
    pub(in crate::directx) fn water_planar_slot_live(&self) -> bool {
        self.producers.water_planar_slot_live()
    }

    // True when any pane or water record is visible. Mesh visibility is asked
    // separately by `DxContext::transparent_enabled`.
    pub(in crate::directx) fn any_visible(&self) -> bool {
        self.producers.any_visible()
    }

    // The see-through meshes this producer was built over, or an empty slice
    // when the world declared none.
    pub(in crate::directx) fn seethrough_mesh_indices(&self) -> &[usize] {
        self.glass_mesh
            .as_ref()
            .map_or_default(|p| p.object_indices.as_slice())
    }

    // True when the see-through mesh pipelines are built, so the Layer 2 reroute
    // can engage as soon as RT is live. Independent of `rt.accel`, because the
    // init-time BLAS build has to exclude the meshes it will reroute before the
    // acceleration structure it gates on exists.
    pub(in crate::directx) fn mesh_pipelines_ready(&self) -> bool {
        self.glass_mesh.is_some()
    }

    // The record-holding producer `kind` names; the mesh producer holds none.
    fn producer(&self, kind: Producer) -> &TransparentProducer {
        self.producers
            .producer(kind)
            .expect("the draw order only names live static producers")
    }

    fn record(&self, kind: Producer, index: usize) -> &TransparentRecord {
        &self.producer(kind).records[index]
    }
}

impl DxContext {
    // Build this frame's see-through mesh draws and write their params; each picks
    // its LOD as the opaque passes do.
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
        let block = align256(size_of::<GlassMeshParams>() as u64);
        let ring_base = com::gpu_va(&producer.params_ring[frame_idx]);
        let ring_ptr = producer.params_ptrs[frame_idx];
        let prefilter_mip_count = self.scene.env_map.prefilter_mip_count as f32;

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
            let offset = slot as u64 * block;
            // SAFETY: init sized the persistent mapping for one block per mesh per frame, so
            // `slot`'s block starts inside it.
            let dst = unsafe { ring_ptr.add(usize::saturating_from(offset)) };
            // SAFETY: `dst` is `slot`'s block of an UPLOAD-heap buffer, and the source is a
            // separate live local, so the ranges cannot overlap.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (&raw const mesh.params).cast::<u8>(),
                    dst,
                    size_of::<GlassMeshParams>(),
                );
            }
            draws.push(GlassMeshDraw {
                index_offset: u32::saturating_from(mesh.index_offset),
                index_count: u32::saturating_from(mesh.index_count),
                base_vertex: mesh.base_vertex,
                params_gva: ring_base + offset,
                center: mesh.center,
            });
        }
    }

    // The water body's light table: the cascaded shadow map and irradiance cube at
    // the heap's leading global slots.
    fn body_light_srvs_gpu(&self) -> SrvSlot {
        SrvSlot::at(
            &self.descriptors.srv_heap,
            self.descriptors.srv_descriptor_size,
            0,
        )
    }

    // Encode the transparent pass: snapshot the scene for refraction, then draw
    // every visible pane and surface back-to-front into the post-SSR scene.
    pub(in crate::directx) fn encode_transparent(
        &self,
        cmd: &ID3D12GraphicsCommandList,
        frame_idx: usize,
        view: &TransparentView,
        // Holds the frame's RT reflection block, which the per-pixel trace shares
        // with the RT-reflection resolve, and what the reduced glass reflection
        // reprojects its history by; only consumed on the RT path.
        effects: &EffectBlocks,
        reactive: ReactiveWrite,
    ) -> RenderResult<()> {
        let Some(transparent) = &self.transparent else {
            return Ok(());
        };
        let rt_params = effects.rt.as_ref();
        let cam = [view.camera_pos[0], view.camera_pos[1], view.camera_pos[2]];

        // Trace per pixel when `rt_transparent_active`, the same predicate the graph
        // uses to skip planar mirrors. The textured variant also needs the bindless pool.
        let rt_live = self.rt_transparent_active();
        let textured =
            rt_live && self.cull.main_bindless_pso.is_some() && transparent.rt_textured_ready();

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
            return Ok(());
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

        // Upload this frame's view UBO.
        // SAFETY: the destination is the persistent mapping of an UPLOAD-heap constant buffer that
        // init sized for this payload, and the source is a separate live value, so the ranges
        // cannot overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(
                std::ptr::from_ref::<TransparentView>(view).cast::<u8>(),
                transparent.view_ubo_ptrs[frame_idx],
                size_of::<TransparentView>(),
            );
        }
        let view_gva = com::gpu_va(&transparent.view_ubo_resources[frame_idx]);

        // On the RT path, upload this frame's RtParams (sun + ray tunables) into
        // the shared RtParams ring: the plan's block, which
        // `encode_rt_reflections` binds too.
        let rt_params_gva = if rt_live {
            let params = rt_params.ok_or_else(|| {
                RenderError::Other("transparent rt_live without an RT reflection block".to_string())
            })?;
            // Traced glass reads the reduced layers back only when the pre-pass
            // below fills them this frame; otherwise it traces in place.
            let params = glass_params(params, reflection.is_some());
            // SAFETY: the destination is the persistent mapping of an UPLOAD-heap constant buffer
            // that init sized for this payload, and the source is a separate live value, so the
            // ranges cannot overlap.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (&raw const params).cast::<u8>(),
                    transparent.rt_params_ubo_ptrs[frame_idx],
                    size_of::<RtParams>(),
                );
            }
            Some(com::gpu_va(&transparent.rt_params_ubo_resources[frame_idx]))
        } else {
            None
        };

        // The scene this pass blends into is the graph's `scene_pre_taa` or, with
        // no reflection resolve, `hdr_resolve` -- the same branch the graph
        // builder takes for the Transparent node's read-modify-write, so the
        // executor has already put whichever one applies in RENDER_TARGET.
        let scene_res = self.post_scene_target();
        let scene_rtv = self.post_scene_rtv();

        // Snapshot the scene into `scene_copy` so refraction reads a stable copy
        // of what it is also blending into: a fragment cannot sample the
        // attachment it blends into. The copy and its restore both live inside
        // this node and leave no net state at the boundary.
        let scene_to_copy = transition_barrier(
            self.post_scene_target(),
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        let copy_to_dst = transition_barrier(
            &transparent.scene_copy,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        // SAFETY: the list is recording, and the scene target and `scene_copy` are both live for
        // the frame.
        unsafe { cmd.ResourceBarrier(&[scene_to_copy, copy_to_dst]) };
        // SAFETY: the barrier above put the scene in COPY_SOURCE and `scene_copy` in COPY_DEST.
        unsafe { cmd.CopyResource(&transparent.scene_copy, scene_res) };
        let scene_to_rt = transition_barrier(
            self.post_scene_target(),
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
        );
        let copy_to_psr = transition_barrier(
            &transparent.scene_copy,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        );
        // SAFETY: the command list is in the recording state, and every resource, descriptor and
        // slice these commands name is live for the call.
        unsafe { cmd.ResourceBarrier(&[scene_to_rt, copy_to_psr]) };

        // Main depth is already in a shader-resource state for the fragment's
        // manual occlusion Load: the graph declares this pass's depth read and the
        // executor emits the transition ahead of this command list.

        let w = self.targets.extent.render_width;
        let h = self.targets.extent.render_height;
        let frame = TransparentFrame {
            cmd,
            frame_idx,
            view_gva,
            rt_params_gva,
            planar_root: if rt_live {
                PLANAR_ROOT_RT
            } else {
                PLANAR_ROOT_BASE
            },
            textured,
            order,
            mesh_draws,
        };
        let windows = &transparent.reflection_windows;
        let window = if let Some(reflection) = &reflection {
            self.encode_glass_reflection_layers(transparent, reflection, &frame)?;
            windows.current(reflection.layers)
        } else {
            windows.empty
        };
        self.bind_transparent_roots(transparent, &frame, window);
        let rtvs = [scene_rtv, self.targets.reactive_mask.rtv(reactive)];
        // SAFETY: the list is recording, and `rtvs` is a live local naming the scene target and
        // the reactive mask, both live for the frame.
        unsafe { cmd.OMSetRenderTargets(2, Some(rtvs.as_ptr()), false, None) };
        // SAFETY: the list is recording, which is all `set_viewport` requires.
        unsafe { set_viewport(cmd, (w, h), [0.0; 2]) };

        let mut bound: Option<&ID3D12PipelineState> = None;
        let mut bind = |pso| {
            if bound != Some(pso) {
                // SAFETY: the command list is in the recording state, and the PSO is live for
                // the call.
                unsafe { cmd.SetPipelineState(pso) };
                bound = Some(pso);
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
                self.draw_transparent_entry(transparent, &frame, kind, i, None);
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
                self.draw_transparent_entry(transparent, &frame, kind, i, Some(draw.indices));
            }
        }

        // The scene target and main depth are both graph resources; the next
        // consumer's barrier takes the scene back out of RENDER_TARGET.
        Ok(())
    }

    // Bind the root signature and everything every transparent draw of a pass
    // shares, with `reflection_window` as the glass reflection layers the traced
    // glass reads. Once per pass: a post draw between two passes takes the
    // root signature with it.
    fn bind_transparent_roots(
        &self,
        transparent: &TransparentResources,
        frame: &TransparentFrame<'_>,
        reflection_window: SrvSlot,
    ) {
        let cmd = frame.cmd;
        let rt_live = frame.rt_params_gva.is_some();
        // SAFETY: the list is recording; setting the topology names no resource.
        unsafe { cmd.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST) };
        // SAFETY: the list is recording, and the SRV heap is owned by `self.descriptors`.
        unsafe { cmd.SetDescriptorHeaps(&[Some(self.descriptors.srv_heap.clone())]) };

        // Frame-constant reflection sources: prefilter cube (t2), probe array (t20),
        // ProbeSet (b4) and records (t21), and the cluster grid (b6, t22).
        let prefilter_srv = self.prefilter_cube_srv_gpu();
        let probes = self.probe_bindings(frame.frame_idx);

        // The bindings whose root parameter moves between the two signatures.
        let (probe_records_root, body_light_root, ocean_root, cloud_root, far_root) = if rt_live {
            (
                PROBE_RECORDS_ROOT_RT,
                BODY_LIGHT_ROOT_RT,
                OCEAN_ROOT_RT,
                CLOUD_SHADOW_ROOT_RT,
                FAR_SHADOW_ROOT_RT,
            )
        } else {
            (
                PROBE_RECORDS_ROOT_BASE,
                BODY_LIGHT_ROOT_BASE,
                OCEAN_ROOT_BASE,
                CLOUD_SHADOW_ROOT_BASE,
                FAR_SHADOW_ROOT_BASE,
            )
        };
        let air_root = if rt_live { AIR_ROOT_RT } else { AIR_ROOT_BASE };
        let shadow_gva = com::gpu_va(&self.uniforms.shadow_ubo_resources[frame.frame_idx]);
        // The producers share their root signature, so only the pipeline changes
        // across a pass's draws.
        let root_sig = if rt_live {
            transparent
                .rt_root_sig
                .as_ref()
                .expect("rt_live built the rt root sig")
        } else {
            &transparent.root_sig
        };
        // SAFETY: the list is recording, and the chosen root signature is owned by `transparent`.
        unsafe { cmd.SetGraphicsRootSignature(root_sig) };
        // SAFETY: both signatures declare the view CBV at 0, and this frame's view block is live.
        unsafe { cmd.SetGraphicsRootConstantBufferView(0, frame.view_gva) };
        // SAFETY: the SRV heap is set above, and the scene snapshot's descriptor is live.
        unsafe { cmd.set_graphics_srv_table(2, transparent.scene_copy_srv_gpu) };
        // SAFETY: the SRV heap is set above, and the depth descriptor `transparent` holds is live.
        unsafe { cmd.set_graphics_srv_table(3, transparent.depth_srv_gpu) };
        // SAFETY: the SRV heap is set above, and the sky prefilter cube's descriptor is live.
        unsafe { cmd.set_graphics_srv_table(4, prefilter_srv) };
        // SAFETY: the SRV heap is set above, and the probe cube array's descriptor is live.
        unsafe { cmd.set_graphics_srv_table(5, probes.cube_table) };
        // SAFETY: the list is recording, and this frame's ProbeSet constant buffer is live.
        unsafe { cmd.SetGraphicsRootConstantBufferView(6, probes.set_cbv) };
        // SAFETY: the list is recording, and this frame's probe records buffer is live.
        unsafe { cmd.SetGraphicsRootShaderResourceView(probe_records_root, probes.records) };
        // SAFETY: the list is recording, and this frame's `ClusterParams` buffer is live.
        unsafe {
            cmd.SetGraphicsRootConstantBufferView(probe_records_root + 1, probes.cluster_cbv);
        }
        // SAFETY: the list is recording, and the per-cluster probe lists are live for the frame.
        unsafe {
            cmd.SetGraphicsRootShaderResourceView(probe_records_root + 2, probes.cluster_list);
        }
        // SAFETY: the SRV heap is set above, and the body light tables this context owns are live.
        unsafe { cmd.set_graphics_srv_table(body_light_root, self.body_light_srvs_gpu()) };
        // SAFETY: the list is recording, and this frame's shadow constant buffer is live.
        unsafe { cmd.SetGraphicsRootConstantBufferView(body_light_root + 1, shadow_gva) };
        // SAFETY: the SRV heap is set above, and the clouds' shadow map SRV (or its stand-in) is
        // a static slot in it.
        unsafe { cmd.set_graphics_srv_table(cloud_root, self.cloud_shadow_srv()) };
        // SAFETY: the SRV heap is set above, and the far shadow map's SRV (null without one) is a
        // static slot in it.
        unsafe { cmd.set_graphics_srv_table(far_root, self.shadow.far_srv_gpu) };
        // The air in front of what the producers draw. Without an atmosphere the
        // view's air flag is off, so a zeroed block and a null table stand in.
        let stand_in = &transparent.air_stand_in;
        let (air_gva, air_table) = self
            .transparent_air(frame.frame_idx)
            .unwrap_or_else(|| (com::gpu_va(&stand_in.block), stand_in.table));
        // SAFETY: the list is recording, and the atmosphere's constant buffer for this frame (or
        // the zeroed stand-in block) is live.
        unsafe { cmd.SetGraphicsRootConstantBufferView(air_root, air_gva) };
        // SAFETY: the SRV heap is set above, and the atmosphere's four table SRVs (or the run of
        // four null views) are contiguous slots in it.
        unsafe { cmd.set_graphics_srv_table(air_root + 1, air_table) };
        // The oceans' arrays, which exist wherever water does.
        if let Some(ocean) = &self.water_sim {
            // SAFETY: the SRV heap is set above, and the ocean's array table is live.
            unsafe { cmd.set_graphics_srv_table(ocean_root, ocean.srv_table()) };
        }
        if let Some(rt_params_gva) = frame.rt_params_gva {
            // The sharp per-pixel trace's inputs, as `encode_rt_reflections` binds them.
            let accel = self.rt.accel.as_ref().expect("rt_reflections_active");
            // SAFETY: the RT signature declares the params CBV at 7, and this frame's `RtParams`
            // buffer is live.
            unsafe { cmd.SetGraphicsRootConstantBufferView(7, rt_params_gva) };
            // SAFETY: the list is recording, and the TLAS `accel` holds is live for the frame.
            unsafe { cmd.SetGraphicsRootShaderResourceView(8, accel.tlas_gva()) };
            let vertex_gva = com::gpu_va(&self.scene.geometry.vertex_buffer);
            // SAFETY: the list is recording, and `self.scene.geometry` owns the vertex buffer.
            unsafe { cmd.SetGraphicsRootShaderResourceView(9, vertex_gva) };
            let index_gva = com::gpu_va(&self.scene.geometry.index_buffer);
            // SAFETY: the list is recording, and `self.scene.geometry` owns the index buffer.
            unsafe { cmd.SetGraphicsRootShaderResourceView(10, index_gva) };
            // SAFETY: the list is recording, and the geometry table `accel` holds is live.
            unsafe { cmd.SetGraphicsRootShaderResourceView(11, accel.geom_table_gva()) };
            // SAFETY: the deformed vertex GVA is always a live buffer, a dummy without skinning.
            unsafe { cmd.SetGraphicsRootShaderResourceView(12, accel.deformed_verts_gva()) };
            let skinned_index_gva = self.rt_skinned_index_gva(accel);
            // SAFETY: the skinned index GVA is always a live buffer, a stand-in without skinning.
            unsafe { cmd.SetGraphicsRootShaderResourceView(13, skinned_index_gva) };
            // SAFETY: the RT signature declares the reflection table here, and the window's
            // descriptors are leased from the post block by the live transparent resources.
            unsafe { cmd.set_graphics_srv_table(GLASS_REFLECTION_ROOT_RT, reflection_window) };
            if frame.textured {
                let pool = self.cull.bindless_pool_gpu[self.current_frame];
                // SAFETY: the SRV heap is set above, and this frame's bindless pool table is live.
                unsafe { cmd.set_graphics_srv_table(14, pool) };
            }
        }

        // The scene snapshot stands in at the planar table for every draw without a
        // mirror; the shaders never sample it then.
        // SAFETY: the command list is in the recording state, and every resource, descriptor and
        // slice these commands name is live for the call.
        unsafe { cmd.set_graphics_srv_table(frame.planar_root, transparent.scene_copy_srv_gpu) };
    }

    // Draw the traced glass into the two reduced reflection layers: each layer
    // clears the shared targets, draws every glass surface behind the layer its
    // table window names, keeping the nearest, and accumulates over frames before
    // the next peels behind it. Water traces in place and is skipped. Leaves the
    // targets PIXEL_SHADER_RESOURCE.
    fn encode_glass_reflection_layers(
        &self,
        transparent: &TransparentResources,
        reflection: &GlassReflectionFrame<'_>,
        frame: &TransparentFrame<'_>,
    ) -> RenderResult<()> {
        let cmd = frame.cmd;
        let layers = reflection.layers;
        let slots = &transparent.reflection_slots;
        let windows = &transparent.reflection_windows;
        let targets = [&layers.layer, &layers.hits];
        let [reflection_srv, hits_srv] = windows.targets;
        let post = self.post_device(frame.frame_idx);
        for (layer, window) in [windows.empty, windows.current(layers)]
            .into_iter()
            .enumerate()
        {
            let to_rt = targets.map(|t| {
                transition_barrier(
                    t,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                )
            });
            // SAFETY: the list is recording, and `layers` owns both targets.
            unsafe { cmd.ResourceBarrier(&to_rt) };
            // SAFETY: the list is recording, and the two RTVs and the DSV are slots this context
            // reserved.
            unsafe {
                cmd.OMSetRenderTargets(
                    u32::saturating_from(slots.rtv.len()),
                    Some(slots.rtv.as_ptr()),
                    false,
                    Some(&raw const slots.dsv),
                );
            }
            for rtv in slots.rtv {
                // SAFETY: the barrier above put the target in RENDER_TARGET, and its RTV is bound.
                unsafe { cmd.ClearRenderTargetView(rtv, &[0.0; 4], None) };
            }
            // SAFETY: the list is recording, and the reflection DSV is bound above.
            unsafe {
                cmd.ClearDepthStencilView(slots.dsv, D3D12_CLEAR_FLAG_DEPTH, DEPTH_CLEAR, 0, None);
            }
            // SAFETY: the list is recording, which is all `set_viewport` requires.
            unsafe { set_viewport(cmd, layers.extent, reflection.origin) };
            self.bind_transparent_roots(transparent, frame, window);
            for &(kind, i) in frame.order {
                let pso = match kind {
                    Producer::GlassMesh => transparent
                        .glass_mesh
                        .as_ref()
                        .map(|m| m.reflection_pipeline(frame.textured)),
                    _ => transparent
                        .producer(kind)
                        .reflection_pipeline(frame.textured),
                };
                let Some(pso) = pso else {
                    continue;
                };
                // SAFETY: the command list is in the recording state, and the PSO is live for
                // the call.
                unsafe { cmd.SetPipelineState(pso) };
                self.draw_transparent_entry(transparent, frame, kind, i, None);
            }
            let to_read = targets.map(|t| {
                transition_barrier(
                    t,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                )
            });
            // SAFETY: the list is recording, and `layers` owns both targets.
            unsafe { cmd.ResourceBarrier(&to_read) };
            layers.history.encode(
                &post,
                cmd,
                reflection.accumulate,
                layer,
                &GlassLayerInputs {
                    reflection: reflection_srv,
                    hits: hits_srv,
                    params: reflection.denoise,
                },
            )?;
        }
        Ok(())
    }

    // Bind and draw one draw-order entry: a mesh's slice of the scene buffers, or a
    // record's own buffers plus its planar table (t3), or the snapshot stand-in.
    fn draw_transparent_entry(
        &self,
        transparent: &TransparentResources,
        frame: &TransparentFrame<'_>,
        kind: Producer,
        i: usize,
        indices: Option<std::ops::Range<u32>>,
    ) {
        let cmd = frame.cmd;
        if kind == Producer::GlassMesh {
            let d = &frame.mesh_draws[i];
            // SAFETY: the view names the scene vertex buffer `self.scene.geometry` owns.
            unsafe { cmd.IASetVertexBuffers(0, Some(&[self.scene.geometry.vertex_buffer_view])) };
            // SAFETY: the view names the scene index buffer `self.scene.geometry` owns.
            unsafe { cmd.IASetIndexBuffer(Some(&raw const self.scene.geometry.index_buffer_view)) };
            // SAFETY: the signature declares the per-draw CBV at 1, and this mesh's block of the
            // params ring is live for the frame.
            unsafe { cmd.SetGraphicsRootConstantBufferView(1, d.params_gva) };
            // SAFETY: the draw's slice lies inside the scene buffers bound above.
            unsafe {
                cmd.DrawIndexedInstanced(d.index_count, 1, d.index_offset, d.base_vertex, 0);
            }
        } else {
            let r = transparent.record(kind, i);
            let planar_srv = r
                .planar_slot
                .and_then(|s| {
                    self.planar_reflection
                        .as_ref()
                        .map(|set| set.resolve_srv_gpu(s))
                })
                .unwrap_or(transparent.scene_copy_srv_gpu);
            // SAFETY: the view names the record's own vertex buffer, which `r.gpu` owns.
            unsafe { cmd.IASetVertexBuffers(0, Some(&[r.gpu.vertex_buffer_view])) };
            // SAFETY: the view names the record's own index buffer, which `r.gpu` owns.
            unsafe { cmd.IASetIndexBuffer(Some(&raw const r.gpu.index_buffer_view)) };
            let params_gva = r.gpu.params_gva(frame.frame_idx);
            // SAFETY: the signature declares the per-draw CBV at 1, and this frame's params block
            // of the record is live.
            unsafe { cmd.SetGraphicsRootConstantBufferView(1, params_gva) };
            // SAFETY: the SRV heap is set, and the planar resolve or scene snapshot is live.
            unsafe { cmd.set_graphics_srv_table(frame.planar_root, planar_srv) };
            let indices = indices.unwrap_or(0..r.gpu.index_count);
            // SAFETY: the record's buffers and every table its PSO reads are bound, and
            // `indices` lies within its index buffer.
            unsafe {
                cmd.DrawIndexedInstanced(indices.end - indices.start, 1, indices.start, 0, 0);
            }
        }
        self.inc_draw_calls(1);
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
    cmd: &'a ID3D12GraphicsCommandList,
    frame_idx: usize,
    // This frame's view block, and its trace block while the pass traces.
    view_gva: u64,
    rt_params_gva: Option<u64>,
    planar_root: u32,
    textured: bool,
    order: &'a [(Producer, usize)],
    mesh_draws: &'a [GlassMeshDraw],
}

// Set a `(width, height)` viewport at `origin` and a scissor over the whole target.
//
// # Safety
// `cmd` must be in the recording state.
unsafe fn set_viewport(cmd: &ID3D12GraphicsCommandList, (w, h): (u32, u32), origin: [f32; 2]) {
    let vp = D3D12_VIEWPORT {
        TopLeftX: origin[0],
        TopLeftY: origin[1],
        Width: w as f32,
        Height: h as f32,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    };
    let scissor = RECT {
        left: 0,
        top: 0,
        right: i32::saturating_from(w),
        bottom: i32::saturating_from(h),
    };
    // SAFETY: the caller guarantees `cmd` is recording; the viewport slice is live for the call.
    unsafe { cmd.RSSetViewports(&[vp]) };
    // SAFETY: as above, with the scissor slice a live local.
    unsafe { cmd.RSSetScissorRects(&[scissor]) };
}
