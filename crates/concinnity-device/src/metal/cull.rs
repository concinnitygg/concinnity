//! GPU-driven cull support for the Metal frame encoder: per-frame object /
//! draw-args / joint buffer construction, the cull compute pass, and the
//! bindless texture argument buffer.
#![deny(unsafe_op_in_unsafe_fn)]

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::gfx::cull_status::CullStatus;
use concinnity_engine::gfx::frustum::Frustum;
use concinnity_engine::gfx::render_types::CaptureTiles;
use concinnity_engine::gfx::{lod, render_types};
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::shader::programs::abi::cull::metal as cull;
use concinnity_engine::render::shader::programs::abi::cull::{
    CULL_GROUP, SCAN_GROUP, SCATTER_GROUP,
};
use concinnity_engine::render::shader::programs::metal::bindless_textures;
use concinnity_engine::render::temporal::model_history::HistoryMode;
use concinnity_engine::transform::IDENTITY;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSString, ns_string};
use objc2_metal::{
    MTLArgumentEncoder, MTLCommandBuffer as _, MTLComputePassDescriptor, MTLComputePipelineState,
    MTLDevice as _, MTLFunction as _, MTLLibrary as _, MTLRenderPipelineState,
};

use super::builtin_shaders::compute_pipeline;
use super::context::{BINDLESS_TEXTURE_COUNT, DrawRecordCounts, MtlContext};
use super::dispatch::dispatch_groups;
use super::encode::ComputeEncode;
use super::init::pipelines::BucketPipelines;
use super::pipeline::{cull_encode_library, ns_str};
use super::scoped_encoder::ScopedEncoder;
use concinnity_engine::render::shadow::far::far_caster_radius;
use concinnity_engine::render::uniforms::DaylightBlock;
use concinnity_engine::render::uniforms::cull::{
    CullHiz, CullParams, CullView as CullViewParams, ShadowCullParams,
};
use concinnity_engine::render::uniforms::metal::ScatterParams;

// One shadow pass's GPU-driven views: a cull slot per view, its lists packed
// by that view's cull, and the status scratch every view's cull writes in
// turn. Grown in lockstep; empty until first sized.
#[derive(Default)]
pub(crate) struct ShadowViewIcb {
    pub views: Vec<CullSlot>,
    pub status: Option<Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>>,
    // Command capacity of each view's ICB; 0 until first built.
    pub capacity: usize,
}

// One shadow view to cull: its region of the set, the light's frustum, and the
// smallest caster it keeps.
#[derive(Clone, Copy)]
pub(in crate::metal) struct ViewCull {
    pub region: usize,
    pub frustum: Frustum,
    pub min_caster_radius: f32,
}

impl ViewCull {
    // A placeholder slot, never culled.
    fn empty() -> Self {
        Self::every_size(0, Frustum::from_shadow(IDENTITY))
    }

    // A view that keeps casters of every size.
    pub(in crate::metal) fn every_size(region: usize, frustum: Frustum) -> Self {
        Self {
            region,
            frustum,
            min_caster_radius: 0.0,
        }
    }
}

// Command slots for an ICB holding `needed` records: the whole `reserved` count
// while it covers them, else the next power of two so growth rebuilds rarely.
pub(super) fn icb_capacity(needed: usize, reserved: usize) -> usize {
    if needed <= reserved {
        reserved
    } else {
        needed.next_power_of_two()
    }
    .max(64)
}

// GPU-driven main pass and cull state: the pipelines, ICBs, status buffer,
// two-pass occlusion and Hi-Z. Empty in a UI-only world.
pub(crate) struct CullState {
    // True when the GPU-driven main pass exists: a world with 3D scene
    // content. The static draw loop then reads each object from the per-frame
    // `GpuObjectData` buffer and the bindless texture pool. False for a world
    // with no scene content, whose Main pass is a bare clear.
    pub bindless: bool,
    // Bucket 0's main-pass PBR and G-buffer pre-pass pipelines. None for a
    // world with no 3D scene content: the Main pass then encodes as a bare
    // clear and every geometry sub-path early-outs.
    pub main_pipeline: Option<BucketPipelines>,
    // Pipelines for the material buckets, indexed by `shader_bucket - 1`
    // (bucket 0 is `main_pipeline`). `None` until `install_world_shader` builds
    // a deferred bucket when its scene pins; its draws are skipped meanwhile.
    pub world_pipelines:
        concinnity_engine::render::shader::world_pipelines::WorldPipelines<BucketPipelines>,
    // The early decision kernel (`cull.hlsl`). `Some` only when `bindless`
    // is set; every other pipeline here is `Some` exactly when it is.
    pub pipeline: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    // The kernels that pack every cull's kept draws into per-stream ICB lists
    // after its decision dispatch, on the same encoder: the scan
    // (`cull_compact.hlsl`) and the scatter (`cull_encode.metal`).
    pub scan_pipeline: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    pub scatter_pipeline: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    // The main view's group-count scratch, both phases (the late pass reusing it
    // once the early pass's scatter has read it), and the execution range of each
    // stream's list in `icbs` and in `icbs_late`. Grown with `icbs`.
    pub group_counts: Option<Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>>,
    pub ranges: Option<Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>>,
    pub ranges_late: Option<Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>>,
    // How many shader buckets this world routes between: the world Shader
    // count plus each Shader's grass variants. Fixed at init.
    pub bucket_count: usize,
    // The routes and bucket regions every routed cull dispatch reads, its view
    // set per dispatch. The regions follow the runtime draws each frame.
    pub variants: render_types::GpuCullVariants,
    // One indirect command buffer per shader bucket (index = bucket); the
    // cull packs each kept record's draw into its stream's list in its
    // bucket's ICB. Empty until `ensure_icb_capacity` builds them.
    pub icbs: Vec<Retained<ProtocolObject<dyn objc2_metal::MTLIndirectCommandBuffer>>>,
    // Encoder that writes an ICB array into the encode kernel's argument
    // buffer. Every ICB argument buffer (main, the late pass, shadow, mirror) has the
    // same layout, so this one encoder serves them all.
    pub icb_arg_encoder: Option<Retained<ProtocolObject<dyn MTLArgumentEncoder>>>,
    // Argument buffer holding the encoded references to `icbs`.
    pub icb_arg_buffer: Option<Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>>,
    // Command capacity of each of `icbs`; 0 until first built. `icbs_late` +
    // `status_buffer` grow in lockstep with it.
    pub icb_capacity: usize,
    // Records every ICB is sized for when first built (`SceneData::cull_records`),
    // so streamed tiles and chunks fill it rather than regrowing it mid-run.
    pub reserved_records: usize,
    // Second-pass decision kernel for two-pass occlusion. `Some` whenever
    // `pipeline` is; used only when `two_pass_occlusion` is on.
    pub pipeline_late: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    // Per-bucket late (disocclusion) indirect command buffers.
    pub icbs_late: Vec<Retained<ProtocolObject<dyn objc2_metal::MTLIndirectCommandBuffer>>>,
    // Argument buffer wiring `icbs_late` into the encode kernel.
    pub icb_late_arg_buffer: Option<Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>>,
    // Per-object status buffer (one `u32` each): early cull writes it,
    // late cull reads it. Private storage, never CPU-touched.
    pub status_buffer: Option<Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>>,
    // Two-pass Hi-Z occlusion toggle, resolved from
    // `Culling.two_pass_occlusion`.
    pub two_pass_occlusion: bool,
    // Hi-Z (depth-mip pyramid) used by the cull kernel for occlusion culling.
    // Built at the end of `draw_frame`, consumed by the next frame's cull
    // dispatch (projected through `prev_view_proj`).
    pub hiz: Option<super::hiz::HiZResources>,
    // This frame's un-jittered view-projection, captured before `execute_graph`
    // so the late cull can project AABBs against the freshly built pyramid.
    pub cur_view_proj: [[f32; 4]; 4],
    // GPU-driven shadow views, `Some` only on the bindless path with shadows
    // on. The decision kernel writes each view's outcomes, the packing fills the
    // view's ICB lists, and `shadow_bindless_pipeline` executes them. Cascades,
    // spot slices and the far view each have their own ICBs; the far view has
    // its own pipeline for its Depth16Unorm map.
    pub shadow_pipeline: Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    pub shadow_bindless_pipeline: Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
    pub far_shadow_bindless_pipeline: Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
    pub shadow_views: ShadowViewIcb,
    pub spot_views: ShadowViewIcb,
    pub far_view: ShadowViewIcb,
    // One mirror cull ICB per planar plane, culled against the reflected
    // frustum so geometry visible only in the mirror is captured. Grown by
    // `ensure_mirror_icb_capacity`. The single-pass cull's status is scratch.
    pub mirror_slots: Vec<CullSlot>,
    pub mirror_status: Option<Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>>,
    // Command capacity of every `mirror_slots` ICB; 0 until first built.
    pub mirror_icb_capacity: usize,
}

impl CullState {
    // The main pipeline a planar mirror's single stream draws under in place
    // of the default's: the default's fullest grass variant, when the world
    // has one.
    pub(in crate::metal) fn mirror_superset_pipeline(
        &self,
    ) -> Option<&Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
        let bucket = self.world_pipelines.superset_bucket()?;
        Some(&self.world_pipelines.get(bucket as usize)?.main)
    }

    // The live frame's regions over a mirror slot's lists, every bucket drawn;
    // none without a slot culled this frame.
    pub(in crate::metal) fn mirror_regions<'a>(
        &'a self,
        slot: Option<&'a CullSlot>,
    ) -> BucketRegions<'a> {
        BucketRegions {
            variants: &self.variants,
            live: u64::MAX,
            ranges: slot.map(|s| &*s.ranges),
        }
    }
}

// The bucket regions a set of ICBs was encoded with, the buckets its view can
// pick, and where the cull wrote each stream's list: the live frame's, or a
// probe capture's snapshot.
#[derive(Clone, Copy)]
pub(in crate::metal) struct BucketRegions<'a> {
    pub(in crate::metal) variants: &'a render_types::GpuCullVariants,
    // A bit per bucket (see `GpuCullVariants::live_buckets`); the others skip.
    pub(in crate::metal) live: u64,
    // Each stream's `GpuExecutionRange` in the ICBs; `None` before the ICBs
    // are first built.
    pub(in crate::metal) ranges: Option<&'a ProtocolObject<dyn objc2_metal::MTLBuffer>>,
}

impl BucketRegions<'_> {
    // Whether bucket `b`'s list can hold a draw for this view: the default's
    // always, a later bucket's when it takes records and the view can pick it.
    pub(in crate::metal) fn draws(&self, b: usize) -> bool {
        b == 0
            || ((self.live >> b) & 1 != 0
                && self.variants.regions.get(b).is_some_and(|r| !r.is_empty()))
    }

    // Where stream `stream`'s execution range sits in `ranges`.
    pub(in crate::metal) fn range_offset(stream: u32) -> usize {
        stream as usize * size_of::<render_types::GpuExecutionRange>()
    }
}

// One single-stream cull's output (a planar slot's or a shadow view's): an ICB
// the packing writes and the argument buffer wiring it into the scatter.
pub(crate) struct CullSlot {
    pub icb: Retained<ProtocolObject<dyn objc2_metal::MTLIndirectCommandBuffer>>,
    pub arg_buffer: Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>,
    // The slot's group-count scratch and its lists' execution ranges.
    pub group_counts: Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>,
    pub ranges: Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>,
}

// Buffer index the encode kernel expects its `ICBContainer` argument buffer
// at. The argument encoder that fills that argument buffer is built for this
// same index.
pub(super) const CULL_ICB_BUFFER_INDEX: usize = 4;
// The Metal-only scatter's own slots: the index buffers it bakes into each
// command, and its inline `ScatterParams`.
const CULL_INDEX_BUFFER_INDEX: usize = 3;
const CULL_SKINNED_INDEX_BUFFER_INDEX: usize = 6;
const CULL_SCATTER_PARAMS_INDEX: usize = 7;
// The shared kernels' slots, which the scatter reads at the same indices on
// the same encoder.
const CULL_STATUS_BUFFER_INDEX: usize = cull::CULL_STATUS.index;
const CULL_VARIANTS_BUFFER_INDEX: usize = cull::VARIANTS.index;
const CULL_GROUP_COUNTS_BUFFER_INDEX: usize = cull::GROUP_COUNTS.index;
const CULL_RANGES_BUFFER_INDEX: usize = cull::STREAM_COUNTS.index;
const CULL_COMPACT_PARAMS_INDEX: usize = cull::SCAN_PARAMS.index;

// The four texture-pool indices the bindless fragment shader reads for one
// surface. Every map shares one handle-indexed pool, so each index is the
// texture's own handle; a normal-less draw uses the flat-normal slot. Each is
// clamped to `BINDLESS_TEXTURE_COUNT`. Shared by static, instanced and skinned
// records.
pub(super) struct FlatPoolIndices {
    pub albedo: u32,
    pub normal: u32,
    pub emissive: u32,
    pub orm: u32,
}

impl FlatPoolIndices {
    // `rec` with its emissive and ORM indices replaced by the flat-pool ones:
    // the core packers copy the material's raw indices, which Metal caps.
    fn onto(&self, mut rec: render_types::GpuObjectData) -> render_types::GpuObjectData {
        rec.emissive_map_index = self.emissive;
        rec.orm_map_index = self.orm;
        rec
    }
}

pub(super) fn metal_flat_pool_indices(
    texture_count: usize,
    texture_slot: usize,
    normal_map_slot: usize,
    material: &render_types::MaterialUniforms,
) -> FlatPoolIndices {
    use concinnity_engine::gfx::render_types::{albedo_pool_index, normal_pool_index};
    let cap = u32::saturating_from(BINDLESS_TEXTURE_COUNT).saturating_sub(1);
    let tc = u32::saturating_from(texture_count);
    let clamp = |i: u32| i.min(cap);
    // The emissive / ORM indices already carry their final shared-pool handle
    // (cook / the graphics system resolve them, `0` = unset), so they index the
    // pool directly.
    FlatPoolIndices {
        albedo: clamp(albedo_pool_index(texture_slot, tc)),
        normal: clamp(normal_pool_index(normal_map_slot, tc)),
        emissive: clamp(material.emissive_map_index),
        orm: clamp(material.orm_map_index),
    }
}

// One bindless record per cluster instance, in cluster-then-instance order,
// built once at init with bounds from the cluster AABB under each instance's
// model. Separate from the core `instance_object_records` because Metal
// resolves and clamps texture indices through `metal_flat_pool_indices`.
pub(super) fn metal_instance_records(
    clusters: &[render_types::InstancedCluster],
    texture_count: usize,
) -> Vec<render_types::GpuObjectData> {
    let total: usize = clusters.iter().map(|c| c.instances.len()).sum();
    let mut records = Vec::with_capacity(total);
    for cluster in clusters {
        let idx = metal_flat_pool_indices(
            texture_count,
            cluster.texture_slot,
            cluster.normal_map_slot,
            &cluster.material,
        );
        for &model in &cluster.instances {
            let rec = render_types::pack_instance_record(cluster, model, idx.albedo, idx.normal);
            records.push(idx.onto(rec));
        }
    }
    records
}

// One bindless record for a skinned object: the core `pack_skinned_record`
// with its texture indices replaced by Metal's flat-pool convention.
pub(super) fn metal_skinned_record(
    obj: &render_types::SkinnedDrawObject,
    texture_count: usize,
) -> render_types::GpuObjectData {
    let idx = metal_flat_pool_indices(
        texture_count,
        obj.texture_slot,
        obj.normal_map_slot,
        &obj.material,
    );
    idx.onto(render_types::pack_skinned_record(
        obj, idx.albedo, idx.normal,
    ))
}

// A static draw's object record, addressing the pool the same way the instance
// and skinned records do.
fn metal_object_record(
    obj: &render_types::DrawObject,
    texture_count: usize,
) -> render_types::GpuObjectData {
    let idx = metal_flat_pool_indices(
        texture_count,
        obj.texture_slot,
        obj.normal_map_slot,
        &obj.material,
    );
    idx.onto(render_types::pack_object_record(
        obj, idx.albedo, idx.normal,
    ))
}

// Copy as much of `src` as `dst` holds.
fn copy_prefix<T: Copy>(dst: &mut [T], src: &[T]) {
    let n = dst.len().min(src.len());
    dst[..n].copy_from_slice(&src[..n]);
}

// One frame's packed cull records: the ring slot buffers both the cull and the
// main pass bind, how long the static draws took to pack, and what the records
// hand to the camera view's cull and to one shadow view's.
pub(super) struct RecordBuffers {
    pub objects: Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>,
    pub draw_args: Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>,
    pub packing: concinnity_core::fanout::FanOutTiming,
    pub counts: concinnity_engine::profile::ContentCounts,
}

// The per-frame cull IO buffers: the packed DrawObject records the kernel tests
// and the indirect draw-args table it reads each survivor's index range from.
#[derive(Clone, Copy)]
pub(in crate::metal) struct CullSceneBuffers<'a> {
    pub object_buffer: &'a ProtocolObject<dyn objc2_metal::MTLBuffer>,
    pub draw_args_buffer: &'a ProtocolObject<dyn objc2_metal::MTLBuffer>,
    // The record set the two buffers hold. Drives the dispatch width, so the
    // kernel never reads past a snapshot the live draw list has since outgrown.
    pub counts: DrawRecordCounts,
}

// The camera the cull kernel tests records against: the frustum planes plus the
// eye position for the distance-based LOD pick, and the planet sky the eye's
// view is lit by, which picks each draw's grass variant.
#[derive(Clone, Copy)]
pub(in crate::metal) struct CullView<'a> {
    pub(in crate::metal) frustum: &'a Frustum,
    pub(in crate::metal) cam_pos: [f32; 3],
    pub(in crate::metal) daylight: &'a DaylightBlock,
    // The routes and regions of the record set being culled.
    pub(in crate::metal) variants: &'a render_types::GpuCullVariants,
    // The records `[first, end)` the view leaves out.
    pub(in crate::metal) exclude: [u32; 2],
    // The coarse grid a capture draws planet tiles through; `None` draws
    // their own.
    pub(in crate::metal) capture_tiles: Option<CaptureTiles>,
}

// The output the cull kernel encodes survivors into: the target ICB, its
// argument buffer, and the per-object status scratch it writes each record's
// cull outcome to.
#[derive(Clone, Copy)]
struct CullOutputTarget<'a> {
    // One ICB per shader bucket, encoded at matching indices in `arg_buf`;
    // the dispatch's `bucket_count` is this slice's length. Single-stream
    // dispatches (the mirror cull) pass one.
    icbs: &'a [Retained<ProtocolObject<dyn objc2_metal::MTLIndirectCommandBuffer>>],
    arg_buf: &'a Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>,
    status: &'a Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>,
    // The group-count scratch the decision and the packing share, and where
    // the scan writes each stream's execution range.
    group_counts: &'a ProtocolObject<dyn objc2_metal::MTLBuffer>,
    ranges: &'a ProtocolObject<dyn objc2_metal::MTLBuffer>,
}

// One cull's packing on the encoder its decision ran on: the records it
// covered and the outcome it keeps.
#[derive(Clone, Copy)]
struct Packing {
    object_count: usize,
    skinned_base: usize,
    bucket_count: usize,
    drawn: u32,
    capture_tiles: Option<CaptureTiles>,
}

// One planar mirror's cull: the frame's object records, the mirror frustum and
// reflected eye to test them against, the mirror slot whose ICB receives the
// survivors, and where the dispatch sits in the planar pass's timing span.
#[derive(Clone, Copy)]
pub(in crate::metal) struct MirrorCull<'a> {
    pub(in crate::metal) object_buffer: &'a ProtocolObject<dyn objc2_metal::MTLBuffer>,
    pub(in crate::metal) draw_args_buffer: &'a ProtocolObject<dyn objc2_metal::MTLBuffer>,
    pub(in crate::metal) frustum: &'a Frustum,
    pub(in crate::metal) eye: [f32; 3],
    pub(in crate::metal) slot: usize,
    pub(in crate::metal) timer: super::pass_timing::PassTimer,
    // The records `[first, end)` the view leaves out.
    pub(in crate::metal) exclude: [u32; 2],
    // The coarse grid the capture draws planet tiles through.
    pub(in crate::metal) capture_tiles: Option<CaptureTiles>,
}

// Per-dispatch cull knobs: whether to consult the Hi-Z pyramid (off for the
// mirror cull, whose pyramid is the wrong screen space), where the dispatch sits
// in a pass's timing span, and the encoder debug label.
#[derive(Clone, Copy)]
struct CullDispatchOptions<'a> {
    use_hiz: bool,
    timing: super::pass_timing::PassTimer,
    label: &'a NSString,
}

impl MtlContext {
    // This frame's joint-palette buffers, one per skinned object, from the
    // persistent ring at `ring_slot`. Empty without skinned meshes.
    pub(super) fn build_joint_buffers(
        &mut self,
        ring_slot: usize,
    ) -> RenderResult<Vec<Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>>> {
        self.rings.joint.write_all(
            &self.hw.device,
            ring_slot,
            &self.state.skinned.joint_matrices,
        )
    }

    // Build this frame's per-object morph-weight buffers, from the same ring
    // slot as the joint palettes. The skin kernel reads them as a plain buffer
    // rather than inline constants, so the encoder binds a resource that lives
    // for the whole frame, which a parallel per-pass encoder needs.
    pub(super) fn build_morph_weight_buffers(
        &mut self,
        ring_slot: usize,
    ) -> RenderResult<Vec<Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>>> {
        self.rings.joint.write_weights(
            &self.hw.device,
            ring_slot,
            &self.state.skinned.morph_weights,
        )
    }

    // Pack this frame's cull records into ring slot `ring_slot`, indexed by
    // `[[base_instance]]`: static objects (every frame, across the job pool once
    // that pays), instances (only into stale slots, with LOD slices following
    // the camera), then skinned objects. `None` with nothing to draw.
    pub(super) fn build_record_buffers(
        &mut self,
        ring_slot: usize,
        cam_pos: [f32; 3],
        history: HistoryMode,
    ) -> RenderResult<Option<RecordBuffers>> {
        use concinnity_engine::gfx::render_types::{GpuDrawArgs, GpuObjectData, draw_args_flags};
        use concinnity_engine::render::record_pack::{PackView, StaticPack};
        let n_cull = self.cull_count();
        if n_cull == 0 {
            return Ok(None);
        }
        let n_static = self.state.draw.objects.len();
        let n_instances = self.state.draw.n_instances;
        let view = PackView {
            cam_pos,
            mesh_glass_active: self.mesh_glass_active(),
            horizon: self
                .state
                .horizon_occluder
                .and_then(|o| o.seen_from(cam_pos)),
            routes: self.cull.world_pipelines.routes(),
        };
        let texture_count = self.scene.textures.len();
        let (objects, objects_fresh) = self.rings.object.slot_fresh(
            &self.hw.device,
            ring_slot,
            n_cull * size_of::<GpuObjectData>(),
        )?;
        let (draw_args, args_fresh) = self.rings.draw_args.slot_fresh(
            &self.hw.device,
            ring_slot,
            n_cull * size_of::<GpuDrawArgs>(),
        )?;
        // SAFETY: the frames-in-flight fence retired this ring slot's last GPU
        // read before this frame acquired it (the probe bake's reserved slot is
        // only built before its capture is submitted), and these are the only
        // views of either buffer until this function returns.
        let records =
            unsafe { super::frame_rings::records_mut::<GpuObjectData>(&objects, n_cull) }?;
        // SAFETY: as above, for the draw-args ring's slot.
        let args = unsafe { super::frame_rings::records_mut::<GpuDrawArgs>(&draw_args, n_cull) }?;
        let (static_records, tail_records) = records.split_at_mut(n_static.min(n_cull));
        let (static_args, tail_args) = args.split_at_mut(n_static.min(n_cull));

        let model_history = self.state.model_history.get_mut();
        model_history.begin(history, n_cull);
        let crate::record_pack::Packed {
            timing: packing,
            mut counts,
        } = self.rings.packer.pack(
            StaticPack {
                objects: &self.state.draw.objects,
                records: static_records,
                args: static_args,
                history: model_history.window(),
            },
            &view,
            &|obj| metal_object_record(obj, texture_count),
        );

        // The instance tail, in `instanced.records` order. It moves when the
        // static list grows, so a slot's copy is keyed by where it starts.
        let n_instances = n_instances.min(tail_records.len());
        let (instance_records, skinned_records) = tail_records.split_at_mut(n_instances);
        let (instance_args, skinned_args) = tail_args.split_at_mut(n_instances);
        if n_instances > 0 {
            let fresh = objects_fresh || args_fresh;
            if self
                .rings
                .instance_tail
                .take(ring_slot, n_static as u64, fresh)
            {
                copy_prefix(instance_records, &self.instanced.records);
                copy_prefix(instance_args, &self.instanced.draw_args);
            }
            counts.add_fixed_instances(&self.instanced.clusters);
            if self.instanced.any_lod {
                lod::for_each_instance_lod(
                    &self.instanced.clusters,
                    cam_pos,
                    |record, index_offset, index_count| {
                        if let Some(rec) = instance_args.get_mut(record) {
                            counts.add_instance(index_count);
                            rec.index_offset = u32::saturating_from(index_offset);
                            rec.index_count = u32::saturating_from(index_count);
                        }
                    },
                );
            }
        }

        // One record per skinned object, drawn rigidly from the deformed buffer
        // through the skinned index buffer with base_vertex 0.
        let skinned_base = n_static + n_instances;
        // The runtime draws past the build-time ones, which every bucket past
        // the default can take, and the record set the default executes.
        let n_built = self.state.draw.n_objects.min(n_static);
        self.cull.variants.cover_runtime(
            self.cull.world_pipelines.bucket_count(),
            n_cull,
            n_built..n_static,
        );
        let skinned = self
            .state
            .skinned
            .draw_objects
            .iter()
            .take(self.state.draw.n_skinned);
        for (k, (obj, (rec, arg))) in skinned
            .zip(skinned_records.iter_mut().zip(skinned_args.iter_mut()))
            .enumerate()
        {
            *rec = metal_skinned_record(obj, texture_count);
            let (index_offset, index_count) =
                obj.active_lod(lod::skinned_camera_distance(obj, cam_pos));
            let packed = GpuDrawArgs {
                index_count: u32::saturating_from(index_count),
                index_offset: u32::saturating_from(index_offset),
                base_vertex: 0,
                flags: draw_args_flags(obj.visible, true, true)
                    | model_history.skinned_flags(skinned_base + k, k),
            };
            counts.add_record(concinnity_engine::profile::ContentKind::Skinned, &packed);
            *arg = packed;
        }
        Ok(Some(RecordBuffers {
            objects,
            draw_args,
            packing,
            counts,
        }))
    }

    // Encode the GPU-driven cull: test each record and pack the kept indexed
    // draws into one ICB list per stream. A no-op without a cull pipeline or
    // geometry.
    pub(in crate::metal) fn encode_cull(
        &self,
        cmd_buf: &ProtocolObject<dyn objc2_metal::MTLCommandBuffer>,
        object_buffer: &ProtocolObject<dyn objc2_metal::MTLBuffer>,
        draw_args_buffer: &ProtocolObject<dyn objc2_metal::MTLBuffer>,
        view: CullView<'_>,
        counts: DrawRecordCounts,
    ) -> RenderResult<()> {
        let (Some(arg_buf), Some(status), Some(group_counts), Some(ranges)) = (
            &self.cull.icb_arg_buffer,
            &self.cull.status_buffer,
            &self.cull.group_counts,
            &self.cull.ranges,
        ) else {
            return Ok(());
        };
        if self.cull.icbs.is_empty() {
            return Ok(());
        }
        self.encode_cull_into(
            cmd_buf,
            CullSceneBuffers {
                object_buffer,
                draw_args_buffer,
                counts,
            },
            view,
            CullOutputTarget {
                icbs: &self.cull.icbs,
                arg_buf,
                status,
                group_counts,
                ranges,
            },
            CullDispatchOptions {
                use_hiz: true,
                timing: super::pass_timing::PassTimer::Whole(
                    super::pass_timing::PassId::Cull.timing(),
                ),
                label: ns_string!("cull main"),
            },
        )?;
        Ok(())
    }

    // Encode an early cull for planar slot `slot` against the reflected
    // `frustum`, into that slot's mirror ICB. Hi-Z is off since the pyramid is
    // in the main camera's screen space.
    pub(in crate::metal) fn encode_mirror_cull(
        &self,
        cmd_buf: &ProtocolObject<dyn objc2_metal::MTLCommandBuffer>,
        cull: MirrorCull<'_>,
    ) -> RenderResult<()> {
        let MirrorCull {
            object_buffer,
            draw_args_buffer,
            frustum,
            eye,
            slot,
            timer,
            exclude,
            capture_tiles,
        } = cull;
        let (Some(mirror), Some(status)) =
            (self.cull.mirror_slots.get(slot), &self.cull.mirror_status)
        else {
            return Ok(());
        };
        self.encode_cull_into(
            cmd_buf,
            CullSceneBuffers {
                object_buffer,
                draw_args_buffer,
                counts: self.draw_record_counts(),
            },
            CullView {
                frustum,
                cam_pos: eye,
                daylight: &self.state.view.daylight,
                variants: &self.cull.variants,
                exclude,
                capture_tiles,
            },
            CullOutputTarget {
                icbs: std::slice::from_ref(&mirror.icb),
                arg_buf: &mirror.arg_buffer,
                status,
                group_counts: &mirror.group_counts,
                ranges: &mirror.ranges,
            },
            CullDispatchOptions {
                use_hiz: false,
                timing: timer,
                label: ns_string!("mirror cull"),
            },
        )
    }

    // `base`'s variant block for a view lit by `daylight`, the grass handing
    // over to the canopy where this frame's blades do.
    fn view_variants(
        &self,
        base: &render_types::GpuCullVariants,
        daylight: &DaylightBlock,
    ) -> render_types::GpuCullVariants {
        let mut variants = *base;
        variants.set_view(
            self.grass_lod.map_or(0.0, |l| l.fade_start()),
            &daylight.variant_sky(),
        );
        variants
    }

    // A probe capture's snapshot `variants` over the main ICBs its faces cull
    // into, drawing only the buckets its faces (lit by no planet sky) can pick.
    pub(in crate::metal) fn probe_regions<'a>(
        &'a self,
        variants: &'a render_types::GpuCullVariants,
    ) -> BucketRegions<'a> {
        let live = variants.live_buckets(
            self.cull.world_pipelines.bucket_count(),
            &DaylightBlock::OFF.variant_sky(),
        );
        BucketRegions {
            variants,
            live,
            ranges: self.cull.ranges.as_deref(),
        }
    }

    // The live frame's regions for the main view over the early pass's lists,
    // drawing only the buckets that view can pick.
    pub(in crate::metal) fn main_regions(&self) -> BucketRegions<'_> {
        let live = self.cull.variants.live_buckets(
            self.cull.world_pipelines.bucket_count(),
            &self.state.view.daylight.variant_sky(),
        );
        BucketRegions {
            variants: &self.cull.variants,
            live,
            ranges: self.cull.ranges.as_deref(),
        }
    }

    // The shared body of every early cull: test each record, then pack the kept
    // ones into their streams' lists. A no-op without a cull pipeline or
    // geometry.
    fn encode_cull_into(
        &self,
        cmd_buf: &ProtocolObject<dyn objc2_metal::MTLCommandBuffer>,
        scene: CullSceneBuffers<'_>,
        view: CullView<'_>,
        target: CullOutputTarget<'_>,
        options: CullDispatchOptions<'_>,
    ) -> RenderResult<()> {
        let CullSceneBuffers {
            object_buffer,
            draw_args_buffer,
            counts,
        } = scene;
        let CullView {
            frustum,
            cam_pos,
            daylight,
            variants,
            exclude: [exclude_first, exclude_end],
            capture_tiles,
        } = view;
        let CullOutputTarget {
            icbs,
            arg_buf,
            status,
            group_counts,
            ranges,
        } = target;
        let CullDispatchOptions {
            use_hiz,
            timing,
            label,
        } = options;
        use objc2_metal::{MTLComputeCommandEncoder as _, MTLResourceUsage};
        let Some(pipeline) = &self.cull.pipeline else {
            return Ok(());
        };
        // Static objects + folded instances: the kernel tests one thread per
        // record and encodes survivors into the ICB.
        let object_count = counts.total;
        if object_count == 0 {
            return Ok(());
        }

        let planes = frustum.packed_planes();
        // Hi-Z is enabled only with `use_hiz`, a valid pyramid and the resource.
        // The texture binds whenever it exists so `texture(0)` resolves.
        let (hiz_tex, hiz_size, hiz_mip_count, hiz_enabled) = match self.cull.hiz.as_ref() {
            Some(h) => (
                Some(h.texture.as_ref()),
                [h.width as f32, h.height as f32],
                h.mip_count,
                u32::from(use_hiz && self.state.planner.temporal().occlusion().valid()),
            ),
            None => (None, [1.0, 1.0], 1, 0u32),
        };
        let cull_uniforms = CullParams {
            view: CullViewParams {
                planes,
                object_count: u32::saturating_from(object_count),
                bucket_count: u32::saturating_from(icbs.len()),
                skinned_base: u32::saturating_from(counts.skinned_base),
                exclude_first,
                exclude_end,
                cam_pos,
            },
            hiz: CullHiz {
                prev_view_proj: self.state.planner.temporal().occlusion().prev_view_proj(),
                hiz_size,
                hiz_mip_count,
                hiz_enabled,
            },
        };

        let cull_pass_desc = MTLComputePassDescriptor::new();
        if let Some(t) = &self.diagnostics.pass_timing {
            t.attach_compute_timer(&cull_pass_desc, timing);
        }
        let enc = ScopedEncoder::new(
            cmd_buf
                .computeCommandEncoderWithDescriptor(&cull_pass_desc)
                .ok_or_else(|| RenderError::Other("failed to get compute encoder".to_string()))?,
            label,
        );
        enc.set_pipeline(pipeline);
        enc.set_buffer(object_buffer, 0, cull::OBJECTS.index);
        enc.set_buffer(draw_args_buffer, 0, cull::DRAW_ARGS.index);
        enc.set_value(&cull_uniforms, cull::CULL.index);
        enc.set_buffer(&self.scene.index_buffer, 0, CULL_INDEX_BUFFER_INDEX);
        enc.set_buffer(arg_buf, 0, CULL_ICB_BUFFER_INDEX);
        // Per-object cull status: the decision kernel writes it, the encode
        // kernel reads it back. The main cull's status is read again by the late pass
        // under two-pass occlusion; the mirror cull's shared scratch is not.
        enc.set_buffer(status, 0, CULL_STATUS_BUFFER_INDEX);
        // Bound unconditionally since Metal requires referenced buffers; the
        // static index buffer stands in without skinned geometry.
        enc.set_buffer(
            self.skinned_index_or_placeholder(),
            0,
            CULL_SKINNED_INDEX_BUFFER_INDEX,
        );
        // The routes and regions for this view: the decision kernel picks each
        // record's bucket, the encode kernel writes it where its regions say.
        enc.set_value(
            &self.view_variants(variants, daylight),
            CULL_VARIANTS_BUFFER_INDEX,
        );
        // Hi-Z depth pyramid at texture(0). Bound directly (not via an
        // argument buffer), so Metal tracks its residency automatically.
        // Always bound when present; `hiz_enabled` decides whether it's read.
        if let Some(tex) = hiz_tex {
            enc.set_texture(tex, cull::HIZ.index);
        }
        // The encode kernel writes draw commands into the ICBs through the
        // argument buffer, so each must be declared resident for the pass.
        for icb in icbs {
            enc.useResource_usage(ProtocolObject::from_ref(&**icb), MTLResourceUsage::Write);
        }

        enc.set_buffer(group_counts, 0, CULL_GROUP_COUNTS_BUFFER_INDEX);
        enc.set_buffer(ranges, 0, CULL_RANGES_BUFFER_INDEX);
        dispatch_groups(
            &enc,
            [
                render_types::cull_groups(u32::saturating_from(object_count)),
                1,
                1,
            ],
            CULL_GROUP,
        );
        self.encode_packing(
            &enc,
            Packing {
                object_count,
                skinned_base: counts.skinned_base,
                bucket_count: icbs.len(),
                drawn: CullStatus::DRAWN,
                capture_tiles,
            },
        );
        Ok(())
    }

    // Pack the cull just dispatched on `enc` into its ICBs' lists: scan its
    // group counts into each stream's execution range, then scatter its kept
    // records' draws, each list in record order. The decision's buffers stay
    // bound; dispatches on one encoder run in order.
    fn encode_packing(
        &self,
        enc: &ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>,
        packing: Packing,
    ) {
        let (Some(scan), Some(scatter)) = (&self.cull.scan_pipeline, &self.cull.scatter_pipeline)
        else {
            return;
        };
        let Packing {
            object_count,
            skinned_base,
            bucket_count,
            drawn,
            capture_tiles,
        } = packing;
        let bucket_count = u32::saturating_from(bucket_count.max(1));
        enc.set_pipeline(scan);
        enc.set_value(
            &render_types::GpuCompactParams {
                object_count: u32::saturating_from(object_count),
                bucket_count,
                skinned_base: u32::saturating_from(skinned_base),
                drawn,
                ..Default::default()
            },
            CULL_COMPACT_PARAMS_INDEX,
        );
        dispatch_groups(
            enc,
            [render_types::scan_groups(bucket_count), 1, 1],
            SCAN_GROUP,
        );
        enc.set_pipeline(scatter);
        enc.set_value(
            &ScatterParams {
                object_count: u32::saturating_from(object_count),
                skinned_base: u32::saturating_from(skinned_base),
                bucket_count,
                draw_status: drawn,
                coarse_offset: 0,
                coarse_count: 0,
                full_count: 0,
                _pad: 0,
            }
            .with_capture_tiles(capture_tiles),
            CULL_SCATTER_PARAMS_INDEX,
        );
        dispatch_groups(
            enc,
            [
                render_types::cull_groups(u32::saturating_from(object_count)),
                1,
                1,
            ],
            SCATTER_GROUP,
        );
    }

    // Encode the late cull for two-pass occlusion, after `HizEarly` rebuilt the
    // pyramid from early depth: re-test the `HIZ_CANDIDATE` records through this
    // frame's view-projection and pack the visible ones into `icbs_late` for
    // `MainLate`.
    pub(in crate::metal) fn encode_cull_late(
        &self,
        cmd_buf: &ProtocolObject<dyn objc2_metal::MTLCommandBuffer>,
        object_buffer: &ProtocolObject<dyn objc2_metal::MTLBuffer>,
        draw_args_buffer: &ProtocolObject<dyn objc2_metal::MTLBuffer>,
        frustum: &Frustum,
        cam_pos: [f32; 3],
    ) -> RenderResult<u32> {
        use objc2_metal::{MTLComputeCommandEncoder as _, MTLResourceUsage};
        let (Some(pipeline), Some(arg_buf), Some(status), Some(hiz)) = (
            &self.cull.pipeline_late,
            &self.cull.icb_late_arg_buffer,
            &self.cull.status_buffer,
            self.cull.hiz.as_ref(),
        ) else {
            return Ok(0);
        };
        let (Some(group_counts), Some(ranges)) = (&self.cull.group_counts, &self.cull.ranges_late)
        else {
            return Ok(0);
        };
        if self.cull.icbs_late.is_empty() {
            return Ok(0);
        }
        // Static objects + folded instances re-tested against the fresh Hi-Z
        // pyramid; same record count as the early pass.
        let object_count = self.cull_count();
        if object_count == 0 {
            return Ok(0);
        }

        // Frustum planes are unused by the late kernel (candidates already
        // passed the frustum test in the early pass) but the uniform layout is shared,
        // so pack them anyway for a clean struct.
        let planes = frustum.packed_planes();
        // Project AABBs through this frame's un-jittered VP: it matches the
        // pyramid we just rebuilt from this frame's depth. `hiz_enabled = 1`:
        // the `HizEarly` pass always precedes this dispatch in the graph, so a
        // valid pyramid is guaranteed (the kernel still guards defensively).
        let skinned_base = u32::saturating_from(self.skinned_record_base());
        let cull_uniforms = CullParams {
            view: CullViewParams {
                planes,
                object_count: u32::saturating_from(object_count),
                bucket_count: u32::saturating_from(self.cull.icbs_late.len()),
                skinned_base,
                exclude_first: 0,
                exclude_end: 0,
                cam_pos,
            },
            hiz: CullHiz {
                prev_view_proj: self.cull.cur_view_proj,
                hiz_size: [hiz.width as f32, hiz.height as f32],
                hiz_mip_count: hiz.mip_count,
                hiz_enabled: 1,
            },
        };

        let cull_pass_desc = MTLComputePassDescriptor::new();
        if let Some(t) = &self.diagnostics.pass_timing {
            t.attach_compute(&cull_pass_desc, super::pass_timing::PassId::CullLate);
        }
        let enc = ScopedEncoder::new(
            cmd_buf
                .computeCommandEncoderWithDescriptor(&cull_pass_desc)
                .ok_or_else(|| RenderError::Other("failed to get compute encoder".to_string()))?,
            ns_string!("cull late"),
        );
        enc.set_pipeline(pipeline);
        enc.set_buffer(object_buffer, 0, cull::OBJECTS.index);
        enc.set_buffer(draw_args_buffer, 0, cull::DRAW_ARGS.index);
        enc.set_value(&cull_uniforms, cull::CULL.index);
        enc.set_buffer(&self.scene.index_buffer, 0, CULL_INDEX_BUFFER_INDEX);
        enc.set_buffer(arg_buf, 0, CULL_ICB_BUFFER_INDEX);
        enc.set_buffer(status, 0, CULL_STATUS_BUFFER_INDEX);
        // Skinned index buffer at buffer(6); see encode_cull. The late pass
        // of two-pass occlusion re-tests the same records, so the skinned
        // tail is handled here too.
        enc.set_buffer(
            self.skinned_index_or_placeholder(),
            0,
            CULL_SKINNED_INDEX_BUFFER_INDEX,
        );
        enc.set_value(
            &self.view_variants(&self.cull.variants, &self.state.view.daylight),
            CULL_VARIANTS_BUFFER_INDEX,
        );
        enc.set_texture(hiz.texture.as_ref(), cull::HIZ.index);
        // The encode kernel writes draw commands into the late ICBs through
        // the argument buffer, so each must be declared resident here too.
        for icb in &self.cull.icbs_late {
            enc.useResource_usage(ProtocolObject::from_ref(&**icb), MTLResourceUsage::Write);
        }

        enc.set_buffer(group_counts, 0, CULL_GROUP_COUNTS_BUFFER_INDEX);
        enc.set_buffer(ranges, 0, CULL_RANGES_BUFFER_INDEX);
        dispatch_groups(
            &enc,
            [
                render_types::cull_groups(u32::saturating_from(object_count)),
                1,
                1,
            ],
            CULL_GROUP,
        );
        self.encode_packing(
            &enc,
            Packing {
                object_count,
                skinned_base: self.skinned_record_base(),
                bucket_count: self.cull.icbs_late.len(),
                drawn: CullStatus::REDRAW,
                capture_tiles: None,
            },
        );
        Ok(0)
    }

    // Encode the shadow culls for each re-rendered cascade and spot slice:
    // frustum-test every record against the light frustum and pack the kept ones
    // into the view's ICB lists. Runs in the Cull pass's command buffer, which
    // commits before the shadow passes, and the views' serial dispatches keep
    // each packing ahead of the next view's overwrite.
    pub(in crate::metal) fn encode_shadow_culls(
        &self,
        cmd_buf: &ProtocolObject<dyn objc2_metal::MTLCommandBuffer>,
        object_buffer: &ProtocolObject<dyn objc2_metal::MTLBuffer>,
        draw_args_buffer: &ProtocolObject<dyn objc2_metal::MTLBuffer>,
    ) -> RenderResult<()> {
        use concinnity_engine::gfx::render_types::{MAX_SHADOWED_SPOTS, NUM_SHADOW_CASCADES};
        let Some(pipeline) = &self.cull.shadow_pipeline else {
            return Ok(());
        };
        if self.cull_count() == 0
            || (self.cull.shadow_views.views.is_empty()
                && self.cull.spot_views.views.is_empty()
                && self.cull.far_view.views.is_empty())
        {
            return Ok(());
        }

        let counts = self.draw_record_counts();
        let enc = self.begin_shadow_culls(
            cmd_buf,
            &CullSceneBuffers {
                object_buffer,
                draw_args_buffer,
                counts,
            },
        )?;

        // Same cascade set the shadow render pass refreshes this frame; a skipped
        // cascade keeps its prior depth slice, so its cull dispatch + ICB lists
        // are left untouched. An empty set culls none.
        let mask = self.state.planner.shadow.cascade_mask;
        let mut cascades = [ViewCull::empty(); NUM_SHADOW_CASCADES];
        let mut kept = 0;
        for c in 0..NUM_SHADOW_CASCADES {
            if mask & (1u32 << c) == 0 {
                continue;
            }
            cascades[kept] = ViewCull::every_size(c, self.state.planner.shadow.cascade_cull(c));
            kept += 1;
        }
        self.encode_view_culls(
            &enc,
            pipeline,
            &self.cull.shadow_views,
            &cascades[..kept],
            counts,
        );

        let mut spots = [ViewCull::empty(); MAX_SHADOWED_SPOTS];
        let mut kept = 0;
        for slice in self.spot_shadow.refreshed_slices() {
            spots[kept] =
                ViewCull::every_size(slice as usize, self.spot_shadow.frusta[slice as usize]);
            kept += 1;
        }
        self.encode_view_culls(
            &enc,
            pipeline,
            &self.cull.spot_views,
            &spots[..kept],
            counts,
        );

        // The far view culls only on the frames it redraws; otherwise its lists
        // keep the draws its map was last drawn from.
        let shadow = &self.state.planner.shadow;
        if shadow.far_draw {
            let far = &shadow.uniforms.far;
            let view = ViewCull {
                region: 0,
                frustum: Frustum::from_shadow(far.light_vp),
                min_caster_radius: far_caster_radius(far),
            };
            self.encode_view_culls(&enc, pipeline, &self.cull.far_view, &[view], counts);
        }
        Ok(())
    }

    // Open a compute pass for shadow view culls over `scene`, with everything
    // its views share bound.
    pub(in crate::metal) fn begin_shadow_culls(
        &self,
        cmd_buf: &ProtocolObject<dyn objc2_metal::MTLCommandBuffer>,
        scene: &CullSceneBuffers<'_>,
    ) -> RenderResult<ScopedEncoder<dyn objc2_metal::MTLComputeCommandEncoder>> {
        let cull_pass_desc = MTLComputePassDescriptor::new();
        let enc = ScopedEncoder::new(
            cmd_buf
                .computeCommandEncoderWithDescriptor(&cull_pass_desc)
                .ok_or_else(|| {
                    RenderError::Other("failed to get shadow cull compute encoder".to_string())
                })?,
            ns_string!("shadow cull"),
        );
        enc.set_buffer(scene.object_buffer, 0, cull::OBJECTS.index);
        enc.set_buffer(scene.draw_args_buffer, 0, cull::DRAW_ARGS.index);
        enc.set_buffer(&self.scene.index_buffer, 0, CULL_INDEX_BUFFER_INDEX);
        // Skinned index buffer at buffer(6); the scatter bakes it into the
        // skinned-tail commands exactly like the main cull.
        enc.set_buffer(
            self.skinned_index_or_placeholder(),
            0,
            CULL_SKINNED_INDEX_BUFFER_INDEX,
        );
        // The scatter declares the variant block; a single stream never reads
        // it.
        enc.set_value(&self.cull.variants, CULL_VARIANTS_BUFFER_INDEX);
        Ok(enc)
    }

    // One view set's decision dispatches, one per view of
    // `views`, each followed by its packing into the view's ICB lists, over the
    // `counts` records of the scene `begin_shadow_culls` bound. A no-op for a
    // set not yet sized.
    pub(in crate::metal) fn encode_view_culls(
        &self,
        enc: &ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>,
        pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
        set: &ShadowViewIcb,
        views: &[ViewCull],
        counts: DrawRecordCounts,
    ) {
        use objc2_metal::{MTLComputeCommandEncoder as _, MTLResourceUsage};
        let Some(status) = &set.status else {
            return;
        };
        let DrawRecordCounts {
            total: object_count,
            skinned_base,
        } = counts;
        enc.set_buffer(status, 0, CULL_STATUS_BUFFER_INDEX);
        for view in views {
            let Some(slot) = set.views.get(view.region) else {
                continue;
            };
            enc.set_pipeline(pipeline);
            enc.set_buffer(&slot.arg_buffer, 0, CULL_ICB_BUFFER_INDEX);
            enc.set_buffer(&slot.group_counts, 0, CULL_GROUP_COUNTS_BUFFER_INDEX);
            enc.set_buffer(&slot.ranges, 0, CULL_RANGES_BUFFER_INDEX);
            // The scatter writes draw commands into the ICB through the
            // argument buffer, so it must be resident for the compute pass.
            enc.useResource_usage(
                ProtocolObject::from_ref(&*slot.icb),
                MTLResourceUsage::Write,
            );
            let params = ShadowCullParams::new(
                &view.frustum,
                u32::saturating_from(object_count),
                u32::saturating_from(skinned_base),
                view.min_caster_radius,
            );
            enc.set_value(&params, cull::CULL.index);
            dispatch_groups(
                enc,
                [
                    render_types::cull_groups(u32::saturating_from(object_count)),
                    1,
                    1,
                ],
                CULL_GROUP,
            );
            self.encode_packing(
                enc,
                Packing {
                    object_count,
                    skinned_base,
                    bucket_count: 1,
                    drawn: CullStatus::DRAWN,
                    capture_tiles: None,
                },
            );
        }
    }

    // The `BindlessTextures` block's members ahead of the pool, with their ids:
    // the shadow maps, the two IBL cubes, the screen-space indirect light, the
    // probe cube array, the LTC tables, the clouds' shadow map and the far
    // shadow map.
    fn bindless_fixed_members(
        &self,
    ) -> [(usize, &ProtocolObject<dyn objc2_metal::MTLTexture>); bindless_textures::FIXED] {
        use bindless_textures as ids;
        [
            (ids::SHADOW_MAP, &*self.shadow.map),
            (ids::IRRADIANCE_CUBE, &*self.scene.env_map.irradiance),
            (ids::PREFILTER_CUBE, &*self.scene.env_map.prefilter),
            (ids::SCREEN_INDIRECT, self.screen_indirect_texture()),
            (ids::PROBE_CUBES, self.probe.cubes.texture()),
            (ids::SPOT_SHADOW_MAP, &*self.spot_shadow.map),
            (ids::LTC_MATRIX, &*self.scene.ltc_matrix_texture),
            (ids::LTC_MAGNITUDE, &*self.scene.ltc_magnitude_texture),
            (ids::CLOUD_SHADOW, self.cloud_shadow_texture()),
            (ids::FAR_SHADOW_MAP, self.shadow.far_texture()),
        ]
    }

    // The identity of everything the `BindlessTextures` block names outside the
    // shared pool, plus the pool's own generation. Two frames that agree on
    // this would write byte-identical argument buffers, so a ring slot already
    // holding it can be left alone.
    pub(super) fn bindless_texture_signature(&self) -> u64 {
        let mut sig = super::bindless_args::Signature::new();
        sig.push_u64(self.arg_buffers.texture_epoch);
        sig.push_u64(self.scene.textures.len() as u64);
        for tex in &self.scene.fallback_textures {
            sig.push_texture(tex.as_ref());
        }
        for (_, tex) in self.bindless_fixed_members() {
            sig.push_texture(tex);
        }
        sig.finish()
    }

    // The pool's unused tail, every slot of it the same white texture. It is
    // most of the block on a world that fills a fraction of the pool, and it
    // moves only when the pool's length or that texture does, so it is gated
    // apart from the contents a stream-in changes every time.
    fn bindless_tail_signature(&self) -> u64 {
        let mut sig = super::bindless_args::Signature::new();
        sig.push_u64(self.scene.textures.len() as u64);
        if let Some(tex) = self.scene.fallback_textures.get(1) {
            sig.push_texture(tex.as_ref());
        }
        sig.finish()
    }

    // Build this frame's `BindlessTextures` argument buffer ring slot: the fixed
    // members, then every pool slot (empties fall back to white). A per-slot
    // signature gate skips the write until a texture, probe, env-map or
    // transient-pool change. `None` without bindless.
    pub(super) fn build_bindless_texture_args(
        &mut self,
        ring_slot: usize,
        sig: u64,
    ) -> RenderResult<Option<Retained<ProtocolObject<dyn objc2_metal::MTLBuffer>>>> {
        use bindless_textures as ids;
        if !self.cull.bindless {
            return Ok(None);
        }
        let tail_sig = self.bindless_tail_signature();
        let count = BINDLESS_TEXTURE_COUNT;
        let len = super::bindless_args::bindless_block_len(count);
        // Ring slot, grown to the block's length instead of a fresh allocation
        // each frame, and rewritten in place; the fence guarantees the prior
        // user of this slot has retired on the GPU.
        let (buf, allocated) =
            self.rings
                .bindless_tex
                .slot_fresh(&self.hw.device, ring_slot, len)?;
        if allocated {
            self.arg_buffers.bindless_tex_gates.invalidate(ring_slot);
            self.arg_buffers.bindless_tail_gates.invalidate(ring_slot);
        }
        let write_tail = self
            .arg_buffers
            .bindless_tail_gates
            .stale(ring_slot, tail_sig);
        let write_pool = self.arg_buffers.bindless_tex_gates.stale(ring_slot, sig);
        if !write_pool && !write_tail {
            return Ok(Some(buf));
        }
        let mut block = super::bindless_args::ResourceIdWriter::new(&buf);
        let texture_count = self.scene.textures.len();
        if write_pool {
            for (id, tex) in self.bindless_fixed_members() {
                block.set(id, tex);
            }
            // The shared pool: every real texture, then the reserved fallbacks --
            // flat-normal at `texture_count`, white at `texture_count + 1` -- so an
            // over-cap or clamped index still samples a valid texture.
            for (i, tex) in self.scene.textures.iter().take(count).enumerate() {
                block.set(ids::pool(i), tex);
            }
            for (i, tex) in (texture_count..count).zip(&self.scene.fallback_textures) {
                block.set(ids::pool(i), tex);
            }
        }
        if write_tail && let Some(white) = self.scene.fallback_textures.last() {
            // White across the unused tail, past the two reserved fallbacks.
            for i in (texture_count + self.scene.fallback_textures.len()).min(count)..count {
                block.set(ids::pool(i), white);
            }
        }
        Ok(Some(buf))
    }

    // Rebuild the bindless pass's residency set when the textures the
    // `BindlessTextures` block names change, as `sig` (this frame's
    // `bindless_texture_signature`) says. Called once per frame before any pass
    // declares them; a frame whose signature is unchanged does nothing.
    pub(super) fn refresh_bindless_residency(&mut self, sig: u64) {
        // Taken out so the iterator below can borrow the rest of `self`.
        let mut set = core::mem::replace(
            &mut self.arg_buffers.bindless_residency,
            super::bindless_args::ResidencySet::new(),
        );
        set.refresh(
            sig,
            self.scene
                .textures
                .iter()
                .chain(self.scene.fallback_textures.iter())
                .map(AsRef::as_ref)
                .chain(self.bindless_fixed_members().map(|(_, tex)| tex)),
        );
        self.arg_buffers.bindless_residency = set;
    }

    // Declare the argument buffer's textures resident for the ICB, which
    // cannot see them otherwise, in one batched call.
    pub(super) fn use_bindless_textures(
        &self,
        encoder: &ProtocolObject<dyn objc2_metal::MTLRenderCommandEncoder>,
    ) {
        self.arg_buffers
            .bindless_residency
            .declare_fragment(encoder);
    }

    // [`Self::use_bindless_textures`] for a compute encoder.
    pub(super) fn use_bindless_textures_compute(
        &self,
        encoder: &ProtocolObject<dyn objc2_metal::MTLComputeCommandEncoder>,
    ) {
        self.arg_buffers.bindless_residency.declare_compute(encoder);
    }
}

// The GPU-driven cull's pipelines: the early pass and late decision kernels
// from `cull.hlsl`, the scan, the scatter from `cull_encode.metal`, and the
// argument encoder every ICB argument buffer is written with (the scatter is
// the one function that declares the `ICBContainer`).
pub(super) struct CullPipeline {
    pub decide: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub decide_late: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub scan: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub scatter: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub icb_arg_encoder: Retained<ProtocolObject<dyn MTLArgumentEncoder>>,
}

// A pipeline the packing runs in 64-record threadgroups, refused where the
// device cannot run a group that wide.
fn group_wide(
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    label: &str,
) -> RenderResult<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
    use objc2_metal::MTLComputePipelineState as _;
    let width = render_types::CULL_GROUP_RECORDS as usize;
    if pipeline.maxTotalThreadsPerThreadgroup() < width {
        return Err(RenderError::ShaderCompile(format!(
            "{label}: the device runs fewer than {width} threads a group"
        )));
    }
    Ok(pipeline)
}

// Build the cull pipelines: decision kernels record each record's outcome, and
// the encode kernel turns it into an ICB draw or resets the slot.
pub(super) fn build_cull_pipeline(
    device: &ProtocolObject<dyn objc2_metal::MTLDevice>,
    hot_reload: bool,
) -> RenderResult<CullPipeline> {
    let decide = group_wide(
        compute_pipeline(device, &super::builtin_shaders::CULL_EARLY, hot_reload)?,
        "cull main",
    )?;
    let decide_late = group_wide(
        compute_pipeline(device, &super::builtin_shaders::CULL_LATE, hot_reload)?,
        "cull late",
    )?;
    let scan = group_wide(
        compute_pipeline(device, &super::builtin_shaders::CULL_SCAN, hot_reload)?,
        "cull scan",
    )?;
    let library = cull_encode_library(device, hot_reload)?;
    let scatter_fn = library
        .newFunctionWithName(&ns_str("cull_scatter"))
        .ok_or_else(|| {
            RenderError::ShaderCompile("cull_scatter not found in cull_encode library".to_string())
        })?;
    let scatter = group_wide(
        device
            .newComputePipelineStateWithFunction_error(&scatter_fn)
            .map_err(|e| RenderError::ShaderCompile(format!("cull scatter pipeline: {e:?}")))?,
        "cull scatter",
    )?;
    // SAFETY: CULL_ICB_BUFFER_INDEX is the static buffer index the scatter
    // declares its argument-buffer parameter at.
    let icb_arg_encoder =
        unsafe { scatter_fn.newArgumentEncoderWithBufferIndex(CULL_ICB_BUFFER_INDEX) };
    Ok(CullPipeline {
        decide,
        decide_late,
        scan,
        scatter,
        icb_arg_encoder,
    })
}

// Build the shadow decision pipeline, kept separate so the call site can gate
// it on shadows.
pub(super) fn build_shadow_cull_pipeline(
    device: &ProtocolObject<dyn objc2_metal::MTLDevice>,
    hot_reload: bool,
) -> RenderResult<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
    group_wide(
        compute_pipeline(device, &super::builtin_shaders::CULL_SHADOW, hot_reload)?,
        "shadow cull",
    )
}

#[cfg(test)]
mod capacity_tests {
    use super::icb_capacity;

    #[test]
    fn a_count_within_the_reserve_gets_the_whole_reserve() {
        assert_eq!(icb_capacity(10, 4_300), 4_300);
        assert_eq!(icb_capacity(4_300, 4_300), 4_300);
    }

    #[test]
    fn growth_past_the_reserve_rounds_to_a_power_of_two() {
        assert_eq!(icb_capacity(4_301, 4_300), 8_192);
        assert_eq!(icb_capacity(100, 0), 128);
    }

    #[test]
    fn a_tiny_capacity_is_raised_to_the_floor() {
        assert_eq!(icb_capacity(1, 0), 64);
        assert_eq!(icb_capacity(0, 10), 64);
    }
}

#[cfg(test)]
mod tests {
    use super::metal_flat_pool_indices;
    use concinnity_core::math::SaturatingFrom;
    use concinnity_engine::gfx::render_types::{MaterialUniforms, NO_NORMAL_MAP_SLOT};

    #[test]
    fn flat_pool_indices_share_one_handle_indexed_pool() {
        // Albedo, normal, and every optional map index the shared pool by their
        // own handle -- no albedo-count bias. 8 real textures.
        let material = MaterialUniforms {
            emissive_map_index: 3,
            orm_map_index: 0,
            ..MaterialUniforms::DEFAULT
        };
        let idx = metal_flat_pool_indices(8, 2, 1, &material);
        assert_eq!(idx.albedo, 2);
        assert_eq!(idx.normal, 1);
        assert_eq!(idx.emissive, 3);
        assert_eq!(idx.orm, 0);
    }

    #[test]
    fn flat_pool_indices_map_a_missing_normal_to_the_fallback() {
        // A draw with no normal map addresses the flat-normal fallback slot
        // (one past the last real texture), so the shader samples flat (0,0,1).
        let idx = metal_flat_pool_indices(8, 3, NO_NORMAL_MAP_SLOT, &MaterialUniforms::DEFAULT);
        assert_eq!(idx.albedo, 3);
        assert_eq!(idx.normal, 8);
    }

    #[test]
    fn flat_pool_indices_clamp_out_of_range_and_cap() {
        // Out-of-range albedo / normal slots clamp to the last real texture; a
        // pool larger than the fixed-size MSL array caps every index at the last
        // valid slot so `tex_pool` is never indexed past its end.
        let idx = metal_flat_pool_indices(4, 99, 99, &MaterialUniforms::DEFAULT);
        assert_eq!(idx.albedo, 3); // clamped to last real texture
        assert_eq!(idx.normal, 3);
        let cap = super::super::context::BINDLESS_TEXTURE_COUNT;
        let idx = metal_flat_pool_indices(cap + 5, 9999, 9999, &MaterialUniforms::DEFAULT);
        assert_eq!(idx.albedo, u32::saturating_from(cap - 1));
        assert_eq!(idx.normal, u32::saturating_from(cap - 1));
    }

    // A probe capture keeps the regions its records were culled with: as the
    // live draw list grows, the snapshot's regions still hold each of its
    // records once, while the live ones have moved on, and the buckets its
    // view cannot pick draw nothing.
    #[test]
    fn a_snapshot_keeps_its_regions_as_the_live_list_grows() {
        use super::BucketRegions;
        use concinnity_engine::gfx::render_types::{BucketSpans, GpuCullVariants, bucket_regions};
        let spans = [
            BucketSpans {
                records: 0..40,
                runtime: 0..0,
            },
            BucketSpans {
                records: 4..10,
                runtime: 0..0,
            },
            BucketSpans {
                records: 12..20,
                runtime: 0..0,
            },
        ];
        let mut live = GpuCullVariants {
            regions: bucket_regions(&spans),
            ..GpuCullVariants::default()
        };
        live.cover_runtime(3, 40, 30..34);
        let snapshot = live;
        live.cover_runtime(3, 48, 30..42);
        assert_eq!(snapshot.regions[1].len(), 6 + 4);
        assert_eq!(snapshot.regions[2].len(), 8 + 4);
        for record in 30..34 {
            for r in &snapshot.regions[1..3] {
                let slot = r
                    .command(record)
                    .expect("the snapshot holds its runtime records");
                assert!(slot - r.offset < r.len());
            }
        }
        assert!(
            snapshot.regions[1].command(36).is_none(),
            "grown past the snapshot"
        );
        assert_ne!(live.regions[2].offset, snapshot.regions[2].offset);
        let skipped = BucketRegions {
            variants: &snapshot,
            live: 0b101,
            ranges: None,
        };
        assert!(!skipped.draws(1), "a bucket the view cannot pick");
        assert!(skipped.draws(2));
        assert!(skipped.draws(0), "the default always draws");
        assert!(
            !skipped.draws(3),
            "a bucket that takes no record draws nothing"
        );
    }

    // Each stream's execution range sits at its index in the range buffer,
    // in the layout Metal reads it in.
    #[test]
    fn execution_ranges_are_metals_layout() {
        use concinnity_engine::gfx::render_types::{
            DRAW_STREAMS, GpuExecutionRange, SKINNED_STREAM,
        };
        use objc2_metal::MTLIndirectCommandBufferExecutionRange as Range;
        assert_eq!(size_of::<GpuExecutionRange>(), size_of::<Range>());
        assert_eq!(
            core::mem::offset_of!(GpuExecutionRange, location),
            core::mem::offset_of!(Range, location)
        );
        assert_eq!(
            core::mem::offset_of!(GpuExecutionRange, length),
            core::mem::offset_of!(Range, length)
        );
        assert_eq!(super::BucketRegions::range_offset(1), 8);
        assert_eq!(
            super::BucketRegions::range_offset(SKINNED_STREAM) + 8,
            crate::metal::context::STREAM_RANGE_BYTES
        );
        assert_eq!(crate::metal::context::STREAM_RANGE_BYTES, 8 * DRAW_STREAMS);
    }
}
