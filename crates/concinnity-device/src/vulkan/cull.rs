//! Compute-driven cull pass for the Vulkan backend. One compute
//! invocation per build-time `DrawObject` frustum / distance-tests the
//! object, and the packing (`vulkan/compact.rs`) writes the kept ones'
//! `VkDrawIndexedIndirectCommand`s into one list per stream of this frame's
//! indirect buffer. The bindless Main pass then draws each list with one
//! indirect draw. Must run outside any rendering scope
//! (Vulkan disallows compute dispatch inside one), which is
//! why the graph dispatch site in `vulkan/draw.rs::record_frame` sits
//! before `cmd_begin_rendering` for Shadow / Main.
//!
//! The shape mirrors `metal/cull.rs::encode_cull`; the graph executor
//! in [`graph_exec.rs`](graph_exec.rs) dispatches `PassId::Cull` here.
//!
//! CPU-side per-frame buffer rebuilds (`build_record_buffers`) stay in
//! `record_frame`: they're host
//! writes to mapped GPU memory, not part of the GPU command stream the
//! graph orders.

use ash::vk;
use concinnity_core::math::{SaturatingFrom, saturating_u32};
use concinnity_engine::gfx::cull_status::CullStatus;
use concinnity_engine::gfx::frustum::Frustum;
use concinnity_engine::gfx::render_types::{self, GpuCompactParams, StreamLayout};
use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::shader::programs::abi::cull::CULL_GROUP;
use concinnity_engine::render::shadow::far::far_caster_radius;
use concinnity_engine::render::uniforms::cull::{CullHiz, CullView, ShadowCullParams};

use super::allocator::{DeviceAllocator, PooledBuffer};
use super::compact::{CompactPass, DrawLists};
use super::context::VkContext;
use super::owned::{OwnedPipeline, OwnedPipelineLayout, VkDevice};
use super::pipeline_desc::compute_pipeline;
use super::pipeline_env::VkPipelineEnv;
use crate::vulkan::builtin_shaders::{CULL_EARLY, CULL_LATE, CompileProgram as _};
use crate::vulkan::record::Recorder;
use crate::vulkan::set_pool::{PooledSet, SetPool};
use crate::vulkan::set_writes::SetWrites;

// Byte stride of one `VkDrawIndexedIndirectCommand` in the cull kernel's output.
pub(in crate::vulkan) const INDIRECT_COMMAND_STRIDE: u32 =
    saturating_u32(size_of::<vk::DrawIndexedIndirectCommand>());

// One shadow view to cull: the view, the light's frustum, and the smallest
// caster it keeps.
#[derive(Clone, Copy)]
pub(in crate::vulkan) struct ViewCull<'a> {
    view: &'a ShadowCullView,
    frustum: Frustum,
    min_caster_radius: f32,
}

impl<'a> ViewCull<'a> {
    // A view that keeps casters of every size.
    pub(in crate::vulkan) fn every_size(view: &'a ShadowCullView, frustum: Frustum) -> Self {
        Self {
            view,
            frustum,
            min_caster_radius: 0.0,
        }
    }
}

// One shadow view of one frame: the shadow kernel's set over the view's group
// counts and status, the packing's set over them and the view's lists, and
// the lists its draws read.
pub(in crate::vulkan) struct ShadowCullView {
    pub(in crate::vulkan) cull_set: PooledSet,
    pub(in crate::vulkan) compact_set: PooledSet,
    pub(in crate::vulkan) lists: PooledBuffer,
    pub(in crate::vulkan) _status: PooledBuffer,
    pub(in crate::vulkan) _group_counts: PooledBuffer,
    // Commands `lists` holds ahead of its count slots.
    pub(in crate::vulkan) commands: usize,
}

// The records a shadow view culls: their object, draw-args and variant SSBOs,
// and how many the first two hold.
pub(in crate::vulkan) struct ViewRecords {
    pub(in crate::vulkan) objects: vk::Buffer,
    pub(in crate::vulkan) draw_args: vk::Buffer,
    pub(in crate::vulkan) variants: vk::Buffer,
    pub(in crate::vulkan) count: usize,
}

impl ShadowCullView {
    // A view over `records`, its sets from `pool` in the shadow kernel's and
    // the packing's set layouts. Its lists hold garbage until its first cull.
    pub(in crate::vulkan) fn new(
        device: &VkDevice,
        alloc: &DeviceAllocator,
        pool: &SetPool,
        [cull_layout, compact_layout]: [vk::DescriptorSetLayout; 2],
        records: &ViewRecords,
    ) -> RenderResult<Self> {
        let n = records.count;
        let objects_size = (n * size_of::<render_types::GpuObjectData>()) as u64;
        let draw_args_size = (n * size_of::<render_types::GpuDrawArgs>()) as u64;
        let status_size = (n.max(1) * size_of::<u32>()) as u64;
        let group_count_size = super::compact::group_count_bytes(n);
        let device_local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let cull_set = pool.alloc_one(cull_layout)?;
        let compact_set = pool.alloc_one(compact_layout)?;
        let lists = alloc.create_buffer(
            super::compact::indirect_buffer_bytes(n),
            super::compact::INDIRECT_USAGE,
            device_local,
        )?;
        let status = alloc.create_buffer(status_size, storage, device_local)?;
        let group_counts = alloc.create_buffer(group_count_size, storage, device_local)?;
        SetWrites::new(&cull_set)
            .storage_buffer(0, records.objects, objects_size)
            .storage_buffer(1, records.draw_args, draw_args_size)
            .storage_buffer(2, group_counts.buffer(), group_count_size)
            .storage_buffer(3, status.buffer(), status_size)
            .apply(device);
        super::compact::write_compact_set(
            device,
            &compact_set,
            &super::compact::CompactBuffers {
                variants: (records.variants, super::init::VARIANT_BUFFER_BYTES),
                draw_args: (records.draw_args, draw_args_size),
                status: (status.buffer(), status_size),
                group_counts: (group_counts.buffer(), group_count_size),
                lists: DrawLists {
                    buffer: lists.buffer(),
                    commands: n,
                },
            },
        );
        Ok(Self {
            cull_set,
            compact_set,
            lists,
            _status: status,
            _group_counts: group_counts,
            commands: n,
        })
    }

    pub(in crate::vulkan) fn lists(&self) -> DrawLists {
        DrawLists {
            buffer: self.lists.buffer(),
            commands: self.commands,
        }
    }
}

// The cull kernels' shared pipeline layout, and whether two-pass occlusion
// runs the late kernel too.
pub(in crate::vulkan) struct CullLayouts {
    pub(in crate::vulkan) kernels: OwnedPipelineLayout,
    pub(in crate::vulkan) two_pass: bool,
}

// The cull kernel, and its late twin when two-pass occlusion runs: the same
// source with the `CULL_LATE` define.
pub(in crate::vulkan) struct CullPipelines {
    pub(in crate::vulkan) early: OwnedPipeline,
    pub(in crate::vulkan) late: Option<OwnedPipeline>,
}

// The cull kernels over `layouts`, from the sources `hot_reload` selects. Init
// and a shader reload both build through it.
pub(in crate::vulkan) fn build_cull_pipelines(
    env: &VkPipelineEnv,
    layouts: &CullLayouts,
    hot_reload: bool,
) -> RenderResult<CullPipelines> {
    let (device, layout) = (&env.device, layouts.kernels.handle());
    let early = compute_pipeline(device, layout, &CULL_EARLY.compile(hot_reload)?, "cull")?;
    let late = layouts
        .two_pass
        .then(|| compute_pipeline(device, layout, &CULL_LATE.compile(hot_reload)?, "cull late"))
        .transpose()?;
    Ok(CullPipelines { early, late })
}

// Write one object record and one draw-args record per instance of `clusters`
// after the `n_objects` static ones, where the packer leaves them be.
pub(in crate::vulkan) fn write_instance_records(
    clusters: &[render_types::InstancedCluster],
    texture_count: u32,
    n_objects: usize,
    objects: &PooledBuffer,
    draw_args: &PooledBuffer,
) {
    let records = render_types::instance_object_records(clusters, texture_count);
    let args = render_types::instance_draw_args(clusters);
    objects.write_slice(
        n_objects * size_of::<render_types::GpuObjectData>(),
        &records,
    );
    draw_args.write_slice(n_objects * size_of::<render_types::GpuDrawArgs>(), &args);
}

impl VkContext {
    // Shader-bucket regions the cull kernel routes between: the world default
    // program plus one per material-referenced world shader. 1 when the world
    // declares no extra shaders, which collapses the indirect buffer to the
    // single region every pass used before buckets existed.
    pub(in crate::vulkan) fn shader_bucket_count(&self) -> usize {
        self.cull.world_pipelines.bucket_count()
    }

    // The main pipeline a probe or planar face draws its one command stream
    // under: the default's fullest grass variant when the world has one, so a
    // far band seen in a face keeps its canopy, else the default's.
    pub(in crate::vulkan) fn face_bindless_pipeline(&self) -> Option<&OwnedPipeline> {
        let superset = self
            .cull
            .world_pipelines
            .superset_bucket()
            .and_then(|bucket| self.cull.world_pipelines.get(bucket as usize));
        match superset {
            Some(pipelines) => Some(&pipelines.main),
            None => self.cull.bindless_pipeline.as_ref(),
        }
    }

    // Whether launch built two-pass occlusion: requested, with the phase-two
    // cull, the Hi-Z pyramid and the second indirect buffers.
    pub(in crate::vulkan) fn two_pass_occlusion_built(&self) -> bool {
        self.cull.occlusion_two_pass
            && self
                .cull
                .cull_kernels
                .as_ref()
                .is_some_and(|k| k.pipelines.late.is_some())
            && self.cull.hiz.is_some()
            && !self.cull.indirect_buffers_late.is_empty()
    }

    // Dispatch the compute cull for frame slot `frame_idx`, ending with a barrier
    // before the main pass's indirect reads. The caller rebuilt the object and
    // draw-arg buffers on the host first. A no-op without the cull pipeline.
    pub(in crate::vulkan) fn encode_cull(
        &self,
        rec: &Recorder<'_>,
        frame_idx: usize,
        frustum: &Frustum,
        cam_pos: [f32; 3],
    ) {
        let Some(kernels) = self.cull.cull_kernels.as_ref() else {
            return;
        };
        let (pipeline, layout) = (&kernels.pipelines.early, &kernels.layouts.kernels);

        // Pack the six already-normalized frustum planes for the kernel.
        let mut params = CullView {
            planes: [[0.0; 4]; 6],
            object_count: u32::saturating_from(self.state.draw.record_count()),
            bucket_count: u32::saturating_from(self.shader_bucket_count()),
            skinned_base: u32::saturating_from(self.state.draw.skinned_record_base()),
            exclude_first: 0,
            exclude_end: 0,
            cam_pos,
        };
        params.planes = frustum.packed_planes();
        rec.bind_pipeline(vk::PipelineBindPoint::COMPUTE, pipeline);
        rec.bind_descriptor_sets(
            vk::PipelineBindPoint::COMPUTE,
            layout,
            0,
            [&self.cull.cull_sets[frame_idx]],
            &[],
        );
        // Hi-Z set 1: the pyramid and this frame's `CullHiz`. `hiz_enabled` stays 0
        // until a pyramid exists at the current resolution.
        if let Some(hiz) = self.cull.hiz.as_ref() {
            let params = CullHiz {
                prev_view_proj: self.state.planner.temporal().occlusion().prev_view_proj(),
                hiz_size: [hiz.width as f32, hiz.height as f32],
                hiz_mip_count: hiz.mip_count,
                hiz_enabled: u32::from(self.state.planner.temporal().occlusion().valid()),
            };
            hiz.cull_ubos[frame_idx].write_val(0, &params);
            // The Hi-Z read set's UBO was written on the host above, before submission.
            rec.bind_descriptor_sets(
                vk::PipelineBindPoint::COMPUTE,
                layout,
                1,
                [&hiz.read_sets[frame_idx]],
                &[],
            );
        }
        rec.push_constants(layout, vk::ShaderStageFlags::COMPUTE, 0, &params);
        // One invocation per build-time object.
        let records = u32::saturating_from(self.state.draw.record_count());
        rec.dispatch_threads([records, 1, 1], CULL_GROUP);
        if let (Some(set), Some(lists)) = (
            self.cull.compact_sets.get(frame_idx),
            self.cull.indirect_buffers.get(frame_idx),
        ) {
            self.encode_compaction(
                rec,
                CompactPass {
                    set,
                    lists: self.main_lists(lists.buffer()),
                    params: self.compact_params(CullStatus::DRAWN),
                },
            );
        }
    }

    // The main view's lists in `buffer`, a frame's early or late
    // indirect buffer.
    pub(in crate::vulkan) fn main_lists(&self, buffer: vk::Buffer) -> DrawLists {
        DrawLists {
            buffer,
            commands: self.cull.indirect_commands,
        }
    }

    // What the main view's packing packs: this frame's records, keeping those
    // with outcome `drawn`.
    fn compact_params(&self, drawn: u32) -> GpuCompactParams {
        GpuCompactParams {
            object_count: u32::saturating_from(self.state.draw.record_count()),
            bucket_count: u32::saturating_from(self.shader_bucket_count()),
            skinned_base: u32::saturating_from(self.state.draw.skinned_record_base()),
            drawn,
            ..Default::default()
        }
    }

    // How the main view's lists sit in its indirect buffers.
    pub(in crate::vulkan) fn stream_layout(&self) -> StreamLayout<'_> {
        StreamLayout {
            regions: &self.cull.variants.regions,
            bucket_count: u32::saturating_from(self.shader_bucket_count()),
            skinned_base: u32::saturating_from(self.state.draw.skinned_record_base()),
            records: u32::saturating_from(self.state.draw.record_count()),
        }
    }

    // Cull every record against each re-rendered cascade's light frustum, outside
    // any rendering scope, at the top of `encode_shadow_pass`.
    pub(in crate::vulkan) fn encode_shadow_culls(
        &self,
        rec: &Recorder<'_>,
        frame_idx: usize,
        render_mask: u32,
    ) {
        let Some(views) = self.cull.shadow_views.get(frame_idx) else {
            return;
        };
        let mut culls = [None; render_types::NUM_SHADOW_CASCADES];
        let mut kept = 0;
        for (c, view) in views.iter().enumerate() {
            if render_mask & (1u32 << c) == 0 {
                continue;
            }
            let frustum = self.state.planner.shadow.cascade_cull(c);
            culls[kept] = Some(ViewCull::every_size(view, frustum));
            kept += 1;
        }
        self.encode_view_culls(rec, &culls[..kept]);
    }

    // Per-slice GPU cull for the spot shadow pass: the same shadow kernel, each
    // refreshed slice's casters kept against that spot's light frustum into the
    // slice's own lists. The kernel picks no LOD: each caster draws the
    // camera-keyed LOD the frame's draw args already carry.
    pub(in crate::vulkan) fn encode_spot_culls(&self, rec: &Recorder<'_>, frame_idx: usize) {
        let Some(views) = self.cull.spot_views.get(frame_idx) else {
            return;
        };
        let mut culls = [None; render_types::MAX_SHADOWED_SPOTS];
        let mut kept = 0;
        for slice in self.spot_shadow.refreshed_slices() {
            let slice = slice as usize;
            culls[kept] = views
                .get(slice)
                .map(|view| ViewCull::every_size(view, self.spot_shadow.frusta[slice]));
            kept += 1;
        }
        self.encode_view_culls(rec, &culls[..kept]);
    }

    // The far view's cull, against the projection this frame redraws it
    // through, keeping only the casters large enough for its texels.
    pub(in crate::vulkan) fn encode_far_cull(&self, rec: &Recorder<'_>, frame_idx: usize) {
        let Some(view) = self.cull.far_views.get(frame_idx).and_then(|v| v.first()) else {
            return;
        };
        let far = &self.state.planner.shadow.uniforms.far;
        let cull = ViewCull {
            view,
            frustum: Frustum::from_shadow(far.light_vp),
            min_caster_radius: far_caster_radius(far),
        };
        self.encode_view_culls(rec, &[Some(cull)]);
    }

    // What a shadow view's cull and packing cover: this frame's records, at
    // most as many as the view holds, one stream and the skinned tail.
    pub(in crate::vulkan) fn shadow_layout(&self, view: &ShadowCullView) -> StreamLayout<'_> {
        StreamLayout {
            regions: &self.cull.variants.regions,
            bucket_count: 1,
            skinned_base: u32::saturating_from(self.state.draw.skinned_record_base()),
            records: render_types::culled_records(self.state.draw.record_count(), view.commands),
        }
    }

    // One dispatch per view, then each view's packing, then one barrier before the
    // shadow draws' indirect reads. A no-op with nothing to cull.
    pub(in crate::vulkan) fn encode_view_culls(
        &self,
        rec: &Recorder<'_>,
        views: &[Option<ViewCull<'_>>],
    ) {
        let (Some(pipeline), Some(layout)) = (
            self.cull.shadow_cull_pipeline.as_ref(),
            self.cull.shadow_cull_pipeline_layout.as_ref(),
        ) else {
            return;
        };
        if self.state.draw.record_count() == 0 || views.is_empty() {
            return;
        }

        rec.bind_pipeline(vk::PipelineBindPoint::COMPUTE, pipeline);
        for cull in views.iter().flatten() {
            let view = cull.view;
            let packed = self.shadow_layout(view);
            let params = ShadowCullParams::new(
                &cull.frustum,
                packed.records,
                packed.skinned_base,
                cull.min_caster_radius,
            );
            rec.bind_descriptor_sets(
                vk::PipelineBindPoint::COMPUTE,
                layout,
                0,
                [&view.cull_set],
                &[],
            );
            rec.push_constants(layout, vk::ShaderStageFlags::COMPUTE, 0, &params);
            rec.dispatch_threads([packed.records, 1, 1], CULL_GROUP);
        }
        let passes = views.iter().flatten().map(|cull| {
            let packed = self.shadow_layout(cull.view);
            CompactPass {
                set: &cull.view.compact_set,
                lists: cull.view.lists(),
                params: GpuCompactParams {
                    object_count: packed.records,
                    bucket_count: 1,
                    skinned_base: packed.skinned_base,
                    drawn: CullStatus::DRAWN,
                    ..Default::default()
                },
            }
        });
        self.encode_compactions(rec, passes);
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::INDIRECT_COMMAND_READ);
        rec.pipeline_barrier(
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::DRAW_INDIRECT,
            std::slice::from_ref(&barrier),
            &[],
            &[],
        );
    }

    // The late cull for two-pass occlusion, after `HizEarly`: re-test the early
    // pass's Hi-Z candidates against the fresh pyramid and write the visible ones
    // for `MainLate`.
    pub(in crate::vulkan) fn encode_cull_late(
        &self,
        rec: &Recorder<'_>,
        frame_idx: usize,
        frustum: &Frustum,
        cam_pos: [f32; 3],
        cur_vp: [[f32; 4]; 4],
    ) {
        let (Some(kernels), Some(hiz)) = (self.cull.cull_kernels.as_ref(), self.cull.hiz.as_ref())
        else {
            return;
        };
        let Some(pipeline) = kernels.pipelines.late.as_ref() else {
            return;
        };
        let layout = &kernels.layouts.kernels;
        if self.cull.cull_sets_late.is_empty() || self.state.draw.record_count() == 0 {
            return;
        }

        // Frustum planes + camera position are unused by the late kernel
        // (candidates already passed those in the early pass) but the push-constant
        // block layout is shared with the early pass, so pack them anyway.
        let mut params = CullView {
            planes: [[0.0; 4]; 6],
            object_count: u32::saturating_from(self.state.draw.record_count()),
            bucket_count: u32::saturating_from(self.shader_bucket_count()),
            skinned_base: u32::saturating_from(self.state.draw.skinned_record_base()),
            exclude_first: 0,
            exclude_end: 0,
            cam_pos,
        };
        params.planes = frustum.packed_planes();

        // Project AABBs through this frame's un-jittered VP against the pyramid
        // `HizEarly` just rebuilt from this frame's depth. `hiz_enabled = 1`:
        // HizEarly always precedes this dispatch, so a valid pyramid is
        // guaranteed (the kernel still guards defensively).
        let hiz_params = CullHiz {
            prev_view_proj: cur_vp,
            hiz_size: [hiz.width as f32, hiz.height as f32],
            hiz_mip_count: hiz.mip_count,
            hiz_enabled: 1,
        };
        hiz.cull_ubos_late[frame_idx].write_val(0, &hiz_params);

        rec.bind_pipeline(vk::PipelineBindPoint::COMPUTE, pipeline);
        rec.bind_descriptor_sets(
            vk::PipelineBindPoint::COMPUTE,
            layout,
            0,
            [&self.cull.cull_sets_late[frame_idx]],
            &[],
        );
        // The Hi-Z read set's UBO was written on the host above, before submission.
        rec.bind_descriptor_sets(
            vk::PipelineBindPoint::COMPUTE,
            layout,
            1,
            [&hiz.read_sets_late[frame_idx]],
            &[],
        );
        rec.push_constants(layout, vk::ShaderStageFlags::COMPUTE, 0, &params);
        let records = u32::saturating_from(self.state.draw.record_count());
        rec.dispatch_threads([records, 1, 1], CULL_GROUP);
        if let (Some(set), Some(lists)) = (
            self.cull.compact_sets_late.get(frame_idx),
            self.cull.indirect_buffers_late.get(frame_idx),
        ) {
            self.encode_compaction(
                rec,
                CompactPass {
                    set,
                    lists: self.main_lists(lists.buffer()),
                    params: self.compact_params(CullStatus::REDRAW),
                },
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use concinnity_core::math::SaturatingFrom;
    // The push range is the view half, whose layout test lives with the struct
    // in `concinnity_engine::render::uniforms::cull`.
    #[test]
    fn cull_view_size_matches_push_range() {
        assert_eq!(
            u32::saturating_from(size_of::<super::CullView>()),
            super::super::pipeline::CULL_PUSH_CONSTANT_BYTES
        );
    }
}
