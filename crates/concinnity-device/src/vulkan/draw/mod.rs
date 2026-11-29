// Frame recording for the Vulkan backend, and the passes it records. Every
// pass dispatches through the render-graph executor (`vulkan/graph_exec.rs`).

mod composite;
mod far_shadow;
mod main;
mod shadow;
pub(in crate::vulkan) mod spot_shadow;
mod stages;

use ash::vk;
use concinnity_core::fanout::FanOutTiming;
use concinnity_core::math::{SaturatingFrom, narrow_f32};
use concinnity_engine::gfx::render_types::{LightUniforms, ReceiverBounds, ShadowUniforms};
use concinnity_engine::gfx::{jitter, lod};
use concinnity_engine::profile::FrameSpans;
use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::backend::pass_timing;
use concinnity_engine::render::backend::{FrameParams, RenderBackend, WindowControl};
use concinnity_engine::render::config::apply::SettingsTarget as _;
use concinnity_engine::render::environment::water::host::WaterHost as _;
use concinnity_engine::render::frame::plan::drive_frame;
use concinnity_engine::render::frame::plan::{
    EffectInputs, FrameDevice, FramePlan, PlanInputs, SurfaceInputs, camera_inputs,
};
use concinnity_engine::render::probe::prop_schedule::PropProbeHost as _;
use concinnity_engine::render::render_graph::{
    FrameContent, PassId, ResidentFeatures, ResidentUpscaler,
};
use concinnity_engine::render::scene_state::SceneState;
use concinnity_engine::render::temporal::model_history::HistoryMode;
// `ViewUniforms` (the std140 main-pass `ViewBlock` UBO) is a GPU-free layout
// struct that lives in `core::render`; re-export it so
// `crate::vulkan::draw::ViewUniforms` is unchanged for the passes that fill it.
pub(in crate::vulkan) use concinnity_engine::render::uniforms::ViewUniforms;

use super::context::VkContext;
use super::graph_exec::GraphFrameParams;
use crate::vulkan::record::Recorder;

impl VkContext {
    // Write this frame's variant block into frame `frame_idx`'s buffer: the
    // routes and bucket regions, seen from the main view, where the grass
    // hands over to the canopy and under the view's planet sky; and note which
    // buckets that view can pick.
    fn write_cull_variants(&self, frame_idx: usize) {
        let Some(buffer) = self.cull.variant_buffers.get(frame_idx) else {
            return;
        };
        let mut variants = self.cull.variants;
        variants.set_view(
            self.grass_lod.map_or(0.0, |l| l.fade_start()),
            &self.state.view.daylight.variant_sky(),
        );
        if let Some(live) = self.cull.live_buckets.get(frame_idx) {
            live.store(
                variants.live_buckets(
                    self.shader_bucket_count(),
                    &self.state.view.daylight.variant_sky(),
                ),
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        buffer.write_val(0, &variants);
    }

    // Pack this frame's bindless cull records into frame `frame_idx`'s
    // `GpuObjectData` and `GpuDrawArgs` storage buffers, indexed by object id,
    // and bring its material parameter table up to date. Returns the static
    // draws' packing time for the frame report; a no-op when bindless is off.
    fn build_record_buffers(
        &mut self,
        frame_idx: usize,
        cam_pos: [f32; 3],
        history: HistoryMode,
    ) -> FanOutTiming {
        if let Some(params) = self.cull.material_params.as_ref() {
            params.upload(&mut self.state.material_params, frame_idx);
        }
        let (Some(objects), Some(args)) = (
            self.cull.object_buffers.get(frame_idx),
            self.cull.draw_args_buffers.get(frame_idx),
        ) else {
            return FanOutTiming::default();
        };
        let packing = self.build_records_into(objects, args, cam_pos, history);
        self.patch_instance_lod_into(args, cam_pos);
        self.write_cull_variants(frame_idx);
        packing
    }

    // Overwrite the instance tail's draw args with each instance's active LOD
    // slice, for clusters that declare alternates. Kept out of
    // `build_records_into` because the probe bake leaves its instance tail zeroed.
    fn patch_instance_lod_into(&self, buf: &super::allocator::PooledBuffer, cam_pos: [f32; 3]) {
        use concinnity_engine::gfx::render_types::{GpuDrawArgs, draw_args_flags};
        if !self.instanced.any_lod {
            return;
        }
        let stride = size_of::<GpuDrawArgs>();
        let base = self.state.draw.n_objects;
        lod::for_each_instance_lod(
            &self.instanced.clusters,
            cam_pos,
            |record, index_offset, index_count| {
                let rec = GpuDrawArgs {
                    index_count: u32::saturating_from(index_count),
                    index_offset: u32::saturating_from(index_offset),
                    base_vertex: 0,
                    flags: draw_args_flags(true, true, true),
                };
                buf.write_val((base + record) * stride, &rec);
            },
        );
    }

    // Write the bindless object and cull draw-arg records (static, runtime and
    // skinned tail), each draw's LOD picked by distance from `cam_pos`. Shared with
    // the probe bake, which zeroes its buffers first so the untouched instance tail
    // stays disabled. Returns the static draws' packing time.
    pub(in crate::vulkan) fn build_records_into(
        &self,
        objects: &super::allocator::PooledBuffer,
        args: &super::allocator::PooledBuffer,
        cam_pos: [f32; 3],
        history: HistoryMode,
    ) -> FanOutTiming {
        use concinnity_engine::gfx::render_types::{
            GpuDrawArgs, GpuObjectData, albedo_pool_index, draw_args_flags, normal_pool_index,
            pack_skinned_record,
        };
        use concinnity_engine::render::record_pack::{PackView, StaticPack, pool_object_record};
        let texture_count = u32::saturating_from(self.scene.textures.len());
        let record_stride = size_of::<GpuObjectData>();
        let args_stride = size_of::<GpuDrawArgs>();
        let mut model_history = self.state.model_history.borrow_mut();
        model_history.begin(history, self.state.draw.record_count());
        // Hand the dispatch the rebuild's prime request here, on the one thread
        // that owns the tracker; the encode runs on a worker.
        if model_history.take_prime()
            && let Some(mh) = self.cull.model_history.as_ref()
        {
            mh.prime.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        // A see-through glass mesh (Layer 2) is disabled in the opaque pass when
        // the RT path is live: it draws in the transparent pass instead.
        let mesh_glass_active = self.mesh_glass_active();
        let view = PackView {
            cam_pos,
            mesh_glass_active,
            horizon: self
                .state
                .horizon_occluder
                .and_then(|o| o.seen_from(cam_pos)),
            routes: self.cull.world_pipelines.routes(),
        };

        // The static draws, one record each at their own index, packed in
        // place across the job pool once that pays.
        let n_static = self.state.draw.n_objects.min(self.state.draw.objects.len());
        let static_draws = &self.state.draw.objects[..n_static];
        // SAFETY: `objects` is this frame's copy (its fence has signaled) or a bake
        // buffer not yet submitted, so the GPU does not read it, and this is the only
        // view of the range until the pack returns.
        let records = unsafe { objects.records_mut::<GpuObjectData>(0, static_draws.len()) };
        // SAFETY: `args` is the same frame's draw-args copy under the same fence, and a
        // separate buffer from `objects`, so this view is the range's only one.
        let draw_args = unsafe { args.records_mut::<GpuDrawArgs>(0, static_draws.len()) };
        let packing = if let (Some(records), Some(draw_args)) = (records, draw_args) {
            self.cull.packer.pack(
                StaticPack {
                    objects: static_draws,
                    records,
                    args: draw_args,
                    history: model_history.window(),
                },
                &view,
                &|obj| pool_object_record(obj, texture_count),
            )
        } else {
            tracing::error!(
                "vulkan: cull record buffers cannot hold {} static draws",
                static_draws.len()
            );
            FanOutTiming::default()
        };

        // Runtime objects (streamed chunks, spawned clones), one record each in the
        // reserved region, drawn with the static prefix. They are not cullable (NaN
        // AABB), so a resident one always draws and a freed slot is disabled.
        let runtime_base = self.state.draw.runtime_record_base();
        let routes = self.cull.world_pipelines.routes();
        let n_resident_runtime = self.state.draw.for_each_runtime_record(|k, i, obj| {
            let mut record = pool_object_record(obj, texture_count);
            record.tile_morph = concinnity_engine::render::record_pack::object_tile_morph(obj);
            objects.write_val((runtime_base + k) * record_stride, &record);
            // `camera_distance` falls back to the model translation for a
            // non-cullable object, so the LOD pick works off a NaN AABB. Chunks
            // carry no alternates and land on LOD0 either way; a clone inherits
            // its template's.
            let d = lod::camera_distance(obj, cam_pos);
            let (index_offset, index_count) = obj.active_lod(d);
            // A clone copies its template's material, so a see-through one
            // leaves the opaque pass the way a static one does.
            let opaque_visible =
                obj.visible && !(mesh_glass_active && obj.material.see_through != 0);
            let rec = GpuDrawArgs {
                index_count: u32::saturating_from(index_count),
                index_offset: u32::saturating_from(index_offset),
                base_vertex: obj.base_vertex.cast_unsigned(),
                flags: draw_args_flags(opaque_visible, obj.resident, obj.cullable())
                    | routes.draw_bits(obj)
                    | model_history.draw_flags(runtime_base + k, i),
            };
            args.write_val((runtime_base + k) * args_stride, &rec);
        });
        // Disable the unused reserve tail so vacated / never-used slots draw
        // nothing (the cull kernel skips `objects[i]` for an ENABLED-clear record).
        let disabled = GpuDrawArgs {
            index_count: 0,
            index_offset: 0,
            base_vertex: 0,
            flags: 0,
        };
        for k in n_resident_runtime..self.state.draw.n_runtime {
            args.write_val((runtime_base + k) * args_stride, &disabled);
        }

        // Skinned objects in the reserved tail: cullable by a padded bind-pose AABB,
        // drawn by the second indirect draw over the deformed VB, so `base_vertex = 0`.
        let skinned_base = self.state.draw.skinned_record_base();
        for (k, obj) in self
            .state
            .skinned
            .draw_objects
            .iter()
            .take(self.state.draw.n_skinned)
            .enumerate()
        {
            let albedo = albedo_pool_index(obj.texture_slot, texture_count);
            let normal = normal_pool_index(obj.normal_map_slot, texture_count);
            objects.write_val(
                (skinned_base + k) * record_stride,
                &pack_skinned_record(obj, albedo, normal),
            );
            let d = lod::skinned_camera_distance(obj, cam_pos);
            let (index_offset, index_count) = obj.active_lod(d);
            let rec = GpuDrawArgs {
                index_count: u32::saturating_from(index_count),
                index_offset: u32::saturating_from(index_offset),
                base_vertex: 0,
                flags: draw_args_flags(obj.visible, true, true)
                    | model_history.skinned_flags(skinned_base + k, k),
            };
            args.write_val((skinned_base + k) * args_stride, &rec);
        }
        packing
    }

    // Record the frame's leading "start" command buffer: the timestamp block
    // reset and whole-frame start tick, then the TLAS refresh for moved props.
    fn record_frame_start(
        &mut self,
        frame_idx: usize,
        world_hidden: bool,
    ) -> RenderResult<vk::CommandBuffer> {
        let device = self.hw.device.clone();
        let device = &device;
        // The outer "start" buffer: reset this frame's timestamp block and write the
        // frame's first timestamp, ahead of every pass buffer.
        let start_cmd = self.commands.start_command_buffers[frame_idx];
        // SAFETY: `start_cmd` belongs to this frame slot, whose fence was already waited on, so
        // it is not in flight and may be reset.
        unsafe { device.reset_command_buffer(start_cmd, vk::CommandBufferResetFlags::empty()) }
            .map_err(|e| crate::vulkan::error::map_vk_result(e, "reset start cmd buf"))?;
        // The reset above left `start_cmd` in the initial state.
        let rec = Recorder::begin(
            device,
            start_cmd,
            vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
        )
        .map_err(|e| crate::vulkan::error::map_vk_result(e, "begin start cmd buf"))?;
        if let Some(pool) = self.hw.timestamp_query_pool {
            // Reset the whole timestamp block before any pass writes into it; the frame
            // start and end take the block's first two slots.
            let block_base = pass_timing::frame_block_base(frame_idx);
            let (wf_start, _) = pass_timing::whole_frame_pair(frame_idx);
            rec.reset_query_pool(
                pool,
                block_base,
                u32::saturating_from(pass_timing::SLOTS_PER_FRAME),
            );
            rec.write_timestamp(vk::PipelineStageFlags::TOP_OF_PIPE, pool, wf_start);
        }
        // Update the TLAS for moved props onto the start buffer, which needs
        // `&mut self` and runs before every trace, then re-point this frame's RT set.
        // Skipped while the world is hidden; a topology change stays owed.
        if !world_hidden {
            let rt_started = std::time::Instant::now();
            self.rt_dynamic_update(&rec, frame_idx);
            self.state.spans.set(FrameSpans {
                rt_accel_us: concinnity_host::clock::micros_since(rt_started),
                ..self.state.spans.get()
            });
        }
        rec.end()
            .map_err(|e| crate::vulkan::error::map_vk_result(e, "end start cmd buf"))
    }

    // What this backend has built, for the frame's graph gates.
    fn resident_features(&self, render_size: [u32; 2]) -> ResidentFeatures {
        let maps = self.built_shadow_maps();
        ResidentFeatures {
            hdr_width: render_size[0],
            hdr_height: render_size[1],
            hdr_sample_count: self.targets.msaa_samples.as_raw(),
            shadow: maps.cascades > 0,
            shadow_map_size: maps.cascades,
            far_shadow_map_size: maps.far,
            cull: self.cull.cull_kernels.is_some(),
            two_pass: self.two_pass_occlusion_built(),
            hiz: self.cull.hiz.is_some(),
            shadow_receivers: self.shadow_receivers.is_some(),
            view_samples: self.view_samples.is_some(),
            bloom_chain: self.bloom.is_some(),
            upscaler: self.upscale.as_ref().map(|u| ResidentUpscaler {
                reads_reactive: u.reactive_reader().reads(),
            }),
            particles: self.particle.resources.is_some(),
            fog: self.fog.resources.is_some(),
            decals: self.decal.resources.is_some(),
            lines: self.lines.resources.is_some(),
            atmosphere: self.atmosphere.is_some(),
            clouds: self.atmosphere.as_ref().is_some_and(|a| a.clouds.is_some()),
            rt_transparent: self
                .transparent
                .as_ref()
                .is_some_and(super::transparent::TransparentResources::rt_pipelines_ready),
            taa: self.taa.is_some(),
            disocclusion: self.disocclusion.is_some(),
            model_history: self.gbuffer_targets().is_some() && self.cull.model_history.is_some(),
            reflection_composite: self.reflection_composite.is_some(),
        }
    }

    // What the world puts on screen this frame, for the frame's graph gates.
    fn frame_content(&self, params: &FrameParams<'_>) -> FrameContent {
        FrameContent {
            world_hidden: params.world_hidden,
            cull_records: self.state.draw.record_count(),
            shadowed_spot_count: self.spot_shadow.count(),
            bloom_intensity: self.post_process.bloom_intensity,
            bvh_live: self.rt.accel.is_some(),
            emitters: !self.state.particles.is_empty(),
            late_emitters: self.state.particles.draws_after_transparent(),
            fog: self.state.fog.settings().is_some_and(|s| s.contributes()),
            decals: !self.state.decals.is_empty(),
            visible_surfaces: self
                .transparent
                .as_ref()
                .is_some_and(super::transparent::TransparentResources::any_visible),
            visible_see_through: self.see_through_mesh_visible(),
            planar_targets: self
                .planar_reflection
                .as_ref()
                .is_some_and(super::planar::PlanarReflectionSet::has_targets),
            water_planar_slot: self
                .transparent
                .as_ref()
                .is_some_and(super::transparent::TransparentResources::water_planar_slot_live),
            lines: !params.lines.is_empty(),
            visible_volumes: self
                .raymarch
                .as_ref()
                .and_then(super::raymarch::RaymarchResources::visible_bounds),
            atmosphere: self.atmosphere.as_ref().is_some_and(|a| a.frame.is_some()),
            clouds: self
                .atmosphere
                .as_ref()
                .and_then(|a| a.clouds.as_ref())
                .is_some_and(super::clouds::CloudState::live),
            water_sim: self.water_sim_wave(),
            grass: self.grass.as_ref().map(|g| g.field.reach()),
            ssgi_motion: self.ssgi.as_ref().is_some_and(|s| s.settings.contributes()),
            prop_probe: params
                .prop_probe
                .filter(|_| self.prop_probe_supported())
                .map(|p| p.bounds()),
        }
    }

    // Plan this frame in the engine over what this backend holds, then put what the
    // encoders read from `&self` in place: the spot slices and the jitter the
    // upscaler is dispatched with.
    fn plan_frame(
        &mut self,
        params: &FrameParams<'_>,
        render_size: [u32; 2],
    ) -> RenderResult<FramePlan> {
        let resident = self.resident_features(render_size);
        let content = self.frame_content(params);
        // The upscaler prescribes its jitter sequence (FSR queries its FFX-tuned
        // offsets; DLSS / XeSS use the shared Halton-2/3) at the plan's phase.
        let phase = self.state.planner.jitter_phase();
        let upscaler_jitter = self.upscale.as_ref().map(|up| up.jitter_offset(phase));
        let surface = SurfaceInputs {
            prefilter_mip_count: self.scene.prefilter_mip_count as f32,
            irradiance: self.irradiance_lane(),
            screen_bounce: self.screen_bounce(),
        };
        let inputs = PlanInputs {
            camera: camera_inputs(&self.state, params),
            elapsed: narrow_f32(params.elapsed),
            render_size,
            resident,
            content,
            upscaler_jitter,
            lights: &self.state.lights,
            probes: self.state.probes.records(),
            fog: self.state.fog.settings(),
            pre_exposure: self.pre_exposure,
            adaptation: self.auto_exposure.adaptation.as_ref(),
            surface,
            effects: EffectInputs {
                ssao: self.ssao.as_ref().map(|s| s.settings),
                ssr: self.ssr.as_ref().and_then(|s| s.settings),
                ssgi: self.ssgi.as_ref().map(|s| (s.settings, s.frame())),
                rt: self.rt_reflections.as_ref().map(|r| r.settings),
            },
        };
        let plan = self.state.planner.plan(&self.state.view, &inputs)?;
        self.spot_shadow.render_mask = self.state.planner.shadow.spot_mask;
        if let Some(up) = self.upscale.as_ref() {
            up.jitter()
                .set(jitter::pixel_center_offset(plan.camera.jitter_px));
        }
        Ok(plan)
    }
}

// What `begin` acquired for a frame: its in-flight slot, the swapchain image,
// the outer "start" and "end" command buffers (both recording), and the
// render extent.
pub(crate) struct VkFrame {
    frame_idx: usize,
    image_index: u32,
    start_cmd: vk::CommandBuffer,
    cmd: vk::CommandBuffer,
    extent: vk::Extent2D,
}

impl FrameDevice for VkContext {
    type Frame = VkFrame;

    fn frame_scene(&mut self) -> &mut SceneState {
        &mut self.state
    }

    fn draws_atmosphere(&self) -> bool {
        self.atmosphere.is_some()
    }

    fn prepare(&mut self, params: &FrameParams<'_>) -> RenderResult<()> {
        self.frame_capture.arm(params.capture);
        if let Some(atmo) = self.atmosphere.as_mut() {
            atmo.frame = params.atmosphere;
        }
        self.apply_pending_rebuilds()?;
        // A moved world's decals and grass move with it whatever happens to
        // history.
        if let Some(rebase) = &params.rebase {
            self.state.decals.rebase(rebase);
            self.rebase_grass(rebase);
            self.rebase_water(rebase);
            self.state.particles.rebase(rebase);
        }
        Ok(())
    }

    // The TAA and SSGI rings, and the upscaler's history on its next dispatch.
    fn reset_history(&mut self) {
        if let Some(taa) = &mut self.taa {
            taa.pass.reset_history();
        }
        if let Some(ssgi) = &mut self.ssgi {
            ssgi.reset_history();
        }
        if let Some(disocclusion) = &mut self.disocclusion {
            disocclusion.reset_history();
        }
        if let Some(composite) = &mut self.reflection_composite {
            composite.reset_history();
        }
        if let Some(upscaler) = &self.upscale {
            upscaler.request_history_reset();
        }
    }

    // The slot this frame reuses holds what the frame before it measured,
    // retired by the fence `begin` waited on.
    fn retired_receivers(&mut self, frame: &VkFrame) -> Option<ReceiverBounds> {
        self.shadow_receivers.as_ref()?.read(frame.frame_idx)
    }

    fn measure_view(&mut self, frame: &VkFrame) {
        if let Some(cells) = self
            .view_samples
            .as_ref()
            .and_then(|v| v.read(frame.frame_idx))
        {
            self.state.planner.view.measured(cells);
        }
    }

    fn begin(&mut self, params: &FrameParams<'_>) -> RenderResult<Option<VkFrame>> {
        // Park the whole frame while the window is minimized; Vulkan rejects zero
        // extents, and the message pump keeps running for the restore.
        if self.frame_is_parked() {
            return Ok(None);
        }

        let frame_idx = self.current_frame;
        let mut gpu_wait = self.wait_frame_slot(frame_idx)?;
        self.retire_frame_captures(frame_idx);
        self.reserve_frame_capture();
        // Staged geometry writes go ahead of everything this frame submits.
        self.flush_geometry_uploads()?;
        self.service_background_work(narrow_f32(params.elapsed), frame_idx);
        let timings = self.read_gpu_timings(frame_idx);
        let gpu_done = self.read_gpu_done(frame_idx);
        self.frame_input_sampled_us[frame_idx] = params.input_sampled_us;
        self.begin_frame_stats(gpu_wait, &timings, gpu_done);
        let Some(image_index) = self.acquire_frame(frame_idx, &mut gpu_wait)? else {
            return Ok(None);
        };
        // Only a frame that renders moves the history's pre-exposure on.
        self.pre_exposure.advance(self.post_process.exposure);
        if let Some(up) = &self.upscale
            && self.upscale_exposure.advance(&self.pre_exposure)
        {
            up.request_history_reset();
        }

        // The outer "end" buffer: Composite + the post-graph work, submitted
        // after the "start" buffer and every per-pass buffer.
        let cmd = self.commands.command_buffers[frame_idx];
        // SAFETY: `cmd` belongs to this frame slot, whose fence was already waited on, so it is not
        // in flight and may be reset.
        unsafe {
            self.hw
                .device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
        }
        .map_err(|e| crate::vulkan::error::map_vk_result(e, "reset cmd buf"))?;
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: the reset above left `cmd` in the initial state; beginning it puts it in the
        // recording state the rest of the frame relies on.
        unsafe { self.hw.device.begin_command_buffer(cmd, &begin_info) }
            .map_err(|e| crate::vulkan::error::map_vk_result(e, "begin cmd buf"))?;

        // The scene rasterizes at render resolution (== swapchain extent unless
        // upscaling). Cascade / projection aspect, the HDR graph dims, and the
        // sub-pixel jitter all derive from this, not the display extent.
        let extent = self.targets.render_extent;
        self.size_grass([extent.width, extent.height], frame_idx)?;
        self.grass_lod = self.grass.as_ref().map(|g| {
            g.field
                .lod_view(concinnity_engine::gfx::projection::focal_px(
                    extent.height as f32,
                    params.fov_y_radians,
                ))
        });

        let start_cmd = self.record_frame_start(frame_idx, params.world_hidden)?;

        // Push this frame's skinning matrices into the per-frame joint buffers
        // before the skin fold reads them. No-op when no SkinnedMesh is
        // declared.
        self.upload_joint_matrices(frame_idx);
        // Push this frame's morph weights into the per-frame weight buffers the
        // skin fold reads. No-op when no SkinnedMesh carries morph targets.
        self.upload_morph_weights(frame_idx);

        // Line resources, built on the first frame that publishes lines so the graph
        // gate sees them that frame; this slot's fence already retired its old reads.
        self.ensure_line_pipeline(frame_idx, params.lines);

        Ok(Some(VkFrame {
            frame_idx,
            image_index,
            start_cmd,
            cmd,
            extent,
        }))
    }

    fn plan(&mut self, frame: &VkFrame, params: &FrameParams<'_>) -> RenderResult<FramePlan> {
        self.plan_frame(params, [frame.extent.width, frame.extent.height])
    }

    fn execute(
        &mut self,
        frame: VkFrame,
        plan: &FramePlan,
        frame_params: &FrameParams<'_>,
    ) -> RenderResult<()> {
        let FrameParams {
            water_time,
            cam_pos,
            water_stirs,
            ..
        } = *frame_params;
        let VkFrame {
            frame_idx,
            image_index,
            start_cmd,
            cmd,
            ..
        } = frame;
        let device = self.hw.device.clone();
        let device = &device;

        // The plan's blocks into this frame's ring slots.
        if self.shadow.enabled() {
            let plan = &self.state.planner.shadow;
            upload_shadow_uniforms(&self.shadow.ubos[frame_idx], &plan.uniforms);
            upload_shadow_uniforms(&self.shadow.probe_ubos[frame_idx], &plan.probe_uniforms);
        }
        self.prepare_atmosphere(frame_idx, plan.atmosphere);
        // The transparent pass hazes through this frame's atmosphere, which
        // the view's air flag follows; the slot's fence has passed.
        let air = self
            .atmosphere
            .as_ref()
            .and_then(|a| a.transparent_air(frame_idx));
        if let Some(t) = self.transparent.as_mut() {
            t.wire_air(&self.hw.device, frame_idx, air);
        }
        self.prepare_water_wake(
            cam_pos,
            water_time,
            plan.passes.get(PassId::WaterSim).runs,
            water_stirs,
        );
        self.write_cluster_params(frame_idx, &plan.cluster);
        self.uniforms.view_ubo_buffers[frame_idx].write_val(0, &plan.view);

        // Light uniforms for this frame. Written only into slots a live edit
        // (directional set / ambient scale) has re-armed, so a steady world
        // writes nothing after the ring has caught up.
        if self.state.lights.take_dirty(frame_idx) {
            upload_light_uniforms(
                &self.uniforms.light_ubo_buffers[frame_idx],
                self.state.lights.uniforms(),
            );
        }
        let hand_off = self
            .grass
            .as_ref()
            .zip(self.grass_lod.as_ref())
            .map(|(grass, lod)| (lod, grass.crossfade_phase()));
        self.uniforms.canopy = self
            .canopy_field
            .as_ref()
            .map_or_else(Default::default, |field| {
                self.state.canopy_params(field, hand_off, water_time)
            });
        self.uniforms.canopy_buffers[frame_idx].write_val(0, &self.uniforms.canopy);
        self.uniforms.canopy_tables.update(
            self.canopy_field.as_ref().map_or(&[], |f| f.tables()),
            frame_idx,
        );

        self.prepare_prop_probe(frame_params.prop_probe, plan.inputs.prop_probe_enabled);
        let planar = self.plan_mirrors(plan);
        // Reflection-probe count + records (global set 0 bindings 7 + 17): count
        // 0 (sky reflection) until a probe bakes, so the forward shader keeps the
        // sky path. Uploaded every frame so a later install is picked up
        // immediately.
        self.upload_probe_set(frame_idx)?;

        // Compute-cull host-side prep: rebuild this frame's `GpuObjectData` +
        // `GpuDrawArgs` storage buffers with the latest per-object state, on a
        // frame whose plan runs the cull, so the `PassId::Cull` dispatch the
        // graph executor records below sees fresh data.
        if let Some(history) = plan.records {
            let packed = std::time::Instant::now();
            let packing = self.build_record_buffers(frame_idx, cam_pos, history);
            self.state.spans.set(FrameSpans {
                record_pack_us: concinnity_host::clock::micros_since(packed),
                ..self.state.spans.get()
            });
            let mut stats = self.frame_stats.get();
            stats.packing_fan_out = packing;
            self.frame_stats.set(stats);
        }

        let params = GraphFrameParams {
            plan,
            frame: frame_params,
            cmd,
            image_index,
            frame_idx,
            planar,
            scene: self.scene_resumers(plan),
        };
        // The submission order before the caller's "end" buffer: `start`, then the
        // pass buffers in graph order, which is GPU order on the single queue.
        let mut submit = std::mem::take(&mut self.submit_scratch);
        submit.clear();
        submit.push(start_cmd);
        self.execute_graph(&plan.graph, &params, &mut submit)?;

        self.finish_frame_stats();

        // SAFETY: `begin` began `cmd`, and nothing has ended it: the graph's
        // arms recorded into it through `GraphFrameParams::cmd`.
        let rec = unsafe { Recorder::assume_recording(device, cmd) };
        // End-of-frame timestamp for the profiler overlay. Pairs with the
        // TOP_OF_PIPE write in the start buffer (the block's first pair).
        if let Some(pool) = self.hw.timestamp_query_pool {
            let (_, wf_end) = pass_timing::whole_frame_pair(frame_idx);
            rec.write_timestamp(vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, wf_end);
        }

        let capture = self.record_frame_capture(&rec, image_index);

        let cmd = rec
            .end()
            .map_err(|e| crate::vulkan::error::map_vk_result(e, "end cmd buf"))?;
        // The outer "end" buffer (Composite + post-graph work + trailing
        // timestamp) submits last, after every per-pass buffer.
        submit.push(cmd);

        let started = std::time::Instant::now();
        let submitted = self.submit_and_present(frame_idx, image_index, &submit);
        self.submit_scratch = submit;
        let mut stats = self.frame_stats.get();
        stats.submit_present_us = concinnity_host::clock::micros_since(started);
        self.frame_stats.set(stats);
        // A submitted frame's capture waits for its slot's fence; a failed one
        // is reported as a dropped frame by the caller.
        if let Some(capture) = capture
            && submitted.is_ok()
        {
            self.frame_capture.park(frame_idx, capture);
        }
        submitted
    }

    // What the TAA and SSGI accumulations wrote is next frame's history.
    fn finish(&mut self, plan: &FramePlan) {
        if plan.motion_read
            && let Some(taa) = &mut self.taa
        {
            taa.pass.advance();
        }
        if let Some(ssgi) = &mut self.ssgi {
            ssgi.advance();
        }
        if let Some(disocclusion) = &mut self.disocclusion {
            disocclusion.advance();
        }
        if let Some(composite) = &mut self.reflection_composite {
            composite.advance();
        }
    }
}

// Helper: write ShadowUniforms into one persistently-mapped slot of the
// per-frame-in-flight ring. The slot belongs to a frame whose fence the caller
// already waited.
pub(super) fn upload_shadow_uniforms(ubo: &super::allocator::PooledBuffer, su: &ShadowUniforms) {
    ubo.write_val(0, su);
}

// Helper: write LightUniforms into one persistently-mapped slot of the
// per-frame-in-flight ring. The slot belongs to a frame whose fence the caller
// already waited.
pub(super) fn upload_light_uniforms(
    light_ubo: &super::allocator::PooledBuffer,
    lu: &LightUniforms,
) {
    light_ubo.write_val(0, lu);
}

// Helper: one-shot upload of the per-scene local lights into the static SSBO.
// An empty scene leaves the 1-element placeholder buffer untouched
// (num_local_lights == 0 keeps the shader from reading it). Mirrors the single
// upload path of upload_light_uniforms; the SSBO is never rewritten per-frame.
pub(super) fn upload_static_records<T: Copy>(
    buffer: &super::allocator::PooledBuffer,
    records: &[T],
) {
    if records.is_empty() {
        return;
    }
    buffer.write_slice(0, records);
}

impl RenderBackend for VkContext {
    fn window(&self) -> &dyn WindowControl {
        self.platform_window().control()
    }

    fn window_mut(&mut self) -> &mut dyn WindowControl {
        self.platform_window_mut().control_mut()
    }

    fn wait_idle(&self) {
        // Staged geometry writes count as submitted work, so an idle device has
        // applied them.
        if let Err(e) = self.flush_geometry_uploads() {
            tracing::error!("geometry upload submit failed: {e}");
        }
        // SAFETY: a wait on this device's own queues; it takes no borrowed state.
        if let Err(e) = unsafe { self.hw.device.device_wait_idle() } {
            tracing::error!("device wait idle failed: {e}");
        }
    }

    fn draw_frame(&mut self, params: FrameParams<'_>) -> RenderResult<()> {
        drive_frame(self, params, concinnity_host::clock::monotonic_micros)
    }

    // Block on the next frame slot's fence ahead of the draw. The fence stays
    // signaled until the draw resets it, so the draw's own wait returns at
    // once, and a failure surfaces there.
    #[expect(
        clippy::let_underscore_must_use,
        reason = "a failed wait surfaces on the draw's own wait on the same fence"
    )]
    fn prepare_frame(&mut self) {
        if self.frame_is_parked() {
            return;
        }
        let fence = self.frame_sync.in_flight[self.current_frame];
        // SAFETY: the fence belongs to the next frame slot and was created from this device; the
        // slice borrows it for the call.
        let _ = unsafe {
            self.hw
                .device
                .wait_for_fences(std::slice::from_ref(&fence), true, u64::MAX)
        };
    }
}
