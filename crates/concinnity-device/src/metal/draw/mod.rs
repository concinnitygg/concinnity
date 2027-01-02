//! `RenderBackend` for `MtlContext`: the per-frame orchestration. The per-pass GPU
//! encoders live in sibling files:
//!
//!   shadow.rs    cascaded shadow map (depth-only, one render pass per cascade)
//!   main.rs      main HDR pass, GPU-driven bindless geometry
//!   composite.rs ACES tonemap + FXAA composite + text overlay
//!
//! Other passes (SSAO, SSR pre + resolve, fog, velocity, TAA, bloom,
//! auto-exposure) live in their own files at the `metal/` level alongside
//! `fog.rs`, `post.rs`, etc., and are invoked through the
//! `self.encode_*` methods defined there.
#![deny(unsafe_op_in_unsafe_fn)]

mod composite;
// pub(in crate::metal) so the render-graph executor, planar mirror, and probe
// bake can name the shared main-pass param structs defined here.
mod far_shadow;
pub(in crate::metal) mod main;
mod scene_textures;
pub(in crate::metal) mod shadow;
mod spot_shadow;
mod stages;

use concinnity_core::math::{SaturatingFrom, narrow_f32};
use concinnity_engine::environment::planet::Rebase;
use concinnity_engine::gfx::projection::focal_px;
use concinnity_engine::gfx::render_types::ReceiverBounds;
use concinnity_engine::profile::FrameSpans;
use concinnity_engine::render::backend::{FrameParams, RenderBackend, WindowControl};
use concinnity_engine::render::environment::grass::frame::GrassRequest;
use concinnity_engine::render::environment::water::host::WaterHost as _;
use concinnity_engine::render::frame::plan::{FrameDevice, FramePlan, drive_frame};
use concinnity_engine::render::post::device::PostExtent;
use concinnity_engine::render::probe::prop_schedule::PropProbeHost as _;
use concinnity_engine::render::rt_accel::RtUpdate;
use concinnity_engine::render::scene_state::SceneState;
use concinnity_engine::render::shader::reload::ShaderReloadHost as _;
use concinnity_engine::render::{backend::error, render_graph};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandQueue as _};

use self::scene_textures::SceneTextures;
use self::stages::{AcquiredFrame, HistoryBuffers, PresentFrame, SceneBufferArgs, SceneBuffers};
use super::context::MtlContext;
use super::graph_exec::GraphFrameParams;

impl RenderBackend for MtlContext {
    fn window(&self) -> &dyn WindowControl {
        &self.window_state().appkit
    }

    fn window_mut(&mut self) -> &mut dyn WindowControl {
        &mut self.window_state_mut().appkit
    }

    // Block until the GPU has finished all in-flight work.
    fn wait_idle(&self) {
        if let Some(cmd_buf) = self.hw.command_queue.commandBuffer() {
            cmd_buf.commit();
            cmd_buf.waitUntilCompleted();
        }
    }

    // Reserve the next frame's slot ahead of its draw: blocks until the GPU
    // retires an older frame. A minimized window draws nothing, so it reserves
    // nothing; a slot already reserved is kept.
    fn prepare_frame(&mut self) {
        if self.prepared_slot.is_none() && !self.window_state().appkit.window_minimized() {
            self.prepared_slot = Some(self.frame_pacing.acquire());
        }
    }

    // Pump NSEvents and encode one frame. GPU failures surface asynchronously,
    // on a later call. The frame runs in its own autorelease pool; without one
    // the per-frame Metal objects pile up in the never-drained outer pool until
    // memory runs out.
    fn draw_frame(&mut self, params: FrameParams<'_>) -> error::RenderResult<()> {
        if let Some(e) = self.take_device_error() {
            return Err(e);
        }
        objc2::rc::autoreleasepool(|_| {
            drive_frame(self, params, concinnity_host::clock::monotonic_micros)
        })
    }
}

// What `begin` acquired for a frame: its in-flight slot and drawable, the
// command buffer the presenter records into, and the per-frame buffers built
// ahead of the plan.
pub(crate) struct MtlFrame {
    acquired: AcquiredFrame,
    pass_timing_slot: usize,
    cmd_buf: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    skinned_joint_bufs: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    skinned_morph_weight_bufs: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    render_size: [u32; 2],
}

impl FrameDevice for MtlContext {
    type Frame = MtlFrame;

    fn frame_scene(&mut self) -> &mut SceneState {
        &mut self.state
    }

    fn draws_atmosphere(&self) -> bool {
        self.atmosphere.is_some()
    }

    fn prepare(&mut self, params: &FrameParams<'_>) -> error::RenderResult<()> {
        self.frame_capture.arm(params.capture);
        if let Some(atmo) = self.atmosphere.as_mut() {
            atmo.frame = params.atmosphere;
        }
        self.apply_shader_reload()
    }

    fn rebase_content(&mut self, rebase: &Rebase) {
        self.rebase_grass(rebase);
        self.rebase_water(rebase);
    }

    // The TAA and SSGI rings, and MetalFX's history on its next encode.
    fn reset_history(&mut self) {
        if let Some(taa) = self.taa.pass.as_mut() {
            taa.reset_history();
        }
        if let Some(ssgi) = self.ssgi.pass.as_mut() {
            ssgi.reset_history();
        }
        if let Some(disocclusion) = self.disocclusion.as_mut() {
            disocclusion.reset_history();
        }
        if let Some(composite) = self.ssr.composite.as_mut() {
            composite.reset_history();
        }
        if let Some(glass) = self.glass.reflection_targets.as_mut() {
            glass.history.reset_history();
        }
        self.upscale.reset.request();
    }

    fn begin(&mut self, params: &FrameParams<'_>) -> error::RenderResult<Option<MtlFrame>> {
        if objc2::MainThreadMarker::new().is_none() {
            return Err(error::RenderError::Other(
                "draw_frame must be called from the main thread".into(),
            ));
        }
        let pass_timing_slot = self.begin_frame_stats();
        if self.window_state().appkit.closed() {
            return Ok(None);
        }
        // Nothing a minimized window draws can be seen; park the frame until
        // it is restored.
        if self.window_state().appkit.window_minimized() {
            return Ok(None);
        }
        let Some(acquired) = self.acquire_frame(params.world_hidden) else {
            return Ok(None);
        };
        let ring_slot = acquired.ring_slot;

        let cmd_buf = self
            .hw
            .command_queue
            .commandBuffer()
            .ok_or_else(|| error::RenderError::Other("failed to get command buffer".into()))?;

        self.service_background_work(narrow_f32(params.elapsed), ring_slot);

        // Transient per-frame GPU buffers holding each skinned object's joint
        // matrices. Built once and reused across the shadow cascades and the
        // main pass. Empty when no SkinnedMesh is in the world.
        let skinned_joint_bufs = self.build_joint_buffers(ring_slot)?;

        // Per-object morph weights for the skinned fold, from the same ring slot.
        let skinned_morph_weight_bufs = self.build_morph_weight_buffers(ring_slot)?;

        let (render_w, render_h) = self.resize_frame_targets()?;
        if let Some(grass) = self.grass.as_mut() {
            grass.resize(&self.hw.device, [render_w, render_h])?;
        }
        self.grass_lod = self.grass.as_ref().map(|g| {
            g.field
                .lod_view(focal_px(render_h as f32, params.fov_y_radians))
        });

        // Update the BVH ahead of the plan, so every pass agrees with it on
        // whether this frame traces. Skipped while the world is hidden; a topology
        // change stays owed. A failed rebuild keeps last frame's BVH.
        if !params.world_hidden {
            let rt_started = std::time::Instant::now();
            self.rt_dynamic_update(
                super::raytrace::RtFrame {
                    id: acquired.frame_id,
                    ring_slot,
                },
                &skinned_joint_bufs,
            );
            self.state.spans.set(FrameSpans {
                rt_accel_us: concinnity_host::clock::micros_since(rt_started),
                ..self.state.spans.get()
            });
        }

        // Line pipeline: built on the first frame that publishes lines, so the
        // plan's graph gate sees it live this same frame.
        self.ensure_line_pipeline(!params.lines.is_empty());

        Ok(Some(MtlFrame {
            acquired,
            pass_timing_slot,
            cmd_buf,
            skinned_joint_bufs,
            skinned_morph_weight_bufs,
            render_size: [render_w, render_h],
        }))
    }

    // The slot this frame reuses holds what the frame before it measured,
    // retired by the fence `begin` waited on.
    fn retired_receivers(&mut self, frame: &MtlFrame) -> Option<ReceiverBounds> {
        self.shadow_receivers
            .as_ref()?
            .read(frame.acquired.ring_slot)
    }

    fn measure_view(&mut self, frame: &MtlFrame) {
        if let Some(cells) = self
            .view_samples
            .as_ref()
            .and_then(|v| v.read(frame.acquired.ring_slot))
        {
            self.state.planner.view.measured(cells);
        }
    }

    fn plan(
        &mut self,
        frame: &MtlFrame,
        params: &FrameParams<'_>,
    ) -> error::RenderResult<FramePlan> {
        self.plan_frame(params, frame.render_size)
    }

    fn execute(
        &mut self,
        frame: MtlFrame,
        plan: &FramePlan,
        frame_params: &FrameParams<'_>,
    ) -> error::RenderResult<()> {
        let FrameParams {
            elapsed: elapsed_f64,
            water_time,
            cam_pos,
            text_calls,
            lines,
            world_hidden,
            grass_benders,
            water_stirs,
            input_sampled_us,
            ..
        } = *frame_params;
        let elapsed = narrow_f32(elapsed_f64);
        let MtlFrame {
            acquired:
                AcquiredFrame {
                    frame_slot,
                    drawable,
                    ring_slot,
                    ..
                },
            pass_timing_slot,
            cmd_buf,
            skinned_joint_bufs,
            skinned_morph_weight_bufs,
            ..
        } = frame;

        self.prepare_prop_probe(frame_params.prop_probe, plan.inputs.prop_probe_enabled);
        let planar = self.plan_mirrors(plan);
        let texture_signature = self.refresh_probe_records_and_residency(ring_slot)?;

        let SceneBuffers {
            object_buffer,
            material_params,
            cull_draw_args,
            bindless_tex_args,
        } = self.build_scene_buffers(SceneBufferArgs {
            ring_slot,
            cam_pos,
            elapsed,
            world_hidden,
            records: plan.records,
            texture_signature,
        })?;

        let SceneTextures {
            scene_input,
            scene_color,
        } = self.scene_textures()?;

        self.prepare_atmosphere(
            plan.atmosphere,
            plan.passes.get(render_graph::PassId::Atmosphere).runs,
        )?;
        self.prepare_water_wake(
            cam_pos,
            water_time,
            plan.passes.get(render_graph::PassId::WaterSim).runs,
            water_stirs,
        );

        // This frame's ribbon geometry, written into this slot's persistent
        // vertex buffer up front for the same reason the text geometry is: the
        // line pass encodes through `&self`, so it cannot upload for itself.
        self.upload_lines(ring_slot, lines)?;

        let hand_off = self
            .grass
            .as_ref()
            .zip(self.grass_lod.as_ref())
            .map(|(grass, lod)| (lod, grass.crossfade_phase()));
        self.canopy = self
            .canopy_field
            .as_ref()
            .map_or_else(Default::default, |field| {
                self.state.canopy_params(field, hand_off, water_time)
            });
        self.canopy_tables.update(
            &self.hw.device,
            self.canopy_field.as_ref().map_or(&[], |f| f.tables()),
        )?;
        // The grass kernel's inputs, advanced only on a frame whose graph runs it,
        // so the draw-argument slot it fills alternates frame to frame.
        let grass_started = std::time::Instant::now();
        let grass_frame = GrassRequest::of(plan, grass_benders)
            .and_then(|request| self.prepare_grass_frame(ring_slot, &request));
        self.state.spans.set(FrameSpans {
            grass_us: concinnity_host::clock::micros_since(grass_started),
            ..self.state.spans.get()
        });
        let HistoryBuffers {
            deformed_this_frame,
            deformed_prev_frame,
            prev_model_buffer,
            history_targets,
        } = self.build_history_buffers(ring_slot, object_buffer.is_some())?;
        // Write this frame's HUD text into the slot's upload buffer up front,
        // past the fence, so the composite binds sub-ranges of one buffer.
        self.text
            .upload
            .upload(&self.hw.device, ring_slot, text_calls)?;

        let params = GraphFrameParams {
            plan,
            frame: frame_params,
            cmd_buf: &cmd_buf,
            skinned_joint_bufs: &skinned_joint_bufs,
            skinned_morph_weight_bufs: &skinned_morph_weight_bufs,
            scene_color: Some(&scene_color),
            ring_slot,
            planar,
            object_buffer: object_buffer.as_ref(),
            material_params: material_params.as_ref(),
            bindless_tex_args: bindless_tex_args.as_ref(),
            deformed_skinned: deformed_this_frame.as_ref(),
            deformed_prev: deformed_prev_frame.as_ref(),
            prev_model_buffer: prev_model_buffer.as_ref(),
            history_targets: &history_targets,
            draw_args_buffer: cull_draw_args.as_ref(),
            grass: grass_frame.as_ref(),
            scene_pre_taa: if self.taa.enabled
                || self.upscale.scaler.is_some()
                || plan.inputs.transparent_enabled
                || plan.inputs.clouds_enabled
            {
                Some(&scene_input)
            } else {
                None
            },
        };
        // The frame's completion join: every command buffer registers before
        // commit and arrives from its handler, and the last arrival resolves
        // timings and releases the frame slot. The submission token holds it
        // open through recording, error paths included. Timings resolve here
        // because the async queue's `HizFinal` can finish after the composite.
        let gpu_time = std::sync::Arc::clone(&self.diagnostics.gpu_time_us);
        let pass_times = std::sync::Arc::clone(&self.diagnostics.pass_times_us);
        let pass_async = std::sync::Arc::clone(&self.diagnostics.pass_async_mask);
        let gpu_overlap = std::sync::Arc::clone(&self.diagnostics.gpu_overlap_us);
        let gpu_gap_beside_async = std::sync::Arc::clone(&self.diagnostics.gpu_gap_beside_async_us);
        let gpu_done = std::sync::Arc::clone(&self.diagnostics.gpu_done);
        let span_end = std::sync::Arc::clone(&self.diagnostics.gpu_span_end_ns);
        let async_mask = plan.graph.async_pass_mask();
        let pass_buffer = self
            .diagnostics
            .pass_timing
            .as_ref()
            .map(|p| super::pass_timing::SendableSampleBuf(p.buffer_for(pass_timing_slot)));
        let (join, submission_token) = frame_slot.into_join(Box::new(move |join| {
            use std::sync::atomic::Ordering as AtomicOrdering;
            let mut frame_us = join.composite_span_us.load(AtomicOrdering::Relaxed);
            let mut overlap_us = 0;
            let mut gap_beside_async_us = 0;
            if let Some(buf) = &pass_buffer {
                // Which passes ran this frame. The sample buffer is reused
                // across frames and never cleared, so a pass absent this
                // frame would otherwise resolve to its last run's stale
                // timestamps; the resolve zeroes those slots.
                let mask = join.active_passes.load(AtomicOrdering::Relaxed);
                let timings = super::pass_timing::resolve_frame(&buf.0, mask, async_mask);
                let per_slot = timings.as_ref().map(|t| &t.per_slot);
                for (i, slot) in pass_times.iter().enumerate() {
                    slot.store(per_slot.map_or(0, |p| p[i]), AtomicOrdering::Relaxed);
                }
                pass_async.store(async_mask, AtomicOrdering::Relaxed);
                let micros = |ns: u64| u32::saturating_from(ns / 1000);
                // First graphics-queue pass start to last end, clipped at
                // the previous frame's end: what this frame added to the
                // GPU timeline, which the per-pass times cannot be summed
                // into once passes overlap.
                if let Some(t) = &timings
                    && let Some((start, end)) = t.span
                {
                    let previous = span_end.fetch_max(end, AtomicOrdering::Relaxed);
                    let span = concinnity_engine::render::backend::pass_timing::FrameSpan::after(
                        start, end, previous,
                    );
                    frame_us = micros(span.own);
                    overlap_us = micros(span.overlap);
                    gap_beside_async_us = micros(t.gap_beside_async);
                }
            }
            gpu_time.store(frame_us, AtomicOrdering::Relaxed);
            gpu_overlap.store(overlap_us, AtomicOrdering::Relaxed);
            gpu_gap_beside_async.store(gap_beside_async_us, AtomicOrdering::Relaxed);
            // The last part of the frame just retired, so this is when its
            // GPU work ended on the host clock.
            if let (Some(input_sampled_us), Ok(mut slot)) = (input_sampled_us, gpu_done.lock()) {
                *slot = Some(concinnity_engine::profile::GpuDone {
                    input_sampled_us,
                    done_us: concinnity_host::clock::monotonic_micros(),
                });
            }
        }));

        let submission = self.execute_graph(&plan.graph, &params, &join)?;
        if let Some(timing) = self.diagnostics.pass_timing.as_ref() {
            join.active_passes
                .store(timing.attached_mask(), std::sync::atomic::Ordering::Relaxed);
        }
        let started = std::time::Instant::now();
        self.submit_and_present(PresentFrame {
            cmd_buf,
            drawable,
            join,
            pending_terminal: submission.pending_terminal,
            submission_token,
        });
        self.diagnostics.frame_stats.submit_present_us =
            concinnity_host::clock::micros_since(started);

        Ok(())
    }

    // What the TAA and SSGI accumulations wrote is next frame's history.
    fn finish(&mut self, plan: &FramePlan) {
        if plan.motion_read
            && let Some(taa) = self.taa.pass.as_mut()
        {
            taa.advance();
        }
        if let Some(ssgi) = self.ssgi.pass.as_mut() {
            ssgi.advance();
        }
        if let Some(disocclusion) = self.disocclusion.as_mut() {
            disocclusion.advance();
        }
        if let Some(composite) = self.ssr.composite.as_mut() {
            composite.advance();
        }
        if let Some(glass) = self.glass.reflection_targets.as_mut() {
            glass.history.advance();
        }
        self.state.see_through.advance(
            &self.state.draw.objects,
            &self.glass.seethrough_mesh_indices,
        );
    }
}

impl MtlContext {
    // Keep the acceleration structure current per the shared update plan:
    // refresh the head, re-skin, rebuild the TLAS, or keep it. The skinned and
    // topology work commits without waiting, ordered by queue order before the
    // trace. Non-fatal: a failure keeps last frame's BVH and logs once per
    // streak.
    fn rt_dynamic_update(
        &mut self,
        frame: super::raytrace::RtFrame,
        joint_buffers: &[Retained<ProtocolObject<dyn MTLBuffer>>],
    ) {
        // Consumed whether or not anything below runs: a change the BVH cannot
        // follow (RT off, or a mode that never updates) is not owed later.
        let topology_dirty = std::mem::take(&mut self.state.gpu_dirty.rt_topology);
        self.rt.collect_retired(frame.id, self.frames_in_flight);
        if self.rt.settings.is_some() {
            if let Some(reflection) = &self.ssr.reflection {
                use concinnity_core::math::SaturatingFrom;
                use objc2_metal::MTLTexture as _;
                let extent = (
                    u32::saturating_from(reflection.width()),
                    u32::saturating_from(reflection.height()),
                );
                if let Err(e) = super::post::RtRays::fit(&mut self.rt.rays, &self.hw.device, extent)
                {
                    tracing::error!("ray-traced reflections: ray list allocation failed: {e}");
                }
            }
            let result = self.rt_dynamic_update_inner(frame, joint_buffers, topology_dirty);
            crate::rt_report::report_rt_update(&mut self.rt.update_streak, result);
        }
        // Runs with RT off too, so a dropped BVH drains out of the set.
        if let Some(residency) = self.rt.blas_residency.as_mut() {
            // Retire before sync: a pooled BLAS can rejoin the trace the frame
            // it retires.
            residency.retire(frame.id, self.frames_in_flight as u64);
            let traced = self
                .rt
                .accel
                .iter()
                .flat_map(super::raytrace::RtAccelData::traced_blas);
            residency.sync(frame.id, traced);
        }
    }

    fn rt_dynamic_update_inner(
        &mut self,
        frame: super::raytrace::RtFrame,
        joint_buffers: &[Retained<ProtocolObject<dyn MTLBuffer>>],
        topology_dirty: bool,
    ) -> error::RenderResult<RtUpdate> {
        use concinnity_engine::render::rt_accel::{RtDriveInputs, drive_update, seed_wanted};
        let mode = self.rt.dynamic_mode;
        let exclude_seethrough = self.seethrough_meshes_enabled();
        let albedo_count = self.scene.textures.len();
        let skinned_present = self.rt.skinned_geometry
            && !self.state.skinned.draw_objects.is_empty()
            && self.rt.pipelines.skin.is_some()
            && self.skinned.vertex_buffer.is_some()
            && self.skinned.index_buffer.is_some();

        let Some(accel) = self.rt.accel.as_mut() else {
            if seed_wanted(mode, topology_dirty, skinned_present) {
                self.rebuild_rt_accel(albedo_count)?;
            }
            return Ok(RtUpdate::Done);
        };
        // Free resources parked by prior rebuilds that the frames-in-flight fence
        // now guarantees no in-flight frame can still read.
        accel.retire_completed(frame.id, self.frames_in_flight);
        accel.set_albedo_count(albedo_count);
        let skinned_objects = skinned_present.then_some(self.state.skinned.draw_objects.as_slice());
        let skinned = match (
            self.skinned.vertex_buffer.as_ref(),
            self.skinned.index_buffer.as_ref(),
            self.rt.pipelines.skin.as_ref(),
        ) {
            (Some(vertex_buffer), Some(index_buffer), Some(pipe)) => {
                Some(super::raytrace::SkinnedRtInputs {
                    objects: &self.state.skinned.draw_objects,
                    vertex_buffer,
                    index_buffer,
                    joint_matrices: &self.state.skinned.joint_matrices,
                    skin_pipeline: pipe.as_ref(),
                })
            }
            _ => None,
        };
        let mut steps = super::raytrace::RtSteps {
            accel,
            gpu: super::raytrace::RtGpu {
                device: &self.hw.device,
                command_queue: &self.hw.command_queue,
                frames_in_flight: self.frames_in_flight,
            },
            geometry: super::raytrace::RtStaticGeometry {
                vertex_buffer: &self.scene.vertex_buffer,
                index_buffer: &self.scene.index_buffer,
            },
            draw_objects: &self.state.draw.objects,
            exclude_seethrough,
            frame,
            joint_buffers,
            skinned,
        };
        let result = drive_update(
            &mut steps,
            RtDriveInputs {
                mode,
                topology_dirty,
                draw_objects: &self.state.draw.objects,
                skinned: skinned_objects,
                now_us: concinnity_host::clock::monotonic_micros,
                spans: &self.state.spans,
            },
        );
        // The last draw + cluster geometry is gone and no skinned geometry can
        // rejoin (`EmptyHead::Drop`): drop the BVH so a later add re-seeds it.
        if self
            .rt
            .accel
            .as_ref()
            .is_some_and(|a| a.is_spent(skinned_present))
        {
            self.rt.retire_accel(frame.id);
        }
        result
    }

    // Full BVH rebuild from the current draw list, clusters and skinned pose.
    // Replaces `rt_accel` only on a non-empty success.
    pub(in crate::metal) fn rebuild_rt_accel(
        &mut self,
        albedo_count: usize,
    ) -> error::RenderResult<()> {
        use super::raytrace::SkinnedRtInputs;
        let skinned = match (
            &self.skinned.vertex_buffer,
            &self.skinned.index_buffer,
            &self.rt.pipelines.skin,
        ) {
            (Some(svb), Some(sib), Some(pipe))
                if !self.state.skinned.draw_objects.is_empty() && self.rt.skinned_geometry =>
            {
                Some(SkinnedRtInputs {
                    objects: &self.state.skinned.draw_objects,
                    vertex_buffer: svb,
                    index_buffer: sib,
                    joint_matrices: &self.state.skinned.joint_matrices,
                    skin_pipeline: pipe.as_ref(),
                })
            }
            _ => None,
        };
        let built = super::raytrace::build_rt_accel(
            super::raytrace::RtGpu {
                device: &self.hw.device,
                command_queue: &self.hw.command_queue,
                frames_in_flight: self.frames_in_flight,
            },
            super::raytrace::RtStaticGeometry {
                vertex_buffer: &self.scene.vertex_buffer,
                index_buffer: &self.scene.index_buffer,
            },
            super::raytrace::RtSceneGeometry {
                draw_objects: &self.state.draw.objects,
                clusters: &self.instanced.clusters,
            },
            super::raytrace::RtTextureCounts { albedo_count },
            skinned,
            self.seethrough_meshes_enabled(),
        )?;
        if let Some(accel) = built {
            self.rt.accel = Some(accel);
        }
        Ok(())
    }

    // Recreate the drawable-sized targets whose dimensions changed. With
    // MetalFX, the scene renders at the scaler's input size while bloom and the
    // scaler output stay at output resolution.
    fn resize_targets_if_needed(&mut self, want_w: u32, want_h: u32) -> error::RenderResult<()> {
        // A scaler is bound to one size pair, so a new output rebuilds it and
        // resets the history.
        if let Some(u) = self.upscale.scaler.as_ref()
            && (want_w != u.output_width || want_h != u.output_height)
        {
            self.upscale.scaler = Some(super::post::MetalFXUpscaler::new(
                &self.hw.device,
                want_w,
                want_h,
                self.upscale.scale,
            )?);
            self.upscale.reset.rebuilt();
        }

        // Render dimensions come from the scaler itself, since the rounded
        // ratio can land a pixel short.
        let (render_w, render_h) = match self.upscale.scaler.as_ref() {
            Some(u) => (u.input_width.max(1), u.input_height.max(1)),
            None => (want_w, want_h),
        };

        let render_changed =
            render_w != self.targets.hdr.width || render_h != self.targets.hdr.height;
        if render_changed {
            self.targets.hdr = super::texture::create_hdr_targets(
                &self.hw.device,
                render_w,
                render_h,
                self.targets.hdr.sample_count,
            )?;
        }
        // The planar mirror targets follow the render resolution (scaled by the
        // mirror resolution). The layout carries over; only the targets are
        // reallocated.
        if render_changed && let Some(set) = self.planar_reflection.as_mut() {
            set.resize(&self.hw.device, (render_w, render_h))?;
        }
        // The bloom chain reads `scene_color`: at drawable size when the
        // upscaler runs, otherwise at native (= render) resolution. Sized
        // off `want_w/h` either way.
        let bloom_changed = (want_w, want_h) != self.targets.output;
        // The transient pool spans render and bloom resolution, so either
        // change rebuilds it. Consumers fetch pooled textures by label, so a
        // repack is harmless.
        if render_changed || bloom_changed {
            self.targets.transient_pool.rebuild(
                &self.hw.device,
                &render_graph::plan_pool_slots(
                    render_graph::PoolGates::REACHABLE,
                    (render_w, render_h),
                    (want_w, want_h),
                )?,
            )?;
        }
        if bloom_changed {
            if let Some(mut bloom) = self.bloom.take() {
                let r = bloom.resize(
                    &self.post_device(),
                    PostExtent {
                        width: want_w,
                        height: want_h,
                    },
                );
                self.bloom = Some(bloom);
                r?;
            }
            // Recorded only once the chain matches, so a failed resize retries.
            self.targets.output = (want_w, want_h);
        }
        // The TAA history + velocity buffers are render-resolution. Stale
        // history can't be reprojected into the new resolution, so mark
        // it invalid: the next frame passes straight through and
        // accumulation restarts.
        if render_changed && let Some(mut taa) = self.taa.pass.take() {
            let r = taa.resize(
                &self.post_device(),
                PostExtent {
                    width: render_w,
                    height: render_h,
                },
            );
            self.taa.pass = Some(taa);
            r?;
        }
        // The SSAO kernel's raw-occlusion target is render-resolution. Its depth
        // + normal input comes from the unified G-buffer pre-pass (below), and
        // its blurred output is the pool's `ao_output`, rebuilt above.
        let render_extent = PostExtent {
            width: render_w,
            height: render_h,
        };
        if render_changed && let Some(mut ssao) = self.ssao.pass.take() {
            let r = ssao.resize(&self.post_device(), render_extent);
            self.ssao.pass = Some(ssao);
            r?;
        }
        // The reflection target and the composite's output and blur are
        // render-resolution. The reflection target exists when SSR, SSGI, *or*
        // RT reflections are on (RT writes it too). The acceleration structure
        // is resolution-independent, so it is not rebuilt here.
        if render_changed && self.ssr.reflection.is_some() {
            self.ssr.reflection = Some(super::post::create_reflection_target(
                &self.hw.device,
                render_w,
                render_h,
                self.ssr.trace_scale,
            )?);
        }
        if render_changed && let Some(mut composite) = self.ssr.composite.take() {
            let r = composite.resize(&self.post_device(), render_extent);
            self.ssr.composite = Some(composite);
            r?;
        }
        // The pre-pass's depth attachment is render-resolution and stays
        // feature-owned; its three color channels were rebuilt with the pool
        // above.
        if render_changed && self.gbuffer.targets.is_some() {
            self.gbuffer.targets = Some(super::post::create_gbuffer_targets(
                &self.hw.device,
                render_w,
                render_h,
            )?);
        }
        // The SSGI trace targets are render-resolution scaled by `gi_scale`
        // (the composite bilateral-upsamples it back to full resolution).
        if render_changed && let Some(mut ssgi) = self.ssgi.pass.take() {
            let r = ssgi.resize(
                &self.post_device(),
                PostExtent {
                    width: render_w,
                    height: render_h,
                },
            );
            self.ssgi.pass = Some(ssgi);
            r?;
        }
        if render_changed && let Some(mut disocclusion) = self.disocclusion.take() {
            let r = disocclusion.resize(
                &self.post_device(),
                PostExtent {
                    width: render_w,
                    height: render_h,
                },
            );
            self.disocclusion = Some(disocclusion);
            r?;
        }
        // The Hi-Z pyramid matches the render (depth) resolution. Rebuild it
        // and mark it invalid so the next cull dispatch ignores the now-stale
        // pyramid (the projection coordinates were generated at the old
        // resolution); the next frame's build refills it.
        if render_changed && let Some(hiz) = self.cull.hiz.as_mut() {
            hiz.resize_to(&self.hw.device, render_w, render_h)?;
            self.state.planner.invalidate_occlusion();
        }
        if render_changed && let Some(receivers) = self.shadow_receivers.as_mut() {
            receivers.resize(&self.hw.device, [render_w, render_h])?;
        }
        self.sync_glass_reflection_target(render_w, render_h)
    }
}
