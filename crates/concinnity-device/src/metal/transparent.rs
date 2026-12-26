//! The engine's `PassId::Transparent` slot: one shared pass that draws every
//! translucent surface in the world (water, glass, and future ice / holograms /
//! force fields). It runs after `SsrResolve` (so translucents see the resolved
//! opaque scene + SSR reflections) and before `TaaResolve` / `Upscale` (so they
//! pick up temporal accumulation). Output blends over `scene_pre_taa` with
//! `SRC_ALPHA` / `ONE_MINUS_SRC_ALPHA`.
//!
//! The pass owns no pipeline of its own. Each translucent subsystem contributes
//! a list of [`TransparentDraw`]s (a bound pipeline + buffers + per-draw
//! uniforms + texture bindings + a camera distance); `encode_transparent`
//! aggregates them, sorts back-to-front, and issues them into a single render
//! encoder. This is a fixed sorted draw list, not order-independent
//! transparency.
//!
//! Refraction read-back: at the head of the pass a blit snapshots the current
//! `scene_pre_taa` into `targets.hdr.transparent_scene_copy`, which the draws
//! sample. This makes refraction work whether or not SSR produced a distinct
//! `scene_pre_taa` (with SSR off it aliases `hdr_resolve`, so sampling the
//! destination directly would be reading the attachment being written).

#![deny(unsafe_op_in_unsafe_fn)]

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::gfx::render_types;
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::post::glass_reflection::{GLASS_LAYERS, GlassLayerInputs};
use concinnity_engine::render::post::trace_block::{glass_params, prepass_origin};
use concinnity_engine::render::shader::programs::abi::transparent::metal as slots;
use concinnity_engine::render::temporal::reactive_mask::ReactiveWrite;
use concinnity_engine::render::transparent;
use concinnity_engine::render::uniforms::{
    GlassMeshParams, GlassParams, TransparentView, WaterParams,
};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSString, ns_string};
use objc2_metal::{
    MTLBlitCommandEncoder as _, MTLBuffer, MTLClearColor, MTLCommandBuffer as _,
    MTLCommandEncoder as _, MTLIndexType, MTLLoadAction, MTLPrimitiveType, MTLRenderCommandEncoder,
    MTLRenderPassDescriptor, MTLRenderPipelineState, MTLStoreAction, MTLTexture, MTLViewport,
};

use super::context::MtlContext;
use super::encode::RenderEncode;
use super::glass::GlassPipelines;
use super::scoped_encoder::ScopedEncoder;
use super::water::SeaPipelines;
use crate::metal::depth::CLEAR_DEPTH;

// One translucent draw: its vertex buffer at buffer(1) and `params` at
// buffer(6). The view and scene snapshot bind once per pass.
pub(in crate::metal) struct TransparentDraw {
    pub(in crate::metal) pipeline: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    // The reduced reflection pre-pass pipeline for traced glass, drawn into
    // `GlassState::reflection_targets` ahead of the pass. `None` for every other
    // draw, and for traced glass tracing in place.
    pub(in crate::metal) reflection_pipeline:
        Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
    pub(in crate::metal) vertex_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(in crate::metal) index_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(in crate::metal) index_count: u32,
    // Index element width. `UInt16` for the per-asset glass/water buffers; `UInt32`
    // for a transparent mesh drawing from the shared scene index buffer.
    pub(in crate::metal) index_type: MTLIndexType,
    // Byte offset of the first index into `index_buffer`. 0 for the per-asset
    // glass/water buffers; `DrawObject.index_offset * index_stride` for a mesh
    // sharing the scene index buffer.
    pub(in crate::metal) index_offset_bytes: usize,
    // Value added to every fetched index (`baseVertex`). 0 for world-space
    // glass/water and static meshes; non-zero for mesh-relative chunk indices.
    pub(in crate::metal) base_vertex: i32,
    pub(in crate::metal) params: DrawParams,
    // The planar reflection resolve the draw samples, bound over the pass's
    // default at the planar slot.
    pub(in crate::metal) planar: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    // World-space distance from camera to the draw's center, used for the
    // back-to-front sort. Larger = farther = drawn first.
    pub(in crate::metal) sort_distance: f32,
    // A second slice of the same buffers drawn right after under its own
    // pipeline, in the scene pass only: a planet sea's inner rings, which
    // shade without the planet's own sky.
    pub(in crate::metal) then: Option<DrawSlice>,
}

// A slice of a draw's indices and the pipeline it draws under.
pub(in crate::metal) struct DrawSlice {
    pub(in crate::metal) pipeline: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    pub(in crate::metal) index_count: u32,
    pub(in crate::metal) index_offset_bytes: usize,
}

// The per-draw block a transparent shader reads at buffer(6).
#[expect(
    clippy::large_enum_variant,
    reason = "draws live in a list reused across frames, so the size costs no allocation"
)]
pub(in crate::metal) enum DrawParams {
    Water(WaterParams),
    Glass(GlassParams),
    GlassMesh(GlassMeshParams),
}

impl DrawParams {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Water(p) => bytemuck::bytes_of(p),
            Self::Glass(p) => bytemuck::bytes_of(p),
            Self::GlassMesh(p) => bytemuck::bytes_of(p),
        }
    }
}

// The frame's draws and their back-to-front order, kept across frames so the
// pass reuses their storage.
#[derive(Default)]
pub(in crate::metal) struct TransparentScratch {
    pub(in crate::metal) draws: Vec<TransparentDraw>,
    order: Vec<usize>,
}

// What the transparent pass takes for the frame: the view and RT inputs its
// encoders bind, and how it treats the reactive mask.
#[derive(Clone, Copy)]
pub(in crate::metal) struct TransparentFrame<'a> {
    pub(in crate::metal) view: &'a TransparentView,
    pub(in crate::metal) rt_params: Option<&'a render_types::RtParams>,
    // What the reduced glass reflection reprojects its history by.
    pub(in crate::metal) denoise: Option<&'a render_types::ReflectionDenoiseParams>,
    pub(in crate::metal) bindless_tex_args: Option<&'a Retained<ProtocolObject<dyn MTLBuffer>>>,
    pub(in crate::metal) reactive: ReactiveWrite,
}

// What the reduced glass reflection pre-pass runs with, on a frame it runs.
struct GlassReflectionFrame<'a> {
    targets: &'a super::glass::GlassReflectionTargets,
    accumulate: &'a super::post::post_device::PostPipeline,
    denoise: &'a render_types::ReflectionDenoiseParams,
    viewport: MTLViewport,
}

// The per-frame inputs every transparent encoder binds before its draws.
struct TransparentInputs<'a> {
    view: &'a TransparentView,
    rt_params: Option<&'a render_types::RtParams>,
    bindless_tex_args: Option<&'a Retained<ProtocolObject<dyn MTLBuffer>>>,
}

// Issue one transparent draw with `pipeline`: its vertex buffer at buffer(1), its
// params blob on both stages, its own textures and samplers.
fn encode_transparent_draw(
    enc: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    d: &TransparentDraw,
    pipeline: &ProtocolObject<dyn MTLRenderPipelineState>,
) {
    enc.set_pipeline(pipeline);
    enc.set_vertex_buffer(&d.vertex_buffer, 0, 1);
    let params = d.params.bytes();
    let params_ptr = std::ptr::NonNull::from(params).cast::<std::ffi::c_void>();
    // SAFETY: `params_ptr`/`params.len()` describe the draw's own parameter block, which
    // Metal copies during the call.
    unsafe { enc.setVertexBytes_length_atIndex(params_ptr, params.len(), slots::PARAMS.index) };
    // SAFETY: the same live block, copied again for the fragment stage.
    unsafe { enc.setFragmentBytes_length_atIndex(params_ptr, params.len(), slots::PARAMS.index) };
    if let Some(planar) = &d.planar {
        enc.set_fragment_texture(planar.as_ref(), slots::PLANAR_REFLECTION.index);
    }
    draw_slice(enc, d, d.index_count, d.index_offset_bytes);
}

// Draw `index_count` of `d`'s indices from `index_offset_bytes` under the
// bound pipeline and `d`'s bindings.
fn draw_slice(
    enc: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    d: &TransparentDraw,
    index_count: u32,
    index_offset_bytes: usize,
) {
    // SAFETY: the index range is the record's own slice of `d.index_buffer`, which the record
    // keeps alive past the draw.
    unsafe {
        enc.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount_baseVertex_baseInstance(
            MTLPrimitiveType::Triangle,
            index_count as usize,
            d.index_type,
            &d.index_buffer,
            index_offset_bytes,
            1,
            d.base_vertex as isize,
            0,
        );
    }
}

impl MtlContext {
    // Whether the transparent pass traces this frame: RT live and every live
    // producer's RT pipeline built. A producer whose RT build failed falls back
    // to probes or planar, so the mirror re-render must stay alive for it.
    pub(in crate::metal) fn rt_transparent_active(&self) -> bool {
        self.reflection_path().rt_trace() && self.transparent_rt_pipelines_ready()
    }

    // Whether water traces its own reflection this frame: the BVH is live and
    // the resolved settings afford the in-place water trace.
    pub(in crate::metal) fn water_rt_live(&self) -> bool {
        self.rt.accel.is_some() && self.rt.settings.is_some_and(|s| s.water_trace)
    }

    // Whether every live transparent producer built its ray-traced pipeline,
    // a planet sea's included.
    pub(in crate::metal) fn transparent_rt_pipelines_ready(&self) -> bool {
        let water_ready = self.water.pipeline().is_none() || self.water.pipeline_rt().is_some();
        let sea_ready = self.water.sea().is_none_or(SeaPipelines::traces);
        let glass_ready = self
            .glass
            .pipelines
            .as_ref()
            .is_none_or(GlassPipelines::traces);
        water_ready && sea_ready && glass_ready
    }

    // Bind what every transparent draw reads: the shared view, the scene
    // snapshot, the reflection sources, and the ray-tracing inputs. Only the
    // planar slot is overridden, by a draw that samples its own mirror.
    fn bind_transparent_inputs(
        &self,
        enc: &ProtocolObject<dyn MTLRenderCommandEncoder>,
        inputs: &TransparentInputs<'_>,
    ) {
        // Shared per-frame view for both stages. The pass has no
        // depth attachment (translucents are not hardware depth-tested;
        // depth-aware effects sample `depth_resolve` instead), so no
        // depth-stencil state is bound.
        enc.set_vertex_value(inputs.view, slots::VIEW.index);
        enc.set_fragment_value(inputs.view, slots::VIEW.index);
        // The refraction snapshot and the resolved main depth every draw reads.
        let hdr = &self.targets.hdr;
        enc.set_fragment_texture(
            hdr.transparent_scene_copy.as_ref(),
            slots::SCENE_COLOR.index,
        );
        enc.set_fragment_texture(hdr.depth_resolve.as_ref(), slots::SCENE_DEPTH.index);
        enc.set_fragment_sampler(&self.composite.sampler, slots::SCENE_COLOR_SAMPLER.index);

        // The reflection sources shared by glass and water, bound once: the sky
        // prefilter cube, the probe set with its cluster grid, and the cube
        // sampler.
        enc.set_fragment_texture(
            self.scene.env_map.prefilter.as_ref(),
            slots::PREFILTER_CUBE.index,
        );
        // The water body's light, frame-constant like the sources above. Always
        // bound: a world with no shadow stage has the 1x1 fallback map and no
        // live cascade, and one with no sky the fallback irradiance cube.
        enc.set_fragment_value(&self.state.planner.shadow.uniforms, slots::SHADOW.index);
        enc.set_fragment_texture(self.shadow.map.as_ref(), slots::SHADOW_MAP.index);
        enc.set_fragment_texture(self.shadow.far_texture(), slots::FAR_SHADOW_MAP.index);
        enc.set_fragment_texture(
            self.scene.env_map.irradiance.as_ref(),
            slots::IRRADIANCE_CUBE.index,
        );
        enc.set_fragment_sampler(self.shadow.sampler.as_ref(), slots::SHADOW_SAMPLER.index);
        enc.set_fragment_texture(self.cloud_shadow_texture(), slots::CLOUD_SHADOW.index);
        self.bind_transparent_air(enc);
        // The simulated oceans' cascades, which the water's vertex stage
        // displaces by and its fragment stage shades from; frame-constant too.
        if let Some(ocean) = &self.water.ocean {
            let a = &ocean.arrays;
            for (texture, index) in [
                (&a.displacement, slots::OCEAN_DISPLACEMENT.index),
                (&a.slopes, slots::OCEAN_SLOPES.index),
            ] {
                enc.set_vertex_texture(texture, index);
                enc.set_fragment_texture(texture, index);
            }
            enc.set_vertex_sampler(&a.sampler, slots::OCEAN_SAMPLER.index);
            enc.set_fragment_sampler(&a.sampler, slots::OCEAN_SAMPLER.index);
            // A sea's wake rides the same sampler; a rectangle never reads it.
            enc.set_vertex_texture(&a.wake, slots::WAKE_FIELD.index);
            enc.set_fragment_texture(&a.wake, slots::WAKE_FIELD.index);
        }
        // The main camera's cluster grid, which bins the probes a surface
        // blends.
        self.probe_bindings().bind(
            enc,
            super::probe_set::ProbeSlots {
                set: slots::PROBE_SET.index,
                records: slots::PROBE_RECORDS.index,
                cubes: Some(slots::PROBE_CUBES.index),
                cluster: Some((slots::CLUSTER.index, slots::CLUSTER_LIST.index)),
            },
        );
        // The cube sampler covers the prefilter cube's own sampler and the probe
        // array's; the planar resolve takes the post sampler, and the bindless
        // pool the RT variants read takes the repeat-address sampler.
        super::post::fullscreen::set_fragment_sampler_range(
            enc,
            self.scene.cube_sampler.as_ref(),
            slots::PREFILTER_CUBE_SAMPLER.index,
            slots::PROBE_CUBE_SAMPLER.index + 1 - slots::PREFILTER_CUBE_SAMPLER.index,
        );
        super::post::fullscreen::set_fragment_sampler_range(
            enc,
            &self.composite.sampler,
            slots::PLANAR_REFLECTION_SAMPLER.index,
            1,
        );
        super::post::fullscreen::set_fragment_sampler_range(
            enc,
            self.scene.sampler.as_ref(),
            slots::POOL_SAMPLER.index,
            1,
        );
        // The first planar resolve as the default, so the slot is always bound;
        // a planar draw binds its own over it.
        if let Some(planar) = self.planar_reflection.as_ref()
            && let Some(first) = planar.targets.first()
        {
            enc.set_fragment_texture(first.resolve.as_ref(), slots::PLANAR_REFLECTION.index);
        }

        // RT inputs shared by the traced glass and water pipelines: params @0,
        // scene geometry @1..3, the TLAS @4, skinned buffers @8..9, and the
        // bindless pool @10. The BLAS reached through the TLAS must be declared
        // resident.
        if let (Some(accel), Some(rt_params)) = (
            self.rt.accel.as_ref().filter(|_| {
                self.glass.pipeline_rt().is_some()
                    || self.water.pipeline_rt().is_some()
                    || self.glass.mesh_pipeline_rt().is_some()
            }),
            inputs.rt_params,
        ) {
            enc.set_fragment_value(rt_params, slots::RT_PARAMS.index);
            enc.set_fragment_buffer(self.scene.vertex_buffer.as_ref(), 0, slots::VERTICES.index);
            enc.set_fragment_buffer(self.scene.index_buffer.as_ref(), 0, slots::INDICES.index);
            enc.set_fragment_buffer(accel.geom_table.as_ref(), 0, slots::GEOMETRY.index);
            enc.set_fragment_acceleration_structure(accel.tlas.as_ref(), slots::SCENE_TLAS.index);
            let skinned = slots::SKINNED_VERTICES.index;
            enc.set_fragment_buffer(accel.deformed_verts.as_ref(), 0, skinned);
            let skinned = slots::SKINNED_INDICES.index;
            enc.set_fragment_buffer(accel.skinned_indices.as_ref(), 0, skinned);
            if self.rt.blas_residency.is_none() {
                super::raytrace::use_blas_resident_fragment(enc, accel.traced_blas());
            }
            // Textured variants (bindless world): the albedo / normal /
            // emissive pool + its textures declared resident.
            if let Some(tex_args) = inputs.bindless_tex_args.filter(|_| {
                self.glass.pipeline_rt_textured().is_some()
                    || self.water.pipeline_rt_textured().is_some()
                    || self.glass.mesh_pipeline_rt_textured().is_some()
            }) {
                enc.set_fragment_buffer(
                    tex_args.as_ref(),
                    super::bindless_args::BINDLESS_POOL_OFFSET,
                    slots::TEXTURES.index,
                );
                self.use_bindless_textures(enc);
            }
        }
    }

    // Encode the transparent pass: snapshot the scene for refraction, then
    // draw every contributed translucent surface back-to-front into
    // `scene_pre_taa`. Returns the number of draws issued (0 short-circuits
    // before allocating the encoder).
    pub(in crate::metal) fn encode_transparent(
        &self,
        cmd_buf: &ProtocolObject<dyn objc2_metal::MTLCommandBuffer>,
        scene_pre_taa: &Retained<ProtocolObject<dyn MTLTexture>>,
        scratch: &mut TransparentScratch,
        frame: TransparentFrame<'_>,
    ) -> RenderResult<u32> {
        let TransparentFrame {
            view,
            rt_params,
            denoise,
            bindless_tex_args,
            reactive,
        } = frame;
        if scratch.draws.is_empty() {
            self.clear_reactive_mask(cmd_buf, reactive)?;
            return Ok(0);
        }
        // Every draw that traces reads the plan's block.
        if rt_params.is_none() && self.reflection_path().rt_trace() {
            return Err(RenderError::Other(
                "transparent rt_live without an RT reflection block".to_string(),
            ));
        }

        // Snapshot the pre-transparent scene so refraction taps read a stable
        // copy instead of the attachment being written.
        let blit = cmd_buf.blitCommandEncoder().ok_or_else(|| {
            RenderError::Other("failed to get transparent scene-copy blit encoder".to_string())
        })?;
        blit.pushDebugGroup(&NSString::from_str("transparent_scene_copy"));
        // SAFETY: both textures are HDR scene targets created with the same format and dimensions,
        // which is what a whole-texture blit copy requires.
        unsafe {
            blit.copyFromTexture_toTexture(
                scene_pre_taa.as_ref(),
                self.targets.hdr.transparent_scene_copy.as_ref(),
            );
        }
        blit.popDebugGroup();
        blit.endEncoding();

        let TransparentScratch { draws, order } = scratch;
        transparent::back_to_front(order, draws.len(), |i| draws[i].sort_distance);
        let (draws, order) = (&*draws, &*order);

        // Traced glass reads its reflection back from the reduced layers only
        // when the pre-pass below filled them this frame; otherwise it traces
        // in place, whatever the configured divisor.
        let reflection = self
            .glass
            .reflection_targets
            .as_ref()
            .filter(|_| draws.iter().any(|d| d.reflection_pipeline.is_some()));
        let reflection = match (reflection, &self.glass.accumulate, rt_params, denoise) {
            (Some(targets), Some(accumulate), Some(p), Some(denoise)) => {
                Some(GlassReflectionFrame {
                    targets,
                    accumulate,
                    denoise,
                    viewport: targets.viewport(prepass_origin(p)),
                })
            }
            _ => None,
        };
        let rt_params = rt_params.map(|p| glass_params(p, reflection.is_some()));
        let inputs = TransparentInputs {
            view,
            rt_params: rt_params.as_ref(),
            bindless_tex_args,
        };
        let timing = self.diagnostics.pass_timing.as_ref();

        if let Some(reflection) = &reflection {
            self.encode_glass_reflection_layers(cmd_buf, reflection, &inputs, draws, order)?;
        }

        let pass_desc = MTLRenderPassDescriptor::new();
        // SAFETY: plain descriptor property setters; the subscripted slots are ones this descriptor
        // declares.
        unsafe {
            let ca = pass_desc.colorAttachments().objectAtIndexedSubscript(0);
            ca.setTexture(Some(scene_pre_taa.as_ref()));
            ca.setLoadAction(MTLLoadAction::Load);
            ca.setStoreAction(MTLStoreAction::Store);
        }
        self.attach_reactive_mask(&pass_desc, reactive);
        if let Some(t) = timing {
            if reflection.is_some() {
                t.attach_render_last(&pass_desc, super::pass_timing::PassId::Transparent);
            } else {
                t.attach_render(&pass_desc, super::pass_timing::PassId::Transparent);
            }
        }

        // The blit above is ended explicitly (it must close before this render
        // encoder opens); the guard closes this one wherever the function returns.
        let enc = ScopedEncoder::new(
            cmd_buf
                .renderCommandEncoderWithDescriptor(&pass_desc)
                .ok_or_else(|| {
                    RenderError::Other("failed to get transparent render encoder".to_string())
                })?,
            ns_string!("transparent"),
        );
        self.bind_transparent_inputs(&enc, &inputs);
        // The accumulated reflection layers the traced glass reads back, or the
        // scene snapshot as a stand-in so the slots are always bound: with no
        // pre-pass the shaders see `trace_divisor` 1 and never read them.
        let stand_in = &self.targets.hdr.transparent_scene_copy;
        let (front, back) = match &reflection {
            Some(r) => {
                let [front, back] = r.targets.history.current()?;
                (front.texture(), back.texture())
            }
            None => (stand_in, stand_in),
        };
        enc.set_fragment_texture(front.as_ref(), slots::GLASS_REFLECTION.index);
        enc.set_fragment_texture(back.as_ref(), slots::GLASS_REFLECTION_BACK.index);

        let content = &self.diagnostics.content;
        for &i in order {
            let water = matches!(draws[i].params, DrawParams::Water(_));
            encode_transparent_draw(&enc, &draws[i], &draws[i].pipeline);
            content.transparent_draw(water, draws[i].index_count);
            if let Some(then) = &draws[i].then {
                enc.set_pipeline(&then.pipeline);
                draw_slice(&enc, &draws[i], then.index_count, then.index_offset_bytes);
                content.transparent_draw(water, then.index_count);
            }
        }

        Ok(u32::saturating_from(order.len()))
    }

    // Draw the traced glass into the two reduced reflection layers, accumulating
    // each over frames before the next peels behind it. Water traces in place and
    // is skipped.
    fn encode_glass_reflection_layers(
        &self,
        cmd_buf: &ProtocolObject<dyn objc2_metal::MTLCommandBuffer>,
        reflection: &GlassReflectionFrame<'_>,
        inputs: &TransparentInputs<'_>,
        draws: &[TransparentDraw],
        order: &[usize],
    ) -> RenderResult<()> {
        let targets = reflection.targets;
        let [first, _] = targets.history.current()?;
        // Layer 0 peels behind the empty layer, so it keeps the nearest glass;
        // layer 1 peels behind layer 0.
        let fronts: [&ProtocolObject<dyn MTLTexture>; GLASS_LAYERS] =
            [targets.empty.as_ref(), first.texture().as_ref()];
        let post = self.post_device();
        for (layer, front) in fronts.into_iter().enumerate() {
            let desc = MTLRenderPassDescriptor::new();
            for (i, texture) in [&targets.layer, &targets.hits].into_iter().enumerate() {
                // SAFETY: the pre-pass pipeline declares both color slots.
                let ca = unsafe { desc.colorAttachments().objectAtIndexedSubscript(i) };
                ca.setTexture(Some(texture.as_ref()));
                ca.setLoadAction(MTLLoadAction::Clear);
                ca.setClearColor(MTLClearColor {
                    red: 0.0,
                    green: 0.0,
                    blue: 0.0,
                    alpha: 0.0,
                });
                ca.setStoreAction(MTLStoreAction::Store);
            }
            let da = desc.depthAttachment();
            da.setTexture(Some(targets.depth.as_ref()));
            da.setLoadAction(MTLLoadAction::Clear);
            da.setClearDepth(CLEAR_DEPTH);
            da.setStoreAction(MTLStoreAction::DontCare);
            if layer == 0
                && let Some(t) = &self.diagnostics.pass_timing
            {
                t.attach_render_first(&desc, super::pass_timing::PassId::Transparent);
            }
            let enc = ScopedEncoder::new(
                cmd_buf
                    .renderCommandEncoderWithDescriptor(&desc)
                    .ok_or_else(|| {
                        RenderError::Other("failed to get glass reflection encoder".to_string())
                    })?,
                ns_string!("glass reflection"),
            );
            self.bind_transparent_inputs(&enc, inputs);
            enc.setDepthStencilState(Some(&targets.depth_state));
            enc.setViewport(reflection.viewport);
            enc.set_fragment_texture(front, slots::GLASS_REFLECTION.index);
            for &i in order {
                if let Some(pipeline) = &draws[i].reflection_pipeline {
                    encode_transparent_draw(&enc, &draws[i], pipeline);
                }
            }
            drop(enc);
            targets.history.encode(
                &post,
                cmd_buf,
                reflection.accumulate,
                layer,
                &GlassLayerInputs {
                    reflection: targets.layer.as_ref(),
                    hits: targets.hits.as_ref(),
                    params: reflection.denoise,
                },
            )?;
        }
        Ok(())
    }
}
