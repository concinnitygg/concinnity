//! The prop reflection probe on Metal: the six cube faces of the scene seen
//! from the prop, rendered every frame from the frame's own records like a
//! planar mirror, and their convolution into the probe's cube of the probe
//! array. The faces leave the sky out, which the probe's readers add behind
//! what the faces cover. The record and the plan are the shared `probe::prop`,
//! and the faces, their layout and the order of the steps the shared
//! `probe::prop_capture`; this module owns the capture targets and records each
//! step.
//!
//! Each face culls into a mirror slot of its own with the prop's records left
//! out, and draws under the mirror's single stream. Everything the node writes
//! is read later on the same queue (the draws read the lists, the copy the
//! atlas, the convolution the capture, the main pass the cube), which Metal's
//! hazard tracking orders.

#![deny(unsafe_op_in_unsafe_fn)]

use concinnity_core::math::narrow_f32;
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::probe::bake::CAPTURE_FACES;
use concinnity_engine::render::probe::book::ProbeBook;
use concinnity_engine::render::probe::capture::PrefilterPlan;
use concinnity_engine::render::probe::prop::prop_probe_plan;
use concinnity_engine::render::probe::prop_capture::{PropAtlas, PropFaces, PropProbePass};
use concinnity_engine::render::probe::prop_schedule::{PropProbeHost, PropProbeSchedule};
use concinnity_engine::render::probe::radiance::FaceStorage;
use concinnity_engine::render::render_graph::PassId;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::ns_string;
use objc2_metal::{
    MTLBlitCommandEncoder as _, MTLCommandBuffer as _, MTLComputePassDescriptor, MTLOrigin,
    MTLSize, MTLTexture,
};

use super::context::MtlContext;
use super::cull::MirrorCull;
use super::draw::main::{FaceTargets, GpuFrameBuffers};
use super::pass_timing::PassTimer;
use super::probe::{make_face_color, make_face_depth};
use super::probe_prefilter::{PrefilterGpu, create_capture_cube, encode_ggx_mip, encode_pyramid};

// Encoders the node records: a cull per face, the one render, the copy, then
// the convolution.
const PROP_PROBE_ENCODERS: usize = CAPTURE_FACES + 3;

// The world's prop probe: where it captures this frame, and the capture it
// renders into. `None` capture until the first frame that rides one.
#[derive(Default)]
pub(in crate::metal) struct PropProbe {
    // Where this frame captures, and whether building the capture failed.
    pub(in crate::metal) schedule: PropProbeSchedule,
    capture: Option<PropCapture>,
}

// The atlas the faces render into, the cube they are copied into, and the
// convolution from it into the probe's cube. Rebuilt when the probe's size or
// the cube array changes.
struct PropCapture {
    resolution: u32,
    plan: PrefilterPlan,
    msaa_color: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    depth: Retained<ProtocolObject<dyn MTLTexture>>,
    // The finished tiles: drawn into at one sample, else resolved into.
    atlas: Retained<ProtocolObject<dyn MTLTexture>>,
    capture: Retained<ProtocolObject<dyn MTLTexture>>,
    gpu: PrefilterGpu,
    // The cube array `gpu` writes into.
    cubes: Retained<ProtocolObject<dyn MTLTexture>>,
}

impl PropProbeHost for MtlContext {
    // Whether this backend can capture the world's prop probe: the bindless
    // cull it draws through, the convolution kernels, and a cube for it.
    fn prop_probe_supported(&self) -> bool {
        self.cull.bindless
            && self.probe.prefilter.is_some()
            && self.probe.prop.schedule.available(&self.state.probes)
    }

    fn prop_probe_schedule(&mut self) -> (&mut PropProbeSchedule, &mut ProbeBook) {
        (&mut self.probe.prop.schedule, &mut self.state.probes)
    }

    // Build the capture for faces of `resolution` texels into the current
    // cube array, unless the one held already is.
    fn ensure_prop_capture(&mut self, resolution: u32) -> RenderResult<()> {
        let cubes = self.probe.cubes.texture();
        let current = self.probe.prop.capture.as_ref().is_some_and(|c| {
            c.resolution == resolution && Retained::as_ptr(&c.cubes) == std::ptr::from_ref(cubes)
        });
        if current {
            return Ok(());
        }
        let cube = self
            .state
            .probes
            .prop_cube()
            .ok_or_else(|| RenderError::Other("probe: no cube for the prop probe".into()))?;
        let plan = prop_probe_plan(resolution);
        let samples = self.targets.hdr.sample_count;
        let tiles = PropAtlas::new(plan.face_size());
        let size = [tiles.width(), tiles.height()];
        let msaa_color = (samples > 1)
            .then(|| make_face_color(&self.hw.device, size, samples))
            .transpose()?;
        let depth = make_face_depth(&self.hw.device, size, samples)?;
        let atlas = make_face_color(&self.hw.device, size, 1)?;
        let capture = create_capture_cube(&self.hw.device, &plan)?;
        let gpu = PrefilterGpu::new(capture.clone(), cubes, cube, &plan)?;
        self.probe.prop.capture = Some(PropCapture {
            resolution,
            plan,
            msaa_color,
            depth,
            atlas,
            capture,
            gpu,
            cubes: objc2::Message::retain(cubes),
        });
        Ok(())
    }

    fn drop_prop_capture(&mut self) {
        self.probe.prop.capture = None;
    }
}

impl MtlContext {
    // The mirror slot the prop probe's first face culls into: the one after
    // the planar planes'.
    fn first_prop_slot(&self) -> usize {
        self.planar_reflection
            .as_ref()
            .map_or(0, |s| s.layout.planes().len())
    }

    // The mirror slots the frame needs: one per planar plane, then one per
    // face of the prop probe. The faces keep theirs for as long as the capture
    // exists, so a prop going out of view and back rebuilds nothing.
    pub(in crate::metal) fn mirror_slot_count(&self) -> usize {
        let faces = self
            .probe
            .prop
            .capture
            .as_ref()
            .map_or(0, |_| CAPTURE_FACES);
        self.first_prop_slot() + faces
    }

    // The `PropProbe` node, whose steps the shared `PropProbePass` orders.
    pub(in crate::metal) fn encode_prop_probe(
        &self,
        cmd_buf: &ProtocolObject<dyn objc2_metal::MTLCommandBuffer>,
        params: &super::graph_exec::GraphFrameParams<'_>,
    ) -> RenderResult<()> {
        let (Some(frame), Some(capture)) = (
            self.probe.prop.schedule.frame(),
            self.probe.prop.capture.as_ref(),
        ) else {
            return Ok(());
        };
        let (Some(object_buffer), Some(draw_args_buffer)) =
            (params.object_buffer, params.draw_args_buffer)
        else {
            return Ok(());
        };
        let shading = self.face_shading(
            narrow_f32(params.frame.elapsed),
            FaceStorage::PROBE,
            &self.state.view.daylight,
        );
        MtlPropPass {
            ctx: self,
            cmd_buf,
            params,
            capture,
            object_buffer,
            draw_args_buffer,
        }
        .encode(&frame.faces(&shading))
    }

    // The whole convolution of the capture into the probe's cube in one
    // compute encoder, whose serial dispatches order the source pyramid ahead
    // of every GGX mip that reads it.
    fn encode_prop_convolution(
        &self,
        cmd_buf: &ProtocolObject<dyn objc2_metal::MTLCommandBuffer>,
        capture: &PropCapture,
        timer: PassTimer,
    ) -> RenderResult<()> {
        let pipelines = self
            .probe
            .prefilter
            .as_ref()
            .ok_or_else(|| RenderError::Other("probe: prefilter pipelines missing".into()))?;
        let desc = MTLComputePassDescriptor::new();
        if let Some(t) = &self.diagnostics.pass_timing {
            t.attach_compute_timer(&desc, timer);
        }
        let enc = super::scoped_encoder::ScopedEncoder::new(
            cmd_buf
                .computeCommandEncoderWithDescriptor(&desc)
                .ok_or_else(|| {
                    RenderError::Other("probe: failed to get prop probe compute encoder".into())
                })?,
            ns_string!("prop probe convolution"),
        );
        encode_pyramid(&enc, pipelines, &capture.gpu, &capture.plan);
        for mip in 1..capture.plan.mips() {
            encode_ggx_mip(
                &enc,
                pipelines,
                &self.scene.cube_sampler,
                &capture.gpu,
                &capture.plan,
                mip,
            );
        }
        Ok(())
    }
}

// One frame's recording of the node: the command buffer it goes on, the
// frame's records and the capture it fills.
struct MtlPropPass<'a> {
    ctx: &'a MtlContext,
    cmd_buf: &'a ProtocolObject<dyn objc2_metal::MTLCommandBuffer>,
    params: &'a super::graph_exec::GraphFrameParams<'a>,
    capture: &'a PropCapture,
    object_buffer: &'a ProtocolObject<dyn objc2_metal::MTLBuffer>,
    draw_args_buffer: &'a ProtocolObject<dyn objc2_metal::MTLBuffer>,
}

impl PropProbePass for MtlPropPass<'_> {
    fn cull_faces(&self, faces: &PropFaces) -> RenderResult<()> {
        let first = self.ctx.first_prop_slot();
        for (i, face) in faces.faces.iter().enumerate() {
            self.ctx.encode_mirror_cull(
                self.cmd_buf,
                MirrorCull {
                    object_buffer: self.object_buffer,
                    draw_args_buffer: self.draw_args_buffer,
                    frustum: &face.frustum,
                    eye: faces.eye,
                    slot: first + i,
                    timer: PassTimer::span(PassId::PropProbe, i, PROP_PROBE_ENCODERS),
                    exclude: faces.exclude,
                    capture_tiles: self.ctx.state.placement.capture_tiles,
                },
            )?;
        }
        Ok(())
    }

    fn draw_faces(&self, faces: &PropFaces) -> RenderResult<()> {
        let ctx = self.ctx;
        let encoder = ctx.begin_face_pass(
            self.cmd_buf,
            FaceTargets {
                color_msaa: self.capture.msaa_color.as_deref(),
                depth: &self.capture.depth,
                resolve: &self.capture.atlas,
                resolve_slice: 0,
            },
            PropAtlas::CLEAR,
            PassTimer::None,
        )?;
        let first = ctx.first_prop_slot();
        for (i, face) in faces.faces.iter().enumerate() {
            let Some(slot) = ctx.cull.mirror_slots.get(first + i) else {
                debug_assert!(false, "prop probe face {i} has no cull slot");
                continue;
            };
            let gpu = GpuFrameBuffers {
                object_buffer: self.params.object_buffer,
                material_params: self.params.material_params,
                bindless_tex_args: self.params.bindless_tex_args,
                deformed_skinned: self.params.deformed_skinned,
                counts: ctx.draw_record_counts(),
                regions: ctx.cull.mirror_regions(Some(slot)),
            };
            ctx.encode_prop_face(&encoder, face, gpu, &slot.icb);
        }
        Ok(())
    }

    fn copy_faces(&self, faces: &PropFaces) -> RenderResult<()> {
        let blit = super::scoped_encoder::ScopedEncoder::new(
            self.cmd_buf.blitCommandEncoder().ok_or_else(|| {
                RenderError::Other("probe: failed to get prop probe blit encoder".into())
            })?,
            ns_string!("prop probe copy"),
        );
        for (layer, face) in faces.faces.iter().enumerate() {
            let tile = face.tile;
            // SAFETY: the atlas and the capture share a format, the tile lies
            // inside the atlas, and it is the size of the capture's top mip,
            // which has a slice per face.
            unsafe {
                blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                    &self.capture.atlas,
                    0,
                    0,
                    MTLOrigin { x: tile.x as usize, y: tile.y as usize, z: 0 },
                    MTLSize {
                        width: tile.width as usize,
                        height: tile.height as usize,
                        depth: 1,
                    },
                    &self.capture.capture,
                    layer,
                    0,
                    MTLOrigin { x: 0, y: 0, z: 0 },
                );
            }
        }
        Ok(())
    }

    fn convolve(&self) -> RenderResult<()> {
        self.ctx.encode_prop_convolution(
            self.cmd_buf,
            self.capture,
            PassTimer::span(
                PassId::PropProbe,
                PROP_PROBE_ENCODERS - 1,
                PROP_PROBE_ENCODERS,
            ),
        )
    }
}
