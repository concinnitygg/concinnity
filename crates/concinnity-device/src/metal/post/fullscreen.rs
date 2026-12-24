//! Shared builders for fullscreen-triangle post-process passes. Every
//! screen-space effect (SSAO, SSR, SSGI, TAA, bloom, fog, RT reflections, the
//! final composite) draws one `[[vertex_id]]`-generated triangle into a single
//! color attachment with no vertex descriptor and no depth, differing only in
//! shader source, attachment format, and blend. These helpers fold that shared
//! pipeline-descriptor boilerplate into one place so each effect file keeps only
//! what is unique to it.
#![deny(unsafe_op_in_unsafe_fn)]

use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLCommandBuffer as _, MTLCommandEncoder as _, MTLLoadAction, MTLPixelFormat, MTLPrimitiveType,
    MTLRenderCommandEncoder as _, MTLRenderPassDescriptor, MTLRenderPipelineState, MTLStoreAction,
    MTLTexture,
};

use crate::metal::builtin_shaders::{FULLSCREEN_VERT, ShaderProgram, entry_function};
use crate::metal::encode::RenderEncode;
use crate::metal::pso::{Blend, RenderPso};

// A fullscreen-triangle pipeline: a single-source fragment variant paired with
// the shared `fullscreen_vertex`.
pub(in crate::metal) fn build_fullscreen_pipeline(
    device: &ProtocolObject<dyn objc2_metal::MTLDevice>,
    fragment: &ShaderProgram,
    format: MTLPixelFormat,
    blend: Blend,
    hot_reload: bool,
) -> RenderResult<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    let vert_fn = entry_function(device, &FULLSCREEN_VERT, hot_reload)?;
    let frag_fn = entry_function(device, fragment, hot_reload)?;
    RenderPso {
        targets: &[(format, blend)],
        ..RenderPso::new(&vert_fn, Some(&frag_fn), fragment.label)
    }
    .build(device)
}

// Bind `sampler` to fragment sampler slots `first..first + count`, since each
// source takes a texture and sampler at the same index.
pub(in crate::metal) fn set_fragment_sampler_range(
    enc: &ProtocolObject<dyn objc2_metal::MTLRenderCommandEncoder>,
    sampler: &ProtocolObject<dyn objc2_metal::MTLSamplerState>,
    first: usize,
    count: usize,
) {
    for i in first..first + count {
        enc.set_fragment_sampler(sampler, i);
    }
}

pub(crate) use crate::metal::pass_timing::PassTimer;

// The per-pass setup a fullscreen-triangle encode needs: the color target it
// writes, that attachment's load action, where the pass sits in the GPU-timing
// span, the pipeline it runs, and the encoder debug label.
#[derive(Clone, Copy)]
pub(in crate::metal) struct FullscreenPass<'a> {
    pub target: &'a ProtocolObject<dyn MTLTexture>,
    pub load: MTLLoadAction,
    pub timer: PassTimer,
    pub pipeline: &'a ProtocolObject<dyn MTLRenderPipelineState>,
    pub label: &'a str,
}

// Run one fullscreen-triangle pass on `pass.target` with timing, letting `bind`
// set its fragment inputs. A free function so the shared post seam can drive it
// before a context exists.
pub(in crate::metal) fn encode_fullscreen_pass(
    cmd_buf: &ProtocolObject<dyn objc2_metal::MTLCommandBuffer>,
    timing: Option<&crate::metal::pass_timing::PassTimingResources>,
    pass: FullscreenPass<'_>,
    bind: impl FnOnce(&ProtocolObject<dyn objc2_metal::MTLRenderCommandEncoder>),
) -> RenderResult<()> {
    let FullscreenPass {
        target,
        load,
        timer,
        pipeline,
        label,
    } = pass;
    let desc = MTLRenderPassDescriptor::new();
    // SAFETY: plain descriptor property setters; the subscripted slots are ones this descriptor
    // declares.
    unsafe {
        let ca = desc.colorAttachments().objectAtIndexedSubscript(0);
        ca.setTexture(Some(target));
        ca.setLoadAction(load);
        ca.setStoreAction(MTLStoreAction::Store);
    }
    if let Some(t) = timing {
        t.attach_render_timer(&desc, timer);
    }
    let enc = cmd_buf
        .renderCommandEncoderWithDescriptor(&desc)
        .ok_or_else(|| RenderError::Other(format!("failed to get {label} encoder")))?;
    enc.set_pipeline(pipeline);
    bind(&enc);
    // SAFETY: the fullscreen triangle's three vertices are generated from `[[vertex_id]]` in
    // the shader, so the draw reads no vertex buffer.
    unsafe {
        enc.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
    }
    enc.endEncoding();
    Ok(())
}
