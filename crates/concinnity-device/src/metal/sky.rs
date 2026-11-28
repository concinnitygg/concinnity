//! The environment drawn as the background (see `concinnity_engine::render::environment::sky`):
//! a fullscreen draw at the tail of each opaque scene pass (the main camera, a
//! reflection-probe face, a planar mirror), and one at the tail of the G-buffer
//! pre-pass for the sky's motion. Both ride the encoder the pass already has
//! open, so the sky costs no extra load or store of its targets.
#![deny(unsafe_op_in_unsafe_fn)]

use concinnity_engine::gfx::view_modes::ViewMode;
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::environment::sky;
use concinnity_engine::render::shader::programs::abi::atmosphere::metal::sky as atmo_sky;
use concinnity_engine::render::shader::programs::abi::gbuffer_sky::metal as gbuffer_sky;
use concinnity_engine::render::shader::programs::abi::sky::metal as slots;
use concinnity_engine::render::uniforms::{GBufferView, ViewUniforms};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLCommandEncoder as _, MTLDevice, MTLPixelFormat, MTLPrimitiveType, MTLRenderCommandEncoder,
    MTLRenderPipelineDescriptor, MTLRenderPipelineState,
};

use super::builtin_shaders::{
    self, GBUFFER_SKY_FRAG, GBUFFER_SKY_VERT, SKY_FRAG, SKY_VERT, ShaderProgram,
};
use super::context::MtlContext;
use super::encode::RenderEncode;
use super::pipeline_env::MtlPipelineEnv;

pub(super) struct SkyState {
    pub(super) pipelines: SkyPipelines,
    // The world draws its environment map as the background.
    pub(super) background: bool,
}

pub(super) struct SkyPipelines {
    // Draws the environment behind the opaque scene, at the main pass's sample
    // count, which the probe faces and mirrors share.
    background: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    // Writes the sky's motion behind the pre-pass geometry, into the pre-pass's
    // three targets.
    velocity: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
}

// The sky's pipelines from the sources `hot_reload` selects. Init and a shader
// reload both build through it.
pub(super) fn build_sky_pipelines(
    env: &MtlPipelineEnv,
    hot_reload: bool,
) -> RenderResult<SkyPipelines> {
    Ok(SkyPipelines {
        background: build_sky_pipeline(&env.device, &SKY_FRAG, env.sample_count, hot_reload)?,
        velocity: build_sky_velocity_pipeline(&env.device, hot_reload)?,
    })
}

impl SkyState {
    pub(super) fn build(
        env: &MtlPipelineEnv,
        background: bool,
        hot_reload: bool,
    ) -> RenderResult<Self> {
        Ok(Self {
            pipelines: build_sky_pipelines(env, hot_reload)?,
            background,
        })
    }
}

// The sky over the HDR color and the main depth, shaded by `fragment` (the
// environment map's or the atmosphere's): no blending, and no vertex stream,
// since the vertex stage generates its triangle.
pub(super) fn build_sky_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    fragment: &ShaderProgram,
    sample_count: u32,
    hot_reload: bool,
) -> RenderResult<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    let vert = builtin_shaders::entry_function(device, &SKY_VERT, hot_reload)?;
    let frag = builtin_shaders::entry_function(device, fragment, hot_reload)?;
    let desc = MTLRenderPipelineDescriptor::new();
    desc.setVertexFunction(Some(&vert));
    desc.setFragmentFunction(Some(&frag));
    desc.setRasterSampleCount(sample_count as usize);
    // SAFETY: plain descriptor property setters; the subscripted slot is one this descriptor
    // declares.
    unsafe {
        desc.colorAttachments()
            .objectAtIndexedSubscript(0)
            .setPixelFormat(MTLPixelFormat::RGBA16Float);
    }
    desc.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);
    device
        .newRenderPipelineStateWithDescriptor_error(&desc)
        .map_err(|e| RenderError::ShaderCompile(format!("sky pipeline state: {e:?}")))
}

// The sky's motion into the pre-pass's normal + depth, roughness and velocity
// targets.
fn build_sky_velocity_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    hot_reload: bool,
) -> RenderResult<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    let vert = builtin_shaders::entry_function(device, &GBUFFER_SKY_VERT, hot_reload)?;
    let frag = builtin_shaders::entry_function(device, &GBUFFER_SKY_FRAG, hot_reload)?;
    let desc = MTLRenderPipelineDescriptor::new();
    desc.setVertexFunction(Some(&vert));
    desc.setFragmentFunction(Some(&frag));
    desc.setRasterSampleCount(1);
    // SAFETY: plain descriptor property setters; the subscripted slots are ones this descriptor
    // declares.
    unsafe {
        let targets = desc.colorAttachments();
        for (i, format) in super::post::gbuffer::GBUFFER_FORMATS.iter().enumerate() {
            targets.objectAtIndexedSubscript(i).setPixelFormat(*format);
        }
    }
    desc.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float);
    device
        .newRenderPipelineStateWithDescriptor_error(&desc)
        .map_err(|e| RenderError::ShaderCompile(format!("sky velocity pipeline state: {e:?}")))
}

impl MtlContext {
    // Whether a view rendered in `mode` draws the sky: the atmosphere's once it
    // has a frame's inputs, else the environment map's.
    pub(super) fn draws_sky(&self, mode: ViewMode) -> bool {
        if self.atmosphere.as_ref().is_some_and(|a| a.params.is_some()) {
            return sky::draws_sky(true, true, mode);
        }
        sky::draws_sky(
            self.scene.env_map.prefilter_mip_count > 0,
            self.sky.background,
            mode,
        )
    }

    // Draw the environment behind everything `enc` drew so far, from the
    // viewpoint `view` describes. The encoder's targets must be the HDR color
    // and the depth its geometry tested against.
    pub(super) fn encode_sky(
        &self,
        enc: &ProtocolObject<dyn MTLRenderCommandEncoder>,
        view: &ViewUniforms,
    ) {
        enc.pushDebugGroup(objc2_foundation::ns_string!("sky"));
        enc.set_depth_stencil(&self.targets.depth_state_read_only);
        enc.set_vertex_value(view, slots::VIEW.index);
        enc.set_fragment_value(view, slots::VIEW.index);
        if let Some((atmo, params)) = self
            .atmosphere
            .as_ref()
            .and_then(|a| Some((a, a.params.as_ref()?)))
        {
            enc.set_pipeline(&atmo.pipelines.sky);
            enc.set_fragment_value(params, atmo_sky::ATMOSPHERE.index);
            enc.set_fragment_texture(&atmo.sky_view, atmo_sky::SKY_VIEW.index);
            enc.set_fragment_sampler(&self.composite.sampler, atmo_sky::LUT_SAMPLER.index);
        } else {
            enc.set_pipeline(&self.sky.pipelines.background);
            enc.set_fragment_texture(&self.scene.env_map.prefilter, slots::PREFILTER_CUBE.index);
            enc.set_fragment_sampler(&self.scene.cube_sampler, slots::CUBE_SAMPLER.index);
        }
        // SAFETY: the vertex stage generates all three vertices, so the draw reads no bound vertex
        // buffer.
        unsafe {
            enc.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
        }
        enc.popDebugGroup();
    }

    // Write the sky's motion behind everything the pre-pass drew, from the
    // pre-pass's own view block.
    pub(super) fn encode_sky_velocity(
        &self,
        enc: &ProtocolObject<dyn MTLRenderCommandEncoder>,
        view: &GBufferView,
    ) {
        enc.set_pipeline(&self.sky.pipelines.velocity);
        enc.set_depth_stencil(&self.targets.depth_state_read_only);
        enc.set_vertex_value(view, gbuffer_sky::GBUFFER_VIEW.index);
        // SAFETY: the vertex stage generates all three vertices, so the draw reads no bound vertex
        // buffer.
        unsafe {
            enc.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
        }
    }
}
