//! The sky's motion in the G-buffer pre-pass: a fullscreen triangle behind the
//! geometry that writes the camera's rotation into the velocity target. It
//! reads only the pre-pass's view block, through its own root signature, so it
//! draws whether or not the world has cull records.
//!
//! Root signature: `[0]` a root CBV, the pre-pass `GbView`.

use concinnity_engine::render::backend::error::RenderResult;
use windows::Win32::Graphics::Direct3D12::{
    ID3D12GraphicsCommandList, ID3D12PipelineState, ID3D12RootSignature,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_D32_FLOAT;

use super::gbuffer::gbuffer_targets;
use crate::directx::builtin_shaders::{self, CompileProgram};
use crate::directx::pipeline_env::DxPipelineEnv;
use crate::directx::pso::{Depth, GraphicsPso};
use crate::directx::root_sig::{RootSig, Visibility};

pub(in crate::directx) struct GbufferSky {
    pub(in crate::directx) root_sig: ID3D12RootSignature,
    pub(in crate::directx) pso: ID3D12PipelineState,
}

// Into the pre-pass's three targets, tested inclusively against its depth
// without writing it, so it lands only where no geometry did. Init and a shader
// reload both build through it.
pub(in crate::directx) fn build_gbuffer_sky_pso(
    env: &DxPipelineEnv,
    root_sig: &ID3D12RootSignature,
    hot_reload: bool,
) -> RenderResult<ID3D12PipelineState> {
    let vs = builtin_shaders::GBUFFER_SKY_VERT.compile(hot_reload)?;
    let ps = builtin_shaders::GBUFFER_SKY_FRAG.compile(hot_reload)?;
    env.checked(
        gbuffer_targets(GraphicsPso::new(root_sig, &vs, &ps))
            .depth(DXGI_FORMAT_D32_FLOAT, Depth::read_only())
            .build(&env.device, "gbuffer sky"),
    )
}

impl GbufferSky {
    pub(in crate::directx) fn build(env: &DxPipelineEnv, hot_reload: bool) -> RenderResult<Self> {
        let root_sig = env.checked(
            RootSig::new()
                .cbv(
                    concinnity_engine::render::shader::programs::abi::gbuffer_sky::dx::GBUFFER_VIEW,
                    Visibility::Vertex,
                )
                .build(&env.device, "gbuffer sky root sig"),
        )?;
        let pso = build_gbuffer_sky_pso(env, &root_sig, hot_reload)?;
        Ok(Self { root_sig, pso })
    }

    // Draw the sky's motion over the bound pre-pass targets, reading the view
    // block at `view_gva`.
    pub(in crate::directx) fn encode(&self, cmd: &ID3D12GraphicsCommandList, view_gva: u64) {
        // SAFETY: the list is recording with the pre-pass targets bound, and `self.pso` is live.
        unsafe { cmd.SetPipelineState(&self.pso) };
        // SAFETY: the list is recording, and `self.root_sig` is owned by this pass.
        unsafe { cmd.SetGraphicsRootSignature(&self.root_sig) };
        // SAFETY: the root signature bound above declares the CBV at parameter 0, and the view
        // block at `view_gva` is live for the frame.
        unsafe { cmd.SetGraphicsRootConstantBufferView(0, view_gva) };
        // SAFETY: the pipeline, signature and view block are bound above; the vertex stage builds
        // the fullscreen triangle from SV_VertexID.
        unsafe { cmd.DrawInstanced(3, 1, 0, 0) };
    }
}
