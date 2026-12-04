//! Composite: the fullscreen tonemap pipeline that draws the HDR scene onto the
//! swapchain back buffer.

use concinnity_engine::render::backend::error::RenderResult;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

use super::InitGpu;
use crate::directx::context::CompositeState;
use crate::directx::pipeline::{build_composite_pso, create_composite_root_signature};
use crate::directx::pipeline_env::DxPipelineEnv;

pub(super) fn build_composite(
    gpu: &InitGpu<'_>,
    env: &DxPipelineEnv,
    swap_format: DXGI_FORMAT,
) -> RenderResult<CompositeState> {
    let root_sig = env.checked(create_composite_root_signature(&env.device))?;
    let pso = build_composite_pso(env, &root_sig, swap_format, gpu.hot_reload)?;
    Ok(CompositeState { root_sig, pso })
}
