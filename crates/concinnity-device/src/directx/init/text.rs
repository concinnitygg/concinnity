//! Text: the glyph atlases with their views, and the text pipeline that draws
//! in the composite pass.

use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::backend::init::MediaPayloads;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

use super::InitGpu;
use crate::directx::context::{Descriptors, TextState};
use crate::directx::descriptor_slot::SrvSlot;
use crate::directx::pipeline::{build_text_pso, create_text_root_signature};
use crate::directx::pipeline_env::DxPipelineEnv;
use crate::directx::texture::{GpuResource, upload_texture};
use crate::directx::upload_ring::UploadRing;

pub(super) fn build_text(
    gpu: &InitGpu<'_>,
    env: &DxPipelineEnv,
    descriptors: &Descriptors,
    media: &MediaPayloads<'_>,
    swap_format: DXGI_FORMAT,
) -> RenderResult<TextState> {
    let hw = gpu.hw;
    // Text atlas textures
    let mut atlas_textures: Vec<GpuResource> = Vec::new();
    let mut atlas_srv_gpus: Vec<SrvSlot> = Vec::new();
    for (i, (w, h, px)) in media.text_atlases.iter().enumerate() {
        let s = descriptors.layout.atlas_base_slot + i;
        let res = upload_texture(
            &hw.alloc,
            *w,
            *h,
            px,
            descriptors.slot_cpu(s),
            descriptors.slot_gpu(s),
        )
        .map_err(|e| e.context(format!("text_atlas[{i}]")))?;
        atlas_srv_gpus.push(descriptors.slot_gpu(s));
        atlas_textures.push(res);
    }

    let root_sig = env.checked(create_text_root_signature(&env.device))?;
    // Text draws in the composite pass into the single-sample swapchain
    // backbuffer, only once a world has atlases to draw.
    let pso = (!atlas_textures.is_empty())
        .then(|| build_text_pso(env, &root_sig, swap_format, gpu.hot_reload))
        .transpose()?;
    Ok(TextState {
        root_sig,
        pso,
        upload: UploadRing::new(hw.frames()),
        atlas_textures,
        atlas_srv_gpus,
    })
}
