//! Two-pass occlusion: the second indirect-command buffers its disocclusion
//! draws consume. The late cull kernel is built with the early one.

use concinnity_engine::render::backend::error::RenderResult;
use windows::Win32::Graphics::Direct3D12::*;

use super::bindless::BindlessPass;
use super::compute::ComputeCull;
use crate::directx::init::InitGpu;
use crate::directx::texture::create_uav_buffer;

pub(super) struct TwoPassCull {
    pub(super) indirect_buffers: Vec<ID3D12Resource>,
}

// The per-frame second indirect-command buffers the late cull writes and
// `MainLate` consumes. Built only when the world opted in and the compute cull
// is active.
pub(super) fn build_two_pass_cull(
    gpu: &InitGpu<'_>,
    bindless: &BindlessPass,
    compute: &ComputeCull,
    occlusion_two_pass: bool,
) -> RenderResult<TwoPassCull> {
    if compute.kernels.is_none() || !occlusion_two_pass {
        return Ok(TwoPassCull {
            indirect_buffers: Vec::new(),
        });
    }
    let device = gpu.hw.alloc.device();
    let indirect_size =
        crate::directx::compact::indirect_buffer_bytes(super::compute::indirect_commands(
            &compute.variants,
            bindless.world_pipelines.bucket_count(),
        ));
    // One per frame plus the reserved reflection-probe capture slot, matching
    // the early indirect buffers.
    let mut indirect_buffers: Vec<ID3D12Resource> = Vec::with_capacity(gpu.hw.frames() + 1);
    for _ in 0..=gpu.hw.frames() {
        indirect_buffers.push(create_uav_buffer(device, indirect_size)?);
    }
    Ok(TwoPassCull { indirect_buffers })
}
