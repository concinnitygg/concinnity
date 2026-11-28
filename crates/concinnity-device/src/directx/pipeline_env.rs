//! What every D3D12 PSO build reads besides its feature's own root signatures:
//! the device, the validation queue a failed build dumps, and the main pass's
//! sample count. Init makes one before the context exists; a shader reload
//! takes the context's.

use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::shader::pipeline_set::PipelineHost;
use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12InfoQueue};

use super::context::{DxContext, DxHardware, dump_on_err};

// The environment one PSO build reads.
#[derive(Clone)]
pub(crate) struct DxPipelineEnv {
    pub(in crate::directx) device: ID3D12Device,
    pub(in crate::directx) info_queue: Option<ID3D12InfoQueue>,
    pub(in crate::directx) msaa_samples: u32,
}

impl DxPipelineEnv {
    pub(in crate::directx) fn new(hw: &DxHardware, msaa_samples: u32) -> Self {
        Self {
            device: hw.device.clone(),
            info_queue: hw.info_queue.clone(),
            msaa_samples,
        }
    }

    // Whether the main pass renders multisampled.
    pub(in crate::directx) fn msaa(&self) -> bool {
        self.msaa_samples > 1
    }

    // `built`, with the validation messages its failure queued dumped first.
    pub(in crate::directx) fn checked<T>(&self, built: RenderResult<T>) -> RenderResult<T> {
        dump_on_err(self.info_queue.as_ref(), built)
    }
}

impl PipelineHost for DxContext {
    type Env = DxPipelineEnv;

    fn pipeline_env(&self) -> DxPipelineEnv {
        DxPipelineEnv::new(&self.hw, self.targets.hdr.msaa_samples)
    }
}
