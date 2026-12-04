//! What every Metal pipeline build reads besides its feature's own state: the
//! device and the main pass's sample count. Init makes one before the context
//! exists; a shader reload takes the context's.

use concinnity_engine::render::shader::pipeline_set::PipelineHost;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLDevice;

use super::context::MtlContext;

// The environment one pipeline build reads.
#[derive(Clone)]
pub(crate) struct MtlPipelineEnv {
    pub(in crate::metal) device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub(in crate::metal) sample_count: u32,
}

impl MtlPipelineEnv {
    pub(in crate::metal) fn new(
        device: &Retained<ProtocolObject<dyn MTLDevice>>,
        sample_count: u32,
    ) -> Self {
        Self {
            device: device.clone(),
            sample_count,
        }
    }
}

impl PipelineHost for MtlContext {
    type Env = MtlPipelineEnv;

    fn pipeline_env(&self) -> MtlPipelineEnv {
        MtlPipelineEnv::new(&self.hw.device, self.targets.hdr.sample_count)
    }
}
