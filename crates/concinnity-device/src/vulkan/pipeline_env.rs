//! What every Vulkan pipeline build reads besides its feature's own layouts:
//! the device and the main pass's sample count. Init makes one before the
//! context exists; a shader reload takes the context's.

use ash::vk;
use concinnity_engine::render::shader::pipeline_set::PipelineHost;

use super::context::VkContext;
use super::owned::VkDevice;

// The environment one pipeline build reads.
#[derive(Clone)]
pub(crate) struct VkPipelineEnv {
    pub(in crate::vulkan) device: VkDevice,
    pub(in crate::vulkan) msaa_samples: vk::SampleCountFlags,
}

impl VkPipelineEnv {
    pub(in crate::vulkan) fn new(device: &VkDevice, msaa_samples: vk::SampleCountFlags) -> Self {
        Self {
            device: device.clone(),
            msaa_samples,
        }
    }

    // Whether the main pass renders multisampled.
    pub(in crate::vulkan) fn msaa(&self) -> bool {
        self.msaa_samples != vk::SampleCountFlags::TYPE_1
    }
}

impl PipelineHost for VkContext {
    type Env = VkPipelineEnv;

    fn pipeline_env(&self) -> VkPipelineEnv {
        VkPipelineEnv::new(&self.hw.device, self.targets.msaa_samples)
    }
}
