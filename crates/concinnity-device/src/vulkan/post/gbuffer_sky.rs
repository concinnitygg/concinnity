//! The sky's motion in the G-buffer pre-pass: a fullscreen triangle behind the
//! geometry that writes the camera's rotation into the velocity target. It
//! reads only the pre-pass's view block, through its own one-binding set per
//! frame, so it draws whether or not the world has cull records.

use ash::vk;
use concinnity_core::math::SaturatingFrom;
use concinnity_engine::render::backend::error::RenderResult;

use super::gbuffer::{GBUFFER_VIEW_UBO_SIZE, PREPASS_FORMATS, PREPASS_TARGETS};
use crate::vulkan::allocator::PooledBuffer;
use crate::vulkan::builtin_shaders::{self, CompileProgram};
use crate::vulkan::descriptor_layout::{Binding, PoolSizes};
use crate::vulkan::owned::{
    OwnedDescriptorPool, OwnedPipeline, OwnedPipelineLayout, OwnedSetLayout,
};
use crate::vulkan::pipeline_desc::{Depth, GraphicsPipelineDesc};
use crate::vulkan::pipeline_env::VkPipelineEnv;
use crate::vulkan::record::Recorder;
use crate::vulkan::resources::{alloc_descriptor_sets, create_descriptor_set_layout};
use crate::vulkan::set_writes::SetWrites;

const VIEW_SET: [Binding; 1] = [(
    0,
    vk::DescriptorType::UNIFORM_BUFFER,
    vk::ShaderStageFlags::VERTEX,
)];

pub(in crate::vulkan) struct GbufferSky {
    // Owners only: the sets are written once at build.
    _pool: OwnedDescriptorPool,
    _set_layout: OwnedSetLayout,
    pub(in crate::vulkan) layout: OwnedPipelineLayout,
    pub(in crate::vulkan) pipeline: OwnedPipeline,
    sets: Vec<vk::DescriptorSet>,
}

// The sky's motion over `layout`, behind the geometry: the inclusive read-only
// depth test passes only where the pre-pass depth still holds the clear. Init
// and a shader reload both build through it.
pub(in crate::vulkan) fn build_gbuffer_sky_pipeline(
    env: &VkPipelineEnv,
    layout: &OwnedPipelineLayout,
    hot_reload: bool,
) -> RenderResult<OwnedPipeline> {
    let vs = builtin_shaders::GBUFFER_SKY_VERT.compile(hot_reload)?;
    let fs = builtin_shaders::GBUFFER_SKY_FRAG.compile(hot_reload)?;
    GraphicsPipelineDesc {
        depth: Depth::read_only(),
        ..GraphicsPipelineDesc::fullscreen(
            &vs,
            &fs,
            layout.handle(),
            PREPASS_FORMATS,
            &PREPASS_TARGETS,
        )
    }
    .build(&env.device, "gbuffer sky")
}

impl GbufferSky {
    // One set per frame over that frame's view UBO, and the pipeline into the
    // pre-pass targets.
    pub(in crate::vulkan) fn build(
        env: &VkPipelineEnv,
        view_ubos: &[PooledBuffer],
        hot_reload: bool,
    ) -> RenderResult<Self> {
        let device = &env.device;
        let frames = u32::saturating_from(view_ubos.len());
        let sizes = PoolSizes::default().sets(&VIEW_SET, frames).build();
        let pool = device
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(frames)
                    .pool_sizes(&sizes),
            )
            .map_err(|e| crate::vulkan::error::map_vk_result(e, "gbuffer sky descriptor pool"))?;
        let set_layout = create_descriptor_set_layout(device, &VIEW_SET)?;
        let layouts = [set_layout.handle()];
        let layout = device
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts))
            .map_err(|e| crate::vulkan::error::map_vk_result(e, "gbuffer sky pipeline layout"))?;
        let set_layouts = vec![set_layout.handle(); view_ubos.len()];
        let sets = alloc_descriptor_sets(device, pool.handle(), &set_layouts)?;
        for (&set, ubo) in sets.iter().zip(view_ubos) {
            SetWrites::new(set)
                .uniform_buffer(0, ubo.buffer(), GBUFFER_VIEW_UBO_SIZE)
                .apply(device);
        }
        let pipeline = build_gbuffer_sky_pipeline(env, &layout, hot_reload)?;
        Ok(Self {
            _pool: pool,
            _set_layout: set_layout,
            layout,
            pipeline,
            sets,
        })
    }

    // Draw the sky's motion inside the open pre-pass scope.
    pub(in crate::vulkan) fn encode(&self, rec: &Recorder<'_>, frame_idx: usize) {
        let Some(&set) = self.sets.get(frame_idx) else {
            return;
        };
        rec.bind_pipeline(vk::PipelineBindPoint::GRAPHICS, &self.pipeline);
        rec.bind_descriptor_sets(
            vk::PipelineBindPoint::GRAPHICS,
            &self.layout,
            0,
            &[set],
            &[],
        );
        rec.draw(3, 1, 0, 0);
    }
}
