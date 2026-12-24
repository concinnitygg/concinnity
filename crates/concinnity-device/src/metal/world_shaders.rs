// Runtime residency of the material-referenced world shader pipelines: init
// leaves `None` for Shaders owned by scenes other than the start scene, and the
// streaming pump installs them as their scenes pin.

use concinnity_engine::components::ShaderPrograms;
use concinnity_engine::render::backend::WorldShaders;
use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::backend::{PipelineBuilder, PipelineSwap, PreparedPipelines};
use concinnity_engine::render::shader::bucket_host::{
    BucketHost, BucketPair, evict_shader, install_shader, update_shader,
};
use concinnity_engine::render::shader::programs::surface::SurfaceVariant;
use concinnity_engine::render::shader::world_pipelines::WorldPipelines;
use std::sync::Arc;

use super::MtlContext;
use super::bucket_pipelines::{BucketPipelines, build_bucket_pipelines};
use super::init::pipelines::make_vertex_descriptor;
use super::pipeline_builder::{MtlPipelineBuilder, world_shader_for};

impl BucketPair for BucketPipelines {
    fn has_prepass(&self) -> bool {
        self.prepass.is_some()
    }

    fn variant(&self) -> SurfaceVariant {
        self.variant
    }
}

impl BucketHost for MtlContext {
    type Pair = BucketPipelines;

    fn buckets(&self) -> &WorldPipelines<BucketPipelines> {
        &self.cull.world_pipelines
    }

    fn buckets_mut(&mut self) -> &mut WorldPipelines<BucketPipelines> {
        &mut self.cull.world_pipelines
    }

    fn prepared_pair(&self, prepared: PreparedPipelines) -> Option<BucketPipelines> {
        world_shader_for(prepared, self.bucket_build())
    }

    fn build_pair(
        &self,
        bucket: usize,
        programs: &ShaderPrograms,
        variant: SurfaceVariant,
    ) -> RenderResult<BucketPipelines> {
        build_bucket_pipelines(
            &self.hw.device,
            &make_vertex_descriptor(),
            bucket,
            Some(programs),
            variant,
            self.bucket_build(),
        )
    }

    fn replace_default(
        &mut self,
        programs: &ShaderPrograms,
        prepared: Option<BucketPipelines>,
    ) -> RenderResult<()> {
        self.update_default_world_shader(programs, prepared)
    }

    // Command buffers retain what they encoded, so dropping is safe mid-frame.
    fn retire_pair(&self, displaced: BucketPipelines) {
        drop(displaced);
    }
}

impl WorldShaders for MtlContext {
    fn install_world_shader(
        &mut self,
        bucket: u32,
        programs: &ShaderPrograms,
        prepared: Option<PreparedPipelines>,
    ) -> RenderResult<()> {
        install_shader(self, bucket, programs, prepared)
    }

    fn evict_world_shader(&mut self, bucket: u32) {
        evict_shader(self, bucket);
    }

    fn update_world_shader(
        &mut self,
        bucket: u32,
        programs: &ShaderPrograms,
        prepared: Option<PreparedPipelines>,
    ) -> RenderResult<PipelineSwap> {
        update_shader(self, bucket, programs, prepared)
    }

    // A builder for this context's world Shader and volume pipelines, for a
    // streaming or hot-reload worker.
    fn pipeline_builder(&self) -> Option<Arc<dyn PipelineBuilder>> {
        Some(Arc::new(MtlPipelineBuilder {
            device: self.hw.device.clone(),
            targets: self.bucket_build(),
            variants: self.cull.world_pipelines.variants(),
        }))
    }
}
