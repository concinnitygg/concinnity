// Runtime residency of the material-referenced world shader pipelines: init
// leaves `None` for Shaders owned by scenes other than the start scene, and the
// streaming pump installs them as their scenes pin.

use concinnity_engine::components::ShaderPrograms;
use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::backend::{PipelineBuilder, PreparedPipelines};
use concinnity_engine::render::shader::bucket_host::{BucketHost, BucketPair};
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

    fn worker_builder(&self) -> Arc<dyn PipelineBuilder> {
        Arc::new(MtlPipelineBuilder {
            device: self.hw.device.clone(),
            targets: self.bucket_build(),
            variants: self.cull.world_pipelines.variants(),
        })
    }
}
