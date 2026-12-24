// Runtime residency of the material-referenced world shader pipelines: init
// leaves `None` for Shaders owned by scenes other than the start scene, and the
// streaming pump installs them as their scenes pin. Also issues each bucket's
// list as one `ExecuteIndirect`.

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::components::ShaderPrograms;
use concinnity_engine::render::backend::WorldShaders;
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::backend::{PipelineBuilder, PipelineSwap, PreparedPipelines};
use concinnity_engine::render::shader::bucket_host::{
    BucketHost, BucketPair, evict_shader, install_shader, rebuild_installed, update_shader,
};
use concinnity_engine::render::shader::programs::surface::SurfaceVariant;
use concinnity_engine::render::shader::world_pipelines::{BucketSource, WorldPipelines};
use std::sync::Arc;
use windows::Win32::Graphics::Direct3D12::*;

use super::context::DxContext;
use super::init::pipelines::{
    BindlessMainShaders, BucketPipelineTargets, BucketPsos, BucketRootSigs, PrepassSource,
    WorldPsoTargets, build_bucket_pipeline, build_prepass_for, build_world_shader_pso,
};
use super::pipeline_builder::{
    DxPipelineBuilder, PipelineTargets, VolumeRootSigs, world_shader_for,
};

impl DxContext {
    // Build the pre-pass PSO each bucket is missing while a G-buffer exists. A
    // PSO that fails to build leaves its bucket without G-buffer draws, never
    // without shading. The G-buffer is never torn down once built, so there
    // is nothing to drop here.
    pub(in crate::directx) fn sync_prepass_psos(&mut self) {
        let (Some(_), Some(root_sig)) = (&self.gbuffer, self.cull.prepass_root_sig.clone()) else {
            return;
        };
        let device = self.hw.device.clone();
        let info_queue = self.hw.info_queue.clone();
        let hot_reload = self.hot_reload.enabled;
        let build = |bucket: usize, source: PrepassSource<'_>| {
            build_prepass_for(&device, info_queue.as_ref(), &root_sig, bucket, source)
        };
        if self.cull.main_bindless_pso.is_some() && self.cull.main_prepass_pso.is_none() {
            let source = match self.world_shader.as_ref() {
                Some(programs) => PrepassSource::World(programs, hot_reload),
                None => PrepassSource::Engine(&self.cull.bindless_main_shaders),
            };
            self.cull.main_prepass_pso = build(0, source);
        }
        let buckets: Vec<usize> = self.cull.world_pipelines.resident_buckets().collect();
        for bucket in buckets {
            let Some(psos) = self.cull.world_pipelines.get(bucket) else {
                continue;
            };
            if psos.prepass.is_some() {
                continue;
            }
            let fresh = match psos.programs.as_ref() {
                Some(programs) => build(bucket, PrepassSource::World(programs, hot_reload)),
                None => build(
                    bucket,
                    PrepassSource::Engine(&self.cull.bindless_main_shaders),
                ),
            };
            if let Some(psos) = self.cull.world_pipelines.get_mut(bucket) {
                psos.prepass = fresh;
            }
        }
    }

    // Every resident material bucket's PSOs rebuilt from the current
    // templates, `engine` standing in for a bucket with no Shader of its own.
    // Fails as a whole when any bucket's main PSO fails or its rebuild would
    // drop a live pre-pass, so the caller keeps every live pair.
    pub(in crate::directx) fn rebuild_world_buckets(
        &self,
        engine: &BindlessMainShaders,
        hot_reload: bool,
    ) -> RenderResult<Vec<(usize, BucketPsos)>> {
        let Some(targets) = self.world_pso_targets() else {
            return Ok(Vec::new());
        };
        rebuild_installed(&self.cull.world_pipelines, |bucket, live| {
            build_bucket_pipeline(
                &self.hw.device,
                self.hw.info_queue.as_ref(),
                BucketPipelineTargets {
                    root_sigs: &targets.root_sigs,
                    msaa_samples: targets.msaa_samples,
                    engine_default: engine,
                    hot_reload,
                },
                bucket,
                &BucketSource {
                    programs: live.programs.as_ref(),
                    deferred: false,
                    variant: live.variant,
                },
            )
        })
    }

    // What a world Shader's PSOs are built against here, or `None` when the
    // GPU-driven main pass is not live.
    pub(in crate::directx) fn world_pso_targets(&self) -> Option<PipelineTargets<BucketRootSigs>> {
        Some(PipelineTargets {
            root_sigs: BucketRootSigs {
                main: self.cull.main_bindless_root_sig.clone()?,
                prepass: self
                    .cull
                    .prepass_root_sig
                    .clone()
                    .filter(|_| self.gbuffer.is_some()),
            },
            msaa_samples: self.targets.hdr.msaa_samples,
            hot_reload: self.hot_reload.enabled,
            template_generation: self.hot_reload.generation,
        })
    }

    // What a volume's PSOs are built against here, or `None` when the world
    // has no raymarch pass.
    pub(in crate::directx) fn volume_pso_targets(&self) -> Option<PipelineTargets<VolumeRootSigs>> {
        let rm = self.raymarch.as_ref()?;
        Some(PipelineTargets {
            root_sigs: VolumeRootSigs {
                root_sig: rm.root_sig.clone(),
                shadow_root_sig: rm.shadow_root_sig.clone(),
            },
            msaa_samples: self.targets.hdr.msaa_samples,
            hot_reload: self.hot_reload.enabled,
            template_generation: self.hot_reload.generation,
        })
    }

    // Issue the bucket 1.. regions of `indirect` under their own pipelines; bucket
    // 0 is the caller's. Returns the calls issued.
    pub(in crate::directx) fn execute_bucket_regions(
        &self,
        cmd: &ID3D12GraphicsCommandList,
        cull_sig: &ID3D12CommandSignature,
        indirect: &ID3D12Resource,
        frame_idx: usize,
    ) -> u32 {
        let mut issued = 0;
        for bucket in self.drawn_buckets(frame_idx) {
            let Some(psos) = self.cull.world_pipelines.get(bucket) else {
                continue;
            };
            // Every bucket shares the bindless root signature, so the Wireframe
            // twin stands in for each one while that view mode is on.
            let pso = self.wireframe_or(&psos.main, self.wireframe.bindless.as_ref());
            // SAFETY: the command list is in the recording state, and every resource, descriptor
            // and slice these commands name is live for the call.
            unsafe { cmd.SetPipelineState(pso) };
            self.execute_main_stream(cmd, cull_sig, indirect, u32::saturating_from(bucket));
            issued += 1;
        }
        issued
    }

    // Issue the bucket 1.. regions under each shader's pre-pass PSO, skipping the
    // same non-resident buckets the color pass skips.
    pub(in crate::directx) fn execute_prepass_bucket_regions(
        &self,
        cmd: &ID3D12GraphicsCommandList,
        prepass_sig: &ID3D12CommandSignature,
        indirect: &ID3D12Resource,
        frame_idx: usize,
    ) -> u32 {
        let mut issued = 0;
        for bucket in self.drawn_buckets(frame_idx) {
            let Some(prepass) = self
                .cull
                .world_pipelines
                .get(bucket)
                .and_then(|psos| psos.prepass.as_ref())
            else {
                continue;
            };
            // SAFETY: the command list is in the recording state, and every resource, descriptor
            // and slice these commands name is live for the call.
            unsafe { cmd.SetPipelineState(prepass) };
            self.execute_main_stream(cmd, prepass_sig, indirect, u32::saturating_from(bucket));
            issued += 1;
        }
        issued
    }

    // The buckets past the default whose regions draw in frame `frame_idx`:
    // resident, holding records, and pickable in that frame's view.
    fn drawn_buckets(&self, frame_idx: usize) -> impl Iterator<Item = usize> + '_ {
        let live = self
            .cull
            .live_buckets
            .get(frame_idx)
            .map_or(u64::MAX, |l| l.load(std::sync::atomic::Ordering::Relaxed));
        self.cull
            .variants
            .drawn_buckets(live, self.cull.world_pipelines.resident_buckets())
    }

    // Execute stream `stream`'s list of `indirect`, one of the main view's
    // indirect buffers, by the count its cull wrote.
    pub(in crate::directx) fn execute_main_stream(
        &self,
        cmd: &ID3D12GraphicsCommandList,
        signature: &ID3D12CommandSignature,
        indirect: &ID3D12Resource,
        stream: u32,
    ) -> u32 {
        super::compact::execute_stream(
            cmd,
            signature,
            self.main_lists(indirect),
            stream,
            self.stream_layout().slots(stream),
        )
    }
}

impl BucketPair for BucketPsos {
    fn has_prepass(&self) -> bool {
        self.prepass.is_some()
    }

    fn variant(&self) -> SurfaceVariant {
        self.variant
    }
}

impl BucketHost for DxContext {
    type Pair = BucketPsos;

    fn buckets(&self) -> &WorldPipelines<BucketPsos> {
        &self.cull.world_pipelines
    }

    fn buckets_mut(&mut self) -> &mut WorldPipelines<BucketPsos> {
        &mut self.cull.world_pipelines
    }

    fn prepared_pair(&self, prepared: PreparedPipelines) -> Option<BucketPsos> {
        world_shader_for(prepared, &self.world_pso_targets()?)
    }

    fn build_pair(
        &self,
        bucket: usize,
        programs: &ShaderPrograms,
        variant: SurfaceVariant,
    ) -> RenderResult<BucketPsos> {
        let targets = self.world_pso_targets().ok_or_else(|| {
            RenderError::Other("shader buckets need the bindless main pass".into())
        })?;
        build_world_shader_pso(
            &self.hw.device,
            self.hw.info_queue.as_ref(),
            WorldPsoTargets {
                root_sigs: &targets.root_sigs,
                msaa_samples: targets.msaa_samples,
                hot_reload: targets.hot_reload,
            },
            bucket,
            programs,
            variant,
        )
    }

    fn replace_default(
        &mut self,
        programs: &ShaderPrograms,
        prepared: Option<BucketPsos>,
    ) -> RenderResult<()> {
        self.update_default_world_shader(programs, prepared)
    }

    // D3D12 command lists do not keep a pipeline state alive, so each PSO is
    // retired through the allocator's frame tick, which holds it until every
    // frame in flight that recorded against it has finished.
    fn retire_pair(&self, displaced: BucketPsos) {
        self.hw.alloc.retire(displaced.main);
        if let Some(prepass) = displaced.prepass {
            self.hw.alloc.retire(prepass);
        }
    }
}

impl WorldShaders for DxContext {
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

    // A builder for this context's world Shader and volume PSOs, for a
    // streaming or hot-reload worker.
    fn pipeline_builder(&self) -> Option<Arc<dyn PipelineBuilder>> {
        Some(Arc::new(DxPipelineBuilder {
            device: self.hw.device.clone(),
            info_queue: self.hw.info_queue.clone(),
            world: self.world_pso_targets(),
            volumes: self.volume_pso_targets(),
            variants: self.cull.world_pipelines.variants(),
        }))
    }
}
