//! Vulkan shader hot-reload: the sets of built-in pipelines that
//! `ShaderReloadHost::apply_shader_reload` rebuilds from the checkout's shader
//! sources. The `reload-shaders` debug command sets the shared flag, and the
//! main thread polls it at the top of `draw_frame`.
//!
//! Each feature's pipelines are one set below: how they are built from the
//! current sources and where they are installed. A reload builds every live
//! set before installing any, so a compile error leaves the running pipelines
//! in place.

use concinnity_engine::render::backend::RenderBackend;
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::post::reload::{self, PostPipelines};
use concinnity_engine::render::probe::book::ProbeBook;
use concinnity_engine::render::shader::pipeline_set::{
    Feature, Gated, PipelineHost, PipelineSet, Pipelines,
};
use concinnity_engine::render::shader::programs::surface::SurfaceVariant;
use concinnity_engine::render::shader::reload::{ShaderReload, ShaderReloadHost};
use concinnity_engine::render::shader::world_pipelines::{
    BucketSource, check_rebuild, replace_bucket,
};

use super::atmosphere::AtmosphereRebuild;
use super::auto_exposure::{ExposureLayouts, ExposurePipelines};
use super::context::VkContext;
use super::cull::{CullLayouts, CullPipelines};
use super::fog::{FogLayouts, FogPipelines};
use super::grass::{GrassDrawPipelines, GrassPipelines, GrassResources};
use super::hiz::{HizLayouts, HizPipelines};
use super::owned::{OwnedPipeline, OwnedPipelineLayout};
use super::particle::{ParticleLayouts, ParticlePipelines};
use super::pipeline::{
    BindlessSpv, BucketPipelineTargets, BucketPipelines, build_bucket_pipeline,
    build_composite_pipeline, build_text_pipeline, compile_bindless_shaders,
};
use super::post::post_device::{PostPipeline, VkPostDevice};
use super::post::rt_reflections::{RtLayouts, RtPipelines};
use super::probe_prefilter::{PrefilterKernels, ProbePrefilterPipelines};
use super::shadow_receivers::{ReceiverLayouts, ReceiverPipelines};
use super::transparent::TransparentPipelines;

// Every feature's pipeline set, in the order a reload builds them.
const PIPELINE_SETS: &[&dyn PipelineSet<VkContext>] = &[
    &COMPOSITE,
    &TEXT,
    &ENGINE_POST,
    &MAIN,
    &SKY,
    &GBUFFER_SKY,
    &CULL,
    &HIZ,
    &AUTO_EXPOSURE,
    &SHADOW_RECEIVERS,
    &VIEW_SAMPLES,
    &DECAL,
    &LINES,
    &FOG,
    &ATMOSPHERE,
    &TRANSPARENT,
    &PROBE_PREFILTER,
    &RT_REFLECTIONS,
    &PARTICLES,
    &GRASS,
];

const COMPOSITE: Pipelines<VkContext, OwnedPipeline> = Pipelines {
    build: |c, hr| {
        Some(build_composite_pipeline(
            &c.hw.device,
            c.composite.formats,
            c.composite.pipeline_layout.handle(),
            hr,
        ))
    },
    install: |c, p| c.composite.pipeline = p,
};

const TEXT: Pipelines<VkContext, OwnedPipeline> = Pipelines {
    build: |c, hr| {
        c.text.pipeline.is_some().then(|| {
            build_text_pipeline(
                &c.hw.device,
                c.composite.formats,
                c.text.pipeline_layout.handle(),
                hr,
            )
        })
    },
    install: |c, p| c.text.pipeline = Some(p),
};

// The engine-owned post passes that are live.
const ENGINE_POST: Pipelines<VkContext, Vec<PostPipelines<PostPipeline>>> = Pipelines {
    build: |c, hr| {
        let device = VkPostDevice {
            hot_reload: hr,
            ..c.post_device(0)
        };
        Some(reload::build_live(&device, |pass| c.has_post_pass(pass)))
    },
    install: |c, built| {
        for pipelines in built {
            c.install_post_pipelines(pipelines);
        }
    },
};

// Every shader bucket's main and pre-pass pipelines, rebuilt as pairs so they
// never compile from different templates.
type MainPipelines = (BucketPipelines, Vec<(usize, BucketPipelines)>, BindlessSpv);
const MAIN: Pipelines<VkContext, MainPipelines> = Pipelines {
    build: |c, hr| {
        (c.cull.bindless_pipeline_layout.is_some() && c.cull.bindless_pipeline.is_some()).then(
            || {
                let engine = compile_bindless_shaders(hr)?;
                let main = c.build_world_main_pipeline(c.world_shader.as_ref(), &engine, hr)?;
                let world_buckets = c.rebuild_world_buckets(&engine, hr)?;
                Ok((main, world_buckets, engine))
            },
        )
    },
    install: |c, (main, world_buckets, engine)| {
        c.cull.bindless_pipeline = Some(main.main);
        c.cull.prepass_pipeline = main.prepass;
        for (bucket, fresh) in world_buckets {
            if let Some(live) = c.cull.world_pipelines.get_mut(bucket) {
                *live = fresh;
            }
        }
        c.cull.bindless_main_spv = engine;
        // The wireframe twins were built from the old sources; the next
        // wireframe frame rebuilds them.
        c.invalidate_wireframe_pipelines();
    },
};

const SKY: Pipelines<VkContext, OwnedPipeline> = Pipelines {
    build: |c, hr| {
        Some(super::sky::build_sky_pipeline(
            &c.hw.device,
            &super::builtin_shaders::SKY_FRAG,
            c.sky.layout(),
            c.targets.msaa_samples,
            hr,
        ))
    },
    install: |c, p| c.sky.swap_pipeline(p),
};

// The sky's motion behind the G-buffer pre-pass.
const GBUFFER_SKY: Feature<VkContext, OwnedPipelineLayout, OwnedPipeline> = Feature {
    state: |c| c.gbuffer.as_ref().map(|gb| &gb.sky.layout),
    pipelines: |c| c.gbuffer.as_mut().map(|gb| &mut gb.sky.pipeline),
    build: super::post::gbuffer_sky::build_gbuffer_sky_pipeline,
};

const CULL: Feature<VkContext, CullLayouts, CullPipelines> = Feature {
    state: |c| c.cull.cull_kernels.as_ref().map(|k| &k.layouts),
    pipelines: |c| c.cull.cull_kernels.as_mut().map(|k| &mut k.pipelines),
    build: super::cull::build_cull_pipelines,
};

const HIZ: Feature<VkContext, HizLayouts, HizPipelines> = Feature {
    state: |c| c.cull.hiz.as_ref().map(|hiz| &hiz.layouts),
    pipelines: |c| c.cull.hiz.as_mut().map(|hiz| &mut hiz.pipelines),
    build: super::hiz::build_hiz_pipelines,
};

const AUTO_EXPOSURE: Feature<VkContext, ExposureLayouts, ExposurePipelines> = Feature {
    state: |c| c.auto_exposure.resources.as_ref().map(|ae| &ae.layouts),
    pipelines: |c| {
        c.auto_exposure
            .resources
            .as_mut()
            .map(|ae| &mut ae.pipelines)
    },
    build: super::auto_exposure::build_exposure_pipelines,
};

const SHADOW_RECEIVERS: Feature<VkContext, ReceiverLayouts, ReceiverPipelines> = Feature {
    state: |c| c.shadow_receivers.as_ref().map(|r| &r.layouts),
    pipelines: |c| c.shadow_receivers.as_mut().map(|r| &mut r.pipelines),
    build: super::shadow_receivers::build_receiver_pipelines,
};

const VIEW_SAMPLES: Feature<VkContext, OwnedPipelineLayout, OwnedPipeline> = Feature {
    state: |c| c.view_samples.as_ref().map(|v| &v.layout),
    pipelines: |c| c.view_samples.as_mut().map(|v| &mut v.pipeline),
    build: super::view_samples::build_view_samples_pipeline,
};

const DECAL: Feature<VkContext, OwnedPipelineLayout, OwnedPipeline> = Feature {
    state: |c| c.decal.resources.as_ref().map(|d| &d.pipeline_layout),
    pipelines: |c| c.decal.resources.as_mut().map(|d| &mut d.pipeline),
    build: super::decal::build_decal_pipeline,
};

// Built once a frame published lines.
const LINES: Feature<VkContext, OwnedPipelineLayout, OwnedPipeline> = Feature {
    state: |c| c.lines.resources.as_ref().map(|l| &l.pipeline_layout),
    pipelines: |c| c.lines.resources.as_mut().map(|l| &mut l.pipeline),
    build: super::line::build_line_pipeline,
};

// The fullscreen fog draw and the froxel-volume kernel.
const FOG: Feature<VkContext, FogLayouts, FogPipelines> = Feature {
    state: |c| c.fog.resources.as_ref().map(|f| &f.layouts),
    pipelines: |c| c.fog.resources.as_mut().map(|f| &mut f.pipelines),
    build: super::fog::build_fog_pipelines,
};

// The air's pipelines, its sky cube's prefilter kernels and the clouds'.
// Installing them rebuilds the tables and the sky cube, so it stays a set of
// its own rather than a two-phase feature.
const ATMOSPHERE: Pipelines<VkContext, AtmosphereRebuild> = Pipelines {
    build: |c, hr| {
        c.atmosphere
            .as_ref()
            .map(|atmosphere| atmosphere.build_pipelines(&c.pipeline_env(), hr))
    },
    install: |c, p| {
        if let Some(atmosphere) = c.atmosphere.as_mut() {
            atmosphere.swap_pipelines(p);
        }
    },
};

// Every glass, see-through mesh and water pipeline, each producer with
// exactly the trace variants it has live.
const TRANSPARENT: Pipelines<VkContext, TransparentPipelines> = Pipelines {
    build: |c, hr| {
        c.transparent
            .as_ref()
            .map(|t| t.build_pipelines(&c.pipeline_env(), hr))
    },
    install: |c, p| {
        if let Some(t) = c.transparent.as_mut() {
            t.swap_pipelines(p);
        }
    },
};

// The reflection-probe bake's kernels; the layouts and sampler are kept.
const PROBE_PREFILTER: Feature<VkContext, ProbePrefilterPipelines, PrefilterKernels> = Feature {
    state: |c| c.probe.prefilter.as_ref(),
    pipelines: |c| c.probe.prefilter.as_mut().map(|p| &mut p.kernels),
    build: |env, p, hr| p.build_kernels(&env.device, hr),
};

const RT_REFLECTIONS: Feature<VkContext, RtLayouts, RtPipelines> = Feature {
    state: |c| c.rt_reflections.as_ref().map(|rt| &rt.layouts),
    pipelines: |c| c.rt_reflections.as_mut().map(|rt| &mut rt.pipelines),
    build: super::post::rt_reflections::build_rt_pipelines,
};

const PARTICLES: Feature<VkContext, ParticleLayouts, ParticlePipelines> = Feature {
    state: |c| c.particle.resources.as_ref().map(|p| &p.layouts),
    pipelines: |c| c.particle.resources.as_mut().map(|p| &mut p.pipelines),
    build: super::particle::build_particle_pipelines,
};

// The blade kernels and draws, and the G-buffer pre-pass draws when the world
// has a G-buffer.
type GrassBuild = (GrassPipelines, Option<GrassDrawPipelines>);
const GRASS: Gated<VkContext, GrassResources, GrassBuild> = Gated {
    state: |c| c.grass.as_ref(),
    state_mut: |c| c.grass.as_mut(),
    build: |c, grass, hr| {
        let env = c.pipeline_env();
        let pipelines = grass.rebuild_pipelines(&env, hr)?;
        let prepass = c
            .gbuffer
            .is_some()
            .then(|| grass.build_prepass(&env, hr))
            .transpose()?;
        Ok((pipelines, prepass))
    },
    install: |grass, (pipelines, prepass)| {
        grass.swap_pipelines(pipelines);
        if let Some(prepass) = prepass {
            grass.swap_prepass(prepass);
        }
    },
};

impl VkContext {
    // Rebuild bucket 0's main and pre-pass pipelines from the world default
    // Shader, or install `prepared`. Built first, swapped only on success.
    pub(in crate::vulkan) fn update_default_world_shader(
        &mut self,
        programs: &concinnity_engine::components::ShaderPrograms,
        prepared: Option<BucketPipelines>,
    ) -> RenderResult<()> {
        let new = replace_bucket(
            0,
            self.cull.prepass_pipeline.is_some(),
            prepared,
            |p: &BucketPipelines| p.prepass.is_some(),
            || {
                let engine = &self.cull.bindless_main_spv;
                self.build_world_main_pipeline(Some(programs), engine, self.hot_reload.enabled)
            },
        )?;
        // Drain the GPU before destroying the displaced pipeline so no in-flight
        // command buffer still references it: the debug hot-reload drive does
        // not `wait_idle` for us, unlike the built-in `reload_shaders` path the
        // draw loop guards.
        self.wait_idle();
        self.cull.bindless_pipeline = Some(new.main);
        self.cull.prepass_pipeline = new.prepass;
        self.world_shader = Some(programs.clone());
        self.invalidate_wireframe_pipelines();
        Ok(())
    }

    // Bucket 0's pipelines: the world default Shader's programs, else `engine`,
    // from the sources `hot_reload` selects. Errors when the GPU-driven pass is
    // not live, or the rebuild would drop the live pre-pass.
    fn build_world_main_pipeline(
        &self,
        world: Option<&concinnity_engine::components::ShaderPrograms>,
        engine: &BindlessSpv,
        hot_reload: bool,
    ) -> RenderResult<BucketPipelines> {
        let targets = self.bucket_pipeline_targets().ok_or_else(|| {
            RenderError::Other("the GPU-driven main pass is not live".to_string())
        })?;
        let targets = BucketPipelineTargets {
            hot_reload,
            ..targets
        };
        let pipelines = build_bucket_pipeline(
            &self.hw.device,
            targets,
            0,
            &BucketSource {
                programs: world,
                deferred: false,
                variant: SurfaceVariant::Plain,
            },
            engine,
        )?;
        let live_prepass = self.cull.prepass_pipeline.is_some();
        check_rebuild(0, live_prepass, pipelines.prepass.is_some())?;
        Ok(pipelines)
    }
}

impl ShaderReloadHost for VkContext {
    const PIPELINE_SETS: &'static [&'static dyn PipelineSet<Self>] = PIPELINE_SETS;

    fn shader_reload(&mut self) -> &mut ShaderReload {
        &mut self.hot_reload
    }

    fn drain_for_reload(&mut self) {
        self.wait_idle();
    }

    fn probe_book(&mut self) -> &mut ProbeBook {
        &mut self.state.probes
    }
}
