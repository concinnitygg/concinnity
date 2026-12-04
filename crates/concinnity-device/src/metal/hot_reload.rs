//! Metal shader hot-reload: the sets of built-in pipelines that
//! `ShaderReloadHost::apply_shader_reload` rebuilds from the checkout's shader
//! sources. The `reload-shaders` debug command sets the shared flag, and the
//! main thread polls it at the top of `draw_frame`.
//!
//! Each feature's pipelines are one set below: how they are built from the
//! current sources and where they are installed. A reload builds every live
//! set before installing any, so a compile error leaves the running pipelines
//! in place.
#![deny(unsafe_op_in_unsafe_fn)]

use concinnity_engine::render::backend::error::RenderResult;
use concinnity_engine::render::post::reload::{self, PostPipelines};
use concinnity_engine::render::probe::book::ProbeBook;
use concinnity_engine::render::shader::pipeline_set::{
    Feature, PipelineHost as _, PipelineSet, Pipelines,
};
use concinnity_engine::render::shader::programs::surface::SurfaceVariant;
use concinnity_engine::render::shader::reload::{ShaderReload, ShaderReloadHost};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputePipelineState, MTLPixelFormat, MTLRenderPipelineState};

use super::atmosphere::AtmospherePipelines;
use super::auto_exposure::{AutoExposurePipelines, build_auto_exposure_pipelines};
use super::clouds::CloudPipelines;
use super::context::MtlContext;
use super::cull::{CullPipeline, ShadowViewIcb, build_cull_pipeline, build_shadow_cull_pipeline};
use super::decal::build_decal_pipeline;
use super::fog::{FogPipelines, FogState, build_fog_pipelines};
use super::glass::{
    GlassMeshPipelines, GlassPipelines, build_glass_mesh_pipelines, build_glass_pipelines,
};
use super::grass::{GrassPipelines, GrassState};
use super::hiz::{HiZResources, HizPipelines, build_hiz_pipelines};
use super::init::pipelines::{
    BucketBuild, BucketPipelines, build_bindless_sampler_args, build_shadow_bindless_pipeline,
    make_vertex_descriptor, replacement,
};
use super::line::build_line_pipeline;
use super::particle::{ParticlePass, ParticlePipelines, build_particle_pipelines};
use super::pipeline::{build_post_pipeline, build_text_pipeline};
use super::pipeline_env::MtlPipelineEnv;
use super::post::RtReflectionPipelines;
use super::post::post_device::PostPipeline;
use super::probe_prefilter::ProbePrefilterPipelines;
use super::shadow_receivers::{ReceiverPipelines, ShadowReceiversGpu};
use super::sky::{SkyPipelines, SkyState, build_sky_pipelines};
use super::view_samples::ViewSamplesGpu;
use super::water::{WaterPipelines, build_water_pipelines};

type RenderState = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;
type ComputeState = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

// Every feature's pipeline set, in the order a reload builds them.
const PIPELINE_SETS: &[&dyn PipelineSet<MtlContext>] = &[
    &COMPOSITE,
    &TEXT,
    &ENGINE_POST,
    &MAIN,
    &WORLD_BUCKETS,
    &HIZ,
    &SHADOW_RECEIVERS,
    &VIEW_SAMPLES,
    &AUTO_EXPOSURE,
    &DECAL,
    &FOG,
    &LINES,
    &PARTICLES,
    &SKY,
    &ATMOSPHERE,
    &GLASS,
    &GLASS_MESH,
    &WATER,
    &PROBE_PREFILTER,
    &GRASS,
    &RT_REFLECTIONS,
    &SHADOW_CULL,
    &SHADOW_BINDLESS,
    &FAR_SHADOW_BINDLESS,
];

const COMPOSITE: Pipelines<MtlContext, RenderState> = Pipelines {
    build: |c, hr| {
        Some(build_post_pipeline(
            &c.hw.device,
            c.hw.swap_pixel_format,
            hr,
        ))
    },
    install: |c, p| c.composite.pipeline = p,
};

const TEXT: Pipelines<MtlContext, RenderState> = Pipelines {
    build: |c, hr| {
        c.text
            .pipeline_state
            .is_some()
            .then(|| build_text_pipeline(&c.hw.device, c.hw.swap_pixel_format, hr))
    },
    install: |c, p| c.text.pipeline_state = Some(p),
};

// The engine-owned post passes that are live.
const ENGINE_POST: Pipelines<MtlContext, Vec<PostPipelines<PostPipeline>>> = Pipelines {
    build: |c, hr| {
        Some(reload::build_live(&c.post_pipeline_device(hr), |pass| {
            c.has_post_pass(pass)
        }))
    },
    install: |c, built| {
        for pipelines in built {
            c.install_post_pipelines(pipelines);
        }
    },
};

// The bucket builds from the sources `hot_reload` selects.
fn bucket_build(c: &MtlContext, hot_reload: bool) -> BucketBuild {
    BucketBuild {
        hot_reload,
        ..c.bucket_build()
    }
}

// Bucket 0's main pipelines with the GPU cull and argument encoders, which
// share its sources. A world Shader's pair still wins.
type MainPipelines = (
    BucketPipelines,
    CullPipeline,
    Retained<ProtocolObject<dyn MTLBuffer>>,
);
const MAIN: Pipelines<MtlContext, MainPipelines> = Pipelines {
    build: |c, hr| {
        c.cull.main_pipeline.is_some().then(|| {
            let device = &c.hw.device;
            let main = replacement(
                device,
                0,
                c.world_shader.as_ref(),
                SurfaceVariant::Plain,
                bucket_build(c, hr),
                c.cull.main_pipeline.as_ref(),
                None,
            )?;
            let cull = build_cull_pipeline(device, hr)?;
            // The engine sampler block rides the fresh fragment's encoder.
            let sampler_args = build_bindless_sampler_args(
                device,
                hr,
                &c.scene.sampler,
                &c.shadow.sampler,
                &c.scene.cube_sampler,
            )?;
            Ok((main, cull, sampler_args))
        })
    },
    install: |c, (main, cull, sampler_args)| {
        c.cull.main_pipeline = Some(main);
        c.arg_buffers.bindless_sampler_args = Some(sampler_args);
        c.cull.pipeline = Some(cull.decide);
        c.cull.pipeline_late = Some(cull.decide_late);
        c.cull.scan_pipeline = Some(cull.scan);
        c.cull.scatter_pipeline = Some(cull.scatter);
        c.cull.icb_arg_encoder = Some(cull.icb_arg_encoder);
        // Force the ICB rebuilds on the next frame so every argument buffer is
        // re-encoded with the arg encoder the new scatter produced. The status
        // buffers and the late ICB are rebuilt by the same `ensure_*_capacity`
        // passes that rebuild the ICBs.
        c.cull.icbs = Vec::new();
        c.cull.icb_arg_buffer = None;
        c.cull.icb_capacity = 0;
        c.cull.icbs_late = Vec::new();
        c.cull.icb_late_arg_buffer = None;
        c.cull.status_buffer = None;
        c.cull.shadow_views = ShadowViewIcb::default();
        c.cull.spot_views = ShadowViewIcb::default();
        c.cull.far_view = ShadowViewIcb::default();
    },
};

// Every resident world Shader bucket's pipelines, main and pre-pass together.
const WORLD_BUCKETS: Pipelines<MtlContext, Vec<(usize, BucketPipelines)>> = Pipelines {
    build: |c, hr| Some(c.rebuild_world_buckets(bucket_build(c, hr))),
    install: |c, buckets| {
        for (bucket, pipelines) in buckets {
            if let Some(live) = c.cull.world_pipelines.get_mut(bucket) {
                *live = pipelines;
            }
        }
    },
};

// The Hi-Z build kernels; the pyramid and its views are kept.
const HIZ: Feature<MtlContext, HiZResources, HizPipelines> = Feature {
    state: |c| c.cull.hiz.as_ref(),
    pipelines: |c| c.cull.hiz.as_mut().map(|hiz| &mut hiz.pipelines),
    build: |env, _, hr| build_hiz_pipelines(env, hr),
};

const SHADOW_RECEIVERS: Feature<MtlContext, ShadowReceiversGpu, ReceiverPipelines> = Feature {
    state: |c| c.shadow_receivers.as_ref(),
    pipelines: |c| c.shadow_receivers.as_mut().map(|r| &mut r.pipelines),
    build: |env, _, hr| ReceiverPipelines::build(&env.device, hr),
};

const VIEW_SAMPLES: Feature<MtlContext, ViewSamplesGpu, ComputeState> = Feature {
    state: |c| c.view_samples.as_ref(),
    pipelines: |c| c.view_samples.as_mut().map(|v| &mut v.pipeline),
    build: |env, _, hr| ViewSamplesGpu::build_pipeline(&env.device, hr),
};

const AUTO_EXPOSURE: Feature<MtlContext, AutoExposurePipelines, AutoExposurePipelines> = Feature {
    state: |c| c.auto_exposure.pipelines.as_ref(),
    pipelines: |c| c.auto_exposure.pipelines.as_mut(),
    build: |env, _, hr| build_auto_exposure_pipelines(&env.device, hr),
};

const DECAL: Feature<MtlContext, RenderState, RenderState> = Feature {
    state: |c| c.decal.pipeline.as_ref(),
    pipelines: |c| c.decal.pipeline.as_mut(),
    build: |env, _, hr| build_decal_pipeline(&env.device, hr),
};

const FOG: Feature<MtlContext, FogState, FogPipelines> = Feature {
    state: |c| c.fog.as_ref(),
    pipelines: |c| c.fog.as_mut().map(|f| &mut f.pipelines),
    build: |env, _, hr| build_fog_pipelines(&env.device, hr),
};

// Built on the first frame that draws lines.
const LINES: Feature<MtlContext, RenderState, RenderState> = Feature {
    state: |c| c.lines.pipeline.as_ref(),
    pipelines: |c| c.lines.pipeline.as_mut(),
    build: |env, _, hr| build_line_pipeline(&env.device, hr),
};

// Built on the first emitter.
const PARTICLES: Feature<MtlContext, ParticlePass, ParticlePipelines> = Feature {
    state: |c| c.particle.pass.as_ref(),
    pipelines: |c| c.particle.pass.as_mut().map(|p| &mut p.pipelines),
    build: |env, _, hr| build_particle_pipelines(&env.device, hr),
};

// The background sky and its motion behind the G-buffer pre-pass.
const SKY: Feature<MtlContext, SkyState, SkyPipelines> = Feature {
    state: |c| Some(&c.sky),
    pipelines: |c| Some(&mut c.sky.pipelines),
    build: |env, _, hr| build_sky_pipelines(env, hr),
};

// The atmosphere and its clouds; their tables, sky cube and noise volume are
// redrawn with the new kernels.
const ATMOSPHERE: Pipelines<MtlContext, (AtmospherePipelines, Option<CloudPipelines>)> =
    Pipelines {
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

// The pane pipelines, the traced pairs rebuilt only where they were built.
const GLASS: Feature<MtlContext, GlassPipelines, GlassPipelines> = Feature {
    state: |c| c.glass.pipelines.as_ref(),
    pipelines: |c| c.glass.pipelines.as_mut(),
    build: |env, live, hr| build_glass_pipelines(&env.device, live.traces(), hr),
};

// Built on any RT-capable device.
const GLASS_MESH: Feature<MtlContext, GlassMeshPipelines, GlassMeshPipelines> = Feature {
    state: |c| c.glass.mesh_pipelines.as_ref(),
    pipelines: |c| c.glass.mesh_pipelines.as_mut(),
    build: |env, _, hr| build_glass_mesh_pipelines(&env.device, hr),
};

// The water pipelines, the traced and sea variants rebuilt only where they
// were built.
const WATER: Feature<MtlContext, WaterPipelines, WaterPipelines> = Feature {
    state: |c| c.water.pipelines.as_ref(),
    pipelines: |c| c.water.pipelines.as_mut(),
    build: |env, live, hr| build_water_pipelines(&env.device, live.traces(), live.has_sea(), hr),
};

// The reflection-probe bake's kernels.
const PROBE_PREFILTER: Feature<MtlContext, ProbePrefilterPipelines, ProbePrefilterPipelines> =
    Feature {
        state: |c| c.probe.prefilter.as_ref(),
        pipelines: |c| c.probe.prefilter.as_mut(),
        build: |env, _, hr| ProbePrefilterPipelines::new(&env.device, hr),
    };

const GRASS: Feature<MtlContext, GrassState, GrassPipelines> = Feature {
    state: |c| c.grass.as_ref(),
    pipelines: |c| c.grass.as_mut().map(|g| &mut g.pipelines),
    build: |env, _, hr| GrassPipelines::build(env, hr),
};

const RT_REFLECTIONS: Feature<MtlContext, RtReflectionPipelines, RtReflectionPipelines> = Feature {
    state: |c| c.rt.pipelines.reflections.as_ref(),
    pipelines: |c| c.rt.pipelines.reflections.as_mut(),
    build: |env, _, hr| RtReflectionPipelines::new(&env.device, hr),
};

// The GPU-driven shadow path: the frustum-only decision kernel and the
// depth-only bindless draw, for the cascades and the far map.
const SHADOW_CULL: Feature<MtlContext, ComputeState, ComputeState> = Feature {
    state: |c| c.cull.shadow_pipeline.as_ref(),
    pipelines: |c| c.cull.shadow_pipeline.as_mut(),
    build: |env, _, hr| build_shadow_cull_pipeline(&env.device, hr),
};

const SHADOW_BINDLESS: Feature<MtlContext, RenderState, RenderState> = Feature {
    state: |c| c.cull.shadow_bindless_pipeline.as_ref(),
    pipelines: |c| c.cull.shadow_bindless_pipeline.as_mut(),
    build: |env, _, hr| shadow_bindless(env, MTLPixelFormat::Depth32Float, hr),
};

const FAR_SHADOW_BINDLESS: Feature<MtlContext, RenderState, RenderState> = Feature {
    state: |c| c.cull.far_shadow_bindless_pipeline.as_ref(),
    pipelines: |c| c.cull.far_shadow_bindless_pipeline.as_mut(),
    build: |env, _, hr| shadow_bindless(env, MTLPixelFormat::Depth16Unorm, hr),
};

// The depth-only bindless shadow draw into `depth_format`, over the static
// vertex layout.
fn shadow_bindless(
    env: &MtlPipelineEnv,
    depth_format: MTLPixelFormat,
    hot_reload: bool,
) -> RenderResult<RenderState> {
    build_shadow_bindless_pipeline(
        &env.device,
        &make_vertex_descriptor(),
        depth_format,
        hot_reload,
    )
}

impl MtlContext {
    // Rebuild bucket 0's main and pre-pass pipelines from the world default
    // Shader, or install `prepared`. Built before the swap; the ICBs inherit the
    // pipeline, so they need no re-encode.
    pub(super) fn update_default_world_shader(
        &mut self,
        programs: &concinnity_engine::components::ShaderPrograms,
        prepared: Option<BucketPipelines>,
    ) -> RenderResult<()> {
        // A scene-less world never built a main pipeline; there is nothing for
        // the fresh world-shader programs to replace.
        if self.cull.main_pipeline.is_some() {
            let pipelines = replacement(
                &self.hw.device,
                0,
                Some(programs),
                SurfaceVariant::Plain,
                self.bucket_build(),
                self.cull.main_pipeline.as_ref(),
                prepared,
            )?;
            self.cull.main_pipeline = Some(pipelines);
        }
        self.world_shader = Some(programs.clone());
        Ok(())
    }
}

impl ShaderReloadHost for MtlContext {
    const PIPELINE_SETS: &'static [&'static dyn PipelineSet<Self>] = PIPELINE_SETS;

    fn shader_reload(&mut self) -> &mut ShaderReload {
        &mut self.hot_reload
    }

    // In-flight command buffers retain the pipelines they encoded.
    fn drain_for_reload(&mut self) {}

    fn probe_book(&mut self) -> &mut ProbeBook {
        &mut self.state.probes
    }
}
