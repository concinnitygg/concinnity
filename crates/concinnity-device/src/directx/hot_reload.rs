//! D3D12 shader hot-reload: the sets of built-in PSOs that
//! `ShaderReloadHost::apply_shader_reload` rebuilds from the checkout's shader
//! sources. The `reload-shaders` debug command sets the shared flag, and the
//! main thread polls it at the top of `draw_frame`.
//!
//! Each feature's PSOs are one set below: how they are built from the current
//! sources and where they are installed. A reload builds every live set before
//! installing any, so a compile error leaves the running PSOs in place.

use concinnity_engine::render::backend::RenderBackend;
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::post::reload::{self, PostPipelines};
use concinnity_engine::render::probe::book::ProbeBook;
use concinnity_engine::render::shader::pipeline_set::{
    Feature, Gated, PipelineHost as _, PipelineSet, Pipelines,
};
use concinnity_engine::render::shader::programs::surface::SurfaceVariant;
use concinnity_engine::render::shader::reload::{ShaderReload, ShaderReloadHost};
use concinnity_engine::render::shader::world_pipelines::{
    BucketSource, check_rebuild, replace_bucket,
};
use windows::Win32::Graphics::Direct3D12::ID3D12PipelineState;

use super::atmosphere::{AtmospherePipelines, AtmosphereState};
use super::auto_exposure::{AutoExposureResources, ExposurePipelines, build_exposure_pipelines};
use super::builtin_shaders::SKY_FRAG;
use super::context::DxContext;
use super::cull::{CullKernels, CullPipelines, build_cull_pipelines};
use super::decal::{DecalResources, build_decal_pso};
use super::fog::{FogPipelines, FogResources, build_fog_pipelines};
use super::grass::GrassPipelines;
use super::hiz::{HiZResources, HizPipelines, build_hiz_pipelines};
use super::init::pipelines::{
    BindlessMainShaders, BucketPipelineTargets, BucketPsos, build_bucket_pipeline,
};
use super::line::{LineResources, build_line_pso};
use super::particle::{ParticlePipelines, ParticleResources, build_particle_pipelines};
use super::pipeline::{build_composite_pso, build_text_pso};
use super::post::gbuffer::GbufferResources;
use super::post::gbuffer_sky::build_gbuffer_sky_pso;
use super::post::post_device::{DxPostDevice, PostPipeline};
use super::post::rt_reflections::{RtPipelines, RtReflectionsResources, build_rt_pipelines};
use super::probe_prefilter::{PrefilterKernels, ProbePrefilterPipelines};
use super::shadow_receivers::{ReceiverPipelines, ShadowReceiversGpu, build_receiver_pipelines};
use super::sky::{SkyState, build_sky_pso};
use super::transparent::TransparentPipelines;
use super::view_samples::{ViewSamplesGpu, build_view_samples_pso};

type Pso = ID3D12PipelineState;

// Every feature's PSO set, in the order a reload builds them.
const PIPELINE_SETS: &[&dyn PipelineSet<DxContext>] = &[
    &COMPOSITE,
    &TEXT,
    &ENGINE_POST,
    &MAIN,
    &CULL,
    &HIZ,
    &AUTO_EXPOSURE,
    &SHADOW_RECEIVERS,
    &VIEW_SAMPLES,
    &SKY,
    &ATMOSPHERE,
    &GBUFFER_SKY,
    &GRASS,
    &DECAL,
    &LINES,
    &TRANSPARENT,
    &FOG,
    &PARTICLES,
    &PROBE_PREFILTER,
    &RT_REFLECTIONS,
];

const COMPOSITE: Pipelines<DxContext, Pso> = Pipelines {
    build: |c, hr| {
        Some(build_composite_pso(
            &c.pipeline_env(),
            &c.composite.root_sig,
            c.swapchain.format,
            hr,
        ))
    },
    install: |c, p| c.composite.pso = p,
};

const TEXT: Pipelines<DxContext, Pso> = Pipelines {
    build: |c, hr| {
        c.text
            .pso
            .is_some()
            .then(|| build_text_pso(&c.pipeline_env(), &c.text.root_sig, c.swapchain.format, hr))
    },
    install: |c, p| c.text.pso = Some(p),
};

// The engine-owned post passes that are live.
const ENGINE_POST: Pipelines<DxContext, Vec<PostPipelines<PostPipeline>>> = Pipelines {
    build: |c, hr| {
        let device = DxPostDevice {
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

// Every shader bucket's main and pre-pass PSOs, rebuilt as pairs so they never
// compile from different templates.
type MainPsos = (BucketPsos, Vec<(usize, BucketPsos)>, BindlessMainShaders);
const MAIN: Pipelines<DxContext, MainPsos> = Pipelines {
    build: |c, hr| {
        (c.cull.main_bindless_root_sig.is_some() && c.cull.main_bindless_pso.is_some()).then(|| {
            let engine = super::init::pipelines::compile_main_bindless_shaders(hr)?;
            let main = c.build_world_main_pso(c.world_shader.as_ref(), &engine, hr)?;
            let world_buckets = c.rebuild_world_buckets(&engine, hr)?;
            Ok((main, world_buckets, engine))
        })
    },
    install: |c, (main, world_buckets, engine)| {
        c.cull.main_bindless_pso = Some(main.main);
        c.cull.main_prepass_pso = main.prepass;
        c.swap_world_buckets(world_buckets);
        c.cull.bindless_main_shaders = engine;
        // The wireframe twins were built from the old sources; the next
        // wireframe frame rebuilds them.
        c.invalidate_wireframe_pipelines();
    },
};

// The early cull kernel, and its late twin for two-pass occlusion.
const CULL: Feature<DxContext, CullKernels, CullPipelines> = Feature {
    state: |c| c.cull.cull_kernels.as_ref(),
    pipelines: |c| c.cull.cull_kernels.as_mut().map(|k| &mut k.pipelines),
    build: |env, k, hr| build_cull_pipelines(env, &k.root_sig, k.two_pass, hr),
};

// The three SPD kernels, against the existing root signatures so the live
// cull root binding stays valid.
const HIZ: Feature<DxContext, HiZResources, HizPipelines> = Feature {
    state: |c| c.cull.hiz.as_ref(),
    pipelines: |c| c.cull.hiz.as_mut().map(|hiz| &mut hiz.pipelines),
    build: |env, hiz, hr| build_hiz_pipelines(env, &hiz.root_sig, &hiz.tail_root_sig, hr),
};

const AUTO_EXPOSURE: Feature<DxContext, AutoExposureResources, ExposurePipelines> = Feature {
    state: |c| c.auto_exposure.resources.as_ref(),
    pipelines: |c| {
        c.auto_exposure
            .resources
            .as_mut()
            .map(|ae| &mut ae.pipelines)
    },
    build: |env, ae, hr| {
        build_exposure_pipelines(env, &ae.build_root_sig, &ae.average_root_sig, hr)
    },
};

const SHADOW_RECEIVERS: Feature<DxContext, ShadowReceiversGpu, ReceiverPipelines> = Feature {
    state: |c| c.shadow_receivers.as_ref(),
    pipelines: |c| c.shadow_receivers.as_mut().map(|r| &mut r.pipelines),
    build: |env, r, hr| build_receiver_pipelines(env, &r.reduce_root_sig, &r.merge_root_sig, hr),
};

const VIEW_SAMPLES: Feature<DxContext, ViewSamplesGpu, Pso> = Feature {
    state: |c| c.view_samples.as_ref(),
    pipelines: |c| c.view_samples.as_mut().map(|v| &mut v.pso),
    build: |env, v, hr| build_view_samples_pso(env, &v.root_sig, hr),
};

const SKY: Feature<DxContext, SkyState, Pso> = Feature {
    state: |c| Some(&c.sky),
    pipelines: |c| Some(&mut c.sky.pso),
    build: |env, sky, hr| build_sky_pso(env, &SKY_FRAG, sky.root_sig(), hr),
};

const ATMOSPHERE: Gated<DxContext, AtmosphereState, AtmospherePipelines> = Gated {
    state: |c| c.atmosphere.as_ref(),
    state_mut: |c| c.atmosphere.as_mut(),
    build: |c, a, hr| {
        let env = c.pipeline_env();
        env.checked(a.build_pipelines(&env, hr))
    },
    install: AtmosphereState::swap_pipelines,
};

// The sky's motion behind the G-buffer pre-pass.
const GBUFFER_SKY: Feature<DxContext, GbufferResources, Pso> = Feature {
    state: |c| c.gbuffer.as_ref(),
    pipelines: |c| c.gbuffer.as_mut().map(|gb| &mut gb.sky.pso),
    build: |env, gb, hr| build_gbuffer_sky_pso(env, &gb.sky.root_sig, hr),
};

const GRASS: Pipelines<DxContext, GrassPipelines> = Pipelines {
    build: |c, hr| match (
        c.grass.as_ref(),
        c.cull.main_bindless_root_sig.as_ref(),
        c.cull.prepass_root_sig.as_ref(),
    ) {
        (Some(_), Some(main), Some(prepass)) => {
            let env = c.pipeline_env();
            let roots = super::grass::GrassRootSigs { main, prepass };
            Some(env.checked(GrassPipelines::build(&env, roots, hr)))
        }
        _ => None,
    },
    install: |c, p| {
        if let Some(grass) = c.grass.as_mut() {
            grass.pipelines = p;
        }
    },
};

const DECAL: Feature<DxContext, DecalResources, Pso> = Feature {
    state: |c| c.decal.state.as_ref(),
    pipelines: |c| c.decal.state.as_mut().map(|d| &mut d.pso),
    build: |env, d, hr| build_decal_pso(env, &d.root_sig, hr),
};

// Built once a frame published lines.
const LINES: Feature<DxContext, LineResources, Pso> = Feature {
    state: |c| c.lines.resources.as_ref(),
    pipelines: |c| c.lines.resources.as_mut().map(|l| &mut l.pso),
    build: |env, l, hr| build_line_pso(env, &l.root_sig, hr),
};

// Every glass, see-through mesh and water PSO, each producer with exactly
// the trace variants it has live.
const TRANSPARENT: Pipelines<DxContext, TransparentPipelines> = Pipelines {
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

// The fullscreen fog draw and the froxel-volume kernel.
const FOG: Feature<DxContext, FogResources, FogPipelines> = Feature {
    state: |c| c.fog.resources.as_ref(),
    pipelines: |c| c.fog.resources.as_mut().map(|f| &mut f.pipelines),
    build: |env, f, hr| build_fog_pipelines(env, &f.root_sig, &f.froxel_root_sig, hr),
};

// Built on the first emitter.
const PARTICLES: Feature<DxContext, ParticleResources, ParticlePipelines> = Feature {
    state: |c| c.particle.resources.as_ref(),
    pipelines: |c| c.particle.resources.as_mut().map(|p| &mut p.pipelines),
    build: |env, p, hr| build_particle_pipelines(env, &p.simulate_root_sig, &p.render_root_sig, hr),
};

// The reflection-probe bake's kernels; the root signatures are kept.
const PROBE_PREFILTER: Feature<DxContext, ProbePrefilterPipelines, PrefilterKernels> = Feature {
    state: |c| c.probe.prefilter.as_ref(),
    pipelines: |c| c.probe.prefilter.as_mut().map(|p| &mut p.kernels),
    build: |env, p, hr| env.checked(p.build_kernels(&env.device, hr)),
};

// Live only when DXR, the DXC compile and the acceleration build all
// succeeded at init.
const RT_REFLECTIONS: Feature<DxContext, RtReflectionsResources, RtPipelines> = Feature {
    state: |c| c.rt_reflections.as_ref(),
    pipelines: |c| c.rt_reflections.as_mut().map(|rt| &mut rt.pipelines),
    build: |env, rt, hr| build_rt_pipelines(env, &rt.root_sig, hr),
};

// World-Shader runtime hot-swap (RenderBackend::update_world_shader)

// cn-debug-only runtime-mutation surface; dead from the FFI lib crate's roots,
// live in the concinnity binary. See the note on the analogous block in
// [directx/particle.rs].
impl DxContext {
    // Rebuild bucket 0's main and pre-pass PSOs from the world default Shader, or
    // install `prepared`. Built first, swapped only on success.
    pub(in crate::directx) fn update_default_world_shader(
        &mut self,
        programs: &concinnity_engine::components::ShaderPrograms,
        prepared: Option<BucketPsos>,
    ) -> RenderResult<()> {
        let new = replace_bucket(
            0,
            self.cull.main_prepass_pso.is_some(),
            prepared,
            |p: &BucketPsos| p.prepass.is_some(),
            || {
                let engine = &self.cull.bindless_main_shaders;
                self.build_world_main_pso(Some(programs), engine, self.hot_reload.enabled)
            },
        )?;
        // Drain the GPU before the swap releases the displaced PSOs: a command
        // list does not keep one alive, and the debug reload drive does not
        // wait for us.
        self.wait_idle();
        self.cull.main_bindless_pso = Some(new.main);
        self.cull.main_prepass_pso = new.prepass;
        self.world_shader = Some(programs.clone());
        self.invalidate_wireframe_pipelines();
        Ok(())
    }

    // Bucket 0's PSOs: the world default Shader's programs, else
    // `engine_default`, from the sources `hot_reload` selects. Errors when the
    // GPU-driven pass is not live, or the rebuild would drop the live pre-pass.
    pub(super) fn build_world_main_pso(
        &self,
        world: Option<&concinnity_engine::components::ShaderPrograms>,
        engine_default: &BindlessMainShaders,
        hot_reload: bool,
    ) -> RenderResult<BucketPsos> {
        let targets = self
            .world_pso_targets()
            .ok_or_else(|| RenderError::Other("the GPU-driven main pass is not live".into()))?;
        let psos = build_bucket_pipeline(
            &self.hw.device,
            self.hw.info_queue.as_ref(),
            BucketPipelineTargets {
                root_sigs: &targets.root_sigs,
                msaa_samples: self.targets.hdr.msaa_samples,
                engine_default,
                hot_reload,
            },
            0,
            &BucketSource {
                programs: world,
                deferred: false,
                variant: SurfaceVariant::Plain,
            },
        )?;
        check_rebuild(
            0,
            self.cull.main_prepass_pso.is_some(),
            psos.prepass.is_some(),
        )?;
        Ok(psos)
    }
}

impl ShaderReloadHost for DxContext {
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
