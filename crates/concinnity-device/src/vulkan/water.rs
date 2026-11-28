//! `WaterSurface`: one producer of the engine's transparent pass on the Vulkan
//! backend (`transparent.rs` owns the pass itself, the scene snapshot, the
//! shared descriptor / pipeline layouts and the combined back-to-front draw
//! order; `glass.rs` is the other producer). Each surface is a flat tessellated
//! XZ grid built once at init and displaced per frame by the vertex stage's
//! Gerstner sum; the fragment refracts the pass's scene snapshot, tints and foams
//! it by the water-column thickness the main depth gives, and mixes a reflection
//! over it by a Schlick Fresnel term (see shaders/water.hlsl, the single source
//! all three backends compile).
//!
//! Same uniform layouts, back-to-front ordering and manual depth-occlusion test
//! as the DirectX and Metal hosts.

use concinnity_engine::environment::planet::Rebase;
use concinnity_engine::environment::water::WaterBody;
use concinnity_engine::render::backend::PlanetReshape;
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::environment::water::frame::WaterMotion;
use concinnity_engine::render::shader::programs::ShaderProgram;
use concinnity_engine::render::transparent::producer::TraceBuild;

use crate::vulkan::builtin_shaders::CompileProgram;
use crate::vulkan::context::VkContext;
use crate::vulkan::pipeline_env::VkPipelineEnv;
use crate::vulkan::transparent::{
    ProducerCtx, ProducerPipelines, RecordUpload, ShapePipelines, TransparentLayouts,
    TransparentProducer, TransparentRecord, TransparentResources, TransparentVertexInput,
    create_transparent_pipeline, upload_record,
};

// The programs one water shape draws with: a rectangle's, or a planet sea's.
struct WaterPrograms {
    vert: &'static ShaderProgram,
    frag: &'static ShaderProgram,
    frag_rt: &'static ShaderProgram,
    frag_rt_textured: &'static ShaderProgram,
}

const RECTANGLE: WaterPrograms = WaterPrograms {
    vert: &super::builtin_shaders::WATER_VERT,
    frag: &super::builtin_shaders::WATER_FRAG,
    frag_rt: &super::builtin_shaders::WATER_FRAG_RT,
    frag_rt_textured: &super::builtin_shaders::WATER_FRAG_RT_TEXTURED,
};

const SEA: WaterPrograms = WaterPrograms {
    vert: &super::builtin_shaders::WATER_SEA_VERT,
    frag: &super::builtin_shaders::WATER_SEA_FRAG,
    frag_rt: &super::builtin_shaders::WATER_SEA_FRAG_RT,
    frag_rt_textured: &super::builtin_shaders::WATER_SEA_FRAG_RT_TEXTURED,
};

// A planet sea lit from its own sky, where it reaches.
const SEA_DAYLIGHT: WaterPrograms = WaterPrograms {
    vert: &super::builtin_shaders::WATER_SEA_VERT,
    frag: &super::builtin_shaders::WATER_SEA_DAYLIGHT_FRAG,
    frag_rt: &super::builtin_shaders::WATER_SEA_DAYLIGHT_FRAG_RT,
    frag_rt_textured: &super::builtin_shaders::WATER_SEA_DAYLIGHT_FRAG_RT_TEXTURED,
};

// Compile a shape's vertex + fragment shaders, injecting the MSAA define so
// the depth sampler type matches the main-depth resource's sample count.
fn compile_water_shaders(
    programs: &WaterPrograms,
    hot_reload: bool,
    msaa: bool,
) -> RenderResult<(Vec<u8>, Vec<u8>)> {
    let vert = programs.vert.compile(hot_reload)?;
    let frag = programs.frag.at(msaa).compile(hot_reload)?;
    Ok((vert, frag))
}

// SPIR-V blobs for a shape's ray-traced water pipelines: its vertex stage (the
// same one the base pass uses -- the trace is entirely in the fragment), the
// flat fragment, and the textured fragment (`None` when the bindless pool is
// absent).
struct WaterRtShaders {
    vs: Vec<u8>,
    flat_fs: Vec<u8>,
    textured_fs: Option<Vec<u8>>,
}

// Compile a shape's vertex shader + its ray-traced fragment (flat, plus the
// textured variant when `textured`). dxc emits `SPV_KHR_ray_query` for the
// traversal, which the device already advertises wherever these pipelines are
// built.
fn compile_water_rt_shaders(
    programs: &WaterPrograms,
    hot_reload: bool,
    msaa: bool,
    textured: bool,
) -> RenderResult<WaterRtShaders> {
    let vs = programs.vert.compile(hot_reload)?;
    let flat_fs = programs.frag_rt.at(msaa).compile(hot_reload)?;
    let textured_fs = if textured {
        Some(programs.frag_rt_textured.at(msaa).compile(hot_reload)?)
    } else {
        None
    };
    Ok(WaterRtShaders {
        vs,
        flat_fs,
        textured_fs,
    })
}

// Upload one surface's tessellated grid VB + IB and its per-frame `WaterParams`
// UBOs, then allocate + write the surface's descriptor sets.
fn build_surface_record(
    ctx: &ProducerCtx<'_>,
    body: &WaterBody,
    planar_slot: Option<usize>,
) -> RenderResult<(TransparentRecord, WaterMotion)> {
    let surface = &body.surface;
    let (vertices, indices) = body.mesh().map_err(RenderError::Other)?;
    let motion = WaterMotion::new(body, planar_slot.is_some());
    let record = upload_record(
        &ctx.gpu(),
        ctx.record_descriptors(planar_slot),
        RecordUpload {
            vertices: &vertices,
            indices: &indices,
            params: bytemuck::bytes_of(motion.params()),
            visible: surface.visible,
            center: body.sort_center(),
            planar_slot,
        },
    )?;
    Ok((record, motion))
}

// How each water shape's trace variants build: the rectangle's, and a planet
// sea's pair when a surface is one.
#[derive(Clone, Copy)]
pub(in crate::vulkan) struct WaterTraces {
    rectangle: TraceBuild,
    sea: Option<[TraceBuild; 2]>,
}

impl WaterTraces {
    // Exactly the variants `live` built.
    pub(in crate::vulkan) fn matching(live: &ProducerPipelines) -> Self {
        let traced = |shape: &ShapePipelines| TraceBuild::matching(shape.flat_rt.is_some());
        Self {
            rectangle: traced(&live.shape),
            sea: live.sea.as_ref().map(|pair| pair.each_ref().map(traced)),
        }
    }
}

// Build the water pipelines and one record per surface. The RT pair is built
// whenever RT layouts exist, so a live toggle needs no rebuild.
pub(in crate::vulkan) fn build_water_producer(
    ctx: ProducerCtx<'_>,
    surfaces: &[WaterBody],
    // Per-surface planar resolve slot (aligned with `surfaces`); `None` surfaces
    // keep the probe/sky reflection. From `assign_planar_slots`.
    planar_slots: &[Option<usize>],
) -> RenderResult<TransparentProducer> {
    let trace = if ctx.layouts.rt_flat.is_some() {
        TraceBuild::Try
    } else {
        TraceBuild::Skip
    };
    let traces = WaterTraces {
        rectangle: trace,
        sea: surfaces
            .iter()
            .any(|b| b.sea.is_some())
            .then_some([trace; 2]),
    };
    let pipelines = build_water_pipelines(ctx.env, ctx.layouts, traces, ctx.hot_reload)?;

    let mut records = Vec::with_capacity(surfaces.len());
    let mut water = Vec::with_capacity(surfaces.len());
    for (i, surface) in surfaces.iter().enumerate() {
        let planar_slot = planar_slots.get(i).copied().flatten();
        let (record, motion) = build_surface_record(&ctx, surface, planar_slot)?;
        records.push(record);
        water.push(motion);
    }

    Ok(TransparentProducer {
        pipelines,
        records,
        water,
    })
}

// The water pipelines over the pass's layouts: the rectangle's, and a planet
// sea's pair when `traces` asks for it, each traced as `traces` says, from
// the sources `hot_reload` selects. Init and a shader reload both build
// through it.
pub(in crate::vulkan) fn build_water_pipelines(
    env: &VkPipelineEnv,
    layouts: TransparentLayouts,
    traces: WaterTraces,
    hot_reload: bool,
) -> RenderResult<ProducerPipelines> {
    let shape = |programs, trace| build_shape_pipelines(env, layouts, programs, trace, hot_reload);
    Ok(ProducerPipelines {
        shape: shape(&RECTANGLE, traces.rectangle)?,
        reflection_flat: None,
        reflection_textured: None,
        sea: traces
            .sea
            .map(|[lean, daylight]| -> RenderResult<_> {
                Ok([shape(&SEA, lean)?, shape(&SEA_DAYLIGHT, daylight)?])
            })
            .transpose()?,
    })
}

// One shape's pipelines: the base, and the RT pair as `trace` asks when the
// pass has RT layouts. The textured trace is built only with the textured
// layout.
fn build_shape_pipelines(
    env: &VkPipelineEnv,
    layouts: TransparentLayouts,
    programs: &WaterPrograms,
    trace: TraceBuild,
    hot_reload: bool,
) -> RenderResult<ShapePipelines> {
    let device = &env.device;
    let (vert_spv, frag_spv) = compile_water_shaders(programs, hot_reload, env.msaa())?;
    let base = create_transparent_pipeline(
        device,
        layouts.layout,
        &vert_spv,
        &frag_spv,
        TransparentVertexInput::Position,
    )?;
    let traced = match layouts.rt_flat {
        Some(flat_layout) => trace.run("water RT pipelines", || {
            let shaders = compile_water_rt_shaders(
                programs,
                hot_reload,
                env.msaa(),
                layouts.rt_textured.is_some(),
            )?;
            let flat = create_transparent_pipeline(
                device,
                flat_layout,
                &shaders.vs,
                &shaders.flat_fs,
                TransparentVertexInput::Position,
            )?;
            let textured = match (layouts.rt_textured, &shaders.textured_fs) {
                (Some(layout), Some(fs)) => Some(create_transparent_pipeline(
                    device,
                    layout,
                    &shaders.vs,
                    fs,
                    TransparentVertexInput::Position,
                )?),
                _ => None,
            };
            Ok((flat, textured))
        })?,
        None => None,
    };
    let (flat_rt, textured_rt) = match traced {
        Some((flat, textured)) => (Some(flat), textured),
        None => (None, None),
    };
    Ok(ShapePipelines {
        base,
        flat_rt,
        textured_rt,
    })
}

impl VkContext {
    // Carry the water surfaces and the wake into the frame the world moved
    // to.
    pub(in crate::vulkan) fn rebase_transparent_water(&mut self, rebase: &Rebase) {
        if let Some(water) = self
            .transparent
            .as_mut()
            .and_then(TransparentResources::water_mut)
        {
            water.rebase_water(rebase);
        }
        self.wake.rebase(rebase);
    }

    // Advance the wake to this frame when a sea runs one and the `WaterSim`
    // node runs this frame (`simulated`), so the node and the draws read the
    // same frame of it; otherwise the draws read no wake.
    pub(in crate::vulkan) fn prepare_water_wake(
        &mut self,
        camera: [f32; 3],
        time: f64,
        simulated: bool,
        stirs: &[concinnity_engine::environment::water::stir::WaterStir],
    ) {
        let wakes = simulated
            && self
                .water_sim
                .as_ref()
                .is_some_and(super::water_sim::OceanSim::wakes);
        let sea = self
            .transparent
            .as_ref()
            .and_then(TransparentResources::water)
            .and_then(|w| w.sea_datum(camera));
        self.wake
            .prepare(sea.filter(|_| wakes), camera, time, stirs);
    }

    // Write each visible water surface's params, advanced to `time` seconds
    // into the world, into frame slot `frame_idx`'s copy, ahead of this frame's
    // `encode_transparent`.
    pub(in crate::vulkan) fn advance_transparent_water(
        &self,
        frame_idx: usize,
        time: f64,
        camera: [f32; 3],
    ) {
        if let Some(water) = self
            .transparent
            .as_ref()
            .and_then(TransparentResources::water)
        {
            let wake = self.wake.draw();
            let trace = self
                .rt_reflections
                .as_ref()
                .is_some_and(|rt| rt.settings.water_trace);
            water.advance_water(frame_idx, time, camera, &wake, trace);
        }
    }

    // The longest simulated wave when a visible surface samples a simulated
    // ocean, so `WaterSim` has a reader this frame.
    pub(in crate::vulkan) fn water_sim_wave(&self) -> Option<f32> {
        self.water_sim
            .as_ref()
            .and_then(super::water_sim::OceanSim::longest_wave)
            .filter(|_| {
                self.transparent
                    .as_ref()
                    .and_then(TransparentResources::water)
                    .is_some_and(TransparentProducer::samples_ocean)
            })
    }
}

impl PlanetReshape for VkContext {
    // Bring the planet's sea, grass and ground's far field to its reshaped
    // `shape`.
    fn reshape_planet(&mut self, shape: &concinnity_engine::environment::planet::PlanetShape) {
        let water = self
            .transparent
            .as_mut()
            .and_then(TransparentResources::water_mut)
            .map(|w| w.water.iter_mut())
            .into_iter()
            .flatten();
        concinnity_engine::render::environment::reshape::reshape_planet(
            shape,
            water,
            self.grass.as_mut().map(|g| &mut g.field),
            self.canopy_field.as_mut(),
        );
    }
}

#[cfg(test)]
mod tests {
    // The `WaterParams` / `WaterWaveGpu` layout tests live with the structs in
    // `concinnity_engine::render::uniforms`, and are checked against the compiled shader
    // by `shader_layout`.

    // Compile the water vertex + fragment shaders (both MSAA variants) so a
    // regression fails the suite without a GPU.
    #[test]
    fn water_shaders_compile() {
        concinnity_shader::require_dxc!();
        for programs in [&super::RECTANGLE, &super::SEA, &super::SEA_DAYLIGHT] {
            super::compile_water_shaders(programs, false, true).expect("water compiles (msaa)");
            super::compile_water_shaders(programs, false, false).expect("water compiles");
        }
    }

    // Compile the ray-traced water shaders (both MSAA variants, both flat +
    // textured) so a regression in water.hlsl's `WATER_RT` arm (the shared
    // `{RT_TRACE}` traversal + the probe `{PROBE_COMMON}` injection + the
    // `RT_TEXTURED` split) fails the suite without a GPU.
    #[test]
    fn water_rt_shaders_compile() {
        concinnity_shader::require_dxc!();
        for (programs, msaa) in [
            (&super::RECTANGLE, true),
            (&super::RECTANGLE, false),
            (&super::SEA, true),
            (&super::SEA, false),
            (&super::SEA_DAYLIGHT, true),
            (&super::SEA_DAYLIGHT, false),
        ] {
            let shaders = super::compile_water_rt_shaders(programs, false, msaa, true)
                .expect("water rt shaders compile");
            assert!(crate::vulkan::pipeline::is_spirv(&shaders.vs));
            assert!(crate::vulkan::pipeline::is_spirv(&shaders.flat_fs));
            assert!(
                shaders.textured_fs.is_some(),
                "a textured layout builds the textured variant"
            );
        }
        // Without one, only the flat variant builds.
        let flat_only = super::compile_water_rt_shaders(&super::RECTANGLE, false, false, false)
            .expect("water rt flat compiles");
        assert!(flat_only.textured_fs.is_none());
    }
}
