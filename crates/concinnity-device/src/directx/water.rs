//! `WaterSurface`: one producer of the engine's transparent pass on the D3D12
//! backend (`transparent.rs` owns the pass itself, the scene snapshot, the shared
//! root signatures and the combined back-to-front draw order; `glass.rs` is the
//! other producer). Each surface is a flat tessellated XZ grid built once at init
//! and displaced per frame by the vertex stage's Gerstner sum; the fragment
//! refracts the pass's scene snapshot, tints and foams it by the water-column
//! thickness the main depth gives, and mixes a reflection over it by a Schlick
//! Fresnel term.
//!
//! The shaders are the shared `shaders/water.hlsl`, compiled through
//! `builtin_shaders`; the ray-traced fragment needs shader model 6.5 for its
//! inline ray query, the base pair 6.0.

use concinnity_engine::environment::water::WaterBody;
use concinnity_engine::render::backend::PlanetReshape;
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::environment::water::frame::WaterMotion;
use concinnity_engine::render::environment::water::host::{OceanFacts, WaterHost};
use concinnity_engine::render::environment::water::wake::WakeHistory;
use concinnity_engine::render::shader::programs::ShaderProgram;
use concinnity_engine::render::transparent::producer::TraceBuild;
use windows::Win32::Graphics::Direct3D12::*;

use super::allocator::DeviceAllocator;
use crate::directx::builtin_shaders;
use crate::directx::builtin_shaders::CompileProgram;
use crate::directx::context::DxContext;
use crate::directx::pipeline_env::DxPipelineEnv;
use crate::directx::transparent::{
    ProducerPipelines, RecordUpload, ShapePsos, TransparentProducer, TransparentResources,
    create_transparent_pso, upload_record,
};

// The programs one water shape draws with: a rectangle's, or a planet sea's.
struct WaterPrograms {
    vert: &'static ShaderProgram,
    frag: &'static ShaderProgram,
    frag_rt: &'static ShaderProgram,
    frag_rt_textured: &'static ShaderProgram,
}

const RECTANGLE: WaterPrograms = WaterPrograms {
    vert: &builtin_shaders::WATER_VERT,
    frag: &builtin_shaders::WATER_FRAG,
    frag_rt: &builtin_shaders::WATER_FRAG_RT,
    frag_rt_textured: &builtin_shaders::WATER_FRAG_RT_TEXTURED,
};

const SEA: WaterPrograms = WaterPrograms {
    vert: &builtin_shaders::WATER_SEA_VERT,
    frag: &builtin_shaders::WATER_SEA_FRAG,
    frag_rt: &builtin_shaders::WATER_SEA_FRAG_RT,
    frag_rt_textured: &builtin_shaders::WATER_SEA_FRAG_RT_TEXTURED,
};

// A planet sea lit from its own sky, where it reaches.
const SEA_DAYLIGHT: WaterPrograms = WaterPrograms {
    vert: &builtin_shaders::WATER_SEA_VERT,
    frag: &builtin_shaders::WATER_SEA_DAYLIGHT_FRAG,
    frag_rt: &builtin_shaders::WATER_SEA_DAYLIGHT_FRAG_RT,
    frag_rt_textured: &builtin_shaders::WATER_SEA_DAYLIGHT_FRAG_RT_TEXTURED,
};

// Compile a shape's vertex + fragment shaders. The fragment comes in an MSAA
// pair, which keeps its depth SRV declaration in sync with the resource's sample
// count; the vertex reads no depth and serves both pipelines. Used at init and
// by shader hot-reload.
fn compile_water_shaders(
    programs: &WaterPrograms,
    msaa_samples: u32,
    hot_reload: bool,
) -> RenderResult<(Vec<u8>, Vec<u8>)> {
    let vs = programs.vert.compile(hot_reload)?;
    let ps = programs.frag.at(msaa_samples > 1).compile(hot_reload)?;
    Ok((vs, ps))
}

// DXIL for the two RT water fragments, plus the vertex stage they share with the
// base pass (both root signatures put the transparent view CBV at b0 and the
// per-record params at b1).
struct WaterRtShaders {
    vs: Vec<u8>,
    flat_ps: Vec<u8>,
    textured_ps: Vec<u8>,
}

// Compile a shape's flat + textured ray-traced fragments (SM 6.5, for the
// inline ray query). Returns an `Err` (which the caller turns into a None RT
// pipeline + the base path) when dxc is unavailable or the shader fails to
// compile.
fn compile_water_rt_shaders(
    programs: &WaterPrograms,
    msaa_samples: u32,
    hot_reload: bool,
) -> RenderResult<WaterRtShaders> {
    let msaa = msaa_samples > 1;
    Ok(WaterRtShaders {
        vs: programs.vert.compile(hot_reload)?,
        flat_ps: programs.frag_rt.at(msaa).compile(hot_reload)?,
        textured_ps: programs.frag_rt_textured.at(msaa).compile(hot_reload)?,
    })
}

// What building the water producer needs from the pass that owns it: the
// allocator, the pipeline environment, the two shared root signatures (the RT
// one is `None` on a non-DXR GPU), and the hot-reload toggle.
#[derive(Clone, Copy)]
pub(in crate::directx) struct WaterBuild<'a> {
    pub alloc: &'a DeviceAllocator,
    pub env: &'a DxPipelineEnv,
    pub root_sig: &'a ID3D12RootSignature,
    pub rt_root_sig: Option<&'a ID3D12RootSignature>,
    pub hot_reload: bool,
}

// How each water shape's trace variants build: the rectangle's, and a planet
// sea's pair when a surface is one.
#[derive(Clone, Copy)]
pub(in crate::directx) struct WaterTraces {
    rectangle: TraceBuild,
    sea: Option<[TraceBuild; 2]>,
}

impl WaterTraces {
    // Exactly the variants `live` built.
    pub(in crate::directx) fn matching(live: &ProducerPipelines) -> Self {
        let traced = |shape: &ShapePsos| TraceBuild::matching(shape.flat_rt.is_some());
        Self {
            rectangle: traced(&live.shape),
            sea: live.sea.as_ref().map(|pair| pair.each_ref().map(traced)),
        }
    }
}

// Build the water pipelines and one record per surface. The RT pair builds
// whenever the RT root signature exists, so a live toggle needs no rebuild.
pub(in crate::directx) fn build_water_producer(
    build: WaterBuild<'_>,
    surfaces: &[WaterBody],
    // Per-surface planar resolve slot (aligned with `surfaces`); `None` surfaces
    // keep the probe/sky reflection. From `assign_planar_slots`.
    planar_slots: &[Option<usize>],
) -> RenderResult<TransparentProducer> {
    let alloc = build.alloc;
    let trace = if build.rt_root_sig.is_some() {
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
    let pipelines = build_water_pipelines(
        build.env,
        build.root_sig,
        build.rt_root_sig,
        traces,
        build.hot_reload,
    )?;

    let mut records = Vec::with_capacity(surfaces.len());
    let mut water = Vec::with_capacity(surfaces.len());
    for (i, body) in surfaces.iter().enumerate() {
        let surface = &body.surface;
        let planar_slot = planar_slots.get(i).copied().flatten();
        let (vertices, indices) = body.mesh().map_err(RenderError::Other)?;
        let motion = WaterMotion::new(body, planar_slot.is_some());
        records.push(upload_record(
            alloc,
            RecordUpload {
                vertices: &vertices,
                indices: &indices,
                params: bytemuck::bytes_of(motion.params()),
                visible: surface.visible,
                center: body.sort_center(),
                planar_slot,
            },
        )?);
        water.push(motion);
    }

    Ok(TransparentProducer {
        pipelines,
        records,
        water,
    })
}

// The water PSOs over the pass's root signatures: the rectangle's, and a planet
// sea's pair when `traces` asks for it, each traced as `traces` says, from the
// sources `hot_reload` selects. Init and a shader reload both build through it.
pub(in crate::directx) fn build_water_pipelines(
    env: &DxPipelineEnv,
    root_sig: &ID3D12RootSignature,
    rt_root_sig: Option<&ID3D12RootSignature>,
    traces: WaterTraces,
    hot_reload: bool,
) -> RenderResult<ProducerPipelines> {
    let shape =
        |programs, trace| build_shape_psos(env, root_sig, rt_root_sig, programs, trace, hot_reload);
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

// One shape's PSOs: the base, and the flat + textured RT pair as `trace` asks
// when the pass has an RT root signature. Both RT PSOs use the base's render
// state.
fn build_shape_psos(
    env: &DxPipelineEnv,
    root_sig: &ID3D12RootSignature,
    rt_root_sig: Option<&ID3D12RootSignature>,
    programs: &WaterPrograms,
    trace: TraceBuild,
    hot_reload: bool,
) -> RenderResult<ShapePsos> {
    let device = &env.device;
    let (vs, ps) = compile_water_shaders(programs, env.msaa_samples, hot_reload)?;
    let base = env.checked(create_transparent_pso(device, root_sig, &vs, &ps))?;
    let traced = match rt_root_sig {
        Some(sig) => trace.run("water RT pipelines", || {
            let shaders = compile_water_rt_shaders(programs, env.msaa_samples, hot_reload)?;
            let pso = |ps: &[u8]| env.checked(create_transparent_pso(device, sig, &shaders.vs, ps));
            Ok((pso(&shaders.flat_ps)?, pso(&shaders.textured_ps)?))
        })?,
        None => None,
    };
    let (flat_rt, textured_rt) = match traced {
        Some((flat, textured)) => (Some(flat), Some(textured)),
        None => (None, None),
    };
    Ok(ShapePsos {
        base,
        flat_rt,
        textured_rt,
    })
}

impl DxContext {
    // Write each visible water surface's params, advanced to `time` seconds
    // into the world, into frame slot `frame_idx`'s copy, ahead of this frame's
    // `encode_transparent`.
    pub(in crate::directx) fn advance_transparent_water(
        &self,
        frame_idx: usize,
        time: f64,
        camera: [f32; 3],
    ) {
        if let Some(t) = &self.transparent {
            let trace = self
                .rt_reflections
                .as_ref()
                .is_some_and(|rt| rt.settings.water_trace);
            t.producers()
                .advance_water(frame_idx, time, camera, &self.wake.draw(), trace);
        }
    }
}

// Every water surface's motion in `transparent`, to move.
fn water_motions(
    transparent: &mut Option<TransparentResources>,
) -> impl Iterator<Item = &mut WaterMotion> {
    transparent
        .iter_mut()
        .flat_map(|t| t.producers_mut().water_motions_mut())
}

impl WaterHost for DxContext {
    fn water_surfaces(&self) -> impl Iterator<Item = (&WaterMotion, bool)> {
        self.transparent
            .iter()
            .flat_map(|t| t.producers().water_surfaces())
    }

    fn water_motions_mut(&mut self) -> impl Iterator<Item = &mut WaterMotion> {
        water_motions(&mut self.transparent)
    }

    fn ocean_facts(&self) -> Option<OceanFacts> {
        self.water_sim.as_ref().map(|o| OceanFacts {
            wakes: o.wakes(),
            longest_wave: o.longest_wave(),
        })
    }

    fn wake_mut(&mut self) -> &mut WakeHistory {
        &mut self.wake
    }
}

impl PlanetReshape for DxContext {
    // Bring the planet's sea, grass and ground's far field to its reshaped
    // `shape`.
    fn reshape_planet(&mut self, shape: &concinnity_engine::environment::planet::PlanetShape) {
        concinnity_engine::render::environment::reshape::reshape_planet(
            shape,
            water_motions(&mut self.transparent),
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

    // The water shaders compile at runtime from the shared single source, so a
    // syntax or register error in either MSAA variant would otherwise surface
    // only as an init failure on a GPU host.
    #[test]
    fn water_shaders_compile() {
        concinnity_shader::require_dxc!();
        for programs in [&super::RECTANGLE, &super::SEA, &super::SEA_DAYLIGHT] {
            for msaa in [1u32, 4] {
                super::compile_water_shaders(programs, msaa, false)
                    .unwrap_or_else(|e| panic!("water shaders (msaa={msaa}) must compile: {e}"));
            }
        }
    }

    // The same for the ray-traced pair, which additionally exercises the shared
    // traversal fragment and the shader model 6.5 the ray query needs.
    #[test]
    fn water_rt_shaders_compile() {
        concinnity_shader::require_dxc!();
        for programs in [&super::RECTANGLE, &super::SEA, &super::SEA_DAYLIGHT] {
            for msaa in [1u32, 4] {
                super::compile_water_rt_shaders(programs, msaa, false)
                    .unwrap_or_else(|e| panic!("water_rt shaders (msaa={msaa}) must compile: {e}"));
            }
        }
    }
}
