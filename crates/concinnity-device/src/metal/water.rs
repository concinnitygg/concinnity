//! Water is a producer for the engine's transparent pass (`PassId::Transparent`:
//! after `SsrResolve`, before `TaaResolve` / Upscale). It contributes one
//! `TransparentDraw` per `WaterSurface`; the shared `encode_transparent`
//! encoder owns the render pass, the scene snapshot, and back-to-front sorting.
//!
//! For each surface the vertex shader displaces a flat tessellated quad by a sum
//! of Gerstner waves; the fragment shader composites:
//!   * Refraction: sample the pre-transparent scene snapshot at a
//!     normal-perturbed screen UV.
//!   * Tint: shallow to deep color mix by water-column thickness derived from
//!     the difference between the main depth and the water surface depth.
//!   * Foam: a soft mask where the seabed is just below the surface.
//!   * Reflection: the sharp planar reflection where the surface has one, else
//!     the box-projected reflection-probe set, else the IBL prefilter cubemap,
//!     else a hand-tuned sky gradient.
//!   * Fresnel: Schlick-power mix of refraction-tinted vs. reflected color.
//!
//! Output blends with `SRC_ALPHA` / `ONE_MINUS_SRC_ALPHA` into `scene_pre_taa`.
//!
//! The shaders are the shared `shaders/water.hlsl`, the single source all three
//! backends compile; the pipeline state matches the glass panes exactly, because
//! the same transparent encoder feeds both.
//!
//! Refraction samples `targets.hdr.transparent_scene_copy` (the snapshot the
//! transparent encoder blits from the current scene-pre-taa before drawing) so
//! water renders correctly whether or not SSR produced a distinct scene texture
//! (with SSR off, scene-pre-taa aliases `hdr_resolve`, and sampling it directly
//! would be reading the attachment being written).

#![deny(unsafe_op_in_unsafe_fn)]

use concinnity_core::math::SaturatingFrom;
use concinnity_engine::environment::planet::Rebase;
use concinnity_engine::environment::water::WaterBody;
use concinnity_engine::environment::water::stir::WaterStir;
use concinnity_engine::gfx::mesh_payload::Vertex;
use concinnity_engine::render::backend::PlanetReshape;
use concinnity_engine::render::backend::error::{RenderError, RenderResult};
use concinnity_engine::render::environment::water::frame::WaterMotion;
use concinnity_engine::render::environment::water::sea::sky_split;
use concinnity_engine::render::planar_reflection::PlanarFramePlan;
use concinnity_engine::render::transparent;
use concinnity_engine::render::uniforms::{TransparentView, WaterParams};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice, MTLRenderPipelineState, MTLResourceOptions};

use super::builtin_shaders;
use super::context::{MtlContext, WaterState};
use super::error::allocation_failed;
use super::glass::build_transparent_pipeline_stages;
use super::transparent::{DrawParams, DrawSlice, TransparentDraw};

// Per-surface GPU state: a static tessellated grid VB + IB, and the motion its
// params take each frame.
pub(in crate::metal) struct WaterSurfaceRecord {
    pub(in crate::metal) vertex_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(in crate::metal) index_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub(in crate::metal) index_count: u32,
    pub(in crate::metal) motion: WaterMotion,
    pub(in crate::metal) visible: bool,
    // World-space center, for the back-to-front camera-distance sort.
    pub(in crate::metal) center: [f32; 3],
    // Planar reflection slot this surface samples (index into the
    // `PlanarReflectionSet`). `None` when the world has no planar set or this
    // surface's plane overflowed the budget; the shader then keeps the probe/sky
    // path. Assigned at init by `assign_planar_slots`.
    pub(in crate::metal) planar_slot: Option<usize>,
}

// Build a [`WaterSurfaceRecord`] for one resolved `WaterSurface`: its grid
// (`WaterBody::mesh`) uploads once; per-frame uniforms (the view, and the
// params advanced to the frame's time and camera) come in through the encoder.
pub(in crate::metal) fn build_water_surface_record(
    device: &ProtocolObject<dyn MTLDevice>,
    body: &WaterBody,
) -> RenderResult<WaterSurfaceRecord> {
    let surface = &body.surface;
    // A grid the core geometry refuses (too many vertices for a u16 index) is a
    // world-authoring limit, not a device failure.
    let (packed, idxs) = body.mesh().map_err(RenderError::Other)?;
    let vb_bytes = packed.len() * size_of::<Vertex>();
    let ib_bytes = idxs.len() * size_of::<u16>();

    // SAFETY: the pointer and length describe the live `packed` allocation, and Metal copies those
    // bytes into the new buffer before the call returns.
    let vb = unsafe {
        let ptr = std::ptr::NonNull::new(packed.as_ptr() as *mut _).ok_or_else(|| {
            RenderError::Other("water vertex buffer: source pointer is null".into())
        })?;
        device
            .newBufferWithBytes_length_options(ptr, vb_bytes, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| allocation_failed("the water vertex buffer"))?
    };
    // SAFETY: the pointer and length describe the live `idxs` allocation, and Metal copies those
    // bytes into the new buffer before the call returns.
    let ib = unsafe {
        let ptr = std::ptr::NonNull::new(idxs.as_ptr() as *mut _).ok_or_else(|| {
            RenderError::Other("water index buffer: source pointer is null".into())
        })?;
        device
            .newBufferWithBytes_length_options(ptr, ib_bytes, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| allocation_failed("the water index buffer"))?
    };

    Ok(WaterSurfaceRecord {
        vertex_buffer: vb,
        index_buffer: ib,
        index_count: u32::saturating_from(idxs.len()),
        motion: WaterMotion::new(body, false),
        visible: surface.visible,
        center: body.sort_center(),
        // Patched after `assign_planar_slots` runs over all reflectors in init.
        planar_slot: None,
    })
}

// The water pipelines: the rectangle's base, its flat and textured traces where
// the device traces, and a planet sea's when a surface is one. The textured
// trace samples the reflected hit's maps from the bindless pool (buffer 10).
pub(in crate::metal) struct WaterPipelines {
    base: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    rt: Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
    rt_textured: Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
    sea: Option<SeaPipelines>,
}

impl WaterPipelines {
    // Whether the traced variants were built.
    pub(in crate::metal) fn traces(&self) -> bool {
        self.rt.is_some()
    }

    // Whether a planet sea's pipelines were built.
    pub(in crate::metal) fn has_sea(&self) -> bool {
        self.sea.is_some()
    }
}

// A planet sea's pipelines, without and with the planet's own sky.
pub(in crate::metal) struct SeaPipelines {
    pipeline: [Retained<ProtocolObject<dyn MTLRenderPipelineState>>; 2],
    pipeline_rt: Option<[Retained<ProtocolObject<dyn MTLRenderPipelineState>>; 2]>,
    pipeline_rt_textured: Option<[Retained<ProtocolObject<dyn MTLRenderPipelineState>>; 2]>,
}

// The water pipelines, the traced variants only when `trace` and the sea's
// only when `sea`, from the sources `hot_reload` selects. Init and a shader
// reload both build through it.
pub(in crate::metal) fn build_water_pipelines(
    device: &ProtocolObject<dyn MTLDevice>,
    trace: bool,
    sea: bool,
    hot_reload: bool,
) -> RenderResult<WaterPipelines> {
    let rectangle =
        |frag| build_water_pipeline_with(device, hot_reload, &builtin_shaders::WATER_VERT, frag);
    let (rt, rt_textured) = if trace {
        (
            Some(rectangle(&builtin_shaders::WATER_FRAG_RT)?),
            Some(rectangle(&builtin_shaders::WATER_FRAG_RT_TEXTURED)?),
        )
    } else {
        (None, None)
    };
    Ok(WaterPipelines {
        base: rectangle(&builtin_shaders::WATER_FRAG)?,
        rt,
        rt_textured,
        sea: sea
            .then(|| build_sea_pipelines(device, trace, hot_reload))
            .transpose()?,
    })
}

// A planet sea's pipelines, the traced pairs only when `trace`.
fn build_sea_pipelines(
    device: &ProtocolObject<dyn MTLDevice>,
    trace: bool,
    hot_reload: bool,
) -> RenderResult<SeaPipelines> {
    let vert = &builtin_shaders::WATER_SEA_VERT;
    let build = |frag| build_water_pipeline_with(device, hot_reload, vert, frag);
    let pair = |lean, daylight| -> RenderResult<[_; 2]> { Ok([build(lean)?, build(daylight)?]) };
    let (pipeline_rt, pipeline_rt_textured) = if trace {
        (
            Some(pair(
                &builtin_shaders::WATER_SEA_FRAG_RT,
                &builtin_shaders::WATER_SEA_DAYLIGHT_FRAG_RT,
            )?),
            Some(pair(
                &builtin_shaders::WATER_SEA_FRAG_RT_TEXTURED,
                &builtin_shaders::WATER_SEA_DAYLIGHT_FRAG_RT_TEXTURED,
            )?),
        )
    } else {
        (None, None)
    };
    Ok(SeaPipelines {
        pipeline: pair(
            &builtin_shaders::WATER_SEA_FRAG,
            &builtin_shaders::WATER_SEA_DAYLIGHT_FRAG,
        )?,
        pipeline_rt,
        pipeline_rt_textured,
    })
}

impl WaterState {
    pub(in crate::metal) fn pipeline(
        &self,
    ) -> Option<&Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
        self.pipelines.as_ref().map(|p| &p.base)
    }

    pub(in crate::metal) fn pipeline_rt(
        &self,
    ) -> Option<&Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
        self.pipelines.as_ref()?.rt.as_ref()
    }

    pub(in crate::metal) fn pipeline_rt_textured(
        &self,
    ) -> Option<&Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
        self.pipelines.as_ref()?.rt_textured.as_ref()
    }

    pub(in crate::metal) fn sea(&self) -> Option<&SeaPipelines> {
        self.pipelines.as_ref()?.sea.as_ref()
    }
}

impl SeaPipelines {
    // Whether the sea's traced pairs were built.
    pub(in crate::metal) fn traces(&self) -> bool {
        self.pipeline_rt.is_some()
    }
}

impl MtlContext {
    // True when a visible water surface holds a planar slot, so the mirror
    // re-render has a consumer this frame even while the trace is live. Water
    // takes the mirror over its own trace (see `water.hlsl`), so this is what
    // the planar gate reads; glass is deliberately not counted.
    pub(in crate::metal) fn water_planar_slot_live(&self) -> bool {
        self.water
            .surfaces
            .iter()
            .any(|s| s.visible && s.planar_slot.is_some())
    }

    // Carry the water surfaces and the wake into the frame the world moved
    // to.
    pub(in crate::metal) fn rebase_water(&mut self, rebase: &Rebase) {
        for surface in &mut self.water.surfaces {
            surface.motion.rebase(rebase);
        }
        self.water.wake.rebase(rebase);
    }

    // Advance the wake to this frame when a sea runs one and the `WaterSim`
    // node runs this frame (`simulated`), so the node and the draws read the
    // same frame of it; otherwise the draws read no wake.
    pub(in crate::metal) fn prepare_water_wake(
        &mut self,
        camera: [f32; 3],
        time: f64,
        simulated: bool,
        stirs: &[WaterStir],
    ) {
        let wakes = simulated
            && self
                .water
                .ocean
                .as_ref()
                .is_some_and(super::water_sim::OceanSim::wakes);
        let sea = self
            .water
            .surfaces
            .iter()
            .find_map(|s| s.motion.sea_datum(camera));
        self.water
            .wake
            .prepare(sea.filter(|_| wakes), camera, time, stirs);
    }

    // The longest simulated wave when a visible surface samples a simulated
    // ocean, so `WaterSim` has a reader this frame.
    pub(in crate::metal) fn water_sim_wave(&self) -> Option<f32> {
        self.water
            .ocean
            .as_ref()
            .and_then(super::water_sim::OceanSim::longest_wave)
            .filter(|_| {
                self.water
                    .surfaces
                    .iter()
                    .any(|s| s.visible && s.motion.body().ocean.is_some())
            })
    }

    // One `TransparentDraw` per visible water surface, binding the scene
    // snapshot at texture(0) and depth at texture(1), so water renders with SSR
    // off.
    pub(in crate::metal) fn collect_water_transparent_draws(
        &self,
        view: &TransparentView,
        // Seconds since the world started, which the waves and ripples are
        // advanced to.
        time: f64,
        bindless: bool,
        mirrors: &PlanarFramePlan,
        out: &mut Vec<TransparentDraw>,
    ) {
        // Textured RT trace with bindless, flat RT trace without, probe cube
        // with RT off. This picks the fragment; a surface with a planar slot
        // still samples its mirror.
        let rt_on = self.water_rt_live();
        fn pick_for<T>(
            rt_on: bool,
            bindless: bool,
        ) -> impl Fn(Option<T>, Option<T>, Option<T>) -> Option<T> {
            move |base, rt, rt_textured| match (rt_on && bindless, rt_textured, rt_on, rt) {
                (true, Some(p), _, _) | (_, _, true, Some(p)) => Some(p),
                _ => base,
            }
        }
        let pick = pick_for(rt_on, bindless);
        let Some(rectangle) = pick(
            self.water.pipeline(),
            self.water.pipeline_rt(),
            self.water.pipeline_rt_textured(),
        ) else {
            return;
        };
        let sea = self.water.sea().and_then(|s| {
            pick_for(rt_on, bindless)(
                Some(&s.pipeline),
                s.pipeline_rt.as_ref(),
                s.pipeline_rt_textured.as_ref(),
            )
        });
        // A sea draws its inner rings, which a planet's own sky cannot reach,
        // without the sky's code, and the rest with it.
        let sky_split = |surface: &WaterSurfaceRecord| {
            surface
                .motion
                .body()
                .sea
                .as_ref()
                .map(|sea| sky_split(sea, &view.daylight))
        };
        let cam = view.camera_pos;
        let planar_set = self.planar_reflection.as_ref();
        for surface in &self.water.surfaces {
            if !surface.visible {
                continue;
            }
            let pipelines = match (surface.motion.body().sea.is_some(), sea) {
                (false, _) => [rectangle, rectangle],
                (true, Some([lean, daylight])) => [lean, daylight],
                (true, None) => continue,
            };
            // Everything but the motion and the planar and trace flags below is
            // asset-side-static.
            let wake = self.water.wake.draw();
            let mut params = surface
                .motion
                .params_with_wake(time, [cam[0], cam[1], cam[2]], &wake);
            let mut planar = None;
            // Select the sharp planar reflection when this frame rendered the
            // surface's slot; bind that slot's resolve at the planar slot. Both
            // fragments honor the flag, so this outranks the trace as well.
            // Otherwise the shader keeps the trace / probe / sky path.
            if mirrors.samples_mirror(surface.planar_slot)
                && let Some(targets) = surface
                    .planar_slot
                    .and_then(|s| planar_set.and_then(|set| set.targets.get(s)))
            {
                params.planar = WaterParams::planar_lane(surface.motion.params().roughness, true);
                planar = Some(targets.resolve.clone());
            }
            params.set_trace(rt_on);
            let c = surface.center;
            let sort_distance = transparent::sort_distance(c, [cam[0], cam[1], cam[2]]);
            // The outer rings first, then the inner ones over them: the nearer
            // water draws over the farther.
            let [lean, daylight] = sky_split(surface).unwrap_or([0..surface.index_count, 0..0]);
            let slice =
                |range: core::ops::Range<u32>,
                 pipeline: &Retained<ProtocolObject<dyn MTLRenderPipelineState>>| {
                    DrawSlice {
                        pipeline: pipeline.clone(),
                        index_count: range.end - range.start,
                        index_offset_bytes: range.start as usize * size_of::<u16>(),
                    }
                };
            let (first, then) = match (daylight.is_empty(), lean.is_empty()) {
                (false, false) => (
                    slice(daylight, pipelines[1]),
                    Some(slice(lean, pipelines[0])),
                ),
                (false, true) => (slice(daylight, pipelines[1]), None),
                _ => (slice(lean, pipelines[0]), None),
            };
            out.push(TransparentDraw {
                pipeline: first.pipeline,
                reflection_pipeline: None,
                vertex_buffer: surface.vertex_buffer.clone(),
                index_buffer: surface.index_buffer.clone(),
                index_count: first.index_count,
                index_type: objc2_metal::MTLIndexType::UInt16,
                index_offset_bytes: first.index_offset_bytes,
                base_vertex: 0,
                params: DrawParams::Water(params),
                planar,
                sort_distance,
                then,
            });
        }
    }
}

// The water pipelines, whose stages come from the single-source `water.hlsl`.
// Each fragment variant declares only the resources it binds, so each is its own
// metallib while the vertex is compiled once for all of them.
fn build_water_pipeline_with(
    device: &ProtocolObject<dyn MTLDevice>,
    hot_reload: bool,
    vertex: &builtin_shaders::ShaderProgram,
    fragment: &builtin_shaders::ShaderProgram,
) -> RenderResult<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    let vert_fn = builtin_shaders::entry_function(device, vertex, hot_reload)?;
    let frag_fn = builtin_shaders::entry_function(device, fragment, hot_reload)?;
    build_transparent_pipeline_stages(device, &vert_fn, &frag_fn)
}

impl PlanetReshape for MtlContext {
    // Bring the planet's sea, grass and ground's far field to its reshaped
    // `shape`.
    fn reshape_planet(&mut self, shape: &concinnity_engine::environment::planet::PlanetShape) {
        concinnity_engine::render::environment::reshape::reshape_planet(
            shape,
            self.water.surfaces.iter_mut().map(|s| &mut s.motion),
            self.grass.as_mut().map(|g| &mut g.field),
            self.canopy_field.as_mut(),
        );
    }
}
