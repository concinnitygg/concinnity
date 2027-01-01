//! The frame every backend executes, planned once in the engine: the graph that
//! runs, the camera it runs through, and every CPU-built block a pass binds.
//!
//! A backend reports what it has built ([`ResidentFeatures`]) and what the
//! world holds this frame ([`FrameContent`]); [`FramePlanner::plan`] turns them
//! into a [`FramePlan`], and [`FramePlanner::finish`] closes the frame once the
//! backend has executed it.

mod camera;
mod drive;
mod screen;
mod shadow;
mod temporal;
mod view;

pub use camera::{CameraInputs, FrameCamera, Jitter};
use concinnity_core::math::SaturatingFrom;
pub use drive::{FrameDevice, camera_inputs, drive_frame};
pub use screen::{ScreenBlend, ScreenReads};
use shadow::ShadowDraws;
pub use shadow::{ShadowFrame, ShadowPlan};
pub use temporal::TemporalState;
use view::ViewInputs;
pub use view::ViewPlan;

use crate::components::Relevance;
use crate::environment::planet::Rebase;
use crate::gfx::auto_exposure::{ExposureAdaptation, PreExposure};
use crate::gfx::camera::{camera_to_world, view_ray_scale};
use crate::gfx::frustum::Frustum;
use crate::gfx::projection::focal_px;
use crate::gfx::render_types::clustering_active;
use crate::gfx::render_types::{
    ClusterCamera, ClusterParams, FogFroxelParams, FogParams, ReflectionDenoiseParams,
    ReflectionEnvParams, ReflectionScopeGpu, RtParams, SsaoParams, SsgiParams, SsrParams,
};
use crate::gfx::view_modes::ViewMode;
use crate::render::backend::error::{RenderError, RenderResult};
use crate::render::backend::init::ShadowCadence;
use crate::render::config::ResolvedGraphics;
use crate::render::decal::{DecalSet, DecalView, VisibleDecals};
use crate::render::environment::atmosphere::AtmosphereView;
use crate::render::environment::volumetric_fog::FogSettings;
use crate::render::light::state::LightState;
use crate::render::post::reflection_denoise::{DenoiseCamera, denoise_params};
use crate::render::post::reflection_path::ReflectionPath;
use crate::render::post::rt_reflections::{RtParamsInputs, RtReflectionSettings};
use crate::render::post::ssao::settings::SsaoSettings;
use crate::render::post::ssgi::settings::{SsgiFrame, SsgiSettings};
use crate::render::post::ssr::settings::{SsrParamsInputs, SsrSettings};
use crate::render::post::trace_block::block_offset;
use crate::render::probe::prop::probe_eye;
use crate::render::relevance::{
    Effect, EffectReach, Margins, RelevanceState, SceneReach, shadowed_media,
};
use crate::render::render_graph::PassId;
use crate::render::render_graph::{
    BackendTraits, BuildStatus, CompiledGraph, FeatureGates, FrameContent, FrameFacts,
    FrameGraphInputs, GraphCache, PassDecisions, PassInputs, PlannedFacts, ResidentFeatures,
};
use crate::render::scene_state::SceneView;
use crate::render::shadow::schedule::CascadeCamera;
use crate::render::temporal::model_history::HistoryMode;
use crate::render::temporal::reactive_mask::ReactiveMaskPlan;
use crate::render::temporal::view_history::ViewFrame;
use crate::render::uniforms::probe::ProbeUniforms;
use crate::render::uniforms::{GBufferView, ViewUniforms};
use crate::render::view::ViewSubjects;

/// What the surfaces a frame shades sample, as the backend has bound them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SurfaceInputs {
    /// Mip levels of the bound environment prefilter cube; zero for none.
    pub prefilter_mip_count: f32,
    /// 1.0 when the bound irradiance cube holds the environment's diffuse light.
    pub irradiance: f32,
    /// The surfaces take their indirect bounce from the screen-space trace.
    pub screen_bounce: bool,
    /// Textures in the pool the decals' images are read from.
    pub texture_count: u32,
}

/// The screen-space effects' live settings, each `None` while the effect is
/// not built.
#[derive(Clone, Copy, Debug, Default)]
pub struct EffectInputs {
    /// Ambient occlusion.
    pub ssao: Option<SsaoSettings>,
    /// Screen-space reflections.
    pub ssr: Option<SsrSettings>,
    /// Screen-space global illumination, with where its accumulation stands.
    pub ssgi: Option<(SsgiSettings, SsgiFrame)>,
    /// Ray-traced reflections.
    pub rt: Option<RtReflectionSettings>,
}

/// The screen-space effects' blocks, built once for every pass that binds
/// them.
#[derive(Clone, Copy, Debug, Default)]
pub struct EffectBlocks {
    /// Ambient occlusion.
    pub ssao: Option<SsaoParams>,
    /// Screen-space reflections.
    pub ssr: Option<SsrParams>,
    /// Screen-space global illumination.
    pub ssgi: Option<SsgiParams>,
    /// Ray-traced reflections, while an acceleration structure is live.
    pub rt: Option<RtParams>,
    /// The ray-traced reflections' denoiser, with them.
    pub reflection_denoise: Option<ReflectionDenoiseParams>,
    /// The reflection composite's environment constants.
    pub reflection_env: ReflectionEnvParams,
}

/// What the backend hands the planner for one frame.
pub struct PlanInputs<'a> {
    /// The camera.
    pub camera: CameraInputs,
    /// Seconds since the world started.
    pub elapsed: f32,
    /// The render target's size in pixels.
    pub render_size: [u32; 2],
    /// What the backend has built.
    pub resident: ResidentFeatures,
    /// What the world holds this frame.
    pub content: FrameContent,
    /// The running upscaler's own jitter at [`FramePlanner::jitter_phase`],
    /// when it prescribes one.
    pub upscaler_jitter: Option<[f32; 2]>,
    /// The live light block.
    pub lights: &'a LightState,
    /// The baked reflection probes the clusters bin.
    pub probes: &'a [ProbeUniforms],
    /// The scene's decals; the clusters bin the ones in view.
    pub decals: &'a DecalSet,
    /// The live fog settings.
    pub fog: Option<FogSettings>,
    /// The scale the HDR chain is written at this frame, and the one last
    /// frame's history was written at.
    pub pre_exposure: PreExposure,
    /// The auto-exposure's adaptation, `None` without auto-exposure.
    pub adaptation: Option<&'a ExposureAdaptation>,
    /// What the surfaces sample.
    pub surface: SurfaceInputs,
    /// The screen-space effects' settings.
    pub effects: EffectInputs,
}

/// The fog's two blocks, laid along the un-jittered view.
#[derive(Clone, Copy, Debug)]
pub struct FogBlocks {
    /// The volume integration and the fragment's reconstruction.
    pub params: FogParams,
    /// The froxel grid.
    pub froxel: FogFroxelParams,
}

/// One frame, as every backend executes it.
pub struct FramePlan {
    /// The compiled graph.
    pub graph: CompiledGraph,
    /// The inputs `graph` was built from.
    pub inputs: FrameGraphInputs,
    /// Which passes run, and why.
    pub passes: PassDecisions,
    /// The camera.
    pub camera: FrameCamera,
    /// The camera's world position.
    pub cam_pos: [f32; 3],
    /// Seconds since the world started.
    pub elapsed: f32,
    /// A pass reprojects through the pre-pass's motion this frame.
    pub motion_read: bool,
    /// The main view block.
    pub view: ViewUniforms,
    /// The main camera's cluster grid.
    pub cluster: ClusterParams,
    /// Local lights, probes or decals are binned this frame.
    pub clustered: bool,
    /// The fog's blocks, when fog contributes.
    pub fog: Option<FogBlocks>,
    /// The G-buffer pre-pass's view block.
    pub gbuffer_view: GBufferView,
    /// The view the atmosphere draws the sky and haze from.
    pub atmosphere: AtmosphereView,
    /// The cull records to pack and how they treat the model history, or
    /// `None` on a frame the cull does not run.
    pub records: Option<HistoryMode>,
    /// How the reactive mask is written and read.
    pub reactive: ReactiveMaskPlan,
    /// The screen-space effects' blocks.
    pub effects: EffectBlocks,
    pyramid: bool,
}

/// The policy state a frame is planned from, carried from frame to frame.
pub struct FramePlanner {
    /// The runtime-switched passes the settings and the last apply leave on.
    pub gates: FeatureGates,
    /// The shadow schedules.
    pub shadow: ShadowPlan,
    /// What the camera sees.
    pub view: ViewPlan,
    /// The decals the frame's views stamp.
    pub decals: VisibleDecals,
    temporal: TemporalState,
    graph: GraphCache,
    passes: Option<PassDecisions>,
    rules: Relevance,
    relevance: RelevanceState,
    reads: ScreenReads,
    blend: ScreenBlend,
}

impl Default for FramePlanner {
    /// Shadows scheduled as the default graphics settings schedule them.
    fn default() -> Self {
        Self::new(ResolvedGraphics::default().shadow_cadence())
    }
}

impl FramePlanner {
    /// A planner with nothing gated on, scheduling shadows by `cadence`.
    pub fn new(cadence: ShadowCadence) -> Self {
        Self {
            gates: FeatureGates::default(),
            shadow: ShadowPlan::new(cadence),
            view: ViewPlan::default(),
            decals: VisibleDecals::default(),
            temporal: TemporalState::default(),
            graph: GraphCache::default(),
            passes: None,
            rules: Relevance::default(),
            relevance: RelevanceState::default(),
            reads: ScreenReads::default(),
            blend: ScreenBlend::default(),
        }
    }

    /// Take the resolved settings `graphics`: the passes they and what is
    /// `built` leave on for a backend with `traits`, and the relevance rules.
    pub fn configure(
        &mut self,
        graphics: &ResolvedGraphics,
        built: &BuildStatus,
        traits: BackendTraits,
    ) {
        self.gates = FeatureGates::new(graphics, built, traits);
        self.rules = graphics.relevance.clone();
    }

    /// The passes the view's relevance turned off in the last finished frame,
    /// one bit per [`PassId`].
    pub fn relevance_off(&self) -> u64 {
        self.passes.as_ref().map_or(0, PassDecisions::not_relevant)
    }

    /// What the frame planned last reads beside the scene.
    pub fn reads(&self) -> ScreenReads {
        self.reads
    }

    /// How much of what it reads the frame planned last blends in.
    pub fn blend(&self) -> ScreenBlend {
        self.blend
    }

    /// The phase this frame's jitter is taken at.
    pub fn jitter_phase(&self) -> u32 {
        self.temporal.jitter_phase()
    }

    /// The temporal state.
    pub fn temporal(&self) -> &TemporalState {
        &self.temporal
    }

    /// Whether a frame has been planned and executed: from then on the shadow
    /// block comes from a planned frame rather than the empty set, and
    /// whatever that frame's shadow pass drew is queued ahead of work recorded
    /// after it, such as a probe face.
    pub fn frame_finished(&self) -> bool {
        self.passes.is_some()
    }

    /// Which passes the last finished frame ran, and why; `None` before one
    /// finishes.
    pub fn passes(&self) -> Option<&PassDecisions> {
        self.passes.as_ref()
    }

    /// Drop the occlusion history, for a pyramid that no longer matches the view.
    pub fn invalidate_occlusion(&mut self) {
        self.temporal.invalidate_occlusion();
    }

    /// Drop every history for a frame that does not continue the last, and
    /// render every shadow cascade and the far view afresh.
    pub fn reset_history(&mut self) {
        self.temporal.reset();
        self.shadow.reprime();
        self.view.reset();
        self.relevance.reset();
    }

    /// Carry every history and the sun shadows into the frame the world moved
    /// to.
    pub fn rebase(&mut self, rebase: &Rebase) {
        self.temporal.rebase(rebase);
        self.shadow.rebase(rebase);
        self.view.rebase(rebase);
    }

    /// Plan the frame `view` shows from `inputs`.
    ///
    /// # Errors
    ///
    /// Returns an error if the frame graph does not compile.
    pub fn plan(&mut self, view: &SceneView, inputs: &PlanInputs<'_>) -> RenderResult<FramePlan> {
        let r = &inputs.resident;
        let c = &inputs.content;
        let [width, height] = inputs.render_size;
        let cam = &inputs.camera;
        let sun = inputs.lights.sun();

        let jitter = match (r.upscaler.is_some(), inputs.upscaler_jitter) {
            (true, Some(offset)) => Jitter::Upscaler(offset),
            (true, None) => Jitter::Halton,
            (false, _) if r.taa => Jitter::Halton,
            (false, _) => Jitter::None,
        };
        let camera = FrameCamera::new(cam, inputs.render_size, jitter, self.jitter_phase());

        let view_inputs = ViewInputs {
            view: cam.view,
            eye: cam.position,
            frustum: camera.frustum,
            vp: camera.cur_vp,
            fov_y: cam.fov_y_radians,
            depth_inv_vp: camera.inv_vp,
            render_size: inputs.render_size,
            subjects: ViewSubjects::new(
                cam.ground,
                &view.ground_bound,
                &view.level_surfaces,
                c.prop_probe,
            ),
            shown_light: inputs.adaptation.map(ExposureAdaptation::shown_light),
        };
        self.view.refresh(&view_inputs);
        let reach = self.effect_reach(inputs, &camera.frustum);
        let margins = Margins::of(&self.rules, self.view.facts(), &reach);
        let relevant = self.relevance.update(&margins, inputs.elapsed);

        self.shadow.refresh(ShadowFrame {
            maps: r.shadow_map_sizes(),
            dir_to_source: sun.direction,
            camera: CascadeCamera {
                view: cam.view,
                position: cam.position,
                fov_y_rad: cam.fov_y_radians,
                aspect: camera.aspect,
                near: cam.near,
                view_distance: cam.view_distance,
            },
            depth_inv_vp: camera.inv_vp,
            render_size: inputs.render_size,
            ground: cam.ground,
            elapsed: inputs.elapsed,
            spots: c.shadowed_spot_count,
            cascades: relevant.contains(Effect::ShadowCascades),
        });

        let num_local_lights = inputs.lights.uniforms().num_local_lights;
        let decals = self.decals.pick_camera(
            inputs.decals,
            &DecalView {
                eye: cam.position,
                frustum: camera.frustum,
                focal_px: focal_px(height as f32, cam.fov_y_radians),
            },
            inputs.surface.texture_count,
        );
        // The pass stays in the graph while the scene holds a decal, so the
        // graph does not change as the last one leaves the view.
        let clustered =
            clustering_active(num_local_lights, inputs.probes.len(), inputs.decals.len());
        let facts = FrameFacts::derive(
            r,
            c,
            &PlannedFacts {
                grass_mask: self.shadow.grass_mask,
                clustered,
                far_draw: self.shadow.far_draw,
                receivers: self.shadow.receivers.is_some(),
            },
        );
        let selection = PassInputs {
            gates: self.gates,
            facts,
            mode: view.mode,
            show: view.show,
            relevant,
        };
        let passes = PassDecisions::select(&selection);
        self.shadow.settle(ShadowDraws {
            cascades: passes.get(PassId::Shadow).runs,
            far: passes.get(PassId::FarShadow).runs,
            spots: passes.get(PassId::SpotShadow).runs,
        });
        let graph_inputs = passes.graph_inputs(&selection);
        self.shadow.set_probe(
            c.prop_probe
                .filter(|_| graph_inputs.prop_probe_enabled)
                .map(probe_eye),
        );
        self.view
            .stamp(&view_inputs, passes.get(PassId::ViewSamples).runs);
        let graph = self
            .graph
            .take(&graph_inputs)
            .map_err(|e| RenderError::Other(alloc::format!("frame graph: {e}")))?;

        // The ray-traced reflections' denoiser reprojects by the motion too.
        let rt_motion =
            ReflectionPath::new(self.gates.ssr, self.gates.rt_pass, c.bvh_live).rt_trace();
        let motion_read = r.taa || r.upscaler.is_some() || c.ssgi_motion || rt_motion;
        let cur = ViewFrame {
            vp: camera.cur_vp,
            elapsed: inputs.elapsed,
            cam_pos: cam.position,
        };
        let viewport = [width as f32, height as f32];
        let path = ReflectionPath::new(self.gates.ssr, self.gates.rt_pass, c.bvh_live);
        self.reads = ScreenReads::of(&passes, r.reflection_composite && path.resolves());
        let fades = self.relevance.fades();
        let resolved = self.relevance.reflection_scope().gpu(inputs.render_size);
        // The main pass hands over the environment's reflection by the share
        // the resolve adds back: its scope at the resolve's strength.
        let strength = resolve_strength(&inputs.effects, path);
        self.blend = ScreenBlend::of(
            self.reads,
            &fades,
            resolved.scaled(strength),
            inputs.surface.screen_bounce,
        );
        let reflection_scope = if self.reads.reflections {
            resolved
        } else {
            ReflectionScopeGpu::NONE
        };
        let records = (graph_inputs.bindless_cull_enabled && !c.world_hidden).then_some(
            if motion_read && r.model_history {
                HistoryMode::Track
            } else {
                HistoryMode::Stale
            },
        );
        Ok(FramePlan {
            view: ViewUniforms {
                vp: camera.vp,
                view: cam.view,
                elapsed: inputs.elapsed,
                reflection: 0.0,
                cam_pos: cam.position,
                prefilter_mip_count: inputs.surface.prefilter_mip_count,
                shade_mode: f32::from(u8::from(view.mode == ViewMode::Unlit)),
                ambient_occlusion: self.blend.occlusion,
                sky_rot: view.sky_rot,
                irradiance: inputs.surface.irradiance,
                pre_exposure: inputs.pre_exposure.value(),
                screen_bounce: self.blend.bounce,
                stand_ins: 0.0,
                daylight: view.daylight,
                tile_morph: view.tile_morph_view(),
                reflection_scope: self.blend.reflections,
                indirect_source: crate::render::uniforms::IndirectSource::Sky.lane(),
                _pad: [0.0; 3],
            },
            cluster: ClusterParams::for_camera(
                &ClusterCamera {
                    view: cam.view,
                    proj: camera.proj,
                    position: cam.position,
                    near: cam.near,
                    range: inputs.lights.cluster_reach().range(
                        cam.position,
                        cam.near,
                        inputs.probes,
                        decals.reach,
                        cam.view_distance,
                    ),
                    width,
                    height,
                },
                num_local_lights,
                u32::saturating_from(inputs.probes.len()),
                decals.count,
            ),
            clustered,
            fog: inputs
                .fog
                .filter(FogSettings::contributes)
                .map(|fog| FogBlocks {
                    params: fog.params(
                        camera.inv_cur_vp,
                        cam.position,
                        sun.direction,
                        sun.color,
                        viewport,
                        inputs.pre_exposure.value(),
                    ),
                    froxel: fog.froxel_params(cam.view, cam.near),
                }),
            gbuffer_view: GBufferView::new(
                camera.vp,
                cam.view,
                cur,
                self.temporal.prev_view_or(cur),
                self.temporal.prev_model_carry(),
                motion_read,
            ),
            atmosphere: AtmosphereView {
                inv_vp: camera.inv_cur_vp,
                depth_inv_vp: camera.inv_vp,
                cam_pos: cam.position,
                viewport,
                sky_rot: view.sky_rot,
                pre_exposure: inputs.pre_exposure.value(),
                eye_gain: inputs.adaptation.map_or(1.0, ExposureAdaptation::eye_gain),
            },
            records,
            reactive: ReactiveMaskPlan::of(&graph_inputs),
            effects: effect_blocks(
                inputs,
                &camera,
                view,
                &EffectFrame {
                    bvh_live: c.bvh_live,
                    ssgi_traced: graph_inputs.ssgi_enabled,
                    sky_pass: graph_inputs.clouds_enabled,
                    index: self.temporal.frame(),
                    prev_view_proj: self.temporal.prev_view_or(cur).vp,
                    reflections: reflection_scope,
                    strength,
                },
            ),
            graph,
            inputs: graph_inputs,
            passes,
            camera,
            cam_pos: cam.position,
            elapsed: inputs.elapsed,
            motion_read,
            pyramid: r.hiz,
        })
    }

    // How far each effect reaches this frame, from its live settings and what
    // the world holds, for a camera seeing through `frustum`.
    fn effect_reach(&self, inputs: &PlanInputs<'_>, frustum: &Frustum) -> EffectReach {
        let cam = &inputs.camera;
        let c = &inputs.content;
        let cascades = self
            .shadow
            .cascade_reach(inputs.resident.shadow_map_sizes(), cam.view_distance);
        let scene = SceneReach {
            shadow_cascades: cascades,
            shadowed_media: cascades.and_then(|reach| {
                shadowed_media(
                    inputs.fog.as_ref(),
                    c.visible_volumes,
                    cam.position,
                    frustum,
                    reach,
                )
            }),
            longest_wave: c.water_sim,
            grass: c.grass,
            prop_probe_reflects: c.prop_probe.is_some()
                && !ReflectionPath::new(self.gates.ssr, self.gates.rt_pass, c.bvh_live).rt_trace(),
        };
        EffectReach::of(&inputs.effects, self.gates.ssgi_resolve, scene)
    }

    /// Close an executed frame: keep its graph for the next one and advance
    /// the temporal state past it.
    pub fn finish(&mut self, plan: FramePlan) {
        let cur = ViewFrame {
            vp: plan.camera.cur_vp,
            elapsed: plan.elapsed,
            cam_pos: plan.cam_pos,
        };
        self.temporal.advance(cur, plan.motion_read, plan.pyramid);
        self.passes = Some(plan.passes);
        self.graph.put(plan.inputs, plan.graph);
    }
}

// The strength the reflection resolve that takes the slot on `path` adds its
// reflection at; 1 without one.
fn resolve_strength(effects: &EffectInputs, path: ReflectionPath) -> f32 {
    if path.rt_trace() {
        effects.rt.map_or(1.0, |rt| rt.intensity)
    } else if path.ssr_resolve() {
        effects.ssr.map_or(1.0, |ssr| ssr.intensity)
    } else {
        1.0
    }
}

// What this frame's graph runs that the effects' blocks depend on.
struct EffectFrame {
    // An acceleration structure is live to trace.
    bvh_live: bool,
    // SSGI builds this frame's depth pyramid.
    ssgi_traced: bool,
    // The clouds run, and with them the sky's pass over the reflection rays
    // that leave the scene.
    sky_pass: bool,
    // The frame's index.
    index: u32,
    // The previous frame's unjittered view-projection.
    prev_view_proj: crate::transform::Mat4,
    // The share of each pixel the reflections show on.
    reflections: ReflectionScopeGpu,
    // The strength the resolve adds its reflection at.
    strength: f32,
}

// The effects' blocks for `camera`, the ray-traced one only over a live BVH.
fn effect_blocks(
    inputs: &PlanInputs<'_>,
    camera: &FrameCamera,
    view: &SceneView,
    frame: &EffectFrame,
) -> EffectBlocks {
    let sky_rot = view.sky_rot;
    let cam = &inputs.camera;
    let fx = &inputs.effects;
    let screen_levels = fx
        .ssgi
        .filter(|_| frame.ssgi_traced)
        .map_or(0, |(_, ssgi)| ssgi.levels);
    let sun = inputs.lights.sun();
    let prefilter_mip_count = inputs.surface.prefilter_mip_count;
    // The trace moves about its blocks only while a temporal resolve averages
    // what it moves over.
    let averaged = inputs.resident.taa || inputs.resident.upscaler.is_some();
    let trace_offset = block_offset(
        fx.rt.map_or(1, |s| s.divisor),
        (averaged && frame.bvh_live).then_some(frame.index),
    );
    EffectBlocks {
        ssao: fx
            .ssao
            .map(|s| s.params(cam.fov_y_radians, camera.aspect, inputs.render_size[1])),
        ssr: fx.ssr.map(|s| {
            let mut params = s.params(SsrParamsInputs {
                fov_y_radians: cam.fov_y_radians,
                aspect: camera.aspect,
                view: cam.view,
                cam_pos: cam.position,
                prefilter_mip_count,
                sky_rot,
                pre_exposure: inputs.pre_exposure.value(),
            });
            params.scope = frame.reflections;
            params
        }),
        ssgi: fx.ssgi.map(|(s, frame)| {
            s.params(
                cam.fov_y_radians,
                camera.aspect,
                frame,
                inputs.pre_exposure.history_scale(),
            )
        }),
        rt: fx.rt.filter(|_| frame.bvh_live).map(|s| {
            let mut params = s.params(RtParamsInputs {
                fov_y_radians: cam.fov_y_radians,
                aspect: camera.aspect,
                view: cam.view,
                cam_pos: cam.position,
                sun_dir: sun.direction,
                sun_color: sun.color,
                prefilter_mip_count,
                sky_rot,
                pre_exposure: inputs.pre_exposure.value(),
                screen_levels,
                level: view.level_surfaces,
                ground: view.ground_bound,
                sky_listed: frame.sky_pass,
                frame: frame.index,
                sky_turns: true,
                trace_offset,
            });
            params.scope = frame.reflections;
            params
        }),
        reflection_env: {
            let (tan_half_fov_y, aspect) = view_ray_scale(cam.fov_y_radians, camera.aspect);
            ReflectionEnvParams {
                intensity: frame.strength,
                tan_half_fov_y,
                aspect,
                prefilter_mip_count,
                pre_exposure: inputs.pre_exposure.value(),
                _pad: 0.0,
                trace_offset,
                inv_view: camera_to_world(cam.view, cam.position),
                sky_rot,
                scope: frame.reflections,
            }
        },
        reflection_denoise: fx.rt.filter(|_| frame.bvh_live).map(|s| {
            denoise_params(&DenoiseCamera {
                view: cam.view,
                cam_pos: cam.position,
                fov_y_radians: cam.fov_y_radians,
                aspect: camera.aspect,
                prev_view_proj: frame.prev_view_proj,
                history_scale: inputs.pre_exposure.history_scale(),
                trace_offset,
                trace_divisor: s.divisor,
            })
        }),
    }
}

#[cfg(test)]
mod tests;
