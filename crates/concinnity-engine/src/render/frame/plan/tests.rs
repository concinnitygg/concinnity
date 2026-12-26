use super::*;
use crate::gfx::render_types::{LightUniforms, ReflectionScopeGpu};
use crate::render::render_graph::{PassId, ResidentUpscaler};
use crate::transform::IDENTITY;

static NO_DECALS: DecalSet = DecalSet::none();

fn resident() -> ResidentFeatures {
    ResidentFeatures {
        hdr_width: 64,
        hdr_height: 32,
        hdr_sample_count: 1,
        shadow: true,
        shadow_map_size: 1024,
        cull: true,
        hiz: true,
        model_history: true,
        ..ResidentFeatures::default()
    }
}

fn content() -> FrameContent {
    FrameContent {
        cull_records: 4,
        ..FrameContent::default()
    }
}

fn lights() -> LightState {
    LightState::new(LightUniforms::DEFAULT, &[], 2)
}

fn inputs(lights: &LightState, resident: ResidentFeatures) -> PlanInputs<'_> {
    PlanInputs {
        camera: CameraInputs {
            view: IDENTITY,
            position: [1.0, 2.0, 3.0],
            fov_y_radians: 1.0,
            near: 0.1,
            view_distance: None,
            ground: None,
        },
        elapsed: 2.5,
        render_size: [64, 32],
        resident,
        content: content(),
        upscaler_jitter: None,
        lights,
        probes: &[],
        decals: &NO_DECALS,
        fog: None,
        pre_exposure: PreExposure::UNIT,
        adaptation: None,
        surface: SurfaceInputs::default(),
        effects: EffectInputs::default(),
    }
}

fn fog() -> FogSettings {
    FogSettings {
        color: [1.0; 3],
        density: 0.1,
        height_falloff: 0.1,
        height_reference: 0.0,
        max_distance: 100.0,
        phase_g: 0.0,
        ambient: 0.1,
    }
}

#[test]
fn a_still_frame_samples_pixel_centers_and_runs_the_cull() {
    let lights = lights();
    let mut planner = FramePlanner::default();
    let view = SceneView::new([0.0; 4]);
    let plan = planner.plan(&view, &inputs(&lights, resident())).unwrap();
    assert_eq!(plan.camera.vp, plan.camera.cur_vp);
    assert_eq!(plan.view.vp, plan.camera.vp);
    assert!(plan.graph.pass(PassId::Cull).is_some());
    assert_eq!(
        plan.records,
        Some(HistoryMode::Stale),
        "nothing reads motion"
    );
    assert!(!plan.motion_read);
}

#[test]
fn taa_jitters_the_raster_and_tracks_the_model_history() {
    let lights = lights();
    let mut planner = FramePlanner::default();
    let view = SceneView::new([0.0; 4]);
    let taa = ResidentFeatures {
        taa: true,
        ..resident()
    };
    let plan = planner.plan(&view, &inputs(&lights, taa)).unwrap();
    assert_ne!(plan.camera.vp, plan.camera.cur_vp);
    assert_eq!(plan.records, Some(HistoryMode::Track));
    assert!(plan.motion_read);
    planner.finish(plan);
    assert_eq!(planner.jitter_phase(), 1);
}

// The clusters bin the decals the camera sees, not all the scene holds.
#[test]
fn the_clusters_bin_the_decals_in_view() {
    use crate::test_support::decal_at;
    let lights = lights();
    let mut planner = FramePlanner::default();
    let view = SceneView::new([0.0; 4]);
    let mut decals = DecalSet::new();
    for z in [-10.0, -20.0, 10.0] {
        decals.insert(decal_at([0.0, 0.0, z])).unwrap();
    }
    let mut frame = inputs(&lights, resident());
    frame.decals = &decals;
    let plan = planner.plan(&view, &frame).unwrap();
    assert_eq!((plan.cluster.first_decal, plan.cluster.num_decals), (0, 2));
    assert_eq!(plan.cluster.use_clusters, 1);
}

#[test]
fn an_upscaler_takes_its_own_jitter() {
    let lights = lights();
    let mut planner = FramePlanner::default();
    let view = SceneView::new([0.0; 4]);
    let up = ResidentFeatures {
        upscaler: Some(ResidentUpscaler::default()),
        ..resident()
    };
    let mut frame = inputs(&lights, up);
    frame.upscaler_jitter = Some([0.25, -0.125]);
    let plan = planner.plan(&view, &frame).unwrap();
    assert_eq!(plan.camera.jitter_px, [0.25, -0.125]);
}

#[test]
fn fog_is_laid_along_the_unjittered_view() {
    let lights = lights();
    let mut planner = FramePlanner::default();
    let view = SceneView::new([0.0; 4]);
    let mut frame = inputs(
        &lights,
        ResidentFeatures {
            taa: true,
            ..resident()
        },
    );
    frame.fog = Some(fog());
    let plan = planner.plan(&view, &frame).unwrap();
    let blocks = plan.fog.unwrap();
    let expected = fog().params(
        plan.camera.inv_cur_vp,
        [1.0, 2.0, 3.0],
        lights.sun().direction,
        lights.sun().color,
        [64.0, 32.0],
        1.0,
    );
    assert_eq!(blocks.params.inv_vp, expected.inv_vp);
    assert_ne!(plan.camera.inv_cur_vp, plan.camera.inv_vp);
    assert_eq!(plan.atmosphere.inv_vp, plan.camera.inv_cur_vp);
    assert_eq!(plan.atmosphere.depth_inv_vp, plan.camera.inv_vp);
}

#[test]
fn fog_that_contributes_nothing_has_no_blocks() {
    let lights = lights();
    let mut planner = FramePlanner::default();
    let view = SceneView::new([0.0; 4]);
    let mut frame = inputs(&lights, resident());
    frame.fog = Some(FogSettings {
        density: 0.0,
        ..fog()
    });
    assert!(planner.plan(&view, &frame).unwrap().fog.is_none());
}

#[test]
fn a_hidden_world_packs_no_records() {
    let lights = lights();
    let mut planner = FramePlanner::default();
    let view = SceneView::new([0.0; 4]);
    let mut frame = inputs(&lights, resident());
    frame.content.world_hidden = true;
    assert_eq!(planner.plan(&view, &frame).unwrap().records, None);
}

#[test]
fn a_finished_frame_reuses_its_graph_and_feeds_the_occlusion_test() {
    let lights = lights();
    let mut planner = FramePlanner::default();
    let view = SceneView::new([0.0; 4]);
    let plan = planner.plan(&view, &inputs(&lights, resident())).unwrap();
    let passes = plan.graph.passes.len();
    let cur_vp = plan.camera.cur_vp;
    planner.finish(plan);
    assert!(planner.temporal().occlusion().valid());
    assert_eq!(planner.temporal().occlusion().prev_view_proj(), cur_vp);
    let again = planner.plan(&view, &inputs(&lights, resident())).unwrap();
    assert_eq!(again.graph.passes.len(), passes);
}

// The planner keeps the decisions of the frame it last finished, for the
// pass report to read.
#[test]
fn a_finished_frame_leaves_its_pass_decisions() {
    use crate::render::render_graph::PassId;
    let lights = lights();
    let mut planner = FramePlanner::default();
    let view = SceneView::new([0.0; 4]);
    assert!(planner.passes().is_none());
    let plan = planner.plan(&view, &inputs(&lights, resident())).unwrap();
    assert!(planner.passes().is_none(), "planning alone keeps nothing");
    assert!(!planner.frame_finished(), "no frame has finished yet");
    let decisions = plan.passes;
    assert!(decisions.get(PassId::Main).runs);
    planner.finish(plan);
    assert_eq!(planner.passes(), Some(&decisions));
    assert!(planner.frame_finished());
}

#[test]
fn the_view_block_turns_reflections_on_only_with_a_composite() {
    let lights = lights();
    let mut planner = FramePlanner::default();
    planner.gates.ssr = true;
    let view = SceneView::new([0.0; 4]);
    let plan = planner.plan(&view, &inputs(&lights, resident())).unwrap();
    assert_eq!(plan.view.reflection_scope, ReflectionScopeGpu::NONE);
    let composite = ResidentFeatures {
        reflection_composite: true,
        ..resident()
    };
    let plan = planner.plan(&view, &inputs(&lights, composite)).unwrap();
    assert_eq!(plan.view.reflection_scope.whole, 1.0);
}

#[test]
fn the_traced_reflection_block_waits_for_a_live_bvh() {
    use crate::render::post::rt_reflections::RtReflectionSettings;
    let lights = lights();
    let mut planner = FramePlanner::default();
    let view = SceneView::new([0.0; 4]);
    let mut frame = inputs(&lights, resident());
    frame.effects.rt = Some(RtReflectionSettings::resolve(1.0, 50.0));
    assert!(planner.plan(&view, &frame).unwrap().effects.rt.is_none());
    frame.content.bvh_live = true;
    assert!(planner.plan(&view, &frame).unwrap().effects.rt.is_some());
}

// The trace, its denoiser and the composite's upsample read one offset, which
// moves only while a temporal resolve averages what it moves over.
#[test]
fn a_reduced_trace_moves_about_its_block_under_a_temporal_resolve() {
    use crate::render::post::rt_reflections::RtReflectionSettings;
    use crate::render::post::trace_block::block_offset;
    let lights = lights();
    let view = SceneView::new([0.0; 4]);
    let taa = ResidentFeatures {
        taa: true,
        ..resident()
    };
    let upscaled = ResidentFeatures {
        upscaler: Some(ResidentUpscaler::default()),
        ..resident()
    };
    for (features, moves) in [(resident(), false), (taa, true), (upscaled, true)] {
        let mut planner = FramePlanner::default();
        let mut frame = inputs(&lights, features);
        frame.content.bvh_live = true;
        frame.effects.rt = Some(RtReflectionSettings {
            divisor: 2,
            ..RtReflectionSettings::resolve(1.0, 50.0)
        });
        for _ in 0..5 {
            let index = planner.temporal().frame();
            let plan = planner.plan(&view, &frame).unwrap();
            let offset = plan.effects.rt.unwrap().trace_offset;
            assert_eq!(offset, block_offset(2, moves.then_some(index)));
            assert_eq!(plan.effects.reflection_env.trace_offset, offset);
            let denoise = plan.effects.reflection_denoise.unwrap();
            assert_eq!([denoise.trace_offset_x, denoise.trace_offset_y], offset);
            planner.finish(plan);
        }
    }
}

#[test]
fn the_traced_reflection_block_walks_the_pyramid_only_when_ssgi_builds_it() {
    use crate::render::post::rt_reflections::RtReflectionSettings;
    use crate::render::post::ssgi::settings::{SsgiFrame, SsgiSettings};
    let lights = lights();
    let mut planner = FramePlanner::default();
    let view = SceneView::new([0.0; 4]);
    let mut frame = inputs(&lights, resident());
    frame.content.bvh_live = true;
    frame.effects.rt = Some(RtReflectionSettings::resolve(1.0, 50.0));
    frame.effects.ssgi = Some((
        SsgiSettings::resolve(1.0, 8.0, 1, 1),
        SsgiFrame {
            frame: 0,
            history_valid: false,
            levels: 6,
        },
    ));
    let levels = |planner: &mut FramePlanner| {
        planner
            .plan(&view, &frame)
            .unwrap()
            .effects
            .rt
            .unwrap()
            .cam_pos[3]
    };
    assert_eq!(levels(&mut planner), 0.0);
    planner.gates.ssgi = true;
    assert_eq!(levels(&mut planner), 6.0);
}

// The pre-exposure reaches every block written at it, last frame's history
// is rescaled to it, and the eye sees no gain without auto-exposure.
#[test]
fn the_frame_is_planned_at_the_pre_exposure_it_is_written_at() {
    use crate::render::post::ssgi::settings::{SsgiFrame, SsgiSettings};
    let lights = lights();
    let mut planner = FramePlanner::default();
    let view = SceneView::new([0.0; 4]);
    let mut pre_exposure = PreExposure::new(2.0);
    pre_exposure.advance(8.0);
    let mut frame = inputs(&lights, resident());
    frame.pre_exposure = pre_exposure;
    frame.effects.ssgi = Some((
        SsgiSettings::resolve(1.0, 8.0, 1, 1),
        SsgiFrame {
            frame: 1,
            history_valid: true,
            levels: 6,
        },
    ));
    let plan = planner.plan(&view, &frame).unwrap();
    assert_eq!(plan.view.pre_exposure, 8.0);
    assert_eq!(plan.atmosphere.pre_exposure, 8.0);
    assert_eq!(plan.atmosphere.eye_gain, 1.0);
    assert_eq!(plan.effects.ssgi.unwrap().history_scale, 4.0);
}

// A fading reflection hands the composite and the forward specular the same
// share, the forward one at the strength the resolve adds its reflection at;
// the resolves keep their authored strength.
#[test]
fn the_reflection_blocks_take_the_reflections_fade() {
    use crate::render::post::rt_reflections::RtReflectionSettings;
    use crate::render::post::ssr::settings::SsrSettings;
    use crate::render::relevance::{Effect, Margins};

    let lights = lights();
    let mut planner = FramePlanner::default();
    planner.gates.ssr = true;
    let view = SceneView::new([0.0; 4]);
    let mut frame = inputs(
        &lights,
        ResidentFeatures {
            reflection_composite: true,
            ..resident()
        },
    );
    frame.content.bvh_live = true;
    frame.effects.ssr = Some(SsrSettings::resolve(0.8, 50.0));
    frame.effects.rt = Some(RtReflectionSettings::resolve(0.6, 50.0));
    let full = planner.plan(&view, &frame).unwrap();
    assert_eq!(full.effects.ssr.unwrap().intensity, 0.8);
    assert_eq!(full.effects.rt.unwrap().intensity, 0.6);
    // SSR takes the slot without a ray-traced pass.
    assert!((full.view.reflection_scope.whole - 0.8).abs() < 1e-6);
    assert_eq!(full.effects.ssr.unwrap().scope.whole, 1.0);

    let failing = Margins::UNBOUNDED.with(Effect::Reflections, 0.0);
    planner.relevance.update(&failing, 0.0);
    planner.relevance.update(&failing, 0.25);
    frame.elapsed = 0.25;
    let half = planner.plan(&view, &frame).unwrap();
    let ssr = half.effects.ssr.unwrap();
    let rt = half.effects.rt.unwrap();
    assert_eq!((ssr.intensity, rt.intensity), (0.8, 0.6));
    assert!((ssr.scope.whole - 0.5).abs() < 1e-4);
    assert_eq!(rt.scope, ssr.scope);
    assert_eq!(half.view.reflection_scope, ssr.scope.scaled(0.8));
}

// A reflection pass a fixed composite keeps running after the reflections
// stood down blends in nothing: the forward specular stays whole and both
// resolves write no strength.
#[test]
fn a_kept_reflection_pass_that_stood_down_blends_in_nothing() {
    use crate::gfx::view_modes::{ShowFlags, ViewMode};
    use crate::render::post::rt_reflections::RtReflectionSettings;
    use crate::render::post::ssr::settings::SsrSettings;
    use crate::render::relevance::{Effect, Margins};
    use crate::render::render_graph::BackendTraits;

    let mut state = RelevanceState::default();
    let failing = Margins::UNBOUNDED.with(Effect::Reflections, 0.0);
    state.update(&failing, 0.0);
    let relevant = state.update(&failing, 0.6);
    assert!(!relevant.contains(Effect::Reflections));
    let fades = state.fades();

    let passes = PassDecisions::select(&PassInputs {
        gates: FeatureGates {
            ssr: true,
            traits: BackendTraits {
                composite_scene_fixed: true,
                ..BackendTraits::default()
            },
            ..FeatureGates::default()
        },
        mode: ViewMode::Lit,
        show: ShowFlags::all(),
        relevant,
        ..PassInputs::default()
    });
    assert!(passes.get(PassId::SsrResolve).runs);
    let reads = ScreenReads::of(&passes, true);
    assert!(reads.reflections);
    let scope = state.reflection_scope().gpu([64, 32]);
    assert_eq!(
        ScreenBlend::of(reads, &fades, scope, false).reflections,
        ReflectionScopeGpu::NONE
    );

    let lights = lights();
    let mut frame = inputs(&lights, resident());
    frame.content.bvh_live = true;
    frame.effects.ssr = Some(SsrSettings::resolve(0.8, 50.0));
    frame.effects.rt = Some(RtReflectionSettings::resolve(0.6, 50.0));
    let camera = FrameCamera::new(&frame.camera, frame.render_size, Jitter::None, 0);
    let blocks = effect_blocks(
        &frame,
        &camera,
        &SceneView::new([0.0; 4]),
        &EffectFrame {
            bvh_live: true,
            ssgi_traced: false,
            sky_pass: false,
            index: 0,
            prev_view_proj: IDENTITY,
            reflections: scope,
            strength: 1.0,
        },
    );
    assert_eq!(blocks.ssr.unwrap().scope, ReflectionScopeGpu::NONE);
    assert_eq!(blocks.rt.unwrap().scope, ReflectionScopeGpu::NONE);
}

// The grass a frame of planted grass asks for, with the residency `resident`
// and the world shown or `hidden`.
fn grass_request(resident: ResidentFeatures, hidden: bool) -> Option<(bool, [f32; 3], f32)> {
    use crate::render::environment::grass::frame::GrassRequest;
    use crate::render::environment::grass::lod::GrassReach;
    let lights = lights();
    let mut planner = FramePlanner::default();
    let view = SceneView::new([0.0; 4]);
    let mut frame = inputs(&lights, resident);
    frame.content.grass = Some(GrassReach {
        blade_height: 0.5,
        sway: 0.1,
    });
    frame.content.world_hidden = hidden;
    let plan = planner.plan(&view, &frame).unwrap();
    GrassRequest::of(&plan, &[]).map(|r| (r.cast, r.position, r.elapsed))
}

#[test]
fn planted_grass_asks_for_the_plans_camera_and_clock() {
    let (_, position, elapsed) = grass_request(resident(), false).expect("the Grass node runs");
    assert_eq!(position, [1.0, 2.0, 3.0]);
    assert_eq!(elapsed, 2.5);
}

#[test]
fn the_grass_casts_only_when_the_graph_runs_its_shadow() {
    let cast = |resident| grass_request(resident, false).map(|(cast, ..)| cast);
    assert_eq!(cast(resident()), Some(true));
    let unshadowed = ResidentFeatures {
        shadow: false,
        ..resident()
    };
    assert_eq!(cast(unshadowed), Some(false));
}

#[test]
fn a_hidden_world_or_no_cull_asks_for_no_grass() {
    assert!(grass_request(resident(), true).is_none());
    let unculled = ResidentFeatures {
        cull: false,
        ..resident()
    };
    assert!(grass_request(unculled, false).is_none());
}

// A world shown after a frame behind a menu backdrop, whose graph drew no
// shadows, renders every cascade before the main view samples one.
#[test]
fn shadows_scheduled_behind_a_hidden_world_render_once_it_shows() {
    let lights = lights();
    let all = |planner: &FramePlanner| {
        let cascades = planner.shadow.cadence.cascades;
        (1u32 << cascades) - 1
    };
    let frame = |planner: &mut FramePlanner, hidden: bool| {
        let view = SceneView::new([0.0; 4]);
        let mut inputs = inputs(&lights, resident());
        inputs.content.world_hidden = hidden;
        let plan = planner.plan(&view, &inputs).unwrap();
        let mask = planner.shadow.cascade_mask;
        planner.finish(plan);
        mask
    };
    let mut planner = FramePlanner::new(ShadowCadence {
        update: crate::components::ShadowUpdate::Hybrid,
        ..ResolvedGraphics::default().shadow_cadence()
    });
    assert_eq!(frame(&mut planner, false), all(&planner));
    assert_ne!(
        frame(&mut planner, false),
        all(&planner),
        "a drawn schedule rotates"
    );
    assert_eq!(
        frame(&mut planner, true),
        0,
        "a hidden world draws no shadows"
    );
    assert_eq!(frame(&mut planner, false), all(&planner));
}
