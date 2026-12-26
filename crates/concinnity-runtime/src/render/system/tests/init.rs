use super::*;
use concinnity_host::store::blob::BlobLayout;
use concinnity_host::store::paths::StateTree;

// A first launch (no persisted preset, no launch request) seeds `Auto`, and the
// settings system saves it into the world's own state tree.
#[test]
fn a_first_launch_persists_the_auto_preset_into_the_state_tree() {
    use concinnity_engine::ecs::System;
    let dir = concinnity_testing::TempTree::new();
    let tree = StateTree::at(dir.path());
    let (_state, hooks) = recording_hooks();
    let mut world = scene_builder().build();
    world.insert_resource(tree.clone());
    let mut gs = GraphicsSystem::new(Some(&tree));
    gs.test_hooks = Some(hooks);
    let mut settings =
        concinnity_engine::settings::system::SettingsSystem::new().with_store(Box::new(
            crate::persist::settings::ShelfStore::new(&crate::persist::place::Place::Files(&tree)),
        ));
    {
        let mut ctx = world.context();
        concinnity_engine::ecs::decompose::run(&mut ctx);
        System::init(&mut gs, &mut ctx);
        settings.step(&mut ctx);
    }
    // Dropping the store's writer waits for its queued save.
    drop(settings);
    assert!(!gs.failed);
    assert_eq!(
        crate::persist::settings::load(Some(&tree))
            .graphics
            .graphics_quality,
        Some(QualityPreset::Auto)
    );
}

#[test]
fn init_builds_draw_list_and_render_handles() {
    let (state, hooks) = recording_hooks();
    let mut world = scene_builder().build();
    let gs = init_graphics(&mut world, hooks);

    assert!(!gs.failed, "init must succeed");
    assert!(backend_parked(&world), "mock backend parked in the slot");

    let s = lock(&state);
    let init = s.init.as_ref().expect("factory captured the BackendInit");
    assert_eq!(init.window_width, 640);
    assert_eq!(init.window_height, 360);
    assert_eq!(init.window_title, "mock world");
    assert_eq!(init.clear_color, [0.1, 0.2, 0.3, 1.0]);
    assert_eq!(init.frames_in_flight, 2);
    // One prop placing one mesh = one draw object over the quad geometry.
    assert_eq!(init.draw_objects.len(), 1);
    assert_eq!(init.vertex_count, 4);
    assert_eq!(init.index_count, 6);
    let draw = &init.draw_objects[0];
    assert_eq!(draw.index_count, 6);
    assert_eq!(draw.texture_slot, 0, "material albedo resolves to slot 0");
    assert!(draw.visible);
    // The prop's translation is baked into the draw's model matrix.
    assert_eq!(draw.model[3][0], 1.0);
    assert_eq!(draw.model[3][1], 2.0);
    assert_eq!(draw.model[3][2], 3.0);
    assert_eq!(init.texture_count, 1);
    assert_eq!(init.text_atlas_count, 0, "no fonts or sprite textures");
    assert_eq!(init.n_skinned, 0);
    assert_eq!(init.instanced_cluster_count, 0);
    assert!(init.scene_required, "a mesh world requires the scene chain");
    assert!(!init.fog, "no VolumetricFog declared");
    drop(s);

    // The prop entity received its GPU handle + init world matrix.
    let ctx = world.context();
    let handles: Vec<Vec<DrawIndex>> = ctx
        .query::<RenderHandle>()
        .map(|h| h.draws.to_vec())
        .collect();
    assert_eq!(handles, vec![vec![DrawIndex(0)]]);
    let globals: Vec<[[f32; 4]; 4]> = ctx.query::<GlobalTransform>().map(|g| g.0).collect();
    assert_eq!(globals.len(), 1);
    assert_eq!(globals[0][3][0], 1.0);
}

// The built backend can be taken exactly once (a live world swap's
// transplant).
#[test]
fn take_backend_yields_the_backend_once() {
    let (_state, hooks) = recording_hooks();
    let mut world = scene_builder().build();
    let _gs = init_graphics(&mut world, hooks);
    assert!(
        crate::ActiveRenderBackend::take(world.context().resources).is_some(),
        "the built backend is taken"
    );
    assert!(
        crate::ActiveRenderBackend::take(world.context().resources).is_none(),
        "and only once"
    );
}

// A world carrying a transplanted backend whose swapchain config matches reuses
// it (calls reload_world) instead of building a fresh one, and the reused
// backend ends up carrying the new world's content -- proving the same instance
// was swapped over (the live world swap hot path).
#[test]
fn pending_backend_reuses_instance_and_ends_with_new_world() {
    // World A builds its own backend (the factory records into state_a).
    let (state_a, hooks_a) = recording_hooks();
    let mut world_a = titled_scene("world A").build();
    let _gs_a = init_graphics(&mut world_a, hooks_a);
    let backend_a = crate::ActiveRenderBackend::take(world_a.context().resources)
        .expect("world A built a backend");

    // Transplant it into world B (a different world, same swapchain config).
    let (state_b, hooks_b) = recording_hooks();
    let mut world_b = titled_scene("world B").build();
    world_b.insert_resource(crate::live_edit::PendingBackend::new(
        backend_a.into_inner().expect("on the thread that built it"),
    ));
    let gs_b = init_graphics(&mut world_b, hooks_b);

    assert!(!gs_b.failed);
    assert!(backend_parked(&world_b), "the reused backend is installed");
    let a = lock(&state_a);
    assert!(
        a.saw(&Call::ReloadWorld),
        "the transplanted backend was reloaded, not rebuilt"
    );
    assert_eq!(
        a.init.as_ref().unwrap().window_title,
        "world B",
        "the reused backend now carries the new world's content"
    );
    drop(a);
    assert!(
        state_b.lock().init.is_none(),
        "world B never built a fresh backend"
    );
    assert!(
        !lock(&state_a)
            .calls
            .iter()
            .any(|c| matches!(c, Call::SetWindowSize(..))),
        "a world swapped in place keeps the window as it is"
    );
    assert!(!fades_in(&world_b), "and shows at once");
}

// A transplanted backend whose swapchain config differs (frames-in-flight, HDR)
// cannot reuse the window: it is idled + dropped and a fresh backend is built.
#[test]
fn pending_backend_swapchain_change_forces_full_rebuild() {
    let (state_t, _unused) = recording_hooks();
    let transplant = RecordingBackend::transplant(
        Arc::clone(&state_t),
        Some(SwapchainConfig {
            // The scene world uses the default 2 frames-in-flight; 3 mismatches.
            frames_in_flight: 3,
            hdr_display: false,
            hdr_pq: false,
        }),
    );
    let (state_b, hooks_b) = recording_hooks();
    let mut world = scene_builder().build();
    world.insert_resource(crate::live_edit::PendingBackend::new(Box::new(transplant)));
    let gs = init_graphics(&mut world, hooks_b);

    assert!(!gs.failed);
    assert!(backend_parked(&world));
    let t = lock(&state_t);
    assert!(
        t.saw(&Call::WaitIdle),
        "the mismatched backend is idled before it is dropped"
    );
    assert!(
        !t.saw(&Call::ReloadWorld),
        "no reload is attempted across a swapchain change"
    );
    drop(t);
    assert!(
        state_b.lock().init.is_some(),
        "a fresh backend is built for the changed swapchain"
    );
}

// The HDR axis of the swapchain identity is honored too: a transplant whose
// hdr_display request differs from the new world's forces a full rebuild rather
// than an in-place reload (the pixel format would otherwise diverge).
#[test]
fn pending_backend_hdr_change_forces_full_rebuild() {
    let (state_t, _unused) = recording_hooks();
    let transplant = RecordingBackend::transplant(
        Arc::clone(&state_t),
        Some(SwapchainConfig {
            // The scene world requests no HDR (the Display default); an
            // HDR-requesting transplant is a swapchain change.
            frames_in_flight: 2,
            hdr_display: true,
            hdr_pq: false,
        }),
    );
    let (state_b, hooks_b) = recording_hooks();
    let mut world = scene_builder().build();
    world.insert_resource(crate::live_edit::PendingBackend::new(Box::new(transplant)));
    let gs = init_graphics(&mut world, hooks_b);

    assert!(!gs.failed);
    let t = lock(&state_t);
    assert!(
        t.saw(&Call::WaitIdle),
        "the HDR-mismatched backend is idled"
    );
    assert!(!t.saw(&Call::ReloadWorld), "no reload across an HDR change");
    drop(t);
    assert!(
        state_b.lock().init.is_some(),
        "a fresh backend is built for the changed HDR output"
    );
}

// A backend handed over by a loading screen, as a world opens in its window.
fn opening_transplant(state: &SharedRecording) -> crate::live_edit::PendingBackend {
    let transplant = RecordingBackend::transplant(
        Arc::clone(state),
        Some(SwapchainConfig {
            frames_in_flight: 2,
            hdr_display: false,
            hdr_pq: false,
        }),
    );
    crate::live_edit::PendingBackend::opening(Box::new(transplant), Window::default())
}

fn fades_in(world: &World) -> bool {
    use concinnity_engine::render::scene::flow::ActiveSceneFlow;
    world
        .resource::<ActiveSceneFlow>()
        .is_some_and(ActiveSceneFlow::fading)
}

// A world opening from a loading screen reloads into its window, gives it the
// world's title and size, and fades in from black.
#[test]
fn an_opening_world_takes_the_loading_window_over() {
    let (state_t, _unused) = recording_hooks();
    let (state_b, hooks_b) = recording_hooks();
    let mut world = scene_builder().build();
    world.insert_resource(opening_transplant(&state_t));
    let gs = init_graphics(&mut world, hooks_b);

    assert!(!gs.failed);
    assert!(backend_parked(&world));
    let t = lock(&state_t);
    assert!(t.saw(&Call::ReloadWorld), "the loading window is reused");
    assert!(t.saw(&Call::SetTitle("mock world".to_string())));
    assert!(t.saw(&Call::SetWindowSize(640, 360)));
    assert!(t.saw(&Call::SetResizable(false)));
    drop(t);
    assert!(state_b.lock().init.is_none(), "no second window is built");
    assert!(fades_in(&world));
}

// A world without a title bar gets a window of its own, since a live window
// keeps the one it opened with, and still fades in.
#[test]
fn an_opening_world_without_a_title_bar_gets_its_own_window() {
    let (state_t, _unused) = recording_hooks();
    let (state_b, hooks_b) = recording_hooks();
    let mut world = scene_builder().build();
    for window in world.query_mut::<Window>() {
        window.title_bar = false;
    }
    world.insert_resource(opening_transplant(&state_t));
    let gs = init_graphics(&mut world, hooks_b);

    assert!(!gs.failed);
    let t = lock(&state_t);
    assert!(t.saw(&Call::WaitIdle), "the loading window is idled");
    assert!(!t.saw(&Call::ReloadWorld));
    drop(t);
    let b = lock(&state_b);
    assert!(b.init.is_some(), "the world builds its own window");
    // A rebuilt backend may adopt the loading window as it was, so it is
    // fitted to the world's too.
    assert!(b.saw(&Call::SetTitle("mock world".to_string())));
    assert!(b.saw(&Call::SetWindowSize(640, 360)));
    drop(b);
    assert!(fades_in(&world));
}

// A transplanted backend that reports hot-swap-capable but fails the reload
// leaves GraphicsSystem failed (no silent fallback that loses the edit).
#[test]
fn reload_world_failure_marks_graphics_failed() {
    let (state_a, hooks_a) = recording_hooks();
    let mut world_a = scene_builder().build();
    let _gs_a = init_graphics(&mut world_a, hooks_a);
    let backend_a = crate::ActiveRenderBackend::take(world_a.context().resources).unwrap();
    state_a.lock().fail_reload = Some(error::RenderError::DeviceLost {
        reason: error::DeviceLostReason::Removed,
        detail: "boom".to_string(),
    });

    let (_state_b, hooks_b) = recording_hooks();
    let mut world_b = scene_builder().build();
    world_b.insert_resource(crate::live_edit::PendingBackend::new(
        backend_a.into_inner().expect("on the thread that built it"),
    ));
    let gs_b = init_graphics(&mut world_b, hooks_b);

    assert!(gs_b.failed, "a failed reload marks the system failed");
    assert!(!backend_parked(&world_b));
    assert!(state_a.lock().saw(&Call::ReloadWorld));
}

#[test]
fn init_pushes_startup_backend_state() {
    let (state, hooks) = recording_hooks();
    let mut world = scene_builder().build();
    let _gs = init_graphics(&mut world, hooks);

    let s = lock(&state);
    // A camera with no UI: plain first-person capture, menu mode off.
    assert!(s.saw(&Call::SetMenuMode(false)));
    assert!(s.saw(&Call::RequestCursorCapture));
    // The ambient scale is pushed once after construction.
    assert!(s.saw(&Call::SetAmbientIntensity(1.0)));
    // Reflection-probe placements are pushed once (auto-seed or empty).
    assert!(
        s.calls
            .iter()
            .any(|c| matches!(c, Call::SetReflectionProbes(..)))
    );
    // Windowed start: no window-mode override is applied.
    assert!(!s.calls.iter().any(|c| matches!(c, Call::SetWindowMode(_))));
}

// A menu / editor driver present at init (the editor's live-preview rebuild seeds
// a `MenuOverride` before re-running init) suppresses the first-person startup
// grab: the per-frame drive owns capture, and re-grabbing on every rebuild would
// re-hide and decouple the OS cursor, desyncing the free-cursor handoff.
#[test]
fn menu_driven_init_skips_the_first_person_cursor_grab() {
    let (state, hooks) = recording_hooks();
    // A plain first-person world (Camera3D, no HitRegion / KeyBinding) -- the same
    // world that grabs at startup above -- but with a driver already in control.
    let mut world = scene_builder().build();
    world.insert_resource(MenuOverride(Some(true)));
    let _gs = init_graphics(&mut world, hooks);

    let s = lock(&state);
    assert!(
        !s.saw(&Call::RequestCursorCapture),
        "a menu/editor driver owns capture; init must not auto-grab"
    );
    // Menu mode still reflects the world's own UI (none here), unchanged.
    assert!(s.saw(&Call::SetMenuMode(false)));
}

#[test]
fn ui_only_world_trims_scene_features() {
    let (state, hooks) = recording_hooks();
    let mut b = WorldBuilder::new();
    b.push(Window::default());
    b.push_shaders();
    let mut world = b.build();
    let gs = init_graphics(&mut world, hooks);

    assert!(!gs.failed);
    let s = lock(&state);
    let init = s.init.as_ref().unwrap();
    assert!(init.draw_objects.is_empty());
    assert!(!init.scene_required, "no 3D content: scene chain trimmed");
    assert_eq!(init.shadows.map_size, 0, "shadows trimmed with the scene");
    assert!(!init.taa_enabled);
    assert!(
        !init.ssao_enabled,
        "screen-space effects trimmed with the scene"
    );
    // No camera: the cursor is never captured.
    assert!(!s.saw(&Call::RequestCursorCapture));
}

// The launch's session overrides reach the backend: `--vsync` wins over the
// saved choice and the world's.
#[test]
fn launch_vsync_overrides_persisted_and_authored_config() {
    let mut settings = concinnity_engine::settings::StoredSettings::default();
    settings.graphics.vsync = Some(false);
    let (state, hooks) = recording_hooks();
    let mut world = scene_builder().build();
    world.insert_resource(settings);
    world.insert_resource(LaunchRequest {
        args: LaunchArgs {
            vsync: Some(true),
            ..LaunchArgs::NONE
        },
        ..Default::default()
    });
    init_graphics(&mut world, hooks);
    assert!(lock(&state).init.as_ref().unwrap().vsync);
}

// The stored choices reach the backend over the world's authored values.
#[test]
fn persisted_settings_override_authored_config() {
    let mut settings = concinnity_engine::settings::StoredSettings::default();
    settings.graphics.graphics_quality = Some(QualityPreset::Custom);
    settings.graphics.vsync = Some(true);
    settings.graphics.fps_cap = Some(30);
    settings.graphics.frames_in_flight = Some(3);
    settings.graphics.shadow_map_size = Some(1024);
    let (state, hooks) = recording_hooks();
    let mut world = scene_builder().build();
    world.insert_resource(settings);
    let gs = init_graphics(&mut world, hooks);

    assert!(!gs.failed);
    let s = lock(&state);
    let init = s.init.as_ref().unwrap();
    assert!(init.vsync, "persisted vsync overrides the authored false");
    assert_eq!(init.frames_in_flight, 3);
    assert_eq!(init.shadows.map_size, 1024, "explicit override wins");
}

#[test]
fn low_preset_ceiling_clamps_quality_knobs() {
    let mut settings = concinnity_engine::settings::StoredSettings::default();
    settings.graphics.graphics_quality = Some(QualityPreset::Low);
    let (state, hooks) = recording_hooks();
    let mut world = scene_builder().build();
    world.insert_resource(settings);
    init_graphics(&mut world, hooks);

    // The stored preset's ceiling sizes the backend's shadows and filtering.
    let s = lock(&state);
    let init = s.init.as_ref().unwrap();
    assert_eq!(init.shadows.map_size, 1024);
    assert_eq!(init.shadows.cadence.distance, 40);
    assert_eq!(init.shadows.cadence.cascades, 2);
    assert_eq!(init.anisotropy, 4);
}

#[test]
fn a_world_without_a_shader_renders_with_the_engine_program() {
    let (state, hooks) = recording_hooks();
    let mut b = WorldBuilder::new();
    b.push(Window::default());
    b.push_textured_quad(MESH, TEX, MAT, PROP);
    let mut world = b.build();
    let gs = init_graphics(&mut world, hooks);

    assert!(!gs.failed, "no Shader is the common case, not a failure");
    let s = lock(&state);
    let init = s.init.as_ref().expect("backend constructed");
    // One bucket carrying no programs: every backend reads that as "use the
    // engine's own main-pass program".
    assert_eq!(init.shader_program_counts, vec![0]);
}

// A world with a Shader hands every program the cook emitted to the backend.
#[test]
fn a_world_with_a_shader_hands_its_programs_to_the_backend() {
    let (state, hooks) = recording_hooks();
    let mut b = WorldBuilder::new();
    b.push(Window::default());
    b.push_shaders();
    b.push_textured_quad(MESH, TEX, MAT, PROP);
    let mut world = b.build();
    let gs = init_graphics(&mut world, hooks);

    assert!(!gs.failed);
    let s = lock(&state);
    let init = s.init.as_ref().expect("backend constructed");
    assert_eq!(init.shader_program_counts, vec![2]);
}

#[test]
fn first_declared_scene_applies_start_visibility() {
    let scene_a = AssetId(20);
    let scene_b = AssetId(21);
    let (state, hooks) = recording_hooks();
    let mut b = scene_builder();
    // A second prop assigned to scene B; the first prop joins scene A.
    b.push_textured_quad(AssetId(5), AssetId(6), AssetId(7), AssetId(8));
    let mut world = b.build();
    {
        // Assign scenes on the two props before decomposition maps them to
        // SceneMember components.
        let mut ctx = world.context();
        let first = ctx.entity_of(PROP).expect("the first prop is identified");
        for (entity, prop) in ctx.query_mut_with_entity::<Prop>() {
            prop.scene = Some(if entity == first {
                Ref::new(scene_a)
            } else {
                Ref::new(scene_b)
            });
        }
        ctx.push_identified(scene_a, Scene { camera_shot: None });
        ctx.push_identified(scene_b, Scene { camera_shot: None });
    }
    let mut gs = init_graphics(&mut world, hooks);
    assert!(!gs.failed);

    {
        let s = lock(&state);
        assert_eq!(
            s.visibility.get(&DrawIndex(0)),
            Some(&true),
            "scene A prop visible"
        );
        assert_eq!(
            s.visibility.get(&DrawIndex(1)),
            Some(&false),
            "scene B prop hidden"
        );
    }

    // An imperative jump to scene B flips both.
    {
        let mut ctx = world.context();
        ctx.events_mut::<SceneCommand>().send(SceneCommand {
            scene: scene_b,
            transition: concinnity_engine::components::SceneTransition::Cut,
        });
    }
    assert_eq!(step(&mut gs, &mut world), StepResult::Continue);
    let s = lock(&state);
    assert_eq!(s.visibility.get(&DrawIndex(0)), Some(&false));
    assert_eq!(s.visibility.get(&DrawIndex(1)), Some(&true));
}

const SCENE_A: AssetId = AssetId(20);
const SCENE_B: AssetId = AssetId(21);
const SCENE_SHADER: AssetId = AssetId(31);

// A streamed world whose second Shader only scene B (not the start scene)
// uses, read from the blob files `layout` names when given.
fn scene_shader_world(layout: Option<BlobLayout>) -> World {
    let mut b = scene_builder();
    b.push(StreamingConfig::default());
    let scene_shader = b.shader(&["vertex_main_bindless", "fragment_main_bindless"]);
    b.push_identified(SCENE_SHADER, scene_shader);
    b.push_identified(SCENE_A, Scene { camera_shot: None });
    b.push_identified(SCENE_B, Scene { camera_shot: None });
    let mut world = b.build();
    world.insert_resource(concinnity_engine::protocol::BlobSceneGroups(vec![
        concinnity_engine::blob::SceneGroup {
            scene: SCENE_B,
            resources: Vec::new(),
            defs: vec![SCENE_SHADER],
        },
    ]));
    if let Some(layout) = layout {
        world.insert_resource(layout);
    }
    world
}

fn program_counts(state: &SharedRecording) -> Vec<usize> {
    lock(state)
        .init
        .as_ref()
        .expect("backend constructed")
        .shader_program_counts
        .clone()
}

// A bucket only a later scene uses is left undecoded at init, for the
// streaming pump to build when that scene pins.
#[test]
fn a_shader_only_a_later_scene_uses_is_deferred_past_init() {
    let (state, hooks) = recording_hooks();
    let mut world = scene_shader_world(None);
    let gs = init_graphics(&mut world, hooks);

    assert!(!gs.failed);
    assert!(gs.shader_deferral.is_deferred(1));
    assert_eq!(program_counts(&state), vec![2, 0]);
}

// A file-backed world keeps the bucket's place in its blob rather than a copy
// of the bytes, so it is deferred the same way.
#[test]
fn a_file_backed_world_defers_a_scene_shader_by_its_blob_range() {
    use concinnity_host::store::blob::{BlobMeta, world_stamp};
    let tmp = concinnity_testing::TempTree::new();
    let image = concinnity_engine::blob::encode_cnb(world_stamp(), &BlobMeta::default(), b"x")
        .expect("encodes");
    let primary = tmp.write("0", image);
    let (state, hooks) = recording_hooks();
    let mut world = scene_shader_world(Some(BlobLayout::at(&primary)));
    let gs = init_graphics(&mut world, hooks);

    assert!(!gs.failed);
    assert!(gs.shader_deferral.is_deferred(1));
    assert_eq!(program_counts(&state), vec![2, 0]);
}

// A deferred bucket whose blob cannot be read back later still has to render,
// so init builds it after all.
#[test]
fn a_scene_shader_that_cannot_be_reread_is_built_at_init() {
    let (state, hooks) = recording_hooks();
    let missing = BlobLayout::at(std::path::Path::new("/nonexistent/cn/data/0"));
    let mut world = scene_shader_world(Some(missing));
    let gs = init_graphics(&mut world, hooks);

    assert!(!gs.failed);
    assert!(!gs.shader_deferral.is_deferred(1));
    assert_eq!(program_counts(&state), vec![2, 2]);
}

// An unreadable Shader payload fails the world build rather than drawing with
// a missing program.
#[test]
fn a_shader_payload_that_does_not_decode_fails_the_build() {
    let (_state, hooks) = recording_hooks();
    let mut b = scene_builder();
    let locator = b.payload(b"not a shader container");
    b.push(Shader {
        locator: Some(locator),
        ..Default::default()
    });
    let mut world = b.build();
    let gs = init_graphics(&mut world, hooks);
    assert!(gs.failed);
}

// A live reload hands the running backend to a world whose cooked data does not
// decode. The start ends there, before physics inits without what graphics
// makes, with the cause named and the backend still there for the world that
// ran.
#[test]
fn a_world_that_does_not_decode_ends_its_start_and_leaves_the_backend_on_gpu() {
    let _lease = concinnity_testing::gpu_lease();
    let mut b = scene_builder();
    let bad = b.payload(b"not-a-texture");
    b.texture_records[0].payload = Some(bad);
    b.push(concinnity_engine::components::PhysicsConfig::default());
    let mut world = b.build();
    world.insert_resource(backend::render_mode::RenderMode::Rendered);
    let (_state, backend) = backend::recording::recording_backend();
    world.insert_resource(crate::live_edit::PendingBackend::new(Box::new(backend)));

    let error = world
        .start(crate::lend::SYSTEMS)
        .expect_err("the world cannot draw")
        .to_string();
    assert!(error.contains("Texture handle 0"), "{error}");
    let pending = world.remove_resource::<crate::live_edit::PendingBackend>();
    assert!(pending.is_some_and(|p| p.into_backend().is_some()));
}
