// Which systems a world's content starts under the runtime's table.

use concinnity_engine::audio::system::AudioSystem;
use concinnity_engine::components::{
    AudioCue, AudioEmitter, BodyDynamics, EngineDefaults, FpsCounter, PhysicsConfig, PropBody,
    Screen, Story,
};
use concinnity_engine::ecs::asset_id::AssetId;
use concinnity_engine::ecs::{AudioClipHandle, ComponentAsset, Ref, World};
use concinnity_runtime::SYSTEMS;

fn started(world: &mut World) -> Vec<&'static str> {
    world.start(SYSTEMS).expect("the wiring systems start");
    world
        .systems()
        .iter()
        .map(concinnity_engine::ecs::BuiltSystem::name)
        .collect()
}

// The completion pass runs from `start`, before the gates read the world: a
// world with physics content gets the config its simulation runs on.
#[test]
fn start_completes_the_world_with_its_engine_defaults() {
    let mut world = World::new();
    world.add_component(PropBody::default());
    assert_eq!(started(&mut world), ["PhysicsSystem"]);
    assert_eq!(world.query::<PhysicsConfig>().count(), 1);
    // The directive is consumed by the pass, so nothing holds one after.
    assert_eq!(world.query::<EngineDefaults>().count(), 0);
}

// A fresh world holds nothing; adding a component (through either the blob
// path or the typed one) fills it, and `start()` is what gives it systems.
#[test]
fn empty_world_fills_from_components_then_systems() {
    use concinnity_engine::components::TextLabel;

    let mut world = World::new();
    assert!(world.is_empty());
    assert_eq!(world.system_count(), 0);
    world.add(ComponentAsset::from(TextLabel::default()), None);
    assert_eq!(world.component_count(), 1);
    world.add_component(FpsCounter::default());
    // The label joins a HUD screen at start, which brings the UI system in.
    assert_eq!(started(&mut world), ["FpsCounterSystem", "UiInputSystem"]);
}

// Each kind of sound content gates the audio system in, visible in the
// manifest without a device: the gate probe constructs the system, and device
// acquisition waits for `System::init`.
#[test]
fn sound_content_gates_the_audio_system_without_a_device() {
    let mut world = World::new();
    assert!(world.system_manifest(SYSTEMS).is_empty());
    world.add_component(AudioEmitter::default());
    assert_eq!(world.system_manifest(SYSTEMS), ["AudioSystem"]);

    let mut world = World::new();
    world.add_component(AudioCue::default());
    assert_eq!(world.system_manifest(SYSTEMS), ["AudioSystem"]);
}

// Impact sounds alone need the audio system; a silent body does not.
#[test]
fn an_impact_sound_gates_the_audio_system() {
    let mut silent = World::new();
    silent.add_component(PropBody::default());
    assert!(!silent.system_manifest(SYSTEMS).contains(&"AudioSystem"));

    let mut world = World::new();
    world.add_component(PropBody {
        dynamics: BodyDynamics {
            impact_clip: Some(AudioClipHandle::new(0)),
            ..Default::default()
        },
        ..Default::default()
    });
    assert!(world.system_manifest(SYSTEMS).contains(&"AudioSystem"));
}

// An empty-node story pulls in no audio device: its gate needs a page or
// choice cue.
#[test]
fn a_silent_story_builds_no_audio_system() {
    let mut world = World::new();
    world.add_component(Story::default());
    assert_eq!(started(&mut world), ["StorySystem"]);
}

// The full trigger chain: the initial screen's activation (announced by
// UiInputSystem at init) reaches the audio system, which matches the screen's
// cue on the first step. Playback itself needs a device and a compiled
// payload, so the test observes the match counter.
#[test]
fn initial_view_fires_its_cue() {
    let mut world = World::new();
    let screen = AssetId(90);
    world.push_identified(
        screen,
        Screen {
            initial: true,
            fade_in_secs: 0.0,
            ..Default::default()
        },
    );
    world.add_component(AudioCue {
        screen: Some(Ref::new(screen)),
        clip: Some(AudioClipHandle::new(0)),
        ..Default::default()
    });
    world.start(SYSTEMS).unwrap();
    world.step();

    let matched = world
        .system::<AudioSystem>()
        .map(AudioSystem::cues_matched)
        .expect("world has an AudioSystem");
    assert_eq!(matched, 1, "the initial screen's cue should have matched");
}

// Every system the runtime's table builds declares the clock it steps on and
// keeps to it, the renderer included.
#[test]
fn every_system_in_the_table_declares_its_clock() {
    use concinnity_engine::components::{Camera3D, CameraController};
    use concinnity_engine::ecs::SystemClock;
    use concinnity_engine::protocol::clock_violation;
    use concinnity_engine::render::backend::render_mode::RenderMode;

    let mut world = World::new();
    world.insert_resource(RenderMode::Rendered);
    world.add_component(PhysicsConfig::default());
    world.add_component(AudioEmitter::default());
    world.add_component(Story::default());
    world.add_component(FpsCounter::default());
    world.add_component(Camera3D {
        fov_y_degrees: 75.0,
        near: 0.05,
        view_distance: None,
        view_matrix: [[0.0; 4]; 4],
        position: [0.0; 3],
        yaw: 0.0,
        pitch: 0.0,
        up: [0.0, 1.0, 0.0],
        controller: Some(CameraController::default()),
    });

    let mut gated = Vec::new();
    for entry in SYSTEMS.entries {
        if let Some(system) = (entry.gate)(&world) {
            let access = system.access();
            assert_eq!(clock_violation(access), None, "{}", entry.name);
            gated.push((entry.name, access.clock()));
        }
    }
    assert!(
        gated.contains(&("GraphicsSystem", Some(SystemClock::Frame))),
        "{gated:?}"
    );
}
