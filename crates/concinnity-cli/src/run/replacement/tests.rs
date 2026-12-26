use concinnity_engine::render::backend::recording::{SharedRecording, recording_backend};
use serde_json::json;

use super::*;
use crate::hot_reload::BuiltFrom;

fn camera_at(position: [f32; 3], yaw: f32) -> Camera3D {
    let mut camera = Camera3D::bake(concinnity_engine::components::cook::Camera3D::default());
    camera.set_pose(position, yaw, 0.25);
    camera
}

fn pose_of(world: &World) -> Pose {
    Pose::of(world).expect("a camera")
}

// A world with a camera at `position` and a window of the file's own size.
fn scene(position: [f32; 3]) -> World {
    let mut world = World::new();
    world.add_component(camera_at(position, 0.5));
    world.add_component(Window::default());
    world
}

// A backend whose window is 640 by 360, and what it records.
fn live_backend() -> (SharedRecording, Box<dyn RenderBackend>) {
    let (calls, backend) = recording_backend();
    calls.lock().logical_size = (640.0, 360.0);
    (calls, Box::new(backend))
}

// The run loop, standing in for the runtime: it starts the worlds it is
// handed, failing the first `failures` of them.
struct Loop {
    world: World,
    renders: bool,
    saved_renders: bool,
    failures: usize,
    // Whether a failed start got as far as graphics init parking the backend.
    parks_before_failing: bool,
    parked: Option<Box<dyn RenderBackend>>,
    starts: usize,
}

impl Loop {
    fn running(world: World) -> Self {
        Self {
            world,
            renders: true,
            saved_renders: true,
            failures: 0,
            parks_before_failing: false,
            parked: Some(live_backend().1),
            starts: 0,
        }
    }

    // Park a handed backend, as graphics init does.
    fn park(&mut self) {
        if let Some(pending) = self.world.remove_resource::<PendingBackend>() {
            self.parked = pending.into_backend();
        }
    }
}

impl Host for Loop {
    fn world(&self) -> &World {
        &self.world
    }

    fn world_mut(&mut self) -> &mut World {
        &mut self.world
    }

    fn renders(&mut self) -> bool {
        self.renders
    }

    fn would_render(&mut self, _: &World) -> bool {
        self.saved_renders
    }

    fn take_render_backend(&mut self) -> Option<Box<dyn RenderBackend>> {
        self.parked.take()
    }

    fn restart_with(&mut self, world: World) -> Result<(), WorldError> {
        self.world = world;
        self.starts += 1;
        if self.failures > 0 {
            self.failures -= 1;
            if self.parks_before_failing {
                self.park();
            }
            return Err(WorldError::AlreadyStarted);
        }
        self.park();
        Ok(())
    }
}

fn tables() -> Arc<BuildTables> {
    asset_id::current_tables()
}

// The entries of a small world that ran, read from a file in a temp dir.
fn ran() -> (concinnity_testing::TempTree, Vec<WorldJsonlAsset>) {
    crate::test_support::isolate_state_dir();
    let tree = concinnity_testing::TempTree::new();
    let path = tree.path().join("world.jsonl");
    let line = json!(["Camera3D", {"position": [0.0, 1.0, 0.0]}]);
    std::fs::write(&path, format!("{line}\n")).unwrap();
    let ((_, assets), _) =
        crate::authoring::isolated(|| crate::authoring::build_world_and_assets(&path)).unwrap();
    (tree, assets)
}

#[test]
fn the_new_world_starts_on_the_live_backend_with_the_running_pose() {
    let mut host = Loop::running(scene([4.0, 2.0, -7.0]));
    let was = pose_of(&host.world);
    let replacement = Replacement::new(scene([0.0, 1.0, 0.0]), tables(), true, None);
    assert_eq!(replacement.install_on(&mut host), Ok(Installed::Replaced));

    assert_eq!(pose_of(&host.world), was);
    assert!(host.parked.is_some(), "the new world took the backend");
    let window = host.world.query::<Window>().next().unwrap();
    assert_eq!((window.width, window.height), (640, 360));
}

#[test]
fn a_session_that_keeps_no_saves_keeps_none_after_a_restart() {
    let mut running = scene([4.0, 2.0, -7.0]);
    running.insert_resource(TransientSaves(true));
    let mut host = Loop::running(running);
    let replacement = Replacement::new(scene([0.0, 1.0, 0.0]), tables(), true, None);
    assert_eq!(replacement.install_on(&mut host), Ok(Installed::Replaced));
    assert!(host.world.resource::<TransientSaves>().unwrap().0);
}

#[test]
fn a_save_that_edited_the_camera_keeps_its_own_pose() {
    let mut host = Loop::running(scene([4.0, 2.0, -7.0]));
    let saved = scene([0.0, 1.0, 0.0]);
    let own = pose_of(&saved);
    let replacement = Replacement::new(saved, tables(), false, None);
    assert_eq!(replacement.install_on(&mut host), Ok(Installed::Replaced));
    assert_eq!(pose_of(&host.world), own);
}

#[test]
fn a_world_that_would_run_another_way_leaves_the_running_one_alone() {
    let mut host = Loop::running(scene([4.0, 2.0, -7.0]));
    host.saved_renders = false;
    let was = pose_of(&host.world);
    let replacement = Replacement::new(scene([0.0, 1.0, 0.0]), tables(), true, None);
    assert_eq!(replacement.install_on(&mut host), Ok(Installed::Refused));

    assert_eq!(host.starts, 0);
    assert_eq!(pose_of(&host.world), was);
    assert!(host.parked.is_some(), "the running world keeps its backend");
}

// A failed start gives way to a rebuild of what ran, on the backend the
// failed world was handed, posed where the camera was.
fn recovers(parks_before_failing: bool) {
    let (_tree, previous) = ran();
    let mut host = Loop::running(scene([4.0, 2.0, -7.0]));
    host.failures = 1;
    host.parks_before_failing = parks_before_failing;
    let was = pose_of(&host.world);
    let replacement = Replacement::new(
        scene([0.0, 1.0, 0.0]),
        tables(),
        false,
        Some(previous.clone()),
    );
    assert_eq!(replacement.install_on(&mut host), Ok(Installed::Recovered));

    assert_eq!(host.starts, 2);
    assert!(
        host.parked.is_some(),
        "the rebuilt world took the backend back"
    );
    assert_eq!(pose_of(&host.world), was);
    let built_from = host.world.resource::<BuiltFrom>().expect("tracked");
    let ids = |assets: &[WorldJsonlAsset]| assets.iter().map(|a| a.id.clone()).collect::<Vec<_>>();
    assert_eq!(ids(&built_from.0), ids(&previous));
}

#[test]
fn a_world_that_fails_before_graphics_init_gives_way_to_the_one_that_ran() {
    recovers(false);
}

#[test]
fn a_world_that_fails_after_graphics_init_gives_way_to_the_one_that_ran() {
    recovers(true);
}

#[test]
fn a_world_that_fails_with_nothing_to_rebuild_ends_the_run() {
    let mut host = Loop::running(scene([4.0, 2.0, -7.0]));
    host.failures = 1;
    let replacement = Replacement::new(scene([0.0, 1.0, 0.0]), tables(), true, None);
    assert!(replacement.install_on(&mut host).is_err());
}

#[test]
fn a_rebuild_that_also_fails_ends_the_run() {
    let (_tree, previous) = ran();
    let mut host = Loop::running(scene([4.0, 2.0, -7.0]));
    host.failures = 2;
    let replacement = Replacement::new(scene([0.0, 1.0, 0.0]), tables(), true, Some(previous));
    let error = replacement.install_on(&mut host).unwrap_err();
    assert!(error.contains("failed to restart"), "{error}");
}

#[test]
fn a_world_without_a_camera_takes_no_pose() {
    let mut world = World::new();
    world.add_component(camera_at([1.0, 1.0, 1.0], 0.0));
    let pose = pose_of(&world);
    let mut fresh = World::new();
    pose.apply(&mut fresh);
    assert_eq!(fresh.query::<Camera3D>().count(), 0);
}

#[test]
fn a_headless_backend_leaves_the_window_as_built() {
    let mut world = scene([0.0; 3]);
    size_window(&mut world, 0.0, 0.0);
    let window = world.query::<Window>().next().unwrap();
    assert_eq!((window.width, window.height), (1024, 768));
    size_window(&mut world, 640.0, 359.6);
    let window = world.query::<Window>().next().unwrap();
    assert_eq!((window.width, window.height), (640, 360));
}
