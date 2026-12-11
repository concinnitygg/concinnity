use std::sync::mpsc;

use concinnity_engine::budget::{MemoryBudget, ThreadBudget};
use concinnity_engine::components::FramePriority;
use concinnity_engine::settings::{QualityPreset, StoredSettings, UserGraphicsSettings};

use super::*;

fn camera_at(position: [f32; 3]) -> Camera3D {
    Camera3D {
        position,
        view_matrix: concinnity_engine::gfx::camera::view_matrix(position, 0.0, 0.0),
        fov_y_degrees: 60.0,
        near: 0.1,
        view_distance: Some(500.0),
        yaw: 0.25,
        pitch: -0.5,
        up: [0.0, 1.0, 0.0],
        desired_move: [0.0; 3],
        jump_requested: false,
        interact_requested: false,
        controller: None,
    }
}

fn state(hook: &ApiHook) -> std::sync::MutexGuard<'_, WorldSnapshot> {
    hook.shared.lock().expect("snapshot lock")
}

#[test]
fn a_verb_answers_from_the_ticked_snapshot() {
    let mut hook = ApiHook::new();
    let mut world = World::new();
    for _ in 0..3 {
        hook.tick(&mut world);
    }
    let reply = crate::api::catalog::run("state", serde_json::Map::new(), &hook.shared());
    assert_eq!(reply.expect("state answers")["frame"], 3);
}

#[test]
fn a_tick_snapshots_the_camera_budgets_memory_pressure_and_quality_preset() {
    let mut hook = ApiHook::new();
    let mut world = World::new();
    world.add_component(camera_at([1.0, 2.0, 3.0]));
    world.insert_resource(ThreadBudget {
        total_cores: 8,
        job_threads: 7,
        frame_priority: FramePriority::default(),
    });
    world.insert_resource(MemoryBudget::compute(Some(8 * 1024 * 1024 * 1024), 0));
    world.insert_resource(StreamingPressure {
        rss_bytes: 10,
        budget_bytes: 20,
        under_pressure: true,
    });
    world.insert_resource(StoredSettings {
        graphics: UserGraphicsSettings {
            graphics_quality: Some(QualityPreset::Ultra),
            ..Default::default()
        },
        ..Default::default()
    });
    hook.tick(&mut world);

    let state = state(&hook);
    let camera = state.camera.as_ref().expect("a camera snapshot");
    assert_eq!(camera.position, [1.0, 2.0, 3.0]);
    assert_eq!((camera.yaw, camera.pitch), (0.25, -0.5));
    assert_eq!(camera.view_distance, Some(500.0));
    let budget = state.budget.as_ref().expect("a budget snapshot");
    assert_eq!(budget.threads.total_cores, 8);
    assert_eq!(budget.memory.total_ram_mib, Some(8 * 1024));
    let pressure = state.streaming_pressure.expect("a pressure snapshot");
    assert_eq!((pressure.rss_bytes, pressure.budget_bytes), (10, 20));
    assert!(pressure.under_pressure);
    assert_eq!(state.quality_preset, Some(QualityPreset::Ultra));
}

#[test]
fn a_world_without_a_camera_budgets_or_settings_snapshots_none() {
    let mut hook = ApiHook::new();
    hook.tick(&mut World::new());

    let state = state(&hook);
    assert!(state.camera.is_none());
    assert!(state.budget.is_none());
    assert!(state.streaming_pressure.is_none());
    assert!(state.quality_preset.is_none());
}

#[test]
fn the_asset_census_refreshes_once_per_snapshot_interval() {
    let mut hook = ApiHook::new();
    let mut world = World::new();
    world.add_component(camera_at([0.0; 3]));
    let census = |hook: &ApiHook| -> u32 { state(hook).assets.iter().map(|a| a.count).sum() };

    hook.tick(&mut world);
    assert_eq!(census(&hook), 1);
    assert_eq!(state(&hook).system_count, world.system_count());

    world.add_component(camera_at([0.0; 3]));
    for _ in 1..SNAPSHOT_INTERVAL {
        hook.tick(&mut world);
    }
    assert_eq!(
        census(&hook),
        1,
        "the census is throttled between refreshes"
    );

    hook.tick(&mut world);
    assert_eq!(census(&hook), 2);
}

#[test]
fn world_jobs_run_and_backend_jobs_wait_for_a_parked_backend() {
    let mut hook = ApiHook::new();
    let (tx, rx) = mpsc::channel();
    let world_tx = tx.clone();
    hook.queue.push_world(Box::new(move |_, _| {
        world_tx.send("world").expect("send");
    }));
    hook.queue.push_backend(Box::new(move |_, _| {
        tx.send("backend").expect("send");
    }));

    hook.tick(&mut World::new());

    assert_eq!(rx.try_iter().collect::<Vec<_>>(), ["world"]);
    assert_eq!(hook.queue.take().backend.len(), 1);
    assert_eq!(hook.queue.frame(), 1);
}

#[test]
fn an_attached_shutdown_token_reaches_the_snapshot() {
    let mut hook = ApiHook::new();
    let shutdown = ShutdownToken::new();
    hook.attach_shutdown(shutdown.clone());

    state(&hook)
        .shutdown_token
        .as_ref()
        .expect("the attached token")
        .cancel();
    assert!(shutdown.is_canceled());
}
