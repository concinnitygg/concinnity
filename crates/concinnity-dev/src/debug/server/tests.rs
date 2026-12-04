use std::io::{Read, Write};
use std::sync::mpsc;

use concinnity_engine::budget::{MemoryBudget, ThreadBudget};
use concinnity_engine::components::FramePriority;
use concinnity_engine::settings::{QualityPreset, StoredSettings, UserGraphicsSettings};
use serde_json::Value;

use super::*;

// A server on an ephemeral loopback port, and that port.
fn server() -> (DebugServer, u16) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback");
    let port = listener.local_addr().expect("bound address").port();
    (DebugServer::listen(listener).expect("listen"), port)
}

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

fn state(server: &DebugServer) -> std::sync::MutexGuard<'_, DebugState> {
    server.shared.lock().expect("snapshot lock")
}

// Call the verb `name` over a real connection and return its reply object.
fn call(port: u16, name: &str) -> Value {
    let body =
        format!(r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"{name}"}}}}"#);
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
    write!(
        stream,
        "POST /mcp HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .expect("send request");
    let mut response = String::new();
    stream.read_to_string(&mut response).expect("read response");
    let (head, body) = response.split_once("\r\n\r\n").expect("a header block");
    assert!(head.starts_with("HTTP/1.1 200 OK"), "{head}");
    let parsed: Value = serde_json::from_str(body).expect("a JSON-RPC response");
    let text = parsed["result"]["content"][0]["text"]
        .as_str()
        .expect("a text reply");
    serde_json::from_str(text).expect("a JSON reply")
}

#[test]
fn a_request_over_a_socket_answers_from_the_ticked_snapshot() {
    let (mut server, port) = server();
    let mut world = World::new();
    for _ in 0..3 {
        server.tick(&mut world);
    }

    let reply = call(port, "state");
    assert_eq!(reply["ok"], Value::Bool(true));
    assert_eq!(reply["frame"], Value::from(3));
}

#[test]
fn a_stalled_client_does_not_hold_up_the_next_one() {
    let (_server, port) = server();
    let _stalled = TcpStream::connect(("127.0.0.1", port)).expect("connect");
    drop(TcpStream::connect(("127.0.0.1", port)).expect("connect"));

    assert_eq!(call(port, "ping")["pong"], Value::Bool(true));
}

// A child process that inherited the connection holds it open past the
// server's own close; the reply still ends where the server ends it.
#[test]
fn a_reply_ends_while_another_handle_holds_the_connection() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback");
    let mut client =
        TcpStream::connect(listener.local_addr().expect("bound address")).expect("connect");
    let (accepted, _) = listener.accept().expect("accept");
    let inherited = accepted.try_clone().expect("clone");
    let body = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
    write!(
        client,
        "POST /mcp HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .expect("send request");
    client
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("read timeout");

    let server = AppServer::new(Arc::new(Mutex::new(DebugState::default())));
    handle_conn(accepted, &server).expect("serve");
    let mut response = String::new();
    client
        .read_to_string(&mut response)
        .expect("read to the end");

    assert!(response.starts_with("HTTP/1.1 200 OK"), "{response}");
    drop(inherited);
}

#[test]
fn a_tick_snapshots_the_camera_budgets_memory_pressure_and_quality_preset() {
    let (mut server, _) = server();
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
            quality_preset: Some(QualityPreset::Ultra),
            ..Default::default()
        },
        ..Default::default()
    });
    server.tick(&mut world);

    let state = state(&server);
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
    let (mut server, _) = server();
    server.tick(&mut World::new());

    let state = state(&server);
    assert!(state.camera.is_none());
    assert!(state.budget.is_none());
    assert!(state.streaming_pressure.is_none());
    assert!(state.quality_preset.is_none());
}

#[test]
fn the_asset_census_refreshes_once_per_snapshot_interval() {
    let (mut server, _) = server();
    let mut world = World::new();
    world.add_component(camera_at([0.0; 3]));
    let census =
        |server: &DebugServer| -> u32 { state(server).assets.iter().map(|a| a.count).sum() };

    server.tick(&mut world);
    assert_eq!(census(&server), 1);
    assert_eq!(state(&server).system_count, world.system_count());

    world.add_component(camera_at([0.0; 3]));
    for _ in 1..SNAPSHOT_INTERVAL {
        server.tick(&mut world);
    }
    assert_eq!(
        census(&server),
        1,
        "the census is throttled between refreshes"
    );

    server.tick(&mut world);
    assert_eq!(census(&server), 2);
}

#[test]
fn world_jobs_run_and_backend_jobs_wait_for_a_parked_backend() {
    let (mut server, _) = server();
    let (tx, rx) = mpsc::channel();
    let world_tx = tx.clone();
    server.queue.push_world(Box::new(move |_, _| {
        world_tx.send("world").expect("send");
    }));
    server.queue.push_backend(Box::new(move |_, _| {
        tx.send("backend").expect("send");
    }));

    server.tick(&mut World::new());

    assert_eq!(rx.try_iter().collect::<Vec<_>>(), ["world"]);
    assert_eq!(server.queue.take().backend.len(), 1);
    assert_eq!(server.queue.frame(), 1);
}

#[test]
fn an_attached_shutdown_token_reaches_the_snapshot() {
    let (mut server, _) = server();
    let shutdown = ShutdownToken::new();
    server.attach_shutdown(shutdown.clone());

    state(&server)
        .shutdown_token
        .as_ref()
        .expect("the attached token")
        .cancel();
    assert!(shutdown.is_canceled());
}
