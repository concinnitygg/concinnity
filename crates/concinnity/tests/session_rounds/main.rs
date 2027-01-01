//! End to end: one process opening and closing sessions, the way
//! `cn mcp` does. A world is opened, stepped, asked a few verbs and
//! closed, over and over; then an application is cooked and played, a world is
//! ray traced while its meshes stream in, a session loses its device, and
//! another opens after it. Last, a spawned server does the same over its pipes.
//!
//! Each session must log no errors and leave the process no project, and the heap
//! must settle once the first round has filled the process's caches. A host that
//! can open no window or renderer skips the suite.

mod server;
#[path = "../session_support/mod.rs"]
mod session_support;

use std::io;
use std::path::Path;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use concinnity::dev::{Driver, GpuLock, Session, SessionEnd, SessionSpec, Source};
use concinnity_engine::launch::LaunchArgs;
use concinnity_engine::render::frame::submit::{failed_frames, lose_device_on_next_draw};
use concinnity_testing::TempTree;
use concinnity_testing::suite::{self, Report};
use serde_json::{Value, json};
use session_support::{no_errors, no_renderer, own_home};

const ROUNDS: usize = 5;
const FRAMES: u64 = 10;
// How far the live heap may end above where the first round left it.
const HEAP_GROWTH: u64 = 2 * 1024 * 1024;
// How long a session's child whose server was killed may take to end itself:
// its watchdog's grace, and a margin for a slow host.
const ORPHAN_ENDS: Duration = Duration::from_secs(20);

const APP: &str = "app.jsonl";
const WORLD: &str = r#"["AppConfig",{"name":"Rounds"}]
["Window",{"title":"Rounds","width":640,"height":360}]
["Camera3D",{"position":[0.0,2.0,6.0]}]
["DirectionalLight",{"direction":[-0.4,0.7,0.5]}]
["GraphicsConfig",{"indirect_lighting":{"technique":"ssgi"}}]
["ProceduralMesh",{"$id":"block","generator":"box","half_extents":[0.5,0.5,0.5]}]
["Material",{"$id":"painted","roughness":0.4,"tint":[0.2,0.35,0.7]}]
["Prop",{"mesh":"block","material":"painted","position":[0.0,0.5,0.0]}]
"#;
// A pool and a pane, which trace, over a floor that streams in once the world
// is already drawing.
const TRACED: &str = "assets/traced.jsonl";
const TRACED_WORLD: &str = r#"["Window",{"title":"Traced","width":640,"height":360}]
["Camera3D",{"position":[0.0,2.2,9.0],"pitch":-0.14}]
["DirectionalLight",{"direction":[-0.4,0.7,0.5]}]
["GraphicsConfig",{"indirect_lighting":{"technique":"ssgi"}}]
["StreamingConfig",{"mesh_budget":1}]
["ProceduralMesh",{"$id":"slab","generator":"box","half_extents":[12.0,0.1,12.0]}]
["Prop",{"mesh":"slab","position":[0.0,-0.1,0.0]}]
["WaterSurface",{"center":[4.0,0.02,3.0],"extent":[2.0,2.0],"subdivisions":32}]
["GlassPanel",{"center":[0.0,1.2,2.0],"half_size":[1.2,1.0],"opacity":0.35}]
"#;

// Counts the ticks Space is held in, and saves the count at each.
const SAVES: &str = "assets/saves.jsonl";
const SAVING_WORLD: &str = r#"["AppConfig",{"name":"Saves"}]
["Window",{"title":"Saves","width":640,"height":360}]
["Camera3D",{"position":[0.0,2.0,6.0]}]
["Variables",{"vars":[{"name":"held","value":{"int":0}}]}]
["Behavior",{"on":"tick","do":[{"if":{"cond":{"held":"Space"},"then":[{"set":{"var":"held","value":{"int":1},"add":true}},{"save":null}]}}]}]
"#;

fn main() -> ExitCode {
    suite::harness(run)
}

fn run() -> Report {
    let home = own_home();
    // SAFETY: the suite's first act on the main thread, before any thread
    // starts.
    unsafe { concinnity::dev::use_vendored() };
    let _lease = concinnity_testing::gpu_lease();

    let project = TempTree::new();
    project.write(APP, WORLD.as_bytes());
    let mut report = Report::default();
    if let Err(e) = Session::open(spec(project.path())).and_then(|s| s.run(|_| ()))
        && let Some(why) = no_renderer(&e)
    {
        return Report::skipped(why);
    }

    let mut settled = None;
    for round in 1..=ROUNDS {
        let ran = visit(spec(project.path()));
        report.check(format!("round_{round}"), ran);
        let live = concinnity::memory::stats().map(|stats| stats.live_bytes);
        let settled = *settled.get_or_insert(live);
        report.check(format!("round_{round}_heap"), heap_held(settled, live));
    }
    let app = SessionSpec::new(project.path(), Source::App(None));
    report.check("cooks_and_plays_the_application", visit(app));
    project.write(TRACED, TRACED_WORLD.as_bytes());
    let traced = SessionSpec {
        launch: LaunchArgs {
            rt_reflections: Some(true),
            ..LaunchArgs::NONE
        },
        ..SessionSpec::new(project.path(), Source::File(TRACED.into()))
    };
    report.check("traces_a_world_that_streams_in", draws_every_frame(traced));
    project.write(SAVES, SAVING_WORLD.as_bytes());
    report.check("a_fresh_play_keeps_no_save", keeps_no_save(project.path()));
    report.check("loses_its_device", lose_device(project.path()));
    let next = visit(spec(project.path()));
    report.check("opens_after_a_lost_device", next);
    report.check(
        "a_spawned_server",
        server::drive(project.path(), home.path()),
    );
    report.check(
        "one_session_per_gpu",
        one_per_gpu(project.path(), home.path()),
    );
    report
}

fn spec(project: &Path) -> SessionSpec {
    SessionSpec::new(project, Source::File(APP.into()))
}

// Open a session, draw, call verbs that read and one that writes, and close it.
fn visit(spec: SessionSpec) -> Result<(), String> {
    let ran = Session::open(spec)
        .and_then(|session| session.run(use_session))
        .map_err(|e| did_not_run(&e))?;
    ran.value?;
    if ran.end != SessionEnd::Closed {
        return Err(format!("the session ended by itself: {}", ran.end));
    }
    no_errors(&ran.errors)?;
    no_project()
}

fn use_session(driver: &Driver) -> Result<(), String> {
    driver.frames(FRAMES)?;
    let state = driver.call("state", Value::Null)?;
    if state["frame"].as_u64().is_none_or(|frame| frame < FRAMES) {
        return Err(format!("the state is not of a drawn frame: {state}"));
    }
    driver.call("camera-set", json!({ "position": [1.0, 2.0, 5.0] }))?;
    driver.call("names", Value::Null)?;
    driver.frames(FRAMES)
}

fn draws_every_frame(spec: SessionSpec) -> Result<(), String> {
    let before = failed_frames();
    visit(spec)?;
    match failed_frames() - before {
        0 => Ok(()),
        failed => Err(format!("{failed} frames failed to draw")),
    }
}

// Play a world that saves, first as an agent does and then as a person: only
// the person's play is there the next time.
fn keeps_no_save(project: &Path) -> Result<(), String> {
    for (fresh, saved) in [(true, false), (false, false), (false, true), (true, false)] {
        let spec = SessionSpec {
            fresh,
            ..SessionSpec::new(project, Source::File(SAVES.into()))
        };
        let ran = Session::open(spec)
            .and_then(|session| session.run(hold_space))
            .map_err(|e| did_not_run(&e))?;
        let [first, last] = ran.value?;
        no_errors(&ran.errors)?;
        if (first > 0.0) != saved || last <= first {
            return Err(format!(
                "with fresh {fresh}, the count went from {first} to {last}"
            ));
        }
    }
    Ok(())
}

// The lowest and highest count of a short play that holds Space.
fn hold_space(driver: &Driver) -> Result<[f64; 2], String> {
    let asked = json!({
        "seconds": 0.5, "inputs": [{ "key": "Space", "at": 0.1 }], "variables": ["held"],
    });
    let played = driver.call("play", asked)?;
    let range = &played["ranges"]["variables"]["held"];
    match (range[0].as_f64(), range[1].as_f64()) {
        (Some(first), Some(last)) => Ok([first, last]),
        _ => Err(format!("the play read no count: {played}")),
    }
}

fn lose_device(project: &Path) -> Result<(), String> {
    let ran = Session::open(spec(project))
        .and_then(|session| {
            session.run(|driver| {
                driver.frames(1)?;
                lose_device_on_next_draw();
                match driver.frames(FRAMES) {
                    Ok(()) => Err("the frames drew on a lost device".to_string()),
                    Err(_) => Ok(()),
                }
            })
        })
        .map_err(|e| did_not_run(&e))?;
    ran.value?;
    if !matches!(ran.end, SessionEnd::DeviceLost(_)) {
        return Err(format!("the session ended as: {}", ran.end));
    }
    no_project()
}

// While a session is open here a server can open none. The server's own holds the
// GPU in turn, until the server is killed with it open. Its child then outlives
// it for a moment, until the OS ends it with the server or, on macOS, the
// child's own watchdog does, so the GPU is free once that is over.
fn one_per_gpu(project: &Path, home: &Path) -> Result<(), String> {
    let mut server = server::Spawned::start(project, home)?;
    let refused = Session::open(spec(project))
        .and_then(|session| session.run(|_| server.open()))
        .map_err(|e| did_not_run(&e))?;
    in_use(refused.value)?;
    server.open()?;
    in_use(Session::open(spec(project)).map_err(|e| e.to_string()))?;
    server.kill()?;
    freed()?;
    visit(spec(project))
}

// Wait for the GPU to be given up, for as long as a child whose server was
// killed has to end itself.
fn freed() -> Result<(), String> {
    let deadline = Instant::now() + ORPHAN_ENDS;
    loop {
        match GpuLock::take() {
            Ok(_) => return Ok(()),
            Err(e) if e.kind() == io::ErrorKind::ResourceBusy && Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(e) => return Err(format!("the GPU was not given up: {e}")),
        }
    }
}

fn in_use<T>(opened: Result<T, String>) -> Result<(), String> {
    match opened {
        Err(e) if e.contains("the GPU is in use") => Ok(()),
        Err(e) => Err(format!("refused for another reason: {e}")),
        Ok(_) => Err("two sessions are open at once".to_string()),
    }
}

fn did_not_run(e: &io::Error) -> String {
    format!("the session did not run: {e}")
}

fn no_project() -> Result<(), String> {
    match concinnity_api::project::tree() {
        None => Ok(()),
        Some(tree) => Err(format!("a project is still open: {tree:?}")),
    }
}

fn heap_held(settled: Option<u64>, live: Option<u64>) -> Result<(), String> {
    let (Some(settled), Some(live)) = (settled, live) else {
        return Err("the heap is not counted".to_string());
    };
    if live <= settled + HEAP_GROWTH {
        Ok(())
    } else {
        Err(format!("the heap went from {settled} to {live} bytes"))
    }
}
