use std::collections::VecDeque;
use std::io::{self, BufRead, BufReader, PipeReader, PipeWriter, Read, Write, pipe};
use std::net::TcpStream;
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use concinnity_engine::launch::LaunchArgs;
use concinnity_runtime::runloop::StopCause;
use concinnity_testing::TempTree;

use super::control::fake;
use super::projects::Projects;
use super::tools::{EnsureTools, GraphicsApi};
use super::*;
use crate::api::agent::token::Token;
use crate::api::backend::Services;
use crate::api::console::settings::LiveSettings;
use crate::api::instance::attend;
use crate::api::router::gate::Gate;
use crate::api::router::listen::{self, Port};
use crate::api::router::{NoPage, Router};
use crate::api::transport::server::Server;
use crate::gpu_lock::GpuLock;
use crate::session::{FakeApp, SessionEnd};
use crate::settings::ToolSettings;
use crate::vendor::Vendoring;

const LONG: Duration = Duration::from_secs(20);

// Where the hosted server keeps the demo. Nothing reads it.
const DEMO: &str = "kept/demo";

// A host on its own thread, opening one fake app after another, each in a
// child on a thread of its own.
struct Hosted {
    // The page's calls.
    calls: Calls,
    // An MCP client's.
    agent: Calls,
    thread: JoinHandle<()>,
    feed: Feed,
    // Removed with the host.
    _project: TempTree,
}

impl Hosted {
    fn opening(apps: impl Into<VecDeque<FakeApp>>) -> Self {
        Self::with_tools(apps, |_, _, _, _| Ok(()))
    }

    // A host on Vulkan whose shader tools `tools` checks.
    fn with_tools(apps: impl Into<VecDeque<FakeApp>>, tools: EnsureTools) -> Self {
        Self::on_api(apps, |_| Platform::Vulkan, tools)
    }

    // A host whose sessions would render with the API `graphics_api` gives,
    // and whose shader tools `tools` checks.
    fn on_api(
        apps: impl Into<VecDeque<FakeApp>>,
        graphics_api: GraphicsApi,
        tools: EnsureTools,
    ) -> Self {
        let mut apps = apps.into();
        let project = TempTree::new();
        let feed = Feed::default();
        let host = Host::new(
            Defaults {
                project: project.path().to_path_buf(),
                launch: LaunchArgs::NONE,
                projects: Projects::new([project.path().to_path_buf()]),
                demo: |_| Ok(DEMO.into()),
                settings: Arc::new(LiveSettings::new(ToolSettings::default(), None)),
                graphics_api,
                vendoring: Vendoring {
                    root: None,
                    host: None,
                },
                tools,
            },
            move |spec: &SessionSpec| {
                let app = apps
                    .pop_front()
                    .ok_or_else(|| io::Error::other("no such file"))?;
                fake::spawn(spec.clone(), app)
            },
            feed.clone(),
        );
        let calls = host.calls(Caller::Console);
        let agent = host.calls(Caller::Mcp);
        let thread = std::thread::spawn(move || host.run());
        Self {
            calls,
            agent,
            thread,
            feed,
            _project: project,
        }
    }

    fn send(&self, name: &str, arguments: &Value) -> Receiver<Value> {
        send_on(&self.calls, name, arguments)
    }

    fn call(&self, name: &str) -> Result<Value, String> {
        self.call_with(name, &json!({}))
    }

    fn call_with(&self, name: &str, arguments: &Value) -> Result<Value, String> {
        outcome(&self.send(name, arguments))
    }

    fn hang_up(self) {
        self.calls.hang_up();
        self.thread.join().expect("the host returned");
    }
}

// `name` called with `arguments` on `calls`.
fn send_on(calls: &Calls, name: &str, arguments: &Value) -> Receiver<Value> {
    let (sender, replies) = channel();
    let arguments = arguments.as_object().cloned().unwrap_or_default();
    let reply = Reply::new(move |result| sender.send(result).expect("the test waits"));
    calls.call(name, arguments, reply);
    replies
}

// A call's reply fields, or its error.
fn outcome(replies: &Receiver<Value>) -> Result<Value, String> {
    let result = replies.recv_timeout(LONG).expect("an answer");
    let text = result["content"][0]["text"].as_str().expect("text");
    let reply: Value = serde_json::from_str(text).expect("JSON");
    if result["isError"] == true {
        Err(reply["error"].as_str().expect("an error").to_string())
    } else {
        Ok(reply)
    }
}

fn stopping(frame: u64, cause: StopCause) -> FakeApp {
    FakeApp {
        stops: Some((frame, cause)),
        ..FakeApp::default()
    }
}

#[test]
fn with_no_session_only_status_and_open_answer() {
    let host = Hosted::opening([]);
    assert_eq!(host.call("session-status").expect("status")["open"], false);
    for name in ["state", "session-step", "session-close"] {
        assert_eq!(host.call(name), Err(NO_SESSION.to_string()), "{name}");
    }
    let refused = host.call_with("session-status", &json!({ "extra": 1 }));
    assert!(refused.unwrap_err().contains("extra"));
    let failed = host.call("session-open").unwrap_err();
    assert_eq!(failed, "the session did not open: no such file");
    host.hang_up();
}

#[test]
fn a_session_opens_steps_answers_verbs_and_closes_and_another_opens() {
    let host = Hosted::opening([FakeApp::default(), FakeApp::default()]);
    for _ in 0..2 {
        let opened = host.call("session-open").expect("opened");
        assert_eq!(opened["world"], "fake.jsonl");
        for pace in ["play", "bench", "demo"] {
            assert_eq!(opened[pace], false, "{pace}");
        }

        let before = host.call("session-status").expect("status");
        assert_eq!(before["open"], true);
        let step = host
            .call_with("session-step", &json!({ "frames": 150 }))
            .expect("stepped");
        assert_eq!(step["frames"], 150);
        let drawn = |v: &Value| v["frame"].as_u64().expect("a frame");
        assert!(drawn(&step) >= drawn(&before) + 150, "{before} {step}");
        assert!(host.call("state").expect("a verb")["frame"].is_u64());

        let again = host.call("session-open").unwrap_err();
        assert!(again.contains("already open on fake.jsonl"), "{again}");

        let closed = host.call("session-close").expect("closed");
        assert_eq!(closed["end"], "closed");
        assert_eq!(closed["errors"], json!([]));
        assert_eq!(host.call("session-close"), Err(NO_SESSION.to_string()));
    }
    host.hang_up();
}

#[test]
fn a_hang_up_returns_once_a_closed_sessions_child_has_exited() {
    let lingers = Duration::from_millis(300);
    let host = Hosted::opening([FakeApp {
        lingers,
        ..FakeApp::default()
    }]);
    host.call("session-open").expect("opened");
    let closing = Instant::now();
    host.call("session-close").expect("closed");
    host.hang_up();
    assert!(
        closing.elapsed() >= lingers,
        "the host returned before the child exited"
    );
}

// Killing it would cut its exit short, so an open waits for it, and the calls
// made after the open wait behind it.
#[test]
fn an_open_waits_for_a_closed_sessions_child_to_exit() {
    let lingers = Duration::from_millis(300);
    let lingering = FakeApp {
        lingers,
        ..FakeApp::default()
    };
    let host = Hosted::opening([lingering, FakeApp::default()]);
    host.call("session-open").expect("opened");
    let closing = Instant::now();
    host.call("session-close").expect("closed");
    let open = host.send("session-open", &json!({}));
    let step = host.send("session-step", &json!({}));
    let status = host.call("session-status").expect("status answers at once");
    assert_eq!(status["open"], false);
    assert_eq!(status["opening"], true, "it says an open is waiting");
    outcome(&open).expect("another opens");
    assert!(
        closing.elapsed() >= lingers,
        "the open went ahead before the child exited"
    );
    outcome(&step).expect("the new session steps");
    host.hang_up();
}

// A restart waits the same way, and goes ahead of an open asked for after it.
#[test]
fn a_restart_waits_for_its_sessions_child_to_exit() {
    let lingers = Duration::from_millis(300);
    let lingering = FakeApp {
        lingers,
        ..FakeApp::default()
    };
    let host = Hosted::opening([lingering, FakeApp::default()]);
    host.call("session-open").expect("opened");
    let restarting = Instant::now();
    let restart = host.send("session-restart", &json!({}));
    // The open is asked for while the restart waits.
    concinnity_testing::eventually("the restarted session to end", || {
        let status = host.call("session-status").expect("status");
        (status["open"] == false).then_some(())
    });
    let open = host.send("session-open", &json!({}));
    outcome(&restart).expect("reopened");
    assert!(
        restarting.elapsed() >= lingers,
        "the restart went ahead before the child exited"
    );
    let refused = outcome(&open).unwrap_err();
    assert!(refused.contains("already open"), "{refused}");
    host.hang_up();
}

#[test]
fn a_session_says_when_it_benchmarks_and_when_it_is_the_demos() {
    let host = Hosted::opening([FakeApp::default(), FakeApp::default()]);
    let bench = host
        .call_with("session-open", &json!({ "app": "Arena", "bench": true }))
        .expect("opened");
    assert_eq!(bench["bench"], true);
    assert_eq!(
        (&bench["app"], &bench["file"]),
        (&json!("Arena"), &Value::Null)
    );
    assert_eq!(bench["play"], true, "a benchmark draws freely");
    assert_eq!(bench["demo"], false);
    let closed = host.call("session-close").expect("closed");
    assert_eq!(closed["app"], "Arena", "an ended session says what it ran");

    let demo = host
        .call_with("session-open", &json!({ "demo": true, "play": true }))
        .expect("opened");
    assert_eq!(demo["demo"], true);
    assert_eq!(demo["project"], DEMO);
    assert_eq!(demo["play"], true);
    assert_eq!(demo["bench"], false);
    host.call("session-close").expect("closed");
    host.hang_up();
}

// The page hears of each session as it opens and as it ends, however it ends.
#[test]
fn the_feed_hears_each_session_open_and_end() {
    let refuses = FakeApp {
        refuses: Some("no window platform"),
        ..FakeApp::default()
    };
    let host = Hosted::opening([FakeApp::default(), FakeApp::default(), refuses]);
    host.call("session-open").expect("opened");
    host.call("session-close").expect("closed");
    host.call("session-open").expect("opened");
    host.call("shutdown").expect("the verb answers");
    while host.call("session-step").is_ok() {}
    host.call("session-open").expect_err("refused");
    host.call("session-close").expect("the report is read");
    let statuses: Vec<Value> = events(&host.feed, "session")
        .iter()
        .map(|event| event["status"].clone())
        .collect();
    let states: Vec<(&Value, Option<&str>)> = statuses
        .iter()
        .map(|status| (&status["open"], status["state"].as_str()))
        .collect();
    let (open, shut) = (&json!(true), &json!(false));
    assert_eq!(
        states,
        [
            (open, Some("starting")),
            (open, Some("running")),
            (open, Some("stopping")),
            (shut, Some("ended")),
            (open, Some("starting")),
            (open, Some("running")),
            (shut, Some("ended")),
            (open, Some("starting")),
            (shut, Some("ended")),
            (shut, Some("ended")),
        ],
        "{statuses:?}"
    );
    assert_eq!(statuses[1]["world"], "fake.jsonl");
    assert_eq!(statuses[3]["end"], "closed");
    assert_eq!(statuses[3]["stop"], "close");
    // A session that ended by itself is reported as `session-status` does,
    // and a failed start keeps that report.
    let ended = statuses[6]["ended"].as_str().expect("how it ended");
    assert!(ended.starts_with("the app shut down"), "{ended}");
    assert_eq!(statuses[8]["ended"], ended);
    assert_eq!(
        statuses[9]["end"], "the app shut down",
        "the report as it was read"
    );
    assert!(statuses[9].get("ended").is_none(), "and then cleared");
    host.hang_up();
}

// Every event of `kind` the feed has kept.
fn events(feed: &Feed, kind: &str) -> Vec<Value> {
    feed.subscribe()
        .backlog
        .iter()
        .map(|text| serde_json::from_str::<Value>(text).expect("JSON"))
        .filter(|event| event["kind"] == kind)
        .collect()
}

// Each open is a run of status lines that says how it went, and then that the
// session is over, whether it was closed or the app ended by itself.
#[test]
fn the_feed_hears_how_each_open_went() {
    let host = Hosted::opening([FakeApp::default(), FakeApp::default()]);
    let play = json!({ "app": "Arena", "play": true });
    host.call_with("session-open", &play).expect("opened");
    host.call("session-close").expect("closed");
    host.call_with("session-open", &play).expect("opened");
    host.call("shutdown").expect("the verb answers");
    concinnity_testing::eventually("the app to end", || {
        let status = host.call("session-status").expect("status");
        (status["open"] == false).then_some(())
    });
    host.call("session-open").expect_err("no more apps");
    let lines = events(&host.feed, "status");
    let runs: Vec<(&Value, &Value, &Value)> = lines
        .iter()
        .map(|line| (&line["run"], &line["state"], &line["line"]))
        .collect();
    assert_eq!(
        runs,
        [
            (&json!(1), &json!("running"), &json!(fake::COOKING)),
            (&json!(1), &json!("done"), &json!("Playing Arena")),
            (&json!(1), &json!("done"), &json!("Stopped Arena")),
            (&json!(2), &json!("running"), &json!(fake::COOKING)),
            (&json!(2), &json!("done"), &json!("Playing Arena")),
            (&json!(2), &json!("done"), &json!("Stopped Arena")),
            (
                &json!(3),
                &json!("failed"),
                &json!("the session did not open: no such file")
            ),
        ],
        "the child's lines are the open's run"
    );
    host.hang_up();
}

#[test]
fn a_missing_shader_tool_refuses_the_open_naming_its_component() {
    let host = Hosted::with_tools([FakeApp::default()], |_, webgpu, _, _| {
        assert!(!webgpu);
        Err(MissingTool {
            component: "dxc",
            reason: "dxc is not installed".to_string(),
        })
    });
    let result = host
        .send("session-open", &json!({}))
        .recv_timeout(LONG)
        .expect("an answer");
    assert_eq!(result["isError"], true);
    let reply: Value =
        serde_json::from_str(result["content"][0]["text"].as_str().expect("text")).expect("JSON");
    assert_eq!(reply["code"], "missing_tool");
    assert_eq!(reply["component"], "dxc");
    assert_eq!(reply["error"], "session-open: dxc is not installed");
    assert_eq!(host.call("session-status").expect("status")["open"], false);
    let failed = events(&host.feed, "status");
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0]["state"], "failed");
    host.hang_up();
}

// Installing is on, as it is by default.
#[test]
fn the_pages_open_installs_a_missing_tool() {
    let host = Hosted::with_tools([FakeApp::default()], |_, _, install, _| {
        assert!(install, "the page installs");
        Ok(())
    });
    host.call("session-open").expect("opened");
    host.hang_up();
}

#[test]
fn an_mcp_open_installs_nothing_and_says_where_to_install() {
    let host = Hosted::with_tools([FakeApp::default()], |_, _, install, _| {
        assert!(!install, "an MCP client installs nothing");
        Err(MissingTool {
            component: "dxc",
            reason: "dxc is not installed".to_string(),
        })
    });
    let result = send_on(&host.agent, "session-open", &json!({}))
        .recv_timeout(LONG)
        .expect("an answer");
    let reply: Value =
        serde_json::from_str(result["content"][0]["text"].as_str().expect("text")).expect("JSON");
    assert_eq!(reply["code"], "missing_tool");
    assert_eq!(reply["component"], "dxc");
    let error = reply["error"].as_str().expect("an error");
    assert!(error.ends_with("from the server's page"), "{error}");
    let failed = events(&host.feed, "status");
    assert_eq!(failed[0]["line"], "session-open: dxc is not installed");
    host.hang_up();
}

#[test]
fn a_session_that_would_render_with_webgpu_needs_tint_though_its_open_names_no_api() {
    let host = Hosted::on_api(
        [FakeApp::default()],
        |spec| {
            assert_eq!(spec.launch.graphics_api, None);
            Platform::WebGpu
        },
        |_, webgpu, _, _| {
            assert!(webgpu);
            Err(MissingTool {
                component: "tint",
                reason: "tint is not installed".to_string(),
            })
        },
    );
    let refused = host.call("session-open").expect_err("tint is missing");
    assert_eq!(refused, "session-open: tint is not installed");
    host.hang_up();
}

// Open with `arguments` from the page or an agent on a host that checks
// whether the session shows a loading window.
fn opens_loading(from_page: bool, arguments: &Value, checks: GraphicsApi) {
    let host = Hosted::on_api([FakeApp::default()], checks, |_, _, _, _| Ok(()));
    let calls = if from_page { &host.calls } else { &host.agent };
    outcome(&send_on(calls, "session-open", arguments)).expect("it opens");
    host.hang_up();
}

// Only the page's plays and benchmarks show their cook in a loading window.
#[test]
fn only_the_pages_plays_show_a_loading_window() {
    fn loading(spec: &SessionSpec) -> Platform {
        assert!(spec.loading, "{spec:?}");
        Platform::Vulkan
    }
    fn plain(spec: &SessionSpec) -> Platform {
        assert!(!spec.loading, "{spec:?}");
        Platform::Vulkan
    }
    opens_loading(true, &json!({"play": true}), loading);
    opens_loading(true, &json!({"bench": true}), loading);
    opens_loading(true, &json!({}), plain);
    opens_loading(false, &json!({"play": true}), plain);
}

// The loading windows of the sessions the restart test's host opened.
static RESTART_LOADING: Mutex<Vec<bool>> = Mutex::new(Vec::new());

// An MCP client's restart of a session the page played, open or over, opens
// it again as its own open would, with no loading window.
#[test]
fn an_mcp_restart_of_a_pages_play_shows_no_loading_window() {
    fn note(spec: &SessionSpec) -> Platform {
        RESTART_LOADING
            .lock()
            .expect("unpoisoned")
            .push(spec.loading);
        Platform::Vulkan
    }
    let apps = [FakeApp::default(), FakeApp::default(), FakeApp::default()];
    let host = Hosted::on_api(apps, note, |_, _, _, _| Ok(()));
    host.call_with("session-open", &json!({ "play": true }))
        .expect("opened");
    let restarted = outcome(&send_on(&host.agent, "session-restart", &json!({})));
    assert_eq!(restarted.expect("reopened")["play"], true);
    host.call("session-close").expect("closed");
    outcome(&send_on(&host.agent, "session-restart", &json!({}))).expect("reopened");
    assert_eq!(
        *RESTART_LOADING.lock().expect("unpoisoned"),
        [true, false, false]
    );
    host.hang_up();
}

// A close while a restart is stopping the session ends it for good.
#[test]
fn a_close_calls_off_a_restart_under_way() {
    let slow = FakeApp {
        frame: Duration::from_millis(200),
        ..FakeApp::default()
    };
    let host = Hosted::opening([slow, FakeApp::default()]);
    host.call("session-open").expect("opened");
    let restart = host.send("session-restart", &json!({}));
    let closed = host.call("session-close").expect("closed");
    assert_eq!(closed["end"], "closed");
    assert_eq!(closed["stop"], "close");
    let refused = outcome(&restart).unwrap_err();
    assert!(refused.starts_with("the restart was stopped"), "{refused}");
    assert_eq!(host.call("session-status").expect("status")["open"], false);
    host.hang_up();
}

#[test]
fn an_app_that_cannot_start_fails_the_open_and_leaves_the_host_idle() {
    let refuses = FakeApp {
        refuses: Some("no window platform"),
        ..FakeApp::default()
    };
    let host = Hosted::opening([refuses, FakeApp::default()]);
    let failed = host.call("session-open").unwrap_err();
    assert_eq!(failed, "the session did not start: no window platform");
    host.call("session-open").expect("the next one opens");
    host.hang_up();
}

#[test]
fn hanging_up_during_a_session_shuts_the_app_down_and_returns() {
    let host = Hosted::opening([FakeApp::default()]);
    host.call("session-open").expect("opened");
    host.hang_up();
}

#[test]
fn an_app_that_ends_by_itself_returns_the_host_to_idle() {
    let host = Hosted::opening([FakeApp::default(), FakeApp::default()]);
    host.call("session-open").expect("opened");
    host.call("shutdown").expect("the verb answers");

    // Whether it arrives before or after the app is gone, the next step fails.
    while host.call("session-step").is_ok() {}
    let status = host.call("session-status").expect("status");
    assert_eq!(status["open"], false);
    let ended = status["ended"].as_str().expect("how it ended");
    assert!(ended.starts_with("the app shut down"), "{ended}");

    host.call("session-open").expect("another opens");
    let status = host.call("session-status").expect("status");
    assert_eq!(status["open"], true);
    host.hang_up();
}

#[test]
fn a_lost_device_fails_the_call_in_flight_and_is_reported_until_the_next_open() {
    let lost = StopCause::DeviceLost("removed".to_string());
    let host = Hosted::opening([stopping(10, lost), FakeApp::default()]);
    host.call("session-open").expect("opened");

    let step = host.call_with("session-step", &json!({ "frames": 1000 }));
    let failed = step.unwrap_err();
    assert!(failed.starts_with("device lost (removed)"), "{failed}");
    assert!(failed.contains("session-open"), "{failed}");
    assert_eq!(host.call("state").unwrap_err(), failed);
    assert_eq!(
        host.call("session-status").expect("status")["ended"],
        failed
    );

    host.call("session-open").expect("the next one opens");
    host.call("session-close").expect("closed");
    let status = host.call("session-status").expect("status");
    assert_eq!(status, json!({ "ok": true, "open": false }));
    host.hang_up();
}

#[test]
fn an_app_that_ends_on_its_first_frame_fails_the_open_with_the_reason() {
    let host = Hosted::opening([stopping(1, StopCause::WindowClosed)]);
    let failed = host.call("session-open").unwrap_err();
    assert!(failed.starts_with("the window was closed"), "{failed}");
    host.hang_up();
}

fn shut_down_after_an_error(frame: Duration) -> Hosted {
    let host = Hosted::opening([FakeApp {
        frame,
        logs: Some("a texture is missing"),
        ..FakeApp::default()
    }]);
    host.call("session-open").expect("opened");
    host.call("shutdown").expect("the verb answers");
    host
}

// The close that follows a shutdown answers the same, and once.
fn close_reports_the_shutdown(host: Hosted) {
    let closed = host.call("session-close").expect("closed");
    assert_eq!(closed["end"], "the app shut down");
    assert_eq!(closed["errors"][0]["message"], "a texture is missing");
    assert_eq!(host.call("session-close"), Err(NO_SESSION.to_string()));
    let status = host.call("session-status").expect("status");
    assert_eq!(status, json!({ "ok": true, "open": false }));
    host.hang_up();
}

#[test]
fn closing_while_the_app_shuts_down_reports_the_shutdown() {
    // The app is still in its last frame when the close arrives.
    close_reports_the_shutdown(shut_down_after_an_error(Duration::from_millis(200)));
}

#[test]
fn closing_after_the_app_has_shut_down_reports_the_shutdown() {
    let host = shut_down_after_an_error(Duration::ZERO);
    while host.call("session-status").expect("status")["open"] == true {
        std::thread::yield_now();
    }
    close_reports_the_shutdown(host);
}

#[test]
fn a_failed_open_keeps_the_last_sessions_report() {
    let lost = FakeApp {
        logs: Some("a texture is missing"),
        ..stopping(10, StopCause::DeviceLost("removed".to_string()))
    };
    let refuses = FakeApp {
        refuses: Some("no window platform"),
        ..FakeApp::default()
    };
    let host = Hosted::opening([lost, refuses]);
    host.call("session-open").expect("opened");
    let step = host.call_with("session-step", &json!({ "frames": 1000 }));
    step.expect_err("the device is lost");

    let failed = host.call("session-open").unwrap_err();
    assert!(failed.contains("did not start"), "{failed}");
    let failed = host.call("session-open").unwrap_err();
    assert!(failed.contains("did not open"), "{failed}");

    let closed = host.call("session-close").expect("closed");
    assert_eq!(closed["end"], "device lost (removed)");
    assert_eq!(closed["errors"][0]["message"], "a texture is missing");
    host.hang_up();
}

// A panic crashes the session's child alone: the call in flight and the status
// say how it exited, the GPU is free again, and the host opens another.
#[test]
fn an_app_that_panics_crashes_its_child_and_the_host_goes_on() {
    let dir = TempTree::new();
    let gpu = dir.join("gpu.lock");
    let host = Hosted::opening([
        FakeApp {
            panics: Some(10),
            gpu: Some(gpu.clone()),
            ..FakeApp::default()
        },
        FakeApp::default(),
    ]);
    host.call("session-open").expect("opened");
    GpuLock::take_at(&gpu).expect_err("the session holds it");

    let crashed = host
        .call_with("session-step", &json!({ "frames": 1000 }))
        .unwrap_err();
    assert_eq!(crashed, "the app crashed: exited with code 101 (a panic)");
    let status = loop {
        let status = host.call("session-status").expect("status");
        if status["open"] == false {
            break status;
        }
    };
    assert_eq!(status["state"], "crashed");
    assert_eq!(status["exit"]["code"], 101);
    assert!(status["stderr_tail"].is_array(), "{status}");
    let lines = events(&host.feed, "status");
    let last = lines.last().expect("a status line");
    assert_eq!(
        (&last["state"], &last["line"]),
        (&json!("failed"), &json!(crashed))
    );
    drop(GpuLock::take_at(&gpu).expect("the GPU is free"));

    host.call("session-open").expect("another opens");
    host.hang_up();
}

// An open asked for while another opens waits for that one's outcome.
#[test]
fn an_open_while_another_opens_waits_for_it() {
    let refuses = FakeApp {
        refuses: Some("no window platform"),
        ..FakeApp::default()
    };
    let host = Hosted::opening([refuses, FakeApp::default(), FakeApp::default()]);
    let first = host.send("session-open", &json!({}));
    let second = host.send("session-open", &json!({}));
    let third = host.send("session-open", &json!({}));
    let failed = outcome(&first).unwrap_err();
    assert!(failed.contains("no window platform"), "{failed}");
    outcome(&second).expect("the next opens once the first failed");
    let refused = outcome(&third).unwrap_err();
    assert!(refused.contains("already open"), "{refused}");
    host.hang_up();
}

#[test]
fn frames_that_keep_failing_are_named_as_the_end() {
    let host = Hosted::opening([stopping(10, StopCause::FramesFailed)]);
    host.call("session-open").expect("opened");
    let step = host.call_with("session-step", &json!({ "frames": 1000 }));
    let failed = step.unwrap_err();
    assert!(failed.starts_with("rendering failed"), "{failed}");
    let closed = host.call("session-close").expect("closed");
    assert_eq!(closed["end"], SessionEnd::FramesFailed.to_string());
    host.hang_up();
}

// The client that spawned `cn mcp` closing stdin ends the host.
#[test]
fn a_stdin_that_ends_ends_the_host() {
    let host = Hosted::opening([]);
    let server = Server::new(tools::list(Caller::Mcp), host.agent.clone());
    attend(&server, || host.agent.hang_up(), io::empty(), io::sink());
    host.thread.join().expect("the host returned");
}

// A client on the stdio transport, over pipes.
struct Piped {
    input: PipeWriter,
    output: BufReader<PipeReader>,
}

impl Piped {
    fn connect(server: &Arc<Server<Calls>>, calls: &Calls) -> Self {
        let (read, input) = pipe().expect("stdin");
        let (output, write) = pipe().expect("stdout");
        let (server, calls) = (Arc::clone(server), calls.clone());
        std::thread::spawn(move || {
            attend(&server, || calls.hang_up(), BufReader::new(read), write);
        });
        Self {
            input,
            output: BufReader::new(output),
        }
    }

    fn send(&mut self, id: u64, method: &str, params: &Value) {
        let message = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });
        writeln!(self.input, "{message}").expect("sent");
    }

    fn receive(&mut self) -> Value {
        let mut line = String::new();
        self.output.read_line(&mut line).expect("a line");
        serde_json::from_str(&line).expect("JSON")
    }
}

fn post(port: u16, token: &Token, message: &Value) -> Value {
    let body = message.to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connected");
    write!(
        stream,
        "POST /mcp HTTP/1.1\r\nHost: localhost:{port}\r\nAuthorization: Bearer {}\r\n\
         Content-Length: {}\r\n\r\n{body}",
        token.as_str(),
        body.len()
    )
    .expect("sent");
    let mut response = String::new();
    stream.read_to_string(&mut response).expect("a response");
    let (_, body) = response.split_once("\r\n\r\n").expect("a body");
    serde_json::from_str(body).expect("JSON")
}

// While a long step runs the protocol still answers, and a call made over HTTP
// and one made over stdio each get their own reply.
#[test]
fn each_transport_gets_its_replies_and_a_long_call_holds_up_no_protocol_message() {
    let slow = FakeApp {
        frame: Duration::from_millis(5),
        ..FakeApp::default()
    };
    let host = Hosted::opening([slow]);
    let server = Arc::new(Server::new(tools::list(Caller::Mcp), host.agent.clone()));
    let listener = listen::bind(Port::Exact(0)).expect("a free port");
    let port = listener.local_addr().expect("its address").port();
    let token = Token::generate().expect("a token");
    let router = Router::new(
        Gate::new(port, token.clone(), Token::generate().unwrap(), false),
        &token,
        Services::admitting(
            Server::new(tools::list(Caller::Mcp), host.agent.clone()),
            Server::new(tools::list(Caller::Mcp), host.agent.clone()),
        ),
        Arc::new(NoPage),
    );
    listen::spawn(listener, Arc::new(router)).expect("listening");
    let mut client = Piped::connect(&server, &host.agent);

    client.send(1, "tools/call", &json!({ "name": "session-open" }));
    assert_eq!(client.receive()["id"], 1);

    let step = json!({ "name": "session-step", "arguments": { "frames": 100 } });
    client.send(2, "tools/call", &step);
    client.send(3, "ping", &Value::Null);
    assert_eq!(client.receive()["id"], 3, "the ping overtakes the step");

    let status = json!({
        "jsonrpc": "2.0", "id": "over-http", "method": "tools/call",
        "params": { "name": "session-status" },
    });
    let reply = post(port, &token, &status);
    assert_eq!(reply["id"], "over-http");
    assert_eq!(client.receive()["id"], 2);

    // The client closing its end ends the host, with the session still open.
    drop(client);
    host.thread.join().expect("the host returned");
}

// The page tells a worker's look, which gives way to it, from a session
// someone plays.
#[test]
fn a_session_a_worker_opened_to_look_is_reported_as_one() {
    let host = Hosted::opening([FakeApp::default(), FakeApp::default()]);
    let look = Calls {
        caller: Caller::Look,
        ..host.calls.clone()
    };
    outcome(&send_on(&look, "session-open", &json!({}))).expect("opened");
    assert_eq!(host.call("session-status").unwrap()["look"], true);
    host.call("session-close").expect("closed");
    host.call("session-open").expect("opened");
    assert_eq!(host.call("session-status").unwrap()["look"], false);
    host.call("session-close").expect("closed");
    host.hang_up();
}
