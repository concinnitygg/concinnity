use std::sync::atomic::{AtomicBool, Ordering};

use concinnity_runtime::runloop::StopCause;
use serde_json::Value;

use super::*;

fn driver() -> Driver {
    Driver {
        shared: ApiHook::new().shared(),
        gate: Arc::new(FrameGate::default()),
        errors: ErrorLog::default(),
    }
}

#[test]
fn the_driver_runs_once_the_app_draws_and_its_return_closes_the_app() {
    let session = Session::fake(FakeApp::default());
    let shutdown = session.shutdown.clone();
    let ran = session
        .run(|driver| driver.frames(3).map(|()| driver.frames_drawn()))
        .expect("the app ran");

    assert_eq!(ran.value, Ok(3));
    assert_eq!(ran.end, SessionEnd::Closed);
    assert!(shutdown.is_canceled());
}

#[test]
fn an_app_that_fails_to_start_never_calls_the_driver() {
    let called = AtomicBool::new(false);
    let failed = Session::fake(FakeApp {
        refuses: Some("no window platform"),
        ..FakeApp::default()
    })
    .run(|_| called.store(true, Ordering::Relaxed));

    assert_eq!(failed.unwrap_err().to_string(), "no window platform");
    assert!(!called.load(Ordering::Relaxed));
}

#[test]
fn an_app_that_stops_before_its_first_frame_is_an_error() {
    let driver = driver();
    let stopped = alongside(
        &driver,
        &ShutdownToken::new(),
        || Ok(SessionEnd::Shutdown),
        || {},
        |_| (),
    );
    assert_eq!(
        stopped.unwrap_err().to_string(),
        "the app stopped before it drew a frame"
    );
}

#[test]
fn an_app_that_panics_while_starting_releases_the_driver_and_panics() {
    let driver = driver();
    let shutdown = ShutdownToken::new();
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        alongside(
            &driver,
            &shutdown,
            || -> io::Result<SessionEnd> { panic!("a system blew up") },
            || {},
            |_| (),
        )
    }));

    assert!(panicked.is_err());
    assert!(driver.gate.ended());
}

#[test]
fn a_call_after_the_app_stopped_fails_at_once() {
    let driver = driver();
    driver.gate.end();
    assert_eq!(
        driver.call("state", Value::Null),
        Err("state: the app has stopped".to_string())
    );
}

#[test]
fn arguments_that_are_not_an_object_are_refused() {
    let refused = driver().call("state", Value::from(3)).unwrap_err();
    assert!(refused.contains("must be an object"), "{refused}");
}

#[test]
fn an_app_that_stops_by_itself_ends_the_session_with_its_cause() {
    let ran = Session::fake(FakeApp {
        stops: Some((5, StopCause::DeviceLost("removed".to_string()))),
        ..FakeApp::default()
    })
    .run(|driver| (driver.until_stopped(), driver.end()))
    .expect("the app ran");

    let lost = SessionEnd::DeviceLost("removed".to_string());
    assert_eq!(ran.value, (Ok(()), Some(lost.clone())));
    assert_eq!(ran.end, lost);
}

// A verb whose work the app never reaches is told of the stop, with the reason
// in place, rather than left to time out.
#[test]
fn a_call_in_flight_when_the_app_stops_fails_with_the_end_known() {
    let ran = Session::fake(FakeApp {
        stops: Some((2, StopCause::WindowClosed)),
        ..FakeApp::default()
    })
    .run(|driver| {
        // A fake app parks no render backend, so this waits for one.
        let reply = driver.call("cull-status", Value::Null);
        (reply, driver.end())
    })
    .expect("the app ran");

    assert!(ran.value.0.is_err());
    assert_eq!(ran.value.1, Some(SessionEnd::WindowClosed));
}

#[test]
fn the_shutdown_verb_ends_the_session_as_a_shutdown() {
    let ran = Session::fake(FakeApp::default())
        .run(|driver| {
            driver.call("shutdown", Value::Null)?;
            driver.until_stopped()
        })
        .expect("the app ran");
    assert_eq!(ran.value, Ok(()));
    assert_eq!(ran.end, SessionEnd::Shutdown);
}

// The driver returning does not turn a shutdown already under way into a close.
#[test]
fn a_driver_returning_right_after_the_shutdown_verb_leaves_it_a_shutdown() {
    let ran = Session::fake(FakeApp {
        frame: std::time::Duration::from_millis(50),
        ..FakeApp::default()
    })
    .run(|driver| driver.call("shutdown", Value::Null))
    .expect("the app ran");
    assert!(ran.value.is_ok());
    assert_eq!(ran.end, SessionEnd::Shutdown);
}

#[test]
fn a_driver_that_panics_shuts_the_app_down_and_panics() {
    let session = Session::fake(FakeApp::default());
    let shutdown = session.shutdown.clone();
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        session.run(|driver| {
            driver.frames(1).expect("a frame");
            panic!("a case blew up");
        })
    }));

    let panic = panicked.expect_err("the driver's panic propagates");
    assert_eq!(panic.downcast_ref::<&str>(), Some(&"a case blew up"));
    assert!(shutdown.is_canceled());
}
