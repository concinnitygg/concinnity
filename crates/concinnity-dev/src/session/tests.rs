use std::sync::atomic::{AtomicBool, Ordering};

use super::*;

fn driver() -> Driver {
    Driver {
        shared: Arc::new(Mutex::new(DebugState::default())),
        gate: Arc::new(FrameGate::default()),
    }
}

// A run loop that passes the gate each frame until it is asked to shut down.
fn run_loop(driver: &Driver, shutdown: &ShutdownToken) {
    while !shutdown.is_canceled() {
        driver.gate.pass();
    }
}

#[test]
fn the_driver_runs_once_the_app_draws_and_its_return_shuts_the_app_down() {
    let driver = driver();
    let shutdown = ShutdownToken::new();
    let value = alongside(
        &driver,
        &shutdown,
        || {
            run_loop(&driver, &shutdown);
            Ok(())
        },
        |driver| driver.frames(3).map(|()| "drove"),
    );

    assert_eq!(value.expect("the app ran"), Ok("drove"));
    assert!(shutdown.is_canceled());
}

#[test]
fn an_app_that_fails_to_start_never_calls_the_driver() {
    let driver = driver();
    let called = AtomicBool::new(false);
    let failed = alongside(
        &driver,
        &ShutdownToken::new(),
        || Err(std::io::Error::other("no window platform")),
        |_| called.store(true, Ordering::Relaxed),
    );

    assert_eq!(failed.unwrap_err().to_string(), "no window platform");
    assert!(!called.load(Ordering::Relaxed));
}

#[test]
fn an_app_that_stops_before_its_first_frame_is_an_error() {
    let driver = driver();
    let stopped = alongside(&driver, &ShutdownToken::new(), || Ok(()), |_| ());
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
            || -> std::io::Result<()> { panic!("device lost") },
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
fn the_driver_waits_for_the_app_to_stop_while_frames_draw() {
    let driver = driver();
    let shutdown = ShutdownToken::new();
    let value = alongside(
        &driver,
        &shutdown,
        || {
            // The run loop ends by itself after a few frames, as after the
            // `shutdown` verb.
            for _ in 0..5 {
                driver.gate.pass();
            }
            Ok(())
        },
        Driver::until_stopped,
    );

    assert_eq!(value.expect("the app ran"), Ok(()));
}

#[test]
fn a_driver_that_panics_shuts_the_app_down_and_panics() {
    let driver = driver();
    let shutdown = ShutdownToken::new();
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        alongside(
            &driver,
            &shutdown,
            || {
                run_loop(&driver, &shutdown);
                Ok(())
            },
            |driver| {
                driver.frames(1).expect("a frame");
                panic!("a case blew up");
            },
        )
    }));

    let panic = panicked.expect_err("the driver's panic propagates");
    assert_eq!(panic.downcast_ref::<&str>(), Some(&"a case blew up"));
    assert!(shutdown.is_canceled());
    assert!(driver.gate.ended());
}
