//! End to end: the editor over a world that turns on every optional render
//! feature, driven through its debug verbs. Each quality toggle and knob is
//! stepped through a full cycle of its options, every view mode is shown,
//! every show flag is turned off and back on, the window is presented in each
//! mode the host allows and resized, shaders and assets are reloaded before and
//! after their files change, every verb that needs no arguments is called, and
//! frames are captured along the way. The verbs and their choices come from the
//! app's own `tools/list`, so a new one joins the tour as it is added.
//!
//! A suite: the editor runs once, in this process on its main thread, in a
//! temp project holding the world, so it starts from default settings and the
//! ones it persists stay there. Frames draw only when a case asks for them.
//! Each part of the tour is a case reported by name, and any error the app logs
//! along the way, the graphics validation layer's included, fails the suite. A
//! host that can open no window or renderer skips it.

mod files;
mod tour;
mod verbs;
mod world;

use std::process::ExitCode;

use concinnity::dev::{LoggedError, Session};
use concinnity_testing::TempTree;
use concinnity_testing::suite::{self, Report};

// Frames drawn before the tour starts.
const WARMUP_FRAMES: u64 = 30;
// What the app reports when this host has no window platform or no usable GPU,
// the two reasons the suite skips rather than fails.
const NO_RENDERER: [&str; 2] = ["no window platform", "no usable GPU was found"];
// Distinct logged errors a failure lists.
const REPORTED_ERRORS: usize = 8;

fn main() -> ExitCode {
    suite::harness(run)
}

fn run() -> Report {
    // A tour on Metal hung the host's GPU and with it the whole display, so
    // macOS skips it until a run there is verified safe.
    if cfg!(target_os = "macos") {
        return Report::skipped("the render tour does not run on macOS");
    }
    // SAFETY: the suite's first act on the main thread, before any thread
    // starts.
    unsafe { concinnity::dev::use_vendored() };
    let _lease = concinnity_testing::gpu_lease();

    let project = TempTree::new();
    let world = world::write(&project);
    let ran = Session::editor(project.path(), &world).and_then(|session| {
        session.run(|driver| match driver.frames(WARMUP_FRAMES) {
            Ok(()) => {
                let tour = tour::Tour::new(driver, &project);
                tour::cases(&tour).run(&tour)
            }
            Err(e) => {
                let mut report = Report::default();
                report.check("warms_up", Err(e));
                report
            }
        })
    });
    match ran {
        Ok(ran) => {
            let mut report = ran.value;
            report.check("logs_no_errors", no_errors(&ran.errors));
            report
        }
        Err(e) if NO_RENDERER.iter().any(|why| e.to_string().contains(why)) => {
            Report::skipped(format!("no window platform or GPU on this host: {e}"))
        }
        Err(e) => {
            let mut report = Report::default();
            report.check("starts", Err(format!("the editor did not start: {e}")));
            report
        }
    }
}

fn no_errors(errors: &[LoggedError]) -> Result<(), String> {
    if errors.is_empty() {
        return Ok(());
    }
    let lines: Vec<String> = errors
        .iter()
        .take(REPORTED_ERRORS)
        .map(|e| {
            if e.key == e.message {
                format!("{}x {}", e.count, e.message)
            } else {
                format!("{}x [{}] {}", e.count, e.key, e.message)
            }
        })
        .collect();
    Err(format!(
        "the editor logged {} distinct errors:\n{}",
        errors.len(),
        lines.join("\n")
    ))
}
