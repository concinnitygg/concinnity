//! End to end: a session over a world that turns on every optional render
//! feature, driven through its verbs. Each quality toggle and knob is
//! stepped through a full cycle of its options, every view mode is shown,
//! every show flag is turned off and back on, the window is presented in each
//! mode the host allows and resized, shaders and assets are reloaded before and
//! after their files change, every verb that needs no arguments is called, and
//! frames are captured along the way. The verbs and their choices come from the
//! app's own `tools/list`, so a new one joins the tour as it is added.
//!
//! A suite: the session runs once, in this process on its main thread, in a
//! temp project holding the world, so it starts from default settings and the
//! ones it persists stay there. Frames draw only when a case asks for them.
//! Each part of the tour is a case reported by name, and any error the app logs
//! along the way, the graphics validation layer's included, fails the suite. A
//! host that can open no window or renderer skips it.

mod files;
#[path = "../session_support/mod.rs"]
mod session_support;
mod tour;
mod verbs;
mod world;

use std::process::ExitCode;

use concinnity::dev::{Session, SessionSpec, Source};
use concinnity_testing::TempTree;
use concinnity_testing::suite::{self, Report};
use session_support::{no_errors, no_renderer, own_home};

// Frames drawn before the tour starts.
const WARMUP_FRAMES: u64 = 30;

fn main() -> ExitCode {
    suite::harness(run)
}

fn run() -> Report {
    let _home = own_home();
    // SAFETY: the suite's first act on the main thread, before any thread
    // starts.
    unsafe { concinnity::dev::use_vendored() };
    let _lease = concinnity_testing::gpu_lease();

    let project = TempTree::new();
    let world = world::write(&project);
    let spec = SessionSpec::new(project.path(), Source::File(world));
    let ran = Session::open(spec).and_then(|session| {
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
        Err(e) => no_renderer(&e).map_or_else(
            || {
                let mut report = Report::default();
                report.check("starts", Err(format!("the session did not start: {e}")));
                report
            },
            Report::skipped,
        ),
    }
}
