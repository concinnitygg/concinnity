//! The shared render/event loop that drives a live `Runtime`. Both the compiled
//! `cn run` runtime (`run::start_runtime`) and the interpreted `cn run -f` path
//! (in the editor crate) pump the same loop; the only difference is the per-tick
//! hook the debug path threads through to run its frame hook. Keeping the platform
//! event-pump and window-activation glue in one place means it is not duplicated
//! per entry point.
//!
//! On macOS the world loop must pump the Cocoa run loop on the main thread each
//! tick so `AppKit` (GLFW window creation, Metal pipeline compilation, event
//! dispatch) can process its callbacks and Metal drawable presentation fires. On
//! all other platforms a tight Rust loop is used, which is what the Vulkan /
//! DirectX renderers expect.

use concinnity_engine::ecs::StepResult;
pub use concinnity_engine::render::frame::submit::StopCause;
use concinnity_host::thread::set_current_thread_role;

use crate::app::budget::main_thread_role;
use crate::app::runtime::Runtime;

/// Activate `NSApplication` so `AppKit` windows can be displayed. Must be called
/// before any `NSWindow` is created (i.e. before `GraphicsSystem::init()`), on the
/// main thread; off it, nothing is activated and no window will show.
#[cfg(target_os = "macos")]
pub fn activate_app_macos() {
    use objc2_app_kit::{NSApplication, NSApplicationActivationPolicy};
    let Some(mtm) = objc2::MainThreadMarker::new() else {
        tracing::warn!("NSApplication not activated: not on the main thread");
        return;
    };
    let ns_app = NSApplication::sharedApplication(mtm);
    ns_app.setActivationPolicy(NSApplicationActivationPolicy::Regular);
    ns_app.activate();
}

/// Give back the Dock icon and menu bar [`activate_app_macos`] took, once the
/// app's windows are gone, for a process that runs on without one. Call it on
/// the main thread; off it, nothing changes.
#[cfg(target_os = "macos")]
pub fn retire_app_macos() {
    use objc2_app_kit::{NSApplication, NSApplicationActivationPolicy};
    let Some(mtm) = objc2::MainThreadMarker::new() else {
        tracing::warn!("NSApplication not retired: not on the main thread");
        return;
    };
    let ns_app = NSApplication::sharedApplication(mtm);
    ns_app.deactivate();
    ns_app.setActivationPolicy(NSApplicationActivationPolicy::Accessory);
    // The change lands as the run loop turns, and nothing turns it again
    // until the next window opens.
    drain_cocoa_events();
}

/// How a world loop ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RunEnd {
    /// The shutdown token was canceled.
    Canceled,
    /// A system stopped the world, with its cause when it left one.
    Stopped(Option<StopCause>),
}

/// Drive the world loop to completion and say how it ended. Each iteration:
/// exit if the shutdown token is canceled; on macOS, when `pump_events` is set
/// (a window is present), drain the pending AppKit/CoreFoundation events so the
/// window stays responsive and Metal drawable callbacks fire; run the per-tick
/// `on_tick` hook; then step the world, stopping on Stop/Done. `on_tick` is
/// where the interpreted debug path ticks its frame hook; the runtime passes a
/// no-op.
///
/// `pump_events` is only meaningful on macOS (it gates the Cocoa pump): the
/// caller sets it from whether the world actually renders, so a headless macOS
/// world uses the same tight loop as every other platform.
pub fn run_loop(
    runtime: &mut Runtime,
    pump_events: bool,
    mut on_tick: impl FnMut(&mut Runtime),
) -> RunEnd {
    set_current_thread_role(main_thread_role(runtime.world()));
    let shutdown = runtime.shutdown_token();

    loop {
        if shutdown.is_canceled() {
            tracing::info!("Shutdown token canceled, exiting loop");
            return RunEnd::Canceled;
        }

        #[cfg(target_os = "macos")]
        if pump_events {
            drain_cocoa_events();
        }
        #[cfg(not(target_os = "macos"))]
        let _ = pump_events;

        on_tick(runtime);

        match runtime.world_step() {
            StepResult::Continue => {}
            StepResult::Stop | StepResult::Done => {
                return RunEnd::Stopped(runtime.world_mut().remove_resource::<StopCause>());
            }
        }
    }
}

// Drain all currently-pending Cocoa events without blocking, one handled source at a time.
#[cfg(target_os = "macos")]
pub(crate) fn drain_cocoa_events() {
    use objc2_core_foundation::{CFRunLoop, CFRunLoopRunResult, kCFRunLoopDefaultMode};
    // SAFETY: `kCFRunLoopDefaultMode` is an extern static that CoreFoundation
    // initializes before any caller runs and never mutates.
    let mode = unsafe { kCFRunLoopDefaultMode };
    while CFRunLoop::run_in_mode(mode, 0.0, true) == CFRunLoopRunResult::HandledSource {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_engine::ecs::{Phase, PipelineContext, System};

    // Stops the world on its first step, leaving `cause` the way the renderer
    // does.
    #[derive(Debug)]
    struct Stops(Option<StopCause>);

    impl System for Stops {
        fn step(&mut self, ctx: &mut PipelineContext<'_>) -> StepResult {
            if let Some(cause) = self.0.take() {
                ctx.insert_resource(cause);
            }
            StepResult::Stop
        }
    }

    fn end_of(cause: Option<StopCause>) -> RunEnd {
        let mut runtime = Runtime::new();
        runtime
            .world_mut()
            .add_system(Phase::Late, "Stops", Stops(cause));
        runtime.start().expect("the world starts");
        run_loop(&mut runtime, false, |_| {})
    }

    #[test]
    fn a_stopped_loop_reports_the_renderers_cause() {
        for cause in [
            None,
            Some(StopCause::WindowClosed),
            Some(StopCause::DeviceLost("removed".to_string())),
        ] {
            assert_eq!(end_of(cause.clone()), RunEnd::Stopped(cause));
        }
    }

    #[test]
    fn a_canceled_loop_never_steps() {
        let mut runtime = Runtime::new();
        runtime.shutdown_token().cancel();
        let ticked = |_: &mut Runtime| panic!("a canceled loop ticked");
        assert_eq!(run_loop(&mut runtime, false, ticked), RunEnd::Canceled);
    }
}
