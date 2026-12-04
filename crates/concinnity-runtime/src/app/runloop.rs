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
use concinnity_host::thread::set_current_thread_role;

use crate::app::budget::main_thread_role;
use crate::app::runtime::Runtime;

/// Install the process CTRL+C handler that cancels the runtime's shutdown token, so
/// the render loop exits cleanly. A host that already owns the signal (an
/// embedding application, or a second run in one process) keeps its handler,
/// and the failure is logged. WebAssembly has no process signals, so there it
/// installs nothing.
pub fn install_ctrlc_handler(runtime: &Runtime) {
    #[cfg(not(target_family = "wasm"))]
    {
        let token = runtime.shutdown_token();
        let installed = ctrlc::set_handler(move || {
            tracing::info!("CTRL+C received, canceling all subsystems");
            token.cancel();
        });
        if let Err(e) = installed {
            tracing::warn!("CTRL+C handler not installed: {e}");
        }
    }
    #[cfg(target_family = "wasm")]
    let _ = runtime;
}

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

/// Drive the world loop to completion. Each iteration: exit if the shutdown token
/// is canceled; on macOS, when `pump_events` is set (a window is present), drain
/// the pending AppKit/CoreFoundation events so the window stays responsive and
/// Metal drawable callbacks fire; run the per-tick `on_tick` hook; then step the
/// world, stopping on Stop/Done. `on_tick` is where the interpreted debug path
/// ticks its frame hook; the runtime passes a no-op.
///
/// `pump_events` is only meaningful on macOS (it gates the Cocoa pump): the
/// caller sets it from whether the world actually renders, so a headless macOS
/// world uses the same tight loop as every other platform.
pub fn run_loop(runtime: &mut Runtime, pump_events: bool, mut on_tick: impl FnMut(&mut Runtime)) {
    set_current_thread_role(main_thread_role(runtime.world()));
    let shutdown = runtime.shutdown_token();

    loop {
        if shutdown.is_canceled() {
            tracing::info!("Shutdown token canceled, exiting loop");
            return;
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
            StepResult::Stop | StepResult::Done => return,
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
