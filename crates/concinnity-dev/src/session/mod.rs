//! An editor session run in this process and driven from another thread, the
//! way a test drives one.
//!
//! The session is the editor `concinnity edit` opens, with its debug verbs
//! answered in process rather than over a port. Its run loop draws a frame only
//! when the [`Driver`] asks for one, or while a verb call is in flight so the
//! work the verb queued runs. Everything the session logs at the error level is
//! kept and handed back once it ends.

mod errors;
mod gate;

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use concinnity_engine::launch::LaunchArgs;
use concinnity_engine::shutdown::ShutdownToken;
use concinnity_host::store::paths::StateTree;
use concinnity_runtime::Runtime;
use serde_json::{Map, Value};

use crate::debug::DebugServer;
use crate::debug::state::DebugState;
use crate::frame_hook::FrameHook;

pub(crate) use errors::ErrorLog;
pub use errors::LoggedError;
use gate::{FrameGate, GateHook};

// How long the frames a driver asks for may take, which covers a pass rebuild
// on a software renderer.
const FRAME_TIMEOUT: Duration = Duration::from_secs(120);

/// An editor over one world, built and ready to run on this thread.
pub struct Session {
    runtime: Runtime,
    hook: Box<dyn FrameHook>,
    driver: Driver,
    errors: ErrorLog,
}

/// What a session's driver returned, and the errors the session logged.
#[derive(Debug)]
pub struct Ran<T> {
    /// The driver's result.
    pub value: T,
    /// Every distinct error the session logged, in the order first seen.
    pub errors: Vec<LoggedError>,
}

impl Session {
    /// Open the editor on `world` in the project at `project`, compiling the
    /// world in memory with default launch settings.
    ///
    /// The session takes over the process's log, and the project becomes the
    /// process's open project, so a process holds one session. Call
    /// `concinnity::dev::use_vendored` before this, while the process has no
    /// other thread, so the session compiles with the checkout's vendored
    /// tools and loads its validation layer.
    ///
    /// # Errors
    ///
    /// When the process already logs through another subscriber, or the world
    /// cannot be read or compiled.
    pub fn editor(project: &Path, world: &Path) -> std::io::Result<Self> {
        let args = LaunchArgs::NONE;
        let errors = ErrorLog::default();
        let log = crate::editor::install_session_log(args.quiet, errors.clone())?;
        let tree = StateTree::at(project);
        crate::project::open(tree.clone());
        crate::run::select_graphics_api(&args, &tree);

        let server = DebugServer::in_process();
        let shared = server.shared();
        let (runtime, editor) =
            crate::editor::build_session_editor(args, &world.to_string_lossy(), log, server)?;
        let gate = Arc::new(FrameGate::default());
        let hook =
            crate::editor::MultiHook::boxed(vec![editor, Box::new(GateHook(Arc::clone(&gate)))]);
        Ok(Self {
            runtime,
            hook,
            driver: Driver { shared, gate },
            errors,
        })
    }

    /// Run the session on this thread, which on macOS must be the main thread,
    /// while `drive` runs on another. Once the app has started, `drive` is
    /// handed the [`Driver`]; when it returns the app shuts down, and this
    /// returns what `drive` returned.
    ///
    /// # Errors
    ///
    /// When the app cannot start, as on a host with no window platform or
    /// GPU, or stops before drawing its first frame. `drive` is not called.
    ///
    /// # Panics
    ///
    /// When `drive` or the app panics, with its panic.
    pub fn run<T: Send>(self, drive: impl FnOnce(&Driver) -> T + Send) -> std::io::Result<Ran<T>> {
        let Self {
            runtime,
            hook,
            driver,
            errors,
        } = self;
        let shutdown = runtime.shutdown_token();
        let value = alongside(
            &driver,
            &shutdown,
            || crate::run::start_app(runtime, Some(hook)),
            drive,
        )?;
        Ok(Ran {
            value,
            errors: errors.take(),
        })
    }
}

// Run the app with `start` on this thread and `drive` on another once the app
// reaches its first frame. Whichever finishes first ends the other: the driver
// returning shuts the app down, and the app stopping, by returning or
// panicking, releases the driver's waits.
fn alongside<T: Send>(
    driver: &Driver,
    shutdown: &ShutdownToken,
    start: impl FnOnce() -> std::io::Result<()>,
    drive: impl FnOnce(&Driver) -> T + Send,
) -> std::io::Result<T> {
    let (started, value) = std::thread::scope(|scope| {
        let driving = scope.spawn(|| {
            let _end = EndOnDrop {
                gate: &driver.gate,
                shutdown: Some(shutdown),
            };
            driver.gate.ready().then(|| drive(driver))
        });
        let started = {
            let _end = EndOnDrop {
                gate: &driver.gate,
                shutdown: None,
            };
            start()
        };
        let value = driving
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        (started, value)
    });
    started?;
    value.ok_or_else(|| std::io::Error::other("the app stopped before it drew a frame"))
}

// Ends the session however the side holding it returns, and asks the app to
// shut down when that side is the driver.
struct EndOnDrop<'a> {
    gate: &'a FrameGate,
    shutdown: Option<&'a ShutdownToken>,
}

impl Drop for EndOnDrop<'_> {
    fn drop(&mut self) {
        if let Some(shutdown) = self.shutdown {
            shutdown.cancel();
        }
        self.gate.end();
    }
}

/// Drives a running [`Session`] from another thread: calls its debug verbs and
/// asks for its frames.
pub struct Driver {
    shared: Arc<Mutex<DebugState>>,
    gate: Arc<FrameGate>,
}

impl Driver {
    /// Every verb the session answers, as the `tools/list` entries of its
    /// debug server: each one's name, description and input schema.
    pub fn verbs(&self) -> Vec<Value> {
        crate::mcp::tools::list()
    }

    /// Call verb `name` with `arguments`, a JSON object, and return its reply
    /// fields. Frames draw while the call is in flight.
    ///
    /// # Errors
    ///
    /// The verb's refusal, the engine's failure to answer in time, or an app
    /// that has already stopped.
    pub fn call(&self, name: &str, arguments: Value) -> Result<Value, String> {
        let arguments = match arguments {
            Value::Object(map) => map,
            Value::Null => Map::new(),
            other => return Err(format!("{name}: arguments must be an object, not {other}")),
        };
        if self.gate.ended() {
            return Err(format!("{name}: the app has stopped"));
        }
        let _drawing = self.gate.open();
        crate::debug::catalog::run(name, arguments, &self.shared)
    }

    /// Draw `count` more frames and wait until they have finished.
    ///
    /// # Errors
    ///
    /// When the app stops, or the frames do not finish within two minutes.
    pub fn frames(&self, count: u64) -> Result<(), String> {
        self.gate.draw(count, FRAME_TIMEOUT)
    }

    /// Let frames draw until the app's run loop has ended, as after the
    /// `shutdown` verb.
    ///
    /// # Errors
    ///
    /// When the app is still running after two minutes.
    pub fn until_stopped(&self) -> Result<(), String> {
        self.gate.until_ended(FRAME_TIMEOUT)
    }
}

#[cfg(test)]
mod tests;
