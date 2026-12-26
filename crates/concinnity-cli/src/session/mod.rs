//! A dev session run in this process and driven from another thread, the way
//! `cn serve`, `cn mcp` and a test drive one.
//!
//! A session is the world `cn run` runs, with its verbs answered in
//! process. Its run loop draws a frame only when the [`Driver`] asks for one,
//! or while a verb call is in flight so the work the verb queued runs, unless
//! its spec asks it to play, which draws frames freely.
//! Everything the session logs at the error level is kept and handed back once
//! it ends.
//!
//! The open project, the log's session and the graphics API are the process's,
//! so one session is open at a time. A session gives all but the API back when it
//! ends, and the process can then open another.

mod app;
mod driver;
mod errors;
mod gate;
mod loading;
mod spec;

use std::any::Any;
use std::io;
use std::path::PathBuf;

use concinnity_host::store::paths::StateTree;
use std::sync::Arc;

use concinnity_core::platform::Platform;
use concinnity_engine::shutdown::ShutdownToken;
use concinnity_runtime::runloop::RunEnd;

use crate::api::ApiHook;
use crate::log::SessionLog;
use crate::status::Reporter;

pub use driver::Driver;
pub(crate) use driver::FRAME_TIMEOUT;
pub(crate) use errors::ErrorLog;
pub use errors::LoggedError;
pub use spec::{SessionEnd, SessionSpec, Source};

use gate::{FrameGate, GateHook};

/// The graphics API a session `spec` asks for would render with: the
/// process's, else the launch's, the project's saved choice or the preferred
/// one. It chooses nothing, so the open still takes the GPU before it settles
/// the API.
///
/// The project's saved choice is read where its runs write, so that folder is
/// made ready first, as the open does: settings an earlier version kept in the
/// project are there by then. A project the open would refuse has none read.
pub(crate) fn graphics_api(spec: &SessionSpec) -> Platform {
    let tree = crate::project::tree_for(&spec.project)
        .ok()
        .filter(|tree| crate::project::prepare(tree).is_ok());
    concinnity_runtime::platform::planned(
        spec.launch.graphics_api,
        tree.as_ref(),
        spec.preferences.graphics_api,
    )
}

/// An app over one world, built and ready to run on this thread.
pub struct Session {
    // Starts the app and runs it to its end, dropping it before returning.
    start: Box<dyn FnOnce() -> io::Result<RunEnd>>,
    shutdown: ShutdownToken,
    driver: Driver,
    world: PathBuf,
    graphics_api: Platform,
    // What the process holds for the app, given up once the app is gone.
    held: Box<dyn Any>,
}

/// What a session's driver returned, how the session ended, and the errors it
/// logged.
#[derive(Debug)]
pub struct Ran<T> {
    /// The driver's result.
    pub value: T,
    /// How the session ended.
    pub end: SessionEnd,
    /// Every distinct error the session logged, in the order first seen.
    pub errors: Vec<LoggedError>,
}

impl Session {
    /// Build the session `spec` asks for.
    ///
    /// The first session installs the process's log, and each makes its project
    /// the process's open one until it ends, so a process holds one session at a
    /// time. Call `concinnity::dev::use_vendored` before the first, while the
    /// process has no other thread, so sessions compile with the checkout's
    /// vendored tools and load its validation layer.
    ///
    /// # Errors
    ///
    /// When another session or a benchmark on this machine holds the GPU, the
    /// process already logs through another subscriber or renders with
    /// another graphics API than the launch asks for, or the world cannot be
    /// read or compiled.
    pub fn open(spec: SessionSpec) -> io::Result<Self> {
        Self::open_reporting(spec, &Reporter::none())
    }

    /// [`open`](Self::open), reporting the cook's stages to `status`.
    pub(crate) fn open_reporting(spec: SessionSpec, status: &Reporter) -> io::Result<Self> {
        let tree = crate::project::tree_for(&spec.project)?;
        Self::open_in(&tree, spec, status)
    }

    /// [`open_reporting`](Self::open_reporting) for a session a server drives,
    /// which an agent may look at and play: it reads only what an agent sees of
    /// the project, unless it is the demo.
    pub(crate) fn open_seen(spec: SessionSpec, status: &Reporter) -> io::Result<Self> {
        let tree = crate::project::tree_served(&spec.project)?;
        Self::open_in(&tree, spec, status)
    }

    fn open_in(tree: &StateTree, spec: SessionSpec, status: &Reporter) -> io::Result<Self> {
        let log = SessionLog::default();
        let scope = app::Scope::open(tree.clone(), spec.launch.quiet, log.clone())?;

        let api = ApiHook::new();
        let gate = if spec.play {
            FrameGate::free()
        } else {
            FrameGate::default()
        };
        let driver = Driver {
            shared: api.shared(),
            gate: Arc::new(gate),
            errors: log.errors,
        };
        let built = app::build(spec, tree, api, status)?;
        // The build chose the API.
        let graphics_api = concinnity_runtime::platform::current();
        let runtime = built.runtime;
        let shutdown = runtime.shutdown_token();
        let gate = GateHook {
            gate: Arc::clone(&driver.gate),
            shutdown: shutdown.clone(),
        };
        let hook = crate::frame_hook::MultiHook::boxed(vec![built.hook, Box::new(gate)]);
        Ok(Self {
            shutdown,
            start: Box::new(move || crate::run::start_app(runtime, Some(hook))),
            driver,
            world: built.world,
            graphics_api,
            held: Box::new(scope),
        })
    }

    /// The token that shuts the app down.
    pub(crate) fn shutdown_token(&self) -> ShutdownToken {
        self.shutdown.clone()
    }

    /// What the session runs: its .jsonl file, or the cooked blobs of a project
    /// with no application.
    pub fn world(&self) -> &std::path::Path {
        &self.world
    }

    /// The graphics API the session renders with.
    pub(crate) fn graphics_api(&self) -> Platform {
        self.graphics_api
    }

    /// Run the session on this thread, which on macOS must be the main thread,
    /// while `drive` runs on another. Once the app has started, `drive` is
    /// handed the [`Driver`]; when it returns the app shuts down, and this
    /// returns what `drive` returned once the app is torn down.
    ///
    /// # Errors
    ///
    /// When the app cannot start, as on a host with no window platform or
    /// GPU, or stops before drawing its first frame. `drive` is not called.
    ///
    /// # Panics
    ///
    /// When `drive` or the app panics, with its panic.
    pub fn run<T: Send>(self, drive: impl FnOnce(&Driver) -> T + Send) -> io::Result<Ran<T>> {
        self.run_waking(|| {}, drive)
    }

    /// [`run`](Self::run), calling `ended` on this thread as soon as the app has
    /// ended, a panic included, so a `drive` waiting on something else can be
    /// woken to return.
    pub(crate) fn run_waking<T: Send>(
        self,
        ended: impl FnOnce(),
        drive: impl FnOnce(&Driver) -> T + Send,
    ) -> io::Result<Ran<T>> {
        let Self {
            start,
            shutdown,
            driver,
            world: _,
            graphics_api: _,
            held,
        } = self;
        let start = || start().map(|end| SessionEnd::of(end, driver.gate.closed()));
        let ran = alongside(&driver, &shutdown, start, ended, drive);
        let errors = driver.errors.take();
        drop(held);
        let (value, end) = ran?;
        Ok(Ran { value, end, errors })
    }

    #[cfg(test)]
    pub(crate) fn fake(app: FakeApp) -> Self {
        let api = ApiHook::new();
        let driver = Driver {
            shared: api.shared(),
            gate: Arc::new(FrameGate::default()),
            errors: ErrorLog::default(),
        };
        let shutdown = ShutdownToken::new();
        let held = Box::new(app.hold());
        let start = app.start(
            api,
            Arc::clone(&driver.gate),
            shutdown.clone(),
            driver.errors.clone(),
        );
        Self {
            start: Box::new(start),
            shutdown,
            driver,
            world: PathBuf::from("fake.jsonl"),
            graphics_api: FAKE_GRAPHICS_API,
            held,
        }
    }
}

// Run the app with `start` on this thread and `drive` on another once the app
// reaches its first frame. Whichever finishes first ends the other: the driver
// returning shuts the app down, and the app stopping, by returning or
// panicking, releases the driver's waits. `ended` is called once the app has
// stopped either way, before waiting for the driver.
fn alongside<T: Send>(
    driver: &Driver,
    shutdown: &ShutdownToken,
    start: impl FnOnce() -> io::Result<SessionEnd>,
    ended: impl FnOnce(),
    drive: impl FnOnce(&Driver) -> T + Send,
) -> io::Result<(T, SessionEnd)> {
    let (end, value) = std::thread::scope(|scope| {
        let driving = scope.spawn(|| {
            let _end = EndOnDrop {
                gate: &driver.gate,
                shutdown: Some(shutdown),
            };
            driver.gate.ready().then(|| drive(driver))
        });
        let end = {
            // Dropped in reverse: the gate ends before `ended` wakes the driver.
            let _ended = CallOnDrop(Some(ended));
            let _end = EndOnDrop {
                gate: &driver.gate,
                shutdown: None,
            };
            start().inspect(|end| driver.gate.finish(end.clone()))
        };
        let value = driving
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        (end, value)
    });
    let end = end?;
    match value {
        Some(value) => Ok((value, end)),
        None => Err(io::Error::other("the app stopped before it drew a frame")),
    }
}

// Calls what it holds however its scope is left.
struct CallOnDrop<F: FnOnce()>(Option<F>);

impl<F: FnOnce()> Drop for CallOnDrop<F> {
    fn drop(&mut self) {
        if let Some(call) = self.0.take() {
            call();
        }
    }
}

// Ends the session however the side holding it returns, and asks the app to
// shut down when that side is the driver.
struct EndOnDrop<'a> {
    gate: &'a FrameGate,
    shutdown: Option<&'a ShutdownToken>,
}

impl Drop for EndOnDrop<'_> {
    fn drop(&mut self) {
        let Some(shutdown) = self.shutdown else {
            self.gate.end();
            return;
        };
        // An app already told to shut down was not closed by its driver. The
        // gate first: an app that sees the token then finds it closed.
        if shutdown.is_canceled() {
            self.gate.end();
        } else {
            self.gate.close();
        }
        shutdown.cancel();
    }
}

#[cfg(test)]
mod fake;
#[cfg(test)]
pub(crate) use fake::{FAKE_GRAPHICS_API, FakeApp};
#[cfg(test)]
mod tests;
