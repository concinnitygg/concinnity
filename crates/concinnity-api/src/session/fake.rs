//! An app with no window or world content, for testing what drives a session.

use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use concinnity_core::platform::Platform;
use concinnity_engine::ecs::World;
use concinnity_engine::shutdown::ShutdownToken;
use concinnity_runtime::runloop::{RunEnd, StopCause};

use super::errors::ErrorLog;
use super::gate::FrameGate;
use crate::frame_hook::FrameHook;
use crate::gpu_lock::GpuLock;
use crate::hook::ApiHook;

/// The graphics API a fake app renders with.
pub(crate) const FAKE_GRAPHICS_API: Platform = Platform::WebGpu;

/// How a fake app behaves.
#[derive(Clone, Default)]
pub(crate) struct FakeApp {
    /// Why it refuses to start.
    pub(crate) refuses: Option<&'static str>,
    /// How long each frame takes.
    pub(crate) frame: Duration,
    /// The frame it stops on by itself, and why.
    pub(crate) stops: Option<(u64, StopCause)>,
    /// An error it logs as it starts.
    pub(crate) logs: Option<&'static str>,
    /// The frame it panics on.
    pub(crate) panics: Option<u64>,
    /// The GPU lock's file, held while it is open.
    pub(crate) gpu: Option<PathBuf>,
    /// How long its child takes to exit once its session has ended.
    pub(crate) lingers: Duration,
}

impl FakeApp {
    // What the process holds for it.
    pub(super) fn hold(&self) -> Option<GpuLock> {
        self.gpu
            .as_deref()
            .map(|path| GpuLock::take_at(path).expect("the GPU is free"))
    }

    // The run loop: the real API hook over an empty world, then the gate, each
    // frame until it is shut down or stops.
    pub(super) fn start(
        self,
        mut api: ApiHook,
        gate: Arc<FrameGate>,
        shutdown: ShutdownToken,
        errors: ErrorLog,
    ) -> impl FnOnce() -> io::Result<RunEnd> {
        move || {
            if let Some(why) = self.refuses {
                return Err(io::Error::other(why));
            }
            if let Some(error) = self.logs {
                errors.push(error);
            }
            api.attach_shutdown(shutdown.clone());
            let mut world = World::new();
            let mut frame = 0;
            while !shutdown.is_canceled() {
                api.tick(&mut world);
                gate.pass(&shutdown);
                frame += 1;
                std::thread::sleep(self.frame);
                assert_ne!(Some(frame), self.panics, "a system blew up");
                if let Some((last, cause)) = &self.stops
                    && frame == *last
                {
                    return Ok(RunEnd::Stopped(Some(cause.clone())));
                }
            }
            Ok(RunEnd::Canceled)
        }
    }
}
