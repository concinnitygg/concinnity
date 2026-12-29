//! The shared world-snapshot data model the verbs read. `super::hook` rebuilds
//! it once per frame from the live `World`; the verbs in `super::verbs` answer
//! from it. Kept as plain data (no sockets, no engine driving) so the verbs
//! stay unit-testable against a hand-built snapshot.

use concinnity_engine::budget::{MemoryBudget, ThreadBudget};
use concinnity_engine::ecs::World;
use concinnity_engine::launch::fps_limited;
use concinnity_engine::profile;
use concinnity_engine::render::streaming::pools::StreamingStats;
use concinnity_engine::settings::QualityPreset;
use concinnity_engine::shutdown::ShutdownToken;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use super::queue::RuntimeQueue;
use crate::hot_reload::ReloadSignals;

// The world snapshot rebuilt by `tick`. The asset/system lists are not cheap
// to rebuild, so they refresh on an interval while `frame` advances every tick.
#[derive(Default)]
pub(crate) struct WorldSnapshot {
    pub(super) frame: u64,
    // The quality preset the player chose, if they chose one.
    pub(super) quality_preset: Option<QualityPreset>,
    pub(super) system_count: usize,
    pub(super) component_count: usize,
    pub(super) systems: Vec<String>,
    pub(super) assets: Vec<AssetEntry>,
    // `AssetId` -> declared name, captured once after build. An `Arc` so a socket
    // thread handler can take it from under the lock cheaply.
    pub(super) names: Arc<Vec<String>>,
    // The .jsonl file the world is built from, when it is from one.
    pub(super) world_path: Option<PathBuf>,
    // Asset-streaming `(resident, pending, unloaded)` counts, refreshed every
    // tick (cheap) so the `streaming` command reflects live progress.
    pub(super) streaming: StreamingStats,
    // Frame scratch reserve, peak and lifetime overflow count, refreshed every
    // tick so `memory` can answer whether the reserve is sized right.
    pub(super) scratch: concinnity_engine::ecs::ScratchStats,
    // Per-system CPU step times (micros) from the last completed frame,
    // refreshed every tick for the `profile` command.
    pub(super) profile_systems: Vec<(String, u32)>,
    // Per-system heap-allocation counts from the last completed frame, same
    // order as `profile_systems`. Empty in builds the frame loop does not
    // sample (release, or no tracking allocator).
    pub(super) profile_allocs: Vec<(String, u32)>,
    // Whole-frame heap-allocation count from the most recent frame, `None`
    // under the same conditions `profile_allocs` is empty.
    pub(super) profile_frame_allocs: Option<u32>,
    // Per-system parallel fan-out timing from the last completed frame. Only
    // the systems that fanned work out appear.
    pub(super) profile_fan_outs: Vec<(String, concinnity_core::fanout::FanOutTiming)>,
    // Render-backend stats from the most recent frame, for `profile`.
    pub(super) profile_render: profile::RenderStats,
    // Runtime shutdown token, set once via `FrameHook::attach_shutdown`. The
    // `shutdown` command cancels it to exit the engine cleanly.
    pub(super) shutdown_token: Option<ShutdownToken>,
    // Shared shader-reload flag captured from the active graphics backend.
    // `Some` once `tick` has seen a `GraphicsSystem` whose backend opted into
    // hot-reload (Metal under `cn run -f`); `None` otherwise. The
    // `reload-shaders` command flips this to `true` and the backend polls it
    // at the top of `draw_frame`.
    pub(super) shader_reload: Option<Arc<AtomicBool>>,
    // The hot-reload driver's signals, captured once `tick` has armed it.
    // The `reload-assets` command raises them; the driver takes them each frame.
    pub(super) reload: Option<Arc<ReloadSignals>>,
    // Active-camera pose, refreshed every tick for the `camera-get` query.
    // `None` until the first tick that finds a `Camera3D` (a world with no
    // camera never sets it).
    pub(super) camera: Option<CameraSnapshot>,
    // Process thread + memory budgets, refreshed every tick for the `budget`
    // query. `None` until `Runtime::start` has published them.
    pub(super) budget: Option<BudgetSnapshot>,
    // Which of the person's limits hold the app under what it asks for,
    // refreshed every tick.
    pub(crate) capped: Capped,
    // Live RAM back-off pressure on streaming, refreshed every tick for the
    // `streaming` query. `None` until StreamingSystem publishes its first sample
    // (or when the valve is inert: no `MemoryBudget` / RSS available).
    pub(super) streaming_pressure: Option<PressureSnapshot>,
    // Jobs the verb handlers queue and the per-frame drive runs.
    pub(super) queue: RuntimeQueue,
}

impl WorldSnapshot {
    /// Whether the app this is a snapshot of has stopped, so nothing a verb
    /// queues will run.
    pub(crate) fn app_is_gone(&self) -> bool {
        self.queue.is_closed()
    }
}

/// Which of the limits in the tool's settings hold an app under what it asks
/// for.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Capped {
    fps: bool,
    memory: bool,
    threads: bool,
}

impl Capped {
    /// What holds the app `world` runs.
    pub(super) fn of(world: &World) -> Self {
        Self {
            fps: fps_limited(world),
            memory: world
                .resource::<MemoryBudget>()
                .is_some_and(|budget| budget.limited),
            threads: world
                .resource::<ThreadBudget>()
                .is_some_and(|budget| budget.limited),
        }
    }

    /// The settings that set them.
    pub(crate) fn settings(self) -> Vec<String> {
        [
            (self.fps, "limit_fps"),
            (self.memory, "max_memory_mb"),
            (self.threads, "job_threads"),
        ]
        .into_iter()
        .filter(|(holds, _)| *holds)
        .map(|(_, name)| name.to_string())
        .collect()
    }
}

// A read-only snapshot of the process thread + memory budgets (see
// `concinnity_engine::budget`), served by the `budget` query. `rss_mib` is
// the live resident set size sampled each tick; the rest are fixed at start.
#[derive(Clone, Default, serde::Serialize)]
pub(crate) struct BudgetSnapshot {
    pub(super) threads: BudgetThreads,
    pub(super) memory: BudgetMemory,
}

#[derive(Clone, Default, serde::Serialize)]
pub(crate) struct BudgetThreads {
    pub(super) total_cores: usize,
    pub(super) job_threads: usize,
}

#[derive(Clone, Default, serde::Serialize)]
pub(crate) struct BudgetMemory {
    pub(super) total_ram_mib: Option<u64>,
    pub(super) budget_mib: u64,
    pub(super) overridden: bool,
    pub(super) rss_mib: Option<u64>,
}

// A read-only snapshot of the streaming RAM back-off valve (see
// `concinnity_engine::render::streaming::pools::StreamingPressure`), served
// alongside the `streaming` query so the valve is headless-verifiable.
#[derive(Clone, Copy, Default, serde::Serialize)]
pub(crate) struct PressureSnapshot {
    pub(super) rss_bytes: u64,
    pub(super) budget_bytes: u64,
    pub(super) under_pressure: bool,
}

// A read-only snapshot of the active `Camera3D`, served by `camera-get`.
#[derive(Clone, serde::Serialize)]
pub(crate) struct CameraSnapshot {
    pub(super) position: [f32; 3],
    pub(super) yaw: f32,
    pub(super) pitch: f32,
    pub(super) fov_y_degrees: f32,
    pub(super) near: f32,
    pub(super) view_distance: Option<f32>,
}

// A structural census entry: one component type and how many of it the world
// holds. Per-component names are not retained at runtime (`BlobAssetDef::to_def`
// drops them), so this carries only the type discriminant; the `names` table
// handles the id -> name remap separately.
#[derive(Clone, serde::Serialize)]
pub(crate) struct AssetEntry {
    pub(super) discriminant: u8,
    pub(super) count: u32,
}
