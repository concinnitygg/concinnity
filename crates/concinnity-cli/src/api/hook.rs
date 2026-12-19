//! `ApiHook`: the `FrameHook` through which the API reaches a running world. Each
//! frame it runs the jobs the verbs queued, drives the hot-reload passes, and
//! refreshes the snapshot the read-only verbs answer from.

use concinnity_core::fanout::FanOut;
use concinnity_engine::components::Camera3D;
use concinnity_engine::ecs::World;
use concinnity_engine::render::streaming::pools::{StreamingPressure, StreamingRuntime};
use concinnity_engine::settings::StoredSettings;
use concinnity_engine::shutdown::ShutdownToken;
use concinnity_host::thread::asset_id;
use std::sync::{Arc, Mutex};

use crate::api::queue::EngineEnd;
use crate::api::state::{
    AssetEntry, BudgetMemory, BudgetSnapshot, BudgetThreads, CameraSnapshot, Capped,
    PressureSnapshot, WorldSnapshot,
};
use crate::api::verbs::camera::{self, CameraMotion};
use crate::frame_hook::FrameHook;
use crate::hot_reload;
use crate::run::Replacement;

// How often `tick` rebuilds the asset/system snapshot (in frames). The frame
// counter still advances every tick; only the heavier lists are throttled.
const SNAPSHOT_INTERVAL: u64 = 30;

// The API's end of a running world. Implements `FrameHook`, so the run loop owns
// it as `Box<dyn FrameHook>` and ticks it each frame.
pub(crate) struct ApiHook {
    shared: Arc<Mutex<WorldSnapshot>>,
    // The snapshot's job queue, run every tick.
    queue: EngineEnd,
    frame: u64,
    // The asset / shader / .jsonl reload drive. The hook owns the session's one
    // driver so the `reload-assets` verb can reach its signals.
    reload: hot_reload::HotReloadDriver,
    // Active camera-move motion installed by a `camera-move` call, advanced
    // once per frame by `drive_jobs` until exhausted or cleared by a
    // `camera-stop`. `None` when no motion is in progress. Main-thread only.
    camera_motion: Option<CameraMotion>,
}

impl ApiHook {
    pub(crate) fn new() -> Self {
        let state = WorldSnapshot::default();
        let queue = EngineEnd::of(state.queue.clone());
        Self {
            shared: Arc::new(Mutex::new(state)),
            queue,
            frame: 0,
            reload: hot_reload::HotReloadDriver::new(),
            camera_motion: None,
        }
    }

    // The snapshot every call is answered from.
    pub(crate) fn shared(&self) -> Arc<Mutex<WorldSnapshot>> {
        Arc::clone(&self.shared)
    }

    // Watch the .jsonl file the world is built from.
    pub(crate) fn with_world_path(mut self, path: impl Into<std::path::PathBuf>) -> Self {
        let path = path.into();
        self.shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .world_path = Some(path.clone());
        self.reload = self.reload.with_world_path(path);
        self
    }
}

impl ApiHook {
    // Run the jobs the verbs queued once per frame: backend jobs against the
    // parked backend, then world jobs, then the per-frame camera-move advance.
    // The asset / shader / .jsonl reload passes live on `self.reload`,
    // driven separately by `tick`.
    fn drive_jobs(&mut self, world: &mut World) {
        self.queue.set_frame(self.frame);
        let jobs = self.queue.take();
        // Backend jobs wait in the queue until a backend is parked; world jobs
        // never wait on one.
        let handoff = crate::api::handoff::render_handoff(world);
        match handoff.backend {
            Some(backend) => {
                for job in jobs.backend {
                    job(&mut *backend, handoff.texture_slots);
                }
            }
            None => self.queue.requeue_backend(jobs.backend),
        }

        // tick() runs before the world step, so the Camera3DSystem step this
        // frame sees a new pose, and a freshly installed camera-move also steps
        // this same frame just below.
        for job in jobs.world {
            job(world, &mut self.camera_motion);
        }

        // Advance an in-progress camera-move one step, every frame before the
        // world step, so the renderer sees sustained motion across temporal
        // passes.
        if let Some(motion) = self.camera_motion.take() {
            self.camera_motion = camera::advance_camera_motion(motion, world);
        }
    }
}

impl FrameHook for ApiHook {
    fn tick(&mut self, world: &mut World) {
        self.frame += 1;

        // The queued verb jobs, then the asset / shader / .jsonl reload
        // passes.
        self.drive_jobs(world);
        self.reload.drive(world);

        let mut state = match self.shared.lock() {
            Ok(s) => s,
            // A panicked driving thread should never take down the engine.
            Err(poisoned) => poisoned.into_inner(),
        };
        state.frame = self.frame;
        // A save that renamed entries leaves the cached name table stale.
        if self.reload.take_renamed() {
            state.names = Arc::default();
        }
        state.quality_preset = world
            .resource::<StoredSettings>()
            .and_then(|stored| stored.graphics.graphics_quality);

        // Streaming counts change every frame in the early load-in, so refresh
        // them every tick: a few small count loops over the published pools.
        state.streaming = StreamingRuntime::stats_in(world).unwrap_or_default();
        state.scratch = world.scratch_stats();
        // Live RAM back-off pressure, refreshed alongside the streaming counts.
        state.streaming_pressure =
            world
                .resource::<StreamingPressure>()
                .map(|p| PressureSnapshot {
                    rss_bytes: p.rss_bytes,
                    budget_bytes: p.budget_bytes,
                    under_pressure: p.under_pressure,
                });

        // Process thread + memory budgets (fixed at start) plus the live RSS
        // (one cheap syscall per tick, dev-only), for the `budget` query.
        if let (Some(threads), Some(memory)) = (
            world.resource::<concinnity_engine::budget::ThreadBudget>(),
            world.resource::<concinnity_engine::budget::MemoryBudget>(),
        ) {
            state.budget = Some(BudgetSnapshot {
                threads: BudgetThreads {
                    total_cores: threads.total_cores,
                    job_threads: concinnity_host::thread::jobs::pool().workers(),
                },
                memory: BudgetMemory {
                    total_ram_mib: memory.total_ram_bytes.map(|b| b / (1024 * 1024)),
                    budget_mib: memory.budget_mib(),
                    overridden: memory.overridden,
                    rss_mib: concinnity_host::sys::memory::process_resident_bytes()
                        .map(|b| b / (1024 * 1024)),
                },
            });
        }
        state.capped = Capped::of(world);
        // Opportunistically pick up the shader-reload flag the backend exposes
        // (Some only under `cn run -f` on hot-reload backends); once captured,
        // the `reload-shaders` verb can fire the flag. The backend sits in
        // the world's parked slot between ticks.
        if state.shader_reload.is_none()
            && let Some(flag) = crate::api::handoff::shader_reload_flag(world)
        {
            state.shader_reload = Some(flag);
        }
        // The reload driver keeps one set of signals across re-arms, so the
        // `reload-assets` verb captures them once the driver is armed.
        if state.reload.is_none() {
            state.reload = self.reload.signals();
        }

        // The profiler snapshot is small (one entry per system + a handful of
        // render counters), so refresh it every tick like the streaming stats.
        let profile = world.profile();
        state.profile_systems = profile
            .system_timings()
            .iter()
            .map(|&(name, micros)| (name.to_string(), micros))
            .collect();
        state.profile_allocs = profile
            .system_allocs()
            .iter()
            .map(|&(name, allocs)| (name.to_string(), allocs))
            .collect();
        state.profile_frame_allocs = profile.frame_allocs();
        state.profile_fan_outs = profile
            .system_fan_outs()
            .iter()
            .map(|&(name, timing)| (name.to_string(), timing))
            .collect();
        state.profile_render = profile.render;

        // Active-camera pose for `camera-get`. One component read, so refresh
        // every tick like the streaming / profiler snapshots above.
        state.camera = world.query::<Camera3D>().next().map(|c| CameraSnapshot {
            position: c.position,
            yaw: c.yaw,
            pitch: c.pitch,
            fov_y_degrees: c.fov_y_degrees,
            near: c.near,
            view_distance: c.view_distance,
        });

        if self.frame % SNAPSHOT_INTERVAL == 1 {
            state.system_count = world.system_count();
            state.component_count = world.component_count();
            state.systems = world
                .systems()
                .iter()
                .map(|s| s.name().to_string())
                .collect();
            state.assets = world
                .component_census()
                .into_iter()
                .map(|(discriminant, count)| AssetEntry {
                    discriminant,
                    count,
                })
                .collect();
            // The AssetId -> name table is the build interner snapshot,
            // captured again only after a save renames entries.
            if state.names.is_empty() {
                state.names = Arc::new(asset_id::name_table());
            }
        }
    }

    fn attach_shutdown(&mut self, shutdown: ShutdownToken) {
        let mut state = match self.shared.lock() {
            Ok(s) => s,
            Err(poisoned) => poisoned.into_inner(),
        };
        state.shutdown_token = Some(shutdown);
    }

    // What the snapshot captured once from the running world is captured again
    // from the one replacing it.
    fn take_replacement(&mut self) -> Option<Replacement> {
        let replacement = self.reload.take_replacement()?;
        let mut state = match self.shared.lock() {
            Ok(s) => s,
            Err(poisoned) => poisoned.into_inner(),
        };
        state.names = Arc::default();
        state.shader_reload = None;
        Some(replacement)
    }
}

#[cfg(test)]
mod tests;
