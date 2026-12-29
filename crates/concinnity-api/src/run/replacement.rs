//! A world built to take over from the running one, on the live window and
//! device. One that fails to start gives way to a rebuild of the world that ran.

use std::sync::Arc;

use concinnity_cook::authoring::world::WorldJsonlAsset;
use concinnity_core::math::SaturatingFrom;
use concinnity_engine::components::{Camera3D, Window};
use concinnity_engine::ecs::World;
use concinnity_engine::error::WorldError;
use concinnity_engine::protocol::TransientSaves;
use concinnity_engine::render::backend::RenderBackend;
use concinnity_host::thread::asset_id::{self, BuildTables};
use concinnity_runtime::Runtime;
use concinnity_runtime::live_edit::PendingBackend;

/// A compiled world, ready to replace the running one.
pub(crate) struct Replacement {
    world: World,
    // The name tables its build interned, which the main thread resolves
    // through once it runs.
    tables: Arc<BuildTables>,
    // Whether the running camera's pose carries over.
    keeps_camera: bool,
    // What the running world was built from, rebuilt when this one does not
    // start. `None` when that is not known.
    previous: Option<Vec<WorldJsonlAsset>>,
}

/// How an install ended, with a world running in every case.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Installed {
    /// The new world runs.
    Replaced,
    /// The new world would not run the way the running one does, which a
    /// restart cannot change, so the running world was left as it was.
    Refused,
    /// The new world failed to start, and a rebuild of the one that ran took
    /// its place.
    Recovered,
}

impl Replacement {
    pub(crate) fn new(
        world: World,
        tables: Arc<BuildTables>,
        keeps_camera: bool,
        previous: Option<Vec<WorldJsonlAsset>>,
    ) -> Self {
        Self {
            world,
            tables,
            keeps_camera,
            previous,
        }
    }

    /// The world this would start.
    #[cfg(test)]
    pub(crate) fn into_world(self) -> World {
        self.world
    }

    /// Swap this world into `runtime` and start it on the live render backend,
    /// so the window and device stay, with the running camera's pose unless the
    /// save edited the camera. Runs on the main thread, between steps.
    ///
    /// # Errors
    ///
    /// When neither this world nor a rebuild of the one that ran starts, which
    /// leaves no world to run.
    pub(crate) fn install(self, runtime: &mut Runtime) -> Result<Installed, String> {
        self.install_on(runtime)
    }

    fn install_on(self, host: &mut impl Host) -> Result<Installed, String> {
        let renders = host.renders();
        if host.would_render(&self.world) != renders {
            tracing::error!(
                "world reload: the saved world {}, so it cannot replace the running one, which keeps running",
                if renders {
                    "has nothing to draw"
                } else {
                    "draws"
                }
            );
            return Ok(Installed::Refused);
        }
        let pose = Pose::of(host.world());
        let backend = host.take_render_backend();
        let camera = pose.filter(|_| self.keeps_camera);
        let failed = match start(host, self.world, self.tables, camera, backend) {
            Ok(()) => return Ok(Installed::Replaced),
            Err(e) => e,
        };
        tracing::error!("world reload: the saved world failed to start: {failed}");
        let Some(previous) = self.previous else {
            return Err(format!("the saved world failed to start: {failed}"));
        };
        let backend = reclaim_backend(host);
        let (mut world, tables) =
            crate::authoring::isolated(|| crate::authoring::world_from_assets(previous.clone()))
                .map_err(|e| format!("the world that ran could not be rebuilt: {e}"))?;
        super::track(&mut world, previous);
        start(host, world, tables, pose, backend)
            .map_err(|e| format!("the world that ran failed to restart: {e}"))?;
        tracing::info!("world reload: restarted the world that ran before the save");
        Ok(Installed::Recovered)
    }
}

// The live loop a replacement swaps into.
trait Host {
    fn world(&self) -> &World;
    fn world_mut(&mut self) -> &mut World;
    // Whether the running world draws.
    fn renders(&mut self) -> bool;
    fn would_render(&mut self, world: &World) -> bool;
    fn take_render_backend(&mut self) -> Option<Box<dyn RenderBackend>>;
    fn restart_with(&mut self, world: World) -> Result<(), WorldError>;
}

impl Host for Runtime {
    fn world(&self) -> &World {
        Self::world(self)
    }

    fn world_mut(&mut self) -> &mut World {
        Self::world_mut(self)
    }

    fn renders(&mut self) -> bool {
        self.render_mode().renders()
    }

    fn would_render(&mut self, world: &World) -> bool {
        Self::would_render(self, world)
    }

    fn take_render_backend(&mut self) -> Option<Box<dyn RenderBackend>> {
        Self::take_render_backend(self)
    }

    fn restart_with(&mut self, world: World) -> Result<(), WorldError> {
        Self::restart_with(self, world)
    }
}

// Start `world` on `host` in place of the running one, posed as `camera` says
// and handed `backend`.
fn start(
    host: &mut impl Host,
    mut world: World,
    tables: Arc<BuildTables>,
    camera: Option<Pose>,
    backend: Option<Box<dyn RenderBackend>>,
) -> Result<(), WorldError> {
    if let Some(pose) = camera {
        pose.apply(&mut world);
    }
    if let Some(backend) = backend {
        let (width, height) = backend.window().logical_size();
        size_window(&mut world, width, height);
        world.insert_resource(PendingBackend::new(backend));
    }
    if let Some(&saves) = host.world().resource::<TransientSaves>() {
        world.insert_resource(saves);
    }
    asset_id::adopt_tables(tables);
    host.restart_with(world)
}

// The backend a world that failed to start was handed: still pending when its
// graphics init never ran, else parked by it. `None` when init dropped it.
fn reclaim_backend(host: &mut impl Host) -> Option<Box<dyn RenderBackend>> {
    host.world_mut()
        .remove_resource::<PendingBackend>()
        .and_then(PendingBackend::into_backend)
        .or_else(|| host.take_render_backend())
}

// The first camera's pose, which a restart carries over.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Pose {
    up: [f32; 3],
    position: [f32; 3],
    yaw: f32,
    pitch: f32,
}

impl Pose {
    fn of(world: &World) -> Option<Self> {
        world.query::<Camera3D>().next().map(|camera| Self {
            up: camera.up,
            position: camera.position,
            yaw: camera.yaw,
            pitch: camera.pitch,
        })
    }

    // Give `world`'s first camera this pose.
    fn apply(self, world: &mut World) {
        if let Some(camera) = world.query_mut::<Camera3D>().next() {
            camera.up = self.up;
            camera.set_pose(self.position, self.yaw, self.pitch);
        }
    }
}

// Give `world`'s window the live one's size, which it keeps. A headless
// backend reports none and leaves it as built.
fn size_window(world: &mut World, width: f32, height: f32) {
    if width < 1.0 || height < 1.0 {
        return;
    }
    for window in world.query_mut::<Window>() {
        window.width = u32::saturating_from(width.round());
        window.height = u32::saturating_from(height.round());
    }
}

#[cfg(test)]
mod tests;
