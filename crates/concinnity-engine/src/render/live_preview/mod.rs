//! Live edits of a running world's renderer state, for an editor previewing a
//! change without a rebuild. Each seam records its backend calls into the
//! frame's op queue, where submission replays them before the next draw, and
//! keeps the world's own copy of the edited state in step.

pub mod draw;
pub mod lights;
pub mod material;
pub mod placement;
pub mod planet;
pub mod shape;
pub mod skinned;
pub mod texture;

use alloc::vec::Vec;

use crate::ecs::World;
use crate::environment::planet::FrameRebases;
use crate::gfx::mesh_payload::Vertex;
use crate::gfx::render_types::GpuMaterialParams;
use crate::render::frame::ops::RenderOps;
use crate::render::frame::queues::ActiveRenderQueues;

/// The vertex and index bytes a world that takes live edits reserves at init
/// for the meshes an edit adds: half a million vertices and four million
/// indices. Whole vertices and indices, so the buffers stay a whole number of
/// each for a geometry repack that reads them back.
pub const MESH_HEADROOM: (usize, usize) = (
    (1 << 19) * size_of::<Vertex>(),
    (1 << 22) * size_of::<u32>(),
);

/// The material parameter rows a world that takes live edits reserves past its
/// own materials' rows, one for each material an edit adds.
pub const MATERIAL_ROWS: usize = 256;

/// Grow the material parameter table's `rows` by [`MATERIAL_ROWS`] zero rows,
/// for a world that takes live edits.
pub fn reserve_material_rows(rows: &mut Vec<GpuMaterialParams>) {
    rows.resize(rows.len() + MATERIAL_ROWS, GpuMaterialParams::default());
}

// Run `f` against the frame's op queue. `None` when the world has no queue to
// record into, which leaves the backend exactly as it was.
fn with_ops<R>(world: &mut World, f: impl FnOnce(&mut RenderOps) -> R) -> Option<R> {
    ActiveRenderQueues::with(world.context().resources, |queues| f(&mut queues.ops))
}

// Whether a planet world moved to another simulated frame since it started, so
// an authored position is no longer where the running world would put it.
fn frame_moved(world: &World) -> bool {
    world
        .resource::<FrameRebases>()
        .is_some_and(|rebases| rebases.count() > 0)
}

/// Whether the world has an op queue to record into.
pub(crate) fn has_queue(world: &World) -> bool {
    world
        .resource::<ActiveRenderQueues>()
        .is_some_and(|slot| slot.0.is_some())
}

#[cfg(test)]
pub(crate) mod test_support {
    use alloc::vec::Vec;

    use crate::ecs::World;
    use crate::render::backend::recording::{
        Call, RecordingBackend, SharedRecording, recording_backend,
    };
    use crate::render::frame::ops::RenderOps;
    use crate::render::frame::queues::{ActiveRenderQueues, RenderQueues};
    use crate::render::slots::render_slots::RenderSlots;

    fn with_queue(world: &mut World) {
        world.insert_resource(ActiveRenderQueues::new(RenderQueues {
            ops: RenderOps::default(),
            slots: RenderSlots::new(0, true, &[]),
        }));
    }

    /// A world with an empty op queue, and a backend to replay it into.
    pub(crate) struct Fixture {
        pub(crate) world: World,
        pub(crate) backend: RecordingBackend,
        pub(crate) calls: SharedRecording,
    }

    impl Fixture {
        pub(crate) fn new(mut world: World) -> Self {
            with_queue(&mut world);
            let (calls, backend) = recording_backend();
            Self {
                world,
                backend,
                calls,
            }
        }

        /// Replay what the queue recorded, park the queue again, and report
        /// every call the backend has seen.
        pub(crate) fn replay(&mut self) -> Vec<Call> {
            let backend = &mut self.backend;
            ActiveRenderQueues::with(self.world.context().resources, |queues| {
                queues.ops.replay(backend)
            })
            .expect("the queue is parked again");
            self.calls.lock().calls.clone()
        }

        /// Forget the calls replayed so far.
        pub(crate) fn clear(&self) {
            self.calls.lock().calls.clear();
        }
    }
}
