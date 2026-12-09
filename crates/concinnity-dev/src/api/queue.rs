//! The work a verb hands to the engine thread.
//!
//! A handler runs on the thread that drives the session, but the world, the
//! animation system and the render backend live on the engine thread. A verb
//! that needs one of them queues a closure here; the per-frame drive in
//! `super::hook` runs it at the next frame start, before the world step. A
//! backend job waits in the queue until a backend is parked, so a call made
//! before the render loop exists is applied once it does; a world job never
//! waits on one.

use concinnity_engine::ecs::World;
use concinnity_engine::render::backend::RenderBackend;
use concinnity_engine::render::world_load::source_maps::TextureNameSlots;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use super::verbs::camera::CameraMotion;

/// Work applied against the live ECS, with the hook's camera-motion slot beside
/// it.
pub(super) type WorldJob = Box<dyn FnOnce(&mut World, &mut Option<CameraMotion>) + Send>;

/// Work applied against the parked render backend, with the texture-name table
/// graphics init captured.
pub(super) type BackendJob =
    Box<dyn FnOnce(&mut dyn RenderBackend, Option<&TextureNameSlots>) + Send>;

/// Every job waiting for the next frame, each kind in queue order.
#[derive(Default)]
pub(super) struct Jobs {
    pub(super) world: Vec<WorldJob>,
    pub(super) backend: Vec<BackendJob>,
}

// The jobs, and whether the engine's end is gone so none will run.
#[derive(Default)]
struct Waiting {
    jobs: Jobs,
    closed: bool,
}

/// The session's job queue. Handlers push onto a clone; the per-frame
/// drive takes everything queued. A poisoned mutex is recovered and used
/// regardless, so an unrelated panic in another thread cannot drop jobs. The
/// drive also stamps the frame it is running, so a job can say which frame it
/// ran on. Once the engine's end is gone every job is dropped unrun, which tells
/// the handler waiting on it.
#[derive(Clone, Default)]
pub(super) struct RuntimeQueue {
    waiting: Arc<Mutex<Waiting>>,
    frame: Arc<AtomicU64>,
}

impl RuntimeQueue {
    /// Record the frame the drive is about to run jobs for.
    pub(super) fn set_frame(&self, frame: u64) {
        self.frame.store(frame, Ordering::Relaxed);
    }

    /// The frame the drive last stamped, the one a running job runs on.
    pub(super) fn frame(&self) -> u64 {
        self.frame.load(Ordering::Relaxed)
    }

    pub(super) fn push_world(&self, job: WorldJob) {
        self.push(|jobs| jobs.world.push(job));
    }

    pub(super) fn push_backend(&self, job: BackendJob) {
        self.push(|jobs| jobs.backend.push(job));
    }

    /// Put backend jobs that could not run back at the front of the queue,
    /// ahead of anything queued since they were taken.
    pub(super) fn requeue_backend(&self, jobs: Vec<BackendJob>) {
        self.push(|queued| {
            queued.backend.splice(0..0, jobs);
        });
    }

    /// Take every queued job, leaving the queue empty.
    pub(super) fn take(&self) -> Jobs {
        std::mem::take(&mut self.lock().jobs)
    }

    /// Whether the engine's end is gone.
    pub(super) fn is_closed(&self) -> bool {
        self.lock().closed
    }

    fn push(&self, push: impl FnOnce(&mut Jobs)) {
        let mut waiting = self.lock();
        if !waiting.closed {
            push(&mut waiting.jobs);
        }
    }

    fn lock(&self) -> MutexGuard<'_, Waiting> {
        self.waiting
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// The engine's end of a queue, which closes it when dropped.
pub(super) struct EngineEnd(RuntimeQueue);

impl EngineEnd {
    pub(super) fn of(queue: RuntimeQueue) -> Self {
        Self(queue)
    }
}

impl std::ops::Deref for EngineEnd {
    type Target = RuntimeQueue;

    fn deref(&self) -> &RuntimeQueue {
        &self.0
    }
}

impl Drop for EngineEnd {
    fn drop(&mut self) {
        self.lock().closed = true;
        // Dropped outside the lock: a job holds its handler's reply channel.
        drop(self.take());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_engine::render::backend::NullBackend;
    use std::sync::mpsc;

    fn world_job(tx: &mpsc::Sender<&'static str>, tag: &'static str) -> WorldJob {
        let tx = tx.clone();
        Box::new(move |_, _| tx.send(tag).unwrap())
    }

    fn backend_job(tx: &mpsc::Sender<&'static str>, tag: &'static str) -> BackendJob {
        let tx = tx.clone();
        Box::new(move |_, _| tx.send(tag).unwrap())
    }

    // A clone is a handle to the same queue: the drive sees what a handler
    // pushed through its own clone, each kind in order.
    #[test]
    fn a_take_returns_every_job_of_each_kind_in_queue_order() {
        let queue = RuntimeQueue::default();
        let handle = queue.clone();
        let (tx, rx) = mpsc::channel();
        handle.push_world(world_job(&tx, "w1"));
        handle.push_backend(backend_job(&tx, "b1"));
        handle.push_world(world_job(&tx, "w2"));

        let jobs = queue.take();
        assert_eq!((jobs.world.len(), jobs.backend.len()), (2, 1));
        let mut world = World::new();
        for job in jobs.world {
            job(&mut world, &mut None);
        }
        assert_eq!(rx.try_iter().collect::<Vec<_>>(), ["w1", "w2"]);
        let taken = handle.take();
        assert!(taken.world.is_empty() && taken.backend.is_empty());
    }

    #[test]
    fn requeued_backend_jobs_run_ahead_of_later_ones() {
        let queue = RuntimeQueue::default();
        let (tx, rx) = mpsc::channel();
        queue.push_backend(backend_job(&tx, "early"));
        let early = queue.take().backend;
        queue.push_backend(backend_job(&tx, "late"));
        queue.requeue_backend(early);

        let mut backend = NullBackend;
        for job in queue.take().backend {
            job(&mut backend, None);
        }
        assert_eq!(rx.try_iter().collect::<Vec<_>>(), ["early", "late"]);
    }

    // A poisoned queue is recovered rather than swallowing jobs: an unrelated
    // panic must not silently break runtime control.
    #[test]
    fn a_poisoned_queue_still_takes_jobs() {
        let queue = RuntimeQueue::default();
        let poisoner = queue.clone();
        let joined = std::thread::spawn(move || {
            let _held = poisoner.waiting.lock().unwrap();
            panic!("poison");
        })
        .join();
        assert!(joined.is_err());
        assert!(queue.waiting.is_poisoned());

        let (tx, _rx) = mpsc::channel();
        queue.push_world(world_job(&tx, "w"));
        assert_eq!(queue.take().world.len(), 1);
    }

    #[test]
    fn a_queue_whose_engine_is_gone_drops_every_job() {
        let queue = RuntimeQueue::default();
        let engine = EngineEnd::of(queue.clone());
        let (tx, rx) = mpsc::channel();
        queue.push_world(world_job(&tx, "waiting"));
        drop(engine);
        assert!(queue.is_closed());
        queue.push_backend(backend_job(&tx, "late"));
        drop(tx);

        assert_eq!(rx.recv(), Err(mpsc::RecvError), "both jobs are gone");
    }
}
