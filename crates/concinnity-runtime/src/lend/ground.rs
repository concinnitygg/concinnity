// The background threads that build a planet's ground patches, so sampling tens
// of thousands of heights never lands on a frame.

use concinnity_engine::environment::planet::{
    GroundBuilder, MAX_PENDING_PATCHES, PatchRequest, PatchResult, PlanetShape,
};

use concinnity_host::thread::worker::Worker;

// The ground workers for a planet of `shape`, or `None` (with a warning) when
// their threads cannot start.
pub(super) fn start_ground_worker(shape: &PlanetShape) -> Option<Box<dyn GroundBuilder>> {
    let spawned: std::io::Result<Vec<_>> = (0..MAX_PENDING_PATCHES)
        .map(|i| {
            let shape = shape.clone();
            Worker::spawn_keyed(
                &format!("cn-planet-ground-{i}"),
                1,
                |request: &PatchRequest| request.id,
                move |request: PatchRequest| request.build(&shape),
            )
        })
        .collect();
    match spawned {
        Ok(workers) => Some(Box::new(GroundWorkers {
            workers,
            asked: 0,
            taken: 0,
        })),
        Err(e) => {
            tracing::warn!("planet: no ground worker, the ground stays put: {e}");
            None
        }
    }
}

// One-thread workers asked in turn and answering in the same turn, so patches
// built side by side still come back in the order they were asked for.
#[derive(Debug)]
struct GroundWorkers {
    workers: Vec<Worker<PatchRequest, PatchResult, u64>>,
    // The workers the next request goes to and the next patch comes from.
    asked: usize,
    taken: usize,
}

impl GroundBuilder for GroundWorkers {
    fn request(&mut self, request: PatchRequest) -> bool {
        let sent = self.workers[self.asked].send(request).is_ok();
        if sent {
            self.asked = (self.asked + 1) % self.workers.len();
        }
        sent
    }

    // A build that panicked comes back with no patch.
    fn recv(&mut self) -> Option<PatchResult> {
        let answer = self.workers[self.taken].recv()?;
        self.taken = (self.taken + 1) % self.workers.len();
        Some(answer.unwrap_or_else(|id| PatchResult { id, patch: None }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_engine::environment::planet::LocalFrame;

    #[test]
    fn the_workers_build_what_they_are_asked_for_in_order() {
        let shape = PlanetShape {
            center: [0.0, -5_000.0, 0.0],
            radius: 5_000.0,
            amplitude: 5.0,
            feature_size: 200.0,
            octaves: 3,
            seed: 2,
            continents: concinnity_engine::environment::planet::Continents::NONE,
            edits: None,
        };
        let mut worker = start_ground_worker(&shape).expect("thread");
        // A large patch first, so the small ones after it finish sooner.
        let requests = [64, 4, 4, 8, 4]
            .iter()
            .zip(7..)
            .map(|(&cells, id)| PatchRequest {
                id,
                frame: LocalFrame::AUTHORED,
                around: [10.0, 0.0, -4.0],
                cells,
                edits: None,
            });
        for request in requests.clone() {
            assert!(worker.request(request));
        }
        for request in requests {
            let result = worker.recv().expect("an answer");
            assert_eq!(result, request.build(&shape));
            assert!(result.patch.is_some());
        }
    }
}
