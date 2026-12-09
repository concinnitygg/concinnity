//! A world running in a page: started from the blob files the page fetched and
//! advanced once per animation frame the page hands it.

use concinnity_engine::ecs::StepResult;
use concinnity_engine::error::WorldError;
use concinnity_engine::launch::frame_cap;
use concinnity_runtime::{Runtime, StartupError};

use crate::cap::CapGate;

/// Why a world could not start in the page.
#[derive(Debug, thiserror::Error)]
pub enum PlayerError {
    /// The blob files did not load into a world.
    #[error(transparent)]
    Load(#[from] StartupError),
    /// The world loaded but its systems did not start.
    #[error(transparent)]
    Start(#[from] WorldError),
}

/// A started world, stepped by the page.
#[derive(Debug)]
pub struct Player {
    // `None` once the world stops: its systems and payloads are dropped then,
    // rather than whenever the page lets go of the player.
    runtime: Option<Runtime>,
    cap: CapGate,
    steps: u64,
}

impl Player {
    /// Load the world in `blobs` (blob 0 first, then each overflow blob by
    /// index) and start its systems. The world has no state tree: its settings
    /// and saves live in the page's local storage.
    ///
    /// # Errors
    ///
    /// Returns an error if the blobs do not load or the world does not start.
    pub fn start(blobs: Vec<Vec<u8>>) -> Result<Self, PlayerError> {
        Self::start_runtime(Runtime::from_blob_bytes(blobs)?)
    }

    fn start_runtime(mut runtime: Runtime) -> Result<Self, PlayerError> {
        runtime.start()?;
        Ok(Self {
            runtime: Some(runtime),
            cap: CapGate::default(),
            steps: 0,
        })
    }

    /// Advance the world for the animation frame at `now_ms`, the page's
    /// timestamp in milliseconds, unless its frame cap lets this frame pass.
    /// Returns whether the world is still running; once it stops, later
    /// frames do nothing.
    pub fn frame(&mut self, now_ms: f64) -> bool {
        let Some(runtime) = &mut self.runtime else {
            return false;
        };
        if !self.cap.admit(now_ms, frame_cap(runtime.world())) {
            return true;
        }
        self.steps += 1;
        if runtime.world_step() == StepResult::Continue {
            return true;
        }
        self.runtime = None;
        false
    }

    /// How many times the world has stepped.
    pub fn steps(&self) -> u64 {
        self.steps
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use concinnity_engine::blob::{BlobMeta, encode_cnb};
    use concinnity_engine::components::PhysicsConfig;
    use concinnity_engine::ecs::World;
    use concinnity_engine::protocol::FrameRateCap;

    // A world whose physics keeps it stepping.
    fn running_world() -> Player {
        let mut world = World::new();
        world.add_component(PhysicsConfig::default());
        Player::start_runtime(Runtime::from_world(world)).expect("the world starts")
    }

    // An empty world has no systems to keep it going, so its first step
    // finishes it, and the frames after that do nothing.
    #[test]
    fn a_world_steps_until_it_finishes_and_then_stays_stopped() {
        let primary = encode_cnb(
            concinnity_engine::blob::world_stamp(),
            &BlobMeta::default(),
            b"",
        )
        .expect("an empty world encodes");
        let mut player = Player::start(vec![primary]).expect("the world starts");
        assert_eq!(player.steps(), 0);
        assert!(!player.frame(0.0));
        assert_eq!(player.steps(), 1);
        assert!(!player.frame(16.7));
        assert_eq!(player.steps(), 1);
    }

    #[test]
    fn a_running_world_steps_on_every_frame_when_uncapped() {
        let mut player = running_world();
        for i in 0..3 {
            assert!(player.frame(f64::from(i) * 16.7));
        }
        assert_eq!(player.steps(), 3);
    }

    // A frame the cap lets pass keeps the world running without stepping it.
    // Natively the runtime's own pacer also holds each step to the cap, so
    // this test sleeps between its steps.
    #[test]
    fn a_capped_world_skips_the_frames_its_cap_lets_pass() {
        let mut player = running_world();
        if let Some(runtime) = &mut player.runtime {
            runtime.world_mut().insert_resource(FrameRateCap(30));
        }
        assert!(player.frame(0.0));
        assert!(player.frame(16.7));
        assert!(player.frame(33.3));
        assert_eq!(player.steps(), 2);
    }

    #[test]
    fn blobs_that_do_not_load_report_why() {
        let Err(error) = Player::start(vec![b"not a blob".to_vec()]) else {
            panic!("garbage started as a world");
        };
        assert!(matches!(error, PlayerError::Load(_)), "{error:?}");
    }
}
