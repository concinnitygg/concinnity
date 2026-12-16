//! The per-frame seam a dev session's run loop ticks on the main thread.
//!
//! Implemented by the API, the hot-reload driver and a session's frame gate;
//! `MultiHook` runs several in order.

use concinnity_engine::ecs::World;
use concinnity_engine::shutdown::ShutdownToken;

use crate::run::Replacement;

pub(crate) trait FrameHook: Send {
    // Called once per frame on the main thread, just before the world step.
    // Receives the live world so the hook can inspect (and later mutate) it.
    fn tick(&mut self, world: &mut World);

    // Called once before the run loop starts, handing the hook the runtime's
    // shutdown token. A hook can cancel it to ask the engine to exit cleanly
    // (the run loop checks the token every iteration), e.g. a client
    // issuing a `shutdown` command. Default: ignore the token.
    fn attach_shutdown(&mut self, _shutdown: ShutdownToken) {}

    // Called after each `tick`: a world to restart with in place of the
    // running one, which the run loop swaps in before the step. Default: none.
    fn take_replacement(&mut self) -> Option<Replacement> {
        None
    }
}

// Fan a single per-frame drive out to several hooks, in order, so a session can
// run the API's hook and its frame gate side by side without either owning the
// other.
pub(crate) struct MultiHook {
    hooks: Vec<Box<dyn FrameHook>>,
}

impl MultiHook {
    pub(crate) fn boxed(hooks: Vec<Box<dyn FrameHook>>) -> Box<dyn FrameHook> {
        Box::new(Self { hooks })
    }
}

impl FrameHook for MultiHook {
    fn tick(&mut self, world: &mut World) {
        for hook in &mut self.hooks {
            hook.tick(world);
        }
    }

    fn attach_shutdown(&mut self, shutdown: ShutdownToken) {
        for hook in &mut self.hooks {
            hook.attach_shutdown(shutdown.clone());
        }
    }

    fn take_replacement(&mut self) -> Option<Replacement> {
        self.hooks
            .iter_mut()
            .find_map(|hook| hook.take_replacement())
    }
}
