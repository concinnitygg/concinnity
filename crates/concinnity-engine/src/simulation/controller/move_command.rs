//! The player's movement intent, carried from the camera controller to the
//! physics ticks.

/// The player's movement intent. The camera controller samples it from each
/// frame's input and the physics ticks consume it. The walk is held state that
/// every tick reads. The jump and interact presses are edges that only the
/// first tick after them sees, so a frame that runs no tick keeps them for the
/// next one.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MoveCommand {
    /// The velocity the player walks toward, in world units per second.
    pub walk: [f32; 3],
    /// Jump was pressed and no tick has taken it yet.
    pub jump: bool,
    /// Interact was pressed and no tick has taken it yet.
    pub interact: bool,
}

impl MoveCommand {
    /// Record one frame's sample: the walk replaces the last one, and the
    /// presses add to any no tick has taken yet.
    pub fn sample(&mut self, walk: [f32; 3], jump: bool, interact: bool) {
        self.walk = walk;
        self.jump |= jump;
        self.interact |= interact;
    }

    /// The command the first of a frame's `ticks` runs. When a tick runs it
    /// takes the presses, so later ticks see only the walk; when none does,
    /// the presses stay for the next frame's first tick.
    #[must_use]
    pub fn take_first(&mut self, ticks: u32) -> Self {
        if ticks == 0 {
            return Self {
                walk: self.walk,
                ..Self::default()
            };
        }
        let first = *self;
        self.jump = false;
        self.interact = false;
        first
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // A press survives samples that do not repeat it and frames that run no
    // tick, and only the first tick after it sees it.
    #[test]
    fn presses_wait_for_the_first_tick_and_the_walk_holds() {
        let mut command = MoveCommand::default();
        command.sample([1.0, 0.0, 0.0], true, false);
        command.sample([2.0, 0.0, 0.0], false, true);
        let idle = command.take_first(0);
        assert_eq!(
            idle,
            MoveCommand {
                walk: [2.0, 0.0, 0.0],
                ..MoveCommand::default()
            },
            "a frame with no tick sees only the walk"
        );
        let first = command.take_first(2);
        assert_eq!(
            first,
            MoveCommand {
                walk: [2.0, 0.0, 0.0],
                jump: true,
                interact: true,
            }
        );
        let second = command.take_first(1);
        assert_eq!(
            second,
            MoveCommand {
                walk: [2.0, 0.0, 0.0],
                ..MoveCommand::default()
            }
        );
    }
}
