//! How much one computer may ask of the host before it has joined.

use std::time::Duration;

use crate::host::MachineId;

// Computers kept track of at once. Past it, new ones have to wait.
const MAX_MACHINES: usize = 256;

/// Counts what each computer does, over a stretch of time.
pub(super) struct Rate {
    most: u32,
    per: Duration,
    counts: Vec<Count>,
}

struct Count {
    machine: MachineId,
    since: Duration,
    times: u32,
}

impl Rate {
    pub(super) fn new(most: u32, per: Duration) -> Self {
        Self {
            most,
            per,
            counts: Vec::new(),
        }
    }

    /// Counts one more from `machine`. Returns `false` when it is too many.
    pub(super) fn allows(&mut self, machine: MachineId, now: Duration) -> bool {
        let per = self.per;
        self.counts.retain(|c| now.saturating_sub(c.since) < per);
        if let Some(known) = self.counts.iter_mut().find(|c| c.machine == machine) {
            known.times = known.times.saturating_add(1);
            return known.times <= self.most;
        }
        let has_room = self.counts.len() < MAX_MACHINES;
        if has_room {
            self.counts.push(Count {
                machine,
                since: now,
                times: 1,
            });
        }
        has_room
    }
}

/// Decides which connections the host takes, from the first packet until the
/// connection is gone.
pub(super) struct Gate {
    rate: Rate,
    open: Vec<MachineId>,
}

impl Gate {
    /// The most connections at once. Every player's, and as many again that
    /// are opening, waiting to join or closing.
    pub(super) const MAX_OPEN: usize = 128;

    const MAX_OPEN_PER_MACHINE: usize = 8;

    pub(super) fn new() -> Self {
        Self {
            rate: Rate::new(20, Duration::from_secs(10)),
            open: Vec::with_capacity(Self::MAX_OPEN),
        }
    }

    /// Takes a connection from `machine`, unless there are too many. Each one
    /// taken has to [`leave`](Self::leave).
    pub(super) fn enter(&mut self, machine: MachineId, now: Duration) -> bool {
        let from_machine = self.open.iter().filter(|m| **m == machine).count();
        let has_room =
            self.open.len() < Self::MAX_OPEN && from_machine < Self::MAX_OPEN_PER_MACHINE;
        let enters = self.rate.allows(machine, now) && has_room;
        if enters {
            self.open.push(machine);
        }
        enters
    }

    pub(super) fn leave(&mut self, machine: MachineId) {
        if let Some(at) = self.open.iter().position(|m| *m == machine) {
            self.open.swap_remove(at);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LATER: Duration = Duration::from_secs(10);

    #[test]
    fn one_machine_cannot_use_up_the_connections() {
        let mut gate = Gate::new();
        let entered = (0..100).filter(|_| gate.enter(MachineId(1), Duration::ZERO));
        assert_eq!(entered.count(), 8);
        assert!(gate.enter(MachineId(2), Duration::ZERO));
        gate.leave(MachineId(1));
        assert!(!gate.enter(MachineId(1), Duration::ZERO), "too many tries");
        assert!(gate.enter(MachineId(1), LATER));

        let entered = (0..1000).filter(|&id| gate.enter(MachineId(id), LATER));
        assert_eq!(entered.count(), Gate::MAX_OPEN - 9);
    }

    #[test]
    fn a_machine_that_keeps_reconnecting_has_to_wait() {
        let mut gate = Gate::new();
        let mut reconnect = |now| {
            let entered = gate.enter(MachineId(1), now);
            if entered {
                gate.leave(MachineId(1));
            }
            entered
        };
        assert_eq!((0..100).filter(|_| reconnect(Duration::ZERO)).count(), 20);
        assert!(!reconnect(LATER / 2));
        assert!(reconnect(LATER));
    }

    #[test]
    fn the_machines_kept_track_of_are_bounded() {
        let mut rate = Rate::new(1, LATER);
        let allowed = (0..1000).filter(|&id| rate.allows(MachineId(id), Duration::ZERO));
        assert_eq!(allowed.count(), MAX_MACHINES);
        assert!(rate.allows(MachineId(1000), LATER));
    }
}
