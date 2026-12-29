use std::time::Duration;

use super::address::Address;
use super::announcement::WorldName;
use super::identity::HostKey;
use crate::host::MachineId;

// How long a world stays listed after its last answer.
const LISTED_FOR: Duration = Duration::from_millis(3500);

const MAX_WORLDS: usize = 64;
const MAX_WORLDS_PER_MACHINE: usize = 4;

/// A world someone on this network hosts. Keep it to return to the world after
/// losing the connection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoundWorld {
    pub(super) name: WorldName,
    pub(super) address: Address,
    pub(super) key: HostKey,
}

impl FoundWorld {
    /// What its host calls it. Nothing stops two worlds from having the same
    /// name.
    pub fn name(&self) -> &WorldName {
        &self.name
    }
}

/// The worlds that answered lately, in the order they were found.
#[derive(Default)]
pub(super) struct WorldList(Vec<Listed>);

struct Listed {
    world: FoundWorld,
    machine: MachineId,
    heard: Duration,
}

impl WorldList {
    /// Adds a world that answered. Returns `true` when the list changed.
    pub(super) fn add(&mut self, world: FoundWorld, machine: MachineId, now: Duration) -> bool {
        // A host on two of this computer's networks answers on both.
        if let Some(listed) = self.0.iter_mut().find(|l| l.world.key == world.key) {
            if listed.world == world {
                listed.heard = now;
            }
            return false;
        }
        let from_machine = self.0.iter().filter(|l| l.machine == machine).count();
        let has_room = self.0.len() < MAX_WORLDS && from_machine < MAX_WORLDS_PER_MACHINE;
        if has_room {
            self.0.push(Listed {
                world,
                machine,
                heard: now,
            });
        }
        has_room
    }

    /// Drops the worlds that stopped answering. Returns `true` when the list
    /// changed.
    pub(super) fn drop_silent(&mut self, now: Duration) -> bool {
        let before = self.0.len();
        self.0.retain(|l| now.saturating_sub(l.heard) < LISTED_FOR);
        self.0.len() != before
    }

    pub(super) fn worlds(&self) -> Vec<FoundWorld> {
        self.0.iter().map(|listed| listed.world.clone()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::local::address::test_address;

    fn world(key: u8, host: u8) -> FoundWorld {
        FoundWorld {
            name: "world".to_string().try_into().unwrap(),
            address: test_address(host),
            key: HostKey([key; 32]),
        }
    }

    #[test]
    fn a_world_is_listed_once_until_it_stops_answering() {
        let mut list = WorldList::default();
        assert!(list.add(world(1, 1), MachineId(1), Duration::ZERO));
        // The same host, by another way.
        assert!(!list.add(world(1, 2), MachineId(2), Duration::ZERO));
        assert_eq!(list.worlds(), [world(1, 1)]);

        assert!(!list.add(world(1, 1), MachineId(1), LISTED_FOR / 2));
        assert!(!list.drop_silent(LISTED_FOR));
        // Someone repeating the key from elsewhere does not keep it listed.
        list.add(world(1, 2), MachineId(2), LISTED_FOR);
        assert!(list.drop_silent(LISTED_FOR * 3 / 2));
        assert_eq!(list.worlds(), []);
    }

    #[test]
    fn one_machine_cannot_fill_the_list() {
        let mut list = WorldList::default();
        let added = (0..100).filter(|&k| list.add(world(k, 1), MachineId(1), Duration::ZERO));
        assert_eq!(added.count(), 4);
        let added =
            (100..200).filter(|&k| list.add(world(k, k), MachineId(u64::from(k)), Duration::ZERO));
        assert_eq!(added.count(), MAX_WORLDS - 4);
    }
}
