// An in-memory connection for tests. It delays every message, and can lose or
// reorder datagrams, which overtake reliable messages on the way.

use std::time::Duration;

use crate::message::Lane;

const RELIABLE_DELAY: Duration = Duration::from_millis(80);
const DATAGRAM_DELAY: Duration = Duration::from_millis(30);
const HELD_BACK: Duration = Duration::from_millis(120);

/// One direction of a connection.
#[derive(Default)]
pub(crate) struct Link {
    in_flight: Vec<(Duration, Vec<u8>)>,
    datagrams_sent: usize,
    /// Of every this many datagrams, only the last arrives. 0 loses them all.
    pub(crate) keeps_one_in: usize,
    /// Every other datagram arrives after the ones sent just behind it.
    pub(crate) reorders: bool,
}

impl Link {
    pub(crate) fn new() -> Self {
        Self {
            keeps_one_in: 1,
            ..Self::default()
        }
    }

    pub(crate) fn send(&mut self, lane: Lane, message: &[u8], now: Duration) {
        let delay = match lane {
            Lane::Reliable => RELIABLE_DELAY,
            Lane::Datagram => {
                self.datagrams_sent += 1;
                if self.keeps_one_in == 0 || !self.datagrams_sent.is_multiple_of(self.keeps_one_in)
                {
                    return;
                }
                let is_held = self.reorders && self.datagrams_sent.is_multiple_of(2);
                DATAGRAM_DELAY + if is_held { HELD_BACK } else { Duration::ZERO }
            }
        };
        self.in_flight.push((now + delay, message.to_vec()));
    }

    /// The next message due by `now`.
    pub(crate) fn receive(&mut self, now: Duration) -> Option<Vec<u8>> {
        let at = self.in_flight.iter().position(|(due, _)| *due <= now)?;
        Some(self.in_flight.remove(at).1)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.in_flight.is_empty()
    }
}
