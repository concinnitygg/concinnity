use std::time::Duration;

use concinnity_core::math::SaturatingFrom;

use crate::message::{HostMessage, MAX_CHANGES_BYTES, UpdateMessage};
use crate::received::Received;
use crate::thing::ThingId;
use crate::world::{Slot, World};

// How long to wait for word of a change before sending it again. A change
// known to be lost is sent again at once.
const RESEND_AFTER: Duration = Duration::from_millis(250);

// How much sooner than a mere movement anything else goes out.
const REMADE_WEIGHT: u64 = 4;

/// A thing waiting to be sent, most urgent last.
pub(crate) type Pending = (u64, ThingId);

/// What one player has been sent, over one connection. It stays the same size
/// however much the player acknowledges.
#[derive(Debug)]
pub(crate) struct Feed {
    since: Duration,
    // The number of the last update sent. A u64 cannot run out.
    sent: u64,
    received: Received,
    // One for each slot of the world.
    slots: Vec<Delivery>,
}

/// What the player has been sent of one slot. Changes are counted as in
/// [`Slot`].
#[derive(Clone, Copy, Debug)]
struct Delivery {
    /// All there is to it.
    whole: Tracked,
    /// Its rotation.
    rotation: Tracked,
    /// Everything but its motion and rotation.
    kind: Tracked,
    last_sent: Duration,
}

/// How far the player is known to be up to date with one part of a slot.
#[derive(Clone, Copy, Debug, Default)]
struct Tracked {
    /// They have it as of this change. 0 when they were never sent it.
    known: u64,
    /// The sending that would raise `known`.
    on_the_way: Option<Sending>,
}

/// The first update to carry a slot as of some change.
#[derive(Clone, Copy, Debug)]
struct Sending {
    update: u64,
    change: u64,
}

impl Feed {
    pub(crate) fn new(now: Duration) -> Self {
        Self {
            since: now,
            sent: 0,
            received: Received::default(),
            slots: Vec::new(),
        }
    }

    /// Whether the player could have received this. If not, it is not to be
    /// acknowledged.
    pub(crate) fn has_sent(&self, received: Received) -> bool {
        received.newest <= self.sent
    }

    /// The player says what arrived. Returns whether it includes an update
    /// newer than any before.
    pub(crate) fn acknowledge(&mut self, received: Received) -> bool {
        let is_newer = received.newest > self.received.newest;
        self.received.merge(received);
        is_newer
    }

    /// Fills `pending` with what the player still has to be sent.
    pub(crate) fn rank(&mut self, world: &World, now: Duration, pending: &mut Vec<Pending>) {
        let unsent = Delivery {
            whole: Tracked::default(),
            rotation: Tracked::default(),
            kind: Tracked::default(),
            last_sent: self.since,
        };
        self.slots.resize(world.slots().len(), unsent);
        pending.clear();
        for (index, (sent, slot)) in self.slots.iter_mut().zip(world.slots()).enumerate() {
            sent.settle(&self.received);
            if let Some(id) = ThingId::from_index(index)
                && sent.is_due(slot, now)
            {
                pending.push((sent.urgency(slot, now), id));
            }
        }
        pending.sort_unstable();
    }

    /// Writes the next update, taking what fits from the end of `pending`.
    /// `None` when there is nothing left to send.
    pub(crate) fn write(
        &mut self,
        world: &World,
        pending: &mut Vec<Pending>,
        time: Duration,
        now: Duration,
    ) -> Option<UpdateMessage> {
        let update = self.sent + 1;
        let mut changes = [0; MAX_CHANGES_BYTES];
        let mut len = 0;
        while let Some(&(_, id)) = pending.last() {
            if let Some(slot) = world.slot(id)
                && let Some(sent) = self.slots.get_mut(id.index())
            {
                let change = slot.change(sent.knows_kind(slot), sent.rotation.has(slot.turned));
                let room = changes.get_mut(len..).unwrap_or_default();
                let Ok(written) = postcard::to_slice(&(id, change), room) else {
                    debug_assert!(len > 0, "a change outgrew an update");
                    break;
                };
                len += written.len();
                sent.record(slot, update, now);
            }
            pending.pop();
        }
        if len == 0 {
            return None;
        }
        self.sent = update;
        Some(UpdateMessage::encode(&HostMessage::Update {
            number: update,
            time: u64::saturating_from(time.as_millis()),
            changes: changes.get(..len).unwrap_or_default(),
        }))
    }
}

impl Tracked {
    // Whether the player has the part as of `change`. One they were never sent
    // they do not hold, even when it is still as the app starts it.
    fn has(&self, change: u64) -> bool {
        self.known > 0 && self.known >= change
    }

    // Learns what became of what was on the way.
    fn settle(&mut self, received: &Received) {
        // An update that a later one overtook counts as lost.
        let is_settled = |sending: &mut Sending| sending.update <= received.newest;
        if let Some(sending) = self.on_the_way.take_if(is_settled)
            && received.has(sending.update)
        {
            self.known = self.known.max(sending.change);
        }
    }

    // Sending the same change again leaves the first sending the one to hear
    // about, or a reply slower than the resending would never count.
    fn record(&mut self, change: u64, sending: Sending) {
        if !self.has(change) && self.on_the_way.is_none_or(|s| s.change < change) {
            self.on_the_way = Some(sending);
        }
    }
}

impl Delivery {
    fn settle(&mut self, received: &Received) {
        self.whole.settle(received);
        self.rotation.settle(received);
        self.kind.settle(received);
        // A part is left out only for a player who has it already.
        self.rotation.known = self.rotation.known.max(self.whole.known);
        self.kind.known = self.kind.known.max(self.rotation.known);
    }

    fn knows_kind(&self, slot: &Slot) -> bool {
        self.kind.has(slot.remade)
    }

    fn is_due(&self, slot: &Slot, now: Duration) -> bool {
        let sending = self.whole.on_the_way;
        let is_on_the_way = sending.is_some_and(|s| s.change >= slot.changed)
            && now.saturating_sub(self.last_sent) < RESEND_AFTER;
        self.whole.known < slot.changed && !is_on_the_way
    }

    // Grows for as long as the thing waits, so that nothing waits forever.
    fn urgency(&self, slot: &Slot, now: Duration) -> u64 {
        let waited = u64::saturating_from(now.saturating_sub(self.last_sent).as_millis());
        if self.knows_kind(slot) {
            waited
        } else {
            waited.saturating_mul(REMADE_WEIGHT)
        }
    }

    fn record(&mut self, slot: &Slot, update: u64, now: Duration) {
        let sending = Sending {
            update,
            change: slot.changed,
        };
        self.whole.record(slot.changed, sending);
        self.rotation.record(slot.turned, sending);
        self.kind.record(slot.remade, sending);
        self.last_sent = now;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thing::Thing;

    const TICK: Duration = Duration::from_millis(10);

    fn set(world: &mut World, number: u16, x: f32, bytes: &[u8]) {
        let thing = Thing {
            position: [x, 0.0, 0.0],
            velocity: [0.0; 3],
            rotation: [0.0, 0.0, 0.0, 1.0],
            bytes,
        };
        world.set(ThingId::new(number).unwrap(), thing).unwrap();
    }

    // The numbers waiting to be sent at `now`, most urgent first.
    fn waiting(feed: &mut Feed, world: &World, now: Duration) -> Vec<u16> {
        let mut pending = Vec::new();
        feed.rank(world, now, &mut pending);
        pending.iter().rev().map(|(_, id)| id.get()).collect()
    }

    fn send(feed: &mut Feed, world: &World, now: Duration) {
        let mut pending = Vec::new();
        feed.rank(world, now, &mut pending);
        assert!(feed.write(world, &mut pending, now, now).is_some());
    }

    #[test]
    fn a_new_or_changed_thing_goes_before_one_that_only_moved() {
        let (mut world, mut feed) = (World::new(), Feed::new(Duration::ZERO));
        for number in 0..3 {
            set(&mut world, number, 0.0, b"old");
        }
        send(&mut feed, &world, TICK);
        feed.acknowledge(Received::only(1));
        // All three have waited equally long.
        set(&mut world, 0, 0.0, b"new");
        set(&mut world, 1, 5.0, b"old");
        world.remove(ThingId::new(2).unwrap());
        assert_eq!(waiting(&mut feed, &world, TICK * 2), [2, 0, 1]);
    }

    #[test]
    fn a_change_known_to_be_lost_is_sent_again_at_once() {
        let (mut world, mut feed) = (World::new(), Feed::new(Duration::ZERO));
        set(&mut world, 0, 0.0, b"");
        send(&mut feed, &world, TICK);
        set(&mut world, 1, 0.0, b"");
        send(&mut feed, &world, TICK * 2);
        assert_eq!(waiting(&mut feed, &world, TICK * 3), []);
        // Only the second update arrived.
        feed.acknowledge(Received::only(2));
        assert_eq!(waiting(&mut feed, &world, TICK * 3), [0]);
    }
}
