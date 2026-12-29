use std::time::Duration;

use crate::message::decode_changes;
use crate::playback::Playback;
use crate::slot::{News, Slot};
use crate::thing::{Thing, ThingId};

/// Something that happened to a thing, apart from moving.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorldChange {
    /// A thing is here, or its bytes are new. Read it from
    /// [`Client::thing`](crate::Client::thing).
    Set(ThingId),
    /// The thing with this number is gone. It may be one the app started with,
    /// or one from before a reconnect. It may also be one the caller never had.
    Removed(ThingId),
}

/// A client's copy of the world, as far as the host has shared it.
#[derive(Debug, Default)]
pub(crate) struct View {
    playback: Playback,
    /// The moment being shown, in the host's seconds.
    at: f64,
    // Never longer than `MAX_THINGS`, which bounds a `ThingId`.
    slots: Vec<Slot>,
    // Where `next_change` has got to.
    next: usize,
}

impl View {
    /// Takes in an update. Returns `false` when no working host would send it.
    pub(crate) fn update(
        &mut self,
        number: u64,
        sent: Duration,
        changes: &[u8],
        now: Duration,
    ) -> bool {
        self.playback.hear(sent, now);
        decode_changes(changes).all(|change| {
            change.is_some_and(|(id, change)| {
                if self.slots.len() <= id.index() {
                    self.slots.resize_with(id.index() + 1, Slot::default);
                }
                let slot = self.slots.get_mut(id.index());
                slot.is_some_and(|slot| slot.update(number, sent.as_secs_f64(), change))
            })
        })
    }

    /// Lets time pass.
    pub(crate) fn advance(&mut self, now: Duration) {
        if let Some(at) = self.playback.advance(now) {
            self.at = at;
            for slot in &mut self.slots {
                slot.advance(at);
            }
        }
    }

    pub(crate) fn next_change(&mut self) -> Option<WorldChange> {
        while let Some(slot) = self.slots.get_mut(self.next) {
            if let Some(id) = ThingId::from_index(self.next)
                && let Some(news) = slot.news()
            {
                return Some(match news {
                    News::Set => WorldChange::Set(id),
                    News::Removed => WorldChange::Removed(id),
                });
            }
            self.next += 1;
        }
        self.next = 0;
        None
    }

    pub(crate) fn things(&self) -> impl Iterator<Item = (ThingId, Thing<'_>)> {
        let slots = self.slots.iter().enumerate();
        slots.filter_map(|(index, slot)| ThingId::from_index(index).zip(slot.thing(self.at)))
    }

    pub(crate) fn thing(&self, id: ThingId) -> Option<Thing<'_>> {
        self.slots.get(id.index())?.thing(self.at)
    }
}
